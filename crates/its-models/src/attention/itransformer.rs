use candle_core::{Result, Tensor};
use its_nn::attention::{
    DataEmbeddingInverted, Encoder, EncoderNorm, ForwardOptions, LayerNorm, LinearParams,
    apply_dropout,
};

use super::{
    Config, Named, Task, build_encoder_layer, check_exact_param_count, reg_linear, reg_param,
    wrap_vars,
};

#[derive(Debug, Clone)]
pub struct ITransformer {
    pub config: Config,
    pub task: Task,
    pub parameters: Named,
    pub param_order: Vec<String>,
    enc_embedding: DataEmbeddingInverted,
    encoder: Encoder,
    projection: LinearParams,
    #[allow(dead_code)]
    output_proj: Option<LinearParams>,
}

impl ITransformer {
    pub fn from_named(config: Config, raw_params: Named) -> Result<Self> {
        let task = config.validate_common()?;
        let dropout = config.dropout as f32;
        let parameters = wrap_vars(raw_params)?;
        let mut order = Vec::new();

        let enc_embedding = DataEmbeddingInverted {
            name: "enc_embedding".to_owned(),
            value_embedding: reg_linear(
                &parameters,
                &mut order,
                "enc_embedding.value_embedding",
                config.d_model,
                config.seq_len,
                true,
            )?,
            dropout,
        };

        let mut attn_layers = Vec::with_capacity(config.e_layers);
        for i in 0..config.e_layers {
            attn_layers.push(build_encoder_layer(
                &parameters,
                &mut order,
                &format!("encoder.attn_layers.{i}"),
                config.d_model,
                config.n_heads,
                config.d_ff,
                dropout,
                &config.activation,
            )?);
        }
        let enc_norm = LayerNorm {
            weight: reg_param(
                &parameters,
                &mut order,
                "encoder.norm.weight",
                &[config.d_model],
            )?,
            bias: reg_param(
                &parameters,
                &mut order,
                "encoder.norm.bias",
                &[config.d_model],
            )?,
            eps: 1e-5,
        };
        let encoder = Encoder {
            attn_layers,
            norm: EncoderNorm::Layer(enc_norm),
        };

        let (out_dim, in_dim) = match task {
            Task::LongTermForecast | Task::ShortTermForecast => {
                if config.pred_len == 0 {
                    candle_core::bail!("预测任务要求 pred_len > 0")
                }
                (config.pred_len, config.d_model)
            }
            Task::Imputation | Task::AnomalyDetection => (config.seq_len, config.d_model),
            Task::Classification => (config.num_class, config.d_model * config.enc_in),
        };
        let projection = reg_linear(&parameters, &mut order, "projection", out_dim, in_dim, true)?;

        let output_proj = if config.in_channels != config.c_out {
            // 与上游 4.0.1 一致：保留未被 forward 消费的维度适配参数以精确匹配 unused 清单。
            Some(reg_linear(
                &parameters,
                &mut order,
                "output_proj",
                config.pred_len,
                config.d_model,
                true,
            )?)
        } else {
            None
        };

        check_exact_param_count(&parameters, &order)?;
        Ok(Self {
            config,
            task,
            parameters,
            param_order: order,
            enc_embedding,
            encoder,
            projection,
            output_proj,
        })
    }

    pub fn forward_eval(
        &self,
        x_enc: &Tensor,
        x_mark_enc: Option<&Tensor>,
        opts: &mut ForwardOptions<'_>,
    ) -> Result<Tensor> {
        if opts.train {
            candle_core::bail!("forward_eval 不允许 train=true")
        }
        let mut cloned = self.clone();
        cloned.forward(x_enc, x_mark_enc, opts)
    }

    pub fn forward(
        &mut self,
        x_enc: &Tensor,
        x_mark_enc: Option<&Tensor>,
        opts: &mut ForwardOptions<'_>,
    ) -> Result<Tensor> {
        let (batch, seq_len, n_vars) = x_enc.dims3()?;
        if self.task == Task::Classification {
            let enc_out = self.enc_embedding.forward(x_enc, None, opts)?;
            let enc_out = self.encoder.forward(&enc_out, opts)?;
            let act = enc_out.gelu_erf()?;
            let dropped = apply_dropout(
                &act,
                self.config.dropout as f32,
                opts.train,
                "dropout",
                opts.replay.as_deref_mut(),
            )?;
            let flat = dropped.reshape((batch, n_vars * self.config.d_model))?;
            let out = self.projection.forward(&flat)?;
            let out = if let Some(cap) = opts.capture.as_deref_mut() {
                cap.record_layer("projection", &out)?
            } else {
                out
            };
            return Ok(out);
        }

        // Non-stationary Transformer 逐窗逐通道标准化；stdev 保留在求导图中（与上游一致）。
        let means = x_enc.mean_keepdim(1)?.detach();
        let centered = x_enc.broadcast_sub(&means)?;
        let stdev = (centered.sqr()?.mean_keepdim(1)? + 1e-5)?.sqrt()?;
        let normalized = centered.broadcast_div(&stdev)?;
        if let Some(cap) = opts.capture.as_deref_mut() {
            cap.normalized = Some(normalized.clone());
        }

        let marks = match self.task {
            Task::AnomalyDetection => None,
            _ => x_mark_enc,
        };
        let enc_out = self.enc_embedding.forward(&normalized, marks, opts)?;
        let enc_out = self.encoder.forward(&enc_out, opts)?;
        let projected = self.projection.forward(&enc_out)?;
        let projected = if let Some(cap) = opts.capture.as_deref_mut() {
            cap.record_layer("projection", &projected)?
        } else {
            projected
        };
        let projected_t = projected.transpose(1, 2)?.contiguous()?;
        if let Some(cap) = opts.capture.as_deref_mut() {
            cap.projected = Some(projected_t.clone());
        }
        let target_len = if self.task.is_forecast() {
            self.config.pred_len
        } else {
            seq_len
        };
        let trimmed = projected_t.narrow(2, 0, n_vars)?;
        let rescaled = trimmed
            .broadcast_mul(&stdev.broadcast_as((batch, target_len, n_vars))?)?
            .broadcast_add(&means.broadcast_as((batch, target_len, n_vars))?)?;
        if self.task.is_forecast() {
            let total = rescaled.dim(1)?;
            rescaled.narrow(1, total - self.config.pred_len, self.config.pred_len)
        } else {
            Ok(rescaled)
        }
    }
}
