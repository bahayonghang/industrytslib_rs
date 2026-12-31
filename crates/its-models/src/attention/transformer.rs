use std::collections::BTreeMap;

use candle_core::{Result, Tensor};
use its_nn::attention::{
    DataEmbedding, Decoder, Encoder, EncoderNorm, ForwardOptions, LayerNorm, LinearParams,
    TimeFeatureEmbedding, TokenEmbedding, apply_dropout,
};

use super::{
    Config, Named, Task, build_decoder_layer, build_encoder_layer, check_exact_param_count,
    position_or_default, reg_linear, reg_param, wrap_vars,
};

#[derive(Debug, Clone)]
pub struct Transformer {
    pub config: Config,
    pub task: Task,
    pub parameters: Named,
    pub param_order: Vec<String>,
    enc_embedding: DataEmbedding,
    encoder: Encoder,
    dec_embedding: Option<DataEmbedding>,
    decoder: Option<Decoder>,
    projection: Option<LinearParams>,
}

impl Transformer {
    pub fn from_named(
        config: Config,
        raw_params: Named,
        positions: BTreeMap<String, Tensor>,
    ) -> Result<Self> {
        let task = config.validate_common()?;
        if config.embed != "timeF" {
            candle_core::bail!("当前仅实现 timeF 时间嵌入：{}", config.embed)
        }
        let freq_dim = config.freq_dim()?;
        let dropout = config.dropout as f32;
        let parameters = wrap_vars(raw_params)?;
        let mut order = Vec::new();

        let enc_pe = position_or_default(
            &positions,
            "enc_embedding.position_embedding.pe",
            config.d_model,
        )?;
        let enc_embedding = DataEmbedding {
            name: "enc_embedding".to_owned(),
            value_embedding: TokenEmbedding {
                weight: reg_param(
                    &parameters,
                    &mut order,
                    "enc_embedding.value_embedding.tokenConv.weight",
                    &[config.d_model, config.enc_in, 3],
                )?,
            },
            temporal_embedding: TimeFeatureEmbedding {
                weight: reg_param(
                    &parameters,
                    &mut order,
                    "enc_embedding.temporal_embedding.embed.weight",
                    &[config.d_model, freq_dim],
                )?,
            },
            pe: enc_pe,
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

        let (dec_embedding, decoder, projection) = if task.is_forecast() {
            if config.pred_len == 0
                || config.dec_in == 0
                || config.c_out == 0
                || config.d_layers == 0
            {
                candle_core::bail!("预测任务要求 pred_len、dec_in、c_out、d_layers 为正整数")
            }
            let dec_pe = position_or_default(
                &positions,
                "dec_embedding.position_embedding.pe",
                config.d_model,
            )?;
            let dec_emb = DataEmbedding {
                name: "dec_embedding".to_owned(),
                value_embedding: TokenEmbedding {
                    weight: reg_param(
                        &parameters,
                        &mut order,
                        "dec_embedding.value_embedding.tokenConv.weight",
                        &[config.d_model, config.dec_in, 3],
                    )?,
                },
                temporal_embedding: TimeFeatureEmbedding {
                    weight: reg_param(
                        &parameters,
                        &mut order,
                        "dec_embedding.temporal_embedding.embed.weight",
                        &[config.d_model, freq_dim],
                    )?,
                },
                pe: dec_pe,
                dropout,
            };
            let mut dec_layers = Vec::with_capacity(config.d_layers);
            for i in 0..config.d_layers {
                dec_layers.push(build_decoder_layer(
                    &parameters,
                    &mut order,
                    &format!("decoder.layers.{i}"),
                    config.d_model,
                    config.n_heads,
                    config.d_ff,
                    dropout,
                    &config.activation,
                )?);
            }
            let dec_norm = LayerNorm {
                weight: reg_param(
                    &parameters,
                    &mut order,
                    "decoder.norm.weight",
                    &[config.d_model],
                )?,
                bias: reg_param(
                    &parameters,
                    &mut order,
                    "decoder.norm.bias",
                    &[config.d_model],
                )?,
                eps: 1e-5,
            };
            let dec_proj = reg_linear(
                &parameters,
                &mut order,
                "decoder.projection",
                config.c_out,
                config.d_model,
                true,
            )?;
            (
                Some(dec_emb),
                Some(Decoder {
                    layers: dec_layers,
                    norm: dec_norm,
                    projection: dec_proj,
                }),
                None,
            )
        } else {
            let (out_dim, in_dim) = match task {
                Task::Classification => (config.num_class, config.d_model * config.seq_len),
                Task::Imputation | Task::AnomalyDetection => (config.c_out, config.d_model),
                _ => unreachable!(),
            };
            let proj = reg_linear(&parameters, &mut order, "projection", out_dim, in_dim, true)?;
            (None, None, Some(proj))
        };

        check_exact_param_count(&parameters, &order)?;
        let expected_pe_keys = if task.is_forecast() { 2 } else { 1 };
        if !positions.is_empty() && positions.len() != expected_pe_keys {
            candle_core::bail!(
                "Transformer 位置表数量不符：期望 {expected_pe_keys}，实际 {}",
                positions.len()
            )
        }
        Ok(Self {
            config,
            task,
            parameters,
            param_order: order,
            enc_embedding,
            encoder,
            dec_embedding,
            decoder,
            projection,
        })
    }

    pub fn positions(&self) -> BTreeMap<String, Tensor> {
        let mut out = BTreeMap::new();
        out.insert(
            "enc_embedding.position_embedding.pe".to_owned(),
            self.enc_embedding.pe.clone(),
        );
        if let Some(dec) = &self.dec_embedding {
            out.insert(
                "dec_embedding.position_embedding.pe".to_owned(),
                dec.pe.clone(),
            );
        }
        out
    }

    pub fn forward_eval(
        &self,
        x_enc: &Tensor,
        x_mark_enc: Option<&Tensor>,
        x_dec: Option<&Tensor>,
        x_mark_dec: Option<&Tensor>,
        opts: &mut ForwardOptions<'_>,
    ) -> Result<Tensor> {
        let (batch, seq_len, _) = x_enc.dims3()?;
        match self.task {
            Task::LongTermForecast | Task::ShortTermForecast => {
                let x_dec =
                    x_dec.ok_or_else(|| candle_core::Error::Msg("预测任务缺少 x_dec".into()))?;
                let enc_out = self.enc_embedding.forward(x_enc, x_mark_enc, opts)?;
                let enc_out = self.encoder.forward_eval(&enc_out, opts)?;
                let dec_emb = self
                    .dec_embedding
                    .as_ref()
                    .expect("forecast has dec_embedding");
                let dec_out = dec_emb.forward(x_dec, x_mark_dec, opts)?;
                let dec = self.decoder.as_ref().expect("forecast has decoder");
                let full = dec.forward(&dec_out, &enc_out, opts)?;
                let total = full.dim(1)?;
                if total < self.config.pred_len {
                    candle_core::bail!(
                        "解码输出长度 {total} 小于 pred_len {}",
                        self.config.pred_len
                    )
                }
                full.narrow(1, total - self.config.pred_len, self.config.pred_len)
            }
            Task::Imputation => {
                let enc_out = self.enc_embedding.forward(x_enc, x_mark_enc, opts)?;
                let enc_out = self.encoder.forward_eval(&enc_out, opts)?;
                let proj = self.projection.as_ref().expect("imputation has projection");
                proj.forward(&enc_out)
            }
            Task::AnomalyDetection => {
                let enc_out = self.enc_embedding.forward(x_enc, None, opts)?;
                let enc_out = self.encoder.forward_eval(&enc_out, opts)?;
                let proj = self.projection.as_ref().expect("anomaly has projection");
                proj.forward(&enc_out)
            }
            Task::Classification => {
                let valid = x_mark_enc
                    .ok_or_else(|| candle_core::Error::Msg("分类任务缺少有效掩码".into()))?;
                let enc_out = self.enc_embedding.forward(x_enc, None, opts)?;
                let enc_out = self.encoder.forward_eval(&enc_out, opts)?;
                let act = enc_out.gelu_erf()?;
                let masked = act.broadcast_mul(&valid.unsqueeze(2)?)?;
                let flat = masked.reshape((batch, seq_len * self.config.d_model))?;
                let proj = self
                    .projection
                    .as_ref()
                    .expect("classification has projection");
                proj.forward(&flat)
            }
        }
    }

    pub fn forward(
        &mut self,
        x_enc: &Tensor,
        x_mark_enc: Option<&Tensor>,
        x_dec: Option<&Tensor>,
        x_mark_dec: Option<&Tensor>,
        opts: &mut ForwardOptions<'_>,
    ) -> Result<Tensor> {
        let (batch, seq_len, _) = x_enc.dims3()?;
        match self.task {
            Task::LongTermForecast | Task::ShortTermForecast => {
                let x_dec =
                    x_dec.ok_or_else(|| candle_core::Error::Msg("预测任务缺少 x_dec".into()))?;
                let enc_out = self.enc_embedding.forward(x_enc, x_mark_enc, opts)?;
                let enc_out = self.encoder.forward(&enc_out, opts)?;
                let dec_emb = self
                    .dec_embedding
                    .as_ref()
                    .expect("forecast has dec_embedding");
                let dec_out = dec_emb.forward(x_dec, x_mark_dec, opts)?;
                let dec = self.decoder.as_ref().expect("forecast has decoder");
                let full = dec.forward(&dec_out, &enc_out, opts)?;
                let total = full.dim(1)?;
                if total < self.config.pred_len {
                    candle_core::bail!(
                        "解码输出长度 {total} 小于 pred_len {}",
                        self.config.pred_len
                    )
                }
                full.narrow(1, total - self.config.pred_len, self.config.pred_len)
            }
            Task::Imputation => {
                let enc_out = self.enc_embedding.forward(x_enc, x_mark_enc, opts)?;
                let enc_out = self.encoder.forward(&enc_out, opts)?;
                let proj = self.projection.as_ref().expect("imputation has projection");
                let out = proj.forward(&enc_out)?;
                let out = if let Some(cap) = opts.capture.as_deref_mut() {
                    cap.record_layer("projection", &out)?
                } else {
                    out
                };
                Ok(out)
            }
            Task::AnomalyDetection => {
                let enc_out = self.enc_embedding.forward(x_enc, None, opts)?;
                let enc_out = self.encoder.forward(&enc_out, opts)?;
                let proj = self.projection.as_ref().expect("anomaly has projection");
                let out = proj.forward(&enc_out)?;
                let out = if let Some(cap) = opts.capture.as_deref_mut() {
                    cap.record_layer("projection", &out)?
                } else {
                    out
                };
                Ok(out)
            }
            Task::Classification => {
                let valid = x_mark_enc
                    .ok_or_else(|| candle_core::Error::Msg("分类任务缺少有效掩码".into()))?;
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
                let masked = dropped.broadcast_mul(&valid.unsqueeze(2)?)?;
                let flat = masked.reshape((batch, seq_len * self.config.d_model))?;
                let proj = self
                    .projection
                    .as_ref()
                    .expect("classification has projection");
                let out = proj.forward(&flat)?;
                let out = if let Some(cap) = opts.capture.as_deref_mut() {
                    cap.record_layer("projection", &out)?
                } else {
                    out
                };
                Ok(out)
            }
        }
    }
}
