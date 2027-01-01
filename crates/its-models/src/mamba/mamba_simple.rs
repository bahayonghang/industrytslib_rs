//! `time_series:forecasting:MambaSimple`（多层 `ResidualBlock(SimpleRmsNorm + MambaBlock)`）。

use std::collections::BTreeSet;

use candle_core::{Device, Tensor};
use its_nn::mamba::{
    DataEmbedding, MambaBlock, MambaBlockConfig, SimpleRmsNorm, sinusoidal_pe_1ld,
};
use its_nn::tensor_ops::{linear_nd_f32, var_along_dim};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    InitSpec, MAMBA_SIMPLE_ID, MambaError, MambaErrorKind, MambaModel, NamedTensors,
    add_mamba_block_keys, auto_dt_rank, check_exact_keys, init_mamba_block_params,
    insert_mamba_block_params, load_mamba_block, require_f32, tensor_err, timef_width,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MambaSimpleConfig {
    pub task_name: String,
    pub seq_len: usize,
    pub pred_len: usize,
    pub enc_in: usize,
    pub c_out: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub d_conv: usize,
    pub expand: usize,
    pub e_layers: usize,
    pub embed: String,
    pub freq: String,
    pub dropout: f64,
}

impl MambaSimpleConfig {
    pub fn validate(&self) -> Result<(), MambaError> {
        if !matches!(
            self.task_name.as_str(),
            "long_term_forecast" | "short_term_forecast"
        ) {
            return Err(MambaError::new(
                MambaErrorKind::UnsupportedTask,
                "task_name",
                MAMBA_SIMPLE_ID,
                "MambaSimple 不支持该任务类型",
            ));
        }
        if self.seq_len == 0
            || self.pred_len == 0
            || self.pred_len > self.seq_len
            || self.enc_in == 0
            || self.c_out == 0
            || self.d_model == 0
            || self.d_ff == 0
            || self.d_conv == 0
            || self.expand == 0
            || self.e_layers == 0
        {
            return Err(MambaError::new(
                MambaErrorKind::InvalidConfig,
                "config",
                MAMBA_SIMPLE_ID,
                "MambaSimple 维度配置非法",
            ));
        }
        if self.embed != "timeF" {
            return Err(MambaError::new(
                MambaErrorKind::InvalidConfig,
                "embed",
                MAMBA_SIMPLE_ID,
                "当前仅支持 timeF 嵌入",
            ));
        }
        if !self.dropout.is_finite() || self.dropout != 0.0 {
            return Err(MambaError::new(
                MambaErrorKind::InvalidConfig,
                "dropout",
                MAMBA_SIMPLE_ID,
                "当前 CPU 参考仅支持 dropout=0.0",
            ));
        }
        let _ = timef_width(&self.freq, MAMBA_SIMPLE_ID)?;
        Ok(())
    }

    pub fn block_config(&self) -> MambaBlockConfig {
        MambaBlockConfig {
            d_model: self.d_model,
            d_state: self.d_ff,
            d_conv: self.d_conv,
            expand: self.expand,
            dt_rank: auto_dt_rank(self.d_model),
            conv_bias: true,
            bias: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ResidualBlock {
    pub mixer: MambaBlock,
    pub norm: SimpleRmsNorm,
}

#[derive(Clone, Debug)]
pub struct MambaSimple {
    pub config: MambaSimpleConfig,
    pub embedding: DataEmbedding,
    pub layers: Vec<ResidualBlock>,
    pub norm: SimpleRmsNorm,
    pub out_layer_weight: Tensor,
}

impl MambaSimple {
    pub fn init(config: MambaSimpleConfig, spec: &InitSpec, seed: u64) -> Result<Self, MambaError> {
        config.validate()?;
        spec.validate(MAMBA_SIMPLE_ID)?;
        let d_inp = timef_width(&config.freq, MAMBA_SIMPLE_ID)?;
        let mut params = NamedTensors::new();
        params.insert(
            "embedding.value_embedding.tokenConv.weight".into(),
            spec.gen_tensor(
                seed,
                "embedding.value_embedding.tokenConv.weight",
                &[config.d_model, config.enc_in, 3],
                MAMBA_SIMPLE_ID,
            )?,
        );
        params.insert(
            "embedding.temporal_embedding.embed.weight".into(),
            spec.gen_tensor(
                seed,
                "embedding.temporal_embedding.embed.weight",
                &[config.d_model, d_inp],
                MAMBA_SIMPLE_ID,
            )?,
        );
        let bcfg = config.block_config();
        for i in 0..config.e_layers {
            init_mamba_block_params(
                spec,
                seed,
                &format!("layers.{i}.mixer"),
                &bcfg,
                &mut params,
                MAMBA_SIMPLE_ID,
            )?;
            let nk = format!("layers.{i}.norm.weight");
            params.insert(
                nk.clone(),
                spec.gen_tensor(seed, &nk, &[config.d_model], MAMBA_SIMPLE_ID)?,
            );
        }
        params.insert(
            "norm.weight".into(),
            spec.gen_tensor(seed, "norm.weight", &[config.d_model], MAMBA_SIMPLE_ID)?,
        );
        params.insert(
            "out_layer.weight".into(),
            spec.gen_tensor(
                seed,
                "out_layer.weight",
                &[config.c_out, config.d_model],
                MAMBA_SIMPLE_ID,
            )?,
        );
        Self::from_state(config, &params, None)
    }

    pub fn from_state(
        config: MambaSimpleConfig,
        params: &NamedTensors,
        buffers: Option<&NamedTensors>,
    ) -> Result<Self, MambaError> {
        config.validate()?;
        let d_inp = timef_width(&config.freq, MAMBA_SIMPLE_ID)?;
        let bcfg = config.block_config();
        let mut expected = BTreeSet::new();
        expected.insert("embedding.value_embedding.tokenConv.weight".into());
        expected.insert("embedding.temporal_embedding.embed.weight".into());
        for i in 0..config.e_layers {
            add_mamba_block_keys(&format!("layers.{i}.mixer"), &bcfg, &mut expected);
            expected.insert(format!("layers.{i}.norm.weight"));
        }
        expected.insert("norm.weight".into());
        expected.insert("out_layer.weight".into());
        check_exact_keys(params, &expected, MAMBA_SIMPLE_ID)?;

        let pe = match buffers {
            Some(buf) => {
                let expected_bufs = BTreeSet::from(["embedding.position_embedding.pe".to_owned()]);
                check_exact_keys(buf, &expected_bufs, MAMBA_SIMPLE_ID)?;
                require_f32(
                    buf,
                    "embedding.position_embedding.pe",
                    &[1, 5000, config.d_model],
                    MAMBA_SIMPLE_ID,
                )?
            }
            None => sinusoidal_pe_1ld(5000, config.d_model, &Device::Cpu)
                .map_err(|e| tensor_err(MAMBA_SIMPLE_ID, "embedding.position_embedding.pe", e))?,
        };
        let mut layers = Vec::with_capacity(config.e_layers);
        for i in 0..config.e_layers {
            layers.push(ResidualBlock {
                mixer: load_mamba_block(
                    &format!("layers.{i}.mixer"),
                    &bcfg,
                    params,
                    MAMBA_SIMPLE_ID,
                )?,
                norm: SimpleRmsNorm {
                    weight: require_f32(
                        params,
                        &format!("layers.{i}.norm.weight"),
                        &[config.d_model],
                        MAMBA_SIMPLE_ID,
                    )?,
                    eps: 1e-5,
                },
            });
        }
        Ok(Self {
            embedding: DataEmbedding {
                token_conv_weight: require_f32(
                    params,
                    "embedding.value_embedding.tokenConv.weight",
                    &[config.d_model, config.enc_in, 3],
                    MAMBA_SIMPLE_ID,
                )?,
                pe,
                temporal_weight: require_f32(
                    params,
                    "embedding.temporal_embedding.embed.weight",
                    &[config.d_model, d_inp],
                    MAMBA_SIMPLE_ID,
                )?,
            },
            layers,
            norm: SimpleRmsNorm {
                weight: require_f32(params, "norm.weight", &[config.d_model], MAMBA_SIMPLE_ID)?,
                eps: 1e-5,
            },
            out_layer_weight: require_f32(
                params,
                "out_layer.weight",
                &[config.c_out, config.d_model],
                MAMBA_SIMPLE_ID,
            )?,
            config,
        })
    }

    pub fn forward_with_stats(
        &self,
        x_enc: &Tensor,
        x_mark_enc: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor, Tensor), MambaError> {
        let (_b, seq_len, channels) = x_enc
            .dims3()
            .map_err(|e| tensor_err(MAMBA_SIMPLE_ID, "x", e))?;
        if seq_len != self.config.seq_len || channels != self.config.enc_in {
            return Err(MambaError::new(
                MambaErrorKind::InvalidInput,
                "x",
                MAMBA_SIMPLE_ID,
                "输入窗口形状与配置不符",
            ));
        }
        let mean_enc = x_enc
            .mean_keepdim(1)
            .map_err(|e| tensor_err(MAMBA_SIMPLE_ID, "mean_enc", e))?
            .detach();
        let centered = x_enc
            .broadcast_sub(&mean_enc)
            .map_err(|e| tensor_err(MAMBA_SIMPLE_ID, "center", e))?;
        let std_enc = var_along_dim(&centered, 1, false)
            .and_then(|v| v.affine(1.0, 1e-5)?.sqrt())
            .map_err(|e| tensor_err(MAMBA_SIMPLE_ID, "std_enc", e))?
            .detach();
        let normed = centered
            .broadcast_div(&std_enc)
            .map_err(|e| tensor_err(MAMBA_SIMPLE_ID, "norm", e))?;
        let mut h = self
            .embedding
            .forward(&normed, x_mark_enc)
            .map_err(|e| tensor_err(MAMBA_SIMPLE_ID, "embedding", e))?;
        for (i, layer) in self.layers.iter().enumerate() {
            let n = layer
                .norm
                .forward(&h)
                .map_err(|e| tensor_err(MAMBA_SIMPLE_ID, &format!("layers.{i}.norm"), e))?;
            let m = layer
                .mixer
                .forward(&n)
                .map_err(|e| tensor_err(MAMBA_SIMPLE_ID, &format!("layers.{i}.mixer"), e))?;
            h = h
                .add(&m)
                .map_err(|e| tensor_err(MAMBA_SIMPLE_ID, &format!("layers.{i}.res"), e))?;
        }
        let h = self
            .norm
            .forward(&h)
            .map_err(|e| tensor_err(MAMBA_SIMPLE_ID, "norm", e))?;
        let out_full = linear_nd_f32(&h, &self.out_layer_weight, None)
            .map_err(|e| tensor_err(MAMBA_SIMPLE_ID, "out_layer", e))?;
        let denorm = out_full
            .broadcast_mul(&std_enc)
            .and_then(|t| t.broadcast_add(&mean_enc))
            .map_err(|e| tensor_err(MAMBA_SIMPLE_ID, "denorm", e))?;
        let out = denorm
            .narrow(1, seq_len - self.config.pred_len, self.config.pred_len)
            .map_err(|e| tensor_err(MAMBA_SIMPLE_ID, "slice", e))?;
        Ok((out, mean_enc, std_enc))
    }
}

impl MambaModel for MambaSimple {
    fn id(&self) -> &'static str {
        MAMBA_SIMPLE_ID
    }

    fn task(&self) -> &str {
        &self.config.task_name
    }

    fn input_channels(&self) -> usize {
        self.config.enc_in
    }

    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        out.insert(
            "embedding.value_embedding.tokenConv.weight".into(),
            self.embedding.token_conv_weight.clone(),
        );
        out.insert(
            "embedding.temporal_embedding.embed.weight".into(),
            self.embedding.temporal_weight.clone(),
        );
        for (i, layer) in self.layers.iter().enumerate() {
            insert_mamba_block_params(&format!("layers.{i}.mixer"), &layer.mixer, &mut out);
            out.insert(format!("layers.{i}.norm.weight"), layer.norm.weight.clone());
        }
        out.insert("norm.weight".into(), self.norm.weight.clone());
        out.insert("out_layer.weight".into(), self.out_layer_weight.clone());
        out
    }

    fn f32_buffers(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        out.insert(
            "embedding.position_embedding.pe".into(),
            self.embedding.pe.clone(),
        );
        out
    }

    fn config_json(&self) -> Result<Value, MambaError> {
        serde_json::to_value(&self.config).map_err(|_| {
            MambaError::new(
                MambaErrorKind::InvalidConfig,
                "config",
                MAMBA_SIMPLE_ID,
                "MambaSimple 配置序列化失败",
            )
        })
    }

    fn forward_default(&self, x: &Tensor, x_mark: Option<&Tensor>) -> Result<Tensor, MambaError> {
        Ok(self.forward_with_stats(x, x_mark)?.0)
    }
}
