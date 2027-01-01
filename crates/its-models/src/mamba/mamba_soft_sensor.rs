//! `time_series:soft_sensor:MambaSoftSensor`（支持 `src_key_padding_mask` 与多层绝对位置编码分块）。

use std::collections::BTreeSet;

use candle_core::{Device, Tensor};
use its_nn::mamba::{LayerNorm, MambaBlock, MambaBlockConfig, sinusoidal_pe_l1d};
use its_nn::tensor_ops::linear_nd_f32;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    InitSpec, MAMBA_SOFT_ID, MambaError, MambaErrorKind, MambaModel, NamedTensors,
    add_mamba_block_keys, auto_dt_rank, check_exact_keys, init_mamba_block_params,
    insert_layernorm_params, insert_mamba_block_params, load_layernorm, load_mamba_block,
    require_f32, tensor_err,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MambaSoftSensorConfig {
    pub in_channels: usize,
    pub d_model: usize,
    pub num_mamba_layers: usize,
    pub out_features: usize,
    pub dropout: f64,
    pub max_len: usize,
    pub d_state: usize,
    pub d_conv: usize,
    pub expand: usize,
    /// `"auto"` 或正整数。
    pub dt_rank: Value,
    pub conv_bias: bool,
    pub bias: bool,
}

impl MambaSoftSensorConfig {
    pub fn resolved_dt_rank(&self) -> Result<usize, MambaError> {
        match &self.dt_rank {
            Value::String(s) if s == "auto" => Ok(auto_dt_rank(self.d_model)),
            Value::Number(n) => n
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or_else(|| {
                    MambaError::new(
                        MambaErrorKind::InvalidConfig,
                        "dt_rank",
                        MAMBA_SOFT_ID,
                        "dt_rank 须为 \"auto\" 或正整数",
                    )
                }),
            _ => Err(MambaError::new(
                MambaErrorKind::InvalidConfig,
                "dt_rank",
                MAMBA_SOFT_ID,
                "dt_rank 须为 \"auto\" 或正整数",
            )),
        }
    }

    pub fn validate(&self) -> Result<(), MambaError> {
        if self.in_channels == 0
            || self.d_model == 0
            || self.d_model % 2 != 0
            || self.num_mamba_layers == 0
            || self.out_features == 0
            || self.max_len == 0
            || self.d_state == 0
            || self.d_conv == 0
            || self.expand == 0
        {
            return Err(MambaError::new(
                MambaErrorKind::InvalidConfig,
                "config",
                MAMBA_SOFT_ID,
                "MambaSoftSensor 维度配置非法",
            ));
        }
        if !self.dropout.is_finite() || self.dropout != 0.0 {
            return Err(MambaError::new(
                MambaErrorKind::InvalidConfig,
                "dropout",
                MAMBA_SOFT_ID,
                "当前 CPU 参考仅支持 dropout=0.0",
            ));
        }
        let _ = self.resolved_dt_rank()?;
        Ok(())
    }

    pub fn block_config(&self) -> Result<MambaBlockConfig, MambaError> {
        Ok(MambaBlockConfig {
            d_model: self.d_model,
            d_state: self.d_state,
            d_conv: self.d_conv,
            expand: self.expand,
            dt_rank: self.resolved_dt_rank()?,
            conv_bias: self.conv_bias,
            bias: self.bias,
        })
    }
}

pub struct SoftSensorIntermediates {
    pub layer_outputs: Vec<Tensor>,
    pub final_norm_out: Tensor,
    pub pooled_out: Tensor,
    pub output: Tensor,
}

#[derive(Clone, Debug)]
pub struct MambaSoftSensor {
    pub config: MambaSoftSensorConfig,
    pub input_embedding_weight: Tensor,
    pub input_embedding_bias: Tensor,
    pub pe: Tensor,
    pub mamba_layers: Vec<MambaBlock>,
    pub norms: Vec<LayerNorm>,
    pub final_norm: LayerNorm,
    pub output_layer_weight: Tensor,
    pub output_layer_bias: Tensor,
}

impl MambaSoftSensor {
    pub fn init(
        config: MambaSoftSensorConfig,
        spec: &InitSpec,
        seed: u64,
    ) -> Result<Self, MambaError> {
        config.validate()?;
        spec.validate(MAMBA_SOFT_ID)?;
        let bcfg = config.block_config()?;
        let mut params = NamedTensors::new();
        params.insert(
            "input_embedding.weight".into(),
            spec.gen_tensor(
                seed,
                "input_embedding.weight",
                &[config.d_model, config.in_channels],
                MAMBA_SOFT_ID,
            )?,
        );
        params.insert(
            "input_embedding.bias".into(),
            spec.gen_tensor(
                seed,
                "input_embedding.bias",
                &[config.d_model],
                MAMBA_SOFT_ID,
            )?,
        );
        for i in 0..config.num_mamba_layers {
            init_mamba_block_params(
                spec,
                seed,
                &format!("mamba_layers.{i}"),
                &bcfg,
                &mut params,
                MAMBA_SOFT_ID,
            )?;
            let nw = format!("norms.{i}.weight");
            let nb = format!("norms.{i}.bias");
            params.insert(
                nw.clone(),
                spec.gen_tensor(seed, &nw, &[config.d_model], MAMBA_SOFT_ID)?,
            );
            params.insert(
                nb.clone(),
                spec.gen_tensor(seed, &nb, &[config.d_model], MAMBA_SOFT_ID)?,
            );
        }
        params.insert(
            "final_norm.weight".into(),
            spec.gen_tensor(seed, "final_norm.weight", &[config.d_model], MAMBA_SOFT_ID)?,
        );
        params.insert(
            "final_norm.bias".into(),
            spec.gen_tensor(seed, "final_norm.bias", &[config.d_model], MAMBA_SOFT_ID)?,
        );
        params.insert(
            "output_layer.weight".into(),
            spec.gen_tensor(
                seed,
                "output_layer.weight",
                &[config.out_features, config.d_model],
                MAMBA_SOFT_ID,
            )?,
        );
        params.insert(
            "output_layer.bias".into(),
            spec.gen_tensor(
                seed,
                "output_layer.bias",
                &[config.out_features],
                MAMBA_SOFT_ID,
            )?,
        );
        Self::from_state(config, &params, None)
    }

    pub fn from_state(
        config: MambaSoftSensorConfig,
        params: &NamedTensors,
        buffers: Option<&NamedTensors>,
    ) -> Result<Self, MambaError> {
        config.validate()?;
        let bcfg = config.block_config()?;
        let mut expected = BTreeSet::new();
        expected.insert("input_embedding.weight".into());
        expected.insert("input_embedding.bias".into());
        for i in 0..config.num_mamba_layers {
            add_mamba_block_keys(&format!("mamba_layers.{i}"), &bcfg, &mut expected);
            expected.insert(format!("norms.{i}.weight"));
            expected.insert(format!("norms.{i}.bias"));
        }
        expected.insert("final_norm.weight".into());
        expected.insert("final_norm.bias".into());
        expected.insert("output_layer.weight".into());
        expected.insert("output_layer.bias".into());
        check_exact_keys(params, &expected, MAMBA_SOFT_ID)?;

        let pe = match buffers {
            Some(buf) => {
                let expected_bufs = BTreeSet::from(["pos_encoder.pe".to_owned()]);
                check_exact_keys(buf, &expected_bufs, MAMBA_SOFT_ID)?;
                require_f32(
                    buf,
                    "pos_encoder.pe",
                    &[config.max_len, 1, config.d_model],
                    MAMBA_SOFT_ID,
                )?
            }
            None => sinusoidal_pe_l1d(config.max_len, config.d_model, &Device::Cpu)
                .map_err(|e| tensor_err(MAMBA_SOFT_ID, "pos_encoder.pe", e))?,
        };
        let mut mamba_layers = Vec::with_capacity(config.num_mamba_layers);
        let mut norms = Vec::with_capacity(config.num_mamba_layers);
        for i in 0..config.num_mamba_layers {
            mamba_layers.push(load_mamba_block(
                &format!("mamba_layers.{i}"),
                &bcfg,
                params,
                MAMBA_SOFT_ID,
            )?);
            norms.push(load_layernorm(
                &format!("norms.{i}"),
                config.d_model,
                params,
                MAMBA_SOFT_ID,
            )?);
        }
        Ok(Self {
            input_embedding_weight: require_f32(
                params,
                "input_embedding.weight",
                &[config.d_model, config.in_channels],
                MAMBA_SOFT_ID,
            )?,
            input_embedding_bias: require_f32(
                params,
                "input_embedding.bias",
                &[config.d_model],
                MAMBA_SOFT_ID,
            )?,
            pe,
            mamba_layers,
            norms,
            final_norm: load_layernorm("final_norm", config.d_model, params, MAMBA_SOFT_ID)?,
            output_layer_weight: require_f32(
                params,
                "output_layer.weight",
                &[config.out_features, config.d_model],
                MAMBA_SOFT_ID,
            )?,
            output_layer_bias: require_f32(
                params,
                "output_layer.bias",
                &[config.out_features],
                MAMBA_SOFT_ID,
            )?,
            config,
        })
    }

    pub fn forward_detailed(
        &self,
        src: &Tensor,
        padding_mask: Option<&[Vec<bool>]>,
    ) -> Result<SoftSensorIntermediates, MambaError> {
        let (batch, seq_len, channels) = src
            .dims3()
            .map_err(|e| tensor_err(MAMBA_SOFT_ID, "src", e))?;
        if seq_len == 0 || seq_len > self.config.max_len || channels != self.config.in_channels {
            return Err(MambaError::new(
                MambaErrorKind::InvalidInput,
                "src",
                MAMBA_SOFT_ID,
                "输入序列形状越界或通道数不符",
            ));
        }
        if let Some(mask) = padding_mask {
            if mask.len() != batch || mask.iter().any(|r| r.len() != seq_len) {
                return Err(MambaError::new(
                    MambaErrorKind::InvalidInput,
                    "src_key_padding_mask",
                    MAMBA_SOFT_ID,
                    format!("掩码形状须为 ({batch}, {seq_len})"),
                ));
            }
        }
        let emb = linear_nd_f32(
            src,
            &self.input_embedding_weight,
            Some(&self.input_embedding_bias),
        )
        .map_err(|e| tensor_err(MAMBA_SOFT_ID, "input_embedding", e))?;
        let pe_slice = self
            .pe
            .narrow(0, 0, seq_len)
            .and_then(|t| t.permute((1, 0, 2)))
            .map_err(|e| tensor_err(MAMBA_SOFT_ID, "pos_encoder", e))?;
        let mut h = emb
            .broadcast_add(&pe_slice)
            .map_err(|e| tensor_err(MAMBA_SOFT_ID, "pos_add", e))?;
        let mut layer_outputs = Vec::with_capacity(self.mamba_layers.len());
        for (i, (layer, norm)) in self.mamba_layers.iter().zip(&self.norms).enumerate() {
            let xn = norm
                .forward(&h)
                .map_err(|e| tensor_err(MAMBA_SOFT_ID, &format!("norms.{i}"), e))?;
            let m = layer
                .forward(&xn)
                .map_err(|e| tensor_err(MAMBA_SOFT_ID, &format!("mamba_layers.{i}"), e))?;
            h = h
                .add(&m)
                .map_err(|e| tensor_err(MAMBA_SOFT_ID, &format!("residual.{i}"), e))?;
            layer_outputs.push(h.clone());
        }
        let final_norm_out = self
            .final_norm
            .forward(&h)
            .map_err(|e| tensor_err(MAMBA_SOFT_ID, "final_norm", e))?;
        let pooled_out = match padding_mask {
            Some(mask) => {
                let mut keep = Vec::with_capacity(batch * seq_len);
                let mut counts = Vec::with_capacity(batch);
                for row in mask {
                    let mut cnt = 0.0_f32;
                    for &is_pad in row {
                        let k = if is_pad { 0.0_f32 } else { 1.0_f32 };
                        keep.push(k);
                        cnt += k;
                    }
                    counts.push(cnt.max(1.0_f32));
                }
                let keep_t = Tensor::from_vec(keep, (batch, seq_len, 1), src.device())
                    .map_err(|e| tensor_err(MAMBA_SOFT_ID, "mask", e))?;
                let cnt_t = Tensor::from_vec(counts, (batch, 1), src.device())
                    .map_err(|e| tensor_err(MAMBA_SOFT_ID, "mask_count", e))?;
                final_norm_out
                    .broadcast_mul(&keep_t)
                    .and_then(|t| t.sum(1))
                    .and_then(|t| t.broadcast_div(&cnt_t))
                    .map_err(|e| tensor_err(MAMBA_SOFT_ID, "masked_pool", e))?
            }
            None => final_norm_out
                .mean(1)
                .map_err(|e| tensor_err(MAMBA_SOFT_ID, "mean_pool", e))?,
        };
        let output = linear_nd_f32(
            &pooled_out,
            &self.output_layer_weight,
            Some(&self.output_layer_bias),
        )
        .map_err(|e| tensor_err(MAMBA_SOFT_ID, "output_layer", e))?;
        Ok(SoftSensorIntermediates {
            layer_outputs,
            final_norm_out,
            pooled_out,
            output,
        })
    }

    pub fn forward_stack_with_state(
        &self,
        src: &Tensor,
        pos_offset: usize,
        states: Option<&[(Tensor, Tensor)]>,
    ) -> Result<(Tensor, Vec<(Tensor, Tensor)>), MambaError> {
        let (_b, seq_len, _c) = src
            .dims3()
            .map_err(|e| tensor_err(MAMBA_SOFT_ID, "src", e))?;
        if seq_len == 0 {
            return Err(MambaError::new(
                MambaErrorKind::InvalidInput,
                "src",
                MAMBA_SOFT_ID,
                "输入序列长度必须大于 0",
            ));
        }
        if let Some(st) = states
            && st.len() != self.mamba_layers.len()
        {
            return Err(MambaError::new(
                MambaErrorKind::InvalidInput,
                "states",
                MAMBA_SOFT_ID,
                "层状态数量与模型层数不符",
            ));
        }
        if pos_offset.saturating_add(seq_len) > self.config.max_len {
            return Err(MambaError::new(
                MambaErrorKind::InvalidInput,
                "pos_offset",
                MAMBA_SOFT_ID,
                "位置编码偏移越界",
            ));
        }
        let emb = linear_nd_f32(
            src,
            &self.input_embedding_weight,
            Some(&self.input_embedding_bias),
        )
        .map_err(|e| tensor_err(MAMBA_SOFT_ID, "input_embedding", e))?;
        let pe = self
            .pe
            .narrow(0, pos_offset, seq_len)
            .and_then(|t| t.permute((1, 0, 2)))
            .map_err(|e| tensor_err(MAMBA_SOFT_ID, "pos_encoder", e))?;
        let mut h = emb
            .broadcast_add(&pe)
            .map_err(|e| tensor_err(MAMBA_SOFT_ID, "pos_add", e))?;
        let mut out_states = Vec::with_capacity(self.mamba_layers.len());
        for (i, (layer, norm)) in self.mamba_layers.iter().zip(&self.norms).enumerate() {
            let (c_in, s_in) = match states {
                Some(st) => {
                    let pair = st.get(i).ok_or_else(|| {
                        MambaError::new(
                            MambaErrorKind::InvalidInput,
                            "states",
                            MAMBA_SOFT_ID,
                            "层状态数量不足",
                        )
                    })?;
                    (Some(&pair.0), Some(&pair.1))
                }
                None => (None, None),
            };
            let xn = norm
                .forward(&h)
                .map_err(|e| tensor_err(MAMBA_SOFT_ID, &format!("norms.{i}"), e))?;
            let res = layer
                .forward_with_state(&xn, c_in, s_in, false)
                .map_err(|e| tensor_err(MAMBA_SOFT_ID, &format!("mamba_layers.{i}"), e))?;
            h = h
                .add(&res.out)
                .map_err(|e| tensor_err(MAMBA_SOFT_ID, &format!("res.{i}"), e))?;
            out_states.push((res.conv_state, res.ssm_state));
        }
        Ok((h, out_states))
    }

    pub fn pool_and_head(&self, h: &Tensor) -> Result<Tensor, MambaError> {
        let pooled = self
            .final_norm
            .forward(h)
            .and_then(|t| t.mean(1))
            .map_err(|e| tensor_err(MAMBA_SOFT_ID, "final_norm_pool", e))?;
        linear_nd_f32(
            &pooled,
            &self.output_layer_weight,
            Some(&self.output_layer_bias),
        )
        .map_err(|e| tensor_err(MAMBA_SOFT_ID, "output_layer", e))
    }

    pub fn predict_with_mask(
        &self,
        src: &Tensor,
        padding_mask: Option<&[Vec<bool>]>,
    ) -> Result<Tensor, MambaError> {
        Ok(self.forward_detailed(src, padding_mask)?.output)
    }
}

impl MambaModel for MambaSoftSensor {
    fn id(&self) -> &'static str {
        MAMBA_SOFT_ID
    }

    fn task(&self) -> &str {
        "soft_sensor"
    }

    fn input_channels(&self) -> usize {
        self.config.in_channels
    }

    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        out.insert(
            "input_embedding.weight".into(),
            self.input_embedding_weight.clone(),
        );
        out.insert(
            "input_embedding.bias".into(),
            self.input_embedding_bias.clone(),
        );
        for (i, (layer, norm)) in self.mamba_layers.iter().zip(&self.norms).enumerate() {
            insert_mamba_block_params(&format!("mamba_layers.{i}"), layer, &mut out);
            insert_layernorm_params(&format!("norms.{i}"), norm, &mut out);
        }
        insert_layernorm_params("final_norm", &self.final_norm, &mut out);
        out.insert(
            "output_layer.weight".into(),
            self.output_layer_weight.clone(),
        );
        out.insert("output_layer.bias".into(), self.output_layer_bias.clone());
        out
    }

    fn f32_buffers(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        out.insert("pos_encoder.pe".into(), self.pe.clone());
        out
    }

    fn config_json(&self) -> Result<Value, MambaError> {
        serde_json::to_value(&self.config).map_err(|_| {
            MambaError::new(
                MambaErrorKind::InvalidConfig,
                "config",
                MAMBA_SOFT_ID,
                "MambaSoftSensor 配置序列化失败",
            )
        })
    }

    fn forward_default(&self, x: &Tensor, _x_mark: Option<&Tensor>) -> Result<Tensor, MambaError> {
        self.predict_with_mask(x, None)
    }
}
