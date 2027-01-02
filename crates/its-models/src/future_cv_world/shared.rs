//! FutureCV 条件世界模型族共享算子：
//! `FcvLinear`、`FcvLayerNorm`、`FcvGru`、`MultiheadAttention`（自注意+交叉注意）、
//! `HybridSequenceMixer`（方案 A Mamba / GRU / FFN）与 `LightweightMoEBlock`。

use std::collections::BTreeSet;

use candle_core::{DType, Device, Tensor};
pub use its_nn::mamba::{MambaBlock, MambaBlockConfig};
use its_nn::tensor_ops::{linear_nd_f32, sigmoid_f32, softmax_last_dim_f32};

use crate::graph_lf_world::lfcond_shared::layer_norm_last_dim;

use super::{
    FutureCvInitSpec, FutureCvWorldError, FutureCvWorldErrorKind, NamedTensors, require_f32,
    tensor_err,
};

/// 末维 LayerNorm 封装（权重键 `{prefix}.weight` / `{prefix}.bias`）。
#[derive(Clone, Debug)]
pub struct FcvLayerNorm {
    pub dim: usize,
    pub eps: f64,
    pub weight: Tensor,
    pub bias: Tensor,
}

impl FcvLayerNorm {
    pub fn add_keys(prefix: &str, expected: &mut BTreeSet<String>) {
        expected.insert(format!("{prefix}.weight"));
        expected.insert(format!("{prefix}.bias"));
    }

    pub fn init_params(
        spec: &FutureCvInitSpec,
        seed: u64,
        prefix: &str,
        dim: usize,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), FutureCvWorldError> {
        let wk = format!("{prefix}.weight");
        let bk = format!("{prefix}.bias");
        out.insert(wk.clone(), spec.gen_tensor(seed, &wk, &[dim], origin)?);
        out.insert(bk.clone(), spec.gen_tensor(seed, &bk, &[dim], origin)?);
        Ok(())
    }

    pub fn from_named(
        prefix: &str,
        dim: usize,
        eps: f64,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, FutureCvWorldError> {
        Ok(Self {
            dim,
            eps,
            weight: require_f32(params, &format!("{prefix}.weight"), &[dim], origin)?,
            bias: require_f32(params, &format!("{prefix}.bias"), &[dim], origin)?,
        })
    }

    pub fn insert_params(&self, prefix: &str, out: &mut NamedTensors) {
        out.insert(format!("{prefix}.weight"), self.weight.clone());
        out.insert(format!("{prefix}.bias"), self.bias.clone());
    }

    pub fn forward(
        &self,
        x: &Tensor,
        origin: &str,
        field: &str,
    ) -> Result<Tensor, FutureCvWorldError> {
        layer_norm_last_dim(x, &self.weight, &self.bias, self.eps, origin, field)
            .map_err(FutureCvWorldError::from)
    }
}

/// 末维带偏置线性层（权重键 `{prefix}.weight` / `{prefix}.bias`）。
#[derive(Clone, Debug)]
pub struct FcvLinear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: Tensor,
    pub bias: Tensor,
}

impl FcvLinear {
    pub fn add_keys(prefix: &str, expected: &mut BTreeSet<String>) {
        expected.insert(format!("{prefix}.weight"));
        expected.insert(format!("{prefix}.bias"));
    }

    pub fn init_params(
        spec: &FutureCvInitSpec,
        seed: u64,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), FutureCvWorldError> {
        let wk = format!("{prefix}.weight");
        let bk = format!("{prefix}.bias");
        out.insert(
            wk.clone(),
            spec.gen_tensor(seed, &wk, &[out_dim, in_dim], origin)?,
        );
        out.insert(bk.clone(), spec.gen_tensor(seed, &bk, &[out_dim], origin)?);
        Ok(())
    }

    pub fn init_zeros(
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), FutureCvWorldError> {
        let dev = &Device::Cpu;
        out.insert(
            format!("{prefix}.weight"),
            Tensor::zeros((out_dim, in_dim), DType::F32, dev)
                .map_err(|e| tensor_err(origin, prefix, e))?,
        );
        out.insert(
            format!("{prefix}.bias"),
            Tensor::zeros(out_dim, DType::F32, dev).map_err(|e| tensor_err(origin, prefix, e))?,
        );
        Ok(())
    }

    pub fn from_named(
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, FutureCvWorldError> {
        Ok(Self {
            in_dim,
            out_dim,
            weight: require_f32(
                params,
                &format!("{prefix}.weight"),
                &[out_dim, in_dim],
                origin,
            )?,
            bias: require_f32(params, &format!("{prefix}.bias"), &[out_dim], origin)?,
        })
    }

    pub fn insert_params(&self, prefix: &str, out: &mut NamedTensors) {
        out.insert(format!("{prefix}.weight"), self.weight.clone());
        out.insert(format!("{prefix}.bias"), self.bias.clone());
    }

    pub fn forward(
        &self,
        x: &Tensor,
        origin: &str,
        field: &str,
    ) -> Result<Tensor, FutureCvWorldError> {
        linear_nd_f32(x, &self.weight, Some(&self.bias)).map_err(|e| tensor_err(origin, field, e))
    }
}

/// 单层 PyTorch 精确对齐 GRU（`num_layers=1, batch_first=True`），同时支持返回完整序列与末步隐状态。
#[derive(Clone, Debug)]
pub struct FcvGru {
    pub input_size: usize,
    pub hidden_size: usize,
    pub weight_ih_l0: Tensor,
    pub weight_hh_l0: Tensor,
    pub bias_ih_l0: Tensor,
    pub bias_hh_l0: Tensor,
}

impl FcvGru {
    pub fn add_keys(prefix: &str, expected: &mut BTreeSet<String>) {
        expected.insert(format!("{prefix}.weight_ih_l0"));
        expected.insert(format!("{prefix}.weight_hh_l0"));
        expected.insert(format!("{prefix}.bias_ih_l0"));
        expected.insert(format!("{prefix}.bias_hh_l0"));
    }

    pub fn init_params(
        spec: &FutureCvInitSpec,
        seed: u64,
        prefix: &str,
        input_size: usize,
        hidden_size: usize,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), FutureCvWorldError> {
        let g = hidden_size.checked_mul(3).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                prefix,
                origin,
                "GRU 门控维度溢出",
            )
        })?;
        for (suffix, shape) in [
            ("weight_ih_l0", vec![g, input_size]),
            ("weight_hh_l0", vec![g, hidden_size]),
            ("bias_ih_l0", vec![g]),
            ("bias_hh_l0", vec![g]),
        ] {
            let k = format!("{prefix}.{suffix}");
            out.insert(k.clone(), spec.gen_tensor(seed, &k, &shape, origin)?);
        }
        Ok(())
    }

    pub fn from_named(
        prefix: &str,
        input_size: usize,
        hidden_size: usize,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, FutureCvWorldError> {
        let g = hidden_size.checked_mul(3).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                prefix,
                origin,
                "GRU 门控维度溢出",
            )
        })?;
        Ok(Self {
            input_size,
            hidden_size,
            weight_ih_l0: require_f32(
                params,
                &format!("{prefix}.weight_ih_l0"),
                &[g, input_size],
                origin,
            )?,
            weight_hh_l0: require_f32(
                params,
                &format!("{prefix}.weight_hh_l0"),
                &[g, hidden_size],
                origin,
            )?,
            bias_ih_l0: require_f32(params, &format!("{prefix}.bias_ih_l0"), &[g], origin)?,
            bias_hh_l0: require_f32(params, &format!("{prefix}.bias_hh_l0"), &[g], origin)?,
        })
    }

    pub fn insert_params(&self, prefix: &str, out: &mut NamedTensors) {
        out.insert(format!("{prefix}.weight_ih_l0"), self.weight_ih_l0.clone());
        out.insert(format!("{prefix}.weight_hh_l0"), self.weight_hh_l0.clone());
        out.insert(format!("{prefix}.bias_ih_l0"), self.bias_ih_l0.clone());
        out.insert(format!("{prefix}.bias_hh_l0"), self.bias_hh_l0.clone());
    }

    /// 输入 `[B, T, input_size]`，返回 `(output: [B, T, hidden_size], last_hidden: [B, hidden_size])`。
    pub fn forward_seq(
        &self,
        x_seq: &Tensor,
        origin: &str,
        field: &str,
    ) -> Result<(Tensor, Tensor), FutureCvWorldError> {
        let (batch, seq_len, feat) = x_seq.dims3().map_err(|e| tensor_err(origin, field, e))?;
        if feat != self.input_size || seq_len == 0 {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                field,
                origin,
                "GRU 输入形状非法或时间步为空",
            ));
        }
        let h_dim = self.hidden_size;
        let gi_all = linear_nd_f32(x_seq, &self.weight_ih_l0, Some(&self.bias_ih_l0))
            .map_err(|e| tensor_err(origin, field, e))?;
        let mut h = Tensor::zeros((batch, h_dim), DType::F32, x_seq.device())
            .map_err(|e| tensor_err(origin, field, e))?;
        let mut steps = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let gi = gi_all
                .narrow(1, t, 1)
                .and_then(|v| v.squeeze(1))
                .and_then(|v| v.contiguous())
                .map_err(|e| tensor_err(origin, field, e))?;
            let gh = linear_nd_f32(&h, &self.weight_hh_l0, Some(&self.bias_hh_l0))
                .map_err(|e| tensor_err(origin, field, e))?;
            let gi_r = gi
                .narrow(1, 0, h_dim)
                .map_err(|e| tensor_err(origin, field, e))?;
            let gi_z = gi
                .narrow(1, h_dim, h_dim)
                .map_err(|e| tensor_err(origin, field, e))?;
            let gi_n = gi
                .narrow(1, 2 * h_dim, h_dim)
                .map_err(|e| tensor_err(origin, field, e))?;
            let gh_r = gh
                .narrow(1, 0, h_dim)
                .map_err(|e| tensor_err(origin, field, e))?;
            let gh_z = gh
                .narrow(1, h_dim, h_dim)
                .map_err(|e| tensor_err(origin, field, e))?;
            let gh_n = gh
                .narrow(1, 2 * h_dim, h_dim)
                .map_err(|e| tensor_err(origin, field, e))?;
            let r = gi_r
                .add(&gh_r)
                .and_then(|v| sigmoid_f32(&v))
                .map_err(|e| tensor_err(origin, field, e))?;
            let z = gi_z
                .add(&gh_z)
                .and_then(|v| sigmoid_f32(&v))
                .map_err(|e| tensor_err(origin, field, e))?;
            let n = r
                .mul(&gh_n)
                .and_then(|v| gi_n.add(&v))
                .and_then(|v| v.tanh())
                .map_err(|e| tensor_err(origin, field, e))?;
            let one_minus_z = z
                .affine(-1.0, 1.0)
                .map_err(|e| tensor_err(origin, field, e))?;
            h = one_minus_z
                .mul(&n)
                .and_then(|a| z.mul(&h).and_then(|b| a.add(&b)))
                .map_err(|e| tensor_err(origin, field, e))?;
            steps.push(h.unsqueeze(1).map_err(|e| tensor_err(origin, field, e))?);
        }
        let seq_out = Tensor::cat(&steps, 1).map_err(|e| tensor_err(origin, field, e))?;
        Ok((seq_out, h))
    }
}

/// 精确对齐 PyTorch `nn.MultiheadAttention(d_model, num_heads, dropout=0.0, batch_first=True)`
/// 的多头注意力，同时支持自注意力（`q == k == v`）与交叉注意力（`L_q != L_k`）。
#[derive(Clone, Debug)]
pub struct MultiheadAttention {
    pub d_model: usize,
    pub num_heads: usize,
    pub in_proj_weight: Tensor,
    pub in_proj_bias: Tensor,
    pub out_proj_weight: Tensor,
    pub out_proj_bias: Tensor,
}

impl MultiheadAttention {
    pub fn add_keys(prefix: &str, expected: &mut BTreeSet<String>) {
        expected.insert(format!("{prefix}.in_proj_weight"));
        expected.insert(format!("{prefix}.in_proj_bias"));
        expected.insert(format!("{prefix}.out_proj.weight"));
        expected.insert(format!("{prefix}.out_proj.bias"));
    }

    pub fn init_params(
        spec: &FutureCvInitSpec,
        seed: u64,
        prefix: &str,
        d_model: usize,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), FutureCvWorldError> {
        let three_d = d_model.checked_mul(3).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                prefix,
                origin,
                "MultiheadAttention 维度溢出",
            )
        })?;
        for (suffix, shape) in [
            ("in_proj_weight", vec![three_d, d_model]),
            ("in_proj_bias", vec![three_d]),
            ("out_proj.weight", vec![d_model, d_model]),
            ("out_proj.bias", vec![d_model]),
        ] {
            let k = format!("{prefix}.{suffix}");
            out.insert(k.clone(), spec.gen_tensor(seed, &k, &shape, origin)?);
        }
        Ok(())
    }

    pub fn from_named(
        prefix: &str,
        d_model: usize,
        num_heads: usize,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, FutureCvWorldError> {
        if num_heads == 0 || d_model == 0 || !d_model.is_multiple_of(num_heads) {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                prefix,
                origin,
                "MultiheadAttention 的 d_model 须为正且能被 num_heads 整除",
            ));
        }
        let three_d = d_model.checked_mul(3).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                prefix,
                origin,
                "MultiheadAttention 维度溢出",
            )
        })?;
        Ok(Self {
            d_model,
            num_heads,
            in_proj_weight: require_f32(
                params,
                &format!("{prefix}.in_proj_weight"),
                &[three_d, d_model],
                origin,
            )?,
            in_proj_bias: require_f32(
                params,
                &format!("{prefix}.in_proj_bias"),
                &[three_d],
                origin,
            )?,
            out_proj_weight: require_f32(
                params,
                &format!("{prefix}.out_proj.weight"),
                &[d_model, d_model],
                origin,
            )?,
            out_proj_bias: require_f32(
                params,
                &format!("{prefix}.out_proj.bias"),
                &[d_model],
                origin,
            )?,
        })
    }

    pub fn insert_params(&self, prefix: &str, out: &mut NamedTensors) {
        out.insert(
            format!("{prefix}.in_proj_weight"),
            self.in_proj_weight.clone(),
        );
        out.insert(format!("{prefix}.in_proj_bias"), self.in_proj_bias.clone());
        out.insert(
            format!("{prefix}.out_proj.weight"),
            self.out_proj_weight.clone(),
        );
        out.insert(
            format!("{prefix}.out_proj.bias"),
            self.out_proj_bias.clone(),
        );
    }

    /// 输入 `query: [B, L_q, D]`、`key: [B, L_k, D]`、`value: [B, L_k, D]`，输出 `[B, L_q, D]`。
    pub fn forward(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        origin: &str,
        field: &str,
    ) -> Result<Tensor, FutureCvWorldError> {
        let (batch, l_q, d_q) = query.dims3().map_err(|e| tensor_err(origin, field, e))?;
        let (b_k, l_k, d_k) = key.dims3().map_err(|e| tensor_err(origin, field, e))?;
        let (b_v, l_v, d_v) = value.dims3().map_err(|e| tensor_err(origin, field, e))?;
        if batch != b_k
            || batch != b_v
            || l_k != l_v
            || d_q != self.d_model
            || d_k != self.d_model
            || d_v != self.d_model
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                field,
                origin,
                "MultiheadAttention Q/K/V 维度不匹配",
            ));
        }
        let d = self.d_model;
        if self.num_heads == 0 || d == 0 || !d.is_multiple_of(self.num_heads) {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                field,
                origin,
                "MultiheadAttention 要求 d_model > 0、num_heads > 0 且 d_model 可被 num_heads 整除",
            ));
        }
        let head_dim = d / self.num_heads;
        let w_q = self
            .in_proj_weight
            .narrow(0, 0, d)
            .map_err(|e| tensor_err(origin, field, e))?;
        let w_k = self
            .in_proj_weight
            .narrow(0, d, d)
            .map_err(|e| tensor_err(origin, field, e))?;
        let w_v = self
            .in_proj_weight
            .narrow(0, 2 * d, d)
            .map_err(|e| tensor_err(origin, field, e))?;
        let b_q = self
            .in_proj_bias
            .narrow(0, 0, d)
            .map_err(|e| tensor_err(origin, field, e))?;
        let b_k = self
            .in_proj_bias
            .narrow(0, d, d)
            .map_err(|e| tensor_err(origin, field, e))?;
        let b_v = self
            .in_proj_bias
            .narrow(0, 2 * d, d)
            .map_err(|e| tensor_err(origin, field, e))?;

        let q = linear_nd_f32(query, &w_q, Some(&b_q))
            .and_then(|t| t.reshape((batch, l_q, self.num_heads, head_dim)))
            .and_then(|t| t.permute((0, 2, 1, 3)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, field, e))?;
        let k = linear_nd_f32(key, &w_k, Some(&b_k))
            .and_then(|t| t.reshape((batch, l_k, self.num_heads, head_dim)))
            .and_then(|t| t.permute((0, 2, 1, 3)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, field, e))?;
        let v = linear_nd_f32(value, &w_v, Some(&b_v))
            .and_then(|t| t.reshape((batch, l_k, self.num_heads, head_dim)))
            .and_then(|t| t.permute((0, 2, 1, 3)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, field, e))?;

        let scale = 1.0 / (head_dim as f64).sqrt();
        let scores = q
            .matmul(
                &k.transpose(2, 3)
                    .and_then(|t| t.contiguous())
                    .map_err(|e| tensor_err(origin, field, e))?,
            )
            .and_then(|t| t.affine(scale, 0.0))
            .map_err(|e| tensor_err(origin, field, e))?;
        let attn = softmax_last_dim_f32(&scores).map_err(|e| tensor_err(origin, field, e))?;
        let attended = attn
            .matmul(&v)
            .and_then(|t| t.permute((0, 2, 1, 3)))
            .and_then(|t| t.contiguous())
            .and_then(|t| t.reshape((batch, l_q, d)))
            .map_err(|e| tensor_err(origin, field, e))?;
        linear_nd_f32(&attended, &self.out_proj_weight, Some(&self.out_proj_bias))
            .map_err(|e| tensor_err(origin, field, e))
    }

    pub fn forward_self(
        &self,
        x: &Tensor,
        origin: &str,
        field: &str,
    ) -> Result<Tensor, FutureCvWorldError> {
        self.forward(x, x, x, origin, field)
    }
}

/// 按 `FutureCvInitSpec` 初始化方案 A `MambaBlock` 参数。
pub fn init_mamba_block_fcv(
    spec: &FutureCvInitSpec,
    seed: u64,
    prefix: &str,
    cfg: &MambaBlockConfig,
    out: &mut NamedTensors,
    origin: &str,
) -> Result<(), FutureCvWorldError> {
    cfg.validate().map_err(|e| tensor_err(origin, prefix, e))?;
    let di = cfg.d_inner().map_err(|e| tensor_err(origin, prefix, e))?;
    let mut put = |suffix: &str, shape: &[usize]| -> Result<(), FutureCvWorldError> {
        let key = format!("{prefix}.{suffix}");
        out.insert(key.clone(), spec.gen_tensor(seed, &key, shape, origin)?);
        Ok(())
    };
    put("in_proj.weight", &[di * 2, cfg.d_model])?;
    if cfg.bias {
        put("in_proj.bias", &[di * 2])?;
    }
    put("conv1d.weight", &[di, 1, cfg.d_conv])?;
    if cfg.conv_bias {
        put("conv1d.bias", &[di])?;
    }
    put("x_proj.weight", &[cfg.dt_rank + cfg.d_state * 2, di])?;
    put("dt_proj.weight", &[di, cfg.dt_rank])?;
    put("dt_proj.bias", &[di])?;
    put("A_log", &[di, cfg.d_state])?;
    put("D", &[di])?;
    put("out_proj.weight", &[cfg.d_model, di])?;
    if cfg.bias {
        put("out_proj.bias", &[cfg.d_model])?;
    }
    Ok(())
}

/// 构造 `mamba_ssm.Mamba(d_model, d_state, d_conv, expand)` 默认配置（`bias=false, conv_bias=true`）。
pub fn default_mamba_block_cfg(
    d_model: usize,
    d_state: usize,
    d_conv: usize,
    expand: usize,
) -> MambaBlockConfig {
    let dt_rank = d_model.div_ceil(16).max(1);
    MambaBlockConfig {
        d_model,
        d_state,
        d_conv,
        expand,
        dt_rank,
        bias: false,
        conv_bias: true,
    }
}

/// 可配置序列混合器（对齐上游 `FutureCVCondMambaMoEWorld.HybridSequenceMixer`）。
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SequenceMixerType {
    Auto,
    Mamba,
    Gru,
    Ffn,
}

impl SequenceMixerType {
    pub fn parse(raw: &str, field: &str, origin: &str) -> Result<Self, FutureCvWorldError> {
        let trimmed = raw.trim().to_ascii_lowercase();
        let norm = if trimmed.is_empty() {
            "auto"
        } else {
            trimmed.as_str()
        };
        match norm {
            "auto" => Ok(Self::Auto),
            "mamba" => Ok(Self::Mamba),
            "gru" => Ok(Self::Gru),
            "ffn" => Ok(Self::Ffn),
            _ => Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                field,
                origin,
                "invalid_sequence_mixer_type",
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Mamba => "mamba",
            Self::Gru => "gru",
            Self::Ffn => "ffn",
        }
    }
}

#[derive(Clone, Debug)]
pub struct HybridSequenceMixer {
    pub d_model: usize,
    pub d_state: usize,
    pub d_conv: usize,
    pub expand: usize,
    pub mixer_type: SequenceMixerType,
    pub norm: FcvLayerNorm,
    pub mamba: Option<MambaBlock>,
    pub gru: Option<FcvGru>,
    pub ffn_0: Option<FcvLinear>,
    pub ffn_3: Option<FcvLinear>,
}

impl HybridSequenceMixer {
    fn ffn_hidden_dim(d_model: usize, expand: usize) -> usize {
        d_model
            .saturating_mul(expand.max(1))
            .max(d_model.saturating_mul(2))
            .max(32)
    }

    pub fn add_keys(
        prefix: &str,
        d_model: usize,
        d_state: usize,
        d_conv: usize,
        expand: usize,
        mixer_type: SequenceMixerType,
        expected: &mut BTreeSet<String>,
    ) {
        FcvLayerNorm::add_keys(&format!("{prefix}.norm"), expected);
        if matches!(
            mixer_type,
            SequenceMixerType::Auto | SequenceMixerType::Mamba
        ) {
            let mcfg = default_mamba_block_cfg(d_model, d_state, d_conv, expand);
            crate::mamba::add_mamba_block_keys(&format!("{prefix}.mamba"), &mcfg, expected);
        }
        if matches!(mixer_type, SequenceMixerType::Auto | SequenceMixerType::Gru) {
            FcvGru::add_keys(&format!("{prefix}.gru"), expected);
        }
        if mixer_type == SequenceMixerType::Ffn {
            FcvLinear::add_keys(&format!("{prefix}.ffn.0"), expected);
            FcvLinear::add_keys(&format!("{prefix}.ffn.3"), expected);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn init_params(
        spec: &FutureCvInitSpec,
        seed: u64,
        prefix: &str,
        d_model: usize,
        d_state: usize,
        d_conv: usize,
        expand: usize,
        mixer_type: SequenceMixerType,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), FutureCvWorldError> {
        FcvLayerNorm::init_params(spec, seed, &format!("{prefix}.norm"), d_model, out, origin)?;
        if matches!(
            mixer_type,
            SequenceMixerType::Auto | SequenceMixerType::Mamba
        ) {
            let mcfg = default_mamba_block_cfg(d_model, d_state, d_conv, expand);
            init_mamba_block_fcv(spec, seed, &format!("{prefix}.mamba"), &mcfg, out, origin)?;
        }
        if matches!(mixer_type, SequenceMixerType::Auto | SequenceMixerType::Gru) {
            FcvGru::init_params(
                spec,
                seed,
                &format!("{prefix}.gru"),
                d_model,
                d_model,
                out,
                origin,
            )?;
        }
        if mixer_type == SequenceMixerType::Ffn {
            let h = Self::ffn_hidden_dim(d_model, expand);
            FcvLinear::init_params(
                spec,
                seed,
                &format!("{prefix}.ffn.0"),
                d_model,
                h,
                out,
                origin,
            )?;
            FcvLinear::init_params(
                spec,
                seed,
                &format!("{prefix}.ffn.3"),
                h,
                d_model,
                out,
                origin,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_named(
        prefix: &str,
        d_model: usize,
        d_state: usize,
        d_conv: usize,
        expand: usize,
        mixer_type: SequenceMixerType,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, FutureCvWorldError> {
        let norm =
            FcvLayerNorm::from_named(&format!("{prefix}.norm"), d_model, 1e-5, params, origin)?;
        let mamba = if matches!(
            mixer_type,
            SequenceMixerType::Auto | SequenceMixerType::Mamba
        ) {
            let mcfg = default_mamba_block_cfg(d_model, d_state, d_conv, expand);
            Some(
                crate::mamba::load_mamba_block(&format!("{prefix}.mamba"), &mcfg, params, origin)
                    .map_err(FutureCvWorldError::from)?,
            )
        } else {
            None
        };
        let gru = if matches!(mixer_type, SequenceMixerType::Auto | SequenceMixerType::Gru) {
            Some(FcvGru::from_named(
                &format!("{prefix}.gru"),
                d_model,
                d_model,
                params,
                origin,
            )?)
        } else {
            None
        };
        let (ffn_0, ffn_3) = if mixer_type == SequenceMixerType::Ffn {
            let h = Self::ffn_hidden_dim(d_model, expand);
            (
                Some(FcvLinear::from_named(
                    &format!("{prefix}.ffn.0"),
                    d_model,
                    h,
                    params,
                    origin,
                )?),
                Some(FcvLinear::from_named(
                    &format!("{prefix}.ffn.3"),
                    h,
                    d_model,
                    params,
                    origin,
                )?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            d_model,
            d_state,
            d_conv,
            expand,
            mixer_type,
            norm,
            mamba,
            gru,
            ffn_0,
            ffn_3,
        })
    }

    pub fn insert_params(&self, prefix: &str, out: &mut NamedTensors) {
        self.norm.insert_params(&format!("{prefix}.norm"), out);
        if let Some(m) = &self.mamba {
            crate::mamba::insert_mamba_block_params(&format!("{prefix}.mamba"), m, out);
        }
        if let Some(g) = &self.gru {
            g.insert_params(&format!("{prefix}.gru"), out);
        }
        if let (Some(f0), Some(f3)) = (&self.ffn_0, &self.ffn_3) {
            f0.insert_params(&format!("{prefix}.ffn.0"), out);
            f3.insert_params(&format!("{prefix}.ffn.3"), out);
        }
    }

    /// CPU 前向：与上游一致，`Auto` 在 CPU 上走 `GRU`，`Mamba` 走方案 A `MambaBlock`，`Ffn` 走 2 层 GELU MLP。
    pub fn forward(
        &self,
        x: &Tensor,
        origin: &str,
        field: &str,
    ) -> Result<Tensor, FutureCvWorldError> {
        let x_norm = self.norm.forward(x, origin, field)?;
        let mixed = match self.mixer_type {
            SequenceMixerType::Ffn => {
                let (Some(f0), Some(f3)) = (&self.ffn_0, &self.ffn_3) else {
                    return Err(FutureCvWorldError::new(
                        FutureCvWorldErrorKind::Core,
                        field,
                        origin,
                        "HybridSequenceMixer 缺少 FFN 分支",
                    ));
                };
                let h = f0
                    .forward(&x_norm, origin, field)?
                    .gelu_erf()
                    .map_err(|e| tensor_err(origin, field, e))?;
                f3.forward(&h, origin, field)?
            }
            SequenceMixerType::Gru | SequenceMixerType::Auto => {
                let Some(g) = &self.gru else {
                    return Err(FutureCvWorldError::new(
                        FutureCvWorldErrorKind::Core,
                        field,
                        origin,
                        "HybridSequenceMixer 缺少 GRU 分支",
                    ));
                };
                g.forward_seq(&x_norm, origin, field)?.0
            }
            SequenceMixerType::Mamba => {
                let Some(m) = &self.mamba else {
                    return Err(FutureCvWorldError::new(
                        FutureCvWorldErrorKind::Core,
                        field,
                        origin,
                        "HybridSequenceMixer 缺少 Mamba 分支",
                    ));
                };
                m.forward(&x_norm)
                    .map_err(|e| tensor_err(origin, field, e))?
            }
        };
        x.add(&mixed).map_err(|e| tensor_err(origin, field, e))
    }
}

/// 稀疏 Top-K MoE 模块（精确对齐上游 `FutureCVCondMambaMoEWorld.LightweightMoEBlock`）。
#[derive(Clone, Debug)]
pub struct LightweightMoEOutput {
    pub output: Tensor,
    pub balance_loss: Tensor,
    pub active_fraction: f32,
}

#[derive(Clone, Debug)]
pub struct LightweightMoEBlock {
    pub d_model: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub norm: FcvLayerNorm,
    pub gate: FcvLinear,
    pub experts: Vec<(FcvLinear, FcvLinear)>,
}

impl LightweightMoEBlock {
    fn hidden_dim(d_model: usize) -> usize {
        d_model.saturating_mul(2).max(32)
    }

    pub fn resolved_counts(num_experts: usize, top_k: usize) -> (usize, usize) {
        let ne = num_experts.max(1);
        let tk = top_k.max(1).min(ne);
        (ne, tk)
    }

    pub fn add_keys(prefix: &str, num_experts: usize, expected: &mut BTreeSet<String>) {
        let (ne, _) = Self::resolved_counts(num_experts, 1);
        FcvLayerNorm::add_keys(&format!("{prefix}.norm"), expected);
        FcvLinear::add_keys(&format!("{prefix}.gate"), expected);
        for i in 0..ne {
            FcvLinear::add_keys(&format!("{prefix}.experts.{i}.0"), expected);
            FcvLinear::add_keys(&format!("{prefix}.experts.{i}.3"), expected);
        }
    }

    pub fn init_params(
        spec: &FutureCvInitSpec,
        seed: u64,
        prefix: &str,
        d_model: usize,
        num_experts: usize,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), FutureCvWorldError> {
        let (ne, _) = Self::resolved_counts(num_experts, 1);
        let h = Self::hidden_dim(d_model);
        FcvLayerNorm::init_params(spec, seed, &format!("{prefix}.norm"), d_model, out, origin)?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}.gate"),
            d_model,
            ne,
            out,
            origin,
        )?;
        for i in 0..ne {
            FcvLinear::init_params(
                spec,
                seed,
                &format!("{prefix}.experts.{i}.0"),
                d_model,
                h,
                out,
                origin,
            )?;
            FcvLinear::init_params(
                spec,
                seed,
                &format!("{prefix}.experts.{i}.3"),
                h,
                d_model,
                out,
                origin,
            )?;
        }
        Ok(())
    }

    pub fn from_named(
        prefix: &str,
        d_model: usize,
        num_experts: usize,
        top_k: usize,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, FutureCvWorldError> {
        let (ne, tk) = Self::resolved_counts(num_experts, top_k);
        let h = Self::hidden_dim(d_model);
        let norm =
            FcvLayerNorm::from_named(&format!("{prefix}.norm"), d_model, 1e-5, params, origin)?;
        let gate = FcvLinear::from_named(&format!("{prefix}.gate"), d_model, ne, params, origin)?;
        let mut experts = Vec::with_capacity(ne);
        for i in 0..ne {
            let e0 = FcvLinear::from_named(
                &format!("{prefix}.experts.{i}.0"),
                d_model,
                h,
                params,
                origin,
            )?;
            let e3 = FcvLinear::from_named(
                &format!("{prefix}.experts.{i}.3"),
                h,
                d_model,
                params,
                origin,
            )?;
            experts.push((e0, e3));
        }
        Ok(Self {
            d_model,
            num_experts: ne,
            top_k: tk,
            norm,
            gate,
            experts,
        })
    }

    pub fn insert_params(&self, prefix: &str, out: &mut NamedTensors) {
        self.norm.insert_params(&format!("{prefix}.norm"), out);
        self.gate.insert_params(&format!("{prefix}.gate"), out);
        for (i, (e0, e3)) in self.experts.iter().enumerate() {
            e0.insert_params(&format!("{prefix}.experts.{i}.0"), out);
            e3.insert_params(&format!("{prefix}.experts.{i}.3"), out);
        }
    }

    /// 精确对齐 PyTorch `torch.topk`（同分按最小索引优先）与稀疏 softmax（零 NaN、反向仅沿 top-k 回传）。
    fn build_sparse_gates(
        &self,
        logits: &Tensor,
        origin: &str,
        field: &str,
    ) -> Result<Tensor, FutureCvWorldError> {
        let (batch, seq_len, n_exp) = logits.dims3().map_err(|e| tensor_err(origin, field, e))?;
        if self.top_k == 0 || self.top_k > n_exp || n_exp != self.num_experts {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                field,
                origin,
                "LightweightMoEBlock 要求 0 < top_k <= num_experts 且 logits 末维等于 num_experts",
            ));
        }
        if self.top_k >= self.num_experts {
            return softmax_last_dim_f32(logits).map_err(|e| tensor_err(origin, field, e));
        }
        let bs = batch.checked_mul(seq_len).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                field,
                origin,
                "MoE 门控批次长度乘积溢出",
            )
        })?;
        let total = bs.checked_mul(n_exp).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                field,
                origin,
                "MoE 门控张量元素数溢出",
            )
        })?;
        let vals = logits
            .detach()
            .contiguous()
            .and_then(|t| t.to_vec3::<f32>())
            .map_err(|e| tensor_err(origin, field, e))?;
        let mut mask_vec = vec![0.0_f32; total];
        let mut max_vec = vec![0.0_f32; bs];
        for (b, seq_rows) in vals.iter().enumerate() {
            for (t, row) in seq_rows.iter().enumerate() {
                if row.len() != n_exp {
                    return Err(FutureCvWorldError::new(
                        FutureCvWorldErrorKind::Tensor,
                        field,
                        origin,
                        "MoE 门控行长度与专家数不符",
                    ));
                }
                let mut order: Vec<usize> = (0..n_exp).collect();
                order.sort_by(|&a, &c| {
                    let va = row.get(a).copied().unwrap_or(f32::NEG_INFINITY);
                    let vc = row.get(c).copied().unwrap_or(f32::NEG_INFINITY);
                    vc.total_cmp(&va).then_with(|| a.cmp(&c))
                });
                let top = order.get(..self.top_k).ok_or_else(|| {
                    FutureCvWorldError::new(
                        FutureCvWorldErrorKind::InvalidConfig,
                        field,
                        origin,
                        "MoE top_k 超出专家数范围",
                    )
                })?;
                let row_idx = b
                    .checked_mul(seq_len)
                    .and_then(|v| v.checked_add(t))
                    .ok_or_else(|| {
                        FutureCvWorldError::new(
                            FutureCvWorldErrorKind::InvalidInput,
                            field,
                            origin,
                            "MoE 行下标溢出",
                        )
                    })?;
                let base_idx = row_idx.checked_mul(n_exp).ok_or_else(|| {
                    FutureCvWorldError::new(
                        FutureCvWorldErrorKind::InvalidInput,
                        field,
                        origin,
                        "MoE 掩码偏移溢出",
                    )
                })?;
                let mut row_max = f32::NEG_INFINITY;
                for &idx in top {
                    let v = row.get(idx).copied().ok_or_else(|| {
                        FutureCvWorldError::new(
                            FutureCvWorldErrorKind::Tensor,
                            field,
                            origin,
                            "MoE 专家索引越界",
                        )
                    })?;
                    if v > row_max {
                        row_max = v;
                    }
                    let m_idx = base_idx.checked_add(idx).ok_or_else(|| {
                        FutureCvWorldError::new(
                            FutureCvWorldErrorKind::InvalidInput,
                            field,
                            origin,
                            "MoE 掩码写入下标溢出",
                        )
                    })?;
                    let mask_slot = mask_vec.get_mut(m_idx).ok_or_else(|| {
                        FutureCvWorldError::new(
                            FutureCvWorldErrorKind::Tensor,
                            field,
                            origin,
                            "MoE 掩码写入越界",
                        )
                    })?;
                    *mask_slot = 1.0_f32;
                }
                let max_slot = max_vec.get_mut(row_idx).ok_or_else(|| {
                    FutureCvWorldError::new(
                        FutureCvWorldErrorKind::Tensor,
                        field,
                        origin,
                        "MoE 行最大值写入越界",
                    )
                })?;
                *max_slot = row_max;
            }
        }
        let dev = logits.device();
        let mask = Tensor::from_vec(mask_vec, (batch, seq_len, n_exp), dev)
            .map_err(|e| tensor_err(origin, field, e))?;
        let row_max = Tensor::from_vec(max_vec, (batch, seq_len, 1), dev)
            .map_err(|e| tensor_err(origin, field, e))?;
        let masked_logits = logits
            .broadcast_sub(&row_max)
            .and_then(|v| v.mul(&mask))
            .map_err(|e| tensor_err(origin, field, e))?;
        let exp_masked = masked_logits
            .exp()
            .and_then(|v| v.mul(&mask))
            .map_err(|e| tensor_err(origin, field, e))?;
        let denom = exp_masked
            .sum_keepdim(2)
            .map_err(|e| tensor_err(origin, field, e))?;
        exp_masked
            .broadcast_div(&denom)
            .map_err(|e| tensor_err(origin, field, e))
    }

    pub fn forward(
        &self,
        x: &Tensor,
        origin: &str,
        field: &str,
    ) -> Result<LightweightMoEOutput, FutureCvWorldError> {
        let x_norm = self.norm.forward(x, origin, field)?;
        let logits = self.gate.forward(&x_norm, origin, field)?;
        let gate_scores = self.build_sparse_gates(&logits, origin, field)?;

        let mut exp_outs = Vec::with_capacity(self.experts.len());
        for (e0, e3) in &self.experts {
            let h = e0
                .forward(&x_norm, origin, field)?
                .gelu_erf()
                .map_err(|e| tensor_err(origin, field, e))?;
            exp_outs.push(e3.forward(&h, origin, field)?);
        }
        let stacked = Tensor::stack(&exp_outs, 2).map_err(|e| tensor_err(origin, field, e))?;
        let mixed = stacked
            .broadcast_mul(
                &gate_scores
                    .unsqueeze(3)
                    .map_err(|e| tensor_err(origin, field, e))?,
            )
            .and_then(|t| t.sum(2))
            .map_err(|e| tensor_err(origin, field, e))?;

        let importance = gate_scores
            .mean(0)
            .and_then(|t| t.mean(0))
            .map_err(|e| tensor_err(origin, field, e))?;
        let balance_loss = importance
            .sqr()
            .and_then(|t| t.sum_all())
            .and_then(|t| t.affine(self.num_experts as f64, -1.0))
            .map_err(|e| tensor_err(origin, field, e))?;

        let scores_flat = gate_scores
            .detach()
            .contiguous()
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| tensor_err(origin, field, e))?;
        let active_fraction = if scores_flat.is_empty() {
            0.0_f32
        } else {
            let active = scores_flat.iter().filter(|&&v| v > 0.0_f32).count();
            (active as f32) / (scores_flat.len() as f32)
        };

        let output = x.add(&mixed).map_err(|e| tensor_err(origin, field, e))?;
        Ok(LightweightMoEOutput {
            output,
            balance_loss,
            active_fraction,
        })
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Tensor, Var};

    use super::{
        FutureCvInitSpec, HybridSequenceMixer, LightweightMoEBlock, MultiheadAttention,
        NamedTensors, SequenceMixerType,
    };

    #[test]
    fn multihead_cross_attn_shapes_and_gradients() {
        let spec = FutureCvInitSpec::default();
        let mut params = NamedTensors::new();
        MultiheadAttention::init_params(&spec, 401, "attn", 8, &mut params, "test").unwrap();
        let mha = MultiheadAttention::from_named("attn", 8, 2, &params, "test").unwrap();
        let q =
            Var::from_tensor(&Tensor::ones((2, 4, 8), DType::F32, &Device::Cpu).unwrap()).unwrap();
        let kv =
            Var::from_tensor(&Tensor::ones((2, 12, 8), DType::F32, &Device::Cpu).unwrap()).unwrap();
        let y = mha
            .forward(
                q.as_tensor(),
                kv.as_tensor(),
                kv.as_tensor(),
                "test",
                "attn",
            )
            .unwrap();
        assert_eq!(y.dims(), &[2, 4, 8]);
        let grads = y.sum_all().unwrap().backward().unwrap();
        assert!(grads.get(q.as_tensor()).is_some());
        assert!(grads.get(kv.as_tensor()).is_some());
    }

    #[test]
    fn lightweight_moe_sparse_ties_and_gradients() {
        let spec = FutureCvInitSpec::default();
        let mut params = NamedTensors::new();
        LightweightMoEBlock::init_params(&spec, 401, "moe", 8, 3, &mut params, "test").unwrap();
        // 零门控验证平局按小索引前 top_k=2 选中
        params.insert(
            "moe.gate.weight".into(),
            Tensor::zeros((3, 8), DType::F32, &Device::Cpu).unwrap(),
        );
        params.insert(
            "moe.gate.bias".into(),
            Tensor::zeros(3, DType::F32, &Device::Cpu).unwrap(),
        );
        let moe = LightweightMoEBlock::from_named("moe", 8, 3, 2, &params, "test").unwrap();
        let x = Var::from_tensor(
            &Tensor::from_vec(
                (0..64).map(|i| (i as f32) * 0.05).collect(),
                (2, 4, 8),
                &Device::Cpu,
            )
            .unwrap(),
        )
        .unwrap();
        let out = moe.forward(x.as_tensor(), "test", "moe").unwrap();
        assert_eq!(out.output.dims(), &[2, 4, 8]);
        assert!((out.active_fraction - (2.0 / 3.0)).abs() < 1e-6);
        let grads = out.output.sum_all().unwrap().backward().unwrap();
        assert!(grads.get(x.as_tensor()).is_some());
    }

    #[test]
    fn hybrid_sequence_mixer_supports_mamba_gru_ffn_and_auto() {
        let spec = FutureCvInitSpec::default();
        let x = Tensor::ones((2, 4, 8), DType::F32, &Device::Cpu).unwrap();
        for mt in [
            SequenceMixerType::Mamba,
            SequenceMixerType::Gru,
            SequenceMixerType::Ffn,
            SequenceMixerType::Auto,
        ] {
            let mut params = NamedTensors::new();
            HybridSequenceMixer::init_params(&spec, 401, "m", 8, 4, 2, 2, mt, &mut params, "test")
                .unwrap();
            let mixer =
                HybridSequenceMixer::from_named("m", 8, 4, 2, 2, mt, &params, "test").unwrap();
            let y = mixer.forward(&x, "test", "m").unwrap();
            assert_eq!(y.dims(), &[2, 4, 8]);
        }
    }

    #[test]
    fn mha_and_moe_reject_invalid_heads_and_top_k_without_panicking() {
        use super::FutureCvWorldErrorKind;

        let spec = FutureCvInitSpec::default();
        let mut mha_params = NamedTensors::new();
        MultiheadAttention::init_params(&spec, 401, "attn", 8, &mut mha_params, "test").unwrap();
        let mut mha = MultiheadAttention::from_named("attn", 8, 2, &mha_params, "test").unwrap();
        let q = Tensor::ones((1, 3, 8), DType::F32, &Device::Cpu).unwrap();

        mha.num_heads = 0;
        assert_eq!(
            mha.forward(&q, &q, &q, "test", "attn").unwrap_err().kind,
            FutureCvWorldErrorKind::InvalidConfig
        );
        mha.num_heads = 3;
        assert_eq!(
            mha.forward(&q, &q, &q, "test", "attn").unwrap_err().kind,
            FutureCvWorldErrorKind::InvalidConfig
        );
        mha.d_model = 0;
        mha.num_heads = 2;
        let q_zero = Tensor::ones((1, 3, 0), DType::F32, &Device::Cpu).unwrap();
        assert_eq!(
            mha.forward(&q_zero, &q_zero, &q_zero, "test", "attn")
                .unwrap_err()
                .kind,
            FutureCvWorldErrorKind::InvalidConfig
        );

        let mut moe_params = NamedTensors::new();
        LightweightMoEBlock::init_params(&spec, 401, "moe", 8, 3, &mut moe_params, "test").unwrap();
        let mut moe = LightweightMoEBlock::from_named("moe", 8, 3, 2, &moe_params, "test").unwrap();
        let x = Tensor::ones((1, 4, 8), DType::F32, &Device::Cpu).unwrap();

        moe.top_k = 0;
        assert_eq!(
            moe.forward(&x, "test", "moe").unwrap_err().kind,
            FutureCvWorldErrorKind::InvalidConfig
        );
        moe.top_k = 4;
        assert_eq!(
            moe.forward(&x, "test", "moe").unwrap_err().kind,
            FutureCvWorldErrorKind::InvalidConfig
        );
        moe.top_k = 2;
        moe.num_experts = 5;
        assert_eq!(
            moe.forward(&x, "test", "moe").unwrap_err().kind,
            FutureCvWorldErrorKind::InvalidConfig
        );
    }
}
