//! 低频条件世界模型家族公共原语（#25，4.0.1-cpu-8）。
//!
//! 供 `LFCondMambaMoEWorld`、`LFCondPatchTSTWorld` 与 `LFCondTimeMixerWorld` 复用：
//! - `LfInputMode` / `LfGru`：低频条件序列单层 GRU 编码与 `encode_lf_context`
//! - `DynamicModulator`：低频条件到 `[B, N, N]` 图调制矩阵映射
//! - `LFContextFiLM`：低频特征仿射调制（支持零初始化恒等门控）
//! - `QualityRiskHead`：含一维时序卷积编码与三次 Hermite 样条插值的质量风险头
//! - `OODHead`：基于流式 Welford 统计缓冲的马氏距离分布外检测头
//! - `NLLHead`：带方差下界截断的高斯负对数似然与超界概率头

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use candle_core::{DType, Device, Tensor, Var};
use its_nn::tensor_ops::{linear_nd_f32, sigmoid_f32};
use safetensors::{Dtype as StDtype, SafeTensors, View};
use serde::{Deserialize, Serialize};

use crate::graph_lf_world::{
    GraphLfWorldError, GraphLfWorldErrorKind, InitSpec, NamedTensors, require_f32, tensor_err,
};

/// 低频条件输入模式：`vector`（`[B, D_lf]` 或对 3D 取时间均值）或 `sequence`（经单层 GRU 编码）。
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LfInputMode {
    #[default]
    Vector,
    Sequence,
}

impl LfInputMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vector => "vector",
            Self::Sequence => "sequence",
        }
    }
}

/// 数值稳定的可微 Softplus（对齐 PyTorch `F.softplus(x, beta=1.0, threshold=20.0)`）。
pub fn softplus_f32(x: &Tensor, origin: &str, field: &str) -> Result<Tensor, GraphLfWorldError> {
    let twenty =
        Tensor::full(20.0_f32, x.dims(), x.device()).map_err(|e| tensor_err(origin, field, e))?;
    let gt = x.gt(&twenty).map_err(|e| tensor_err(origin, field, e))?;
    let clamped = x
        .minimum(&twenty)
        .map_err(|e| tensor_err(origin, field, e))?;
    let sp = clamped
        .exp()
        .and_then(|t| t.affine(1.0, 1.0))
        .and_then(|t| t.log())
        .map_err(|e| tensor_err(origin, field, e))?;
    gt.where_cond(x, &sp)
        .map_err(|e| tensor_err(origin, field, e))
}

/// 末维 LayerNorm（有偏方差 + 可学习仿射参数，`eps` 默认 `1e-5`）。
pub fn layer_norm_last_dim(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f64,
    origin: &str,
    field: &str,
) -> Result<Tensor, GraphLfWorldError> {
    let rank = x.rank();
    if rank < 2 {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            field,
            origin,
            "LayerNorm 要求输入秩至少为 2",
        ));
    }
    let last = rank - 1;
    let d = x.dim(last).map_err(|e| tensor_err(origin, field, e))?;
    if weight.dims() != [d] || bias.dims() != [d] {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::IncompatibleCheckpoint,
            field,
            origin,
            "LayerNorm 仿射权重维度与输入末维不符",
        ));
    }
    let mean = x
        .mean_keepdim(last)
        .map_err(|e| tensor_err(origin, field, e))?;
    let diff = x
        .broadcast_sub(&mean)
        .map_err(|e| tensor_err(origin, field, e))?;
    let var = diff
        .sqr()
        .and_then(|t| t.mean_keepdim(last))
        .map_err(|e| tensor_err(origin, field, e))?;
    let denom = var
        .affine(1.0, eps)
        .and_then(|t| t.sqrt())
        .map_err(|e| tensor_err(origin, field, e))?;
    let mut bcast_shape = vec![1usize; rank];
    bcast_shape[last] = d;
    let w = weight
        .reshape(bcast_shape.as_slice())
        .map_err(|e| tensor_err(origin, field, e))?;
    let b = bias
        .reshape(bcast_shape.as_slice())
        .map_err(|e| tensor_err(origin, field, e))?;
    diff.broadcast_div(&denom)
        .and_then(|t| t.broadcast_mul(&w))
        .and_then(|t| t.broadcast_add(&b))
        .map_err(|e| tensor_err(origin, field, e))
}

/// 显式零填充 + 逐抽头线性累加的一维卷积（`padding=1, kernel_size=3, dilation=1`）。
///
/// 规避 Candle 内置 `Conv1D` 权重反向传播缺陷，确保输入、卷积核与偏置全链路精确可微。
pub fn conv1d_pad1_k3_f32(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    origin: &str,
    field: &str,
) -> Result<Tensor, GraphLfWorldError> {
    let (batch, c_in, length) = x.dims3().map_err(|e| tensor_err(origin, field, e))?;
    let (c_out, w_in, kernel) = weight.dims3().map_err(|e| tensor_err(origin, field, e))?;
    if batch == 0 || length == 0 || c_in == 0 || c_out == 0 || kernel != 3 || c_in != w_in {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            field,
            origin,
            "Conv1d 输入或卷积核维度非法",
        ));
    }
    if bias.dims() != [c_out] {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::IncompatibleCheckpoint,
            field,
            origin,
            "Conv1d 偏置长度与输出通道不符",
        ));
    }
    let pad = Tensor::zeros((batch, c_in, 1), DType::F32, x.device())
        .map_err(|e| tensor_err(origin, field, e))?;
    let padded = Tensor::cat(&[&pad, x, &pad], 2).map_err(|e| tensor_err(origin, field, e))?;

    let mut acc: Option<Tensor> = None;
    for k in 0..3 {
        let slice_k = padded
            .narrow(2, k, length)
            .and_then(|t| t.transpose(1, 2))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, field, e))?;
        let w_k = weight
            .narrow(2, k, 1)
            .and_then(|t| t.reshape((c_out, c_in)))
            .map_err(|e| tensor_err(origin, field, e))?;
        let term = linear_nd_f32(&slice_k, &w_k, None).map_err(|e| tensor_err(origin, field, e))?;
        acc = Some(match acc {
            None => term,
            Some(prev) => prev.add(&term).map_err(|e| tensor_err(origin, field, e))?,
        });
    }
    let sum = acc.ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            field,
            origin,
            "卷积累加结果缺失",
        )
    })?;
    let out = sum
        .transpose(1, 2)
        .and_then(|t| t.contiguous())
        .map_err(|e| tensor_err(origin, field, e))?;
    let b = bias
        .reshape((1, c_out, 1))
        .map_err(|e| tensor_err(origin, field, e))?;
    out.broadcast_add(&b)
        .map_err(|e| tensor_err(origin, field, e))
}

/// 将具名张量表包装为独立叶子 `Var`（用于需要独立求导图的模型如 `LFCondPatchTSTWorld`）。
pub fn wrap_leaf_vars(
    params: &NamedTensors,
    origin: &str,
) -> Result<NamedTensors, GraphLfWorldError> {
    let mut out = NamedTensors::new();
    for (k, t) in params {
        if t.dtype() != DType::F32 || !t.device().is_cpu() {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                k.clone(),
                origin,
                "参数须为 CPU F32 张量",
            ));
        }
        let leaf = t
            .detach()
            .contiguous()
            .and_then(|c| Var::from_tensor(&c))
            .map(Var::into_inner)
            .map_err(|e| tensor_err(origin, k, e))?;
        out.insert(k.clone(), leaf);
    }
    Ok(out)
}

/// 单层单向 PyTorch 对齐 GRU（`batch_first=True`），不剥离外部 `Var` 计算图。
///
/// 门序严格对齐 PyTorch：`r / z / n`，隐侧偏置 `b_hn` 位于重置门内：
/// `n = tanh(W_in x + b_in + r * (W_hn h + b_hn))`，`h' = (1 - z) * n + z * h`。
#[derive(Clone, Debug)]
pub struct LfGru {
    pub input_size: usize,
    pub hidden_size: usize,
    pub weight_ih_l0: Tensor,
    pub weight_hh_l0: Tensor,
    pub bias_ih_l0: Tensor,
    pub bias_hh_l0: Tensor,
}

impl LfGru {
    pub fn add_keys(prefix: &str, expected: &mut BTreeSet<String>) {
        expected.insert(format!("{prefix}.weight_ih_l0"));
        expected.insert(format!("{prefix}.weight_hh_l0"));
        expected.insert(format!("{prefix}.bias_ih_l0"));
        expected.insert(format!("{prefix}.bias_hh_l0"));
    }

    pub fn init_params(
        spec: &InitSpec,
        seed: u64,
        prefix: &str,
        input_size: usize,
        hidden_size: usize,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), GraphLfWorldError> {
        let g = hidden_size.checked_mul(3).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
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
            let t = spec
                .gen_tensor(seed, &k, &shape, origin)
                .map_err(GraphLfWorldError::from)?;
            out.insert(k, t);
        }
        Ok(())
    }

    pub fn from_named(
        prefix: &str,
        input_size: usize,
        hidden_size: usize,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, GraphLfWorldError> {
        let g = hidden_size.checked_mul(3).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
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

    /// 输入 `[B, T, input_size]`，返回末步隐状态 `hidden[-1]`（形状 `[B, hidden_size]`）。
    pub fn forward_last_hidden(
        &self,
        x_seq: &Tensor,
        origin: &str,
    ) -> Result<Tensor, GraphLfWorldError> {
        let (batch, seq_len, feat) = x_seq
            .dims3()
            .map_err(|e| tensor_err(origin, "lf_encoder.x", e))?;
        if batch == 0 || seq_len == 0 || feat != self.input_size {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_lf",
                origin,
                "低频序列输入形状与 GRU 配置不符",
            ));
        }
        let h_size = self.hidden_size;
        let x_proj = linear_nd_f32(x_seq, &self.weight_ih_l0, Some(&self.bias_ih_l0))
            .map_err(|e| tensor_err(origin, "lf_encoder.ih", e))?;
        let mut h = Tensor::zeros((batch, h_size), DType::F32, x_seq.device())
            .map_err(|e| tensor_err(origin, "lf_encoder.h0", e))?;
        let wh_t = self
            .weight_hh_l0
            .t()
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "lf_encoder.wh_t", e))?;
        let bh = self
            .bias_hh_l0
            .reshape((1, 3 * h_size))
            .map_err(|e| tensor_err(origin, "lf_encoder.bh", e))?;
        for t in 0..seq_len {
            let gi = x_proj
                .narrow(1, t, 1)
                .and_then(|v| v.squeeze(1))
                .map_err(|e| tensor_err(origin, "lf_encoder.gi", e))?;
            let gh = h
                .matmul(&wh_t)
                .and_then(|v| v.broadcast_add(&bh))
                .map_err(|e| tensor_err(origin, "lf_encoder.gh", e))?;
            let gi_r = gi
                .narrow(1, 0, h_size)
                .map_err(|e| tensor_err(origin, "lf_encoder.gi_r", e))?;
            let gi_z = gi
                .narrow(1, h_size, h_size)
                .map_err(|e| tensor_err(origin, "lf_encoder.gi_z", e))?;
            let gi_n = gi
                .narrow(1, 2 * h_size, h_size)
                .map_err(|e| tensor_err(origin, "lf_encoder.gi_n", e))?;
            let gh_r = gh
                .narrow(1, 0, h_size)
                .map_err(|e| tensor_err(origin, "lf_encoder.gh_r", e))?;
            let gh_z = gh
                .narrow(1, h_size, h_size)
                .map_err(|e| tensor_err(origin, "lf_encoder.gh_z", e))?;
            let gh_n = gh
                .narrow(1, 2 * h_size, h_size)
                .map_err(|e| tensor_err(origin, "lf_encoder.gh_n", e))?;
            let r = gi_r
                .add(&gh_r)
                .and_then(|v| sigmoid_f32(&v))
                .map_err(|e| tensor_err(origin, "lf_encoder.r", e))?;
            let z = gi_z
                .add(&gh_z)
                .and_then(|v| sigmoid_f32(&v))
                .map_err(|e| tensor_err(origin, "lf_encoder.z", e))?;
            let n = r
                .mul(&gh_n)
                .and_then(|v| gi_n.add(&v))
                .and_then(|v| v.tanh())
                .map_err(|e| tensor_err(origin, "lf_encoder.n", e))?;
            let one_minus_z = z
                .affine(-1.0, 1.0)
                .map_err(|e| tensor_err(origin, "lf_encoder.1mz", e))?;
            h = one_minus_z
                .mul(&n)
                .and_then(|a| z.mul(&h)?.add(&a))
                .map_err(|e| tensor_err(origin, "lf_encoder.h", e))?;
        }
        Ok(h)
    }
}

/// 对齐上游 `_encode_lf_context`：2D 直接返回，3D 在有 `lf_encoder` 时走 GRU 末步隐状态，否则沿时间维求均值。
pub fn encode_lf_context_opt(
    x_lf: &Tensor,
    lf_encoder: Option<&LfGru>,
    n_lf_features: usize,
    expected_batch: usize,
    origin: &str,
) -> Result<Tensor, GraphLfWorldError> {
    match x_lf.rank() {
        2 => {
            let (b, d) = x_lf.dims2().map_err(|e| tensor_err(origin, "x_lf", e))?;
            if b != expected_batch || d != n_lf_features {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    "x_lf",
                    origin,
                    "二维低频输入批次或特征维度与配置不符",
                ));
            }
            Ok(x_lf.clone())
        }
        3 => {
            let (b, t, d) = x_lf.dims3().map_err(|e| tensor_err(origin, "x_lf", e))?;
            if b != expected_batch || t == 0 || d != n_lf_features {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    "x_lf",
                    origin,
                    "三维低频输入批次、步长或特征维度与配置不符",
                ));
            }
            match lf_encoder {
                Some(gru) => gru.forward_last_hidden(x_lf, origin),
                None => x_lf.mean(1).map_err(|e| tensor_err(origin, "x_lf.mean", e)),
            }
        }
        _ => Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "x_lf",
            origin,
            "x_lf 仅支持 2D 或 3D 张量",
        )),
    }
}

/// 动态图调制器（`layers/dynamic_modulator.py::DynamicModulator`）。
///
/// 路径：`Linear(lf_dim, hidden_dim) -> ReLU -> Linear(hidden_dim, n_nodes * n_nodes) -> reshape([B, N, N])`。
#[derive(Clone, Debug)]
pub struct DynamicModulator {
    pub lf_dim: usize,
    pub n_nodes: usize,
    pub hidden_dim: usize,
    pub w0: Tensor,
    pub b0: Tensor,
    pub w2: Tensor,
    pub b2: Tensor,
}

impl DynamicModulator {
    pub const DEFAULT_HIDDEN_DIM: usize = 64;

    pub fn add_keys(prefix: &str, expected: &mut BTreeSet<String>) {
        expected.insert(format!("{prefix}.mlp.0.weight"));
        expected.insert(format!("{prefix}.mlp.0.bias"));
        expected.insert(format!("{prefix}.mlp.2.weight"));
        expected.insert(format!("{prefix}.mlp.2.bias"));
    }

    pub fn init_params(
        spec: &InitSpec,
        seed: u64,
        prefix: &str,
        lf_dim: usize,
        n_nodes: usize,
        hidden_dim: usize,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), GraphLfWorldError> {
        let nn = n_nodes.checked_mul(n_nodes).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                prefix,
                origin,
                "DynamicModulator 节点数平方溢出",
            )
        })?;
        for (suffix, shape) in [
            ("mlp.0.weight", vec![hidden_dim, lf_dim]),
            ("mlp.0.bias", vec![hidden_dim]),
            ("mlp.2.weight", vec![nn, hidden_dim]),
            ("mlp.2.bias", vec![nn]),
        ] {
            let k = format!("{prefix}.{suffix}");
            let t = spec
                .gen_tensor(seed, &k, &shape, origin)
                .map_err(GraphLfWorldError::from)?;
            out.insert(k, t);
        }
        Ok(())
    }

    pub fn from_named(
        prefix: &str,
        lf_dim: usize,
        n_nodes: usize,
        hidden_dim: usize,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, GraphLfWorldError> {
        let nn = n_nodes.checked_mul(n_nodes).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                prefix,
                origin,
                "DynamicModulator 节点数平方溢出",
            )
        })?;
        Ok(Self {
            lf_dim,
            n_nodes,
            hidden_dim,
            w0: require_f32(
                params,
                &format!("{prefix}.mlp.0.weight"),
                &[hidden_dim, lf_dim],
                origin,
            )?,
            b0: require_f32(
                params,
                &format!("{prefix}.mlp.0.bias"),
                &[hidden_dim],
                origin,
            )?,
            w2: require_f32(
                params,
                &format!("{prefix}.mlp.2.weight"),
                &[nn, hidden_dim],
                origin,
            )?,
            b2: require_f32(params, &format!("{prefix}.mlp.2.bias"), &[nn], origin)?,
        })
    }

    pub fn insert_params(&self, prefix: &str, out: &mut NamedTensors) {
        out.insert(format!("{prefix}.mlp.0.weight"), self.w0.clone());
        out.insert(format!("{prefix}.mlp.0.bias"), self.b0.clone());
        out.insert(format!("{prefix}.mlp.2.weight"), self.w2.clone());
        out.insert(format!("{prefix}.mlp.2.bias"), self.b2.clone());
    }

    pub fn forward(&self, r_bar: &Tensor, origin: &str) -> Result<Tensor, GraphLfWorldError> {
        let (batch, d) = r_bar
            .dims2()
            .map_err(|e| tensor_err(origin, "dynamic_modulator.in", e))?;
        if d != self.lf_dim {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "r_bar",
                origin,
                "DynamicModulator 低频上下文宽度不符",
            ));
        }
        let h = linear_nd_f32(r_bar, &self.w0, Some(&self.b0))
            .and_then(|t| t.relu())
            .map_err(|e| tensor_err(origin, "dynamic_modulator.h", e))?;
        linear_nd_f32(&h, &self.w2, Some(&self.b2))
            .and_then(|t| t.reshape((batch, self.n_nodes, self.n_nodes)))
            .map_err(|e| tensor_err(origin, "dynamic_modulator.out", e))
    }
}

/// 低频特征仿射调制（`LFCondMambaMoEWorld.py::LFContextFiLM`）。
///
/// 路径：`Linear(lf_dim, hidden_dim) -> ReLU -> Linear(hidden_dim, feature_dim * 2)`，
/// 拆分为 `gamma, beta`（`[B, 1, N]`），执行 `pred_out * (1 + gamma) + beta`。
#[derive(Clone, Debug)]
pub struct LFContextFiLM {
    pub lf_dim: usize,
    pub feature_dim: usize,
    pub hidden_dim: usize,
    pub w0: Tensor,
    pub b0: Tensor,
    pub w2: Tensor,
    pub b2: Tensor,
}

impl LFContextFiLM {
    pub const DEFAULT_HIDDEN_DIM: usize = 32;

    pub fn add_keys(prefix: &str, expected: &mut BTreeSet<String>) {
        expected.insert(format!("{prefix}.mlp.0.weight"));
        expected.insert(format!("{prefix}.mlp.0.bias"));
        expected.insert(format!("{prefix}.mlp.2.weight"));
        expected.insert(format!("{prefix}.mlp.2.bias"));
    }

    pub fn init_params(
        spec: &InitSpec,
        seed: u64,
        prefix: &str,
        lf_dim: usize,
        feature_dim: usize,
        hidden_dim: usize,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), GraphLfWorldError> {
        let out_dim = feature_dim.checked_mul(2).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                prefix,
                origin,
                "LFContextFiLM 输出维度溢出",
            )
        })?;
        for (suffix, shape) in [
            ("mlp.0.weight", vec![hidden_dim, lf_dim]),
            ("mlp.0.bias", vec![hidden_dim]),
            ("mlp.2.weight", vec![out_dim, hidden_dim]),
            ("mlp.2.bias", vec![out_dim]),
        ] {
            let k = format!("{prefix}.{suffix}");
            let t = spec
                .gen_tensor(seed, &k, &shape, origin)
                .map_err(GraphLfWorldError::from)?;
            out.insert(k, t);
        }
        Ok(())
    }

    pub fn from_named(
        prefix: &str,
        lf_dim: usize,
        feature_dim: usize,
        hidden_dim: usize,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, GraphLfWorldError> {
        let out_dim = feature_dim.checked_mul(2).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                prefix,
                origin,
                "LFContextFiLM 输出维度溢出",
            )
        })?;
        Ok(Self {
            lf_dim,
            feature_dim,
            hidden_dim,
            w0: require_f32(
                params,
                &format!("{prefix}.mlp.0.weight"),
                &[hidden_dim, lf_dim],
                origin,
            )?,
            b0: require_f32(
                params,
                &format!("{prefix}.mlp.0.bias"),
                &[hidden_dim],
                origin,
            )?,
            w2: require_f32(
                params,
                &format!("{prefix}.mlp.2.weight"),
                &[out_dim, hidden_dim],
                origin,
            )?,
            b2: require_f32(params, &format!("{prefix}.mlp.2.bias"), &[out_dim], origin)?,
        })
    }

    pub fn insert_params(&self, prefix: &str, out: &mut NamedTensors) {
        out.insert(format!("{prefix}.mlp.0.weight"), self.w0.clone());
        out.insert(format!("{prefix}.mlp.0.bias"), self.b0.clone());
        out.insert(format!("{prefix}.mlp.2.weight"), self.w2.clone());
        out.insert(format!("{prefix}.mlp.2.bias"), self.b2.clone());
    }

    /// 将末层线性权重与偏置置零，使其精确处于恒等门控初态（`gamma = 0, beta = 0`）。
    pub fn zero_init_final(&mut self, origin: &str) -> Result<(), GraphLfWorldError> {
        let out_dim = self.feature_dim.checked_mul(2).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "lf_feature_modulation",
                origin,
                "LFContextFiLM 输出维度溢出",
            )
        })?;
        self.w2 = Tensor::zeros((out_dim, self.hidden_dim), DType::F32, &Device::Cpu)
            .map_err(|e| tensor_err(origin, "film.zero_w2", e))?;
        self.b2 = Tensor::zeros(out_dim, DType::F32, &Device::Cpu)
            .map_err(|e| tensor_err(origin, "film.zero_b2", e))?;
        Ok(())
    }

    pub fn forward(
        &self,
        lf_context: &Tensor,
        origin: &str,
    ) -> Result<(Tensor, Tensor), GraphLfWorldError> {
        let (batch, d) = lf_context
            .dims2()
            .map_err(|e| tensor_err(origin, "film.in", e))?;
        if d != self.lf_dim {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "lf_context",
                origin,
                "LFContextFiLM 上下文维度不符",
            ));
        }
        let h = linear_nd_f32(lf_context, &self.w0, Some(&self.b0))
            .and_then(|t| t.relu())
            .map_err(|e| tensor_err(origin, "film.h", e))?;
        let gb = linear_nd_f32(&h, &self.w2, Some(&self.b2))
            .map_err(|e| tensor_err(origin, "film.gb", e))?;
        let gamma = gb
            .narrow(1, 0, self.feature_dim)
            .and_then(|t| t.reshape((batch, 1, self.feature_dim)))
            .map_err(|e| tensor_err(origin, "film.gamma", e))?;
        let beta = gb
            .narrow(1, self.feature_dim, self.feature_dim)
            .and_then(|t| t.reshape((batch, 1, self.feature_dim)))
            .map_err(|e| tensor_err(origin, "film.beta", e))?;
        Ok((gamma, beta))
    }

    pub fn modulate(
        &self,
        pred_out: &Tensor,
        lf_context: &Tensor,
        origin: &str,
    ) -> Result<Tensor, GraphLfWorldError> {
        let (gamma, beta) = self.forward(lf_context, origin)?;
        let scale = gamma
            .affine(1.0, 1.0)
            .map_err(|e| tensor_err(origin, "film.scale", e))?;
        pred_out
            .broadcast_mul(&scale)
            .and_then(|t| t.broadcast_add(&beta))
            .map_err(|e| tensor_err(origin, "film.modulate", e))
    }
}

/// 可选 FiLM 调制辅助函数。
pub fn apply_optional_film(
    film: Option<&LFContextFiLM>,
    pred_out: &Tensor,
    lf_context: &Tensor,
    origin: &str,
) -> Result<Tensor, GraphLfWorldError> {
    match film {
        Some(f) => f.modulate(pred_out, lf_context, origin),
        None => Ok(pred_out.clone()),
    }
}

/// 供 `LFCondTimeMixerWorld` 等复用：按预期宽度对 3D 时间标记补零或截断。
pub fn align_time_marks(
    x_mark: &Tensor,
    target_dim: Option<usize>,
    origin: &str,
) -> Result<Tensor, GraphLfWorldError> {
    let Some(expected) = target_dim else {
        return Ok(x_mark.clone());
    };
    if x_mark.rank() != 3 {
        return Ok(x_mark.clone());
    }
    let (batch, seq_len, cur) = x_mark
        .dims3()
        .map_err(|e| tensor_err(origin, "x_mark", e))?;
    if cur == expected {
        Ok(x_mark.clone())
    } else if cur > expected {
        x_mark
            .narrow(2, 0, expected)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "x_mark.trim", e))
    } else {
        let pad = Tensor::zeros(
            (batch, seq_len, expected - cur),
            DType::F32,
            x_mark.device(),
        )
        .map_err(|e| tensor_err(origin, "x_mark.pad", e))?;
        Tensor::cat(&[x_mark, &pad], 2).map_err(|e| tensor_err(origin, "x_mark.cat", e))
    }
}

/// 三次 Hermite 样条插值（严格对齐 `quality_trend.py::cubic_hermite_interpolate_torch`）。
///
/// 输入 `knot_values`、`knot_slopes` 形状均为 `[B, K]`，输出 `[B, pred_len]`。
pub fn cubic_hermite_interpolate(
    knot_values: &Tensor,
    knot_slopes: &Tensor,
    pred_len: usize,
    origin: &str,
) -> Result<Tensor, GraphLfWorldError> {
    let (batch, knot_count) = knot_values
        .dims2()
        .map_err(|e| tensor_err(origin, "hermite.kv", e))?;
    let (bs, ks) = knot_slopes
        .dims2()
        .map_err(|e| tensor_err(origin, "hermite.ks", e))?;
    if batch != bs || knot_count != ks || pred_len == 0 || knot_count == 0 {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "hermite",
            origin,
            "三次 Hermite 插值输入形状或 pred_len 非法",
        ));
    }
    if knot_count == 1 {
        return knot_values
            .repeat((1, pred_len))
            .map_err(|e| tensor_err(origin, "hermite.rep", e));
    }

    let mut left_idx = Vec::with_capacity(pred_len);
    let mut right_idx = Vec::with_capacity(pred_len);
    let mut h00_v = Vec::with_capacity(pred_len);
    let mut h10_v = Vec::with_capacity(pred_len);
    let mut h01_v = Vec::with_capacity(pred_len);
    let mut h11_v = Vec::with_capacity(pred_len);
    let max_pos = (knot_count - 1) as f64;
    for p in 0..pred_len {
        let pos = if pred_len == 1 {
            0.0_f32
        } else if p + 1 == pred_len {
            max_pos as f32
        } else {
            ((max_pos * (p as f64)) / ((pred_len - 1) as f64)) as f32
        };
        let li = (pos.floor() as usize).min(knot_count - 2);
        let ri = li + 1;
        let t = pos - (li as f32);
        let t2 = t * t;
        let t3 = t2 * t;
        left_idx.push(li as u32);
        right_idx.push(ri as u32);
        h00_v.push(2.0 * t3 - 3.0 * t2 + 1.0);
        h10_v.push(t3 - 2.0 * t2 + t);
        h01_v.push(-2.0 * t3 + 3.0 * t2);
        h11_v.push(t3 - t2);
    }

    let dev = knot_values.device();
    let left_t = Tensor::from_vec(left_idx, pred_len, dev)
        .map_err(|e| tensor_err(origin, "hermite.left", e))?;
    let right_t = Tensor::from_vec(right_idx, pred_len, dev)
        .map_err(|e| tensor_err(origin, "hermite.right", e))?;
    let h00 = Tensor::from_vec(h00_v, (1, pred_len), dev)
        .map_err(|e| tensor_err(origin, "hermite.h00", e))?;
    let h10 = Tensor::from_vec(h10_v, (1, pred_len), dev)
        .map_err(|e| tensor_err(origin, "hermite.h10", e))?;
    let h01 = Tensor::from_vec(h01_v, (1, pred_len), dev)
        .map_err(|e| tensor_err(origin, "hermite.h01", e))?;
    let h11 = Tensor::from_vec(h11_v, (1, pred_len), dev)
        .map_err(|e| tensor_err(origin, "hermite.h11", e))?;

    let y0 = knot_values
        .index_select(&left_t, 1)
        .map_err(|e| tensor_err(origin, "hermite.y0", e))?;
    let y1 = knot_values
        .index_select(&right_t, 1)
        .map_err(|e| tensor_err(origin, "hermite.y1", e))?;
    let m0 = knot_slopes
        .index_select(&left_t, 1)
        .map_err(|e| tensor_err(origin, "hermite.m0", e))?;
    let m1 = knot_slopes
        .index_select(&right_t, 1)
        .map_err(|e| tensor_err(origin, "hermite.m1", e))?;

    let decoded = y0
        .broadcast_mul(&h00)
        .and_then(|a| a.add(&m0.broadcast_mul(&h10)?))
        .and_then(|a| a.add(&y1.broadcast_mul(&h01)?))
        .and_then(|a| a.add(&m1.broadcast_mul(&h11)?))
        .map_err(|e| tensor_err(origin, "hermite.decoded", e))?;

    // 对齐上游端点精确赋值：`decoded[:, 0] = knot_values[:, 0]; decoded[:, -1] = knot_values[:, -1]`。
    let first = knot_values
        .narrow(1, 0, 1)
        .map_err(|e| tensor_err(origin, "hermite.first", e))?;
    let last = knot_values
        .narrow(1, knot_count - 1, 1)
        .map_err(|e| tensor_err(origin, "hermite.last", e))?;
    if pred_len == 1 {
        Ok(last)
    } else if pred_len == 2 {
        Tensor::cat(&[&first, &last], 1).map_err(|e| tensor_err(origin, "hermite.cat2", e))
    } else {
        let mid = decoded
            .narrow(1, 1, pred_len - 2)
            .map_err(|e| tensor_err(origin, "hermite.mid", e))?;
        Tensor::cat(&[&first, &mid, &last], 1).map_err(|e| tensor_err(origin, "hermite.cat", e))
    }
}

/// 质量风险头（`layers/quality_risk_head.py::QualityRiskHead`）。
#[derive(Clone, Debug)]
pub struct QualityRiskHead {
    pub feature_dim: usize,
    pub lf_dim: usize,
    pub pred_len: usize,
    pub knot_count: usize,
    pub hidden_dim: usize,
    pub out_dim: usize,
    pub input_proj_w: Tensor,
    pub input_proj_b: Tensor,
    pub te0_w: Tensor,
    pub te0_b: Tensor,
    pub te2_w: Tensor,
    pub te2_b: Tensor,
    pub norm_w: Tensor,
    pub norm_b: Tensor,
    pub ctx_w: Tensor,
    pub ctx_b: Tensor,
    pub center_w: Tensor,
    pub center_b: Tensor,
    pub delta_w: Tensor,
    pub delta_b: Tensor,
    pub slope_w: Tensor,
    pub slope_b: Tensor,
    pub scale_w: Tensor,
    pub scale_b: Tensor,
    pub slope_scale_w: Tensor,
    pub slope_scale_b: Tensor,
}

impl QualityRiskHead {
    pub fn eff_knot_count(knot_count: usize) -> usize {
        knot_count.max(2)
    }

    pub fn eff_hidden_dim(feature_dim: usize, hidden_dim: Option<usize>) -> usize {
        hidden_dim
            .filter(|&v| v > 0)
            .unwrap_or_else(|| feature_dim.max(16))
    }

    pub fn param_specs(
        prefix: &str,
        feature_dim: usize,
        lf_dim: usize,
        knot_count: usize,
        hidden_dim: usize,
        out_dim: usize,
    ) -> Vec<(String, Vec<usize>)> {
        let kc = Self::eff_knot_count(knot_count);
        let delta_out = (kc - 1).max(1) * out_dim;
        let slope_out = kc * out_dim;
        vec![
            (
                format!("{prefix}.input_proj.weight"),
                vec![hidden_dim, feature_dim + lf_dim],
            ),
            (format!("{prefix}.input_proj.bias"), vec![hidden_dim]),
            (
                format!("{prefix}.temporal_encoder.0.weight"),
                vec![hidden_dim, hidden_dim, 3],
            ),
            (
                format!("{prefix}.temporal_encoder.0.bias"),
                vec![hidden_dim],
            ),
            (
                format!("{prefix}.temporal_encoder.2.weight"),
                vec![hidden_dim, hidden_dim, 3],
            ),
            (
                format!("{prefix}.temporal_encoder.2.bias"),
                vec![hidden_dim],
            ),
            (format!("{prefix}.norm.weight"), vec![hidden_dim]),
            (format!("{prefix}.norm.bias"), vec![hidden_dim]),
            (
                format!("{prefix}.context_mlp.0.weight"),
                vec![hidden_dim, hidden_dim],
            ),
            (format!("{prefix}.context_mlp.0.bias"), vec![hidden_dim]),
            (
                format!("{prefix}.center_proj.weight"),
                vec![out_dim, hidden_dim],
            ),
            (format!("{prefix}.center_proj.bias"), vec![out_dim]),
            (
                format!("{prefix}.delta_proj.weight"),
                vec![delta_out, hidden_dim],
            ),
            (format!("{prefix}.delta_proj.bias"), vec![delta_out]),
            (
                format!("{prefix}.slope_proj.weight"),
                vec![slope_out, hidden_dim],
            ),
            (format!("{prefix}.slope_proj.bias"), vec![slope_out]),
            (
                format!("{prefix}.scale_proj.weight"),
                vec![out_dim, hidden_dim],
            ),
            (format!("{prefix}.scale_proj.bias"), vec![out_dim]),
            (
                format!("{prefix}.slope_scale_proj.weight"),
                vec![out_dim, hidden_dim],
            ),
            (format!("{prefix}.slope_scale_proj.bias"), vec![out_dim]),
        ]
    }

    pub fn add_keys(
        prefix: &str,
        feature_dim: usize,
        lf_dim: usize,
        knot_count: usize,
        hidden_dim: usize,
        out_dim: usize,
        expected: &mut BTreeSet<String>,
    ) {
        for (k, _) in
            Self::param_specs(prefix, feature_dim, lf_dim, knot_count, hidden_dim, out_dim)
        {
            expected.insert(k);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn init_params(
        spec: &InitSpec,
        seed: u64,
        prefix: &str,
        feature_dim: usize,
        lf_dim: usize,
        knot_count: usize,
        hidden_dim: usize,
        out_dim: usize,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), GraphLfWorldError> {
        for (k, shape) in
            Self::param_specs(prefix, feature_dim, lf_dim, knot_count, hidden_dim, out_dim)
        {
            let t = spec
                .gen_tensor(seed, &k, &shape, origin)
                .map_err(GraphLfWorldError::from)?;
            out.insert(k, t);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_named(
        prefix: &str,
        feature_dim: usize,
        lf_dim: usize,
        pred_len: usize,
        knot_count: usize,
        hidden_dim: usize,
        out_dim: usize,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, GraphLfWorldError> {
        let kc = Self::eff_knot_count(knot_count);
        let delta_out = (kc - 1).max(1) * out_dim;
        let slope_out = kc * out_dim;
        Ok(Self {
            feature_dim,
            lf_dim,
            pred_len,
            knot_count: kc,
            hidden_dim,
            out_dim,
            input_proj_w: require_f32(
                params,
                &format!("{prefix}.input_proj.weight"),
                &[hidden_dim, feature_dim + lf_dim],
                origin,
            )?,
            input_proj_b: require_f32(
                params,
                &format!("{prefix}.input_proj.bias"),
                &[hidden_dim],
                origin,
            )?,
            te0_w: require_f32(
                params,
                &format!("{prefix}.temporal_encoder.0.weight"),
                &[hidden_dim, hidden_dim, 3],
                origin,
            )?,
            te0_b: require_f32(
                params,
                &format!("{prefix}.temporal_encoder.0.bias"),
                &[hidden_dim],
                origin,
            )?,
            te2_w: require_f32(
                params,
                &format!("{prefix}.temporal_encoder.2.weight"),
                &[hidden_dim, hidden_dim, 3],
                origin,
            )?,
            te2_b: require_f32(
                params,
                &format!("{prefix}.temporal_encoder.2.bias"),
                &[hidden_dim],
                origin,
            )?,
            norm_w: require_f32(
                params,
                &format!("{prefix}.norm.weight"),
                &[hidden_dim],
                origin,
            )?,
            norm_b: require_f32(
                params,
                &format!("{prefix}.norm.bias"),
                &[hidden_dim],
                origin,
            )?,
            ctx_w: require_f32(
                params,
                &format!("{prefix}.context_mlp.0.weight"),
                &[hidden_dim, hidden_dim],
                origin,
            )?,
            ctx_b: require_f32(
                params,
                &format!("{prefix}.context_mlp.0.bias"),
                &[hidden_dim],
                origin,
            )?,
            center_w: require_f32(
                params,
                &format!("{prefix}.center_proj.weight"),
                &[out_dim, hidden_dim],
                origin,
            )?,
            center_b: require_f32(
                params,
                &format!("{prefix}.center_proj.bias"),
                &[out_dim],
                origin,
            )?,
            delta_w: require_f32(
                params,
                &format!("{prefix}.delta_proj.weight"),
                &[delta_out, hidden_dim],
                origin,
            )?,
            delta_b: require_f32(
                params,
                &format!("{prefix}.delta_proj.bias"),
                &[delta_out],
                origin,
            )?,
            slope_w: require_f32(
                params,
                &format!("{prefix}.slope_proj.weight"),
                &[slope_out, hidden_dim],
                origin,
            )?,
            slope_b: require_f32(
                params,
                &format!("{prefix}.slope_proj.bias"),
                &[slope_out],
                origin,
            )?,
            scale_w: require_f32(
                params,
                &format!("{prefix}.scale_proj.weight"),
                &[out_dim, hidden_dim],
                origin,
            )?,
            scale_b: require_f32(
                params,
                &format!("{prefix}.scale_proj.bias"),
                &[out_dim],
                origin,
            )?,
            slope_scale_w: require_f32(
                params,
                &format!("{prefix}.slope_scale_proj.weight"),
                &[out_dim, hidden_dim],
                origin,
            )?,
            slope_scale_b: require_f32(
                params,
                &format!("{prefix}.slope_scale_proj.bias"),
                &[out_dim],
                origin,
            )?,
        })
    }

    pub fn insert_params(&self, prefix: &str, out: &mut NamedTensors) {
        out.insert(
            format!("{prefix}.input_proj.weight"),
            self.input_proj_w.clone(),
        );
        out.insert(
            format!("{prefix}.input_proj.bias"),
            self.input_proj_b.clone(),
        );
        out.insert(
            format!("{prefix}.temporal_encoder.0.weight"),
            self.te0_w.clone(),
        );
        out.insert(
            format!("{prefix}.temporal_encoder.0.bias"),
            self.te0_b.clone(),
        );
        out.insert(
            format!("{prefix}.temporal_encoder.2.weight"),
            self.te2_w.clone(),
        );
        out.insert(
            format!("{prefix}.temporal_encoder.2.bias"),
            self.te2_b.clone(),
        );
        out.insert(format!("{prefix}.norm.weight"), self.norm_w.clone());
        out.insert(format!("{prefix}.norm.bias"), self.norm_b.clone());
        out.insert(format!("{prefix}.context_mlp.0.weight"), self.ctx_w.clone());
        out.insert(format!("{prefix}.context_mlp.0.bias"), self.ctx_b.clone());
        out.insert(
            format!("{prefix}.center_proj.weight"),
            self.center_w.clone(),
        );
        out.insert(format!("{prefix}.center_proj.bias"), self.center_b.clone());
        out.insert(format!("{prefix}.delta_proj.weight"), self.delta_w.clone());
        out.insert(format!("{prefix}.delta_proj.bias"), self.delta_b.clone());
        out.insert(format!("{prefix}.slope_proj.weight"), self.slope_w.clone());
        out.insert(format!("{prefix}.slope_proj.bias"), self.slope_b.clone());
        out.insert(format!("{prefix}.scale_proj.weight"), self.scale_w.clone());
        out.insert(format!("{prefix}.scale_proj.bias"), self.scale_b.clone());
        out.insert(
            format!("{prefix}.slope_scale_proj.weight"),
            self.slope_scale_w.clone(),
        );
        out.insert(
            format!("{prefix}.slope_scale_proj.bias"),
            self.slope_scale_b.clone(),
        );
    }

    pub fn forward(
        &self,
        hidden_seq: &Tensor,
        r_bar: &Tensor,
        origin: &str,
    ) -> Result<Tensor, GraphLfWorldError> {
        let (batch, seq_len, feat) = hidden_seq
            .dims3()
            .map_err(|e| tensor_err(origin, "quality_head.hidden_seq", e))?;
        let (b_lf, d_lf) = r_bar
            .dims2()
            .map_err(|e| tensor_err(origin, "quality_head.r_bar", e))?;
        if batch != b_lf || feat != self.feature_dim || d_lf != self.lf_dim {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "quality_head",
                origin,
                "QualityRiskHead 输入维度与配置不符",
            ));
        }

        let lf_exp = r_bar
            .unsqueeze(1)
            .and_then(|t| t.broadcast_as((batch, seq_len, d_lf)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "quality_head.lf_exp", e))?;
        let joined = Tensor::cat(&[hidden_seq, &lf_exp], 2)
            .map_err(|e| tensor_err(origin, "quality_head.cat", e))?;
        let encoded = linear_nd_f32(&joined, &self.input_proj_w, Some(&self.input_proj_b))
            .map_err(|e| tensor_err(origin, "quality_head.input_proj", e))?;

        let t_in = encoded
            .transpose(1, 2)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "quality_head.t_in", e))?;
        let t1 = conv1d_pad1_k3_f32(&t_in, &self.te0_w, &self.te0_b, origin, "quality_head.te0")?
            .gelu_erf()
            .map_err(|e| tensor_err(origin, "quality_head.gelu0", e))?;
        let t2 = conv1d_pad1_k3_f32(&t1, &self.te2_w, &self.te2_b, origin, "quality_head.te2")?
            .gelu_erf()
            .map_err(|e| tensor_err(origin, "quality_head.gelu2", e))?;
        let temporal = t2
            .transpose(1, 2)
            .and_then(|t| t.contiguous())
            .and_then(|t| t.add(&encoded))
            .map_err(|e| tensor_err(origin, "quality_head.res", e))?;
        let temporal = layer_norm_last_dim(
            &temporal,
            &self.norm_w,
            &self.norm_b,
            1e-5,
            origin,
            "quality_head.norm",
        )?;
        let pooled = temporal
            .mean(1)
            .map_err(|e| tensor_err(origin, "quality_head.pool", e))?;
        let context = linear_nd_f32(&pooled, &self.ctx_w, Some(&self.ctx_b))
            .and_then(|t| t.gelu_erf())
            .map_err(|e| tensor_err(origin, "quality_head.ctx", e))?;

        // 构造样条控制点与斜率
        let kc_m1 = self.knot_count - 1;
        let center = linear_nd_f32(&context, &self.center_w, Some(&self.center_b))
            .and_then(|t| t.reshape((batch, self.out_dim, 1)))
            .map_err(|e| tensor_err(origin, "quality_head.center", e))?;
        let delta_logits = linear_nd_f32(&context, &self.delta_w, Some(&self.delta_b))
            .and_then(|t| t.reshape((batch, self.out_dim, kc_m1)))
            .map_err(|e| tensor_err(origin, "quality_head.delta_logits", e))?;
        let slope_logits = linear_nd_f32(&context, &self.slope_w, Some(&self.slope_b))
            .and_then(|t| t.reshape((batch, self.out_dim, self.knot_count)))
            .map_err(|e| tensor_err(origin, "quality_head.slope_logits", e))?;

        let raw_scale = linear_nd_f32(&context, &self.scale_w, Some(&self.scale_b))
            .map_err(|e| tensor_err(origin, "quality_head.scale", e))?;
        let delta_scale = softplus_f32(&raw_scale, origin, "quality_head.scale_sp")?
            .affine(1.0, 0.25)
            .and_then(|t| t.reshape((batch, self.out_dim, 1)))
            .map_err(|e| tensor_err(origin, "quality_head.delta_scale", e))?;
        let increments = delta_logits
            .tanh()
            .and_then(|t| t.broadcast_mul(&delta_scale))
            .map_err(|e| tensor_err(origin, "quality_head.inc", e))?;

        // 精确对齐 PyTorch `torch.cumsum(increments, dim=-1)` 的逐项累加顺序
        let mut cum_parts: Vec<Tensor> = Vec::with_capacity(kc_m1);
        for k in 0..kc_m1 {
            let cur = increments
                .narrow(2, k, 1)
                .map_err(|e| tensor_err(origin, "quality_head.inc_k", e))?;
            let next = match cum_parts.last() {
                None => cur,
                Some(prev) => prev
                    .add(&cur)
                    .map_err(|e| tensor_err(origin, "quality_head.cumsum_add", e))?,
            };
            cum_parts.push(next);
        }
        let cum_refs: Vec<&Tensor> = cum_parts.iter().collect();
        let cumulative =
            Tensor::cat(&cum_refs, 2).map_err(|e| tensor_err(origin, "quality_head.cumsum", e))?;
        let cum_mean = cumulative
            .mean_keepdim(2)
            .map_err(|e| tensor_err(origin, "quality_head.cmean", e))?;
        let centered = cumulative
            .broadcast_sub(&cum_mean)
            .map_err(|e| tensor_err(origin, "quality_head.centered", e))?;
        let tail_knots = center
            .broadcast_add(&centered)
            .map_err(|e| tensor_err(origin, "quality_head.tail", e))?;
        let knot_values = Tensor::cat(&[&center, &tail_knots], 2)
            .map_err(|e| tensor_err(origin, "quality_head.kv", e))?;

        let raw_slope_scale =
            linear_nd_f32(&context, &self.slope_scale_w, Some(&self.slope_scale_b))
                .map_err(|e| tensor_err(origin, "quality_head.sscale", e))?;
        let slope_scale = softplus_f32(&raw_slope_scale, origin, "quality_head.sscale_sp")?
            .affine(1.0, 0.10)
            .and_then(|t| t.reshape((batch, self.out_dim, 1)))
            .map_err(|e| tensor_err(origin, "quality_head.slope_scale", e))?;
        let knot_slopes = slope_logits
            .tanh()
            .and_then(|t| t.broadcast_mul(&slope_scale))
            .map_err(|e| tensor_err(origin, "quality_head.ks", e))?;

        let mut decoded_channels = Vec::with_capacity(self.out_dim);
        for out_idx in 0..self.out_dim {
            let kv = knot_values
                .narrow(1, out_idx, 1)
                .and_then(|t| t.squeeze(1))
                .map_err(|e| tensor_err(origin, "quality_head.kv_ch", e))?;
            let ks = knot_slopes
                .narrow(1, out_idx, 1)
                .and_then(|t| t.squeeze(1))
                .map_err(|e| tensor_err(origin, "quality_head.ks_ch", e))?;
            let dec = cubic_hermite_interpolate(&kv, &ks, self.pred_len, origin)?
                .unsqueeze(2)
                .map_err(|e| tensor_err(origin, "quality_head.unsq", e))?;
            decoded_channels.push(dec);
        }
        let refs: Vec<&Tensor> = decoded_channels.iter().collect();
        Tensor::cat(&refs, 2).map_err(|e| tensor_err(origin, "quality_head.out", e))
    }
}

/// 高斯-约旦主元消去求小矩阵逆（f64 累加，返回 f32 矩阵）。
fn invert_spd_matrix(mat: &[Vec<f32>], origin: &str) -> Result<Vec<f32>, GraphLfWorldError> {
    let n = mat.len();
    if n == 0 || mat.iter().any(|r| r.len() != n) {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            "ood_head.cov",
            origin,
            "协方差矩阵维度非法",
        ));
    }
    let mut aug = vec![vec![0.0_f64; 2 * n]; n];
    for i in 0..n {
        for j in 0..n {
            aug[i][j] = mat[i][j] as f64;
        }
        aug[i][n + i] = 1.0;
    }
    for col in 0..n {
        let mut pivot_row = col;
        let mut max_abs = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = r;
            }
        }
        if !max_abs.is_finite() || max_abs < 1e-14 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::Tensor,
                "ood_head.cov_inv",
                origin,
                "OOD 协方差矩阵奇异，无法求逆",
            ));
        }
        if pivot_row != col {
            aug.swap(col, pivot_row);
        }
        let diag = aug[col][col];
        for cell in &mut aug[col] {
            *cell /= diag;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = aug[r][col];
            if factor == 0.0 {
                continue;
            }
            for c in 0..(2 * n) {
                aug[r][c] -= factor * aug[col][c];
            }
        }
    }
    let mut out = Vec::with_capacity(n * n);
    for row in &aug {
        for &v in &row[n..] {
            if !v.is_finite() {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::Tensor,
                    "ood_head.cov_inv",
                    origin,
                    "OOD 逆协方差含非有限值",
                ));
            }
            out.push(v as f32);
        }
    }
    Ok(out)
}

/// 基于 Welford 运行统计缓冲的马氏距离 OOD 检测头（`layers/ood_head.py::OODHead`）。
#[derive(Clone, Debug)]
pub struct OODHead {
    pub history_feature_dim: usize,
    pub action_feature_dim: usize,
    pub embed_dim: usize,
    pub hidden_dim: usize,
    pub epsilon: f64,
    pub min_support_samples: usize,
    pub w0: Tensor,
    pub b0: Tensor,
    pub w2: Tensor,
    pub b2: Tensor,
    pub w4: Tensor,
    pub b4: Tensor,
    pub support_count: i64,
    pub support_mean: Tensor,
    pub support_m2: Tensor,
}

impl OODHead {
    pub const DEFAULT_EPSILON: f64 = 1e-3;

    pub fn add_param_keys(prefix: &str, expected: &mut BTreeSet<String>) {
        for k in [
            "encoder.0.weight",
            "encoder.0.bias",
            "encoder.2.weight",
            "encoder.2.bias",
            "encoder.4.weight",
            "encoder.4.bias",
        ] {
            expected.insert(format!("{prefix}.{k}"));
        }
    }

    pub fn add_f32_buffer_keys(prefix: &str, expected: &mut BTreeSet<String>) {
        expected.insert(format!("{prefix}.support_mean"));
        expected.insert(format!("{prefix}.support_m2"));
    }

    pub fn add_i64_buffer_keys(prefix: &str, expected: &mut BTreeSet<String>) {
        expected.insert(format!("{prefix}.support_count"));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn init_params(
        spec: &InitSpec,
        seed: u64,
        prefix: &str,
        history_feature_dim: usize,
        action_feature_dim: usize,
        embed_dim: usize,
        hidden_dim: usize,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), GraphLfWorldError> {
        let in_dim = history_feature_dim + action_feature_dim;
        for (suffix, shape) in [
            ("encoder.0.weight", vec![hidden_dim, in_dim]),
            ("encoder.0.bias", vec![hidden_dim]),
            ("encoder.2.weight", vec![hidden_dim, hidden_dim]),
            ("encoder.2.bias", vec![hidden_dim]),
            ("encoder.4.weight", vec![embed_dim, hidden_dim]),
            ("encoder.4.bias", vec![embed_dim]),
        ] {
            let k = format!("{prefix}.{suffix}");
            let t = spec
                .gen_tensor(seed, &k, &shape, origin)
                .map_err(GraphLfWorldError::from)?;
            out.insert(k, t);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_named(
        prefix: &str,
        history_feature_dim: usize,
        action_feature_dim: usize,
        embed_dim: usize,
        hidden_dim: usize,
        epsilon: f64,
        min_support_samples: usize,
        params: &NamedTensors,
        f32_buffers: Option<&NamedTensors>,
        i64_buffers: Option<&BTreeMap<String, i64>>,
        origin: &str,
    ) -> Result<Self, GraphLfWorldError> {
        let in_dim = history_feature_dim + action_feature_dim;
        let (support_mean, support_m2) = match f32_buffers {
            Some(buf) => (
                require_f32(buf, &format!("{prefix}.support_mean"), &[embed_dim], origin)?
                    .detach()
                    .contiguous()
                    .map_err(|e| tensor_err(origin, "ood.support_mean", e))?,
                require_f32(
                    buf,
                    &format!("{prefix}.support_m2"),
                    &[embed_dim, embed_dim],
                    origin,
                )?
                .detach()
                .contiguous()
                .map_err(|e| tensor_err(origin, "ood.support_m2", e))?,
            ),
            None => (
                Tensor::zeros(embed_dim, DType::F32, &Device::Cpu)
                    .map_err(|e| tensor_err(origin, "ood.support_mean", e))?,
                Tensor::eye(embed_dim, DType::F32, &Device::Cpu)
                    .and_then(|e| e.affine(epsilon, 0.0))
                    .map_err(|e| tensor_err(origin, "ood.support_m2", e))?,
            ),
        };
        let support_count = match i64_buffers {
            Some(ibuf) => {
                let k = format!("{prefix}.support_count");
                let c = *ibuf.get(&k).ok_or_else(|| {
                    GraphLfWorldError::new(
                        GraphLfWorldErrorKind::IncompatibleCheckpoint,
                        k,
                        origin,
                        "缺少必需整数缓冲键",
                    )
                })?;
                if c < 0 {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::IncompatibleCheckpoint,
                        format!("{prefix}.support_count"),
                        origin,
                        "OOD support_count 不能为负",
                    ));
                }
                c
            }
            None => 0,
        };
        Ok(Self {
            history_feature_dim,
            action_feature_dim,
            embed_dim,
            hidden_dim,
            epsilon,
            min_support_samples,
            w0: require_f32(
                params,
                &format!("{prefix}.encoder.0.weight"),
                &[hidden_dim, in_dim],
                origin,
            )?,
            b0: require_f32(
                params,
                &format!("{prefix}.encoder.0.bias"),
                &[hidden_dim],
                origin,
            )?,
            w2: require_f32(
                params,
                &format!("{prefix}.encoder.2.weight"),
                &[hidden_dim, hidden_dim],
                origin,
            )?,
            b2: require_f32(
                params,
                &format!("{prefix}.encoder.2.bias"),
                &[hidden_dim],
                origin,
            )?,
            w4: require_f32(
                params,
                &format!("{prefix}.encoder.4.weight"),
                &[embed_dim, hidden_dim],
                origin,
            )?,
            b4: require_f32(
                params,
                &format!("{prefix}.encoder.4.bias"),
                &[embed_dim],
                origin,
            )?,
            support_count,
            support_mean,
            support_m2,
        })
    }

    pub fn insert_params(&self, prefix: &str, out: &mut NamedTensors) {
        out.insert(format!("{prefix}.encoder.0.weight"), self.w0.clone());
        out.insert(format!("{prefix}.encoder.0.bias"), self.b0.clone());
        out.insert(format!("{prefix}.encoder.2.weight"), self.w2.clone());
        out.insert(format!("{prefix}.encoder.2.bias"), self.b2.clone());
        out.insert(format!("{prefix}.encoder.4.weight"), self.w4.clone());
        out.insert(format!("{prefix}.encoder.4.bias"), self.b4.clone());
    }

    pub fn insert_f32_buffers(&self, prefix: &str, out: &mut NamedTensors) {
        out.insert(
            format!("{prefix}.support_mean"),
            self.support_mean.detach().clone(),
        );
        out.insert(
            format!("{prefix}.support_m2"),
            self.support_m2.detach().clone(),
        );
    }

    pub fn insert_i64_buffers(&self, prefix: &str, out: &mut BTreeMap<String, i64>) {
        out.insert(format!("{prefix}.support_count"), self.support_count);
    }

    pub fn reset_support(&mut self, origin: &str) -> Result<(), GraphLfWorldError> {
        self.support_count = 0;
        self.support_mean = Tensor::zeros(self.embed_dim, DType::F32, &Device::Cpu)
            .map_err(|e| tensor_err(origin, "ood.reset_mean", e))?;
        self.support_m2 = Tensor::eye(self.embed_dim, DType::F32, &Device::Cpu)
            .and_then(|e| e.affine(self.epsilon, 0.0))
            .map_err(|e| tensor_err(origin, "ood.reset_m2", e))?;
        Ok(())
    }

    pub fn encode(
        &self,
        history_embedding: &Tensor,
        action_embedding: &Tensor,
        origin: &str,
    ) -> Result<Tensor, GraphLfWorldError> {
        let (bh, dh) = history_embedding
            .dims2()
            .map_err(|e| tensor_err(origin, "ood.hist", e))?;
        let (ba, da) = action_embedding
            .dims2()
            .map_err(|e| tensor_err(origin, "ood.act", e))?;
        if bh != ba || dh != self.history_feature_dim || da != self.action_feature_dim {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "ood_head",
                origin,
                "OODHead 输入批次或特征维度不符",
            ));
        }
        let joint = Tensor::cat(&[history_embedding, action_embedding], 1)
            .map_err(|e| tensor_err(origin, "ood.joint", e))?;
        let h1 = linear_nd_f32(&joint, &self.w0, Some(&self.b0))
            .and_then(|t| t.gelu_erf())
            .map_err(|e| tensor_err(origin, "ood.l0", e))?;
        let h2 = linear_nd_f32(&h1, &self.w2, Some(&self.b2))
            .and_then(|t| t.gelu_erf())
            .map_err(|e| tensor_err(origin, "ood.l2", e))?;
        linear_nd_f32(&h2, &self.w4, Some(&self.b4)).map_err(|e| tensor_err(origin, "ood.l4", e))
    }

    pub fn update_support(&mut self, z_t: &Tensor, origin: &str) -> Result<(), GraphLfWorldError> {
        let batch = z_t.detach();
        let (n_new, dim) = batch
            .dims2()
            .map_err(|e| tensor_err(origin, "ood.update", e))?;
        if dim != self.embed_dim {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "z_t",
                origin,
                "OOD 支撑集更新嵌入维度不符",
            ));
        }
        if n_new == 0 {
            return Ok(());
        }
        let prev_count = self.support_count;
        let new_count = prev_count + (n_new as i64);
        let batch_mean = batch
            .mean(0)
            .map_err(|e| tensor_err(origin, "ood.bmean", e))?;
        if prev_count == 0 {
            let centered = batch
                .broadcast_sub(
                    &batch_mean
                        .unsqueeze(0)
                        .map_err(|e| tensor_err(origin, "ood.u0", e))?,
                )
                .map_err(|e| tensor_err(origin, "ood.c0", e))?;
            let m2 = centered
                .t()
                .and_then(|t| t.contiguous())
                .and_then(|t| t.matmul(&centered))
                .map_err(|e| tensor_err(origin, "ood.m2_0", e))?;
            self.support_mean = batch_mean;
            self.support_m2 = m2;
        } else {
            let delta = batch_mean
                .sub(&self.support_mean)
                .map_err(|e| tensor_err(origin, "ood.delta", e))?;
            let ratio = (n_new as f64) / (new_count as f64);
            let new_mean = self
                .support_mean
                .add(
                    &delta
                        .affine(ratio, 0.0)
                        .map_err(|e| tensor_err(origin, "ood.dr", e))?,
                )
                .map_err(|e| tensor_err(origin, "ood.nm", e))?;
            let centered_prev = batch
                .broadcast_sub(
                    &self
                        .support_mean
                        .unsqueeze(0)
                        .map_err(|e| tensor_err(origin, "ood.up", e))?,
                )
                .map_err(|e| tensor_err(origin, "ood.cp", e))?;
            let centered_new = batch
                .broadcast_sub(
                    &new_mean
                        .unsqueeze(0)
                        .map_err(|e| tensor_err(origin, "ood.un", e))?,
                )
                .map_err(|e| tensor_err(origin, "ood.cn", e))?;
            let batch_m2 = centered_prev
                .t()
                .and_then(|t| t.contiguous())
                .and_then(|t| t.matmul(&centered_new))
                .map_err(|e| tensor_err(origin, "ood.bm2", e))?;
            self.support_mean = new_mean;
            self.support_m2 = self
                .support_m2
                .add(&batch_m2)
                .map_err(|e| tensor_err(origin, "ood.m2_add", e))?;
        }
        self.support_count = new_count;
        Ok(())
    }

    pub fn forward(
        &mut self,
        history_embedding: &Tensor,
        action_embedding: &Tensor,
        training: bool,
        update_support: bool,
        origin: &str,
    ) -> Result<(Tensor, Tensor), GraphLfWorldError> {
        let z_t = self.encode(history_embedding, action_embedding, origin)?;
        if update_support && training {
            self.update_support(&z_t, origin)?;
        }
        let batch = z_t.dim(0).map_err(|e| tensor_err(origin, "ood.batch", e))?;
        if (self.support_count as usize) < self.min_support_samples {
            let zeros = Tensor::zeros(batch, DType::F32, z_t.device())
                .map_err(|e| tensor_err(origin, "ood.zeros", e))?;
            return Ok((z_t, zeros));
        }

        let denom = (self.support_count - 1).max(1) as f64;
        let eye = Tensor::eye(self.embed_dim, DType::F32, z_t.device())
            .and_then(|e| e.affine(self.epsilon, 0.0))
            .map_err(|e| tensor_err(origin, "ood.eye", e))?;
        let cov = self
            .support_m2
            .detach()
            .affine(1.0 / denom, 0.0)
            .and_then(|t| t.add(&eye))
            .map_err(|e| tensor_err(origin, "ood.cov", e))?;
        let cov_rows = cov
            .to_vec2::<f32>()
            .map_err(|e| tensor_err(origin, "ood.cov_vec", e))?;
        let inv_flat = invert_spd_matrix(&cov_rows, origin)?;
        let cov_inv = Tensor::from_vec(inv_flat, (self.embed_dim, self.embed_dim), z_t.device())
            .map_err(|e| tensor_err(origin, "ood.cov_inv", e))?;

        let mean_row = self
            .support_mean
            .detach()
            .unsqueeze(0)
            .map_err(|e| tensor_err(origin, "ood.mean_u", e))?;
        let diff = z_t
            .broadcast_sub(&mean_row)
            .map_err(|e| tensor_err(origin, "ood.diff", e))?;
        let mahal_sq = diff
            .matmul(&cov_inv)
            .and_then(|t| t.mul(&diff))
            .and_then(|t| t.sum(1))
            .and_then(|t| t.relu())
            .map_err(|e| tensor_err(origin, "ood.mahal", e))?;
        let d_ood = mahal_sq
            .affine(1.0, 1e-12)
            .and_then(|t| t.sqrt())
            .map_err(|e| tensor_err(origin, "ood.sqrt", e))?;
        Ok((z_t, d_ood))
    }
}

/// 高斯 NLL 不确定度头（`layers/nll_head.py::NLLHead`）。
#[derive(Clone, Debug)]
pub struct NLLHead {
    pub feature_dim: usize,
    pub pred_len: usize,
    pub out_dim: usize,
    pub hidden_dim: usize,
    pub sigma_floor: f64,
    pub shared0_w: Tensor,
    pub shared0_b: Tensor,
    pub shared2_w: Tensor,
    pub shared2_b: Tensor,
    pub mean_w: Tensor,
    pub mean_b: Tensor,
    pub logvar_w: Tensor,
    pub logvar_b: Tensor,
}

impl NLLHead {
    pub fn eff_hidden_dim(feature_dim: usize, hidden_dim: Option<usize>) -> usize {
        hidden_dim
            .filter(|&v| v > 0)
            .unwrap_or_else(|| feature_dim.max(32))
    }

    pub fn add_keys(prefix: &str, expected: &mut BTreeSet<String>) {
        for k in [
            "shared.0.weight",
            "shared.0.bias",
            "shared.2.weight",
            "shared.2.bias",
            "mean_head.weight",
            "mean_head.bias",
            "logvar_head.weight",
            "logvar_head.bias",
        ] {
            expected.insert(format!("{prefix}.{k}"));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn init_params(
        spec: &InitSpec,
        seed: u64,
        prefix: &str,
        feature_dim: usize,
        out_dim: usize,
        hidden_dim: usize,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), GraphLfWorldError> {
        for (suffix, shape) in [
            ("shared.0.weight", vec![hidden_dim, feature_dim]),
            ("shared.0.bias", vec![hidden_dim]),
            ("shared.2.weight", vec![hidden_dim, hidden_dim]),
            ("shared.2.bias", vec![hidden_dim]),
            ("mean_head.weight", vec![out_dim, hidden_dim]),
            ("mean_head.bias", vec![out_dim]),
            ("logvar_head.weight", vec![out_dim, hidden_dim]),
            ("logvar_head.bias", vec![out_dim]),
        ] {
            let k = format!("{prefix}.{suffix}");
            let t = spec
                .gen_tensor(seed, &k, &shape, origin)
                .map_err(GraphLfWorldError::from)?;
            out.insert(k, t);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_named(
        prefix: &str,
        feature_dim: usize,
        pred_len: usize,
        out_dim: usize,
        hidden_dim: usize,
        sigma_floor: f64,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, GraphLfWorldError> {
        if !sigma_floor.is_finite() || sigma_floor <= 0.0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "nll_sigma_floor",
                origin,
                "nll_sigma_floor 须为正有限浮点数",
            ));
        }
        Ok(Self {
            feature_dim,
            pred_len,
            out_dim,
            hidden_dim,
            sigma_floor,
            shared0_w: require_f32(
                params,
                &format!("{prefix}.shared.0.weight"),
                &[hidden_dim, feature_dim],
                origin,
            )?,
            shared0_b: require_f32(
                params,
                &format!("{prefix}.shared.0.bias"),
                &[hidden_dim],
                origin,
            )?,
            shared2_w: require_f32(
                params,
                &format!("{prefix}.shared.2.weight"),
                &[hidden_dim, hidden_dim],
                origin,
            )?,
            shared2_b: require_f32(
                params,
                &format!("{prefix}.shared.2.bias"),
                &[hidden_dim],
                origin,
            )?,
            mean_w: require_f32(
                params,
                &format!("{prefix}.mean_head.weight"),
                &[out_dim, hidden_dim],
                origin,
            )?,
            mean_b: require_f32(
                params,
                &format!("{prefix}.mean_head.bias"),
                &[out_dim],
                origin,
            )?,
            logvar_w: require_f32(
                params,
                &format!("{prefix}.logvar_head.weight"),
                &[out_dim, hidden_dim],
                origin,
            )?,
            logvar_b: require_f32(
                params,
                &format!("{prefix}.logvar_head.bias"),
                &[out_dim],
                origin,
            )?,
        })
    }

    pub fn insert_params(&self, prefix: &str, out: &mut NamedTensors) {
        out.insert(format!("{prefix}.shared.0.weight"), self.shared0_w.clone());
        out.insert(format!("{prefix}.shared.0.bias"), self.shared0_b.clone());
        out.insert(format!("{prefix}.shared.2.weight"), self.shared2_w.clone());
        out.insert(format!("{prefix}.shared.2.bias"), self.shared2_b.clone());
        out.insert(format!("{prefix}.mean_head.weight"), self.mean_w.clone());
        out.insert(format!("{prefix}.mean_head.bias"), self.mean_b.clone());
        out.insert(
            format!("{prefix}.logvar_head.weight"),
            self.logvar_w.clone(),
        );
        out.insert(format!("{prefix}.logvar_head.bias"), self.logvar_b.clone());
    }

    pub fn forward(
        &self,
        hidden_seq: &Tensor,
        origin: &str,
    ) -> Result<(Tensor, Tensor), GraphLfWorldError> {
        let (_b, _h, feat) = hidden_seq
            .dims3()
            .map_err(|e| tensor_err(origin, "nll.in", e))?;
        if feat != self.feature_dim {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "hidden_seq",
                origin,
                "NLLHead 输入特征维度与配置不符",
            ));
        }
        let z1 = linear_nd_f32(hidden_seq, &self.shared0_w, Some(&self.shared0_b))
            .and_then(|t| t.gelu_erf())
            .map_err(|e| tensor_err(origin, "nll.s0", e))?;
        let z = linear_nd_f32(&z1, &self.shared2_w, Some(&self.shared2_b))
            .and_then(|t| t.gelu_erf())
            .map_err(|e| tensor_err(origin, "nll.s2", e))?;
        let mu = linear_nd_f32(&z, &self.mean_w, Some(&self.mean_b))
            .map_err(|e| tensor_err(origin, "nll.mu", e))?;
        let raw_lv = linear_nd_f32(&z, &self.logvar_w, Some(&self.logvar_b))
            .map_err(|e| tensor_err(origin, "nll.lv", e))?;
        let min_log = (2.0 * self.sigma_floor.ln()) as f32;
        let log_sigma_sq = raw_lv
            .clamp(min_log, 20.0_f32)
            .map_err(|e| tensor_err(origin, "nll.clamp", e))?;
        Ok((mu, log_sigma_sq))
    }

    /// 对角高斯负对数似然损失（Eq. 34）。
    pub fn gaussian_nll(
        mu: &Tensor,
        log_sigma_sq: &Tensor,
        target: &Tensor,
        mask: Option<&Tensor>,
        origin: &str,
    ) -> Result<Tensor, GraphLfWorldError> {
        if mu.dims() != log_sigma_sq.dims() || mu.dims() != target.dims() {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "nll_loss",
                origin,
                "gaussian_nll 输入张量形状不一致",
            ));
        }
        let sigma_sq = log_sigma_sq
            .exp()
            .map_err(|e| tensor_err(origin, "nll.exp", e))?;
        let sq_err = mu
            .sub(target)
            .and_then(|d| d.sqr())
            .and_then(|s| s.div(&sigma_sq))
            .map_err(|e| tensor_err(origin, "nll.sq", e))?;
        let log_2pi = (2.0 * std::f64::consts::PI).ln();
        let elem = log_sigma_sq
            .add(&sq_err)
            .and_then(|t| t.affine(0.5, 0.5 * log_2pi))
            .map_err(|e| tensor_err(origin, "nll.elem", e))?;
        match mask {
            None => elem
                .mean_all()
                .map_err(|e| tensor_err(origin, "nll.mean", e)),
            Some(m) => {
                let m_exp = if m.dims() == elem.dims() {
                    m.clone()
                } else {
                    m.broadcast_as(elem.dims())
                        .map_err(|e| tensor_err(origin, "nll.mask", e))?
                };
                let denom = m_exp
                    .sum_all()
                    .and_then(|s| s.clamp(1.0_f32, f32::INFINITY))
                    .map_err(|e| tensor_err(origin, "nll.denom", e))?;
                elem.mul(&m_exp)
                    .and_then(|t| t.sum_all())
                    .and_then(|s| s.div(&denom))
                    .map_err(|e| tensor_err(origin, "nll.masked_mean", e))
            }
        }
    }

    /// 原始高斯超界概率（`side`: `"upper"` / `"lower"` / `"outside"`）。
    pub fn exceed_probability(
        mu: &Tensor,
        log_sigma_sq: &Tensor,
        threshold: f64,
        side: &str,
        origin: &str,
    ) -> Result<Tensor, GraphLfWorldError> {
        if !threshold.is_finite() {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "threshold",
                origin,
                "超界阈值须为有限浮点数",
            ));
        }
        if mu.dims() != log_sigma_sq.dims() {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "exceed_probability",
                origin,
                "mu 与 log_sigma_sq 形状不一致",
            ));
        }
        let sigma = log_sigma_sq
            .affine(0.5, 0.0)
            .and_then(|t| t.exp())
            .and_then(|t| t.clamp(1e-6_f32, f32::INFINITY))
            .map_err(|e| tensor_err(origin, "nll.sigma", e))?;
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        match side {
            "upper" | "lower" => {
                let z = mu
                    .affine(-1.0, threshold)
                    .and_then(|d| d.div(&sigma))
                    .and_then(|v| v.affine(inv_sqrt2, 0.0))
                    .map_err(|e| tensor_err(origin, "nll.z", e))?;
                let cdf = z
                    .erf()
                    .and_then(|e| e.affine(0.5, 0.5))
                    .map_err(|e| tensor_err(origin, "nll.cdf", e))?;
                if side == "upper" {
                    cdf.affine(-1.0, 1.0)
                        .map_err(|e| tensor_err(origin, "nll.upper", e))
                } else {
                    Ok(cdf)
                }
            }
            "outside" => {
                let half = threshold.max(0.0) as f32;
                let half_t = Tensor::full(half, mu.dims(), mu.device())
                    .map_err(|e| tensor_err(origin, "nll.half", e))?;
                let z_hi = half_t
                    .div(&sigma)
                    .and_then(|v| v.affine(inv_sqrt2, 0.0))
                    .map_err(|e| tensor_err(origin, "nll.z_hi", e))?;
                z_hi.erf()
                    .and_then(|e| e.affine(-1.0, 1.0))
                    .map_err(|e| tensor_err(origin, "nll.outside", e))
            }
            _ => Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "side",
                origin,
                "side 须为 upper、lower 或 outside",
            )),
        }
    }
}

struct RawStTensor {
    dtype: StDtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl View for &RawStTensor {
    fn dtype(&self) -> StDtype {
        self.dtype
    }
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.data)
    }
    fn data_len(&self) -> usize {
        self.data.len()
    }
}

/// 将 `f32` 参数/缓冲与 `i64` 标量缓冲一并序列化为 `.safetensors` 字节流。
pub fn encode_glw_safetensors(
    params: &NamedTensors,
    f32_buffers: &NamedTensors,
    i64_buffers: &BTreeMap<String, i64>,
    origin: &str,
) -> Result<Vec<u8>, GraphLfWorldError> {
    let mut entries = BTreeMap::<String, RawStTensor>::new();
    for (name, tensor) in params.iter().chain(f32_buffers.iter()) {
        if entries.contains_key(name) {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                name.clone(),
                origin,
                "参数与缓冲键冲突",
            ));
        }
        let flat = tensor
            .detach()
            .contiguous()
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| tensor_err(origin, name, e))?;
        let mut bytes = Vec::with_capacity(flat.len() * 4);
        for v in flat {
            if !v.is_finite() {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::Tensor,
                    name.clone(),
                    origin,
                    "权重或缓冲含非有限值",
                ));
            }
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        entries.insert(
            name.clone(),
            RawStTensor {
                dtype: StDtype::F32,
                shape: tensor.dims().to_vec(),
                data: bytes,
            },
        );
    }
    for (name, &val) in i64_buffers {
        if entries.contains_key(name) {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                name.clone(),
                origin,
                "整数缓冲与张量键冲突",
            ));
        }
        let shape = if name == "ood_head.support_count" {
            vec![1]
        } else {
            Vec::new()
        };
        entries.insert(
            name.clone(),
            RawStTensor {
                dtype: StDtype::I64,
                shape,
                data: val.to_le_bytes().to_vec(),
            },
        );
    }
    safetensors::tensor::serialize(entries.iter().map(|(k, v)| (k.as_str(), v)), None).map_err(
        |_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                "weights",
                origin,
                "safetensors 序列化失败",
            )
        },
    )
}

/// 从 `.safetensors` 字节流反序列化全部 `f32` 张量与 `i64` 标量缓冲。
pub fn decode_glw_safetensors(
    bytes: &[u8],
    origin: &str,
) -> Result<(NamedTensors, BTreeMap<String, i64>), GraphLfWorldError> {
    let tensors = SafeTensors::deserialize(bytes).map_err(|_| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::IncompatibleCheckpoint,
            "weights",
            origin,
            "safetensors 解析失败",
        )
    })?;
    let mut f32_map = NamedTensors::new();
    let mut i64_map = BTreeMap::new();
    for name in tensors.names() {
        let view = tensors.tensor(name).map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                name,
                origin,
                "读取张量视图失败",
            )
        })?;
        match view.dtype() {
            StDtype::F32 => {
                let raw = view.data();
                if raw.len() % 4 != 0 {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::IncompatibleCheckpoint,
                        name,
                        origin,
                        "F32 张量字节长度非法",
                    ));
                }
                let mut vals = Vec::with_capacity(raw.len() / 4);
                for chunk in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if !v.is_finite() {
                        return Err(GraphLfWorldError::new(
                            GraphLfWorldErrorKind::IncompatibleCheckpoint,
                            name,
                            origin,
                            "F32 张量含非有限值",
                        ));
                    }
                    vals.push(v);
                }
                let t = Tensor::from_vec(vals, view.shape(), &Device::Cpu)
                    .map_err(|e| tensor_err(origin, name, e))?;
                f32_map.insert(name.to_owned(), t);
            }
            StDtype::I64 => {
                let raw = view.data();
                let expected_shape: &[usize] = if name == "ood_head.support_count" {
                    &[1]
                } else {
                    &[]
                };
                if raw.len() != 8 || view.shape() != expected_shape {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::IncompatibleCheckpoint,
                        name,
                        origin,
                        "I64 缓冲形状与键契约不符",
                    ));
                }
                let v = i64::from_le_bytes([
                    raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                ]);
                i64_map.insert(name.to_owned(), v);
            }
            _ => {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    name,
                    origin,
                    "仅支持 F32 与 I64 张量",
                ));
            }
        }
    }
    Ok((f32_map, i64_map))
}
