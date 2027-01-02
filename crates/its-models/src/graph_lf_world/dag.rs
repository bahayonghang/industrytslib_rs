//! DAG 时间/通道双分支外生因果预测模型（#25，CPU f32 原生可微实现）。
//!
//! 上游来源：
//! - Repository: `https://github.com/decisionintelligence/DAG`
//! - Commit SHA: `0758990e2c73bb54138ea3e7b11a35cbc5476bcc`
//! - License: MIT License, Copyright (c) 2025 ZY LI
//!
//! MIT License
//!
//! Copyright (c) 2025 ZY LI
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy
//! of this software and associated documentation files (the "Software"), to deal
//! in the Software without restriction, including without limitation the rights
//! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//! copies of the Software, and to permit persons to whom the Software is
//! furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in all
//! copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//! OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//! SOFTWARE.

use std::collections::BTreeSet;

use candle_core::{CpuStorage, CustomOp2, DType, Layout, Shape, Tensor};
use its_nn::attention::{
    LayerNorm, apply_activation, replication_pad_right, sinusoidal_pe, softmax_dim, unfold_last_dim,
};
use its_nn::tensor_ops::sigmoid_f32;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    DAG_ID, GraphLfWorldError, GraphLfWorldErrorKind, GraphLfWorldModel, InitSpec, NamedTensors,
    check_dropout_zero, check_exact_keys, check_finite_f32, require_f32, tensor_err,
};

pub const DAG_SOURCE_URL: &str = "https://github.com/decisionintelligence/DAG";
pub const DAG_SOURCE_SHA: &str = "0758990e2c73bb54138ea3e7b11a35cbc5476bcc";
pub const DAG_SOURCE_LICENSE: &str = "MIT (Copyright (c) 2025 ZY LI)";
pub const DAG_UPSTREAM_LICENSE: &str = "\
MIT License

Copyright (c) 2025 ZY LI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the \"Software\"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
";

const PE_MAX_LEN: usize = 5000;

fn default_series_dim() -> usize {
    1
}
fn default_patch_len() -> usize {
    16
}
fn default_stride() -> usize {
    8
}
fn default_true() -> bool {
    true
}
fn default_false() -> bool {
    false
}
fn default_alpha() -> f64 {
    0.2
}
fn default_beta() -> f64 {
    0.1
}
fn default_d_model() -> usize {
    512
}
fn default_d_ff() -> usize {
    2048
}
fn default_n_heads() -> usize {
    8
}
fn default_e_layers() -> usize {
    2
}
fn default_dropout() -> f64 {
    0.0
}
fn default_factor() -> usize {
    1
}
fn default_activation() -> String {
    "gelu".into()
}
fn default_huber_delta() -> f64 {
    0.5
}

/// DAG 辅助因果损失类型。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DagCriterion {
    Mae,
    Mse,
    Huber(f64),
}

impl DagCriterion {
    pub fn compute(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        let diff = pred
            .sub(target)
            .map_err(|e| tensor_err(DAG_ID, "criterion_diff", e))?;
        match *self {
            Self::Mae => diff
                .abs()
                .and_then(|a| a.mean_all())
                .map_err(|e| tensor_err(DAG_ID, "criterion_mae", e)),
            Self::Mse => diff
                .sqr()
                .and_then(|s| s.mean_all())
                .map_err(|e| tensor_err(DAG_ID, "criterion_mse", e)),
            Self::Huber(delta) => {
                let abs_d = diff.abs().map_err(|e| tensor_err(DAG_ID, "huber_abs", e))?;
                let delta_t = Tensor::full(delta as f32, abs_d.dims(), abs_d.device())
                    .map_err(|e| tensor_err(DAG_ID, "huber_delta", e))?;
                let mask = abs_d
                    .lt(&delta_t)
                    .map_err(|e| tensor_err(DAG_ID, "huber_mask", e))?;
                let quad = diff
                    .sqr()
                    .and_then(|s| s.affine(0.5, 0.0))
                    .map_err(|e| tensor_err(DAG_ID, "huber_quad", e))?;
                let lin = abs_d
                    .affine(delta, -0.5 * delta * delta)
                    .map_err(|e| tensor_err(DAG_ID, "huber_lin", e))?;
                mask.where_cond(&quad, &lin)
                    .and_then(|v| v.mean_all())
                    .map_err(|e| tensor_err(DAG_ID, "huber_mean", e))
            }
        }
    }
}

/// DAG 模型配置。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DagConfig {
    pub seq_len: usize,
    pub pred_len: usize,
    pub enc_in: usize,
    #[serde(default = "default_series_dim")]
    pub series_dim: usize,
    #[serde(default = "default_patch_len")]
    pub patch_len: usize,
    #[serde(default = "default_stride")]
    pub stride: usize,
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    #[serde(default = "default_d_ff")]
    pub d_ff: usize,
    #[serde(default = "default_n_heads")]
    pub n_heads: usize,
    #[serde(default = "default_e_layers")]
    pub e_layers: usize,
    #[serde(default = "default_dropout")]
    pub dropout: f64,
    #[serde(default = "default_factor")]
    pub factor: usize,
    #[serde(default = "default_activation")]
    pub activation: String,
    #[serde(default = "default_alpha")]
    pub alpha: f64,
    #[serde(default = "default_beta")]
    pub beta: f64,
    #[serde(default = "default_true")]
    pub use_t: bool,
    #[serde(default = "default_true")]
    pub use_c: bool,
    #[serde(default = "default_true")]
    pub use_t_exog: bool,
    #[serde(default = "default_true")]
    pub use_c_exog: bool,
    #[serde(default = "default_false")]
    pub infer_use_future: bool,
    #[serde(default)]
    pub criterion: Option<String>,
    #[serde(default)]
    pub loss: Option<String>,
    #[serde(default = "default_huber_delta")]
    pub huber_delta: f64,
}

impl DagConfig {
    pub fn resolve_criterion(&self) -> Result<DagCriterion, GraphLfWorldError> {
        let candidate = self.criterion.as_deref().or(self.loss.as_deref());
        match candidate {
            None => Ok(DagCriterion::Mae),
            Some(raw) => match raw.to_ascii_uppercase().as_str() {
                "MAE" | "L1" => Ok(DagCriterion::Mae),
                "MSE" => Ok(DagCriterion::Mse),
                "HUBER" => {
                    if !self.huber_delta.is_finite() || self.huber_delta <= 0.0 {
                        return Err(GraphLfWorldError::new(
                            GraphLfWorldErrorKind::InvalidConfig,
                            "huber_delta",
                            DAG_ID,
                            "DAG 的 huber_delta 必须为正有限数值",
                        ));
                    }
                    Ok(DagCriterion::Huber(self.huber_delta))
                }
                _ => Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidConfig,
                    "criterion",
                    DAG_ID,
                    "DAG 不支持的损失函数",
                )),
            },
        }
    }

    pub fn validate(&self) -> Result<(), GraphLfWorldError> {
        if self.seq_len == 0 || self.pred_len == 0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "seq_len",
                DAG_ID,
                "DAG 的 seq_len 与 pred_len 必须为正",
            ));
        }
        if self.series_dim != 1 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "series_dim",
                DAG_ID,
                "DAG 首版仅支持 series_dim=1",
            ));
        }
        if self.enc_in <= self.series_dim {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "enc_in",
                DAG_ID,
                "DAG 需要至少一列外生变量",
            ));
        }
        if self.patch_len == 0 || self.stride == 0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "patch_len",
                DAG_ID,
                "DAG patch_len 和 stride 必须为正",
            ));
        }
        if self.seq_len < self.patch_len {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "seq_len",
                DAG_ID,
                "DAG seq_len 不能小于 patch_len",
            ));
        }
        if !(self.use_t && self.use_c) {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "use_t",
                DAG_ID,
                "DAG 首版要求 use_t 与 use_c 同时启用",
            ));
        }
        if self.d_model < 4 || self.d_ff == 0 || self.n_heads == 0 || self.e_layers == 0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "d_model",
                DAG_ID,
                "DAG 编码器维度参数非法",
            ));
        }
        if !self.d_model.is_multiple_of(self.n_heads) {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "d_model",
                DAG_ID,
                "DAG d_model 须能被 n_heads 整除",
            ));
        }
        if !self.alpha.is_finite() || !self.beta.is_finite() {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "alpha",
                DAG_ID,
                "DAG 的 alpha 与 beta 须为有限数值",
            ));
        }
        check_dropout_zero(self.dropout, DAG_ID)?;
        if self.activation != "relu" && self.activation != "gelu" {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "activation",
                DAG_ID,
                "DAG 仅支持 relu 或 gelu 激活函数",
            ));
        }
        let _ = self.head_nf()?;
        let _ = self.resolve_criterion()?;
        Ok(())
    }

    pub fn exog_dim(&self) -> usize {
        self.enc_in.saturating_sub(self.series_dim)
    }

    pub fn num_patches(&self) -> Result<usize, GraphLfWorldError> {
        if self.patch_len == 0 || self.stride == 0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "patch_len",
                DAG_ID,
                "DAG patch_len 和 stride 必须为正",
            ));
        }
        let span = self.seq_len.checked_sub(self.patch_len).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "seq_len",
                DAG_ID,
                "DAG seq_len 不能小于 patch_len",
            )
        })?;
        let base = span.checked_div(self.stride).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "stride",
                DAG_ID,
                "DAG stride 必须为正",
            )
        })?;
        base.checked_add(2).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "seq_len",
                DAG_ID,
                "DAG patch 数量溢出",
            )
        })
    }

    pub fn head_nf(&self) -> Result<usize, GraphLfWorldError> {
        let patches = self.num_patches()?;
        self.d_model.checked_mul(patches).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "d_model",
                DAG_ID,
                "DAG head_nf 维度溢出",
            )
        })
    }
}

/// 精确 f32 偏置加，反向传播用 f64 归约以消除 L1 损失对称正负符号求和的 1-ULP 残余噪声。
struct BiasAddOp;

impl CustomOp2 for BiasAddOp {
    fn name(&self) -> &'static str {
        "dag_bias_add"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        if !l1.is_contiguous() || !l2.is_contiguous() {
            candle_core::bail!("dag_bias_add 需要连续输入张量");
        }
        let y = s1.as_slice::<f32>()?;
        let b = s2.as_slice::<f32>()?;
        let (rows, cols) = l1.shape().dims2()?;
        let b_cols = l2.shape().dims1()?;
        if cols != b_cols {
            candle_core::bail!("dag_bias_add 偏置宽度不符");
        }
        let y_off = l1.start_offset();
        let b_off = l2.start_offset();
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let row_base = y_off + r * cols;
            for c in 0..cols {
                out.push(y[row_base + c] + b[b_off + c]);
            }
        }
        Ok((CpuStorage::F32(out), l1.shape().clone()))
    }

    fn bwd(
        &self,
        _arg1: &Tensor,
        arg2: &Tensor,
        _res: &Tensor,
        grad_res: &Tensor,
    ) -> candle_core::Result<(Option<Tensor>, Option<Tensor>)> {
        let (rows, cols) = grad_res.dims2()?;
        let g = grad_res
            .detach()
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut acc = vec![0.0_f64; cols];
        for r in 0..rows {
            let base = r * cols;
            for c in 0..cols {
                acc[c] += g[base + c] as f64;
            }
        }
        let gb: Vec<f32> = acc.into_iter().map(|v| v as f32).collect();
        let gb_t = Tensor::from_vec(gb, cols, arg2.device())?;
        Ok((Some(grad_res.clone()), Some(gb_t)))
    }
}

fn linear_nd_f32(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> candle_core::Result<Tensor> {
    let dims = x.dims().to_vec();
    let (out_dim, in_dim) = weight.dims2()?;
    let last = *dims
        .last()
        .ok_or_else(|| candle_core::Error::Msg("输入维度为空".into()))?;
    if last != in_dim {
        candle_core::bail!("linear_nd_f32 输入宽度不符：期望 {in_dim}，实际 {last}");
    }
    let rows: usize = dims[..dims.len() - 1].iter().product();
    let flat = x.contiguous()?.reshape((rows, in_dim))?;
    let mut y = flat.matmul(&weight.t()?.contiguous()?)?;
    if let Some(b) = bias {
        let b_dim = b.dims1()?;
        if b_dim != out_dim {
            candle_core::bail!("linear_nd_f32 偏置宽度不符：期望 {out_dim}，实际 {b_dim}");
        }
        y = y.contiguous()?.apply_op2(&b.contiguous()?, BiasAddOp)?;
    }
    let mut out_dims = dims;
    let last_mut = out_dims
        .last_mut()
        .ok_or_else(|| candle_core::Error::Msg("输出维度为空".into()))?;
    *last_mut = out_dim;
    y.reshape(out_dims)
}

fn stable_sigmoid(x: &Tensor) -> candle_core::Result<Tensor> {
    sigmoid_f32(x)
}

fn sample_stats_detached(x: &Tensor) -> Result<(Tensor, Tensor), GraphLfWorldError> {
    let means = x
        .mean_keepdim(1)
        .map_err(|e| tensor_err(DAG_ID, "sample_mean", e))?
        .detach();
    let diff = x
        .broadcast_sub(&means)
        .map_err(|e| tensor_err(DAG_ID, "sample_diff", e))?;
    let var = diff
        .sqr()
        .and_then(|s| s.mean_keepdim(1))
        .map_err(|e| tensor_err(DAG_ID, "sample_var", e))?;
    let stdev = var
        .affine(1.0, 1e-5)
        .and_then(|v| v.sqrt())
        .map_err(|e| tensor_err(DAG_ID, "sample_std", e))?
        .detach();
    Ok((means, stdev))
}

fn sample_norm(x: &Tensor, means: &Tensor, stdev: &Tensor) -> Result<Tensor, GraphLfWorldError> {
    x.broadcast_sub(means)
        .and_then(|v| v.broadcast_div(stdev))
        .map_err(|e| tensor_err(DAG_ID, "sample_norm", e))
}

fn sample_denorm(x: &Tensor, means: &Tensor, stdev: &Tensor) -> Result<Tensor, GraphLfWorldError> {
    x.broadcast_mul(stdev)
        .and_then(|v| v.broadcast_add(means))
        .map_err(|e| tensor_err(DAG_ID, "sample_denorm", e))
}

#[derive(Clone, Debug)]
struct DagAttentionLayer {
    query_w: Tensor,
    query_b: Tensor,
    key_w: Tensor,
    key_b: Tensor,
    value_w: Tensor,
    value_b: Tensor,
    out_w: Tensor,
    out_b: Tensor,
    n_heads: usize,
    output_attention: bool,
}

impl DagAttentionLayer {
    /// 忽略 `attn_mask`；当提供 `exog_attn` 时按上游执行双 softmax 注入。
    fn forward(
        &self,
        x: &Tensor,
        exog_attn: Option<&Tensor>,
        attn_alpha: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>), GraphLfWorldError> {
        let (batch, length, d_model) = x.dims3().map_err(|e| tensor_err(DAG_ID, "attn_in", e))?;
        let head_dim = d_model / self.n_heads;
        let scale = 1.0_f64 / (head_dim as f64).sqrt();

        let q = linear_nd_f32(x, &self.query_w, Some(&self.query_b))
            .and_then(|t| t.reshape((batch, length, self.n_heads, head_dim)))
            .and_then(|t| t.permute((0, 2, 1, 3)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(DAG_ID, "attn_q", e))?;
        let k_t = linear_nd_f32(x, &self.key_w, Some(&self.key_b))
            .and_then(|t| t.reshape((batch, length, self.n_heads, head_dim)))
            .and_then(|t| t.permute((0, 2, 3, 1)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(DAG_ID, "attn_k", e))?;
        let v = linear_nd_f32(x, &self.value_w, Some(&self.value_b))
            .and_then(|t| t.reshape((batch, length, self.n_heads, head_dim)))
            .and_then(|t| t.permute((0, 2, 1, 3)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(DAG_ID, "attn_v", e))?;

        let scores = q
            .matmul(&k_t)
            .and_then(|s| s.affine(scale, 0.0))
            .map_err(|e| tensor_err(DAG_ID, "attn_scores", e))?;
        let mut attention =
            softmax_dim(&scores, 3).map_err(|e| tensor_err(DAG_ID, "attn_softmax1", e))?;
        if let Some(exog) = exog_attn {
            let injected = match attn_alpha {
                Some(alpha) => attention
                    .add(
                        &exog
                            .broadcast_mul(alpha)
                            .map_err(|e| tensor_err(DAG_ID, "attn_alpha", e))?,
                    )
                    .map_err(|e| tensor_err(DAG_ID, "attn_inject", e))?,
                None => attention
                    .add(
                        &exog
                            .affine(0.5, 0.0)
                            .map_err(|e| tensor_err(DAG_ID, "attn_half", e))?,
                    )
                    .map_err(|e| tensor_err(DAG_ID, "attn_inject", e))?,
            };
            attention =
                softmax_dim(&injected, 3).map_err(|e| tensor_err(DAG_ID, "attn_softmax2", e))?;
        }
        let values_out = attention
            .contiguous()
            .and_then(|a| a.matmul(&v))
            .and_then(|o| o.permute((0, 2, 1, 3)))
            .and_then(|o| o.contiguous())
            .and_then(|o| o.reshape((batch, length, d_model)))
            .map_err(|e| tensor_err(DAG_ID, "attn_values_out", e))?;
        let proj = linear_nd_f32(&values_out, &self.out_w, Some(&self.out_b))
            .map_err(|e| tensor_err(DAG_ID, "attn_out_proj", e))?;
        let ret_attn = if self.output_attention {
            Some(attention)
        } else {
            None
        };
        Ok((proj, ret_attn))
    }
}

#[derive(Clone, Debug)]
struct DagEncoderLayer {
    attention: DagAttentionLayer,
    conv1_w: Tensor,
    conv1_b: Tensor,
    conv2_w: Tensor,
    conv2_b: Tensor,
    norm1: LayerNorm,
    norm2: LayerNorm,
    activation: String,
}

impl DagEncoderLayer {
    fn forward(
        &self,
        x: &Tensor,
        exog_attn: Option<&Tensor>,
        attn_alpha: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>), GraphLfWorldError> {
        let (new_x, attn) = self.attention.forward(x, exog_attn, attn_alpha)?;
        let x = x
            .add(&new_x)
            .and_then(|v| self.norm1.forward(&v))
            .map_err(|e| tensor_err(DAG_ID, "enc_norm1", e))?;
        let (d_ff, d_model, _) = self
            .conv1_w
            .dims3()
            .map_err(|e| tensor_err(DAG_ID, "enc_conv1_shape", e))?;
        let w1 = self
            .conv1_w
            .reshape((d_ff, d_model))
            .map_err(|e| tensor_err(DAG_ID, "enc_conv1_w", e))?;
        let w2 = self
            .conv2_w
            .reshape((d_model, d_ff))
            .map_err(|e| tensor_err(DAG_ID, "enc_conv2_w", e))?;
        let y = linear_nd_f32(&x, &w1, Some(&self.conv1_b))
            .and_then(|v| apply_activation(&v, &self.activation))
            .and_then(|v| linear_nd_f32(&v, &w2, Some(&self.conv2_b)))
            .map_err(|e| tensor_err(DAG_ID, "enc_ffn", e))?;
        let out = x
            .add(&y)
            .and_then(|v| self.norm2.forward(&v))
            .map_err(|e| tensor_err(DAG_ID, "enc_norm2", e))?;
        Ok((out, attn))
    }
}

#[derive(Clone, Debug)]
struct DagEncoder {
    attn_layers: Vec<DagEncoderLayer>,
    norm: LayerNorm,
}

impl DagEncoder {
    fn forward(
        &self,
        x: &Tensor,
        exog_attns: Option<&[Option<Tensor>]>,
        attn_alpha: Option<&Tensor>,
    ) -> Result<(Tensor, Vec<Option<Tensor>>), GraphLfWorldError> {
        let mut h = x.clone();
        let mut attns = Vec::with_capacity(self.attn_layers.len());
        for (idx, layer) in self.attn_layers.iter().enumerate() {
            let exog = exog_attns
                .and_then(|list| list.get(idx))
                .and_then(|opt| opt.as_ref());
            let (next_h, attn) = layer.forward(&h, exog, attn_alpha)?;
            h = next_h;
            attns.push(attn);
        }
        let out = self
            .norm
            .forward(&h)
            .map_err(|e| tensor_err(DAG_ID, "enc_final_norm", e))?;
        Ok((out, attns))
    }
}

#[derive(Clone, Debug)]
struct CompressAndProject {
    linear_to_m_w: Tensor,
    linear_to_m_b: Tensor,
    mlp0_w: Tensor,
    mlp0_b: Tensor,
    mlp2_w: Tensor,
    mlp2_b: Tensor,
}

impl CompressAndProject {
    fn forward(&self, x: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        let compressed = linear_nd_f32(x, &self.linear_to_m_w, Some(&self.linear_to_m_b))
            .and_then(|t| t.squeeze(2))
            .map_err(|e| tensor_err(DAG_ID, "cap_compress", e))?;
        linear_nd_f32(&compressed, &self.mlp0_w, Some(&self.mlp0_b))
            .and_then(|t| t.relu())
            .and_then(|t| linear_nd_f32(&t, &self.mlp2_w, Some(&self.mlp2_b)))
            .map_err(|e| tensor_err(DAG_ID, "cap_mlp", e))
    }
}

#[derive(Clone, Debug)]
struct DagPatchEmbedding {
    patch_len: usize,
    stride: usize,
    padding: usize,
    value_w: Tensor,
    pe: Tensor,
}

impl DagPatchEmbedding {
    fn forward(&self, x: &Tensor) -> Result<(Tensor, usize), GraphLfWorldError> {
        let (batch, n_vars, _) = x.dims3().map_err(|e| tensor_err(DAG_ID, "patch_in", e))?;
        let padded = replication_pad_right(x, self.padding)
            .map_err(|e| tensor_err(DAG_ID, "patch_pad", e))?;
        let unfolded = unfold_last_dim(&padded, self.patch_len, self.stride)
            .map_err(|e| tensor_err(DAG_ID, "patch_unfold", e))?;
        let (_, _, patch_num, patch_len) = unfolded
            .dims4()
            .map_err(|e| tensor_err(DAG_ID, "patch_dims", e))?;
        let pe_cap = self
            .pe
            .dim(1)
            .map_err(|e| tensor_err(DAG_ID, "patch_pe_cap", e))?;
        if patch_num > pe_cap {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "seq_len",
                DAG_ID,
                "patch 数量超出位置编码表容量",
            ));
        }
        let flat = unfolded
            .contiguous()
            .and_then(|t| t.reshape((batch * n_vars, patch_num, patch_len)))
            .map_err(|e| tensor_err(DAG_ID, "patch_flat", e))?;
        let pos = self
            .pe
            .narrow(1, 0, patch_num)
            .map_err(|e| tensor_err(DAG_ID, "patch_pos", e))?;
        let emb = linear_nd_f32(&flat, &self.value_w, None)
            .and_then(|v| v.broadcast_add(&pos))
            .map_err(|e| tensor_err(DAG_ID, "patch_emb", e))?;
        Ok((emb, n_vars))
    }
}

#[derive(Clone, Debug)]
struct FlattenHead {
    linear_w: Tensor,
    linear_b: Tensor,
}

impl FlattenHead {
    fn forward(&self, x: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        let (batch, vars, d_model, patches) =
            x.dims4().map_err(|e| tensor_err(DAG_ID, "head_in", e))?;
        let flat = x
            .contiguous()
            .and_then(|t| t.reshape((batch, vars, d_model * patches)))
            .map_err(|e| tensor_err(DAG_ID, "head_flat", e))?;
        linear_nd_f32(&flat, &self.linear_w, Some(&self.linear_b))
            .map_err(|e| tensor_err(DAG_ID, "head_linear", e))
    }
}

#[derive(Clone, Debug)]
struct ExogProjector {
    feature_w: Tensor,
    feature_b: Tensor,
    sequence_w: Tensor,
    sequence_b: Tensor,
}

impl ExogProjector {
    fn forward(&self, x: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        let h = linear_nd_f32(x, &self.feature_w, Some(&self.feature_b))
            .and_then(|t| t.transpose(1, 2))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(DAG_ID, "exog_proj_feat", e))?;
        linear_nd_f32(&h, &self.sequence_w, Some(&self.sequence_b))
            .and_then(|t| t.transpose(1, 2))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(DAG_ID, "exog_proj_seq", e))
    }
}

#[derive(Clone, Debug)]
struct ChannelDataEmbedding {
    value_w: Tensor,
    value_b: Tensor,
    global_embedding: CompressAndProject,
    projector_w: Tensor,
    projector_b: Tensor,
}

impl ChannelDataEmbedding {
    fn forward(&self, x: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        let (batch, _, variates) = x
            .dims3()
            .map_err(|e| tensor_err(DAG_ID, "chan_emb_in", e))?;
        let g_raw = self.global_embedding.forward(x)?;
        let g_dim = g_raw
            .dim(1)
            .map_err(|e| tensor_err(DAG_ID, "chan_emb_gdim", e))?;
        let g_exp = g_raw
            .unsqueeze(1)
            .and_then(|t| t.broadcast_as((batch, variates, g_dim)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(DAG_ID, "chan_emb_gexp", e))?;
        let v = x
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .and_then(|t| linear_nd_f32(&t, &self.value_w, Some(&self.value_b)))
            .map_err(|e| tensor_err(DAG_ID, "chan_emb_val", e))?;
        let cat =
            Tensor::cat(&[&v, &g_exp], 2).map_err(|e| tensor_err(DAG_ID, "chan_emb_cat", e))?;
        linear_nd_f32(&cat, &self.projector_w, Some(&self.projector_b))
            .map_err(|e| tensor_err(DAG_ID, "chan_emb_proj", e))
    }
}

#[derive(Clone, Debug)]
struct TemporalCausalityEncoder {
    series_dim: usize,
    exog_dim: usize,
    criterion: DagCriterion,
    exog_patch_embedding: DagPatchEmbedding,
    x_patch_embedding: DagPatchEmbedding,
    encoder_exg: DagEncoder,
    encoder_x: DagEncoder,
    x_projector: CompressAndProject,
    exog_projector: CompressAndProject,
    exog_head: FlattenHead,
    x_head: FlattenHead,
}

impl TemporalCausalityEncoder {
    fn forward(
        &self,
        x: &Tensor,
        exog_future: Option<&Tensor>,
        use_exog: bool,
    ) -> Result<(Tensor, Tensor, Tensor, Option<Tensor>), GraphLfWorldError> {
        let batch = x.dim(0).map_err(|e| tensor_err(DAG_ID, "t_batch", e))?;
        let exog_history = x
            .narrow(2, self.series_dim, self.exog_dim)
            .map_err(|e| tensor_err(DAG_ID, "t_exog_hist", e))?;
        let x_history = x
            .narrow(2, 0, self.series_dim)
            .map_err(|e| tensor_err(DAG_ID, "t_x_hist", e))?;

        let (exog_means, exog_stdev) = sample_stats_detached(&exog_history)?;
        let (x_means, x_stdev) = sample_stats_detached(&x_history)?;
        let exog_norm = sample_norm(&exog_history, &exog_means, &exog_stdev)?;
        let x_norm = sample_norm(&x_history, &x_means, &x_stdev)?;

        let exog_p = exog_norm
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(DAG_ID, "t_exog_p", e))?;
        let x_p = x_norm
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(DAG_ID, "t_x_p", e))?;

        let (patch_exog, exog_vars) = self.exog_patch_embedding.forward(&exog_p)?;
        let (patch_x, x_vars) = self.x_patch_embedding.forward(&x_p)?;

        let (enc_exog_out, exog_attns_first) = self.encoder_exg.forward(&patch_exog, None, None)?;
        let attn_l0 = exog_attns_first.into_iter().next().flatten();

        let causality_attns = if use_exog {
            let (_ignored, attns) = self.encoder_exg.forward(&patch_x, None, None)?;
            Some(attns)
        } else {
            None
        };

        let exog_proj = self.exog_projector.forward(&exog_norm)?;
        let x_proj = self.x_projector.forward(&x_norm)?;
        let attn_alpha = x_proj
            .mul(&exog_proj)
            .and_then(|p| p.sum(1))
            .and_then(|s| stable_sigmoid(&s))
            .and_then(|s| s.reshape((batch, 1, 1, 1)))
            .map_err(|e| tensor_err(DAG_ID, "t_attn_alpha", e))?;

        let (enc_x_out, _) =
            self.encoder_x
                .forward(&patch_x, causality_attns.as_deref(), Some(&attn_alpha))?;

        let (_, patches_e, d_model_e) = enc_exog_out
            .dims3()
            .map_err(|e| tensor_err(DAG_ID, "t_enc_exog_dims", e))?;
        let (_, patches_x, d_model_x) = enc_x_out
            .dims3()
            .map_err(|e| tensor_err(DAG_ID, "t_enc_x_dims", e))?;

        let enc_exog_4d = enc_exog_out
            .contiguous()
            .and_then(|t| t.reshape((batch, exog_vars, patches_e, d_model_e)))
            .and_then(|t| t.permute((0, 1, 3, 2)))
            .map_err(|e| tensor_err(DAG_ID, "t_enc_exog_4d", e))?;
        let enc_x_4d = enc_x_out
            .contiguous()
            .and_then(|t| t.reshape((batch, x_vars, patches_x, d_model_x)))
            .and_then(|t| t.permute((0, 1, 3, 2)))
            .map_err(|e| tensor_err(DAG_ID, "t_enc_x_4d", e))?;

        let exog_out_norm = self
            .exog_head
            .forward(&enc_exog_4d)?
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(DAG_ID, "t_exog_head", e))?;
        let x_out_norm = self
            .x_head
            .forward(&enc_x_4d)?
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(DAG_ID, "t_x_head", e))?;

        let exog_out = sample_denorm(&exog_out_norm, &exog_means, &exog_stdev)?;
        let x_out = sample_denorm(&x_out_norm, &x_means, &x_stdev)?;

        let temporal_loss = if use_exog {
            match exog_future {
                Some(ef) => self.criterion.compute(&exog_out, ef)?,
                None => Tensor::zeros((), DType::F32, exog_out.device())
                    .map_err(|e| tensor_err(DAG_ID, "t_zero_loss", e))?,
            }
        } else {
            Tensor::zeros((), DType::F32, exog_out.device())
                .map_err(|e| tensor_err(DAG_ID, "t_zero_loss", e))?
        };
        Ok((x_out, exog_out, temporal_loss, attn_l0))
    }
}

#[derive(Clone, Debug)]
struct CovCausalityEncoder {
    series_dim: usize,
    exog_dim: usize,
    criterion: DagCriterion,
    history_enc_embedding: ChannelDataEmbedding,
    future_enc_embedding: ChannelDataEmbedding,
    future_encoder: DagEncoder,
    history_encoder: DagEncoder,
    history_exog_projector: CompressAndProject,
    future_exog_projector: CompressAndProject,
    history_projection: ExogProjector,
    future_projection: ExogProjector,
}

impl CovCausalityEncoder {
    fn forward(
        &self,
        x: &Tensor,
        exog_future: &Tensor,
        use_exog: bool,
    ) -> Result<(Tensor, Tensor), GraphLfWorldError> {
        let batch = x.dim(0).map_err(|e| tensor_err(DAG_ID, "c_batch", e))?;
        let exog_history = x
            .narrow(2, self.series_dim, self.exog_dim)
            .map_err(|e| tensor_err(DAG_ID, "c_exog_hist", e))?;
        let x_history = x
            .narrow(2, 0, self.series_dim)
            .map_err(|e| tensor_err(DAG_ID, "c_x_hist", e))?;

        let (exog_means, exog_stdev) = sample_stats_detached(&exog_history)?;
        let exog_hist_norm = sample_norm(&exog_history, &exog_means, &exog_stdev)?;
        let exog_fut_norm = sample_norm(exog_future, &exog_means, &exog_stdev)?;

        let mut history_outs = Vec::with_capacity(self.series_dim);
        let mut future_outs = Vec::with_capacity(self.series_dim);

        for index in 0..self.series_dim {
            let x_hist_i = x_history
                .narrow(2, index, 1)
                .map_err(|e| tensor_err(DAG_ID, "c_xi", e))?;
            let (xi_means, xi_stdev) = sample_stats_detached(&x_hist_i)?;
            let means = xi_means
                .broadcast_as((batch, 1, self.exog_dim))
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(DAG_ID, "c_means", e))?;
            let stdev = xi_stdev
                .broadcast_as((batch, 1, self.exog_dim))
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(DAG_ID, "c_stdev", e))?;

            let exog_hist_i = sample_denorm(&exog_hist_norm, &means, &stdev)?;
            let exog_fut_i = sample_denorm(&exog_fut_norm, &means, &stdev)?;

            let enc_exog_hist_i = self.history_enc_embedding.forward(&exog_hist_i)?;
            let enc_exog_fut_i = self.future_enc_embedding.forward(&exog_fut_i)?;

            let (enc_hist_out_i, _) = self.history_encoder.forward(&enc_exog_hist_i, None, None)?;
            let causality_attns_i = if use_exog {
                let (_ignored, attns) =
                    self.history_encoder.forward(&enc_exog_fut_i, None, None)?;
                Some(attns)
            } else {
                None
            };

            let hist_proj_i = self.history_exog_projector.forward(&exog_hist_i)?;
            let fut_proj_i = self.future_exog_projector.forward(&exog_fut_i)?;
            let attn_alpha_i = hist_proj_i
                .mul(&fut_proj_i)
                .and_then(|p| p.sum(1))
                .and_then(|s| stable_sigmoid(&s))
                .and_then(|s| s.reshape((batch, 1, 1, 1)))
                .map_err(|e| tensor_err(DAG_ID, "c_attn_alpha", e))?;

            let (enc_fut_out_i, _) = self.future_encoder.forward(
                &enc_exog_fut_i,
                causality_attns_i.as_deref(),
                Some(&attn_alpha_i),
            )?;

            let hist_p = enc_hist_out_i
                .permute((0, 2, 1))
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(DAG_ID, "c_hist_p", e))?;
            let fut_p = enc_fut_out_i
                .permute((0, 2, 1))
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(DAG_ID, "c_fut_p", e))?;

            history_outs.push(self.history_projection.forward(&hist_p)?);
            future_outs.push(self.future_projection.forward(&fut_p)?);
        }

        let hist_refs: Vec<&Tensor> = history_outs.iter().collect();
        let fut_refs: Vec<&Tensor> = future_outs.iter().collect();
        let history_out =
            Tensor::cat(&hist_refs, 2).map_err(|e| tensor_err(DAG_ID, "c_hist_cat", e))?;
        let future_out =
            Tensor::cat(&fut_refs, 2).map_err(|e| tensor_err(DAG_ID, "c_fut_cat", e))?;

        let cov_loss = if use_exog {
            self.criterion.compute(&history_out, &x_history)?
        } else {
            Tensor::zeros((), DType::F32, future_out.device())
                .map_err(|e| tensor_err(DAG_ID, "c_zero_loss", e))?
        };
        Ok((future_out, cov_loss))
    }
}

/// DAG 时间/通道双分支外生预测模型。
#[derive(Clone, Debug)]
pub struct Dag {
    pub config: DagConfig,
    temporal_encoder: TemporalCausalityEncoder,
    cov_encoder: CovCausalityEncoder,
}

fn push_encoder_specs(
    prefix: &str,
    d_model: usize,
    d_ff: usize,
    e_layers: usize,
    out: &mut Vec<(String, Vec<usize>)>,
) {
    for l in 0..e_layers {
        let lp = format!("{prefix}.attn_layers.{l}");
        for proj in [
            "query_projection",
            "key_projection",
            "value_projection",
            "out_projection",
        ] {
            out.push((
                format!("{lp}.attention.{proj}.weight"),
                vec![d_model, d_model],
            ));
            out.push((format!("{lp}.attention.{proj}.bias"), vec![d_model]));
        }
        out.push((format!("{lp}.conv1.weight"), vec![d_ff, d_model, 1]));
        out.push((format!("{lp}.conv1.bias"), vec![d_ff]));
        out.push((format!("{lp}.conv2.weight"), vec![d_model, d_ff, 1]));
        out.push((format!("{lp}.conv2.bias"), vec![d_model]));
        out.push((format!("{lp}.norm1.weight"), vec![d_model]));
        out.push((format!("{lp}.norm1.bias"), vec![d_model]));
        out.push((format!("{lp}.norm2.weight"), vec![d_model]));
        out.push((format!("{lp}.norm2.bias"), vec![d_model]));
    }
    out.push((format!("{prefix}.norm.weight"), vec![d_model]));
    out.push((format!("{prefix}.norm.bias"), vec![d_model]));
}

fn push_cap_specs(
    prefix: &str,
    dim: usize,
    seq_len: usize,
    d_model: usize,
    out: &mut Vec<(String, Vec<usize>)>,
) {
    out.push((format!("{prefix}.linear_to_m.weight"), vec![1, dim]));
    out.push((format!("{prefix}.linear_to_m.bias"), vec![1]));
    out.push((format!("{prefix}.mlp.0.weight"), vec![seq_len * 2, seq_len]));
    out.push((format!("{prefix}.mlp.0.bias"), vec![seq_len * 2]));
    out.push((format!("{prefix}.mlp.2.weight"), vec![d_model, seq_len * 2]));
    out.push((format!("{prefix}.mlp.2.bias"), vec![d_model]));
}

fn push_chan_emb_specs(
    prefix: &str,
    seq_len: usize,
    dim: usize,
    d_model: usize,
    out: &mut Vec<(String, Vec<usize>)>,
) {
    let g_dim = d_model / 4;
    out.push((
        format!("{prefix}.value_embedding.weight"),
        vec![d_model, seq_len],
    ));
    out.push((format!("{prefix}.value_embedding.bias"), vec![d_model]));
    push_cap_specs(
        &format!("{prefix}.global_embedding"),
        dim,
        seq_len,
        g_dim,
        out,
    );
    out.push((
        format!("{prefix}.projector.weight"),
        vec![d_model, d_model + g_dim],
    ));
    out.push((format!("{prefix}.projector.bias"), vec![d_model]));
}

fn dag_param_specs(cfg: &DagConfig) -> Result<Vec<(String, Vec<usize>)>, GraphLfWorldError> {
    cfg.validate()?;
    let d_model = cfg.d_model;
    let d_ff = cfg.d_ff;
    let e_layers = cfg.e_layers;
    let exog_dim = cfg.exog_dim();
    let head_nf = cfg.head_nf()?;
    let mut out = Vec::new();

    out.push((
        "temporal_encoder.exog_patch_embedding.value_embedding.weight".into(),
        vec![d_model, cfg.patch_len],
    ));
    out.push((
        "temporal_encoder.x_patch_embedding.value_embedding.weight".into(),
        vec![d_model, cfg.patch_len],
    ));
    push_encoder_specs(
        "temporal_encoder.encoder_exg",
        d_model,
        d_ff,
        e_layers,
        &mut out,
    );
    push_encoder_specs(
        "temporal_encoder.encoder_x",
        d_model,
        d_ff,
        e_layers,
        &mut out,
    );
    push_cap_specs(
        "temporal_encoder.x_projector",
        cfg.series_dim,
        cfg.seq_len,
        d_model,
        &mut out,
    );
    push_cap_specs(
        "temporal_encoder.exog_projector",
        exog_dim,
        cfg.seq_len,
        d_model,
        &mut out,
    );
    out.push((
        "temporal_encoder.exog_head.linear.weight".into(),
        vec![cfg.pred_len, head_nf],
    ));
    out.push((
        "temporal_encoder.exog_head.linear.bias".into(),
        vec![cfg.pred_len],
    ));
    out.push((
        "temporal_encoder.x_head.linear.weight".into(),
        vec![cfg.pred_len, head_nf],
    ));
    out.push((
        "temporal_encoder.x_head.linear.bias".into(),
        vec![cfg.pred_len],
    ));

    push_chan_emb_specs(
        "cov_encoder.history_enc_embedding",
        cfg.seq_len,
        exog_dim,
        d_model,
        &mut out,
    );
    push_chan_emb_specs(
        "cov_encoder.future_enc_embedding",
        cfg.pred_len,
        exog_dim,
        d_model,
        &mut out,
    );
    push_encoder_specs(
        "cov_encoder.future_encoder",
        d_model,
        d_ff,
        e_layers,
        &mut out,
    );
    push_encoder_specs(
        "cov_encoder.history_encoder",
        d_model,
        d_ff,
        e_layers,
        &mut out,
    );
    push_cap_specs(
        "cov_encoder.history_exog_projector",
        exog_dim,
        cfg.seq_len,
        d_model,
        &mut out,
    );
    push_cap_specs(
        "cov_encoder.future_exog_projector",
        exog_dim,
        cfg.pred_len,
        d_model,
        &mut out,
    );
    out.push((
        "cov_encoder.history_projection.feature_proj.weight".into(),
        vec![1, exog_dim],
    ));
    out.push((
        "cov_encoder.history_projection.feature_proj.bias".into(),
        vec![1],
    ));
    out.push((
        "cov_encoder.history_projection.sequence_proj.weight".into(),
        vec![cfg.seq_len, d_model],
    ));
    out.push((
        "cov_encoder.history_projection.sequence_proj.bias".into(),
        vec![cfg.seq_len],
    ));
    out.push((
        "cov_encoder.future_projection.feature_proj.weight".into(),
        vec![1, exog_dim],
    ));
    out.push((
        "cov_encoder.future_projection.feature_proj.bias".into(),
        vec![1],
    ));
    out.push((
        "cov_encoder.future_projection.sequence_proj.weight".into(),
        vec![cfg.pred_len, d_model],
    ));
    out.push((
        "cov_encoder.future_projection.sequence_proj.bias".into(),
        vec![cfg.pred_len],
    ));
    Ok(out)
}

fn load_encoder(
    prefix: &str,
    cfg: &DagConfig,
    output_attention: bool,
    params: &NamedTensors,
) -> Result<DagEncoder, GraphLfWorldError> {
    let d_model = cfg.d_model;
    let d_ff = cfg.d_ff;
    let mut attn_layers = Vec::with_capacity(cfg.e_layers);
    for l in 0..cfg.e_layers {
        let lp = format!("{prefix}.attn_layers.{l}");
        let attention = DagAttentionLayer {
            query_w: require_f32(
                params,
                &format!("{lp}.attention.query_projection.weight"),
                &[d_model, d_model],
                DAG_ID,
            )?,
            query_b: require_f32(
                params,
                &format!("{lp}.attention.query_projection.bias"),
                &[d_model],
                DAG_ID,
            )?,
            key_w: require_f32(
                params,
                &format!("{lp}.attention.key_projection.weight"),
                &[d_model, d_model],
                DAG_ID,
            )?,
            key_b: require_f32(
                params,
                &format!("{lp}.attention.key_projection.bias"),
                &[d_model],
                DAG_ID,
            )?,
            value_w: require_f32(
                params,
                &format!("{lp}.attention.value_projection.weight"),
                &[d_model, d_model],
                DAG_ID,
            )?,
            value_b: require_f32(
                params,
                &format!("{lp}.attention.value_projection.bias"),
                &[d_model],
                DAG_ID,
            )?,
            out_w: require_f32(
                params,
                &format!("{lp}.attention.out_projection.weight"),
                &[d_model, d_model],
                DAG_ID,
            )?,
            out_b: require_f32(
                params,
                &format!("{lp}.attention.out_projection.bias"),
                &[d_model],
                DAG_ID,
            )?,
            n_heads: cfg.n_heads,
            output_attention,
        };
        let layer = DagEncoderLayer {
            attention,
            conv1_w: require_f32(
                params,
                &format!("{lp}.conv1.weight"),
                &[d_ff, d_model, 1],
                DAG_ID,
            )?,
            conv1_b: require_f32(params, &format!("{lp}.conv1.bias"), &[d_ff], DAG_ID)?,
            conv2_w: require_f32(
                params,
                &format!("{lp}.conv2.weight"),
                &[d_model, d_ff, 1],
                DAG_ID,
            )?,
            conv2_b: require_f32(params, &format!("{lp}.conv2.bias"), &[d_model], DAG_ID)?,
            norm1: LayerNorm {
                weight: require_f32(params, &format!("{lp}.norm1.weight"), &[d_model], DAG_ID)?,
                bias: require_f32(params, &format!("{lp}.norm1.bias"), &[d_model], DAG_ID)?,
                eps: 1e-5,
            },
            norm2: LayerNorm {
                weight: require_f32(params, &format!("{lp}.norm2.weight"), &[d_model], DAG_ID)?,
                bias: require_f32(params, &format!("{lp}.norm2.bias"), &[d_model], DAG_ID)?,
                eps: 1e-5,
            },
            activation: cfg.activation.clone(),
        };
        attn_layers.push(layer);
    }
    let norm = LayerNorm {
        weight: require_f32(params, &format!("{prefix}.norm.weight"), &[d_model], DAG_ID)?,
        bias: require_f32(params, &format!("{prefix}.norm.bias"), &[d_model], DAG_ID)?,
        eps: 1e-5,
    };
    Ok(DagEncoder { attn_layers, norm })
}

fn load_cap(
    prefix: &str,
    dim: usize,
    seq_len: usize,
    d_model: usize,
    params: &NamedTensors,
) -> Result<CompressAndProject, GraphLfWorldError> {
    Ok(CompressAndProject {
        linear_to_m_w: require_f32(
            params,
            &format!("{prefix}.linear_to_m.weight"),
            &[1, dim],
            DAG_ID,
        )?,
        linear_to_m_b: require_f32(params, &format!("{prefix}.linear_to_m.bias"), &[1], DAG_ID)?,
        mlp0_w: require_f32(
            params,
            &format!("{prefix}.mlp.0.weight"),
            &[seq_len * 2, seq_len],
            DAG_ID,
        )?,
        mlp0_b: require_f32(
            params,
            &format!("{prefix}.mlp.0.bias"),
            &[seq_len * 2],
            DAG_ID,
        )?,
        mlp2_w: require_f32(
            params,
            &format!("{prefix}.mlp.2.weight"),
            &[d_model, seq_len * 2],
            DAG_ID,
        )?,
        mlp2_b: require_f32(params, &format!("{prefix}.mlp.2.bias"), &[d_model], DAG_ID)?,
    })
}

fn load_chan_emb(
    prefix: &str,
    seq_len: usize,
    dim: usize,
    d_model: usize,
    params: &NamedTensors,
) -> Result<ChannelDataEmbedding, GraphLfWorldError> {
    let g_dim = d_model / 4;
    Ok(ChannelDataEmbedding {
        value_w: require_f32(
            params,
            &format!("{prefix}.value_embedding.weight"),
            &[d_model, seq_len],
            DAG_ID,
        )?,
        value_b: require_f32(
            params,
            &format!("{prefix}.value_embedding.bias"),
            &[d_model],
            DAG_ID,
        )?,
        global_embedding: load_cap(
            &format!("{prefix}.global_embedding"),
            dim,
            seq_len,
            g_dim,
            params,
        )?,
        projector_w: require_f32(
            params,
            &format!("{prefix}.projector.weight"),
            &[d_model, d_model + g_dim],
            DAG_ID,
        )?,
        projector_b: require_f32(
            params,
            &format!("{prefix}.projector.bias"),
            &[d_model],
            DAG_ID,
        )?,
    })
}

fn insert_encoder_params(prefix: &str, enc: &DagEncoder, out: &mut NamedTensors) {
    for (l, layer) in enc.attn_layers.iter().enumerate() {
        let lp = format!("{prefix}.attn_layers.{l}");
        out.insert(
            format!("{lp}.attention.query_projection.weight"),
            layer.attention.query_w.clone(),
        );
        out.insert(
            format!("{lp}.attention.query_projection.bias"),
            layer.attention.query_b.clone(),
        );
        out.insert(
            format!("{lp}.attention.key_projection.weight"),
            layer.attention.key_w.clone(),
        );
        out.insert(
            format!("{lp}.attention.key_projection.bias"),
            layer.attention.key_b.clone(),
        );
        out.insert(
            format!("{lp}.attention.value_projection.weight"),
            layer.attention.value_w.clone(),
        );
        out.insert(
            format!("{lp}.attention.value_projection.bias"),
            layer.attention.value_b.clone(),
        );
        out.insert(
            format!("{lp}.attention.out_projection.weight"),
            layer.attention.out_w.clone(),
        );
        out.insert(
            format!("{lp}.attention.out_projection.bias"),
            layer.attention.out_b.clone(),
        );
        out.insert(format!("{lp}.conv1.weight"), layer.conv1_w.clone());
        out.insert(format!("{lp}.conv1.bias"), layer.conv1_b.clone());
        out.insert(format!("{lp}.conv2.weight"), layer.conv2_w.clone());
        out.insert(format!("{lp}.conv2.bias"), layer.conv2_b.clone());
        out.insert(format!("{lp}.norm1.weight"), layer.norm1.weight.clone());
        out.insert(format!("{lp}.norm1.bias"), layer.norm1.bias.clone());
        out.insert(format!("{lp}.norm2.weight"), layer.norm2.weight.clone());
        out.insert(format!("{lp}.norm2.bias"), layer.norm2.bias.clone());
    }
    out.insert(format!("{prefix}.norm.weight"), enc.norm.weight.clone());
    out.insert(format!("{prefix}.norm.bias"), enc.norm.bias.clone());
}

fn insert_cap_params(prefix: &str, cap: &CompressAndProject, out: &mut NamedTensors) {
    out.insert(
        format!("{prefix}.linear_to_m.weight"),
        cap.linear_to_m_w.clone(),
    );
    out.insert(
        format!("{prefix}.linear_to_m.bias"),
        cap.linear_to_m_b.clone(),
    );
    out.insert(format!("{prefix}.mlp.0.weight"), cap.mlp0_w.clone());
    out.insert(format!("{prefix}.mlp.0.bias"), cap.mlp0_b.clone());
    out.insert(format!("{prefix}.mlp.2.weight"), cap.mlp2_w.clone());
    out.insert(format!("{prefix}.mlp.2.bias"), cap.mlp2_b.clone());
}

fn insert_chan_emb_params(prefix: &str, emb: &ChannelDataEmbedding, out: &mut NamedTensors) {
    out.insert(
        format!("{prefix}.value_embedding.weight"),
        emb.value_w.clone(),
    );
    out.insert(
        format!("{prefix}.value_embedding.bias"),
        emb.value_b.clone(),
    );
    insert_cap_params(
        &format!("{prefix}.global_embedding"),
        &emb.global_embedding,
        out,
    );
    out.insert(
        format!("{prefix}.projector.weight"),
        emb.projector_w.clone(),
    );
    out.insert(format!("{prefix}.projector.bias"), emb.projector_b.clone());
}

impl Dag {
    pub fn init(config: DagConfig, spec: &InitSpec, seed: u64) -> Result<Self, GraphLfWorldError> {
        config.validate()?;
        spec.validate(DAG_ID).map_err(GraphLfWorldError::from)?;
        let specs = dag_param_specs(&config)?;
        let mut params = NamedTensors::new();
        for (key, shape) in specs {
            let t = spec
                .gen_tensor(seed, &key, &shape, DAG_ID)
                .map_err(GraphLfWorldError::from)?;
            params.insert(key, t);
        }
        Self::from_named(config, &params)
    }

    pub fn from_named(config: DagConfig, params: &NamedTensors) -> Result<Self, GraphLfWorldError> {
        config.validate()?;
        let specs = dag_param_specs(&config)?;
        let expected: BTreeSet<String> = specs.iter().map(|(k, _)| k.clone()).collect();
        check_exact_keys(params, &expected, DAG_ID, "参数")?;

        let criterion = config.resolve_criterion()?;
        let exog_dim = config.exog_dim();
        let head_nf = config.head_nf()?;
        let pe = sinusoidal_pe(PE_MAX_LEN, config.d_model)
            .map_err(|e| tensor_err(DAG_ID, "positional_encoding", e))?;

        let temporal_encoder = TemporalCausalityEncoder {
            series_dim: config.series_dim,
            exog_dim,
            criterion,
            exog_patch_embedding: DagPatchEmbedding {
                patch_len: config.patch_len,
                stride: config.stride,
                padding: config.stride,
                value_w: require_f32(
                    params,
                    "temporal_encoder.exog_patch_embedding.value_embedding.weight",
                    &[config.d_model, config.patch_len],
                    DAG_ID,
                )?,
                pe: pe.clone(),
            },
            x_patch_embedding: DagPatchEmbedding {
                patch_len: config.patch_len,
                stride: config.stride,
                padding: config.stride,
                value_w: require_f32(
                    params,
                    "temporal_encoder.x_patch_embedding.value_embedding.weight",
                    &[config.d_model, config.patch_len],
                    DAG_ID,
                )?,
                pe,
            },
            encoder_exg: load_encoder("temporal_encoder.encoder_exg", &config, true, params)?,
            encoder_x: load_encoder("temporal_encoder.encoder_x", &config, false, params)?,
            x_projector: load_cap(
                "temporal_encoder.x_projector",
                config.series_dim,
                config.seq_len,
                config.d_model,
                params,
            )?,
            exog_projector: load_cap(
                "temporal_encoder.exog_projector",
                exog_dim,
                config.seq_len,
                config.d_model,
                params,
            )?,
            exog_head: FlattenHead {
                linear_w: require_f32(
                    params,
                    "temporal_encoder.exog_head.linear.weight",
                    &[config.pred_len, head_nf],
                    DAG_ID,
                )?,
                linear_b: require_f32(
                    params,
                    "temporal_encoder.exog_head.linear.bias",
                    &[config.pred_len],
                    DAG_ID,
                )?,
            },
            x_head: FlattenHead {
                linear_w: require_f32(
                    params,
                    "temporal_encoder.x_head.linear.weight",
                    &[config.pred_len, head_nf],
                    DAG_ID,
                )?,
                linear_b: require_f32(
                    params,
                    "temporal_encoder.x_head.linear.bias",
                    &[config.pred_len],
                    DAG_ID,
                )?,
            },
        };

        let cov_encoder = CovCausalityEncoder {
            series_dim: config.series_dim,
            exog_dim,
            criterion,
            history_enc_embedding: load_chan_emb(
                "cov_encoder.history_enc_embedding",
                config.seq_len,
                exog_dim,
                config.d_model,
                params,
            )?,
            future_enc_embedding: load_chan_emb(
                "cov_encoder.future_enc_embedding",
                config.pred_len,
                exog_dim,
                config.d_model,
                params,
            )?,
            future_encoder: load_encoder("cov_encoder.future_encoder", &config, false, params)?,
            history_encoder: load_encoder("cov_encoder.history_encoder", &config, true, params)?,
            history_exog_projector: load_cap(
                "cov_encoder.history_exog_projector",
                exog_dim,
                config.seq_len,
                config.d_model,
                params,
            )?,
            future_exog_projector: load_cap(
                "cov_encoder.future_exog_projector",
                exog_dim,
                config.pred_len,
                config.d_model,
                params,
            )?,
            history_projection: ExogProjector {
                feature_w: require_f32(
                    params,
                    "cov_encoder.history_projection.feature_proj.weight",
                    &[1, exog_dim],
                    DAG_ID,
                )?,
                feature_b: require_f32(
                    params,
                    "cov_encoder.history_projection.feature_proj.bias",
                    &[1],
                    DAG_ID,
                )?,
                sequence_w: require_f32(
                    params,
                    "cov_encoder.history_projection.sequence_proj.weight",
                    &[config.seq_len, config.d_model],
                    DAG_ID,
                )?,
                sequence_b: require_f32(
                    params,
                    "cov_encoder.history_projection.sequence_proj.bias",
                    &[config.seq_len],
                    DAG_ID,
                )?,
            },
            future_projection: ExogProjector {
                feature_w: require_f32(
                    params,
                    "cov_encoder.future_projection.feature_proj.weight",
                    &[1, exog_dim],
                    DAG_ID,
                )?,
                feature_b: require_f32(
                    params,
                    "cov_encoder.future_projection.feature_proj.bias",
                    &[1],
                    DAG_ID,
                )?,
                sequence_w: require_f32(
                    params,
                    "cov_encoder.future_projection.sequence_proj.weight",
                    &[config.pred_len, config.d_model],
                    DAG_ID,
                )?,
                sequence_b: require_f32(
                    params,
                    "cov_encoder.future_projection.sequence_proj.bias",
                    &[config.pred_len],
                    DAG_ID,
                )?,
            },
        };

        Ok(Self {
            config,
            temporal_encoder,
            cov_encoder,
        })
    }

    pub fn rebind_vars(&mut self, vars: &NamedTensors) -> Result<(), GraphLfWorldError> {
        let rebound = Self::from_named(self.config.clone(), vars)?;
        *self = rebound;
        Ok(())
    }

    pub fn temporal_encoder_forward(
        &self,
        x_enc: &Tensor,
        exog_future: Option<&Tensor>,
        use_exog: bool,
    ) -> Result<(Tensor, Tensor, Tensor), GraphLfWorldError> {
        let (x_out, exog_out, loss, _) =
            self.temporal_encoder
                .forward(x_enc, exog_future, use_exog)?;
        Ok((x_out, exog_out, loss))
    }

    pub fn cov_encoder_forward(
        &self,
        x_enc: &Tensor,
        exog_future: &Tensor,
        use_exog: bool,
    ) -> Result<(Tensor, Tensor), GraphLfWorldError> {
        self.cov_encoder.forward(x_enc, exog_future, use_exog)
    }

    /// 前向传播，并可选返回时间编码器首层外生注意力权重（`attn_weights_l0`）。
    pub fn forward_with_attn(
        &self,
        x_enc: &Tensor,
        x_mark_enc: Option<&Tensor>,
        x_dec: Option<&Tensor>,
        x_mark_dec: Option<&Tensor>,
        training: bool,
    ) -> Result<(Tensor, Tensor, Option<Tensor>), GraphLfWorldError> {
        let _ = (x_mark_enc, x_mark_dec);
        check_finite_f32(x_enc, DAG_ID, "x_enc")?;
        let (batch, seq_len, enc_in) = x_enc.dims3().map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_enc",
                DAG_ID,
                "DAG 的 x_enc 形状须为 [B, seq_len, enc_in]",
            )
        })?;
        if batch == 0 || seq_len != self.config.seq_len || enc_in != self.config.enc_in {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_enc",
                DAG_ID,
                "DAG 的 x_enc 形状须为 [B, seq_len, enc_in]",
            ));
        }

        let historical = (!training) && (!self.config.infer_use_future);
        if !historical && x_dec.is_none() {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_dec",
                DAG_ID,
                "DAG 在训练或已知未来模式下需要未来外生输入",
            ));
        }

        if historical {
            let (t_output, t_exog_output, _t_loss, attn_l0) =
                self.temporal_encoder
                    .forward(x_enc, None, self.config.use_t_exog)?;
            let (c_output, _c_loss) =
                self.cov_encoder
                    .forward(x_enc, &t_exog_output, self.config.use_c_exog)?;
            let output = t_output
                .affine(self.config.alpha, 0.0)
                .and_then(|t| t.add(&c_output.affine(1.0 - self.config.alpha, 0.0)?))
                .map_err(|e| tensor_err(DAG_ID, "blend_hist", e))?;
            let zero_aux = Tensor::zeros((), DType::F32, output.device())
                .map_err(|e| tensor_err(DAG_ID, "zero_aux", e))?;
            return Ok((output, zero_aux, attn_l0));
        }

        let exog_future = x_dec.ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_dec",
                DAG_ID,
                "DAG 在训练或已知未来模式下需要未来外生输入",
            )
        })?;
        check_finite_f32(exog_future, DAG_ID, "x_dec")?;
        let (db, dp, de) = exog_future.dims3().map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_dec",
                DAG_ID,
                "DAG 的 x_dec 形状须为 [B, pred_len, enc_in - series_dim]",
            )
        })?;
        if db != batch || dp != self.config.pred_len || de != self.config.exog_dim() {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_dec",
                DAG_ID,
                "DAG 的 x_dec 形状须为 [B, pred_len, enc_in - series_dim]",
            ));
        }

        let (t_output, _t_exog_output, temporal_loss, attn_l0) =
            self.temporal_encoder
                .forward(x_enc, Some(exog_future), self.config.use_t_exog)?;
        let (c_output, cov_loss) =
            self.cov_encoder
                .forward(x_enc, exog_future, self.config.use_c_exog)?;
        let output = t_output
            .affine(self.config.alpha, 0.0)
            .and_then(|t| t.add(&c_output.affine(1.0 - self.config.alpha, 0.0)?))
            .map_err(|e| tensor_err(DAG_ID, "blend_future", e))?;
        let aux = temporal_loss
            .add(&cov_loss)
            .and_then(|s| s.affine(self.config.beta, 0.0))
            .map_err(|e| tensor_err(DAG_ID, "aux_beta", e))?;
        Ok((output, aux, attn_l0))
    }

    pub fn forward(
        &self,
        x_enc: &Tensor,
        x_mark_enc: Option<&Tensor>,
        x_dec: Option<&Tensor>,
        x_mark_dec: Option<&Tensor>,
        training: bool,
    ) -> Result<(Tensor, Tensor), GraphLfWorldError> {
        let (out, aux, _) =
            self.forward_with_attn(x_enc, x_mark_enc, x_dec, x_mark_dec, training)?;
        Ok((out, aux))
    }
}

impl GraphLfWorldModel for Dag {
    fn id(&self) -> &'static str {
        DAG_ID
    }

    fn task(&self) -> &str {
        "long_term_forecast"
    }

    fn input_channels(&self) -> usize {
        self.config.enc_in
    }

    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        out.insert(
            "temporal_encoder.exog_patch_embedding.value_embedding.weight".into(),
            self.temporal_encoder.exog_patch_embedding.value_w.clone(),
        );
        out.insert(
            "temporal_encoder.x_patch_embedding.value_embedding.weight".into(),
            self.temporal_encoder.x_patch_embedding.value_w.clone(),
        );
        insert_encoder_params(
            "temporal_encoder.encoder_exg",
            &self.temporal_encoder.encoder_exg,
            &mut out,
        );
        insert_encoder_params(
            "temporal_encoder.encoder_x",
            &self.temporal_encoder.encoder_x,
            &mut out,
        );
        insert_cap_params(
            "temporal_encoder.x_projector",
            &self.temporal_encoder.x_projector,
            &mut out,
        );
        insert_cap_params(
            "temporal_encoder.exog_projector",
            &self.temporal_encoder.exog_projector,
            &mut out,
        );
        out.insert(
            "temporal_encoder.exog_head.linear.weight".into(),
            self.temporal_encoder.exog_head.linear_w.clone(),
        );
        out.insert(
            "temporal_encoder.exog_head.linear.bias".into(),
            self.temporal_encoder.exog_head.linear_b.clone(),
        );
        out.insert(
            "temporal_encoder.x_head.linear.weight".into(),
            self.temporal_encoder.x_head.linear_w.clone(),
        );
        out.insert(
            "temporal_encoder.x_head.linear.bias".into(),
            self.temporal_encoder.x_head.linear_b.clone(),
        );

        insert_chan_emb_params(
            "cov_encoder.history_enc_embedding",
            &self.cov_encoder.history_enc_embedding,
            &mut out,
        );
        insert_chan_emb_params(
            "cov_encoder.future_enc_embedding",
            &self.cov_encoder.future_enc_embedding,
            &mut out,
        );
        insert_encoder_params(
            "cov_encoder.future_encoder",
            &self.cov_encoder.future_encoder,
            &mut out,
        );
        insert_encoder_params(
            "cov_encoder.history_encoder",
            &self.cov_encoder.history_encoder,
            &mut out,
        );
        insert_cap_params(
            "cov_encoder.history_exog_projector",
            &self.cov_encoder.history_exog_projector,
            &mut out,
        );
        insert_cap_params(
            "cov_encoder.future_exog_projector",
            &self.cov_encoder.future_exog_projector,
            &mut out,
        );
        out.insert(
            "cov_encoder.history_projection.feature_proj.weight".into(),
            self.cov_encoder.history_projection.feature_w.clone(),
        );
        out.insert(
            "cov_encoder.history_projection.feature_proj.bias".into(),
            self.cov_encoder.history_projection.feature_b.clone(),
        );
        out.insert(
            "cov_encoder.history_projection.sequence_proj.weight".into(),
            self.cov_encoder.history_projection.sequence_w.clone(),
        );
        out.insert(
            "cov_encoder.history_projection.sequence_proj.bias".into(),
            self.cov_encoder.history_projection.sequence_b.clone(),
        );
        out.insert(
            "cov_encoder.future_projection.feature_proj.weight".into(),
            self.cov_encoder.future_projection.feature_w.clone(),
        );
        out.insert(
            "cov_encoder.future_projection.feature_proj.bias".into(),
            self.cov_encoder.future_projection.feature_b.clone(),
        );
        out.insert(
            "cov_encoder.future_projection.sequence_proj.weight".into(),
            self.cov_encoder.future_projection.sequence_w.clone(),
        );
        out.insert(
            "cov_encoder.future_projection.sequence_proj.bias".into(),
            self.cov_encoder.future_projection.sequence_b.clone(),
        );
        out
    }

    fn f32_buffers(&self) -> Result<NamedTensors, GraphLfWorldError> {
        let mut out = NamedTensors::new();
        out.insert(
            "temporal_encoder.exog_patch_embedding.position_embedding.pe".into(),
            self.temporal_encoder.exog_patch_embedding.pe.clone(),
        );
        out.insert(
            "temporal_encoder.x_patch_embedding.position_embedding.pe".into(),
            self.temporal_encoder.x_patch_embedding.pe.clone(),
        );
        Ok(out)
    }

    fn config_json(&self) -> Result<Value, GraphLfWorldError> {
        serde_json::to_value(&self.config).map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "config",
                DAG_ID,
                "DAG 配置序列化失败",
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{DagConfig, GraphLfWorldErrorKind};

    fn sample_cfg() -> DagConfig {
        DagConfig {
            seq_len: 12,
            pred_len: 4,
            enc_in: 3,
            series_dim: 1,
            patch_len: 4,
            stride: 2,
            d_model: 8,
            d_ff: 16,
            n_heads: 2,
            e_layers: 1,
            dropout: 0.0,
            factor: 3,
            activation: "gelu".to_owned(),
            alpha: 0.5,
            beta: 0.5,
            use_t: true,
            use_c: true,
            use_t_exog: true,
            use_c_exog: true,
            infer_use_future: false,
            criterion: Some("mse".to_owned()),
            loss: None,
            huber_delta: 1.0,
        }
    }

    #[test]
    fn num_patches_and_head_nf_do_not_panic_before_validate() {
        let base = sample_cfg();
        assert_eq!(base.num_patches().expect("valid patches"), 6);
        assert_eq!(base.head_nf().expect("valid head_nf"), 48);

        let mut short_seq = base.clone();
        short_seq.seq_len = 2;
        assert_eq!(
            short_seq.num_patches().unwrap_err().kind,
            GraphLfWorldErrorKind::InvalidConfig
        );
        assert_eq!(
            short_seq.head_nf().unwrap_err().kind,
            GraphLfWorldErrorKind::InvalidConfig
        );

        let mut zero_stride = base.clone();
        zero_stride.stride = 0;
        assert_eq!(
            zero_stride.num_patches().unwrap_err().kind,
            GraphLfWorldErrorKind::InvalidConfig
        );
        assert_eq!(
            zero_stride.head_nf().unwrap_err().kind,
            GraphLfWorldErrorKind::InvalidConfig
        );

        let mut zero_patch = base.clone();
        zero_patch.patch_len = 0;
        assert_eq!(
            zero_patch.num_patches().unwrap_err().kind,
            GraphLfWorldErrorKind::InvalidConfig
        );

        let mut overflow_nf = base.clone();
        overflow_nf.d_model = usize::MAX;
        assert_eq!(
            overflow_nf.head_nf().unwrap_err().kind,
            GraphLfWorldErrorKind::InvalidConfig
        );
    }
}
