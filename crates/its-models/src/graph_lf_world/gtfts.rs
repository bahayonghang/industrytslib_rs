//! GTFTS 图时频双流多步预测模型（#25，CPU f32 原生可微实现）。
//!
//! 上游来源（第三方复现，非论文作者官方仓库）：
//! - Repository: `https://github.com/YuAn-06/Industrial-Time-Series-Soft-Sensor.git`
//! - Commit SHA: `5d1887f2e192093bbd5534a3618d5a66196e7472`
//! - License: Apache-2.0（上游许可文件 `LICENSE.txt`）
//!
//! 改编说明：接入四参预测接口；`y_future` 仅进入辅助损失而不影响点预测；
//! 图阈值与隐层宽度均由配置控制；主损失由训练器单独叠加一次。

use std::collections::BTreeSet;

use candle_core::{CpuStorage, CustomOp1, DType, Device, Layout, Shape, Tensor};
use its_nn::attention::{softmax_dim, unfold_last_dim};
use its_nn::frequency::fft::{complex_abs, rfft_1d};
use its_nn::tensor_ops::linear_nd_f32;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    GTFTS_ID, GraphLfWorldError, GraphLfWorldErrorKind, GraphLfWorldModel, InitSpec, NamedTensors,
    check_dropout_zero, check_exact_keys, check_finite_f32, require_f32, tensor_err,
};

pub const GTFTS_SOURCE_URL: &str =
    "https://github.com/YuAn-06/Industrial-Time-Series-Soft-Sensor.git";
pub const GTFTS_SOURCE_SHA: &str = "5d1887f2e192093bbd5534a3618d5a66196e7472";
pub const GTFTS_SOURCE_LICENSE: &str = "Apache-2.0";

const GAT_MASK_FILL: f32 = -1e9;

fn default_n_fft() -> usize {
    8
}
fn default_hidden_dim() -> usize {
    20
}
fn default_latent_dim() -> usize {
    30
}
fn default_graph_threshold() -> f64 {
    0.6
}
fn default_dropout() -> f64 {
    0.0
}
fn default_consistency_weight() -> f64 {
    1.0
}
fn default_correlation_weight() -> f64 {
    0.001
}

/// GTFTS 模型配置，显式区分大小写别名 `enc_in`/`C_in` 与 `c_out`/`C_out`。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GtftsConfig {
    pub seq_len: usize,
    pub pred_len: usize,
    #[serde(default)]
    pub enc_in: Option<usize>,
    #[serde(default, rename = "C_in")]
    pub c_in_alias: Option<usize>,
    #[serde(default)]
    pub c_out: Option<usize>,
    #[serde(default, rename = "C_out")]
    pub c_out_alias: Option<usize>,
    #[serde(default = "default_n_fft")]
    pub n_fft: usize,
    #[serde(default = "default_hidden_dim")]
    pub hidden_dim: usize,
    #[serde(default = "default_latent_dim")]
    pub latent_dim: usize,
    #[serde(default = "default_graph_threshold")]
    pub graph_threshold: f64,
    #[serde(default = "default_dropout")]
    pub dropout: f64,
    #[serde(default = "default_consistency_weight")]
    pub consistency_weight: f64,
    #[serde(default = "default_correlation_weight")]
    pub correlation_weight: f64,
}

impl GtftsConfig {
    pub fn resolved_input_dim(&self) -> Result<usize, GraphLfWorldError> {
        match (self.enc_in, self.c_in_alias) {
            (Some(a), Some(b)) if a != b => Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "C_in",
                GTFTS_ID,
                "GTFTS 输入通道配置 enc_in 与 C_in 不一致",
            )),
            (Some(v), _) | (_, Some(v)) => {
                if v == 0 {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::InvalidConfig,
                        "enc_in",
                        GTFTS_ID,
                        "GTFTS 输入通道数必须为正",
                    ));
                }
                Ok(v)
            }
            (None, None) => Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "enc_in",
                GTFTS_ID,
                "GTFTS 缺少输入通道配置",
            )),
        }
    }

    pub fn resolved_output_dim(&self) -> Result<usize, GraphLfWorldError> {
        match (self.c_out, self.c_out_alias) {
            (Some(a), Some(b)) if a != b => Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "C_out",
                GTFTS_ID,
                "GTFTS 输出通道配置 c_out 与 C_out 不一致",
            )),
            (Some(v), _) | (_, Some(v)) => {
                if v == 0 {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::InvalidConfig,
                        "c_out",
                        GTFTS_ID,
                        "GTFTS 输出通道数必须为正",
                    ));
                }
                Ok(v)
            }
            (None, None) => Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "c_out",
                GTFTS_ID,
                "GTFTS 缺少输出通道配置",
            )),
        }
    }

    pub fn validate(&self) -> Result<(), GraphLfWorldError> {
        if self.seq_len < 2 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "seq_len",
                GTFTS_ID,
                "GTFTS 的 seq_len 至少为 2",
            ));
        }
        if self.pred_len == 0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "pred_len",
                GTFTS_ID,
                "GTFTS 的 pred_len 必须为正",
            ));
        }
        if self.n_fft < 4 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "n_fft",
                GTFTS_ID,
                "GTFTS 的 n_fft 至少为 4，默认步长不能为 0",
            ));
        }
        if self.n_fft > self.seq_len {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "n_fft",
                GTFTS_ID,
                "GTFTS 的 n_fft 不能大于 seq_len",
            ));
        }
        if self.hidden_dim == 0 || self.latent_dim == 0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "hidden_dim",
                GTFTS_ID,
                "GTFTS 的 hidden_dim 和 latent_dim 必须为正",
            ));
        }
        let _ = self.resolved_input_dim()?;
        let _ = self.resolved_output_dim()?;
        if !self.graph_threshold.is_finite() {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "graph_threshold",
                GTFTS_ID,
                "GTFTS 的 graph_threshold 须为有限数值",
            ));
        }
        if !self.dropout.is_finite() || !(0.0..=1.0).contains(&self.dropout) {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "dropout",
                GTFTS_ID,
                "GTFTS 的 dropout 须位于 [0, 1]",
            ));
        }
        check_dropout_zero(self.dropout, GTFTS_ID)?;
        if !self.consistency_weight.is_finite() || !self.correlation_weight.is_finite() {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "weights",
                GTFTS_ID,
                "GTFTS 的损失权重须为有限数值",
            ));
        }
        Ok(())
    }

    pub fn freq_dim(&self) -> usize {
        self.n_fft / 2 + 1
    }
}

/// 数值稳定的可微 sigmoid：`0.5 * (1 + tanh(0.5 * x))`。
fn stable_sigmoid(x: &Tensor) -> candle_core::Result<Tensor> {
    x.affine(0.5, 0.0)?.tanh()?.affine(0.5, 0.5)
}

/// 末维 L2 范数（零向量处梯度安全置零，避免除零 NaN）。
struct SafeL2NormLastDimOp;

impl CustomOp1 for SafeL2NormLastDimOp {
    fn name(&self) -> &'static str {
        "safe_l2_norm_last_dim"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
        let vals = storage.as_slice::<f32>()?;
        if !layout.is_contiguous() {
            candle_core::bail!("safe_l2_norm_last_dim 需要连续输入张量");
        }
        let dims = layout.dims();
        if dims.is_empty() {
            candle_core::bail!("safe_l2_norm_last_dim 不接受标量");
        }
        let last = dims[dims.len() - 1];
        if last == 0 {
            candle_core::bail!("safe_l2_norm_last_dim 末维不能为空");
        }
        let rows: usize = dims[..dims.len() - 1].iter().product();
        let start = layout.start_offset();
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let base = start + r * last;
            let mut acc = 0.0_f32;
            for c in 0..last {
                let v = vals[base + c];
                acc += v * v;
            }
            out.push(acc.sqrt());
        }
        let out_shape = Shape::from_dims(&dims[..dims.len() - 1]);
        Ok((CpuStorage::F32(out), out_shape))
    }

    fn bwd(
        &self,
        arg: &Tensor,
        res: &Tensor,
        grad_res: &Tensor,
    ) -> candle_core::Result<Option<Tensor>> {
        let dims = arg.dims();
        if dims.is_empty() {
            candle_core::bail!("safe_l2_norm_last_dim 反向传播不接受标量");
        }
        let last = dims[dims.len() - 1];
        let rows: usize = dims[..dims.len() - 1].iter().product();
        let x = arg.detach().contiguous()?.flatten_all()?.to_vec1::<f32>()?;
        let r = res.detach().contiguous()?.flatten_all()?.to_vec1::<f32>()?;
        let g = grad_res.detach().contiguous()?.flatten_all()?.to_vec1::<f32>()?;
        if x.len() != rows * last || r.len() != rows || g.len() != rows {
            candle_core::bail!("safe_l2_norm_last_dim 反向传播张量元素数不匹配");
        }
        let mut gx = Vec::with_capacity(x.len());
        for row in 0..rows {
            let rv = r[row];
            let gv = g[row];
            let base = row * last;
            if rv == 0.0 {
                for _ in 0..last {
                    gx.push(0.0);
                }
            } else {
                let scale = gv / rv;
                for c in 0..last {
                    gx.push(scale * x[base + c]);
                }
            }
        }
        Ok(Some(Tensor::from_vec(gx, dims, arg.device())?))
    }
}

fn l2_norm_last_dim(x: &Tensor) -> candle_core::Result<Tensor> {
    x.contiguous()?.apply_op1(SafeL2NormLastDimOp)
}

fn graph_norm_rows(mat: &mut [f32], batch: usize, nodes: usize) {
    for b in 0..batch {
        for i in 0..nodes {
            let row = &mut mat[(b * nodes + i) * nodes..(b * nodes + i + 1) * nodes];
            let mut rmin = f32::INFINITY;
            let mut rmax = f32::NEG_INFINITY;
            for &v in row.iter() {
                if v < rmin {
                    rmin = v;
                }
                if v > rmax {
                    rmax = v;
                }
            }
            let span = rmax - rmin;
            let denom = if span == 0.0 { 1.0_f32 } else { span };
            for v in row.iter_mut() {
                *v = (*v - rmin) / denom;
            }
        }
    }
}

/// 逐样本平均距离、相关和互信息三张图，再按阈值二值化（与上游 `build_graphs` 逐公式对齐）。
pub fn build_graphs(x: &Tensor, threshold: f64) -> Result<Tensor, GraphLfWorldError> {
    check_finite_f32(x, GTFTS_ID, "graph_input")?;
    if !threshold.is_finite() {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidConfig,
            "graph_threshold",
            GTFTS_ID,
            "图阈值须为有限数值",
        ));
    }
    let (batch, nodes, length) = x
        .dims3()
        .map_err(|e| tensor_err(GTFTS_ID, "graph_input", e))?;
    if batch == 0 || nodes == 0 || length < 2 {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "graph_input",
            GTFTS_ID,
            "图构建输入须满足 B>0, N>0, L>=2",
        ));
    }
    let vals = x
        .detach()
        .contiguous()
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| tensor_err(GTFTS_ID, "graph_input", e))?;

    let total_adj = batch
        .checked_mul(nodes)
        .and_then(|v| v.checked_mul(nodes))
        .ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "graph_input",
                GTFTS_ID,
                "邻接矩阵元素数溢出",
            )
        })?;
    let mut dist_g = vec![0.0_f32; total_adj];
    let mut corr_g = vec![0.0_f32; total_adj];
    let mut mi_g = vec![0.0_f32; total_adj];

    let len_f = length as f32;
    let len_m1 = (length - 1) as f32;

    for b in 0..batch {
        let b_off = b * nodes * length;
        let a_off = b * nodes * nodes;

        // 1. 距离图: exp(-(cdist(x, x)^2))
        for i in 0..nodes {
            let xi = &vals[b_off + i * length..b_off + (i + 1) * length];
            for j in 0..nodes {
                let xj = &vals[b_off + j * length..b_off + (j + 1) * length];
                let mut sq = 0.0_f32;
                for k in 0..length {
                    let d = xi[k] - xj[k];
                    sq += d * d;
                }
                let dist = sq.sqrt();
                dist_g[a_off + i * nodes + j] = (-(dist * dist)).exp();
            }
        }

        // 2. 相关图与 3. 互信息图
        let mut means = vec![0.0_f32; nodes];
        let mut centered = vec![0.0_f32; nodes * length];
        let mut normalized = vec![0.0_f32; nodes * length];
        for i in 0..nodes {
            let xi = &vals[b_off + i * length..b_off + (i + 1) * length];
            let mut sum = 0.0_f32;
            for &v in xi {
                sum += v;
            }
            let mean = sum / len_f;
            means[i] = mean;
            let mut sq_sum = 0.0_f32;
            for k in 0..length {
                let c = xi[k] - mean;
                centered[i * length + k] = c;
                sq_sum += c * c;
            }
            // PyTorch x.std(dim=2) 默认无偏标准差 (correction=1)
            let std_unbiased = (sq_sum / len_m1).sqrt();
            let inv_norm = 1.0_f32 / (std_unbiased + 1e-6_f32);
            for k in 0..length {
                normalized[i * length + k] = centered[i * length + k] * inv_norm;
            }
        }

        let mut cov = vec![0.0_f32; nodes * nodes];
        let mut cov_std = vec![0.0_f32; nodes];
        for i in 0..nodes {
            let ci = &centered[i * length..(i + 1) * length];
            for j in 0..nodes {
                let cj = &centered[j * length..(j + 1) * length];
                let mut dot = 0.0_f32;
                for k in 0..length {
                    dot += ci[k] * cj[k];
                }
                cov[i * nodes + j] = dot;
            }
            cov_std[i] = (cov[i * nodes + i] + 1e-6_f32).sqrt();
        }

        for i in 0..nodes {
            let ni = &normalized[i * length..(i + 1) * length];
            for j in 0..nodes {
                let nj = &normalized[j * length..(j + 1) * length];
                corr_g[a_off + i * nodes + j] =
                    (cov[i * nodes + j] / (cov_std[i] * cov_std[j])).abs();
                let mut r_dot = 0.0_f32;
                for k in 0..length {
                    r_dot += ni[k] * nj[k];
                }
                let rel = (r_dot / len_m1).clamp(-0.99_f32, 0.99_f32);
                mi_g[a_off + i * nodes + j] = -0.5_f32 * (1.0_f32 - rel * rel).ln();
            }
        }
    }

    graph_norm_rows(&mut dist_g, batch, nodes);
    graph_norm_rows(&mut corr_g, batch, nodes);
    graph_norm_rows(&mut mi_g, batch, nodes);

    let thr = threshold as f32;
    let mut adj = Vec::with_capacity(total_adj);
    for idx in 0..total_adj {
        let avg = (dist_g[idx] + corr_g[idx] + mi_g[idx]) / 3.0_f32;
        adj.push(if avg > thr { 1.0_f32 } else { 0.0_f32 });
    }
    Tensor::from_vec(adj, (batch, nodes, nodes), &Device::Cpu)
        .map_err(|e| tensor_err(GTFTS_ID, "adjacency", e))
}

/// 矩形窗可微 STFT 幅值帧均值：`center=True, pad_mode="reflect", hop_length=n_fft//4`。
pub fn compute_stft_batch(x: &Tensor, n_fft: usize) -> Result<Tensor, GraphLfWorldError> {
    check_finite_f32(x, GTFTS_ID, "stft_input")?;
    let (batch, nodes, length) = x
        .dims3()
        .map_err(|e| tensor_err(GTFTS_ID, "stft_input", e))?;
    if batch == 0 || nodes == 0 {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "stft_input",
            GTFTS_ID,
            "STFT 输入批次与通道数须为正",
        ));
    }
    if n_fft < 4 || n_fft > length {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidConfig,
            "n_fft",
            GTFTS_ID,
            "STFT 的 n_fft 须满足 4 <= n_fft <= seq_len",
        ));
    }
    let hop_length = n_fft / 4;
    let pad = n_fft / 2;
    let padded_len = length + 2 * pad;

    // 精确 0/1 矩阵乘法实现可微 reflect padding（不重复端点）
    let mut pad_mat = vec![0.0_f32; length * padded_len];
    for col in 0..padded_len {
        let src = if col < pad {
            pad - col
        } else if col < pad + length {
            col - pad
        } else {
            let right_idx = col - (pad + length);
            length - 2 - right_idx
        };
        pad_mat[src * padded_len + col] = 1.0_f32;
    }
    let pad_t = Tensor::from_vec(pad_mat, (length, padded_len), x.device())
        .map_err(|e| tensor_err(GTFTS_ID, "stft_pad", e))?;
    let flat = x
        .contiguous()
        .and_then(|t| t.reshape((batch * nodes, length)))
        .map_err(|e| tensor_err(GTFTS_ID, "stft_flat", e))?;
    let padded = flat
        .matmul(&pad_t)
        .and_then(|t| t.reshape((batch, nodes, padded_len)))
        .map_err(|e| tensor_err(GTFTS_ID, "stft_padded", e))?;
    let frames = unfold_last_dim(&padded, n_fft, hop_length)
        .map_err(|e| tensor_err(GTFTS_ID, "stft_frames", e))?;
    let (re, im) = rfft_1d(&frames, 3).map_err(|e| tensor_err(GTFTS_ID, "stft_rfft", e))?;
    let mag = complex_abs(&re, &im).map_err(|e| tensor_err(GTFTS_ID, "stft_abs", e))?;
    mag.mean(2)
        .map_err(|e| tensor_err(GTFTS_ID, "stft_mean", e))
}

#[derive(Clone, Debug)]
struct GatLayer {
    proj_w: Tensor,
    proj_b: Tensor,
    attn_w: Tensor,
    attn_b: Tensor,
}

impl GatLayer {
    fn forward(
        &self,
        hidden: &Tensor,
        zero_mask: &Tensor,
        fill_tensor: &Tensor,
    ) -> Result<Tensor, GraphLfWorldError> {
        let (batch, nodes, _) = hidden
            .dims3()
            .map_err(|e| tensor_err(GTFTS_ID, "gat_in", e))?;
        let out_dim = self
            .proj_b
            .dims1()
            .map_err(|e| tensor_err(GTFTS_ID, "gat_proj", e))?;
        let projected = linear_nd_f32(hidden, &self.proj_w, Some(&self.proj_b))
            .map_err(|e| tensor_err(GTFTS_ID, "gat_proj", e))?;
        let left = projected
            .unsqueeze(2)
            .and_then(|t| t.broadcast_as((batch, nodes, nodes, out_dim)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(GTFTS_ID, "gat_left", e))?;
        let right = projected
            .unsqueeze(1)
            .and_then(|t| t.broadcast_as((batch, nodes, nodes, out_dim)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(GTFTS_ID, "gat_right", e))?;
        let pair = Tensor::cat(&[&left, &right], 3)
            .map_err(|e| tensor_err(GTFTS_ID, "gat_pair", e))?;
        let score = linear_nd_f32(&pair, &self.attn_w, Some(&self.attn_b))
            .and_then(|t| t.squeeze(3))
            .map_err(|e| tensor_err(GTFTS_ID, "gat_score", e))?;
        let masked = zero_mask
            .where_cond(fill_tensor, &score)
            .map_err(|e| tensor_err(GTFTS_ID, "gat_mask", e))?;
        let alpha = softmax_dim(&masked, 2).map_err(|e| tensor_err(GTFTS_ID, "gat_softmax", e))?;
        alpha
            .contiguous()
            .and_then(|a| a.matmul(&projected.contiguous()?))
            .and_then(|y| y.relu())
            .map_err(|e| tensor_err(GTFTS_ID, "gat_out", e))
    }
}

#[derive(Clone, Debug)]
struct MultiGat {
    threshold: f64,
    gat1: GatLayer,
    gat2: GatLayer,
}

impl MultiGat {
    fn forward(&self, x: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        let adjacency = build_graphs(x, self.threshold)?;
        let (batch, nodes, _) = adjacency
            .dims3()
            .map_err(|e| tensor_err(GTFTS_ID, "adj", e))?;
        let adj_vals = adjacency
            .detach()
            .contiguous()
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| tensor_err(GTFTS_ID, "adj", e))?;
        let mask_u8: Vec<u8> = adj_vals
            .into_iter()
            .map(|v| u8::from(v == 0.0_f32))
            .collect();
        let zero_mask = Tensor::from_vec(mask_u8, (batch, nodes, nodes), x.device())
            .map_err(|e| tensor_err(GTFTS_ID, "zero_mask", e))?;
        let fill_tensor = Tensor::full(GAT_MASK_FILL, (batch, nodes, nodes), x.device())
            .map_err(|e| tensor_err(GTFTS_ID, "fill_tensor", e))?;
        let hidden = self.gat1.forward(x, &zero_mask, &fill_tensor)?;
        self.gat2.forward(&hidden, &zero_mask, &fill_tensor)
    }
}

#[derive(Clone, Debug)]
struct MrmcFusion {
    fc1_w: Tensor,
    fc1_b: Tensor,
    fc2_w: Tensor,
    fc2_b: Tensor,
}

fn stream_response(latent: &Tensor, target: &Tensor) -> Result<Tensor, GraphLfWorldError> {
    let contracted = target
        .sum_keepdim(2)
        .and_then(|t| t.unsqueeze(3))
        .map_err(|e| tensor_err(GTFTS_ID, "contracted", e))?;
    let view = latent
        .unsqueeze(1)
        .and_then(|t| t.permute((0, 1, 3, 2)))
        .and_then(|t| t.contiguous())
        .map_err(|e| tensor_err(GTFTS_ID, "latent_view", e))?;
    contracted
        .broadcast_mul(&view)
        .and_then(|p| stable_sigmoid(&p))
        .map_err(|e| tensor_err(GTFTS_ID, "stream_response", e))
}

fn correlation_term(
    time_latent: &Tensor,
    freq_latent: &Tensor,
    target: &Tensor,
) -> Result<Tensor, GraphLfWorldError> {
    // 严格保留上游不对称归约：R1 对所有轴取均值，R2 连续沿轴 1 求和两次。
    let r1 = stream_response(time_latent, target)?
        .sum(1)
        .and_then(|t| t.mean_all())
        .map_err(|e| tensor_err(GTFTS_ID, "corr_r1", e))?;
    let r2 = stream_response(freq_latent, target)?
        .sum(1)
        .and_then(|t| t.sum(1))
        .map_err(|e| tensor_err(GTFTS_ID, "corr_r2", e))?;
    r2.broadcast_add(&r1)
        .and_then(|s| s.sum(1))
        .and_then(|s| s.neg())
        .and_then(|s| s.mean_all())
        .map_err(|e| tensor_err(GTFTS_ID, "corr_term", e))
}

impl MrmcFusion {
    fn forward(
        &self,
        time_features: &Tensor,
        freq_features: &Tensor,
        target: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor, Tensor), GraphLfWorldError> {
        let time_latent = linear_nd_f32(time_features, &self.fc1_w, Some(&self.fc1_b))
            .and_then(|t| stable_sigmoid(&t))
            .map_err(|e| tensor_err(GTFTS_ID, "time_latent", e))?;
        let freq_latent = linear_nd_f32(freq_features, &self.fc2_w, Some(&self.fc2_b))
            .and_then(|t| stable_sigmoid(&t))
            .map_err(|e| tensor_err(GTFTS_ID, "freq_latent", e))?;
        let fused = Tensor::cat(&[&time_latent, &freq_latent], 2)
            .map_err(|e| tensor_err(GTFTS_ID, "fused", e))?;
        let diff_feat = time_features
            .sub(freq_features)
            .map_err(|e| tensor_err(GTFTS_ID, "diff_feat", e))?;
        let similarity = l2_norm_last_dim(&diff_feat)
            .and_then(|n| n.neg())
            .and_then(|n| n.exp())
            .and_then(|n| n.unsqueeze(2))
            .map_err(|e| tensor_err(GTFTS_ID, "similarity", e))?;
        let consistency = time_latent
            .sub(&freq_latent)
            .and_then(|d| d.sqr())
            .and_then(|d| similarity.broadcast_mul(&d))
            .and_then(|t| t.mean_all())
            .map_err(|e| tensor_err(GTFTS_ID, "consistency", e))?;
        let correlation = match target {
            Some(tgt) => correlation_term(&time_latent, &freq_latent, tgt)?,
            None => Tensor::zeros((), DType::F32, fused.device())
                .map_err(|e| tensor_err(GTFTS_ID, "corr_zero", e))?,
        };
        Ok((fused, consistency, correlation))
    }
}

/// GTFTS 图时频双流多步预测模型。
#[derive(Clone, Debug)]
pub struct Gtfts {
    pub config: GtftsConfig,
    input_dim: usize,
    output_dim: usize,
    time_gat: MultiGat,
    freq_gat: MultiGat,
    fusion: MrmcFusion,
    lstm_weight_ih: Tensor,
    lstm_weight_hh: Tensor,
    lstm_bias_ih: Tensor,
    lstm_bias_hh: Tensor,
    projection_w: Tensor,
    projection_b: Tensor,
}

fn gtfts_param_specs(cfg: &GtftsConfig) -> Result<Vec<(String, Vec<usize>)>, GraphLfWorldError> {
    cfg.validate()?;
    let input_dim = cfg.resolved_input_dim()?;
    let output_dim = cfg.resolved_output_dim()?;
    let h = cfg.hidden_dim;
    let l = cfg.latent_dim;
    let p = cfg.pred_len;
    let freq_dim = cfg.freq_dim();
    let mut specs = Vec::with_capacity(26);
    for (prefix, in_d) in [("time_gat", cfg.seq_len), ("freq_gat", freq_dim)] {
        specs.push((format!("{prefix}.gat1.proj.weight"), vec![h, in_d]));
        specs.push((format!("{prefix}.gat1.proj.bias"), vec![h]));
        specs.push((format!("{prefix}.gat1.attn.weight"), vec![1, 2 * h]));
        specs.push((format!("{prefix}.gat1.attn.bias"), vec![1]));
        specs.push((format!("{prefix}.gat2.proj.weight"), vec![h, h]));
        specs.push((format!("{prefix}.gat2.proj.bias"), vec![h]));
        specs.push((format!("{prefix}.gat2.attn.weight"), vec![1, 2 * h]));
        specs.push((format!("{prefix}.gat2.attn.bias"), vec![1]));
    }
    specs.push(("fusion.fc1.weight".into(), vec![l, h]));
    specs.push(("fusion.fc1.bias".into(), vec![l]));
    specs.push(("fusion.fc2.weight".into(), vec![l, h]));
    specs.push(("fusion.fc2.bias".into(), vec![l]));
    specs.push(("lstm.weight_ih_l0".into(), vec![4 * p, 2 * l]));
    specs.push(("lstm.weight_hh_l0".into(), vec![4 * p, p]));
    specs.push(("lstm.bias_ih_l0".into(), vec![4 * p]));
    specs.push(("lstm.bias_hh_l0".into(), vec![4 * p]));
    specs.push(("projection.weight".into(), vec![output_dim, input_dim]));
    specs.push(("projection.bias".into(), vec![output_dim]));
    Ok(specs)
}

impl Gtfts {
    pub fn init(
        config: GtftsConfig,
        spec: &InitSpec,
        seed: u64,
    ) -> Result<Self, GraphLfWorldError> {
        config.validate()?;
        spec.validate(GTFTS_ID).map_err(GraphLfWorldError::from)?;
        let specs = gtfts_param_specs(&config)?;
        let mut params = NamedTensors::new();
        for (key, shape) in specs {
            let t = spec
                .gen_tensor(seed, &key, &shape, GTFTS_ID)
                .map_err(GraphLfWorldError::from)?;
            params.insert(key, t);
        }
        Self::from_named(config, &params)
    }

    pub fn from_named(
        config: GtftsConfig,
        params: &NamedTensors,
    ) -> Result<Self, GraphLfWorldError> {
        config.validate()?;
        let specs = gtfts_param_specs(&config)?;
        let expected: BTreeSet<String> = specs.iter().map(|(k, _)| k.clone()).collect();
        check_exact_keys(params, &expected, GTFTS_ID, "参数")?;
        let input_dim = config.resolved_input_dim()?;
        let output_dim = config.resolved_output_dim()?;
        let h = config.hidden_dim;
        let l = config.latent_dim;
        let p = config.pred_len;
        let freq_dim = config.freq_dim();

        let load_gat = |prefix: &str, in_d: usize| -> Result<MultiGat, GraphLfWorldError> {
            Ok(MultiGat {
                threshold: config.graph_threshold,
                gat1: GatLayer {
                    proj_w: require_f32(
                        params,
                        &format!("{prefix}.gat1.proj.weight"),
                        &[h, in_d],
                        GTFTS_ID,
                    )?,
                    proj_b: require_f32(
                        params,
                        &format!("{prefix}.gat1.proj.bias"),
                        &[h],
                        GTFTS_ID,
                    )?,
                    attn_w: require_f32(
                        params,
                        &format!("{prefix}.gat1.attn.weight"),
                        &[1, 2 * h],
                        GTFTS_ID,
                    )?,
                    attn_b: require_f32(
                        params,
                        &format!("{prefix}.gat1.attn.bias"),
                        &[1],
                        GTFTS_ID,
                    )?,
                },
                gat2: GatLayer {
                    proj_w: require_f32(
                        params,
                        &format!("{prefix}.gat2.proj.weight"),
                        &[h, h],
                        GTFTS_ID,
                    )?,
                    proj_b: require_f32(
                        params,
                        &format!("{prefix}.gat2.proj.bias"),
                        &[h],
                        GTFTS_ID,
                    )?,
                    attn_w: require_f32(
                        params,
                        &format!("{prefix}.gat2.attn.weight"),
                        &[1, 2 * h],
                        GTFTS_ID,
                    )?,
                    attn_b: require_f32(
                        params,
                        &format!("{prefix}.gat2.attn.bias"),
                        &[1],
                        GTFTS_ID,
                    )?,
                },
            })
        };

        Ok(Self {
            time_gat: load_gat("time_gat", config.seq_len)?,
            freq_gat: load_gat("freq_gat", freq_dim)?,
            fusion: MrmcFusion {
                fc1_w: require_f32(params, "fusion.fc1.weight", &[l, h], GTFTS_ID)?,
                fc1_b: require_f32(params, "fusion.fc1.bias", &[l], GTFTS_ID)?,
                fc2_w: require_f32(params, "fusion.fc2.weight", &[l, h], GTFTS_ID)?,
                fc2_b: require_f32(params, "fusion.fc2.bias", &[l], GTFTS_ID)?,
            },
            lstm_weight_ih: require_f32(params, "lstm.weight_ih_l0", &[4 * p, 2 * l], GTFTS_ID)?,
            lstm_weight_hh: require_f32(params, "lstm.weight_hh_l0", &[4 * p, p], GTFTS_ID)?,
            lstm_bias_ih: require_f32(params, "lstm.bias_ih_l0", &[4 * p], GTFTS_ID)?,
            lstm_bias_hh: require_f32(params, "lstm.bias_hh_l0", &[4 * p], GTFTS_ID)?,
            projection_w: require_f32(
                params,
                "projection.weight",
                &[output_dim, input_dim],
                GTFTS_ID,
            )?,
            projection_b: require_f32(params, "projection.bias", &[output_dim], GTFTS_ID)?,
            config,
            input_dim,
            output_dim,
        })
    }

    pub fn rebind_vars(&mut self, vars: &NamedTensors) -> Result<(), GraphLfWorldError> {
        let rebound = Self::from_named(self.config.clone(), vars)?;
        *self = rebound;
        Ok(())
    }

    fn run_lstm(&self, fused: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        let (batch, nodes, _) = fused
            .dims3()
            .map_err(|e| tensor_err(GTFTS_ID, "lstm_in", e))?;
        let h_size = self.config.pred_len;
        let x_proj = linear_nd_f32(fused, &self.lstm_weight_ih, Some(&self.lstm_bias_ih))
            .map_err(|e| tensor_err(GTFTS_ID, "lstm_ih", e))?;
        let wh_t = self
            .lstm_weight_hh
            .t()
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(GTFTS_ID, "lstm_hh", e))?;
        let mut h = Tensor::zeros((batch, h_size), DType::F32, fused.device())
            .map_err(|e| tensor_err(GTFTS_ID, "lstm_h0", e))?;
        let mut c = Tensor::zeros((batch, h_size), DType::F32, fused.device())
            .map_err(|e| tensor_err(GTFTS_ID, "lstm_c0", e))?;
        let mut steps = Vec::with_capacity(nodes);
        for t in 0..nodes {
            let gi = x_proj
                .narrow(1, t, 1)
                .and_then(|v| v.squeeze(1))
                .map_err(|e| tensor_err(GTFTS_ID, "lstm_gi", e))?;
            let gh = h
                .matmul(&wh_t)
                .and_then(|v| v.broadcast_add(&self.lstm_bias_hh))
                .map_err(|e| tensor_err(GTFTS_ID, "lstm_gh", e))?;
            let gates = gi
                .add(&gh)
                .map_err(|e| tensor_err(GTFTS_ID, "lstm_gates", e))?;
            let i_gate = gates
                .narrow(1, 0, h_size)
                .and_then(|v| stable_sigmoid(&v))
                .map_err(|e| tensor_err(GTFTS_ID, "lstm_i", e))?;
            let f_gate = gates
                .narrow(1, h_size, h_size)
                .and_then(|v| stable_sigmoid(&v))
                .map_err(|e| tensor_err(GTFTS_ID, "lstm_f", e))?;
            let g_gate = gates
                .narrow(1, 2 * h_size, h_size)
                .and_then(|v| v.tanh())
                .map_err(|e| tensor_err(GTFTS_ID, "lstm_g", e))?;
            let o_gate = gates
                .narrow(1, 3 * h_size, h_size)
                .and_then(|v| stable_sigmoid(&v))
                .map_err(|e| tensor_err(GTFTS_ID, "lstm_o", e))?;
            c = f_gate
                .mul(&c)
                .and_then(|fc| fc.add(&i_gate.mul(&g_gate)?))
                .map_err(|e| tensor_err(GTFTS_ID, "lstm_c", e))?;
            h = o_gate
                .mul(&c.tanh().map_err(|e| tensor_err(GTFTS_ID, "lstm_ctanh", e))?)
                .map_err(|e| tensor_err(GTFTS_ID, "lstm_h", e))?;
            steps.push(h.clone());
        }
        Tensor::stack(&steps, 1).map_err(|e| tensor_err(GTFTS_ID, "lstm_out", e))
    }

    /// 前向传播：训练态且给出 `y_future` 时返回 `(pred, Some(aux))`，否则返回 `(pred, None)`。
    pub fn forward(
        &self,
        x_enc: &Tensor,
        x_mark_enc: Option<&Tensor>,
        x_dec: Option<&Tensor>,
        x_mark_dec: Option<&Tensor>,
        y_future: Option<&Tensor>,
        training: bool,
    ) -> Result<(Tensor, Option<Tensor>), GraphLfWorldError> {
        let _ = (x_mark_enc, x_dec, x_mark_dec);
        check_finite_f32(x_enc, GTFTS_ID, "x_enc")?;
        let (batch, seq_len, enc_in) = x_enc.dims3().map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_enc",
                GTFTS_ID,
                "GTFTS 的 x_enc 形状必须是 [B, seq_len, enc_in]",
            )
        })?;
        if batch == 0 || seq_len != self.config.seq_len || enc_in != self.input_dim {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_enc",
                GTFTS_ID,
                "GTFTS 的 x_enc 形状必须是 [B, seq_len, enc_in]",
            ));
        }

        let target = if training { y_future } else { None };
        if let Some(tgt) = target {
            check_finite_f32(tgt, GTFTS_ID, "y_future")?;
            let (tb, tp, tc) = tgt.dims3().map_err(|_| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    "y_future",
                    GTFTS_ID,
                    "GTFTS 的 y_future 形状必须是 [B, pred_len, c_out]",
                )
            })?;
            if tb != batch || tp != self.config.pred_len || tc != self.output_dim {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    "y_future",
                    GTFTS_ID,
                    "GTFTS 的 y_future 形状必须是 [B, pred_len, c_out]",
                ));
            }
        }

        let series = x_enc
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(GTFTS_ID, "series", e))?;
        let time_hidden = self.time_gat.forward(&series)?;
        let stft_feat = compute_stft_batch(&series, self.config.n_fft)?;
        let freq_hidden = self.freq_gat.forward(&stft_feat)?;
        let (fused, consistency, correlation) =
            self.fusion.forward(&time_hidden, &freq_hidden, target)?;
        let feature = self.run_lstm(&fused)?;
        let pred = feature
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .and_then(|t| linear_nd_f32(&t, &self.projection_w, Some(&self.projection_b)))
            .map_err(|e| tensor_err(GTFTS_ID, "projection", e))?;

        match target {
            None => Ok((pred, None)),
            Some(_) => {
                let c_part = consistency
                    .affine(self.config.consistency_weight, 0.0)
                    .map_err(|e| tensor_err(GTFTS_ID, "consistency_w", e))?;
                let r_part = correlation
                    .affine(self.config.correlation_weight, 0.0)
                    .map_err(|e| tensor_err(GTFTS_ID, "correlation_w", e))?;
                let aux = c_part
                    .add(&r_part)
                    .map_err(|e| tensor_err(GTFTS_ID, "aux", e))?;
                Ok((pred, Some(aux)))
            }
        }
    }
}

impl GraphLfWorldModel for Gtfts {
    fn id(&self) -> &'static str {
        GTFTS_ID
    }

    fn task(&self) -> &str {
        "long_term_forecast"
    }

    fn input_channels(&self) -> usize {
        self.input_dim
    }

    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        for (prefix, mg) in [("time_gat", &self.time_gat), ("freq_gat", &self.freq_gat)] {
            out.insert(
                format!("{prefix}.gat1.proj.weight"),
                mg.gat1.proj_w.clone(),
            );
            out.insert(format!("{prefix}.gat1.proj.bias"), mg.gat1.proj_b.clone());
            out.insert(
                format!("{prefix}.gat1.attn.weight"),
                mg.gat1.attn_w.clone(),
            );
            out.insert(format!("{prefix}.gat1.attn.bias"), mg.gat1.attn_b.clone());
            out.insert(
                format!("{prefix}.gat2.proj.weight"),
                mg.gat2.proj_w.clone(),
            );
            out.insert(format!("{prefix}.gat2.proj.bias"), mg.gat2.proj_b.clone());
            out.insert(
                format!("{prefix}.gat2.attn.weight"),
                mg.gat2.attn_w.clone(),
            );
            out.insert(format!("{prefix}.gat2.attn.bias"), mg.gat2.attn_b.clone());
        }
        out.insert("fusion.fc1.weight".into(), self.fusion.fc1_w.clone());
        out.insert("fusion.fc1.bias".into(), self.fusion.fc1_b.clone());
        out.insert("fusion.fc2.weight".into(), self.fusion.fc2_w.clone());
        out.insert("fusion.fc2.bias".into(), self.fusion.fc2_b.clone());
        out.insert("lstm.weight_ih_l0".into(), self.lstm_weight_ih.clone());
        out.insert("lstm.weight_hh_l0".into(), self.lstm_weight_hh.clone());
        out.insert("lstm.bias_ih_l0".into(), self.lstm_bias_ih.clone());
        out.insert("lstm.bias_hh_l0".into(), self.lstm_bias_hh.clone());
        out.insert("projection.weight".into(), self.projection_w.clone());
        out.insert("projection.bias".into(), self.projection_b.clone());
        out
    }

    fn f32_buffers(&self) -> Result<NamedTensors, GraphLfWorldError> {
        Ok(NamedTensors::new())
    }

    fn config_json(&self) -> Result<Value, GraphLfWorldError> {
        serde_json::to_value(&self.config).map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "config",
                GTFTS_ID,
                "GTFTS 配置序列化失败",
            )
        })
    }
}
