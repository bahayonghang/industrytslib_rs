//! `frequency` 与 `mamba` 共享的 CPU `f32` 张量基础算子。

use candle_core::{Result, Tensor};

/// 通用末维线性变换：支持 2D/3D/4D 输入张量，避免 Candle `matmul` 广播限制。
pub fn linear_nd_f32(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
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
        y = y.broadcast_add(&b.reshape((1, out_dim))?)?;
    }
    let mut out_dims = dims;
    let last_mut = out_dims
        .last_mut()
        .ok_or_else(|| candle_core::Error::Msg("输出维度为空".into()))?;
    *last_mut = out_dim;
    y.reshape(out_dims)
}

/// 数值稳定可微 sigmoid：`1 / (1 + exp(-x))`。
pub fn sigmoid_f32(x: &Tensor) -> Result<Tensor> {
    x.neg()?.exp()?.affine(1.0, 1.0)?.recip()
}

/// 沿末维执行数值稳定 softmax（无需依赖 `candle-nn`）。
pub fn softmax_last_dim_f32(x: &Tensor) -> Result<Tensor> {
    let last = x.rank() - 1;
    let m = x.max_keepdim(last)?;
    let exps = x.broadcast_sub(&m)?.exp()?;
    let denom = exps.sum_keepdim(last)?;
    exps.broadcast_div(&denom)
}

/// 沿指定维度计算方差（保留维度）；显式区分无偏（`N - 1`）与有偏（`N`）。
pub fn var_along_dim(x: &Tensor, dim: usize, unbiased: bool) -> Result<Tensor> {
    let n = x.dim(dim)?;
    if n == 0 || (unbiased && n <= 1) {
        candle_core::bail!("var_along_dim 维度长度不足：dim={dim}, len={n}, unbiased={unbiased}");
    }
    let denom = if unbiased { (n - 1) as f64 } else { n as f64 };
    let mean = x.mean_keepdim(dim)?;
    x.broadcast_sub(&mean)?
        .sqr()?
        .sum_keepdim(dim)?
        .affine(1.0 / denom, 0.0)
}
