//! 频域、小波变换、图传播、RevIN 与稀疏专家可复用算子（#23）。

use candle_core::{Result, Tensor};

pub mod fft;
pub mod graph;
pub mod moe;
pub mod revin;
pub mod wavelet;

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
    *out_dims.last_mut().expect("non-empty dims") = out_dim;
    y.reshape(out_dims)
}

/// 规避 Candle 0.11.1 内置卷积权重反向传播缺陷的 `1×K` 二维膨胀卷积。
///
/// 输入 `x: [B, C_in, N, L]`，卷积核 `weight: [C_out, C_in, 1, K]`，可选 `bias: [C_out]`。
pub fn conv2d_1xk_f32(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    dilation: usize,
) -> Result<Tensor> {
    let (batch, c_in, nodes, length) = x.dims4()?;
    let (c_out, w_in, k_h, kernel) = weight.dims4()?;
    if k_h != 1 || dilation == 0 || kernel == 0 {
        candle_core::bail!(
            "conv2d_1xk_f32 仅支持 1xK 核与正膨胀系数：weight={:?}, dilation={dilation}",
            weight.dims()
        );
    }
    if c_in != w_in {
        candle_core::bail!("conv2d_1xk_f32 输入通道不符：期望 {w_in}，实际 {c_in}");
    }
    let eff_k = (kernel - 1) * dilation + 1;
    if length < eff_k {
        candle_core::bail!("conv2d_1xk_f32 序列长度 {length} 小于有效核宽 {eff_k}");
    }
    if let Some(b) = bias {
        if b.dims1()? != c_out {
            candle_core::bail!("conv2d_1xk_f32 偏置宽度不符：期望 {c_out}");
        }
    }
    let out_l = length - eff_k + 1;
    if kernel == 1 {
        let xt = x.permute((0, 2, 3, 1))?.contiguous()?;
        let w = weight.reshape((c_out, c_in))?;
        let y = linear_nd_f32(&xt, &w, bias)?;
        return y.permute((0, 3, 1, 2))?.contiguous();
    }
    let mut acc: Option<Tensor> = None;
    for k in 0..kernel {
        let offset = k * dilation;
        let slice_k = x
            .narrow(3, offset, out_l)?
            .permute((0, 2, 3, 1))?
            .contiguous()?
            .reshape((batch * nodes * out_l, c_in))?;
        let w_k = weight.narrow(3, k, 1)?.reshape((c_out, c_in))?;
        let term = slice_k.matmul(&w_k.t()?.contiguous()?)?;
        acc = Some(match acc {
            None => term,
            Some(prev) => prev.add(&term)?,
        });
    }
    let mut out = acc
        .expect("kernel >= 1")
        .reshape((batch, nodes, out_l, c_out))?
        .permute((0, 3, 1, 2))?
        .contiguous()?;
    if let Some(b) = bias {
        out = out.broadcast_add(&b.reshape((1, c_out, 1, 1))?)?;
    }
    Ok(out)
}

/// 数值稳定 sigmoid：`1 / (1 + exp(-x))`（无需依赖 `candle-nn`）。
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
