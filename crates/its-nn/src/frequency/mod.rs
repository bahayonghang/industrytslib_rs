//! 频域、小波变换、图传播、RevIN 与稀疏专家可复用算子（#23）。

use candle_core::{Result, Tensor};

pub mod fft;
pub mod graph;
pub mod wavelet;

pub use crate::revin;
pub use crate::st_moe as moe;
pub use crate::tensor_ops::{linear_nd_f32, softmax_last_dim_f32, var_along_dim};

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
