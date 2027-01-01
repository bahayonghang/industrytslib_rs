//! 纯 `candle-core` 线性层与显式逐抽头一维卷积（规避 Candle `0.11.1` Conv1D 反向缺陷）。

use candle_core::{DType, Result, Tensor};

/// 支持 2D/3D/4D 输入的末维线性投影：`x [..., in_dim]`, `weight [out_dim, in_dim]`, 可选 `bias [out_dim]`。
pub fn linear_nd_f32(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let dims = x.dims();
    if dims.is_empty() {
        candle_core::bail!("linear_nd_f32 不接受标量");
    }
    let (out_dim, in_dim) = weight.dims2()?;
    let last = dims[dims.len() - 1];
    if last != in_dim {
        candle_core::bail!("linear_nd_f32 输入宽度不符：期望 {in_dim}，实际 {last}");
    }
    let leading: usize = dims[..dims.len() - 1]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| candle_core::Error::Msg("linear_nd_f32 维度乘积溢出".into()))?;
    let flat = x.contiguous()?.reshape((leading, in_dim))?;
    let mut out = flat.matmul(&weight.t()?)?;
    if let Some(b) = bias {
        let b_dim = b.dims1()?;
        if b_dim != out_dim {
            candle_core::bail!("linear_nd_f32 偏置宽度不符：期望 {out_dim}，实际 {b_dim}");
        }
        out = out.broadcast_add(b)?;
    }
    let mut out_dims = dims[..dims.len() - 1].to_vec();
    out_dims.push(out_dim);
    out.reshape(out_dims)
}

/// 显式零填充 + 支持任意 `dilation` 与 `groups` 的一维卷积（前反向精确可微）。
/// `x`: `[B, C_in, L]`，`weight`: `[C_out, C_in / groups, K]`，可选 `bias`: `[C_out]`。
pub fn conv1d_f32(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    padding: usize,
    dilation: usize,
    groups: usize,
) -> Result<Tensor> {
    let (batch, c_in, length) = x.dims3()?;
    let (c_out, w_in, kernel) = weight.dims3()?;
    if batch == 0
        || length == 0
        || c_in == 0
        || c_out == 0
        || kernel == 0
        || dilation == 0
        || groups == 0
    {
        candle_core::bail!(
            "conv1d_f32 维度、膨胀或分组须为正：x={:?}, weight={:?}, dilation={dilation}, groups={groups}",
            x.dims(),
            weight.dims()
        );
    }
    if c_in % groups != 0 || c_out % groups != 0 {
        candle_core::bail!(
            "conv1d_f32 通道须整除 groups：c_in={c_in}, c_out={c_out}, groups={groups}"
        );
    }
    if w_in != c_in / groups {
        candle_core::bail!(
            "conv1d_f32 权重输入通道不符：期望 {}，实际 {w_in}",
            c_in / groups
        );
    }
    if let Some(b) = bias {
        let b_dim = b.dims1()?;
        if b_dim != c_out {
            candle_core::bail!("conv1d_f32 偏置宽度不符：期望 {c_out}，实际 {b_dim}");
        }
    }
    let eff_kernel = (kernel - 1)
        .checked_mul(dilation)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| candle_core::Error::Msg("conv1d_f32 有效核宽溢出".into()))?;
    let padded_len = padding
        .checked_mul(2)
        .and_then(|v| v.checked_add(length))
        .ok_or_else(|| candle_core::Error::Msg("conv1d_f32 填充长度溢出".into()))?;
    let out_len = padded_len
        .checked_sub(eff_kernel)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "conv1d_f32 填充后长度 {padded_len} 小于有效核宽 {eff_kernel}"
            ))
        })?;

    let padded = if padding > 0 {
        let pad = Tensor::zeros((batch, c_in, padding), DType::F32, x.device())?;
        Tensor::cat(&[&pad, x, &pad], 2)?
    } else {
        x.clone()
    };

    let mut out = if groups == 1 {
        let mut acc: Option<Tensor> = None;
        for k in 0..kernel {
            let offset = k * dilation;
            let slice_k = padded.narrow(2, offset, out_len)?.transpose(1, 2)?;
            let w_k = weight.narrow(2, k, 1)?.reshape((c_out, c_in))?;
            let term = linear_nd_f32(&slice_k, &w_k, None)?;
            acc = Some(match acc {
                None => term,
                Some(prev) => prev.add(&term)?,
            });
        }
        acc.ok_or_else(|| candle_core::Error::Msg("conv1d_f32 kernel_size 须大于 0".into()))?
            .transpose(1, 2)?
    } else if groups == c_in && c_out == c_in {
        let mut acc: Option<Tensor> = None;
        for k in 0..kernel {
            let offset = k * dilation;
            let slice_k = padded.narrow(2, offset, out_len)?;
            let w_k = weight.narrow(2, k, 1)?.reshape((1, c_out, 1))?;
            let term = slice_k.broadcast_mul(&w_k)?;
            acc = Some(match acc {
                None => term,
                Some(prev) => prev.add(&term)?,
            });
        }
        acc.ok_or_else(|| candle_core::Error::Msg("conv1d_f32 kernel_size 须大于 0".into()))?
    } else {
        let in_per_g = c_in / groups;
        let out_per_g = c_out / groups;
        let mut parts = Vec::with_capacity(groups);
        for g in 0..groups {
            let x_g = padded.narrow(1, g * in_per_g, in_per_g)?;
            let w_g = weight.narrow(0, g * out_per_g, out_per_g)?;
            let y_g = conv1d_f32(&x_g, &w_g, None, 0, dilation, 1)?;
            parts.push(y_g);
        }
        Tensor::cat(&parts, 1)?
    };

    if let Some(b) = bias {
        out = out.broadcast_add(&b.reshape((1, c_out, 1))?)?;
    }
    Ok(out)
}

/// 核宽 1、无填充、单组卷积快速通道。
pub fn conv1d_k1_f32(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let (c_out, c_in, kernel) = weight.dims3()?;
    if kernel != 1 {
        candle_core::bail!("conv1d_k1_f32 仅支持核宽 1，实际 {kernel}");
    }
    let w2 = weight.reshape((c_out, c_in))?;
    linear_nd_f32(&x.transpose(1, 2)?, &w2, bias)?.transpose(1, 2)
}
