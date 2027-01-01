//! 精确匹配 `industrytslib.models.time_series.layers.WaveletEncoderLayer.DWT1D` 的一维离散小波变换。
//!
//! 注意上游实现怪癖：`mode == "symmetric"` 实际调用 `F.pad(..., mode="reflect")`（不重复边界元素，
//! 要求 `seq_len > filter_len - 1`），且将 `pywt.Wavelet(w).dec_lo/dec_hi` 反转后以 `stride=2` 做
//! depthwise 卷积并裁剪到 `(seq_len + 1) // 2`。

use candle_core::{DType, Device, Result, Tensor};

use crate::wavelet_filters::wavelet_filters;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Dwt1dMode {
    Symmetric,
    Zero,
}

impl Dwt1dMode {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "symmetric" | "reflect" => Ok(Self::Symmetric),
            "zero" => Ok(Self::Zero),
            other => candle_core::bail!("不支持的 DWT1D 边界模式：{other}"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Symmetric => "symmetric",
            Self::Zero => "zero",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Dwt1d {
    pub lo_d: Tensor,
    pub hi_d: Tensor,
    pub mode: Dwt1dMode,
}

impl Dwt1d {
    pub fn from_wavelet(wavelet: &str, mode: Dwt1dMode) -> Result<Self> {
        let filters = wavelet_filters(wavelet)?;
        let lo_rev: Vec<f32> = filters.dec_lo.iter().rev().map(|&v| v as f32).collect();
        let hi_rev: Vec<f32> = filters.dec_hi.iter().rev().map(|&v| v as f32).collect();
        let n = lo_rev.len();
        let lo_d = Tensor::from_vec(lo_rev, n, &Device::Cpu)?;
        let hi_d = Tensor::from_vec(hi_rev, n, &Device::Cpu)?;
        Ok(Self { lo_d, hi_d, mode })
    }

    pub fn from_buffers(lo_d: Tensor, hi_d: Tensor, mode: Dwt1dMode) -> Result<Self> {
        let lo_len = lo_d.dims1()?;
        let hi_len = hi_d.dims1()?;
        if lo_len == 0 || lo_len != hi_len {
            candle_core::bail!("DWT1D 滤波器长度无效：lo={lo_len}, hi={hi_len}");
        }
        if lo_d.dtype() != DType::F32 || hi_d.dtype() != DType::F32 {
            candle_core::bail!("DWT1D 滤波器须为 F32");
        }
        let lo_vals = lo_d.to_vec1::<f32>()?;
        let hi_vals = hi_d.to_vec1::<f32>()?;
        if !lo_vals.iter().all(|v| v.is_finite()) || !hi_vals.iter().all(|v| v.is_finite()) {
            candle_core::bail!("DWT1D 滤波器包含非有限值");
        }
        Ok(Self { lo_d, hi_d, mode })
    }

    /// 输入 `[B, C, L]`，输出 `(x_low, x_high)`，各自形状 `[B, C, (L + 1) / 2]`。
    pub fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let (batch, channels, seq_len) = x.dims3()?;
        let filter_len = self.lo_d.dims1()?;
        if batch == 0 || channels == 0 || seq_len == 0 {
            candle_core::bail!("DWT1D 输入维度须为正：{:?}", x.dims());
        }
        let pad_len = filter_len - 1;
        let target_len = seq_len.div_ceil(2);
        let padded = match self.mode {
            Dwt1dMode::Zero => {
                if pad_len == 0 {
                    x.clone()
                } else {
                    let z = Tensor::zeros((batch, channels, pad_len), DType::F32, x.device())?;
                    Tensor::cat(&[&z, x, &z], 2)?
                }
            }
            Dwt1dMode::Symmetric => {
                if pad_len == 0 {
                    x.clone()
                } else {
                    if seq_len <= pad_len {
                        candle_core::bail!(
                            "DWT1D reflect padding 要求 seq_len ({seq_len}) > pad_len ({pad_len})"
                        );
                    }
                    let mut parts = Vec::with_capacity(2 * pad_len + 1);
                    for i in (1..=pad_len).rev() {
                        parts.push(x.narrow(2, i, 1)?);
                    }
                    parts.push(x.clone());
                    for step in 1..=pad_len {
                        parts.push(x.narrow(2, seq_len - 1 - step, 1)?);
                    }
                    Tensor::cat(&parts, 2)?
                }
            }
        };
        let padded_len = padded.dim(2)?;
        let lo_vec = self.lo_d.detach().to_vec1::<f32>()?;
        let hi_vec = self.hi_d.detach().to_vec1::<f32>()?;
        let m_lo = build_strided_toeplitz(&lo_vec, padded_len, target_len, x.device())?;
        let m_hi = build_strided_toeplitz(&hi_vec, padded_len, target_len, x.device())?;

        let x_2d = padded
            .contiguous()?
            .reshape((batch * channels, padded_len))?;
        let x_low = x_2d.matmul(&m_lo)?.reshape((batch, channels, target_len))?;
        let x_high = x_2d.matmul(&m_hi)?.reshape((batch, channels, target_len))?;
        Ok((x_low, x_high))
    }
}

fn build_strided_toeplitz(
    filt: &[f32],
    padded_len: usize,
    target_len: usize,
    device: &Device,
) -> Result<Tensor> {
    let f_len = filt.len();
    let max_needed = (target_len - 1) * 2 + f_len;
    if padded_len < max_needed {
        candle_core::bail!("DWT1D 填充长度 {padded_len} 不足卷积窗口 {max_needed}");
    }
    let mut mat = vec![0.0_f32; padded_len * target_len];
    for t in 0..target_len {
        let base = 2 * t;
        for (k, &coef) in filt.iter().enumerate() {
            mat[(base + k) * target_len + t] = coef;
        }
    }
    Tensor::from_vec(mat, (padded_len, target_len), device)
}
