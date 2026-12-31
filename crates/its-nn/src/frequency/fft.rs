//! 可微精确一维实数傅里叶变换（任意奇偶长度）与复数线性/激活原语。

use std::f64::consts::PI;

use candle_core::{CpuStorage, CustomOp2, Device, Layout, Result, Shape, Tensor};

use super::linear_nd_f32;

#[derive(Clone, Debug)]
pub struct ComplexTensor {
    pub real: Tensor,
    pub imag: Tensor,
}

fn dft_rfft_matrices(n: usize, device: &Device) -> Result<(Tensor, Tensor)> {
    let k_len = n / 2 + 1;
    let mut cos_mat = Vec::with_capacity(n * k_len);
    let mut sin_mat = Vec::with_capacity(n * k_len);
    let two_pi_over_n = 2.0 * PI / (n as f64);
    for t in 0..n {
        for k in 0..k_len {
            let angle = two_pi_over_n * (t as f64) * (k as f64);
            cos_mat.push(angle.cos() as f32);
            sin_mat.push((-angle.sin()) as f32);
        }
    }
    Ok((
        Tensor::from_vec(cos_mat, (n, k_len), device)?,
        Tensor::from_vec(sin_mat, (n, k_len), device)?,
    ))
}

fn dft_irfft_matrices(k_len: usize, out_len: usize, device: &Device) -> Result<(Tensor, Tensor)> {
    let mut cos_mat = Vec::with_capacity(k_len * out_len);
    let mut sin_mat = Vec::with_capacity(k_len * out_len);
    let two_pi_over_n = 2.0 * PI / (out_len as f64);
    let inv_n = 1.0 / (out_len as f64);
    let even = out_len % 2 == 0;
    for k in 0..k_len {
        let weight = if k == 0 || (even && k == k_len - 1) {
            1.0
        } else {
            2.0
        };
        let scale = weight * inv_n;
        for t in 0..out_len {
            let angle = two_pi_over_n * (k as f64) * (t as f64);
            cos_mat.push((scale * angle.cos()) as f32);
            sin_mat.push((-scale * angle.sin()) as f32);
        }
    }
    Ok((
        Tensor::from_vec(cos_mat, (k_len, out_len), device)?,
        Tensor::from_vec(sin_mat, (k_len, out_len), device)?,
    ))
}

fn move_dim_last(x: &Tensor, dim: usize) -> Result<Tensor> {
    let rank = x.rank();
    if dim >= rank {
        candle_core::bail!("维度越界：dim={dim}, rank={rank}");
    }
    if dim + 1 == rank {
        return Ok(x.clone());
    }
    let mut perm: Vec<usize> = (0..rank).filter(|&d| d != dim).collect();
    perm.push(dim);
    x.permute(perm)
}

fn restore_dim_from_last(x: &Tensor, target_dim: usize) -> Result<Tensor> {
    let rank = x.rank();
    if target_dim + 1 == rank {
        return Ok(x.clone());
    }
    let mut perm = Vec::with_capacity(rank);
    for i in 0..target_dim {
        perm.push(i);
    }
    perm.push(rank - 1);
    for i in target_dim..(rank - 1) {
        perm.push(i);
    }
    x.permute(perm)
}

/// 沿 `dim` 执行精确一维实数 FFT，返回 `(real, imag)`。
pub fn rfft_1d(x: &Tensor, dim: usize) -> Result<(Tensor, Tensor)> {
    let n = x.dim(dim)?;
    if n == 0 {
        candle_core::bail!("rfft_1d 长度必须为正");
    }
    let xm = move_dim_last(x, dim)?;
    let mut out_dims = xm.dims().to_vec();
    let rows: usize = out_dims[..out_dims.len() - 1].iter().product();
    let k_len = n / 2 + 1;
    let flat = xm.contiguous()?.reshape((rows, n))?;
    let (c_re, c_im) = dft_rfft_matrices(n, x.device())?;
    let re = flat.matmul(&c_re)?;
    let im = flat.matmul(&c_im)?;
    *out_dims.last_mut().expect("non-empty dims") = k_len;
    let re = restore_dim_from_last(&re.reshape(out_dims.as_slice())?, dim)?.contiguous()?;
    let im = restore_dim_from_last(&im.reshape(out_dims.as_slice())?, dim)?.contiguous()?;
    Ok((re, im))
}

/// 沿 `dim` 执行精确一维逆实数 FFT；`out_len` 为 `None` 时取 `2 * (K - 1)`。
pub fn irfft_1d(re: &Tensor, im: &Tensor, dim: usize, out_len: Option<usize>) -> Result<Tensor> {
    if re.dims() != im.dims() {
        candle_core::bail!(
            "irfft_1d 实部/虚部形状不符：{:?} vs {:?}",
            re.dims(),
            im.dims()
        );
    }
    let k_len = re.dim(dim)?;
    if k_len == 0 {
        candle_core::bail!("irfft_1d 频点长度必须为正");
    }
    let n = out_len.unwrap_or_else(|| 2 * k_len.saturating_sub(1));
    if n == 0 || n / 2 + 1 != k_len {
        candle_core::bail!("irfft_1d 频点与目标长度不匹配：k_len={k_len}, out_len={n}");
    }
    let rm = move_dim_last(re, dim)?;
    let mm = move_dim_last(im, dim)?;
    let mut out_dims = rm.dims().to_vec();
    let rows: usize = out_dims[..out_dims.len() - 1].iter().product();
    let r_flat = rm.contiguous()?.reshape((rows, k_len))?;
    let m_flat = mm.contiguous()?.reshape((rows, k_len))?;
    let (w_re, w_im) = dft_irfft_matrices(k_len, n, re.device())?;
    let y = r_flat.matmul(&w_re)?.add(&m_flat.matmul(&w_im)?)?;
    *out_dims.last_mut().expect("non-empty dims") = n;
    restore_dim_from_last(&y.reshape(out_dims.as_slice())?, dim)?.contiguous()
}

struct ComplexAbsOp;

impl CustomOp2 for ComplexAbsOp {
    fn name(&self) -> &'static str {
        "complex_abs"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let re = s1.as_slice::<f32>()?;
        let im = s2.as_slice::<f32>()?;
        if l1.dims() != l2.dims() {
            candle_core::bail!("complex_abs 形状不一致：{:?} vs {:?}", l1.dims(), l2.dims());
        }
        let n = l1.shape().elem_count();
        let mut out = Vec::with_capacity(n);
        if l1.is_contiguous() && l2.is_contiguous() {
            let r_off = l1.start_offset();
            let i_off = l2.start_offset();
            for idx in 0..n {
                let rv = re[r_off + idx];
                let iv = im[i_off + idx];
                out.push((rv * rv + iv * iv).sqrt());
            }
        } else {
            candle_core::bail!("complex_abs 需要连续输入张量");
        }
        Ok((CpuStorage::F32(out), l1.shape().clone()))
    }

    fn bwd(
        &self,
        arg1: &Tensor,
        arg2: &Tensor,
        res: &Tensor,
        grad_res: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let r = res.detach().contiguous()?.flatten_all()?.to_vec1::<f32>()?;
        let g = grad_res
            .detach()
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let re = arg1
            .detach()
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let im = arg2
            .detach()
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut gre = Vec::with_capacity(r.len());
        let mut gim = Vec::with_capacity(r.len());
        for i in 0..r.len() {
            if r[i] == 0.0 {
                gre.push(0.0);
                gim.push(0.0);
            } else {
                let scale = g[i] / r[i];
                gre.push(scale * re[i]);
                gim.push(scale * im[i]);
            }
        }
        let gre = Tensor::from_vec(gre, arg1.dims(), arg1.device())?;
        let gim = Tensor::from_vec(gim, arg2.dims(), arg2.device())?;
        Ok((Some(gre), Some(gim)))
    }
}

/// 复数模长 `sqrt(re^2 + im^2)`；在零点处梯度安全置零，避免全常数输入出现 NaN。
pub fn complex_abs(re: &Tensor, im: &Tensor) -> Result<Tensor> {
    let re_c = re.contiguous()?;
    let im_c = im.contiguous()?;
    re_c.apply_op2(&im_c, ComplexAbsOp)
}

pub fn complex_relu(re: &Tensor, im: &Tensor) -> Result<ComplexTensor> {
    Ok(ComplexTensor {
        real: re.relu()?,
        imag: im.relu()?,
    })
}

#[derive(Clone, Debug)]
pub struct ComplexLinear {
    pub weight_re: Tensor,
    pub weight_im: Tensor,
    pub bias_re: Tensor,
    pub bias_im: Tensor,
}

impl ComplexLinear {
    pub fn new(weight_re: Tensor, weight_im: Tensor, bias_re: Tensor, bias_im: Tensor) -> Self {
        Self {
            weight_re,
            weight_im,
            bias_re,
            bias_im,
        }
    }

    pub fn forward(&self, x_re: &Tensor, x_im: &Tensor) -> Result<ComplexTensor> {
        let rr = linear_nd_f32(x_re, &self.weight_re, None)?;
        let ii = linear_nd_f32(x_im, &self.weight_im, None)?;
        let ri = linear_nd_f32(x_re, &self.weight_im, None)?;
        let ir = linear_nd_f32(x_im, &self.weight_re, None)?;
        let b_dim = self.bias_re.dims1()?;
        let mut b_shape = vec![1usize; x_re.rank()];
        b_shape[x_re.rank() - 1] = b_dim;
        let br = self.bias_re.reshape(b_shape.as_slice())?;
        let bi = self.bias_im.reshape(b_shape.as_slice())?;
        Ok(ComplexTensor {
            real: rr.sub(&ii)?.broadcast_add(&br)?,
            imag: ri.add(&ir)?.broadcast_add(&bi)?,
        })
    }
}
