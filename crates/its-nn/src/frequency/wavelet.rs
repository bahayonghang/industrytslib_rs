//! 一维离散小波变换（`DWT1DForward` / `DWT1DInverse`），通过 `CustomOp1`/`CustomOp2`
//! 逐位匹配 `pytorch_wavelets` 的 `AFB1D` / `SFB1D` 前向与自定义反传。

use candle_core::{CpuStorage, CustomOp1, CustomOp2, Layout, Result, Shape, Tensor};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WaveletMode {
    Zero,
    Symmetric,
    Reflect,
    Periodic,
    Periodization,
}

impl WaveletMode {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "zero" => Ok(Self::Zero),
            "symmetric" => Ok(Self::Symmetric),
            "reflect" => Ok(Self::Reflect),
            "periodic" => Ok(Self::Periodic),
            "per" | "periodization" => Ok(Self::Periodization),
            other => candle_core::bail!("不支持的小波边界模式：{other}"),
        }
    }
}

pub struct WaveletFilters {
    pub dec_lo: &'static [f64],
    pub dec_hi: &'static [f64],
    pub rec_lo: &'static [f64],
    pub rec_hi: &'static [f64],
}

/// 精确内置来自 `pywt 1.8.0` 的常用正交小波滤波器系数。
pub fn wavelet_filters(name: &str) -> Result<WaveletFilters> {
    match name {
        "haar" | "db1" => Ok(WaveletFilters {
            dec_lo: &[0.7071067811865476, 0.7071067811865476],
            dec_hi: &[-0.7071067811865476, 0.7071067811865476],
            rec_lo: &[0.7071067811865476, 0.7071067811865476],
            rec_hi: &[0.7071067811865476, -0.7071067811865476],
        }),
        "db2" => Ok(WaveletFilters {
            dec_lo: &[
                -0.12940952255126037,
                0.2241438680420134,
                0.8365163037378079,
                0.48296291314453416,
            ],
            dec_hi: &[
                -0.48296291314453416,
                0.8365163037378079,
                -0.2241438680420134,
                -0.12940952255126037,
            ],
            rec_lo: &[
                0.48296291314453416,
                0.8365163037378079,
                0.2241438680420134,
                -0.12940952255126037,
            ],
            rec_hi: &[
                -0.12940952255126037,
                -0.2241438680420134,
                0.8365163037378079,
                -0.48296291314453416,
            ],
        }),
        "db3" => Ok(WaveletFilters {
            dec_lo: &[
                0.03522629188570953,
                -0.08544127388202666,
                -0.13501102001025458,
                0.45987750211849154,
                0.8068915093110925,
                0.33267055295008263,
            ],
            dec_hi: &[
                -0.33267055295008263,
                0.8068915093110925,
                -0.45987750211849154,
                -0.13501102001025458,
                0.08544127388202666,
                0.03522629188570953,
            ],
            rec_lo: &[
                0.33267055295008263,
                0.8068915093110925,
                0.45987750211849154,
                -0.13501102001025458,
                -0.08544127388202666,
                0.03522629188570953,
            ],
            rec_hi: &[
                0.03522629188570953,
                0.08544127388202666,
                -0.13501102001025458,
                -0.45987750211849154,
                0.8068915093110925,
                -0.33267055295008263,
            ],
        }),
        "db4" => Ok(WaveletFilters {
            dec_lo: &[
                -0.010597401785069032,
                0.0328830116668852,
                0.030841381835560764,
                -0.18703481171909309,
                -0.027983769416859854,
                0.6308807679298589,
                0.7148465705529157,
                0.2303778133088965,
            ],
            dec_hi: &[
                -0.2303778133088965,
                0.7148465705529157,
                -0.6308807679298589,
                -0.027983769416859854,
                0.18703481171909309,
                0.030841381835560764,
                -0.0328830116668852,
                -0.010597401785069032,
            ],
            rec_lo: &[
                0.2303778133088965,
                0.7148465705529157,
                0.6308807679298589,
                -0.027983769416859854,
                -0.18703481171909309,
                0.030841381835560764,
                0.0328830116668852,
                -0.010597401785069032,
            ],
            rec_hi: &[
                -0.010597401785069032,
                -0.0328830116668852,
                0.030841381835560764,
                0.18703481171909309,
                -0.027983769416859854,
                -0.6308807679298589,
                0.7148465705529157,
                -0.2303778133088965,
            ],
        }),
        "sym2" => Ok(WaveletFilters {
            dec_lo: &[
                -0.12940952255092145,
                0.22414386804185735,
                0.836516303737469,
                0.48296291314469025,
            ],
            dec_hi: &[
                -0.48296291314469025,
                0.836516303737469,
                -0.22414386804185735,
                -0.12940952255092145,
            ],
            rec_lo: &[
                0.48296291314469025,
                0.836516303737469,
                0.22414386804185735,
                -0.12940952255092145,
            ],
            rec_hi: &[
                -0.12940952255092145,
                -0.22414386804185735,
                0.836516303737469,
                -0.48296291314469025,
            ],
        }),
        "sym4" => Ok(WaveletFilters {
            dec_lo: &[
                -0.07576571478927333,
                -0.02963552764599851,
                0.49761866763201545,
                0.8037387518059161,
                0.29785779560527736,
                -0.09921954357684722,
                -0.012603967262037833,
                0.0322231006040427,
            ],
            dec_hi: &[
                -0.0322231006040427,
                -0.012603967262037833,
                0.09921954357684722,
                0.29785779560527736,
                -0.8037387518059161,
                0.49761866763201545,
                0.02963552764599851,
                -0.07576571478927333,
            ],
            rec_lo: &[
                0.0322231006040427,
                -0.012603967262037833,
                -0.09921954357684722,
                0.29785779560527736,
                0.8037387518059161,
                0.49761866763201545,
                -0.02963552764599851,
                -0.07576571478927333,
            ],
            rec_hi: &[
                -0.07576571478927333,
                0.02963552764599851,
                0.49761866763201545,
                -0.8037387518059161,
                0.29785779560527736,
                0.09921954357684722,
                -0.012603967262037833,
                -0.0322231006040427,
            ],
        }),
        "coif1" => Ok(WaveletFilters {
            dec_lo: &[
                -0.015655728135791993,
                -0.07273261951252645,
                0.3848648468648578,
                0.8525720202116004,
                0.3378976624574818,
                -0.07273261951252645,
            ],
            dec_hi: &[
                0.07273261951252645,
                0.3378976624574818,
                -0.8525720202116004,
                0.3848648468648578,
                0.07273261951252645,
                -0.015655728135791993,
            ],
            rec_lo: &[
                -0.07273261951252645,
                0.3378976624574818,
                0.8525720202116004,
                0.3848648468648578,
                -0.07273261951252645,
                -0.015655728135791993,
            ],
            rec_hi: &[
                -0.015655728135791993,
                0.07273261951252645,
                0.3848648468648578,
                -0.8525720202116004,
                0.3378976624574818,
                0.07273261951252645,
            ],
        }),
        other => candle_core::bail!("不支持的小波基名称：{other}"),
    }
}

pub fn dwt_coeff_len(n: usize, filt_len: usize, mode: WaveletMode) -> usize {
    match mode {
        WaveletMode::Periodization => n.div_ceil(2),
        WaveletMode::Zero
        | WaveletMode::Symmetric
        | WaveletMode::Reflect
        | WaveletMode::Periodic => (n + filt_len - 1) / 2,
    }
}

fn reflect_sym(idx: isize, n: usize) -> usize {
    let two_n = (2 * n) as isize;
    let r = idx.rem_euclid(two_n) as usize;
    if r < n { r } else { 2 * n - 1 - r }
}

fn reflect_non_repeat(idx: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = (2 * (n - 1)) as isize;
    let r = idx.rem_euclid(period) as usize;
    if r < n { r } else { 2 * (n - 1) - r }
}

fn sample_padded(row: &[f32], orig: isize, mode: WaveletMode) -> f32 {
    let n = row.len();
    match mode {
        WaveletMode::Zero => {
            if orig < 0 || orig >= n as isize {
                0.0
            } else {
                row[orig as usize]
            }
        }
        WaveletMode::Symmetric => row[reflect_sym(orig, n)],
        WaveletMode::Reflect => row[reflect_non_repeat(orig, n)],
        WaveletMode::Periodic => row[orig.rem_euclid(n as isize) as usize],
        WaveletMode::Periodization => {
            let n_even = if n % 2 == 1 { n + 1 } else { n };
            let wrapped = orig.rem_euclid(n_even as isize) as usize;
            row[wrapped.min(n - 1)]
        }
    }
}

fn afb1d_cpu(
    x: &[f32],
    batch: usize,
    channels: usize,
    n: usize,
    h0: &[f32],
    h1: &[f32],
    mode: WaveletMode,
) -> (Vec<f32>, Vec<f32>, usize) {
    let f_len = h0.len();
    let out_len = dwt_coeff_len(n, f_len, mode);
    let mut lo = vec![0.0_f32; batch * channels * out_len];
    let mut hi = vec![0.0_f32; batch * channels * out_len];
    if mode == WaveletMode::Periodization {
        let n_even = if n % 2 == 1 { n + 1 } else { n };
        let l2 = f_len / 2;
        for bc in 0..(batch * channels) {
            let src = &x[bc * n..(bc + 1) * n];
            let dlo = &mut lo[bc * out_len..(bc + 1) * out_len];
            let dhi = &mut hi[bc * out_len..(bc + 1) * out_len];
            let mut rolled = vec![0.0_f32; n_even];
            for i in 0..n_even {
                let src_i = (i + l2) % n_even;
                rolled[i] = src[src_i.min(n - 1)];
            }
            let total_steps = (n_even + f_len - 1) / 2;
            let mut tmp_lo = vec![0.0_f32; total_steps];
            let mut tmp_hi = vec![0.0_f32; total_steps];
            let pad = f_len - 1;
            for t in 0..total_steps {
                let mut sl = 0.0_f32;
                let mut sh = 0.0_f32;
                for k in 0..f_len {
                    let pos = (2 * t + k) as isize - pad as isize;
                    if pos >= 0 && pos < n_even as isize {
                        let v = rolled[pos as usize];
                        sl += v * h0[k];
                        sh += v * h1[k];
                    }
                }
                tmp_lo[t] = sl;
                tmp_hi[t] = sh;
            }
            let n2 = n_even / 2;
            for t in 0..l2.min(n2) {
                if n2 + t < total_steps {
                    tmp_lo[t] += tmp_lo[n2 + t];
                    tmp_hi[t] += tmp_hi[n2 + t];
                }
            }
            dlo.copy_from_slice(&tmp_lo[..out_len]);
            dhi.copy_from_slice(&tmp_hi[..out_len]);
        }
        return (lo, hi, out_len);
    }

    let p = 2 * (out_len - 1) + f_len - n;
    let pad_left = p / 2;
    for bc in 0..(batch * channels) {
        let src = &x[bc * n..(bc + 1) * n];
        let dlo = &mut lo[bc * out_len..(bc + 1) * out_len];
        let dhi = &mut hi[bc * out_len..(bc + 1) * out_len];
        for t in 0..out_len {
            let mut sl = 0.0_f32;
            let mut sh = 0.0_f32;
            for k in 0..f_len {
                let orig = (2 * t + k) as isize - pad_left as isize;
                let v = sample_padded(src, orig, mode);
                sl += v * h0[k];
                sh += v * h1[k];
            }
            dlo[t] = sl;
            dhi[t] = sh;
        }
    }
    (lo, hi, out_len)
}

fn sfb1d_cpu(
    lo: &[f32],
    hi: &[f32],
    batch: usize,
    channels: usize,
    m: usize,
    g0: &[f32],
    g1: &[f32],
    mode: WaveletMode,
) -> (Vec<f32>, usize) {
    let f_len = g0.len();
    if mode == WaveletMode::Periodization {
        let n = 2 * m;
        let full_len = 2 * (m - 1) + f_len;
        let mut out = vec![0.0_f32; batch * channels * n];
        let shift = 1isize - (f_len / 2) as isize;
        for bc in 0..(batch * channels) {
            let slo = &lo[bc * m..(bc + 1) * m];
            let shi = &hi[bc * m..(bc + 1) * m];
            let mut y = vec![0.0_f32; full_len];
            for t in 0..m {
                for k in 0..f_len {
                    y[2 * t + k] += slo[t] * g0[k] + shi[t] * g1[k];
                }
            }
            for i in 0..f_len.saturating_sub(2) {
                if n + i < full_len {
                    y[i] += y[n + i];
                }
            }
            let dst = &mut out[bc * n..(bc + 1) * n];
            for i in 0..n {
                let src_i = (i as isize - shift).rem_euclid(n as isize) as usize;
                dst[i] = y[src_i];
            }
        }
        return (out, n);
    }

    let pad = f_len - 2;
    let out_len = 2 * m - f_len + 2;
    let mut out = vec![0.0_f32; batch * channels * out_len];
    for bc in 0..(batch * channels) {
        let slo = &lo[bc * m..(bc + 1) * m];
        let shi = &hi[bc * m..(bc + 1) * m];
        let dst = &mut out[bc * out_len..(bc + 1) * out_len];
        for t in 0..m {
            for k in 0..f_len {
                let pos = (2 * t + k) as isize - pad as isize;
                if pos >= 0 && pos < out_len as isize {
                    dst[pos as usize] += slo[t] * g0[k] + shi[t] * g1[k];
                }
            }
        }
    }
    (out, out_len)
}

struct Afb1dOp {
    h0: Vec<f32>,
    h1: Vec<f32>,
    mode: WaveletMode,
}

impl CustomOp1 for Afb1dOp {
    fn name(&self) -> &'static str {
        "afb1d"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        let (batch, channels, n) = layout.shape().dims3()?;
        if !layout.is_contiguous() {
            candle_core::bail!("afb1d 需要连续输入");
        }
        let x = &storage.as_slice::<f32>()?
            [layout.start_offset()..layout.start_offset() + batch * channels * n];
        let (lo, hi, out_len) = afb1d_cpu(x, batch, channels, n, &self.h0, &self.h1, self.mode);
        let mut packed = Vec::with_capacity(batch * channels * 2 * out_len);
        for bc in 0..(batch * channels) {
            packed.extend_from_slice(&lo[bc * out_len..(bc + 1) * out_len]);
            packed.extend_from_slice(&hi[bc * out_len..(bc + 1) * out_len]);
        }
        Ok((
            CpuStorage::F32(packed),
            Shape::from_dims(&[batch, channels, 2, out_len]),
        ))
    }

    fn bwd(&self, arg: &Tensor, _res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
        let (batch, channels, in_len) = arg.dims3()?;
        let (gb, gc, two, out_len) = grad_res.dims4()?;
        if (gb, gc, two) != (batch, channels, 2) {
            candle_core::bail!("afb1d bwd 梯度形状不符：{:?}", grad_res.dims());
        }
        let g = grad_res
            .detach()
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut dlo = Vec::with_capacity(batch * channels * out_len);
        let mut dhi = Vec::with_capacity(batch * channels * out_len);
        for bc in 0..(batch * channels) {
            let base = bc * 2 * out_len;
            dlo.extend_from_slice(&g[base..base + out_len]);
            dhi.extend_from_slice(&g[base + out_len..base + 2 * out_len]);
        }
        let (dx_full, dx_len) = sfb1d_cpu(
            &dlo, &dhi, batch, channels, out_len, &self.h0, &self.h1, self.mode,
        );
        if dx_len < in_len {
            candle_core::bail!("afb1d bwd 重建长度 {dx_len} 小于输入长度 {in_len}");
        }
        let dx = if dx_len == in_len {
            dx_full
        } else {
            let mut cropped = Vec::with_capacity(batch * channels * in_len);
            for bc in 0..(batch * channels) {
                cropped.extend_from_slice(&dx_full[bc * dx_len..bc * dx_len + in_len]);
            }
            cropped
        };
        Ok(Some(Tensor::from_vec(
            dx,
            (batch, channels, in_len),
            arg.device(),
        )?))
    }
}

struct Sfb1dOp {
    g0: Vec<f32>,
    g1: Vec<f32>,
    mode: WaveletMode,
}

impl CustomOp2 for Sfb1dOp {
    fn name(&self) -> &'static str {
        "sfb1d"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (batch, channels, m) = l1.shape().dims3()?;
        if l1.dims() != l2.dims() || !l1.is_contiguous() || !l2.is_contiguous() {
            candle_core::bail!("sfb1d 需要同形连续输入：{:?} vs {:?}", l1.dims(), l2.dims());
        }
        let n = batch * channels * m;
        let lo = &s1.as_slice::<f32>()?[l1.start_offset()..l1.start_offset() + n];
        let hi = &s2.as_slice::<f32>()?[l2.start_offset()..l2.start_offset() + n];
        let (y, out_len) = sfb1d_cpu(lo, hi, batch, channels, m, &self.g0, &self.g1, self.mode);
        Ok((
            CpuStorage::F32(y),
            Shape::from_dims(&[batch, channels, out_len]),
        ))
    }

    fn bwd(
        &self,
        arg1: &Tensor,
        _arg2: &Tensor,
        _res: &Tensor,
        grad_res: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let (batch, channels, dy_len) = grad_res.dims3()?;
        let dy = grad_res
            .detach()
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let (dlo, dhi, out_len) =
            afb1d_cpu(&dy, batch, channels, dy_len, &self.g0, &self.g1, self.mode);
        let target_m = arg1.dim(2)?;
        if out_len != target_m {
            candle_core::bail!("sfb1d bwd 长度不符：期望 {target_m}，实际 {out_len}");
        }
        Ok((
            Some(Tensor::from_vec(
                dlo,
                (batch, channels, out_len),
                arg1.device(),
            )?),
            Some(Tensor::from_vec(
                dhi,
                (batch, channels, out_len),
                arg1.device(),
            )?),
        ))
    }
}

#[derive(Clone, Debug)]
pub struct Dwt1dForward {
    pub h0: Vec<f32>,
    pub h1: Vec<f32>,
    pub levels: usize,
    pub mode: WaveletMode,
}

impl Dwt1dForward {
    pub fn from_name(name: &str, levels: usize, mode: WaveletMode) -> Result<Self> {
        let f = wavelet_filters(name)?;
        let h0: Vec<f32> = f.dec_lo.iter().rev().map(|&v| v as f32).collect();
        let h1: Vec<f32> = f.dec_hi.iter().rev().map(|&v| v as f32).collect();
        Ok(Self {
            h0,
            h1,
            levels,
            mode,
        })
    }

    pub fn from_buffers(
        h0: Vec<f32>,
        h1: Vec<f32>,
        levels: usize,
        mode: WaveletMode,
    ) -> Result<Self> {
        if h0.is_empty() || h0.len() != h1.len() {
            candle_core::bail!("Dwt1dForward 滤波器长度无效");
        }
        Ok(Self {
            h0,
            h1,
            levels,
            mode,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<(Tensor, Vec<Tensor>)> {
        let mut x0 = x.contiguous()?;
        let mut highs = Vec::with_capacity(self.levels);
        for _ in 0..self.levels {
            let op = Afb1dOp {
                h0: self.h0.clone(),
                h1: self.h1.clone(),
                mode: self.mode,
            };
            let packed = x0.apply_op1(op)?;
            x0 = packed.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?;
            let x1 = packed.narrow(2, 1, 1)?.squeeze(2)?.contiguous()?;
            highs.push(x1);
        }
        Ok((x0, highs))
    }
}

#[derive(Clone, Debug)]
pub struct Dwt1dInverse {
    pub g0: Vec<f32>,
    pub g1: Vec<f32>,
    pub mode: WaveletMode,
}

impl Dwt1dInverse {
    pub fn from_name(name: &str, mode: WaveletMode) -> Result<Self> {
        let f = wavelet_filters(name)?;
        let g0: Vec<f32> = f.rec_lo.iter().map(|&v| v as f32).collect();
        let g1: Vec<f32> = f.rec_hi.iter().map(|&v| v as f32).collect();
        Ok(Self { g0, g1, mode })
    }

    pub fn from_buffers(g0: Vec<f32>, g1: Vec<f32>, mode: WaveletMode) -> Result<Self> {
        if g0.is_empty() || g0.len() != g1.len() {
            candle_core::bail!("Dwt1dInverse 滤波器长度无效");
        }
        Ok(Self { g0, g1, mode })
    }

    pub fn forward(&self, yl: &Tensor, highs: &[Tensor]) -> Result<Tensor> {
        let mut x0 = yl.contiguous()?;
        for x1 in highs.iter().rev() {
            let x1_c = x1.contiguous()?;
            let l0 = x0.dim(2)?;
            let l1 = x1_c.dim(2)?;
            if l0 > l1 {
                x0 = x0.narrow(2, 0, l0 - 1)?.contiguous()?;
            }
            let op = Sfb1dOp {
                g0: self.g0.clone(),
                g1: self.g1.clone(),
                mode: self.mode,
            };
            x0 = x0.apply_op2(&x1_c, op)?;
        }
        Ok(x0)
    }
}
