//! 归一化、L2 归一化、稳定激活与全局池化算子（匹配 PyTorch CPU `f32` 语义）。

use candle_core::{CpuStorage, CustomOp1, D, Layout, Result, Shape, Tensor};

pub fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// 匹配 `WaFiNetV2._make_norm` 的分组计算规则。
pub fn wafinet_v2_groups(norm_type: &str, num_channels: usize) -> Result<usize> {
    if num_channels == 0 {
        candle_core::bail!("num_channels 必须为正");
    }
    match norm_type {
        "layer" => Ok(1),
        "group" => {
            let candidate = num_channels.min(8);
            if num_channels % candidate == 0 {
                Ok(candidate)
            } else {
                Ok(gcd(8, num_channels).max(1))
            }
        }
        other => candle_core::bail!("wafinet_v2_groups 不支持 norm_type={other:?}"),
    }
}

#[derive(Clone, Debug)]
pub struct LayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub eps: f64,
}

impl LayerNorm {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mean = x.mean_keepdim(D::Minus1)?;
        let diff = x.broadcast_sub(&mean)?;
        let var = diff.sqr()?.mean_keepdim(D::Minus1)?;
        let denom = var.affine(1.0, self.eps)?.sqrt()?;
        let norm = diff.broadcast_div(&denom)?;
        norm.broadcast_mul(&self.weight)?.broadcast_add(&self.bias)
    }
}

#[derive(Clone, Debug)]
pub struct GroupNorm {
    pub num_groups: usize,
    pub num_channels: usize,
    pub weight: Tensor,
    pub bias: Tensor,
    pub eps: f64,
}

impl GroupNorm {
    /// 输入 `[B, C, L]`，匹配 `torch.nn.GroupNorm(num_groups, num_channels, eps=1e-5)`。
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, channels, length) = x.dims3()?;
        if self.num_groups == 0
            || self.num_channels == 0
            || self.num_channels % self.num_groups != 0
        {
            candle_core::bail!(
                "GroupNorm 参数非法：groups={}, channels={}",
                self.num_groups,
                self.num_channels
            );
        }
        if channels != self.num_channels {
            candle_core::bail!(
                "GroupNorm 通道数不符：期望 {}，实际 {channels}",
                self.num_channels
            );
        }
        let c_per_g = channels / self.num_groups;
        let group_elems = c_per_g
            .checked_mul(length)
            .ok_or_else(|| candle_core::Error::Msg("GroupNorm 元素数溢出".into()))?;
        if group_elems == 0 {
            candle_core::bail!("GroupNorm 组内元素数必须为正");
        }
        let grouped = x
            .contiguous()?
            .reshape((batch, self.num_groups, group_elems))?;
        let mean = grouped.mean_keepdim(2)?;
        let diff = grouped.broadcast_sub(&mean)?;
        let var = diff.sqr()?.mean_keepdim(2)?;
        let denom = var.affine(1.0, self.eps)?.sqrt()?;
        let norm = diff
            .broadcast_div(&denom)?
            .reshape((batch, channels, length))?;
        let w = self.weight.reshape((1, channels, 1))?;
        let b = self.bias.reshape((1, channels, 1))?;
        norm.broadcast_mul(&w)?.broadcast_add(&b)
    }
}

/// 匹配 `F.normalize(x, p=2, dim=-1, eps=eps)`（默认 `eps = 1e-12`）。
pub fn l2_normalize_last_dim(x: &Tensor, eps: f64) -> Result<Tensor> {
    let eps_t = Tensor::new(eps as f32, x.device())?;
    let norm = x
        .sqr()?
        .sum_keepdim(D::Minus1)?
        .sqrt()?
        .broadcast_maximum(&eps_t)?;
    x.broadcast_div(&norm)
}

/// 数值稳定的末维 softmax（前反向精确可微）。
pub fn softmax_last_dim(x: &Tensor) -> Result<Tensor> {
    let max_val = x.max_keepdim(D::Minus1)?.detach();
    let exp = x.broadcast_sub(&max_val)?.exp()?;
    let sum = exp.sum_keepdim(D::Minus1)?;
    exp.broadcast_div(&sum)
}

/// 数值稳定的 `sigmoid(x)`（避免大负值 `exp(-x)` 溢出为 `inf`）。
pub fn sigmoid_f32(x: &Tensor) -> Result<Tensor> {
    let zeros = x.zeros_like()?;
    let non_neg = x.ge(&zeros)?.detach();
    let neg_abs = x.abs()?.neg()?;
    let exp_neg_abs = neg_abs.exp()?;
    let denom = exp_neg_abs.affine(1.0, 1.0)?;
    let pos_branch = denom.recip()?;
    let neg_branch = exp_neg_abs.div(&denom)?;
    non_neg.where_cond(&pos_branch, &neg_branch)
}

/// 匹配 `F.softplus(x, beta=1.0, threshold=20.0)`（超过阈值走线性恒等分支，前反向不溢出）。
pub fn softplus_f32(x: &Tensor) -> Result<Tensor> {
    let threshold = Tensor::new(20.0_f32, x.device())?.broadcast_as(x.dims())?;
    let zeros = x.zeros_like()?;
    let gt = x.gt(&threshold)?.detach();
    let safe_x = gt.where_cond(&zeros, x)?;
    let sp = safe_x.exp()?.affine(1.0, 1.0)?.log()?;
    gt.where_cond(x, &sp)
}

/// 匹配 `nn.AdaptiveAvgPool1d(1)`：`[B, C, L] -> [B, C, 1]`。
pub fn adaptive_avg_pool1d_1(x: &Tensor) -> Result<Tensor> {
    let (_, _, length) = x.dims3()?;
    if length == 0 {
        candle_core::bail!("adaptive_avg_pool1d_1 序列长度必须为正");
    }
    x.mean_keepdim(2)
}

struct AdaptiveMaxPool1dOp;

impl CustomOp1 for AdaptiveMaxPool1dOp {
    fn name(&self) -> &'static str {
        "adaptive_max_pool1d_1"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        let (batch, channels, length) = layout.shape().dims3()?;
        if length == 0 || !layout.is_contiguous() {
            candle_core::bail!("adaptive_max_pool1d_1 需要非空连续 [B, C, L] 输入");
        }
        let slice = &storage.as_slice::<f32>()?
            [layout.start_offset()..layout.start_offset() + batch * channels * length];
        let mut out = Vec::with_capacity(batch * channels);
        for bc in 0..(batch * channels) {
            let row = &slice[bc * length..(bc + 1) * length];
            let mut best = row[0];
            for &v in &row[1..] {
                if v > best {
                    best = v;
                }
            }
            out.push(best);
        }
        Ok((
            CpuStorage::F32(out),
            Shape::from_dims(&[batch, channels, 1]),
        ))
    }

    fn bwd(&self, arg: &Tensor, _res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
        let (batch, channels, length) = arg.dims3()?;
        let data = arg.detach().contiguous()?.flatten_all()?.to_vec1::<f32>()?;
        let grad = grad_res
            .detach()
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut dx = vec![0.0_f32; batch * channels * length];
        for bc in 0..(batch * channels) {
            let row = &data[bc * length..(bc + 1) * length];
            let mut best_idx = 0usize;
            let mut best_val = row[0];
            for (t, &v) in row.iter().enumerate().skip(1) {
                if v > best_val {
                    best_val = v;
                    best_idx = t;
                }
            }
            dx[bc * length + best_idx] = grad[bc];
        }
        Ok(Some(Tensor::from_vec(
            dx,
            (batch, channels, length),
            arg.device(),
        )?))
    }
}

/// 匹配 `nn.AdaptiveMaxPool1d(1)`：`[B, C, L] -> [B, C, 1]`（带精确 argmax 反传）。
pub fn adaptive_max_pool1d_1(x: &Tensor) -> Result<Tensor> {
    let (_, _, length) = x.dims3()?;
    if length == 0 {
        candle_core::bail!("adaptive_max_pool1d_1 序列长度必须为正");
    }
    x.contiguous()?.apply_op1(AdaptiveMaxPool1dOp)
}
