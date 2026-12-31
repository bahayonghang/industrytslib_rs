//! CPU `f32` 卷积与分类基础算子（含膨胀一维卷积、权重归一化、`Chomp1d`、`TemporalBlock`、池化与交叉熵）。
//!
//! 规避 Candle 0.11.1 内置 `Conv1D` 权重反向传播缺陷：`conv1d_f32` 采用显式零填充与逐抽头
//! `linear_forward` 累加实现，保证输入、卷积核与偏置梯度精确可微。

use candle_core::{DType, Device, Result, Tensor};

use crate::recurrent::{apply_dropout, check_finite, linear_forward};

/// 显式零填充 + 膨胀一维卷积：`x [B, C_in, L]`，`weight [C_out, C_in, K]`，可选 `bias [C_out]`。
pub fn conv1d_f32(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    padding: usize,
    dilation: usize,
) -> Result<Tensor> {
    let (batch, c_in, length) = x.dims3()?;
    let (c_out, w_in, kernel) = weight.dims3()?;
    if batch == 0 || length == 0 || c_in == 0 || c_out == 0 || kernel == 0 || dilation == 0 {
        candle_core::bail!(
            "conv1d_f32 维度或膨胀系数须为正：x={:?}, weight={:?}, dilation={dilation}",
            x.dims(),
            weight.dims()
        );
    }
    if c_in != w_in {
        candle_core::bail!("conv1d_f32 输入通道不符：期望 {w_in}，实际 {c_in}");
    }
    let eff_kernel = (kernel - 1) * dilation + 1;
    let padded_len = length + 2 * padding;
    if padded_len < eff_kernel {
        candle_core::bail!("conv1d_f32 填充后长度 {padded_len} 小于有效核宽 {eff_kernel}");
    }
    if let Some(b) = bias {
        let b_dim = b.dims1()?;
        if b_dim != c_out {
            candle_core::bail!("conv1d_f32 偏置宽度不符：期望 {c_out}，实际 {b_dim}");
        }
    }
    let out_len = padded_len - eff_kernel + 1;
    let padded = if padding > 0 {
        let pad = Tensor::zeros((batch, c_in, padding), DType::F32, x.device())?;
        Tensor::cat(&[&pad, x, &pad], 2)?
    } else {
        x.clone()
    };

    let mut acc: Option<Tensor> = None;
    for k in 0..kernel {
        let offset = k * dilation;
        let slice_k = padded.narrow(2, offset, out_len)?.transpose(1, 2)?;
        let w_k = weight.narrow(2, k, 1)?.reshape((c_out, c_in))?;
        let term = linear_forward(&slice_k, &w_k, None, true)?;
        acc = Some(match acc {
            None => term,
            Some(prev) => prev.add(&term)?,
        });
    }
    let mut out = acc.expect("kernel >= 1").transpose(1, 2)?;
    if let Some(b) = bias {
        out = out.broadcast_add(&b.reshape((1, c_out, 1))?)?;
    }
    Ok(out)
}

/// 权重归一化合成：`g [C_out, 1, 1]`（`original0`）与 `v [C_out, C_in, K]`（`original1`）。
pub fn weight_norm_weight(g: &Tensor, v: &Tensor) -> Result<Tensor> {
    let (g_out, g1, g2) = g.dims3()?;
    let (v_out, _, _) = v.dims3()?;
    if g_out != v_out || g1 != 1 || g2 != 1 {
        candle_core::bail!("weight_norm 形状不符：g={:?}, v={:?}", g.dims(), v.dims());
    }
    let norm = v.sqr()?.sum_keepdim(1)?.sum_keepdim(2)?.sqrt()?;
    let scale = g.div(&norm)?;
    v.broadcast_mul(&scale)
}

/// 因果卷积右侧裁剪：`[B, C, L] -> [B, C, L - chomp_size]`。
pub fn chomp1d(x: &Tensor, chomp_size: usize) -> Result<Tensor> {
    if chomp_size == 0 {
        return Ok(x.clone());
    }
    let (_, _, length) = x.dims3()?;
    if length <= chomp_size {
        candle_core::bail!("chomp1d 序列长度 {length} 须大于裁剪长度 {chomp_size}");
    }
    x.narrow(2, 0, length - chomp_size)?.contiguous()
}

/// 全局一维自适应平均池化 `AdaptiveAvgPool1d(1)`：`[B, C, L] -> [B, C, 1]`。
pub fn adaptive_avg_pool1d_1(x: &Tensor) -> Result<Tensor> {
    let (_, _, length) = x.dims3()?;
    if length == 0 {
        candle_core::bail!("adaptive_avg_pool1d_1 序列长度须为正");
    }
    x.mean_keepdim(2)
}

/// 将二维布尔 dropout 掩码转为同形 CPU `f32`（`1.0` 保留，`0.0` 丢弃）。
pub fn mask_from_bool_2d(mask: &[Vec<bool>]) -> Result<Tensor> {
    let b = mask.len();
    if b == 0 {
        candle_core::bail!("二维 dropout 掩码批次不能为空");
    }
    let c = mask[0].len();
    if c == 0 {
        candle_core::bail!("二维 dropout 掩码通道数不能为空");
    }
    let mut flat = Vec::with_capacity(b * c);
    for row in mask {
        if row.len() != c {
            candle_core::bail!("二维 dropout 掩码宽度不一致");
        }
        for &keep in row {
            flat.push(if keep { 1.0_f32 } else { 0.0_f32 });
        }
    }
    Tensor::from_vec(flat, (b, c), &Device::Cpu)
}

/// 数值稳定的末维 softmax（输入 `[B, C]`）。
pub fn softmax_last_dim(logits: &Tensor) -> Result<Tensor> {
    let (_b, _c) = logits.dims2()?;
    let max = logits.max_keepdim(1)?.detach();
    let exp = logits.broadcast_sub(&max)?.exp()?;
    let sum = exp.sum_keepdim(1)?;
    exp.broadcast_div(&sum)
}

/// 数值稳定的交叉熵均值损失（`logits [B, C]`，`targets [B]`，严格禁止广播）。
pub fn cross_entropy_mean(logits: &Tensor, targets: &[usize]) -> Result<Tensor> {
    let (batch, classes) = logits.dims2()?;
    if batch == 0 || classes == 0 {
        candle_core::bail!("cross_entropy_mean 维度须为正");
    }
    if targets.len() != batch {
        candle_core::bail!(
            "cross_entropy_mean 标签长度不符：期望 {batch}，实际 {}",
            targets.len()
        );
    }
    let mut one_hot = vec![0.0_f32; batch * classes];
    for (row, &cls) in targets.iter().enumerate() {
        if cls >= classes {
            candle_core::bail!("cross_entropy_mean 标签越界：{cls} >= {classes}");
        }
        one_hot[row * classes + cls] = 1.0;
    }
    let target_tensor = Tensor::from_vec(one_hot, (batch, classes), logits.device())?;
    let max = logits.max_keepdim(1)?.detach();
    let shifted = logits.broadcast_sub(&max)?;
    let lse = shifted.exp()?.sum_keepdim(1)?.log()?;
    let log_probs = shifted.broadcast_sub(&lse)?;
    log_probs
        .mul(&target_tensor)?
        .sum_all()?
        .affine(-1.0 / batch as f64, 0.0)
}

/// 因果膨胀残差卷积块（匹配 `industrytslib.models.time_series.layers.tcn_blocks.TemporalBlock`）。
#[derive(Clone)]
pub struct TemporalBlock {
    pub conv1_g: Tensor,
    pub conv1_v: Tensor,
    pub conv1_bias: Tensor,
    pub conv2_g: Tensor,
    pub conv2_v: Tensor,
    pub conv2_bias: Tensor,
    pub downsample: Option<(Tensor, Tensor)>,
    pub padding: usize,
    pub dilation: usize,
    pub dropout: f32,
}

impl TemporalBlock {
    pub fn conv1_weight(&self) -> &Tensor {
        &self.conv1_v
    }

    pub fn has_downsample(&self) -> bool {
        self.downsample.is_some()
    }

    pub fn forward(
        &self,
        x: &Tensor,
        train: bool,
        mask1: Option<&Tensor>,
        mask2: Option<&Tensor>,
    ) -> Result<Tensor> {
        let w1 = weight_norm_weight(&self.conv1_g, &self.conv1_v)?;
        check_finite(&w1, "temporal_block.conv1.weight")?;
        let h = conv1d_f32(x, &w1, Some(&self.conv1_bias), self.padding, self.dilation)?;
        let h = chomp1d(&h, self.padding)?.relu()?;
        let h = if train && self.dropout > 0.0 {
            let m = mask1.ok_or_else(|| {
                candle_core::Error::Msg("缺少 TemporalBlock dropout1 掩码".into())
            })?;
            apply_dropout(&h, m, self.dropout)?
        } else {
            h
        };

        let w2 = weight_norm_weight(&self.conv2_g, &self.conv2_v)?;
        check_finite(&w2, "temporal_block.conv2.weight")?;
        let h = conv1d_f32(&h, &w2, Some(&self.conv2_bias), self.padding, self.dilation)?;
        let h = chomp1d(&h, self.padding)?.relu()?;
        let h = if train && self.dropout > 0.0 {
            let m = mask2.ok_or_else(|| {
                candle_core::Error::Msg("缺少 TemporalBlock dropout2 掩码".into())
            })?;
            apply_dropout(&h, m, self.dropout)?
        } else {
            h
        };

        let res = match &self.downsample {
            Some((dw, db)) => conv1d_f32(x, dw, Some(db), 0, 1)?,
            None => x.clone(),
        };
        h.add(&res)?.relu()
    }
}
