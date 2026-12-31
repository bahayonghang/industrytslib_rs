//! 注意力骨干共用 CPU f32 基础算子（含环形卷积、正弦位置编码、因果掩码注意力、批归一化、分块嵌入与显式 dropout 回放）。

use std::collections::BTreeMap;

use candle_core::{CpuStorage, D, DType, Device, Result, Storage, Tensor};

#[derive(Debug, Clone)]
pub struct DropoutMask {
    pub module: String,
    pub shape: Vec<usize>,
    pub bits: String,
}

#[derive(Debug, Clone, Default)]
pub struct DropoutReplay {
    masks: Vec<DropoutMask>,
    cursor: usize,
}

impl DropoutReplay {
    pub fn new(masks: Vec<DropoutMask>) -> Self {
        Self { masks, cursor: 0 }
    }

    pub fn is_exhausted(&self) -> bool {
        self.cursor == self.masks.len()
    }

    pub fn remaining(&self) -> usize {
        self.masks.len().saturating_sub(self.cursor)
    }

    pub fn next_mask(&mut self, module: &str, shape: &[usize]) -> Result<DropoutMask> {
        let Some(mask) = self.masks.get(self.cursor) else {
            candle_core::bail!("dropout_masks 耗尽：{module} shape={shape:?}")
        };
        if mask.module != module || mask.shape != shape {
            candle_core::bail!(
                "dropout_masks 不匹配：期望 ({module}, {shape:?})，实际 ({}, {:?})",
                mask.module,
                mask.shape
            )
        }
        self.cursor += 1;
        Ok(mask.clone())
    }
}

#[derive(Debug, Default)]
pub struct Capture {
    pub layers: BTreeMap<String, Tensor>,
    pub layer_probes: BTreeMap<String, candle_core::Var>,
    pub attention_probabilities: BTreeMap<String, Tensor>,
    pub patches: Option<Tensor>,
    pub normalized: Option<Tensor>,
    pub tokens: Option<Tensor>,
    pub projected: Option<Tensor>,
    pub full_decoder: Option<Tensor>,
}

impl Capture {
    /// 通过零值叶节点 `Var` 保留中间张量梯度，解决 Candle `backward()` 释放中间节点梯度的问题。
    pub fn record_layer(&mut self, name: impl Into<String>, tensor: &Tensor) -> Result<Tensor> {
        let key = name.into();
        let probe = candle_core::Var::zeros(tensor.dims(), DType::F32, tensor.device())?;
        let out = tensor.add(probe.as_tensor())?;
        self.layers.insert(key.clone(), out.clone());
        self.layer_probes.insert(key, probe);
        Ok(out)
    }
}

pub struct ForwardOptions<'a> {
    pub train: bool,
    pub replay: Option<&'a mut DropoutReplay>,
    pub capture: Option<&'a mut Capture>,
    pub zero_padding_control: bool,
}

impl<'a> ForwardOptions<'a> {
    pub fn eval() -> Self {
        Self {
            train: false,
            replay: None,
            capture: None,
            zero_padding_control: false,
        }
    }

    pub fn eval_with_capture(capture: &'a mut Capture) -> Self {
        Self {
            train: false,
            replay: None,
            capture: Some(capture),
            zero_padding_control: false,
        }
    }
}

pub fn check_finite(tensor: &Tensor, field: &str) -> Result<()> {
    let contiguous = tensor.contiguous()?;
    let (storage, layout) = contiguous.storage_and_layout();
    let Storage::Cpu(CpuStorage::F32(values)) = &*storage else {
        candle_core::bail!("{field} 仅支持 CPU float32")
    };
    let start = layout.start_offset();
    if !values[start..start + tensor.elem_count()]
        .iter()
        .all(|x| x.is_finite())
    {
        candle_core::bail!("{field} 包含非有限值")
    }
    Ok(())
}

pub fn to_flat_f32(tensor: &Tensor) -> Result<Vec<f32>> {
    let (storage, layout) = tensor.storage_and_layout();
    let Storage::Cpu(CpuStorage::F32(values)) = &*storage else {
        candle_core::bail!("仅支持 CPU float32 张量")
    };
    Ok(match layout.contiguous_offsets() {
        Some((start, end)) => values[start..end].to_vec(),
        None => tensor.strided_index().map(|i| values[i]).collect(),
    })
}

/// 按 PyTorch `PositionalEmbedding` 公式在 float32 中生成 `[1, max_len, d_model]` 正弦位置表。
pub fn sinusoidal_pe(max_len: usize, d_model: usize) -> Result<Tensor> {
    if max_len == 0 || d_model == 0 {
        candle_core::bail!("位置编码维度须为正")
    }
    let scale = -((10000.0f64.ln() as f32) / d_model as f32);
    let div_count = d_model.div_ceil(2);
    let mut div_term = Vec::with_capacity(div_count);
    for idx in 0..div_count {
        div_term.push((((idx * 2) as f32) * scale).exp());
    }
    let mut data = vec![0.0f32; max_len * d_model];
    for pos in 0..max_len {
        let p = pos as f32;
        let row = &mut data[pos * d_model..(pos + 1) * d_model];
        for (idx, &div) in div_term.iter().enumerate() {
            let angle = p * div;
            let even = idx * 2;
            row[even] = angle.sin();
            if even + 1 < d_model {
                row[even + 1] = angle.cos();
            }
        }
    }
    Tensor::from_vec(data, (1, max_len, d_model), &Device::Cpu)
}

/// 支持 2D/3D/4D 输入的末维线性投影，保持完整自动微分图。
pub fn linear_nd(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let dims = x.dims();
    if dims.is_empty() {
        candle_core::bail!("线性层不接受标量")
    }
    let (out_dim, in_dim) = weight.dims2()?;
    let last = dims[dims.len() - 1];
    if last != in_dim {
        candle_core::bail!("线性层输入宽度不符：期望 {in_dim}，实际 {last}")
    }
    let leading: usize = dims[..dims.len() - 1].iter().product();
    let flat = x.contiguous()?.reshape((leading, in_dim))?;
    let mut out = flat.matmul(&weight.t()?)?;
    if let Some(b) = bias {
        out = out.broadcast_add(b)?;
    }
    let mut out_dims = dims[..dims.len() - 1].to_vec();
    out_dims.push(out_dim);
    out.reshape(out_dims)
}

/// 核宽 3、padding=1、circular 模式的无偏置一维卷积（匹配 `TokenEmbedding.tokenConv`）。
/// 使用显式 3 抽头 `linear_nd` 累加，规避 Candle 0.11.1 `Conv1D` 反向传播对权重梯度的计算缺陷。
pub fn circular_conv1d(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let (_, c_in, length) = x.dims3()?;
    let (c_out, w_in, kernel) = weight.dims3()?;
    if length == 0 || kernel != 3 || c_in != w_in {
        candle_core::bail!(
            "circular_conv1d 维度不符：x={:?}, weight={:?}",
            x.dims(),
            weight.dims()
        )
    }
    let last = x.narrow(2, length - 1, 1)?;
    let first = x.narrow(2, 0, 1)?;
    let padded = Tensor::cat(&[&last, x, &first], 2)?;
    let mut acc: Option<Tensor> = None;
    for k in 0..3 {
        let slice_k = padded.narrow(2, k, length)?.transpose(1, 2)?;
        let w_k = weight.narrow(2, k, 1)?.reshape((c_out, c_in))?;
        let term = linear_nd(&slice_k, &w_k, None)?;
        acc = Some(match acc {
            None => term,
            Some(prev) => prev.add(&term)?,
        });
    }
    acc.expect("3 kernel taps").transpose(1, 2)
}

/// 核宽 1 的一维卷积（等价于在通道维执行线性变换）。
pub fn conv1d_k1(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let (c_out, c_in, kernel) = weight.dims3()?;
    if kernel != 1 {
        candle_core::bail!("conv1d_k1 仅支持核宽 1，实际 {kernel}")
    }
    let w2 = weight.reshape((c_out, c_in))?;
    linear_nd(&x.transpose(1, 2)?, &w2, bias)?.transpose(1, 2)
}

pub fn triangular_causal_mask(batch: usize, len: usize) -> Result<Vec<Vec<Vec<Vec<bool>>>>> {
    if batch == 0 || len == 0 {
        candle_core::bail!("因果掩码维度须为正")
    }
    let row = (0..len)
        .map(|i| (0..len).map(|j| j > i).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    Ok(vec![vec![row]; batch])
}

fn causal_mask_u8(batch: usize, heads: usize, len: usize) -> Result<Tensor> {
    let mut data = vec![0u8; len * len];
    for i in 0..len {
        for j in (i + 1)..len {
            data[i * len + j] = 1;
        }
    }
    Tensor::from_vec(data, (1, 1, len, len), &Device::Cpu)?.broadcast_as((batch, heads, len, len))
}

/// 沿指定维度执行数值稳定且可微的 softmax；对 `-inf` 掩码位置输出精确 0 且反向传播无 NaN。
pub fn softmax_dim(x: &Tensor, dim: usize) -> Result<Tensor> {
    let rank = x.rank();
    if dim >= rank {
        candle_core::bail!("softmax_dim 越界：dim={dim}, rank={rank}")
    }
    let flat = to_flat_f32(&x.contiguous()?)?;
    let has_neg_inf = flat.contains(&f32::NEG_INFINITY);
    if has_neg_inf {
        let mask_data: Vec<u8> = flat
            .iter()
            .map(|v| u8::from(*v == f32::NEG_INFINITY))
            .collect();
        let mask = Tensor::from_vec(mask_data, x.dims(), x.device())?;
        return softmax_dim_masked(x, dim, &mask);
    }
    let max_val = x.max_keepdim(dim)?.detach();
    let exp = x.broadcast_sub(&max_val)?.exp()?;
    let sum = exp.sum_keepdim(dim)?;
    exp.broadcast_div(&sum)
}

fn softmax_dim_masked(x: &Tensor, dim: usize, mask: &Tensor) -> Result<Tensor> {
    let neg_inf = Tensor::new(f32::NEG_INFINITY, x.device())?.broadcast_as(x.dims())?;
    let zeros = x.zeros_like()?;
    let masked_for_max = mask.where_cond(&neg_inf, x)?;
    let max_val = masked_for_max.max_keepdim(dim)?.detach();
    let shifted = x.broadcast_sub(&max_val)?;
    let safe_shifted = mask.where_cond(&zeros, &shifted)?;
    let exp_raw = safe_shifted.exp()?;
    let exp = mask.where_cond(&zeros, &exp_raw)?;
    let sum = exp.sum_keepdim(dim)?;
    exp.broadcast_div(&sum)
}

/// 右端复制填充（匹配 `nn.ReplicationPad1d((0, pad))`）。
pub fn replication_pad_right(x: &Tensor, pad: usize) -> Result<Tensor> {
    let (batch, channels, length) = x.dims3()?;
    if length == 0 {
        candle_core::bail!("replication_pad_right 不接受空序列")
    }
    if pad == 0 {
        return Ok(x.clone());
    }
    let tail = x
        .narrow(2, length - 1, 1)?
        .broadcast_as((batch, channels, pad))?;
    Tensor::cat(&[x, &tail], 2)
}

/// 右端补零填充（仅用于 PatchTST `zero_padding` 对照反例）。
pub fn zero_pad_right(x: &Tensor, pad: usize) -> Result<Tensor> {
    let (batch, channels, length) = x.dims3()?;
    if length == 0 {
        candle_core::bail!("zero_pad_right 不接受空序列")
    }
    if pad == 0 {
        return Ok(x.clone());
    }
    let tail = Tensor::zeros((batch, channels, pad), DType::F32, x.device())?;
    Tensor::cat(&[x, &tail], 2)
}

/// 沿最后一维滑动切块（匹配 `Tensor.unfold(-1, size, step)`），返回 `[B, C, num_patches, size]`。
pub fn unfold_last_dim(x: &Tensor, size: usize, step: usize) -> Result<Tensor> {
    let (_, _, length) = x.dims3()?;
    if size == 0 || step == 0 || length < size {
        candle_core::bail!("unfold_last_dim 参数无效：len={length}, size={size}, step={step}")
    }
    let count = (length - size) / step + 1;
    let mut slices = Vec::with_capacity(count);
    for idx in 0..count {
        slices.push(x.narrow(2, idx * step, size)?);
    }
    Tensor::stack(&slices, 2)
}

pub fn apply_activation(x: &Tensor, activation: &str) -> Result<Tensor> {
    match activation {
        "relu" => x.relu(),
        "gelu" => x.gelu_erf(),
        other => candle_core::bail!("不支持的激活函数：{other}"),
    }
}

pub fn apply_dropout(
    x: &Tensor,
    p: f32,
    train: bool,
    module_name: &str,
    replay: Option<&mut DropoutReplay>,
) -> Result<Tensor> {
    if !train || p == 0.0 {
        return Ok(x.clone());
    }
    if !(0.0..1.0).contains(&p) || !p.is_finite() {
        candle_core::bail!("dropout 概率须在 [0, 1) 内，实际 {p}")
    }
    let Some(replay) = replay else {
        candle_core::bail!("训练态启用 dropout ({p}) 时必须提供 dropout_masks：{module_name}")
    };
    let mask = replay.next_mask(module_name, x.dims())?;
    let expected = x.elem_count();
    if mask.bits.len() != expected {
        candle_core::bail!(
            "dropout 掩码长度不匹配：{module_name} 期望 {expected}，实际 {}",
            mask.bits.len()
        )
    }
    let keep_scale = (1.0 / (1.0 - p as f64)) as f32;
    let mut values = Vec::with_capacity(expected);
    for b in mask.bits.bytes() {
        match b {
            b'1' => values.push(keep_scale),
            b'0' => values.push(0.0),
            _ => candle_core::bail!("dropout 掩码包含非法字符：{module_name}"),
        }
    }
    let scale_tensor = Tensor::from_vec(values, x.dims(), x.device())?;
    x.mul(&scale_tensor)
}

#[derive(Clone, Debug)]
pub struct LinearParams {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl LinearParams {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        linear_nd(x, &self.weight, self.bias.as_ref())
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
pub struct BatchNormState {
    pub running_mean: Tensor,
    pub running_var: Tensor,
    pub num_batches_tracked: i64,
}

#[derive(Clone, Debug)]
pub struct BatchNorm1d {
    pub weight: Tensor,
    pub bias: Tensor,
    pub state: BatchNormState,
    pub eps: f64,
    pub momentum: f64,
}

impl BatchNorm1d {
    /// 输入形状 `[B, C, L]`；训练态更新 `running_mean`/`running_var`（无偏方差）与 `num_batches_tracked`，评估态冻结。
    pub fn forward(&mut self, x: &Tensor, train: bool) -> Result<Tensor> {
        let (batch, channels, length) = x.dims3()?;
        let w = self.weight.reshape((1, channels, 1))?;
        let b = self.bias.reshape((1, channels, 1))?;
        if train {
            let n = batch * length;
            if n <= 1 {
                candle_core::bail!("BatchNorm1d 训练态需要 B*L > 1，实际 {n}")
            }
            let mean = x
                .sum_keepdim(0)?
                .sum_keepdim(2)?
                .affine(1.0 / n as f64, 0.0)?;
            let diff = x.broadcast_sub(&mean)?;
            let sq_sum = diff.sqr()?.sum_keepdim(0)?.sum_keepdim(2)?;
            let var_biased = sq_sum.affine(1.0 / n as f64, 0.0)?;
            let var_unbiased = sq_sum.affine(1.0 / (n - 1) as f64, 0.0)?;

            let m = self.momentum;
            let bm = mean.detach().reshape(channels)?;
            let vu = var_unbiased.detach().reshape(channels)?;
            self.state.running_mean = self
                .state
                .running_mean
                .detach()
                .affine(1.0 - m, 0.0)?
                .add(&bm.affine(m, 0.0)?)?;
            self.state.running_var = self
                .state
                .running_var
                .detach()
                .affine(1.0 - m, 0.0)?
                .add(&vu.affine(m, 0.0)?)?;
            self.state.num_batches_tracked += 1;

            let denom = var_biased.affine(1.0, self.eps)?.sqrt()?;
            diff.broadcast_div(&denom)?
                .broadcast_mul(&w)?
                .broadcast_add(&b)
        } else {
            let rm = self.state.running_mean.detach().reshape((1, channels, 1))?;
            let rv = self.state.running_var.detach().reshape((1, channels, 1))?;
            let denom = rv.affine(1.0, self.eps)?.sqrt()?;
            x.broadcast_sub(&rm)?
                .broadcast_div(&denom)?
                .broadcast_mul(&w)?
                .broadcast_add(&b)
        }
    }

    pub fn forward_eval(&self, x: &Tensor) -> Result<Tensor> {
        let (_, channels, _) = x.dims3()?;
        let w = self.weight.reshape((1, channels, 1))?;
        let b = self.bias.reshape((1, channels, 1))?;
        let rm = self.state.running_mean.detach().reshape((1, channels, 1))?;
        let rv = self.state.running_var.detach().reshape((1, channels, 1))?;
        let denom = rv.affine(1.0, self.eps)?.sqrt()?;
        x.broadcast_sub(&rm)?
            .broadcast_div(&denom)?
            .broadcast_mul(&w)?
            .broadcast_add(&b)
    }
}

#[derive(Clone, Debug)]
pub struct TokenEmbedding {
    pub weight: Tensor,
}

impl TokenEmbedding {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        circular_conv1d(&x.transpose(1, 2)?, &self.weight)?.transpose(1, 2)
    }
}

#[derive(Clone, Debug)]
pub struct TimeFeatureEmbedding {
    pub weight: Tensor,
}

impl TimeFeatureEmbedding {
    pub fn input_dim(freq: &str) -> Result<usize> {
        Ok(match freq {
            "h" => 4,
            "t" => 5,
            "s" => 6,
            "m" | "a" => 1,
            "w" => 2,
            "d" | "b" => 3,
            other => candle_core::bail!("不支持的时间频率：{other}"),
        })
    }

    pub fn forward(&self, x_mark: &Tensor) -> Result<Tensor> {
        linear_nd(x_mark, &self.weight, None)
    }
}

#[derive(Clone, Debug)]
pub struct DataEmbedding {
    pub name: String,
    pub value_embedding: TokenEmbedding,
    pub temporal_embedding: TimeFeatureEmbedding,
    pub pe: Tensor,
    pub dropout: f32,
}

impl DataEmbedding {
    pub fn forward(
        &self,
        x: &Tensor,
        x_mark: Option<&Tensor>,
        opts: &mut ForwardOptions<'_>,
    ) -> Result<Tensor> {
        let (_, seq_len, _) = x.dims3()?;
        if seq_len > self.pe.dim(1)? {
            candle_core::bail!("序列长度 {seq_len} 超过位置表容量 {}", self.pe.dim(1)?)
        }
        let val = self.value_embedding.forward(x)?;
        let pos = self.pe.narrow(1, 0, seq_len)?;
        let sum = match x_mark {
            Some(mark) => val
                .add(&self.temporal_embedding.forward(mark)?)?
                .broadcast_add(&pos)?,
            None => val.broadcast_add(&pos)?,
        };
        let drop_name = format!("{}.dropout", self.name);
        let out = apply_dropout(
            &sum,
            self.dropout,
            opts.train,
            &drop_name,
            opts.replay.as_deref_mut(),
        )?;
        let out = if let Some(cap) = opts.capture.as_deref_mut() {
            cap.record_layer(self.name.clone(), &out)?
        } else {
            out
        };
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub struct DataEmbeddingInverted {
    pub name: String,
    pub value_embedding: LinearParams,
    pub dropout: f32,
}

impl DataEmbeddingInverted {
    pub fn forward(
        &self,
        x: &Tensor,
        x_mark: Option<&Tensor>,
        opts: &mut ForwardOptions<'_>,
    ) -> Result<Tensor> {
        let xt = x.transpose(1, 2)?;
        let tokens = match x_mark {
            Some(mark) => Tensor::cat(&[&xt, &mark.transpose(1, 2)?], 1)?,
            None => xt,
        };
        if let Some(cap) = opts.capture.as_deref_mut() {
            cap.tokens = Some(tokens.clone());
        }
        let emb = self.value_embedding.forward(&tokens)?;
        let drop_name = format!("{}.dropout", self.name);
        let out = apply_dropout(
            &emb,
            self.dropout,
            opts.train,
            &drop_name,
            opts.replay.as_deref_mut(),
        )?;
        let out = if let Some(cap) = opts.capture.as_deref_mut() {
            cap.record_layer(self.name.clone(), &out)?
        } else {
            out
        };
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub struct PatchEmbedding {
    pub name: String,
    pub patch_len: usize,
    pub stride: usize,
    pub padding: usize,
    pub value_embedding: LinearParams,
    pub pe: Tensor,
    pub dropout: f32,
}

impl PatchEmbedding {
    /// 输入 `[B, N, L]`，返回 `(embedded [B*N, patch_num, d_model], n_vars)`。
    pub fn forward(&self, x: &Tensor, opts: &mut ForwardOptions<'_>) -> Result<(Tensor, usize)> {
        let (batch, n_vars, _) = x.dims3()?;
        let padded = if opts.zero_padding_control {
            zero_pad_right(x, self.padding)?
        } else {
            replication_pad_right(x, self.padding)?
        };
        let patches4 = unfold_last_dim(&padded, self.patch_len, self.stride)?;
        let (_, _, patch_num, patch_len) = (
            patches4.dim(0)?,
            patches4.dim(1)?,
            patches4.dim(2)?,
            patches4.dim(3)?,
        );
        if patch_num > self.pe.dim(1)? {
            candle_core::bail!("patch 数 {patch_num} 超过位置表容量 {}", self.pe.dim(1)?)
        }
        let patches = patches4
            .contiguous()?
            .reshape((batch * n_vars, patch_num, patch_len))?;
        if let Some(cap) = opts.capture.as_deref_mut() {
            cap.patches = Some(patches.clone());
        }
        let pos = self.pe.narrow(1, 0, patch_num)?;
        let encoded = self
            .value_embedding
            .forward(&patches)?
            .broadcast_add(&pos)?;
        let drop_name = format!("{}.dropout", self.name);
        let out = apply_dropout(
            &encoded,
            self.dropout,
            opts.train,
            &drop_name,
            opts.replay.as_deref_mut(),
        )?;
        let out = if let Some(cap) = opts.capture.as_deref_mut() {
            cap.record_layer(self.name.clone(), &out)?
        } else {
            out
        };
        Ok((out, n_vars))
    }
}

#[derive(Clone, Debug)]
pub struct FullAttention {
    pub layer_name: String,
    pub mask_flag: bool,
    pub dropout: f32,
}

impl FullAttention {
    /// q: `[B, L, H, E]`, k: `[B, S, H, E]`, v: `[B, S, H, D]` -> `[B, L, H, D]`
    pub fn forward(
        &self,
        queries: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        opts: &mut ForwardOptions<'_>,
    ) -> Result<Tensor> {
        let (batch, l_q, n_heads, e_dim) = queries.dims4()?;
        let (_, l_s, _, d_dim) = values.dims4()?;
        let scale = 1.0 / (e_dim as f64).sqrt();
        // [B, H, L, E] x [B, H, E, S] -> [B, H, L, S]
        let q = queries.permute((0, 2, 1, 3))?.contiguous()?;
        let k_t = keys.permute((0, 2, 3, 1))?.contiguous()?;
        let scores = q.matmul(&k_t)?;
        let scaled = scores.affine(scale, 0.0)?;
        let attn = if self.mask_flag {
            if l_q != l_s {
                candle_core::bail!("因果掩码要求 L==S，实际 L={l_q}, S={l_s}")
            }
            let mask = causal_mask_u8(batch, n_heads, l_q)?;
            softmax_dim_masked(&scaled, 3, &mask)?
        } else {
            softmax_dim(&scaled, 3)?
        };
        if let Some(cap) = opts.capture.as_deref_mut() {
            cap.attention_probabilities
                .insert(self.layer_name.clone(), attn.clone());
        }
        let inner_name = format!("{}.inner_attention", self.layer_name);
        let drop_name = format!("{inner_name}.dropout");
        let attn_d = apply_dropout(
            &attn,
            self.dropout,
            opts.train,
            &drop_name,
            opts.replay.as_deref_mut(),
        )?;
        // [B, H, L, S] x [B, H, S, D] -> [B, H, L, D] -> [B, L, H, D]
        let v = values.permute((0, 2, 1, 3))?.contiguous()?;
        let out = attn_d
            .matmul(&v)?
            .permute((0, 2, 1, 3))?
            .contiguous()?
            .reshape((batch, l_q, n_heads, d_dim))?;
        let out = if let Some(cap) = opts.capture.as_deref_mut() {
            cap.record_layer(inner_name, &out)?
        } else {
            out
        };
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub struct AttentionLayer {
    pub inner_attention: FullAttention,
    pub query_projection: LinearParams,
    pub key_projection: LinearParams,
    pub value_projection: LinearParams,
    pub out_projection: LinearParams,
    pub n_heads: usize,
}

impl AttentionLayer {
    pub fn forward(
        &self,
        queries: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        opts: &mut ForwardOptions<'_>,
    ) -> Result<Tensor> {
        let (batch, l_q, _) = queries.dims3()?;
        let (_, l_s, _) = keys.dims3()?;
        let h = self.n_heads;
        let q = self.query_projection.forward(queries)?;
        let q_dim = q.dim(2)?;
        let k = self.key_projection.forward(keys)?;
        let v = self.value_projection.forward(values)?;
        let v_dim = v.dim(2)?;
        let q = q.reshape((batch, l_q, h, q_dim / h))?;
        let k = k.reshape((batch, l_s, h, k.dim(2)? / h))?;
        let v = v.reshape((batch, l_s, h, v_dim / h))?;
        let out = self
            .inner_attention
            .forward(&q, &k, &v, opts)?
            .reshape((batch, l_q, v_dim))?;
        self.out_projection.forward(&out)
    }
}

#[derive(Clone, Debug)]
pub struct EncoderLayer {
    pub name: String,
    pub attention: AttentionLayer,
    pub conv1_weight: Tensor,
    pub conv1_bias: Tensor,
    pub conv2_weight: Tensor,
    pub conv2_bias: Tensor,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub dropout: f32,
    pub activation: String,
}

impl EncoderLayer {
    pub fn forward(&self, x: &Tensor, opts: &mut ForwardOptions<'_>) -> Result<Tensor> {
        let drop_name = format!("{}.dropout", self.name);
        let new_x = self.attention.forward(x, x, x, opts)?;
        let x = x.add(&apply_dropout(
            &new_x,
            self.dropout,
            opts.train,
            &drop_name,
            opts.replay.as_deref_mut(),
        )?)?;
        let x = self.norm1.forward(&x)?;
        let y = conv1d_k1(
            &x.transpose(1, 2)?,
            &self.conv1_weight,
            Some(&self.conv1_bias),
        )?;
        let y = apply_activation(&y, &self.activation)?;
        let y = apply_dropout(
            &y,
            self.dropout,
            opts.train,
            &drop_name,
            opts.replay.as_deref_mut(),
        )?;
        let y = conv1d_k1(&y, &self.conv2_weight, Some(&self.conv2_bias))?.transpose(1, 2)?;
        let y = apply_dropout(
            &y,
            self.dropout,
            opts.train,
            &drop_name,
            opts.replay.as_deref_mut(),
        )?;
        let out = self.norm2.forward(&x.add(&y)?)?;
        let out = if let Some(cap) = opts.capture.as_deref_mut() {
            cap.record_layer(self.name.clone(), &out)?
        } else {
            out
        };
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub struct DecoderLayer {
    pub name: String,
    pub self_attention: AttentionLayer,
    pub cross_attention: AttentionLayer,
    pub conv1_weight: Tensor,
    pub conv1_bias: Tensor,
    pub conv2_weight: Tensor,
    pub conv2_bias: Tensor,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub norm3: LayerNorm,
    pub dropout: f32,
    pub activation: String,
}

impl DecoderLayer {
    pub fn forward(
        &self,
        x: &Tensor,
        cross: &Tensor,
        opts: &mut ForwardOptions<'_>,
    ) -> Result<Tensor> {
        let drop_name = format!("{}.dropout", self.name);
        let sa = self.self_attention.forward(x, x, x, opts)?;
        let x = x.add(&apply_dropout(
            &sa,
            self.dropout,
            opts.train,
            &drop_name,
            opts.replay.as_deref_mut(),
        )?)?;
        let x = self.norm1.forward(&x)?;
        let ca = self.cross_attention.forward(&x, cross, cross, opts)?;
        let x = x.add(&apply_dropout(
            &ca,
            self.dropout,
            opts.train,
            &drop_name,
            opts.replay.as_deref_mut(),
        )?)?;
        let x = self.norm2.forward(&x)?;
        let y = conv1d_k1(
            &x.transpose(1, 2)?,
            &self.conv1_weight,
            Some(&self.conv1_bias),
        )?;
        let y = apply_activation(&y, &self.activation)?;
        let y = apply_dropout(
            &y,
            self.dropout,
            opts.train,
            &drop_name,
            opts.replay.as_deref_mut(),
        )?;
        let y = conv1d_k1(&y, &self.conv2_weight, Some(&self.conv2_bias))?.transpose(1, 2)?;
        let y = apply_dropout(
            &y,
            self.dropout,
            opts.train,
            &drop_name,
            opts.replay.as_deref_mut(),
        )?;
        let out = self.norm3.forward(&x.add(&y)?)?;
        let out = if let Some(cap) = opts.capture.as_deref_mut() {
            cap.record_layer(self.name.clone(), &out)?
        } else {
            out
        };
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub enum EncoderNorm {
    Layer(LayerNorm),
    Batch1d(BatchNorm1d),
}

impl EncoderNorm {
    pub fn forward(&mut self, x: &Tensor, train: bool) -> Result<Tensor> {
        match self {
            Self::Layer(ln) => ln.forward(x),
            Self::Batch1d(bn) => bn.forward(&x.transpose(1, 2)?, train)?.transpose(1, 2),
        }
    }

    pub fn forward_eval(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Layer(ln) => ln.forward(x),
            Self::Batch1d(bn) => bn.forward_eval(&x.transpose(1, 2)?)?.transpose(1, 2),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Encoder {
    pub attn_layers: Vec<EncoderLayer>,
    pub norm: EncoderNorm,
}

impl Encoder {
    pub fn forward(&mut self, x: &Tensor, opts: &mut ForwardOptions<'_>) -> Result<Tensor> {
        let mut h = x.clone();
        for layer in &self.attn_layers {
            h = layer.forward(&h, opts)?;
        }
        let out = self.norm.forward(&h, opts.train)?;
        let out = if let Some(cap) = opts.capture.as_deref_mut() {
            cap.record_layer("encoder.norm", &out)?
        } else {
            out
        };
        Ok(out)
    }

    pub fn forward_eval(&self, x: &Tensor, opts: &mut ForwardOptions<'_>) -> Result<Tensor> {
        let mut h = x.clone();
        for layer in &self.attn_layers {
            h = layer.forward(&h, opts)?;
        }
        let out = self.norm.forward_eval(&h)?;
        let out = if let Some(cap) = opts.capture.as_deref_mut() {
            cap.record_layer("encoder.norm", &out)?
        } else {
            out
        };
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub struct Decoder {
    pub layers: Vec<DecoderLayer>,
    pub norm: LayerNorm,
    pub projection: LinearParams,
}

impl Decoder {
    pub fn forward(
        &self,
        x: &Tensor,
        cross: &Tensor,
        opts: &mut ForwardOptions<'_>,
    ) -> Result<Tensor> {
        let mut h = x.clone();
        for layer in &self.layers {
            h = layer.forward(&h, cross, opts)?;
        }
        let h = self.norm.forward(&h)?;
        let h = if let Some(cap) = opts.capture.as_deref_mut() {
            cap.record_layer("decoder.norm", &h)?
        } else {
            h
        };
        let out = self.projection.forward(&h)?;
        let out = if let Some(cap) = opts.capture.as_deref_mut() {
            cap.full_decoder = Some(out.clone());
            cap.record_layer("decoder.projection", &out)?
        } else {
            out
        };
        Ok(out)
    }
}
