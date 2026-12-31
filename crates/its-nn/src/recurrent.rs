//! CPU `f32` 可微循环层（LSTM 与 GRU），严格对齐 PyTorch 双偏置与门序约定。
//!
//! - LSTM 门序：`i / f / g / o`，参数键为 `{weight,bias}_{ih,hh}_l{layer}`。
//! - GRU 门序：`r / z / n`，候选隐侧偏置位于重置门内：
//!   `n = tanh(W_in x + b_in + r * (W_hn h + b_hn))`，`h' = (1 - z) * n + z * h`。
//!   双向层另含 `_reverse` 后缀参数，状态轴长度为 `num_layers * 2`。

use std::collections::BTreeMap;

use candle_core::{CpuStorage, DType, Device, Result, Storage, Tensor, Var};
use serde::{Deserialize, Serialize};

/// 具名参数表，键序按字典序固定以便序列化与严格核对。
pub type NamedTensors = BTreeMap<String, Tensor>;

/// 校验逻辑视图内的 CPU `f32` 张量全部为有限值。
pub fn check_finite(tensor: &Tensor, name: &str) -> Result<()> {
    if tensor.dtype() != DType::F32 || !tensor.device().is_cpu() {
        candle_core::bail!("{name} 仅支持 CPU float32 张量");
    }
    let contiguous = tensor.contiguous()?;
    let (storage, layout) = contiguous.storage_and_layout();
    let Storage::Cpu(CpuStorage::F32(values)) = &*storage else {
        candle_core::bail!("{name} 仅支持 CPU float32 张量");
    };
    let start = layout.start_offset();
    if !values[start..start + tensor.elem_count()]
        .iter()
        .all(|v| v.is_finite())
    {
        candle_core::bail!("{name} 包含非有限值");
    }
    Ok(())
}

/// 将外部传入的具名张量转为独立的叶子 `Var` 底层张量，便于反向传播追踪梯度。
pub fn into_leaf_map(params: NamedTensors) -> Result<NamedTensors> {
    let mut leaves = NamedTensors::new();
    for (name, tensor) in params {
        check_finite(&tensor, &name)?;
        let leaf = Var::from_tensor(&tensor.detach().force_contiguous()?)?.into_inner();
        leaves.insert(name, leaf);
    }
    Ok(leaves)
}

/// 将三维布尔 dropout 掩码转为同形 CPU `f32`（`1.0` 保留，`0.0` 丢弃）。
pub fn mask_from_bool_3d(mask: &[Vec<Vec<bool>>]) -> Result<Tensor> {
    let b = mask.len();
    if b == 0 {
        candle_core::bail!("dropout 掩码批次不能为空");
    }
    let s = mask[0].len();
    if s == 0 {
        candle_core::bail!("dropout 掩码序列长度不能为空");
    }
    let h = mask[0][0].len();
    if h == 0 {
        candle_core::bail!("dropout 掩码特征宽度不能为空");
    }
    let mut flat = Vec::with_capacity(b * s * h);
    for row in mask {
        if row.len() != s {
            candle_core::bail!("dropout 掩码时间轴长度不一致");
        }
        for step in row {
            if step.len() != h {
                candle_core::bail!("dropout 掩码特征轴长度不一致");
            }
            for &keep in step {
                flat.push(if keep { 1.0_f32 } else { 0.0_f32 });
            }
        }
    }
    Tensor::from_vec(flat, (b, s, h), &Device::Cpu)
}

/// 按显式 `0.0 / 1.0` 掩码执行 PyTorch inverted dropout：`x * mask / (1 - p)`。
pub fn apply_dropout(x: &Tensor, mask: &Tensor, dropout: f32) -> Result<Tensor> {
    if !dropout.is_finite() || !(0.0..1.0).contains(&dropout) {
        candle_core::bail!("dropout 比率必须位于 [0, 1)");
    }
    if dropout == 0.0 {
        return Ok(x.clone());
    }
    if mask.dims() != x.dims() {
        candle_core::bail!(
            "dropout 掩码形状 {:?} 与张量形状 {:?} 不符",
            mask.dims(),
            x.dims()
        );
    }
    check_finite(mask, "dropout_mask")?;
    let contiguous = mask.contiguous()?;
    let (storage, layout) = contiguous.storage_and_layout();
    let Storage::Cpu(CpuStorage::F32(values)) = &*storage else {
        candle_core::bail!("dropout 掩码仅支持 CPU float32");
    };
    let start = layout.start_offset();
    if !values[start..start + mask.elem_count()]
        .iter()
        .all(|&v| v == 0.0 || v == 1.0)
    {
        candle_core::bail!("dropout 掩码元素必须为 0 或 1");
    }
    let scale = 1.0_f64 / (1.0_f64 - f64::from(dropout));
    x.mul(&mask.detach())?.affine(scale, 0.0)
}

/// 数值稳定的 sigmoid：`0.5 * (1 + tanh(0.5 * x))`，全程不发生指数溢出。
fn sigmoid(x: &Tensor) -> Result<Tensor> {
    x.affine(0.5, 0.0)?.tanh()?.affine(0.5, 0.5)
}

/// 通用二维或三维线性层前向：`x @ weight^T + bias`。
pub fn linear_forward(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    train: bool,
) -> Result<Tensor> {
    let w = if train {
        weight.clone()
    } else {
        weight.detach()
    };
    let b = bias.map(|t| if train { t.clone() } else { t.detach() });
    let x = if train { input.clone() } else { input.detach() };
    let (out_dim, in_dim) = w.dims2()?;
    match x.dims() {
        [_batch, width] => {
            if *width != in_dim {
                candle_core::bail!("线性层输入宽度 {width} 与期望宽度 {in_dim} 不符");
            }
            let y = x.contiguous()?.matmul(&w.t()?)?;
            match b {
                Some(bias) => y.broadcast_add(&bias),
                None => Ok(y),
            }
        }
        [batch, seq, width] => {
            if *width != in_dim {
                candle_core::bail!("线性层输入宽度 {width} 与期望宽度 {in_dim} 不符");
            }
            let flat = x.contiguous()?.reshape((*batch * *seq, in_dim))?;
            let y = flat.matmul(&w.t()?)?;
            let y = match b {
                Some(bias) => y.broadcast_add(&bias)?,
                None => y,
            };
            y.reshape((*batch, *seq, out_dim))
        }
        dims => candle_core::bail!("线性层仅支持二维或三维输入，收到 {dims:?}"),
    }
}

/// LSTM 初末状态（形状均为 `[num_layers, batch, hidden_size]`）。
#[derive(Clone)]
pub struct LstmState {
    pub hidden: Tensor,
    pub cell: Tensor,
}

/// LSTM 前向输出。
#[derive(Clone)]
pub struct LstmOutput {
    pub sequence: Tensor,
    pub hidden: Tensor,
    pub cell: Tensor,
}

/// GRU 前向输出。
#[derive(Clone)]
pub struct GruOutput {
    pub sequence: Tensor,
    pub hidden: Tensor,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LstmConfig {
    pub input_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub dropout: f32,
}

impl LstmConfig {
    pub fn validate(&self) -> Result<()> {
        if self.input_size == 0 || self.hidden_size == 0 || self.num_layers == 0 {
            candle_core::bail!("LSTM 输入宽度、隐藏宽度与层数必须为正");
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            candle_core::bail!("LSTM dropout 比率必须位于 [0, 1)");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GruConfig {
    pub input_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub dropout: f32,
    pub bidirectional: bool,
}

impl GruConfig {
    pub fn validate(&self) -> Result<()> {
        if self.input_size == 0 || self.hidden_size == 0 || self.num_layers == 0 {
            candle_core::bail!("GRU 输入宽度、隐藏宽度与层数必须为正");
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            candle_core::bail!("GRU dropout 比率必须位于 [0, 1)");
        }
        Ok(())
    }

    pub fn num_directions(&self) -> usize {
        if self.bidirectional { 2 } else { 1 }
    }
}

#[derive(Clone)]
struct CellWeights {
    weight_ih: Tensor,
    weight_hh: Tensor,
    bias_ih: Tensor,
    bias_hh: Tensor,
}

#[derive(Clone)]
pub struct LstmLayer {
    config: LstmConfig,
    cells: Vec<CellWeights>,
    parameters: NamedTensors,
}

impl LstmLayer {
    pub fn from_named(config: LstmConfig, parameters: NamedTensors) -> Result<Self> {
        config.validate()?;
        let expected_count = config.num_layers * 4;
        if parameters.len() != expected_count {
            candle_core::bail!(
                "LSTM 参数数量不符：期望 {expected_count}，收到 {}",
                parameters.len()
            );
        }
        let leaves = into_leaf_map(parameters)?;
        let mut cells = Vec::with_capacity(config.num_layers);
        let h = config.hidden_size;
        for layer in 0..config.num_layers {
            let in_dim = if layer == 0 { config.input_size } else { h };
            let wi_name = format!("weight_ih_l{layer}");
            let wh_name = format!("weight_hh_l{layer}");
            let bi_name = format!("bias_ih_l{layer}");
            let bh_name = format!("bias_hh_l{layer}");
            let wi = require_shape(&leaves, &wi_name, &[4 * h, in_dim])?;
            let wh = require_shape(&leaves, &wh_name, &[4 * h, h])?;
            let bi = require_shape(&leaves, &bi_name, &[4 * h])?;
            let bh = require_shape(&leaves, &bh_name, &[4 * h])?;
            cells.push(CellWeights {
                weight_ih: wi,
                weight_hh: wh,
                bias_ih: bi,
                bias_hh: bh,
            });
        }
        Ok(Self {
            config,
            cells,
            parameters: leaves,
        })
    }

    pub fn config(&self) -> &LstmConfig {
        &self.config
    }

    pub fn parameters(&self) -> &NamedTensors {
        &self.parameters
    }

    pub fn forward(
        &self,
        input: &Tensor,
        initial: Option<&LstmState>,
        train: bool,
        interlayer_masks: &[Tensor],
    ) -> Result<LstmOutput> {
        let (batch, seq_len, feat) = input.dims3()?;
        if batch == 0 || seq_len == 0 {
            candle_core::bail!("LSTM 输入批次与序列长度必须为正");
        }
        if feat != self.config.input_size {
            candle_core::bail!(
                "LSTM 输入宽度 {feat} 与期望宽度 {} 不符",
                self.config.input_size
            );
        }
        check_finite(input, "x")?;
        let use_interlayer_dropout =
            train && self.config.dropout > 0.0 && self.config.num_layers > 1;
        if use_interlayer_dropout && interlayer_masks.len() != self.config.num_layers - 1 {
            candle_core::bail!(
                "LSTM 层间 dropout 需要 {} 组掩码，收到 {}",
                self.config.num_layers - 1,
                interlayer_masks.len()
            );
        }
        let h_size = self.config.hidden_size;
        let expected_state = [self.config.num_layers, batch, h_size];
        let (h0, c0) = match initial {
            Some(state) => {
                if state.hidden.dims() != expected_state || state.cell.dims() != expected_state {
                    candle_core::bail!(
                        "LSTM 初态形状 {:?}/{:?} 与期望 {expected_state:?} 不符",
                        state.hidden.dims(),
                        state.cell.dims()
                    );
                }
                check_finite(&state.hidden, "initial_hidden")?;
                check_finite(&state.cell, "initial_cell")?;
                let h = if train {
                    state.hidden.clone()
                } else {
                    state.hidden.detach()
                };
                let c = if train {
                    state.cell.clone()
                } else {
                    state.cell.detach()
                };
                (h, c)
            }
            None => (
                Tensor::zeros(&expected_state, DType::F32, &Device::Cpu)?,
                Tensor::zeros(&expected_state, DType::F32, &Device::Cpu)?,
            ),
        };

        let mut layer_in = if train { input.clone() } else { input.detach() };
        let mut h_outs = Vec::with_capacity(self.config.num_layers);
        let mut c_outs = Vec::with_capacity(self.config.num_layers);

        for (layer_idx, cell) in self.cells.iter().enumerate() {
            let wh = if train {
                cell.weight_hh.clone()
            } else {
                cell.weight_hh.detach()
            };
            let bh = if train {
                cell.bias_hh.clone()
            } else {
                cell.bias_hh.detach()
            };
            let x_proj = linear_forward(&layer_in, &cell.weight_ih, Some(&cell.bias_ih), train)?;
            let mut h = h0.narrow(0, layer_idx, 1)?.squeeze(0)?;
            let mut c = c0.narrow(0, layer_idx, 1)?.squeeze(0)?;
            let mut steps = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let gi = x_proj.narrow(1, t, 1)?.squeeze(1)?;
                let gh = h.matmul(&wh.t()?)?.broadcast_add(&bh)?;
                // 门序严格对齐 PyTorch：i / f / g / o。
                let gates = gi.add(&gh)?;
                let i = sigmoid(&gates.narrow(1, 0, h_size)?)?;
                let f = sigmoid(&gates.narrow(1, h_size, h_size)?)?;
                let g = gates.narrow(1, 2 * h_size, h_size)?.tanh()?;
                let o = sigmoid(&gates.narrow(1, 3 * h_size, h_size)?)?;
                c = f.mul(&c)?.add(&i.mul(&g)?)?;
                h = o.mul(&c.tanh()?)?;
                steps.push(h.clone());
            }
            let seq_out = Tensor::stack(&steps, 1)?;
            h_outs.push(h);
            c_outs.push(c);
            layer_in = if use_interlayer_dropout && layer_idx + 1 < self.config.num_layers {
                apply_dropout(&seq_out, &interlayer_masks[layer_idx], self.config.dropout)?
            } else {
                seq_out
            };
        }

        let hidden = Tensor::stack(&h_outs, 0)?;
        let cell = Tensor::stack(&c_outs, 0)?;
        check_finite(&layer_in, "lstm.sequence")?;
        check_finite(&hidden, "lstm.hidden")?;
        check_finite(&cell, "lstm.cell")?;
        Ok(LstmOutput {
            sequence: layer_in,
            hidden,
            cell,
        })
    }
}

#[derive(Clone)]
pub struct GruLayer {
    config: GruConfig,
    /// 按层序、方向序（forward, reverse）排列。
    cells: Vec<CellWeights>,
    parameters: NamedTensors,
}

impl GruLayer {
    pub fn from_named(config: GruConfig, parameters: NamedTensors) -> Result<Self> {
        config.validate()?;
        let directions = config.num_directions();
        let expected_count = config.num_layers * directions * 4;
        if parameters.len() != expected_count {
            candle_core::bail!(
                "GRU 参数数量不符：期望 {expected_count}，收到 {}",
                parameters.len()
            );
        }
        let leaves = into_leaf_map(parameters)?;
        let mut cells = Vec::with_capacity(config.num_layers * directions);
        let h = config.hidden_size;
        for layer in 0..config.num_layers {
            let in_dim = if layer == 0 {
                config.input_size
            } else {
                h * directions
            };
            for reverse in 0..directions {
                let suffix = if reverse == 1 { "_reverse" } else { "" };
                let wi_name = format!("weight_ih_l{layer}{suffix}");
                let wh_name = format!("weight_hh_l{layer}{suffix}");
                let bi_name = format!("bias_ih_l{layer}{suffix}");
                let bh_name = format!("bias_hh_l{layer}{suffix}");
                let wi = require_shape(&leaves, &wi_name, &[3 * h, in_dim])?;
                let wh = require_shape(&leaves, &wh_name, &[3 * h, h])?;
                let bi = require_shape(&leaves, &bi_name, &[3 * h])?;
                let bh = require_shape(&leaves, &bh_name, &[3 * h])?;
                cells.push(CellWeights {
                    weight_ih: wi,
                    weight_hh: wh,
                    bias_ih: bi,
                    bias_hh: bh,
                });
            }
        }
        Ok(Self {
            config,
            cells,
            parameters: leaves,
        })
    }

    pub fn config(&self) -> &GruConfig {
        &self.config
    }

    pub fn parameters(&self) -> &NamedTensors {
        &self.parameters
    }

    pub fn forward(
        &self,
        input: &Tensor,
        initial_hidden: Option<&Tensor>,
        train: bool,
        interlayer_masks: &[Tensor],
    ) -> Result<GruOutput> {
        let (batch, seq_len, feat) = input.dims3()?;
        if batch == 0 || seq_len == 0 {
            candle_core::bail!("GRU 输入批次与序列长度必须为正");
        }
        if feat != self.config.input_size {
            candle_core::bail!(
                "GRU 输入宽度 {feat} 与期望宽度 {} 不符",
                self.config.input_size
            );
        }
        check_finite(input, "x")?;
        let use_interlayer_dropout =
            train && self.config.dropout > 0.0 && self.config.num_layers > 1;
        if use_interlayer_dropout && interlayer_masks.len() != self.config.num_layers - 1 {
            candle_core::bail!(
                "GRU 层间 dropout 需要 {} 组掩码，收到 {}",
                self.config.num_layers - 1,
                interlayer_masks.len()
            );
        }
        let h_size = self.config.hidden_size;
        let directions = self.config.num_directions();
        let expected_state = [self.config.num_layers * directions, batch, h_size];
        let h0 = match initial_hidden {
            Some(state) => {
                if state.dims() != expected_state {
                    candle_core::bail!(
                        "GRU 初态形状 {:?} 与期望 {expected_state:?} 不符",
                        state.dims()
                    );
                }
                check_finite(state, "initial_hidden")?;
                if train { state.clone() } else { state.detach() }
            }
            None => Tensor::zeros(&expected_state, DType::F32, &Device::Cpu)?,
        };

        let mut layer_in = if train { input.clone() } else { input.detach() };
        let mut h_outs = Vec::with_capacity(self.config.num_layers * directions);

        for (layer_idx, layer_cells) in self.cells.chunks(directions).enumerate() {
            let mut dir_seqs = Vec::with_capacity(directions);
            for (reverse, cell) in layer_cells.iter().enumerate() {
                let state_idx = layer_idx * directions + reverse;
                let wh = if train {
                    cell.weight_hh.clone()
                } else {
                    cell.weight_hh.detach()
                };
                let bh = if train {
                    cell.bias_hh.clone()
                } else {
                    cell.bias_hh.detach()
                };
                let x_proj =
                    linear_forward(&layer_in, &cell.weight_ih, Some(&cell.bias_ih), train)?;
                let mut h = h0.narrow(0, state_idx, 1)?.squeeze(0)?;
                let mut steps = Vec::with_capacity(seq_len);
                for idx in 0..seq_len {
                    let t = if reverse == 1 { seq_len - 1 - idx } else { idx };
                    let gi = x_proj.narrow(1, t, 1)?.squeeze(1)?;
                    let gh = h.matmul(&wh.t()?)?.broadcast_add(&bh)?;
                    // 门序严格对齐 PyTorch：r / z / n，且隐侧偏置 b_hn 位于重置门内。
                    let gi_r = gi.narrow(1, 0, h_size)?;
                    let gi_z = gi.narrow(1, h_size, h_size)?;
                    let gi_n = gi.narrow(1, 2 * h_size, h_size)?;
                    let gh_r = gh.narrow(1, 0, h_size)?;
                    let gh_z = gh.narrow(1, h_size, h_size)?;
                    let gh_n = gh.narrow(1, 2 * h_size, h_size)?;
                    let r = sigmoid(&gi_r.add(&gh_r)?)?;
                    let z = sigmoid(&gi_z.add(&gh_z)?)?;
                    let n = gi_n.add(&r.mul(&gh_n)?)?.tanh()?;
                    let one_minus_z = z.affine(-1.0, 1.0)?;
                    h = one_minus_z.mul(&n)?.add(&z.mul(&h)?)?;
                    steps.push(h.clone());
                }
                if reverse == 1 {
                    steps.reverse();
                }
                dir_seqs.push(Tensor::stack(&steps, 1)?);
                h_outs.push(h);
            }
            let seq_out = if directions == 1 {
                dir_seqs.pop().unwrap()
            } else {
                let refs: Vec<&Tensor> = dir_seqs.iter().collect();
                Tensor::cat(&refs, 2)?
            };
            layer_in = if use_interlayer_dropout && layer_idx + 1 < self.config.num_layers {
                apply_dropout(&seq_out, &interlayer_masks[layer_idx], self.config.dropout)?
            } else {
                seq_out
            };
        }

        let hidden = Tensor::stack(&h_outs, 0)?;
        check_finite(&layer_in, "gru.sequence")?;
        check_finite(&hidden, "gru.hidden")?;
        Ok(GruOutput {
            sequence: layer_in,
            hidden,
        })
    }
}

fn require_shape(map: &NamedTensors, name: &str, expected: &[usize]) -> Result<Tensor> {
    let Some(tensor) = map.get(name) else {
        candle_core::bail!("缺少参数 {name}");
    };
    if tensor.dims() != expected {
        candle_core::bail!(
            "参数 {name} 形状 {:?} 与期望形状 {expected:?} 不符",
            tensor.dims()
        );
    }
    Ok(tensor.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, tol: f32, label: &str) {
        assert!(
            (a - b).abs() <= tol,
            "{label}: expected {b}, got {a} (diff={})",
            (a - b).abs()
        );
    }

    fn tensor_from_vec(values: Vec<f32>, shape: &[usize]) -> Tensor {
        Tensor::from_vec(values, shape, &Device::Cpu).unwrap()
    }

    fn make_lstm_params(input_size: usize, hidden_size: usize, num_layers: usize) -> NamedTensors {
        let mut m = NamedTensors::new();
        for l in 0..num_layers {
            let in_dim = if l == 0 { input_size } else { hidden_size };
            let fill = |n: usize, base: f32| -> Vec<f32> {
                (0..n)
                    .map(|i| base + ((i as f32 * 0.17 + l as f32 * 0.11).sin()) * 0.35)
                    .collect()
            };
            m.insert(
                format!("weight_ih_l{l}"),
                tensor_from_vec(
                    fill(4 * hidden_size * in_dim, 0.05),
                    &[4 * hidden_size, in_dim],
                ),
            );
            m.insert(
                format!("weight_hh_l{l}"),
                tensor_from_vec(
                    fill(4 * hidden_size * hidden_size, -0.04),
                    &[4 * hidden_size, hidden_size],
                ),
            );
            m.insert(
                format!("bias_ih_l{l}"),
                tensor_from_vec(fill(4 * hidden_size, 0.03), &[4 * hidden_size]),
            );
            m.insert(
                format!("bias_hh_l{l}"),
                tensor_from_vec(fill(4 * hidden_size, -0.02), &[4 * hidden_size]),
            );
        }
        m
    }

    fn make_gru_params(
        input_size: usize,
        hidden_size: usize,
        num_layers: usize,
        bidirectional: bool,
    ) -> NamedTensors {
        let mut m = NamedTensors::new();
        let dirs = if bidirectional { 2 } else { 1 };
        for l in 0..num_layers {
            let in_dim = if l == 0 {
                input_size
            } else {
                hidden_size * dirs
            };
            for d in 0..dirs {
                let suffix = if d == 1 { "_reverse" } else { "" };
                let seed = (l * 10 + d * 3) as f32;
                let fill = |n: usize, base: f32| -> Vec<f32> {
                    (0..n)
                        .map(|i| base + ((i as f32 * 0.19 + seed * 0.13).cos()) * 0.3)
                        .collect()
                };
                m.insert(
                    format!("weight_ih_l{l}{suffix}"),
                    tensor_from_vec(
                        fill(3 * hidden_size * in_dim, 0.04),
                        &[3 * hidden_size, in_dim],
                    ),
                );
                m.insert(
                    format!("weight_hh_l{l}{suffix}"),
                    tensor_from_vec(
                        fill(3 * hidden_size * hidden_size, -0.03),
                        &[3 * hidden_size, hidden_size],
                    ),
                );
                m.insert(
                    format!("bias_ih_l{l}{suffix}"),
                    tensor_from_vec(fill(3 * hidden_size, 0.08), &[3 * hidden_size]),
                );
                m.insert(
                    format!("bias_hh_l{l}{suffix}"),
                    tensor_from_vec(fill(3 * hidden_size, 0.25), &[3 * hidden_size]),
                );
            }
        }
        m
    }

    #[test]
    fn lstm_single_step_gate_order_and_warm_state() {
        let cfg = LstmConfig {
            input_size: 2,
            hidden_size: 1,
            num_layers: 1,
            dropout: 0.0,
        };
        let mut params = NamedTensors::new();
        params.insert(
            "weight_ih_l0".into(),
            tensor_from_vec(vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], &[4, 2]),
        );
        params.insert(
            "weight_hh_l0".into(),
            tensor_from_vec(vec![0.2, -0.1, 0.4, 0.3], &[4, 1]),
        );
        params.insert(
            "bias_ih_l0".into(),
            tensor_from_vec(vec![0.1, -0.2, 0.05, 0.15], &[4]),
        );
        params.insert(
            "bias_hh_l0".into(),
            tensor_from_vec(vec![-0.05, 0.1, 0.2, -0.1], &[4]),
        );
        let layer = LstmLayer::from_named(cfg, params).unwrap();
        let x = tensor_from_vec(vec![1.0, -0.5], &[1, 1, 2]);
        let h0 = tensor_from_vec(vec![0.3], &[1, 1, 1]);
        let c0 = tensor_from_vec(vec![-0.2], &[1, 1, 1]);
        let out = layer
            .forward(
                &x,
                Some(&LstmState {
                    hidden: h0,
                    cell: c0,
                }),
                false,
                &[],
            )
            .unwrap();
        let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
        let gi = [
            0.1 * 1.0 + 0.2 * -0.5 + 0.1,
            0.3 * 1.0 + 0.4 * -0.5 - 0.2,
            0.5 * 1.0 + 0.6 * -0.5 + 0.05,
            0.7 * 1.0 + 0.8 * -0.5 + 0.15,
        ];
        let gh = [
            0.2 * 0.3 - 0.05,
            -0.1 * 0.3 + 0.1,
            0.4 * 0.3 + 0.2,
            0.3 * 0.3 - 0.1,
        ];
        let i = sig(gi[0] + gh[0]);
        let f = sig(gi[1] + gh[1]);
        let g = (gi[2] + gh[2]).tanh();
        let o = sig(gi[3] + gh[3]);
        let c1 = f * -0.2 + i * g;
        let h1 = o * c1.tanh();
        approx_eq(
            out.cell.to_vec3::<f32>().unwrap()[0][0][0],
            c1,
            1e-6,
            "cell",
        );
        approx_eq(
            out.hidden.to_vec3::<f32>().unwrap()[0][0][0],
            h1,
            1e-6,
            "hidden",
        );
        approx_eq(
            out.sequence.to_vec3::<f32>().unwrap()[0][0][0],
            h1,
            1e-6,
            "sequence",
        );
    }

    #[test]
    fn gru_candidate_bias_is_gated_by_reset() {
        let cfg = GruConfig {
            input_size: 2,
            hidden_size: 1,
            num_layers: 1,
            dropout: 0.0,
            bidirectional: false,
        };
        let mut params = NamedTensors::new();
        params.insert(
            "weight_ih_l0".into(),
            tensor_from_vec(vec![0.2, -0.1, 0.3, 0.4, -0.2, 0.5], &[3, 2]),
        );
        params.insert(
            "weight_hh_l0".into(),
            tensor_from_vec(vec![0.1, -0.3, 0.6], &[3, 1]),
        );
        params.insert(
            "bias_ih_l0".into(),
            tensor_from_vec(vec![0.05, -0.1, 0.15], &[3]),
        );
        // 显著非零的 bias_hh_n，如果漏放进重置门内结果会明显偏离。
        params.insert(
            "bias_hh_l0".into(),
            tensor_from_vec(vec![-0.2, 0.1, 0.9], &[3]),
        );
        let layer = GruLayer::from_named(cfg, params).unwrap();
        let x = tensor_from_vec(vec![0.7, -0.4], &[1, 1, 2]);
        let h0 = tensor_from_vec(vec![0.5], &[1, 1, 1]);
        let out = layer.forward(&x, Some(&h0), false, &[]).unwrap();
        let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
        let gi = [
            0.2 * 0.7 - 0.1 * -0.4 + 0.05,
            0.3 * 0.7 + 0.4 * -0.4 - 0.1,
            -0.2 * 0.7 + 0.5 * -0.4 + 0.15,
        ];
        let gh = [0.1 * 0.5 - 0.2, -0.3 * 0.5 + 0.1, 0.6 * 0.5 + 0.9];
        let r = sig(gi[0] + gh[0]);
        let z = sig(gi[1] + gh[1]);
        let n = (gi[2] + r * gh[2]).tanh();
        let h1 = (1.0 - z) * n + z * 0.5;
        approx_eq(
            out.hidden.to_vec3::<f32>().unwrap()[0][0][0],
            h1,
            1e-6,
            "gru hidden",
        );
        approx_eq(
            out.sequence.to_vec3::<f32>().unwrap()[0][0][0],
            h1,
            1e-6,
            "gru seq",
        );
    }

    #[test]
    fn lstm_stacked_dropout_and_autograd_match_finite_diff() {
        let cfg = LstmConfig {
            input_size: 3,
            hidden_size: 2,
            num_layers: 2,
            dropout: 0.25,
        };
        let layer = LstmLayer::from_named(cfg.clone(), make_lstm_params(3, 2, 2)).unwrap();
        let x_data: Vec<f32> = (0..18).map(|i| (i as f32 * 0.31).sin() * 0.5).collect();
        let x = Var::from_tensor(&tensor_from_vec(x_data.clone(), &[2, 3, 3])).unwrap();
        let mask = mask_from_bool_3d(&[
            vec![vec![true, false], vec![false, true], vec![true, true]],
            vec![vec![true, true], vec![true, false], vec![false, true]],
        ])
        .unwrap();
        let train_out = layer
            .forward(x.as_tensor(), None, true, std::slice::from_ref(&mask))
            .unwrap();
        let eval_out = layer.forward(x.as_tensor(), None, false, &[]).unwrap();
        assert_ne!(
            train_out.sequence.to_vec3::<f32>().unwrap(),
            eval_out.sequence.to_vec3::<f32>().unwrap()
        );
        let loss = train_out.sequence.sqr().unwrap().mean_all().unwrap();
        let grads = loss.backward().unwrap();
        let grad_x = grads.get(x.as_tensor()).unwrap().to_vec3::<f32>().unwrap();
        let eps = 1e-3_f32;
        let eval_loss = |vals: &[f32]| -> f32 {
            let t = tensor_from_vec(vals.to_vec(), &[2, 3, 3]);
            layer
                .forward(&t, None, true, std::slice::from_ref(&mask))
                .unwrap()
                .sequence
                .sqr()
                .unwrap()
                .mean_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };
        for idx in 0..x_data.len() {
            let mut plus = x_data.clone();
            let mut minus = x_data.clone();
            plus[idx] += eps;
            minus[idx] -= eps;
            let fd = (eval_loss(&plus) - eval_loss(&minus)) / (2.0 * eps);
            let b = idx / 9;
            let s = (idx % 9) / 3;
            let d = idx % 3;
            approx_eq(
                grad_x[b][s][d],
                fd,
                5e-4,
                &format!("lstm grad_x[{b}][{s}][{d}]"),
            );
        }
        for name in layer.parameters().keys() {
            assert!(
                grads.get(&layer.parameters()[name]).is_some(),
                "missing grad for {name}"
            );
        }
    }

    #[test]
    fn gru_bidirectional_dropout_and_autograd_match_finite_diff() {
        let cfg = GruConfig {
            input_size: 3,
            hidden_size: 2,
            num_layers: 2,
            dropout: 0.25,
            bidirectional: true,
        };
        let layer = GruLayer::from_named(cfg, make_gru_params(3, 2, 2, true)).unwrap();
        let x_data: Vec<f32> = (0..18).map(|i| (i as f32 * 0.27).cos() * 0.4).collect();
        let x = Var::from_tensor(&tensor_from_vec(x_data.clone(), &[2, 3, 3])).unwrap();
        let mask = mask_from_bool_3d(&[
            vec![
                vec![true, false, true, true],
                vec![false, true, true, false],
                vec![true, true, false, true],
            ],
            vec![
                vec![true, true, false, true],
                vec![true, false, true, true],
                vec![false, true, true, false],
            ],
        ])
        .unwrap();
        let out = layer
            .forward(x.as_tensor(), None, true, std::slice::from_ref(&mask))
            .unwrap();
        assert_eq!(out.sequence.dims(), &[2, 3, 4]);
        assert_eq!(out.hidden.dims(), &[4, 2, 2]);
        let loss = out.sequence.sqr().unwrap().mean_all().unwrap();
        let grads = loss.backward().unwrap();
        let grad_x = grads.get(x.as_tensor()).unwrap().to_vec3::<f32>().unwrap();
        let eps = 1e-3_f32;
        let eval_loss = |vals: &[f32]| -> f32 {
            let t = tensor_from_vec(vals.to_vec(), &[2, 3, 3]);
            layer
                .forward(&t, None, true, std::slice::from_ref(&mask))
                .unwrap()
                .sequence
                .sqr()
                .unwrap()
                .mean_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };
        for idx in 0..x_data.len() {
            let mut plus = x_data.clone();
            let mut minus = x_data.clone();
            plus[idx] += eps;
            minus[idx] -= eps;
            let fd = (eval_loss(&plus) - eval_loss(&minus)) / (2.0 * eps);
            let b = idx / 9;
            let s = (idx % 9) / 3;
            let d = idx % 3;
            approx_eq(
                grad_x[b][s][d],
                fd,
                5e-4,
                &format!("gru grad_x[{b}][{s}][{d}]"),
            );
        }
        for name in layer.parameters().keys() {
            assert!(
                grads.get(&layer.parameters()[name]).is_some(),
                "missing grad for {name}"
            );
        }
    }

    #[test]
    fn rejects_bad_input_width_and_missing_param() {
        let cfg = LstmConfig {
            input_size: 3,
            hidden_size: 2,
            num_layers: 1,
            dropout: 0.0,
        };
        let mut params = make_lstm_params(3, 2, 1);
        let layer = LstmLayer::from_named(cfg.clone(), params.clone()).unwrap();
        let bad_x = tensor_from_vec(vec![0.0; 12], &[2, 3, 2]);
        assert!(layer.forward(&bad_x, None, false, &[]).is_err());
        params.remove("weight_ih_l0");
        assert!(LstmLayer::from_named(cfg, params).is_err());
    }
}
