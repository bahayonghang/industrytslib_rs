//! 小波与频域预测模型原生 Adam 训练器（实测匹配 PyTorch 2.15.0 复数 Adam 实/虚部独立二阶矩）与参考分派。

use std::collections::{BTreeMap, BTreeSet};

use candle_core::{Device, Tensor, Var};
use its_core::RunContext;
use its_models::frequency::{
    FREQMOE_ID, FreqMoE, FreqMoEConfig, FrequencyError, FrequencyErrorKind, FrequencyModel,
    InitSpec, MTWAVEMOE_ID, NamedTensors, WAVEFORM_ID, WAVEFORM_SHARED_ID, WAVEMOE_ID, WPMIXER_ID,
    WPMixer, WPMixerConfig, WaveForM, WaveForMConfig, WaveMoe, WaveMoeConfig, WaveMoeOutput,
};
use serde_json::{Value, json};

pub mod reference;

fn c_err(origin: &str, field: &str, e: candle_core::Error) -> FrequencyError {
    FrequencyError::new(FrequencyErrorKind::Tensor, field, origin, e.to_string())
}

fn population_mean_std(slice: &[f64], origin: &str) -> Result<(f64, f64), FrequencyError> {
    if slice.is_empty() {
        return Err(FrequencyError::new(
            FrequencyErrorKind::InvalidConfig,
            "values",
            origin,
            "训练切片不能为空",
        ));
    }
    let n = slice.len() as f64;
    let mean = slice.iter().copied().sum::<f64>() / n;
    let var = slice.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let std = var.sqrt();
    if !std.is_finite() || std == 0.0 {
        return Err(FrequencyError::new(
            FrequencyErrorKind::InvalidConfig,
            "values",
            origin,
            "训练段方差为零或非有限",
        ));
    }
    Ok((mean, std))
}

fn build_windows_from_series(
    norm: &[f64],
    seq_len: usize,
    pred_len: usize,
    channels: usize,
    seed_offset: f64,
    origin: &str,
) -> Result<(Vec<Vec<Vec<f32>>>, Vec<Vec<Vec<f32>>>), FrequencyError> {
    if seq_len == 0 || pred_len == 0 || channels == 0 {
        return Err(FrequencyError::new(
            FrequencyErrorKind::InvalidConfig,
            "window",
            origin,
            "seq_len、pred_len 与 channels 必须大于 0",
        ));
    }
    let total = norm.len();
    let window_span = seq_len.checked_add(pred_len).ok_or_else(|| {
        FrequencyError::new(
            FrequencyErrorKind::InvalidConfig,
            "window",
            origin,
            "seq_len + pred_len 溢出",
        )
    })?;
    if total < window_span {
        return Err(FrequencyError::new(
            FrequencyErrorKind::InvalidInput,
            "values",
            origin,
            format!("序列长度 {total} 小于 seq_len + pred_len = {window_span}"),
        ));
    }
    let mut mc = Vec::with_capacity(total);
    for t in 0..total {
        let mut row = Vec::with_capacity(channels);
        for c in 0..channels {
            if c == 0 {
                row.push(norm[t] as f32);
            } else {
                let lag = if t >= c {
                    norm[(t - c) % total]
                } else {
                    norm[0]
                };
                let val = 0.75 * lag
                    + 0.25 * (0.31 * ((t + 1) as f64) + 0.9 * (c as f64) + seed_offset).sin();
                row.push(val as f32);
            }
        }
        mc.push(row);
    }
    let max_start = total - window_span;
    let mut xs = Vec::with_capacity(max_start + 1);
    let mut ys = Vec::with_capacity(max_start + 1);
    for s in 0..=max_start {
        xs.push(mc[s..s + seq_len].to_vec());
        ys.push(mc[s + seq_len..s + seq_len + pred_len].to_vec());
    }
    Ok((xs, ys))
}

fn slice_batch_tensor(
    windows: &[Vec<Vec<f32>>],
    indices: &[usize],
    width: usize,
    origin: &str,
) -> Result<Tensor, FrequencyError> {
    if indices.is_empty() || windows.is_empty() {
        return Err(FrequencyError::new(
            FrequencyErrorKind::InvalidInput,
            "indices",
            origin,
            "切片索引或窗口集合不能为空",
        ));
    }
    let batch = indices.len();
    let seq_len = windows[0].len();
    let mut flat = Vec::with_capacity(batch * seq_len * width);
    for &idx in indices {
        let win = windows.get(idx).ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "indices",
                origin,
                format!("窗口索引 {idx} 越界（总数 {}）", windows.len()),
            )
        })?;
        for row in win {
            if row.len() < width {
                return Err(FrequencyError::new(
                    FrequencyErrorKind::InvalidInput,
                    "width",
                    origin,
                    format!("窗口列数 {} 小于请求宽度 {width}", row.len()),
                ));
            }
            flat.extend_from_slice(&row[..width]);
        }
    }
    Tensor::from_vec(flat, (batch, seq_len, width), &Device::Cpu)
        .map_err(|e| c_err(origin, "batch_tensor", e))
}

/// 精确复现 PyTorch `torch.optim.Adam`：实测 PyTorch 2.15.0 对 `torch.cfloat` 参数的
/// `exp_avg_sq` 亦为复数张量（实部与虚部各自独立累加 `g_re^2` / `g_im^2`）。
#[derive(Clone, Debug)]
pub struct AdamOptimizer {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    steps: BTreeMap<String, usize>,
    m: BTreeMap<String, Vec<f32>>,
    v: BTreeMap<String, Vec<f32>>,
}

impl AdamOptimizer {
    pub fn new(lr: f64) -> Self {
        Self::with_eps(lr, 1e-8)
    }

    pub fn with_eps(lr: f64, eps: f64) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps,
            steps: BTreeMap::new(),
            m: BTreeMap::new(),
            v: BTreeMap::new(),
        }
    }

    pub fn step(
        &mut self,
        params: &NamedTensors,
        grads: &BTreeMap<String, Tensor>,
        _complex_bases: &BTreeSet<String>,
        origin: &str,
    ) -> Result<NamedTensors, FrequencyError> {
        let mut updated = NamedTensors::new();
        for (k, p) in params {
            let Some(g) = grads.get(k) else {
                updated.insert(k.clone(), p.detach());
                continue;
            };
            let st = self.steps.entry(k.clone()).or_insert(0);
            *st += 1;
            let bc1 = 1.0 - self.beta1.powi(*st as i32);
            let bc2 = 1.0 - self.beta2.powi(*st as i32);
            let step_size = self.lr / bc1;
            let sqrt_bc2 = bc2.sqrt();
            let mut val = p
                .detach()
                .contiguous()
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| c_err(origin, k, e))?;
            let gv = g
                .detach()
                .contiguous()
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| c_err(origin, k, e))?;
            let mv = self
                .m
                .entry(k.clone())
                .or_insert_with(|| vec![0.0_f32; val.len()]);
            let vv = self
                .v
                .entry(k.clone())
                .or_insert_with(|| vec![0.0_f32; val.len()]);
            let b1 = self.beta1;
            let b2 = self.beta2;
            let one_b1 = 1.0 - b1;
            let one_b2 = 1.0 - b2;
            for j in 0..val.len() {
                let gj = gv[j] as f64;
                mv[j] = (b1 * mv[j] as f64 + one_b1 * gj) as f32;
                vv[j] = (b2 * vv[j] as f64 + one_b2 * gj * gj) as f32;
                let denom = (vv[j] as f64).sqrt() / sqrt_bc2 + self.eps;
                val[j] = (val[j] as f64 - step_size * (mv[j] as f64) / denom) as f32;
            }
            updated.insert(
                k.clone(),
                Tensor::from_vec(val, p.dims(), &Device::Cpu).map_err(|e| c_err(origin, k, e))?,
            );
        }
        Ok(updated)
    }
}

fn tensor_l2_f64(t: &Tensor, origin: &str, key: &str) -> Result<f64, FrequencyError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|c| c.flatten_all())
        .and_then(|c| c.to_vec1::<f32>())
        .map_err(|e| c_err(origin, key, e))?;
    let sq: f64 = vals.into_iter().map(|v| (v as f64) * (v as f64)).sum();
    Ok(sq.sqrt())
}

fn tensor_to_json(t: &Tensor, origin: &str, key: &str) -> Result<Value, FrequencyError> {
    let shape = t.dims().to_vec();
    let vals = t
        .detach()
        .contiguous()
        .and_then(|c| c.flatten_all())
        .and_then(|c| c.to_vec1::<f32>())
        .map_err(|e| c_err(origin, key, e))?;
    fn nest(data: &[f32], shape: &[usize]) -> Value {
        if shape.is_empty() {
            return json!(data[0] as f64);
        }
        if shape.len() == 1 {
            return Value::Array(data.iter().map(|&v| json!(v as f64)).collect());
        }
        let stride: usize = shape[1..].iter().product();
        Value::Array(
            (0..shape[0])
                .map(|i| nest(&data[i * stride..(i + 1) * stride], &shape[1..]))
                .collect(),
        )
    }
    Ok(nest(&vals, &shape))
}

fn mse_loss(pred: &Tensor, target: &Tensor, origin: &str) -> Result<Tensor, FrequencyError> {
    pred.sub(target)
        .and_then(|d| d.sqr())
        .and_then(|s| s.mean_all())
        .map_err(|e| c_err(origin, "mse_loss", e))
}

fn metrics_mae_rmse(
    pred: &Tensor,
    target: &Tensor,
    origin: &str,
) -> Result<(f64, f64), FrequencyError> {
    let pv = pred
        .detach()
        .contiguous()
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| c_err(origin, "pred", e))?;
    let tv = target
        .detach()
        .contiguous()
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| c_err(origin, "target", e))?;
    let n = pv.len() as f64;
    let mut abs_sum = 0.0_f64;
    let mut sq_sum = 0.0_f64;
    for (p, t) in pv.into_iter().zip(tv.into_iter()) {
        let d = (p - t) as f64;
        abs_sum += d.abs();
        sq_sum += d * d;
    }
    Ok((abs_sum / n, (sq_sum / n).sqrt()))
}

fn key_weights_json(id: &str, params: &NamedTensors) -> Result<Value, FrequencyError> {
    let mut obj = serde_json::Map::new();
    let keys: &[&str] = match id {
        FREQMOE_ID => &[
            "moe.band_boundaries",
            "moe.gating_network.2.weight",
            "blocks.0.freq_upsampler.weight.real",
            "blocks.0.freq_upsampler.weight.imag",
            "blocks.0.freq_upsampler.bias.real",
            "blocks.0.freq_upsampler.bias.imag",
        ],
        WAVEFORM_ID | WAVEFORM_SHARED_ID => &[
            "_graph_constructor._embedding1.weight",
            "projection.weight",
            "projection.bias",
        ],
        WAVEMOE_ID | MTWAVEMOE_ID => &[
            "revin_layer.affine_weight",
            "revin_layer.affine_bias",
            "moe.gate.to_gates.weight",
            "output_proj.weight",
            "output_proj.bias",
        ],
        WPMIXER_ID => &[
            "wpmixerCore.resolutionBranch.0.patch_embedding_layer.weight",
            "wpmixerCore.resolutionBranch.0.patch_embedding_layer.bias",
            "wpmixerCore.resolutionBranch.0.head.1.weight",
        ],
        _ => {
            return Err(FrequencyError::new(
                FrequencyErrorKind::InvalidConfig,
                "id",
                id,
                "未知模型",
            ));
        }
    };
    for &k in keys {
        let t = params.get(k).ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::IncompatibleCheckpoint,
                k,
                id,
                "缺少关键权重",
            )
        })?;
        obj.insert(k.into(), tensor_to_json(t, id, k)?);
    }
    Ok(Value::Object(obj))
}

fn rebuild_model(
    id: &str,
    config_json: &Value,
    params: &NamedTensors,
    f32_buf: &NamedTensors,
    i64_buf: &BTreeMap<String, i64>,
) -> Result<FrequencyModel, FrequencyError> {
    match id {
        FREQMOE_ID => {
            let cfg: FreqMoEConfig = serde_json::from_value(config_json.clone()).map_err(|e| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidConfig,
                    "config",
                    id,
                    e.to_string(),
                )
            })?;
            Ok(FrequencyModel::FreqMoE(FreqMoE::from_state(cfg, params)?))
        }
        WAVEFORM_ID | WAVEFORM_SHARED_ID => {
            let mut cfg: WaveForMConfig =
                serde_json::from_value(config_json.clone()).map_err(|e| {
                    FrequencyError::new(
                        FrequencyErrorKind::InvalidConfig,
                        "config",
                        id,
                        e.to_string(),
                    )
                })?;
            cfg.shared_adjacency = id == WAVEFORM_SHARED_ID;
            Ok(FrequencyModel::WaveForM(WaveForM::from_state(
                cfg,
                params,
                Some(f32_buf),
            )?))
        }
        WAVEMOE_ID | MTWAVEMOE_ID => {
            let mut cfg: WaveMoeConfig =
                serde_json::from_value(config_json.clone()).map_err(|e| {
                    FrequencyError::new(
                        FrequencyErrorKind::InvalidConfig,
                        "config",
                        id,
                        e.to_string(),
                    )
                })?;
            cfg.is_mt = id == MTWAVEMOE_ID;
            Ok(FrequencyModel::WaveMOE(WaveMoe::from_state(
                cfg,
                params,
                Some(f32_buf),
            )?))
        }
        WPMIXER_ID => {
            let cfg: WPMixerConfig = serde_json::from_value(config_json.clone()).map_err(|e| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidConfig,
                    "config",
                    id,
                    e.to_string(),
                )
            })?;
            Ok(FrequencyModel::WPMixer(WPMixer::from_state(
                cfg, params, f32_buf, i64_buf,
            )?))
        }
        other => Err(FrequencyError::new(
            FrequencyErrorKind::InvalidConfig,
            "id",
            other,
            "未知模型",
        )),
    }
}

pub(crate) fn parse_init_spec(inputs: &Value, origin: &str) -> Result<InitSpec, FrequencyError> {
    match inputs.get("init_spec") {
        Some(v) => {
            let spec: InitSpec = serde_json::from_value(v.clone()).map_err(|e| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidConfig,
                    "init_spec",
                    origin,
                    e.to_string(),
                )
            })?;
            spec.validate(origin)?;
            Ok(spec)
        }
        None => Ok(InitSpec::default()),
    }
}

fn init_model(
    id: &str,
    config_json: &Value,
    seed: u64,
    spec: &InitSpec,
) -> Result<FrequencyModel, FrequencyError> {
    match id {
        FREQMOE_ID => {
            let cfg: FreqMoEConfig = serde_json::from_value(config_json.clone()).map_err(|e| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidConfig,
                    "config",
                    id,
                    e.to_string(),
                )
            })?;
            Ok(FrequencyModel::FreqMoE(FreqMoE::from_init_spec(
                cfg, seed, spec,
            )?))
        }
        WAVEFORM_ID | WAVEFORM_SHARED_ID => {
            let mut cfg: WaveForMConfig =
                serde_json::from_value(config_json.clone()).map_err(|e| {
                    FrequencyError::new(
                        FrequencyErrorKind::InvalidConfig,
                        "config",
                        id,
                        e.to_string(),
                    )
                })?;
            cfg.shared_adjacency = id == WAVEFORM_SHARED_ID;
            Ok(FrequencyModel::WaveForM(WaveForM::from_init_spec(
                cfg, seed, spec,
            )?))
        }
        WAVEMOE_ID | MTWAVEMOE_ID => {
            let mut cfg: WaveMoeConfig =
                serde_json::from_value(config_json.clone()).map_err(|e| {
                    FrequencyError::new(
                        FrequencyErrorKind::InvalidConfig,
                        "config",
                        id,
                        e.to_string(),
                    )
                })?;
            cfg.is_mt = id == MTWAVEMOE_ID;
            Ok(FrequencyModel::WaveMOE(WaveMoe::from_init_spec(
                cfg, seed, spec,
            )?))
        }
        WPMIXER_ID => {
            let cfg: WPMixerConfig = serde_json::from_value(config_json.clone()).map_err(|e| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidConfig,
                    "config",
                    id,
                    e.to_string(),
                )
            })?;
            Ok(FrequencyModel::WPMixer(WPMixer::from_init_spec(
                cfg, seed, spec,
            )?))
        }
        other => Err(FrequencyError::new(
            FrequencyErrorKind::InvalidConfig,
            "id",
            other,
            "未知模型",
        )),
    }
}

fn params_to_vars(
    params: &NamedTensors,
    origin: &str,
) -> Result<(BTreeMap<String, Var>, NamedTensors), FrequencyError> {
    let mut vars = BTreeMap::new();
    let mut tensors = NamedTensors::new();
    for (k, t) in params {
        let v = Var::from_tensor(&t.detach()).map_err(|e| c_err(origin, k, e))?;
        tensors.insert(k.clone(), v.as_tensor().clone());
        vars.insert(k.clone(), v);
    }
    Ok((vars, tensors))
}

fn forward_model(
    model: &mut FrequencyModel,
    x: &Tensor,
    train: bool,
    routing: Option<&Tensor>,
) -> Result<(Tensor, Option<(Tensor, Tensor)>), FrequencyError> {
    match model {
        FrequencyModel::FreqMoE(m) => {
            let (out, _, _, _) = m.forward(x)?;
            Ok((out, None))
        }
        FrequencyModel::WaveForM(m) => Ok((m.forward(x)?, None)),
        FrequencyModel::WaveMOE(m) => match m.forward(x, train, routing)? {
            WaveMoeOutput::Single(t) => Ok((t, None)),
            WaveMoeOutput::Dual {
                main_part,
                extra_out,
                ..
            } => {
                let cat = Tensor::cat(&[&main_part, &extra_out], 2)
                    .map_err(|e| c_err(m.config.model_id(), "dual_cat", e))?;
                Ok((cat, Some((main_part, extra_out))))
            }
        },
        FrequencyModel::WPMixer(m) => Ok((m.forward(x, train)?, None)),
    }
}

fn parse_f32_tensor(v: &Value, field: &str, origin: &str) -> Result<Tensor, FrequencyError> {
    fn gather(
        v: &Value,
        shape: &mut Vec<usize>,
        data: &mut Vec<f32>,
        depth: usize,
    ) -> Result<(), String> {
        match v {
            Value::Array(arr) => {
                if shape.len() == depth {
                    shape.push(arr.len());
                } else if shape[depth] != arr.len() {
                    return Err("锯齿数组".into());
                }
                for item in arr {
                    gather(item, shape, data, depth + 1)?;
                }
                Ok(())
            }
            Value::Number(n) => {
                let x = n.as_f64().ok_or_else(|| "非有限数字".to_owned())?;
                if !x.is_finite() {
                    return Err("非有限数字".into());
                }
                data.push(x as f32);
                Ok(())
            }
            _ => Err("张量元素类型非法".into()),
        }
    }
    let mut shape = Vec::new();
    let mut data = Vec::new();
    gather(v, &mut shape, &mut data, 0)
        .map_err(|r| FrequencyError::new(FrequencyErrorKind::InvalidInput, field, origin, r))?;
    Tensor::from_vec(data, shape.as_slice(), &Device::Cpu).map_err(|e| c_err(origin, field, e))
}

fn parse_usize_vec(v: &Value, field: &str, origin: &str) -> Result<Vec<usize>, FrequencyError> {
    let arr = v.as_array().ok_or_else(|| {
        FrequencyError::new(
            FrequencyErrorKind::InvalidInput,
            field,
            origin,
            "期望整数数组",
        )
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let u = item.as_u64().ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                field,
                origin,
                "期望非负整数",
            )
        })?;
        out.push(u as usize);
    }
    Ok(out)
}

pub fn run_train_branch(
    id: &str,
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, FrequencyError> {
    ctx.check().map_err(FrequencyError::from)?;
    let cfg_json = inputs.get("config").ok_or_else(|| {
        FrequencyError::new(
            FrequencyErrorKind::InvalidInput,
            "config",
            id,
            "缺少 config",
        )
    })?;
    let seed = inputs
        .get("init_seed")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "init_seed",
                id,
                "缺少 init_seed",
            )
        })?;
    let values: Vec<f64> = inputs
        .get("values")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "values",
                id,
                "缺少 values",
            )
        })?
        .iter()
        .map(|v| {
            v.as_f64().ok_or_else(|| {
                FrequencyError::new(FrequencyErrorKind::InvalidInput, "values", id, "非有限数值")
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let train_end = match inputs.get("train_end") {
        Some(v) => v.as_u64().ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "train_end",
                id,
                "train_end 期望正整数",
            )
        })? as usize,
        None => 48,
    };
    if train_end == 0 || train_end > values.len() {
        return Err(FrequencyError::new(
            FrequencyErrorKind::InvalidInput,
            "train_end",
            id,
            format!("train_end={train_end} 越界（序列长度 {}）", values.len()),
        ));
    }
    let seq_len = inputs
        .get("seq_len")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "seq_len",
                id,
                "缺少 seq_len",
            )
        })? as usize;
    let pred_len = inputs
        .get("pred_len")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "pred_len",
                id,
                "缺少 pred_len",
            )
        })? as usize;
    let in_width = inputs
        .get("in_width")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "in_width",
                id,
                "缺少 in_width",
            )
        })? as usize;
    let c_out = inputs.get("c_out").and_then(Value::as_u64).ok_or_else(|| {
        FrequencyError::new(FrequencyErrorKind::InvalidInput, "c_out", id, "缺少 c_out")
    })? as usize;
    let epochs = inputs
        .get("epochs")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "epochs",
                id,
                "缺少 epochs",
            )
        })? as usize;
    if epochs == 0 {
        return Err(FrequencyError::new(
            FrequencyErrorKind::InvalidConfig,
            "epochs",
            id,
            "epochs 必须大于 0",
        ));
    }
    let batch_size = inputs
        .get("batch_size")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "batch_size",
                id,
                "缺少 batch_size",
            )
        })? as usize;
    if batch_size == 0 {
        return Err(FrequencyError::new(
            FrequencyErrorKind::InvalidConfig,
            "batch_size",
            id,
            "batch_size 必须大于 0",
        ));
    }
    let lr = inputs.get("lr").and_then(Value::as_f64).ok_or_else(|| {
        FrequencyError::new(FrequencyErrorKind::InvalidInput, "lr", id, "缺少 lr")
    })?;
    let missing_key = inputs
        .get("missing_key")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "missing_key",
                id,
                "缺少 missing_key",
            )
        })?;

    let train_idx = parse_usize_vec(
        inputs.get("train_idx").ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "train_idx",
                id,
                "缺少 train_idx",
            )
        })?,
        "train_idx",
        id,
    )?;
    let val_idx = parse_usize_vec(
        inputs.get("val_idx").ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "val_idx",
                id,
                "缺少 val_idx",
            )
        })?,
        "val_idx",
        id,
    )?;
    let test_idx = parse_usize_vec(
        inputs.get("test_idx").ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "test_idx",
                id,
                "缺少 test_idx",
            )
        })?,
        "test_idx",
        id,
    )?;
    let routing_table = inputs.get("routing_probs").and_then(Value::as_object);
    let is_dual = matches!(id, WAVEMOE_ID | MTWAVEMOE_ID);
    let is_wpmixer = id == WPMIXER_ID;
    let dual_split = if is_dual {
        let split = cfg_json
            .get("in_channels")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidConfig,
                    "in_channels",
                    id,
                    "双输出模型缺少有效整数 in_channels",
                )
            })? as usize;
        if split == 0 || split > c_out {
            return Err(FrequencyError::new(
                FrequencyErrorKind::InvalidConfig,
                "in_channels",
                id,
                format!("in_channels={split} 超出 c_out={c_out}"),
            ));
        }
        split
    } else {
        0
    };

    let (mean, scale) = population_mean_std(&values[..train_end], id)?;
    let norm: Vec<f64> = values.iter().map(|v| (v - mean) / scale).collect();
    let (xs_all, ys_all) =
        build_windows_from_series(&norm, seq_len, pred_len, in_width.max(c_out), 0.13, id)?;

    let init_spec = parse_init_spec(inputs, id)?;
    let adam_eps = match inputs.get("adam_eps") {
        Some(v) => v.as_f64().ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::InvalidConfig,
                "adam_eps",
                id,
                "adam_eps 期望正有限浮点值",
            )
        })?,
        None => 1e-8,
    };
    if !adam_eps.is_finite() || adam_eps <= 0.0 {
        return Err(FrequencyError::new(
            FrequencyErrorKind::InvalidConfig,
            "adam_eps",
            id,
            "adam_eps 须为正有限值",
        ));
    }
    let mut model = init_model(id, cfg_json, seed, &init_spec)?;
    let complex_bases = model.complex_bases();
    let init_sha = model.weights_sha256()?;
    let mut opt = AdamOptimizer::with_eps(lr, adam_eps);

    let mut batch_losses = Vec::new();
    let mut first_pred = Value::Null;
    let mut input_grad = Value::Null;
    let mut first_grad_l2 = serde_json::Map::new();
    let mut first_updated_l2 = serde_json::Map::new();
    let mut key_updated = Value::Null;
    let mut val_maes = Vec::new();
    let mut val_rmses = Vec::new();
    let mut best_rmse = f64::INFINITY;
    let mut best_model: Option<FrequencyModel> = None;
    let mut selected_epoch = 1usize;
    let mut step = 0usize;

    for epoch in 1..=epochs {
        ctx.check().map_err(FrequencyError::from)?;
        for chunk in train_idx.chunks(batch_size) {
            ctx.check().map_err(FrequencyError::from)?;
            let step_key = format!("{id}.train.{seed}.s{step}");
            let x_raw = slice_batch_tensor(&xs_all, chunk, in_width, id)?;
            let y_t = slice_batch_tensor(&ys_all, chunk, c_out, id)?;
            let routing_opt = match routing_table.and_then(|m| m.get(&step_key)) {
                Some(v) => Some(parse_f32_tensor(v, "routing_probs", id)?),
                None => None,
            };

            let cur_params = model.named_parameters();
            let (vars, var_tensors) = params_to_vars(&cur_params, id)?;
            let mut step_model = rebuild_model(
                id,
                cfg_json,
                &var_tensors,
                &model.f32_buffers(),
                &model.i64_buffers(),
            )?;

            let x_var = if step == 0 {
                Some(Var::from_tensor(&x_raw).map_err(|e| c_err(id, "x_var", e))?)
            } else {
                None
            };
            let x_in = x_var.as_ref().map_or(&x_raw, |v| v.as_tensor());
            let (pred_cat, dual_pair) =
                forward_model(&mut step_model, x_in, true, routing_opt.as_ref())?;
            let loss = if let Some((ref main_p, ref extra_p)) = dual_pair {
                let y_main = y_t
                    .narrow(2, 0, dual_split)
                    .map_err(|e| c_err(id, "y_main", e))?;
                let y_extra = y_t
                    .narrow(2, dual_split, c_out - dual_split)
                    .map_err(|e| c_err(id, "y_extra", e))?;
                mse_loss(main_p, &y_main, id)?
                    .add(&mse_loss(extra_p, &y_extra, id)?)
                    .map_err(|e| c_err(id, "loss_sum", e))?
            } else {
                mse_loss(&pred_cat, &y_t, id)?
            };
            let loss_val = loss.to_scalar::<f32>().map_err(|e| c_err(id, "loss", e))?;
            if !loss_val.is_finite() {
                return Err(FrequencyError::new(
                    FrequencyErrorKind::Tensor,
                    "loss",
                    id,
                    "损失出现非有限值",
                ));
            }
            let grads_store = loss.backward().map_err(|e| c_err(id, "backward", e))?;
            let mut grad_map = BTreeMap::new();
            for (k, v) in &vars {
                if let Some(g) = grads_store.get(v.as_tensor()) {
                    grad_map.insert(k.clone(), g.detach());
                }
            }
            let next_params = opt.step(&cur_params, &grad_map, &complex_bases, id)?;

            if step == 0 {
                first_pred = if let Some((ref mp, ref ep)) = dual_pair {
                    json!([
                        tensor_to_json(mp, id, "main")?,
                        tensor_to_json(ep, id, "extra")?
                    ])
                } else {
                    tensor_to_json(&pred_cat, id, "first_pred")?
                };
                let ig = grads_store
                    .get(x_var.as_ref().expect("step 0 x_var").as_tensor())
                    .ok_or_else(|| {
                        FrequencyError::new(
                            FrequencyErrorKind::Tensor,
                            "input_gradient",
                            id,
                            "缺少输入梯度",
                        )
                    })?;
                input_grad = tensor_to_json(ig, id, "input_gradient")?;
                for k in cur_params.keys() {
                    let g_l2 = match grad_map.get(k) {
                        Some(g) => tensor_l2_f64(g, id, k)?,
                        None => 0.0,
                    };
                    first_grad_l2.insert(k.clone(), json!(g_l2));
                    first_updated_l2
                        .insert(k.clone(), json!(tensor_l2_f64(&next_params[k], id, k)?));
                }
                key_updated = key_weights_json(id, &next_params)?;
            }

            model = rebuild_model(
                id,
                cfg_json,
                &next_params,
                &step_model.f32_buffers(),
                &step_model.i64_buffers(),
            )?;
            batch_losses.push(loss_val as f64);
            step += 1;
        }

        let vx = slice_batch_tensor(&xs_all, &val_idx, in_width, id)?;
        let vy = slice_batch_tensor(&ys_all, &val_idx, c_out, id)?;
        let vkey = format!("{id}.val.{seed}.e{epoch}");
        let v_routing = match routing_table.and_then(|m| m.get(&vkey)) {
            Some(v) => Some(parse_f32_tensor(v, "routing_probs", id)?),
            None => None,
        };
        let (vp_norm, _) = forward_model(&mut model, &vx, false, v_routing.as_ref())?;
        let vp_raw = vp_norm
            .affine(scale, mean)
            .map_err(|e| c_err(id, "vp_raw", e))?;
        let vy_raw = vy.affine(scale, mean).map_err(|e| c_err(id, "vy_raw", e))?;
        let (v_mae, v_rmse) = metrics_mae_rmse(&vp_raw, &vy_raw, id)?;
        val_maes.push(v_mae);
        val_rmses.push(v_rmse);
        if epoch == 1 || v_rmse < best_rmse {
            best_rmse = v_rmse;
            selected_epoch = epoch;
            best_model = Some(model.clone());
        }
    }

    let mut best = best_model.ok_or_else(|| {
        FrequencyError::new(
            FrequencyErrorKind::InvalidConfig,
            "epochs",
            id,
            "训练未产生可用检查点",
        )
    })?;
    let tx = slice_batch_tensor(&xs_all, &test_idx, in_width, id)?;
    let ty = slice_batch_tensor(&ys_all, &test_idx, c_out, id)?;
    let tkey = format!("{id}.test.{seed}");
    let t_routing = match routing_table.and_then(|m| m.get(&tkey)) {
        Some(v) => Some(parse_f32_tensor(v, "routing_probs", id)?),
        None => None,
    };
    let (tp_norm, _) = forward_model(&mut best, &tx, false, t_routing.as_ref())?;
    let tp_raw = tp_norm
        .affine(scale, mean)
        .map_err(|e| c_err(id, "tp_raw", e))?;
    let ty_raw = ty.affine(scale, mean).map_err(|e| c_err(id, "ty_raw", e))?;
    let (t_mae, t_rmse) = metrics_mae_rmse(&tp_raw, &ty_raw, id)?;

    let tmp = tempfile::tempdir()
        .map_err(|e| FrequencyError::new(FrequencyErrorKind::Io, "tempdir", id, e.to_string()))?;
    let pkg_dir = tmp.path().join("best_pkg");
    best.save_inference(&pkg_dir, Some(ctx))?;
    let mut restored =
        FrequencyModel::load_inference(&pkg_dir, id, cfg_json, best.channel_count(), ctx)?;
    let (rp_norm, _) = forward_model(&mut restored, &tx, false, t_routing.as_ref())?;
    let rp_raw = rp_norm
        .affine(scale, mean)
        .map_err(|e| c_err(id, "rp_raw", e))?;

    let mut damaged_p = best.named_parameters();
    let mut damaged_f = best.f32_buffers();
    let mut damaged_i = best.i64_buffers();
    damaged_p.remove(missing_key);
    damaged_p.remove(&format!("{missing_key}.real"));
    damaged_p.remove(&format!("{missing_key}.imag"));
    damaged_f.remove(missing_key);
    damaged_i.remove(missing_key);
    let missing_err = match rebuild_model(id, cfg_json, &damaged_p, &damaged_f, &damaged_i) {
        Ok(_) => "accepted",
        Err(e) => e.python_error_name(),
    };

    let mut out = json!({
        "mean": mean,
        "scale": scale,
        "initial_weights_sha256": init_sha,
        "batch_losses": batch_losses,
        "first_pred": first_pred,
        "input_gradient": input_grad,
        "first_grad_l2": Value::Object(first_grad_l2),
        "first_updated_l2": Value::Object(first_updated_l2),
        "key_updated_weights": key_updated,
        "selected_epoch": selected_epoch,
        "val_maes": val_maes,
        "val_rmses": val_rmses,
        "test_pred": tensor_to_json(&tp_raw, id, "test_pred")?,
        "test_mae": t_mae,
        "test_rmse": t_rmse,
        "reloaded_test_pred": tensor_to_json(&rp_raw, id, "reloaded_test_pred")?,
        "missing_key_error": missing_err,
    });
    if is_wpmixer {
        let mut f32_obj = serde_json::Map::new();
        for (k, v) in best.f32_buffers() {
            if k.ends_with("running_mean") || k.ends_with("running_var") {
                let val = tensor_to_json(&v, id, &k)?;
                f32_obj.insert(k, val);
            }
        }
        let mut i64_obj = serde_json::Map::new();
        for (k, v) in best.i64_buffers() {
            i64_obj.insert(k, json!(v));
        }
        let map = out.as_object_mut().expect("json object");
        map.insert("updated_f32_buffers".into(), Value::Object(f32_obj));
        map.insert("updated_i64_buffers".into(), Value::Object(i64_obj));
        let status = match &best {
            FrequencyModel::WPMixer(m) if m.has_inplace_input_backward_error() => "inplace_version",
            _ => "ok",
        };
        map.insert("input_backward".into(), json!(status));
    }
    Ok(out)
}
