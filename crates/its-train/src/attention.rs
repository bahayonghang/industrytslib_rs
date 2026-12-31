//! 注意力骨干（Transformer / iTransformer / PatchTST）参考训练、隔离探针、反传检查与评估协议。

use std::collections::BTreeMap;

use candle_core::{DType, Device, Result as CResult, Tensor, Var};
use its_core::{Error, RunContext};
use its_models::attention::{
    AttentionModel, Buffers, Capture, Config, DropoutMask, DropoutReplay, ForwardInputs,
    ForwardOptions, Named, PatchKwargs, PositionSpec, Task, triangular_causal_mask,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

#[derive(Debug, Deserialize)]
pub struct Request {
    pub id: String,
    pub scenario: String,
    pub branch: String,
    pub inputs: Inputs,
}

#[derive(Debug, Deserialize)]
pub struct Inputs {
    pub model: String,
    pub config: Config,
    pub kwargs: PatchKwargs,
    pub seed: u64,
    pub dtype: String,
    pub device: String,
    pub loss: String,
    pub values: Vec<f64>,
    pub fit_range: [usize; 2],
    pub scale_epsilon: f32,
    pub lags: Vec<usize>,
    pub time_marks: Vec<Vec<f32>>,
    pub train: Vec<FoldItem>,
    pub validation: Vec<FoldItem>,
    pub test: Vec<FoldItem>,
    #[serde(default)]
    pub spike: Option<SpikeSpec>,
    #[serde(default)]
    pub quantile: Option<f64>,
    #[serde(default)]
    pub interpolation: Option<String>,
    #[serde(default)]
    pub probe: Option<ProbeSpec>,
    #[serde(default)]
    pub invalid_task: Option<String>,
    #[serde(default)]
    pub mask_probe: Option<MaskProbeSpec>,
    #[serde(default)]
    pub backward_probe: Option<BackwardProbeSpec>,
    pub weights: BTreeMap<String, Value>,
    pub buffers: BTreeMap<String, Value>,
    pub positions: BTreeMap<String, RawPositionSpec>,
    pub dropout_masks: Vec<RawDropoutMask>,
    pub batch_size: usize,
    pub lr: f32,
    pub optimizer: String,
    pub epochs: usize,
    pub selection: String,
    pub shuffle: bool,
}

#[derive(Debug, Deserialize)]
pub struct FoldItem {
    pub start: usize,
    #[serde(default)]
    pub mask: Option<Value>,
    #[serde(default)]
    pub label: Option<i64>,
    #[serde(default)]
    pub raw: Option<Vec<Vec<f32>>>,
}

#[derive(Debug, Deserialize)]
pub struct SpikeSpec {
    pub test_indices: Vec<usize>,
    pub channel: isize,
    pub normalized_delta: f32,
}

#[derive(Debug, Deserialize)]
pub struct ProbeSpec {
    pub x: Vec<Vec<Vec<f32>>>,
    pub y: Vec<Vec<Vec<f32>>>,
    pub xm: Vec<Vec<Vec<f32>>>,
    pub ym: Vec<Vec<Vec<f32>>>,
    pub delta: f32,
    pub mark_column: usize,
    pub channel_index: [usize; 2],
    #[serde(default)]
    pub alternate_stride: Option<usize>,
    #[serde(default)]
    pub short_length: Option<usize>,
    #[serde(default)]
    pub incompatible_length: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct MaskProbeSpec {
    pub train_indices: Vec<usize>,
    pub hidden_fill: f32,
}

#[derive(Debug, Deserialize)]
pub struct BackwardProbeSpec {
    pub train_indices: Vec<usize>,
}

#[derive(Debug, Deserialize)]
pub struct RawPositionSpec {
    pub shape: Vec<usize>,
    pub prefix: Vec<Vec<Vec<f32>>>,
}

#[derive(Debug, Deserialize)]
pub struct RawDropoutMask {
    pub module: String,
    pub shape: Vec<usize>,
    pub bits: String,
}

struct ForecastFold {
    x: Tensor,
    y: Tensor,
    xm: Tensor,
    ym: Tensor,
}

struct ClassificationFold {
    x: Tensor,
    labels: Vec<u32>,
    labels_t: Tensor,
    valid_f32: Tensor,
}

struct ImputationFold {
    x: Tensor,
    target: Tensor,
    xm: Tensor,
    valid_u8: Tensor,
    valid_f32: Tensor,
    valid_bool: Vec<Vec<Vec<bool>>>,
    raw: Vec<Vec<Vec<f32>>>,
}

struct AnomalyFold {
    x: Tensor,
}

enum FoldData {
    Forecast(ForecastFold),
    Classification(ClassificationFold),
    Imputation(ImputationFold),
    Anomaly(AnomalyFold),
}

fn err(msg: impl Into<String>) -> Error {
    Error::new("invalid_config", "run", "attention_reference", msg.into())
}

fn cerr(e: candle_core::Error) -> Error {
    err(e.to_string())
}

fn parse_tensor(value: &Value, name: &str) -> CResult<Tensor> {
    fn walk(v: &Value, shape: &mut Vec<usize>, depth: usize, out: &mut Vec<f32>) -> CResult<()> {
        match v {
            Value::Array(items) => {
                if shape.len() == depth {
                    shape.push(items.len());
                } else if shape[depth] != items.len() {
                    candle_core::bail!("不规则张量维度")
                }
                for item in items {
                    walk(item, shape, depth + 1, out)?;
                }
                Ok(())
            }
            Value::Number(n) => {
                let f = n
                    .as_f64()
                    .ok_or_else(|| candle_core::Error::Msg("非数值元素".into()))?
                    as f32;
                out.push(f);
                Ok(())
            }
            _ => candle_core::bail!("张量包含非数值项"),
        }
    }
    let mut shape = Vec::new();
    let mut flat = Vec::new();
    walk(value, &mut shape, 0, &mut flat)
        .map_err(|e| candle_core::Error::Msg(format!("解析张量 {name} 失败：{e}")))?;
    Tensor::from_vec(flat, shape, &Device::Cpu)
}

fn parse_buffers(raw: &BTreeMap<String, Value>) -> CResult<Buffers> {
    let mut buffers = Buffers::default();
    for (k, v) in raw {
        if k.ends_with(".num_batches_tracked") {
            let n = v
                .as_i64()
                .ok_or_else(|| candle_core::Error::Msg(format!("缓冲 {k} 须为整数")))?;
            buffers.ints.insert(k.clone(), n);
        } else {
            buffers.floats.insert(k.clone(), parse_tensor(v, k)?);
        }
    }
    Ok(buffers)
}

fn parse_positions(raw: &BTreeMap<String, RawPositionSpec>) -> BTreeMap<String, PositionSpec> {
    raw.iter()
        .map(|(k, v)| {
            (
                k.clone(),
                PositionSpec {
                    shape: v.shape.clone(),
                    prefix: v.prefix.clone(),
                },
            )
        })
        .collect()
}

fn tensor_to_json(t: &Tensor) -> CResult<Value> {
    Ok(match t.rank() {
        0 => json!(t.to_scalar::<f32>()?),
        1 => json!(t.to_vec1::<f32>()?),
        2 => json!(t.to_vec2::<f32>()?),
        3 => json!(t.to_vec3::<f32>()?),
        4 => {
            let (a, b, c, d) = t.dims4()?;
            let flat = t.flatten_all()?.to_vec1::<f32>()?;
            let mut out = Vec::with_capacity(a);
            let mut idx = 0;
            for _ in 0..a {
                let mut l1 = Vec::with_capacity(b);
                for _ in 0..b {
                    let mut l2 = Vec::with_capacity(c);
                    for _ in 0..c {
                        l2.push(flat[idx..idx + d].to_vec());
                        idx += d;
                    }
                    l1.push(l2);
                }
                out.push(l1);
            }
            json!(out)
        }
        other => candle_core::bail!("不支持导出秩为 {other} 的张量"),
    })
}

fn named_to_json(map: &Named, order: &[String]) -> CResult<Value> {
    let mut out = Map::new();
    for k in order {
        if let Some(t) = map.get(k) {
            out.insert(k.clone(), tensor_to_json(t)?);
        }
    }
    Ok(Value::Object(out))
}

fn buffers_to_json(buffers: &Buffers) -> CResult<Value> {
    let mut out = Map::new();
    for (k, t) in &buffers.floats {
        out.insert(k.clone(), tensor_to_json(t)?);
    }
    for (k, &v) in &buffers.ints {
        out.insert(k.clone(), json!(v));
    }
    Ok(Value::Object(out))
}

fn standardize(values: &[f32], fit_range: [usize; 2], eps: f32) -> Result<(f32, f32), Error> {
    let [left, right] = fit_range;
    if left >= right || right > values.len() || values.iter().any(|v| !v.is_finite()) {
        return Err(err("输入序列或拟合区间无效"));
    }
    let slice = &values[left..right];
    // 与 PyTorch torch.std_mean(..., correction=0) 一致：对 f32 样本以 f64 累加均值和方差后转回 f32。
    let n = slice.len() as f64;
    let mean_f64 = slice.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var_f64 = slice
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean_f64;
            d * d
        })
        .sum::<f64>()
        / n;
    let mean = mean_f64 as f32;
    let var = var_f64 as f32;
    let scale = (var + eps).sqrt();
    if !mean.is_finite() || !scale.is_finite() || scale <= 0.0 {
        return Err(err("标准化统计量无效"));
    }
    Ok((mean, scale))
}

fn build_folds(inputs: &Inputs, task: Task) -> Result<(f32, f32, [FoldData; 3]), Error> {
    if inputs.values.iter().any(|v| !v.is_finite()) {
        return Err(err("输入序列或拟合区间无效"));
    }
    // 与 Python json.loads(f64) -> torch.tensor(..., dtype=torch.float32) 一致，先按 f64 解码再转 f32。
    let values_f32: Vec<f32> = inputs.values.iter().map(|&v| v as f32).collect();
    let (mean, scale) = standardize(&values_f32, inputs.fit_range, inputs.scale_epsilon)?;
    let n_time = values_f32.len();
    let n_ch = inputs.lags.len();
    if inputs.time_marks.len() != n_time || inputs.time_marks.iter().any(|r| r.len() != 5) {
        return Err(err("time_marks 形状不符"));
    }
    let mut z = vec![vec![0.0f32; n_ch]; n_time];
    for (t, row) in z.iter_mut().enumerate() {
        for (c, &lag) in inputs.lags.iter().enumerate() {
            let src = t.saturating_sub(lag);
            row[c] = (values_f32[src] - mean) / scale;
        }
    }
    let seq_len = inputs.config.seq_len;
    let pred_len = inputs.config.pred_len;
    let label_len = inputs.config.label_len;

    let make = |items: &[FoldItem], is_test: bool| -> CResult<FoldData> {
        let b = items.len();
        match task {
            Task::LongTermForecast | Task::ShortTermForecast => {
                let mut xs = Vec::with_capacity(b * seq_len * n_ch);
                let mut ys = Vec::with_capacity(b * (label_len + pred_len) * n_ch);
                let mut xms = Vec::with_capacity(b * seq_len * 5);
                let mut yms = Vec::with_capacity(b * (label_len + pred_len) * 5);
                for item in items {
                    let s = item.start;
                    let origin = s + seq_len;
                    for (z_row, m_row) in z[s..origin].iter().zip(&inputs.time_marks[s..origin]) {
                        xs.extend_from_slice(z_row);
                        xms.extend_from_slice(m_row);
                    }
                    let y_start = origin - label_len;
                    let y_end = origin + pred_len;
                    for (z_row, m_row) in z[y_start..y_end]
                        .iter()
                        .zip(&inputs.time_marks[y_start..y_end])
                    {
                        ys.extend_from_slice(z_row);
                        yms.extend_from_slice(m_row);
                    }
                }
                Ok(FoldData::Forecast(ForecastFold {
                    x: Tensor::from_vec(xs, (b, seq_len, n_ch), &Device::Cpu)?,
                    y: Tensor::from_vec(ys, (b, label_len + pred_len, n_ch), &Device::Cpu)?,
                    xm: Tensor::from_vec(xms, (b, seq_len, 5), &Device::Cpu)?,
                    ym: Tensor::from_vec(yms, (b, label_len + pred_len, 5), &Device::Cpu)?,
                }))
            }
            Task::Classification => {
                let mut xs = Vec::with_capacity(b * seq_len * n_ch);
                let mut vf = Vec::with_capacity(b * seq_len);
                let mut labels = Vec::with_capacity(b);
                for item in items {
                    let s = item.start;
                    let mask: Vec<bool> = serde_json::from_value(
                        item.mask
                            .clone()
                            .ok_or_else(|| candle_core::Error::Msg("分类折缺少 mask".into()))?,
                    )
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                    if mask.len() != seq_len {
                        candle_core::bail!("分类掩码长度不符")
                    }
                    for (offset, &valid) in mask.iter().enumerate() {
                        if valid {
                            xs.extend_from_slice(&z[s + offset]);
                            vf.push(1.0f32);
                        } else {
                            xs.extend(std::iter::repeat_n(0.0f32, n_ch));
                            vf.push(0.0f32);
                        }
                    }
                    let lbl = item
                        .label
                        .ok_or_else(|| candle_core::Error::Msg("分类折缺少 label".into()))?;
                    labels.push(lbl as u32);
                }
                Ok(FoldData::Classification(ClassificationFold {
                    x: Tensor::from_vec(xs, (b, seq_len, n_ch), &Device::Cpu)?,
                    labels_t: Tensor::from_vec(labels.clone(), b, &Device::Cpu)?,
                    labels,
                    valid_f32: Tensor::from_vec(vf, (b, seq_len), &Device::Cpu)?,
                }))
            }
            Task::Imputation => {
                let mut xs = Vec::with_capacity(b * seq_len * n_ch);
                let mut ts = Vec::with_capacity(b * seq_len * n_ch);
                let mut xms = Vec::with_capacity(b * seq_len * 5);
                let mut vu = Vec::with_capacity(b * seq_len * n_ch);
                let mut vf = Vec::with_capacity(b * seq_len * n_ch);
                let mut vbool = Vec::with_capacity(b);
                let mut raws = Vec::with_capacity(b);
                for item in items {
                    let s = item.start;
                    let mask: Vec<Vec<bool>> = serde_json::from_value(
                        item.mask
                            .clone()
                            .ok_or_else(|| candle_core::Error::Msg("插补折缺少 mask".into()))?,
                    )
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                    let raw = item
                        .raw
                        .clone()
                        .ok_or_else(|| candle_core::Error::Msg("插补折缺少 raw".into()))?;
                    for t in 0..seq_len {
                        xms.extend_from_slice(&inputs.time_marks[s + t]);
                        for c in 0..n_ch {
                            let val = z[s + t][c];
                            ts.push(val);
                            if mask[t][c] {
                                xs.push(val);
                                vu.push(1u8);
                                vf.push(1.0f32);
                            } else {
                                xs.push(0.0);
                                vu.push(0u8);
                                vf.push(0.0f32);
                            }
                        }
                    }
                    vbool.push(mask);
                    raws.push(raw);
                }
                Ok(FoldData::Imputation(ImputationFold {
                    x: Tensor::from_vec(xs, (b, seq_len, n_ch), &Device::Cpu)?,
                    target: Tensor::from_vec(ts, (b, seq_len, n_ch), &Device::Cpu)?,
                    xm: Tensor::from_vec(xms, (b, seq_len, 5), &Device::Cpu)?,
                    valid_u8: Tensor::from_vec(vu, (b, seq_len, n_ch), &Device::Cpu)?,
                    valid_f32: Tensor::from_vec(vf, (b, seq_len, n_ch), &Device::Cpu)?,
                    valid_bool: vbool,
                    raw: raws,
                }))
            }
            Task::AnomalyDetection => {
                let mut xs = Vec::with_capacity(b * seq_len * n_ch);
                for item in items {
                    let s = item.start;
                    for t in 0..seq_len {
                        xs.extend_from_slice(&z[s + t]);
                    }
                }
                if is_test && let Some(spike) = &inputs.spike {
                    let ch = if spike.channel < 0 {
                        (n_ch as isize + spike.channel) as usize
                    } else {
                        spike.channel as usize
                    };
                    for &idx in &spike.test_indices {
                        xs[idx * n_ch + ch] += spike.normalized_delta;
                    }
                }
                Ok(FoldData::Anomaly(AnomalyFold {
                    x: Tensor::from_vec(xs, (b, seq_len, n_ch), &Device::Cpu)?,
                }))
            }
        }
    };

    let train = make(&inputs.train, false).map_err(cerr)?;
    let val = make(&inputs.validation, false).map_err(cerr)?;
    let test = make(&inputs.test, true).map_err(cerr)?;
    Ok((mean, scale, [train, val, test]))
}

fn slice_fold(fold: &FoldData, start: usize, len: usize) -> CResult<FoldData> {
    match fold {
        FoldData::Forecast(f) => Ok(FoldData::Forecast(ForecastFold {
            x: f.x.narrow(0, start, len)?,
            y: f.y.narrow(0, start, len)?,
            xm: f.xm.narrow(0, start, len)?,
            ym: f.ym.narrow(0, start, len)?,
        })),
        FoldData::Classification(f) => Ok(FoldData::Classification(ClassificationFold {
            x: f.x.narrow(0, start, len)?,
            labels: f.labels[start..start + len].to_vec(),
            labels_t: f.labels_t.narrow(0, start, len)?,
            valid_f32: f.valid_f32.narrow(0, start, len)?,
        })),
        FoldData::Imputation(f) => Ok(FoldData::Imputation(ImputationFold {
            x: f.x.narrow(0, start, len)?,
            target: f.target.narrow(0, start, len)?,
            xm: f.xm.narrow(0, start, len)?,
            valid_u8: f.valid_u8.narrow(0, start, len)?,
            valid_f32: f.valid_f32.narrow(0, start, len)?,
            valid_bool: f.valid_bool[start..start + len].to_vec(),
            raw: f.raw[start..start + len].to_vec(),
        })),
        FoldData::Anomaly(f) => Ok(FoldData::Anomaly(AnomalyFold {
            x: f.x.narrow(0, start, len)?,
        })),
    }
}

fn forecast_dec_inp(y: &Tensor, label_len: usize, pred_len: usize) -> CResult<Tensor> {
    let (b, _, c) = y.dims3()?;
    let prefix = y.narrow(1, 0, label_len)?;
    let zeros = Tensor::zeros((b, pred_len, c), DType::F32, &Device::Cpu)?;
    Tensor::cat(&[&prefix, &zeros], 1)
}

fn forward_batch(
    model: &mut AttentionModel,
    fold: &FoldData,
    opts: &mut ForwardOptions<'_>,
    eval_only: bool,
) -> CResult<(Tensor, Tensor)> {
    let cfg = model.config().clone();
    match fold {
        FoldData::Forecast(f) => {
            let dec_inp = forecast_dec_inp(&f.y, cfg.label_len, cfg.pred_len)?;
            let inp = ForwardInputs {
                x_enc: &f.x,
                x_mark_enc: Some(&f.xm),
                x_dec: Some(&dec_inp),
                x_mark_dec: Some(&f.ym),
                mask: None,
            };
            let out = if eval_only {
                model.forward_eval(inp, opts)?
            } else {
                model.forward(inp, opts)?
            };
            let (out_len, out_ch) = (out.dim(1)?, out.dim(2)?);
            let (y_len, y_ch) = (f.y.dim(1)?, f.y.dim(2)?);
            let pred = if cfg.features == "MS" {
                out.narrow(1, out_len - cfg.pred_len, cfg.pred_len)?
                    .narrow(2, out_ch - 1, 1)?
            } else {
                out.narrow(1, out_len - cfg.pred_len, cfg.pred_len)?
            };
            let target = if cfg.features == "MS" {
                f.y.narrow(1, y_len - cfg.pred_len, cfg.pred_len)?
                    .narrow(2, y_ch - 1, 1)?
            } else {
                f.y.narrow(1, y_len - cfg.pred_len, cfg.pred_len)?
            };
            let loss = candle_nn::loss::mse(&pred, &target)?;
            Ok((pred, loss))
        }
        FoldData::Classification(f) => {
            let inp = ForwardInputs {
                x_enc: &f.x,
                x_mark_enc: Some(&f.valid_f32),
                x_dec: None,
                x_mark_dec: None,
                mask: None,
            };
            let pred = if eval_only {
                model.forward_eval(inp, opts)?
            } else {
                model.forward(inp, opts)?
            };
            let loss = candle_nn::loss::cross_entropy(&pred, &f.labels_t)?;
            Ok((pred, loss))
        }
        FoldData::Imputation(f) => {
            let inp = ForwardInputs {
                x_enc: &f.x,
                x_mark_enc: Some(&f.xm),
                x_dec: None,
                x_mark_dec: None,
                mask: Some(&f.valid_u8),
            };
            let pred = if eval_only {
                model.forward_eval(inp, opts)?
            } else {
                model.forward(inp, opts)?
            };
            let ones = f.valid_f32.ones_like()?;
            let hidden = ones.sub(&f.valid_f32)?;
            let count = hidden.sum_all()?;
            let diff = pred.sub(&f.target)?.mul(&hidden)?;
            let loss = diff.sqr()?.sum_all()?.broadcast_div(&count)?;
            Ok((pred, loss))
        }
        FoldData::Anomaly(f) => {
            let inp = ForwardInputs::enc_only(&f.x);
            let pred = if eval_only {
                model.forward_eval(inp, opts)?
            } else {
                model.forward(inp, opts)?
            };
            let loss = candle_nn::loss::mse(&pred, &f.x)?;
            Ok((pred, loss))
        }
    }
}

fn quantile_linear(values: &[f32], q: f64) -> f32 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let idx = q * (n - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    (sorted[lo] as f64 + frac * (sorted[hi] as f64 - sorted[lo] as f64)) as f32
}

#[allow(clippy::too_many_arguments)]
fn evaluate_predictions(
    model: &mut AttentionModel,
    task: Task,
    train_fold: &FoldData,
    test_fold: &FoldData,
    test_pred: &Tensor,
    inputs: &Inputs,
    mean: f32,
    scale: f32,
) -> CResult<Map<String, Value>> {
    let mut out = Map::new();
    match (task, test_fold) {
        (Task::Classification, FoldData::Classification(f)) => {
            let logits = test_pred.to_vec2::<f32>()?;
            let mut classes = Vec::with_capacity(logits.len());
            let mut conf = [[0i64; 2]; 2];
            for (row, &lbl) in logits.iter().zip(&f.labels) {
                let pred_cls = if row[1] > row[0] { 1usize } else { 0usize };
                classes.push(pred_cls);
                conf[lbl as usize][pred_cls] += 1;
            }
            let f1 = |c: usize| {
                let row_sum: i64 = conf[c].iter().sum();
                let col_sum: i64 = conf[0][c] + conf[1][c];
                let denom = (row_sum + col_sum).max(1) as f32;
                (2 * conf[c][c]) as f32 / denom
            };
            let macro_f1 = (f1(0) + f1(1)) / 2.0;
            out.insert("classes".into(), json!(classes));
            out.insert("confusion".into(), json!(conf));
            out.insert("metrics".into(), json!({ "macro_f1": macro_f1 }));
        }
        (Task::AnomalyDetection, FoldData::Anomaly(test_f)) => {
            let FoldData::Anomaly(train_f) = train_fold else {
                unreachable!()
            };
            let mut eval_opts = ForwardOptions::eval();
            let (train_rec, _) = forward_batch(model, train_fold, &mut eval_opts, true)?;
            let train_err = train_rec.sub(&train_f.x)?.sqr()?.mean(2)?;
            let train_scores = train_err.to_vec2::<f32>()?;
            let flat_train: Vec<f32> = train_scores.iter().flatten().copied().collect();
            let q = inputs.quantile.unwrap_or(0.95);
            let threshold = quantile_linear(&flat_train, q);

            let test_err = test_pred.sub(&test_f.x)?.sqr()?.mean(2)?.flatten_all()?;
            let scores = test_err.to_vec1::<f32>()?;
            let alarms: Vec<bool> = scores.iter().map(|&s| s > threshold).collect();
            let spike = inputs
                .spike
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("异常检测缺少 spike 配置".into()))?;
            let mut is_event = vec![false; alarms.len()];
            for &idx in &spike.test_indices {
                is_event[idx] = true;
            }
            let first_hit = alarms
                .iter()
                .zip(&is_event)
                .position(|(&a, &e)| a && e)
                .map(|i| i as i64 - spike.test_indices[0] as i64);
            let recall_sum: f32 = spike
                .test_indices
                .iter()
                .map(|&i| if alarms[i] { 1.0 } else { 0.0 })
                .sum();
            let recall = recall_sum / spike.test_indices.len() as f32;
            let neg_indices: Vec<usize> = (0..alarms.len()).filter(|&i| !is_event[i]).collect();
            let fp_sum: f32 = neg_indices
                .iter()
                .map(|&i| if alarms[i] { 1.0 } else { 0.0 })
                .sum();
            let fpr = fp_sum / neg_indices.len() as f32;

            out.insert("train_scores".into(), json!(train_scores));
            out.insert("scores".into(), json!(scores));
            out.insert("threshold".into(), json!(threshold));
            out.insert("alarms".into(), json!(alarms));
            out.insert(
                "delay".into(),
                match first_hit {
                    Some(d) => json!(d),
                    None => Value::Null,
                },
            );
            out.insert(
                "metrics".into(),
                json!({ "recall": recall, "false_positive_rate": fpr }),
            );
        }
        (Task::Imputation, FoldData::Imputation(f)) => {
            let raw_t = test_pred.affine(scale as f64, mean as f64)?;
            let raw = raw_t.to_vec3::<f32>()?;
            let mut abs_sum = 0.0f32;
            let mut sq_sum = 0.0f32;
            let mut count = 0usize;
            for ((seq_p, seq_t), seq_m) in raw.iter().zip(&f.raw).zip(&f.valid_bool) {
                for ((rp, rt), rm) in seq_p.iter().zip(seq_t).zip(seq_m) {
                    for ((&p, &t), &valid) in rp.iter().zip(rt).zip(rm) {
                        if !valid {
                            let e = p - t;
                            abs_sum += e.abs();
                            sq_sum += e * e;
                            count += 1;
                        }
                    }
                }
            }
            let n = count as f32;
            out.insert("test_raw".into(), json!(raw));
            out.insert(
                "metrics".into(),
                json!({ "mae": abs_sum / n, "rmse": (sq_sum / n).sqrt() }),
            );
        }
        (Task::LongTermForecast | Task::ShortTermForecast, FoldData::Forecast(_)) => {
            let raw_t = test_pred.affine(scale as f64, mean as f64)?;
            let raw = raw_t.to_vec3::<f32>()?;
            let target: Vec<f32> = inputs.values[56..].iter().map(|&v| v as f32).collect();
            let mut preds = Vec::new();
            for seq in &raw {
                for row in seq {
                    preds.push(*row.last().unwrap());
                }
            }
            if preds.len() != target.len() {
                candle_core::bail!("测试预测长度 {} 与目标 {} 不符", preds.len(), target.len())
            }
            let n = preds.len() as f32;
            let abs_sum: f32 = preds.iter().zip(&target).map(|(p, t)| (p - t).abs()).sum();
            let sq_sum: f32 = preds
                .iter()
                .zip(&target)
                .map(|(p, t)| (p - t) * (p - t))
                .sum();
            out.insert("test_raw".into(), json!(raw));
            out.insert(
                "metrics".into(),
                json!({ "mae": abs_sum / n, "rmse": (sq_sum / n).sqrt() }),
            );
        }
        _ => candle_core::bail!("任务与测试折类型不匹配"),
    }
    Ok(out)
}

fn tensor_3d(data: &[Vec<Vec<f32>>]) -> CResult<Tensor> {
    let b = data.len();
    let l = data[0].len();
    let c = data[0][0].len();
    let mut flat = Vec::with_capacity(b * l * c);
    for seq in data {
        for row in seq {
            flat.extend_from_slice(row);
        }
    }
    Tensor::from_vec(flat, (b, l, c), &Device::Cpu)
}

fn run_forecast_probe(
    model: &AttentionModel,
    probe: &ProbeSpec,
    invalid_task: Option<&str>,
) -> CResult<Map<String, Value>> {
    let mut out = Map::new();
    let x = tensor_3d(&probe.x)?;
    let y = tensor_3d(&probe.y)?;
    let xm = tensor_3d(&probe.xm)?;
    let ym = tensor_3d(&probe.ym)?;
    let cfg = model.config();
    let prefix = cfg.label_len;

    let run_eval = |x_in: &Tensor,
                    y_in: &Tensor,
                    xm_in: Option<&Tensor>,
                    ym_in: Option<&Tensor>,
                    cap: Option<&mut Capture>,
                    zero_pad: bool|
     -> CResult<Tensor> {
        let dec_inp = forecast_dec_inp(y_in, prefix, cfg.pred_len)?;
        let mut opts = ForwardOptions {
            train: false,
            replay: None,
            capture: cap,
            zero_padding_control: zero_pad,
        };
        let res = model.forward_eval(
            ForwardInputs {
                x_enc: x_in,
                x_mark_enc: xm_in,
                x_dec: Some(&dec_inp),
                x_mark_dec: ym_in,
                mask: None,
            },
            &mut opts,
        )?;
        let (out_len, out_ch) = (res.dim(1)?, res.dim(2)?);
        let pred = if cfg.features == "MS" {
            res.narrow(1, out_len - cfg.pred_len, cfg.pred_len)?
                .narrow(2, out_ch - 1, 1)?
        } else {
            res.narrow(1, out_len - cfg.pred_len, cfg.pred_len)?
        };
        Ok(pred)
    };

    let dec_inp = forecast_dec_inp(&y, prefix, cfg.pred_len)?;
    out.insert("decoder_input".into(), tensor_to_json(&dec_inp)?);

    let mut cap = Capture::default();
    let baseline = run_eval(&x, &y, Some(&xm), Some(&ym), Some(&mut cap), false)?;
    out.insert("baseline".into(), tensor_to_json(&baseline)?);

    let mut probs = Map::new();
    for (k, v) in &cap.attention_probabilities {
        probs.insert(k.clone(), tensor_to_json(v)?);
    }
    out.insert("attention_probabilities".into(), Value::Object(probs));

    // changed_future
    let mut future_v = probe.y.clone();
    for seq in &mut future_v {
        for row in &mut seq[prefix..] {
            for val in row {
                *val += probe.delta;
            }
        }
    }
    let future = tensor_3d(&future_v)?;
    out.insert(
        "changed_future".into(),
        tensor_to_json(&run_eval(&x, &future, Some(&xm), Some(&ym), None, false)?)?,
    );

    // changed_prefix
    let mut known_v = probe.y.clone();
    for seq in &mut known_v {
        seq[prefix - 1][0] += probe.delta;
    }
    let known = tensor_3d(&known_v)?;
    out.insert(
        "changed_prefix".into(),
        tensor_to_json(&run_eval(&x, &known, Some(&xm), Some(&ym), None, false)?)?,
    );

    // changed_marks
    let mut marks_v = probe.xm.clone();
    for seq in &mut marks_v {
        for row in seq {
            row[probe.mark_column] += probe.delta;
        }
    }
    let marks = tensor_3d(&marks_v)?;
    out.insert(
        "changed_marks".into(),
        tensor_to_json(&run_eval(&x, &y, Some(&marks), Some(&ym), None, false)?)?,
    );

    // changed_channel
    let mut one_ch_v = probe.x.clone();
    let [ti, ci] = probe.channel_index;
    for seq in &mut one_ch_v {
        seq[ti][ci] += probe.delta;
    }
    let one_ch = tensor_3d(&one_ch_v)?;
    out.insert(
        "changed_channel".into(),
        tensor_to_json(&run_eval(&one_ch, &y, Some(&xm), Some(&ym), None, false)?)?,
    );

    // swapped_channels (flip -1)
    let flip = |data: &[Vec<Vec<f32>>]| -> Vec<Vec<Vec<f32>>> {
        data.iter()
            .map(|seq| {
                seq.iter()
                    .map(|row| row.iter().copied().rev().collect())
                    .collect()
            })
            .collect()
    };
    let xf = tensor_3d(&flip(&probe.x))?;
    let yf = tensor_3d(&flip(&probe.y))?;
    out.insert(
        "swapped_channels".into(),
        tensor_to_json(&run_eval(&xf, &yf, Some(&xm), Some(&ym), None, false)?)?,
    );

    // unsafe_decoder: directly feed unmasked future into model
    let mut eval_opts = ForwardOptions::eval();
    let unsafe_out = model.forward_eval(
        ForwardInputs {
            x_enc: &x,
            x_mark_enc: Some(&xm),
            x_dec: Some(&future),
            x_mark_dec: Some(&ym),
            mask: None,
        },
        &mut eval_opts,
    )?;
    out.insert("unsafe_decoder".into(), tensor_to_json(&unsafe_out)?);

    match model {
        AttentionModel::Transformer(_) => {
            if let Some(full) = cap.full_decoder {
                out.insert("full_decoder".into(), tensor_to_json(&full)?);
            }
            let mask = triangular_causal_mask(probe.y.len(), probe.y[0].len())?;
            out.insert("causal_mask".into(), json!(mask));
            let mut ym_changed_v = probe.ym.clone();
            for seq in &mut ym_changed_v {
                seq.last_mut().unwrap()[0] += probe.delta;
            }
            let ym_changed = tensor_3d(&ym_changed_v)?;
            let mut o1 = ForwardOptions::eval();
            let last_mark = model.forward_eval(
                ForwardInputs {
                    x_enc: &x,
                    x_mark_enc: Some(&xm),
                    x_dec: Some(&dec_inp),
                    x_mark_dec: Some(&ym_changed),
                    mask: None,
                },
                &mut o1,
            )?;
            out.insert("last_decoder_mark".into(), tensor_to_json(&last_mark)?);

            let mut dec_changed_v = dec_inp.to_vec3::<f32>()?;
            for seq in &mut dec_changed_v {
                seq.last_mut().unwrap()[0] += probe.delta;
            }
            let dec_changed = tensor_3d(&dec_changed_v)?;
            let mut o2 = ForwardOptions::eval();
            let last_val = model.forward_eval(
                ForwardInputs {
                    x_enc: &x,
                    x_mark_enc: Some(&xm),
                    x_dec: Some(&dec_changed),
                    x_mark_dec: Some(&ym),
                    mask: None,
                },
                &mut o2,
            )?;
            out.insert("last_decoder_value".into(), tensor_to_json(&last_val)?);
        }
        AttentionModel::ITransformer(_) => {
            if let Some(t) = cap.normalized {
                out.insert("normalized".into(), tensor_to_json(&t)?);
            }
            if let Some(t) = cap.tokens {
                out.insert("tokens".into(), tensor_to_json(&t)?);
            }
            if let Some(t) = cap.projected {
                out.insert("projected".into(), tensor_to_json(&t)?);
            }
            let mut o = ForwardOptions::eval();
            let wm = model.forward_eval(ForwardInputs::enc_only(&x), &mut o)?;
            out.insert("without_marks".into(), tensor_to_json(&wm)?);
        }
        AttentionModel::PatchTst(patch) => {
            if let Some(t) = cap.normalized {
                out.insert("normalized".into(), tensor_to_json(&t)?);
            }
            if let Some(t) = cap.patches {
                out.insert("patches".into(), tensor_to_json(&t)?);
            }
            if let Some(t) = cap.projected {
                out.insert("projected".into(), tensor_to_json(&t)?);
            }
            let mut o = ForwardOptions::eval();
            let wm = model.forward_eval(ForwardInputs::enc_only(&x), &mut o)?;
            out.insert("without_marks".into(), tensor_to_json(&wm)?);

            let alt_stride = probe.alternate_stride.ok_or_else(|| {
                candle_core::Error::Msg("PatchTST 探针缺少 alternate_stride".into())
            })?;
            let short_len = probe
                .short_length
                .ok_or_else(|| candle_core::Error::Msg("PatchTST 探针缺少 short_length".into()))?;
            let bad_len = probe.incompatible_length.ok_or_else(|| {
                candle_core::Error::Msg("PatchTST 探针缺少 incompatible_length".into())
            })?;

            let other = patch.with_stride(alt_stride)?;
            let mut cap_stride = Capture::default();
            let mut o_stride = ForwardOptions::eval_with_capture(&mut cap_stride);
            let changed_stride = other.forward_eval(ForwardInputs::enc_only(&x), &mut o_stride)?;
            out.insert("changed_stride".into(), tensor_to_json(&changed_stride)?);
            out.insert(
                "stride_patches".into(),
                tensor_to_json(cap_stride.patches.as_ref().unwrap())?,
            );

            let x_short = x.narrow(1, x.dim(1)? - short_len, short_len)?;
            let mut cap_short = Capture::default();
            let mut o_short = ForwardOptions::eval_with_capture(&mut cap_short);
            let short_history =
                patch.forward_eval(ForwardInputs::enc_only(&x_short), &mut o_short)?;
            out.insert("short_history".into(), tensor_to_json(&short_history)?);
            out.insert(
                "short_patches".into(),
                tensor_to_json(cap_short.patches.as_ref().unwrap())?,
            );

            let mut tail_v = probe.x.clone();
            for seq in &mut tail_v {
                seq.last_mut().unwrap()[0] += probe.delta;
            }
            let x_tail = tensor_3d(&tail_v)?;
            let mut o_tail = ForwardOptions::eval();
            let changed_tail = patch.forward_eval(ForwardInputs::enc_only(&x_tail), &mut o_tail)?;
            out.insert("changed_tail".into(), tensor_to_json(&changed_tail)?);

            let mut o_zero = ForwardOptions {
                train: false,
                replay: None,
                capture: None,
                zero_padding_control: true,
            };
            let zero_padding = patch.forward_eval(ForwardInputs::enc_only(&x), &mut o_zero)?;
            out.insert("zero_padding".into(), tensor_to_json(&zero_padding)?);

            let x_bad = x.narrow(1, x.dim(1)? - bad_len, bad_len)?;
            let mut o_bad = ForwardOptions::eval();
            match patch.forward_eval(ForwardInputs::enc_only(&x_bad), &mut o_bad) {
                Err(e) if e.to_string().contains("head_width_mismatch") => {
                    out.insert("incompatible_length".into(), json!("head_width_mismatch"));
                }
                Ok(_) => candle_core::bail!("PatchTST 意外接受了不兼容长度 {bad_len}"),
                Err(e) => return Err(e),
            }
        }
    }

    if let Some(bad_task) = invalid_task {
        match Task::parse(bad_task) {
            Err(e) if e.to_string() == format!("Unsupported task: {bad_task}") => {
                out.insert("unsupported_task".into(), json!("ValueError"));
            }
            Ok(_) => candle_core::bail!("意外接受了非法任务 {bad_task}"),
            Err(e) => return Err(e),
        }
    }

    Ok(out)
}

fn run_mask_probe(
    model: &AttentionModel,
    train_fold: &FoldData,
    spec: &MaskProbeSpec,
) -> CResult<Map<String, Value>> {
    let mut out = Map::new();
    let count = spec.train_indices.len();
    if spec.train_indices != (0..count).collect::<Vec<_>>() {
        candle_core::bail!("mask_probe 仅支持连续前缀索引")
    }
    let batch = slice_fold(train_fold, 0, count)?;
    let fill = spec.hidden_fill;

    match batch {
        FoldData::Classification(f) => {
            let run = |x_in: &Tensor, valid_in: &Tensor| -> CResult<Value> {
                let mut opts = ForwardOptions::eval();
                let res = model.forward_eval(
                    ForwardInputs {
                        x_enc: x_in,
                        x_mark_enc: Some(valid_in),
                        x_dec: None,
                        x_mark_dec: None,
                        mask: None,
                    },
                    &mut opts,
                )?;
                tensor_to_json(&res)
            };
            let mut altered = f.x.to_vec3::<f32>()?;
            let valid_v = f.valid_f32.to_vec2::<f32>()?;
            let mut hidden_zero = altered.clone();
            for (b, v_seq) in valid_v.iter().enumerate() {
                for (t, &v) in v_seq.iter().enumerate() {
                    if v == 0.0 {
                        for c in &mut altered[b][t] {
                            *c = fill;
                        }
                        for c in &mut hidden_zero[b][t] {
                            *c = 0.0;
                        }
                    }
                }
            }
            let x_alt = tensor_3d(&altered)?;
            let x_zero = tensor_3d(&hidden_zero)?;
            let all_ones = f.valid_f32.ones_like()?;
            out.insert("masked_baseline".into(), run(&f.x, &f.valid_f32)?);
            out.insert("hidden_changed".into(), run(&x_zero, &f.valid_f32)?);
            out.insert("exposed_hidden".into(), run(&x_alt, &f.valid_f32)?);
            out.insert("all_visible_mask".into(), run(&f.x, &all_ones)?);
        }
        FoldData::Imputation(f) => {
            let run = |x_in: &Tensor, mask_in: &Tensor| -> CResult<Value> {
                let mut opts = ForwardOptions::eval();
                let res = model.forward_eval(
                    ForwardInputs {
                        x_enc: x_in,
                        x_mark_enc: Some(&f.xm),
                        x_dec: None,
                        x_mark_dec: None,
                        mask: Some(mask_in),
                    },
                    &mut opts,
                )?;
                tensor_to_json(&res)
            };
            let mut altered = f.x.to_vec3::<f32>()?;
            let mut hidden_zero = altered.clone();
            for (b, seq_m) in f.valid_bool.iter().enumerate() {
                for (t, row_m) in seq_m.iter().enumerate() {
                    for (c, &valid) in row_m.iter().enumerate() {
                        if !valid {
                            altered[b][t][c] = fill;
                            hidden_zero[b][t][c] = 0.0;
                        }
                    }
                }
            }
            let x_alt = tensor_3d(&altered)?;
            let x_zero = tensor_3d(&hidden_zero)?;
            let all_ones = Tensor::ones(f.valid_u8.dims(), DType::U8, &Device::Cpu)?;
            out.insert("masked_baseline".into(), run(&f.x, &f.valid_u8)?);
            out.insert("hidden_changed".into(), run(&x_zero, &f.valid_u8)?);
            out.insert("exposed_hidden".into(), run(&x_alt, &f.valid_u8)?);
            out.insert("all_visible_mask".into(), run(&f.x, &all_ones)?);
        }
        _ => candle_core::bail!("mask_probe 仅适用于分类和插补任务"),
    }
    Ok(out)
}

fn run_backward_probe(
    model: &AttentionModel,
    train_fold: &FoldData,
    spec: &BackwardProbeSpec,
) -> CResult<Map<String, Value>> {
    let count = spec.train_indices.len();
    if spec.train_indices != (0..count).collect::<Vec<_>>() {
        candle_core::bail!("backward_probe 仅支持连续前缀索引")
    }
    let batch = slice_fold(train_fold, 0, count)?;
    let (x_var, loss) = {
        let mut cloned = model.clone();
        let mut opts = ForwardOptions::eval();
        match batch {
            FoldData::Forecast(f) => {
                let x_var = Var::from_tensor(&f.x.detach())?;
                let bf = FoldData::Forecast(ForecastFold {
                    x: x_var.as_tensor().clone(),
                    y: f.y,
                    xm: f.xm,
                    ym: f.ym,
                });
                let (_, loss) = forward_batch(&mut cloned, &bf, &mut opts, true)?;
                (x_var, loss)
            }
            FoldData::Classification(f) => {
                let x_var = Var::from_tensor(&f.x.detach())?;
                let bf = FoldData::Classification(ClassificationFold {
                    x: x_var.as_tensor().clone(),
                    labels: f.labels,
                    labels_t: f.labels_t,
                    valid_f32: f.valid_f32,
                });
                let (_, loss) = forward_batch(&mut cloned, &bf, &mut opts, true)?;
                (x_var, loss)
            }
            FoldData::Imputation(f) => {
                let x_var = Var::from_tensor(&f.x.detach())?;
                let bf = FoldData::Imputation(ImputationFold {
                    x: x_var.as_tensor().clone(),
                    target: f.target,
                    xm: f.xm,
                    valid_u8: f.valid_u8,
                    valid_f32: f.valid_f32,
                    valid_bool: f.valid_bool,
                    raw: f.raw,
                });
                let (_, loss) = forward_batch(&mut cloned, &bf, &mut opts, true)?;
                (x_var, loss)
            }
            FoldData::Anomaly(f) => {
                let x_var = Var::from_tensor(&f.x.detach())?;
                let bf = FoldData::Anomaly(AnomalyFold {
                    x: x_var.as_tensor().clone(),
                });
                let (_, loss) = forward_batch(&mut cloned, &bf, &mut opts, true)?;
                (x_var, loss)
            }
        }
    };
    let grads = loss.backward()?;
    let g = grads
        .get(x_var.as_tensor())
        .ok_or_else(|| candle_core::Error::Msg("输入反传缺少梯度".into()))?;
    let mut out = Map::new();
    // 遵循 4.0.1-cpu-2 批准例外：保留原 PyTorch 就地除法版本冲突状态，写时复制语义梯度仅作诊断输出。
    if model.has_inplace_input_backward_error() {
        out.insert(
            "input_backward".into(),
            json!({ "leaf": "inplace_version", "nonleaf": "inplace_version" }),
        );
        out.insert("diagnostic_input_gradient".into(), tensor_to_json(g)?);
    } else {
        out.insert("input_backward".into(), json!({ "leaf": "ok" }));
        out.insert("input_gradient".into(), tensor_to_json(g)?);
    }
    Ok(out)
}

pub fn run_reference(req: &Request, ctx: &RunContext) -> Result<Value, Error> {
    ctx.check()?;
    let inputs = &req.inputs;
    if inputs.device != "cpu"
        || inputs.dtype != "float32"
        || inputs.optimizer != "SGD"
        || inputs.shuffle
    {
        return Err(err("仅支持 cpu/float32/SGD/shuffle=false 参考配置"));
    }
    let task = Task::parse(&inputs.config.task_name).map_err(cerr)?;
    let (mean, scale, [train_fold, val_fold, test_fold]) = build_folds(inputs, task)?;

    let mut weights = Named::new();
    for (k, v) in &inputs.weights {
        weights.insert(k.clone(), parse_tensor(v, k).map_err(cerr)?);
    }
    let buffers = parse_buffers(&inputs.buffers).map_err(cerr)?;
    let positions = parse_positions(&inputs.positions);

    let mut model = AttentionModel::from_named(
        &inputs.model,
        inputs.config.clone(),
        inputs.kwargs,
        weights,
        &buffers,
        &positions,
    )
    .map_err(cerr)?;
    if req.id != format!("time_series:forecasting:{}", model.name()) {
        return Err(err("请求 id 与模型名称不一致"));
    }

    let mut outputs = Map::new();

    if let Some(probe) = &inputs.probe {
        let probe_out =
            run_forecast_probe(&model, probe, inputs.invalid_task.as_deref()).map_err(cerr)?;
        outputs.extend(probe_out);
    }
    if let Some(mp) = &inputs.mask_probe {
        let mp_out = run_mask_probe(&model, &train_fold, mp).map_err(cerr)?;
        outputs.extend(mp_out);
    }
    if let Some(bp) = &inputs.backward_probe {
        let bp_out = run_backward_probe(&model, &train_fold, bp).map_err(cerr)?;
        outputs.extend(bp_out);
    }

    let masks: Vec<DropoutMask> = inputs
        .dropout_masks
        .iter()
        .map(|m| DropoutMask {
            module: m.module.clone(),
            shape: m.shape.clone(),
            bits: m.bits.clone(),
        })
        .collect();
    let mut replay = DropoutReplay::new(masks);

    let train_len = inputs.train.len();
    let batch_size = inputs.batch_size;
    let lr = inputs.lr;
    let mut batch_losses: Vec<Vec<f32>> = Vec::with_capacity(inputs.epochs);
    let mut validation_loss: Vec<f32> = Vec::with_capacity(inputs.epochs);
    let mut best = f32::INFINITY;
    let mut best_epoch = 0usize;
    let mut selected: Option<AttentionModel> = None;

    for epoch in 0..inputs.epochs {
        ctx.check()?;
        let mut losses = Vec::new();
        let mut start = 0usize;
        let mut batch_idx = 0usize;
        while start < train_len {
            let len = (train_len - start).min(batch_size);
            let batch = slice_fold(&train_fold, start, len).map_err(cerr)?;
            let first = epoch == 0 && batch_idx == 0;
            let mut cap = Capture::default();
            let mut opts = ForwardOptions {
                train: true,
                replay: Some(&mut replay),
                capture: if first { Some(&mut cap) } else { None },
                zero_padding_control: false,
            };
            let (pred, loss) = forward_batch(&mut model, &batch, &mut opts, false).map_err(cerr)?;
            let loss_val = loss.to_scalar::<f32>().map_err(cerr)?;
            losses.push(loss_val);
            let grads = loss.backward().map_err(cerr)?;

            let order = model.param_order().to_vec();
            let mut grad_map = Named::new();
            let mut unused = Vec::new();
            let mut next_weights = Named::new();
            for name in &order {
                let p = model.parameters().get(name).unwrap();
                match grads.get(p) {
                    Some(g) => {
                        let g_det = g.detach();
                        let updated = p
                            .detach()
                            .sub(&g_det.affine(lr as f64, 0.0).map_err(cerr)?)
                            .map_err(cerr)?;
                        if first {
                            grad_map.insert(name.clone(), g_det);
                        }
                        next_weights.insert(name.clone(), updated);
                    }
                    None => {
                        if first {
                            unused.push(name.clone());
                        }
                        next_weights.insert(name.clone(), p.detach());
                    }
                }
            }
            let updated_buffers = model.buffers();
            model = model
                .with_parameters(next_weights, &updated_buffers)
                .map_err(cerr)?;

            if first {
                outputs.insert(
                    "first_prediction".into(),
                    tensor_to_json(&pred).map_err(cerr)?,
                );
                outputs.insert(
                    "gradients".into(),
                    named_to_json(&grad_map, &order).map_err(cerr)?,
                );
                outputs.insert("unused".into(), json!(unused));
                let mut layers_json = Map::new();
                let mut layer_grads_json = Map::new();
                for (name, tensor) in &cap.layers {
                    layers_json.insert(name.clone(), tensor_to_json(tensor).map_err(cerr)?);
                    let probe = cap
                        .layer_probes
                        .get(name)
                        .ok_or_else(|| err(format!("第一批缺少层梯度探针：{name}")))?;
                    let lg = grads
                        .get(probe.as_tensor())
                        .ok_or_else(|| err(format!("第一批缺少层梯度：{name}")))?;
                    layer_grads_json.insert(name.clone(), tensor_to_json(lg).map_err(cerr)?);
                }
                outputs.insert("layers".into(), Value::Object(layers_json));
                outputs.insert("layer_gradients".into(), Value::Object(layer_grads_json));
                outputs.insert(
                    "updated_weights".into(),
                    named_to_json(model.parameters(), &order).map_err(cerr)?,
                );
                outputs.insert(
                    "updated_buffers".into(),
                    buffers_to_json(&updated_buffers).map_err(cerr)?,
                );
            }

            start += len;
            batch_idx += 1;
        }
        batch_losses.push(losses);
        if epoch == 0 {
            let order = model.param_order().to_vec();
            outputs.insert(
                "epoch_weights".into(),
                named_to_json(model.parameters(), &order).map_err(cerr)?,
            );
            outputs.insert(
                "epoch_buffers".into(),
                buffers_to_json(&model.buffers()).map_err(cerr)?,
            );
        }

        let mut val_opts = ForwardOptions::eval();
        let (_, val_loss_t) =
            forward_batch(&mut model, &val_fold, &mut val_opts, true).map_err(cerr)?;
        let val_loss = val_loss_t.to_scalar::<f32>().map_err(cerr)?;
        if !val_loss.is_finite() {
            return Err(err("非有限验证损失"));
        }
        validation_loss.push(val_loss);
        if val_loss < best {
            best = val_loss;
            best_epoch = epoch + 1;
            selected = Some(model.clone());
        }
    }

    if !replay.is_exhausted() {
        return Err(err(format!(
            "dropout_masks 未完全消费，剩余 {} 条",
            replay.remaining()
        )));
    }

    let mut chosen = selected.ok_or_else(|| err("未选出有效轮次"))?;
    let mut test_opts = ForwardOptions::eval();
    let (test_pred, _) =
        forward_batch(&mut chosen, &test_fold, &mut test_opts, true).map_err(cerr)?;
    let eval_fields = evaluate_predictions(
        &mut chosen,
        task,
        &train_fold,
        &test_fold,
        &test_pred,
        inputs,
        mean,
        scale,
    )
    .map_err(cerr)?;
    outputs.extend(eval_fields);

    let encoded = chosen.encode_safetensors().map_err(cerr)?;
    let mut restored = AttentionModel::decode_safetensors(
        &inputs.model,
        inputs.config.clone(),
        inputs.kwargs,
        &encoded,
    )
    .map_err(cerr)?;
    let mut reload_opts = ForwardOptions::eval();
    let (reloaded_pred, _) =
        forward_batch(&mut restored, &test_fold, &mut reload_opts, true).map_err(cerr)?;

    let a_bits = test_pred
        .flatten_all()
        .map_err(cerr)?
        .to_vec1::<f32>()
        .map_err(cerr)?;
    let b_bits = reloaded_pred
        .flatten_all()
        .map_err(cerr)?
        .to_vec1::<f32>()
        .map_err(cerr)?;
    if a_bits.len() != b_bits.len()
        || a_bits
            .iter()
            .zip(&b_bits)
            .any(|(x, y)| x.to_bits() != y.to_bits())
    {
        return Err(err("safetensors 重载预测与原预测未逐位一致"));
    }

    outputs.insert("batch_losses".into(), json!(batch_losses));
    outputs.insert("validation_loss".into(), json!(validation_loss));
    outputs.insert("best_epoch".into(), json!(best_epoch));
    outputs.insert("mean".into(), json!(mean));
    outputs.insert("scale".into(), json!(scale));
    outputs.insert(
        "test_prediction".into(),
        tensor_to_json(&test_pred).map_err(cerr)?,
    );
    outputs.insert(
        "reloaded_prediction".into(),
        tensor_to_json(&reloaded_pred).map_err(cerr)?,
    );

    Ok(Value::Object(outputs))
}

pub fn run_reference_json(raw: &str, ctx: &RunContext) -> Result<Value, Error> {
    ctx.check()?;
    let request: Request = serde_json::from_str(raw).map_err(|e| {
        Error::new(
            "invalid_config",
            "request",
            "attention_reference",
            e.to_string(),
        )
    })?;
    run_reference(&request, ctx)
}

#[cfg(test)]
mod tests {
    use super::standardize;

    #[test]
    fn standardize_reduces_widened_f32_samples_in_f64() {
        let values: Vec<f32> = (0..48).map(|i| 100.0 + (i as f32) * 0.0125).collect();
        let (mean, scale) = standardize(&values, [0, 48], 1e-5).unwrap();
        let mean_f64 = values.iter().map(|&v| f64::from(v)).sum::<f64>() / 48.0;
        let var_f64 = values
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean_f64;
                d * d
            })
            .sum::<f64>()
            / 48.0;
        assert_eq!(mean.to_bits(), (mean_f64 as f32).to_bits());
        assert_eq!(scale.to_bits(), ((var_f64 as f32) + 1e-5).sqrt().to_bits());
    }

    #[test]
    fn json_values_use_f64_then_f32_double_rounding() {
        let raw = "1.0000000596046447753906251";
        let via_f64: f32 = serde_json::from_str::<f64>(raw).unwrap() as f32;
        let direct_f32: f32 = serde_json::from_str::<f32>(raw).unwrap();
        assert_eq!(via_f64, 1.0_f32);
        assert_ne!(via_f64.to_bits(), direct_f32.to_bits());
    }
}
