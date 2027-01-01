//! 分钟级质量融合模型（#27）原生 Adam 训练器、因果追溯与参考分派。

use std::collections::BTreeMap;

use candle_core::{DType, Device, Tensor, Var};
use its_core::RunContext;
use its_models::fusion::{
    AssayRecord, FusionError, FusionErrorKind, FusionModel, InitSpec, NamedTensors, OAMNET_ID,
    OAMNet, OAMNetConfig, WAFINET_CTRL_ID, WAFINET_ID, WAFINET_V2_ID, WaFiNet, WaFiNetConfig,
    WaFiNetControlOnly, WaFiNetControlOnlyConfig, WaFiNetV2, WaFiNetV2Config,
    resolve_causal_quality,
};
use serde_json::{Value, json};

pub mod reference;

pub(crate) fn c_err(origin: &str, field: &str, e: candle_core::Error) -> FusionError {
    FusionError::new(FusionErrorKind::Tensor, field, origin, e.to_string())
}

pub(crate) fn require_obj_field<'a>(
    inputs: &'a Value,
    key: &str,
    origin: &str,
) -> Result<&'a Value, FusionError> {
    inputs.get(key).ok_or_else(|| {
        FusionError::new(
            FusionErrorKind::InvalidInput,
            key,
            origin,
            format!("缺少字段 {key}"),
        )
    })
}

pub(crate) fn require_u64(inputs: &Value, key: &str, origin: &str) -> Result<u64, FusionError> {
    require_obj_field(inputs, key, origin)?
        .as_u64()
        .ok_or_else(|| {
            FusionError::new(
                FusionErrorKind::InvalidInput,
                key,
                origin,
                format!("{key} 期望非负整数"),
            )
        })
}

pub(crate) fn require_usize(inputs: &Value, key: &str, origin: &str) -> Result<usize, FusionError> {
    usize::try_from(require_u64(inputs, key, origin)?).map_err(|_| {
        FusionError::new(
            FusionErrorKind::InvalidInput,
            key,
            origin,
            format!("{key} 超出 usize 范围"),
        )
    })
}

pub(crate) fn require_f64(inputs: &Value, key: &str, origin: &str) -> Result<f64, FusionError> {
    let val = require_obj_field(inputs, key, origin)?
        .as_f64()
        .ok_or_else(|| {
            FusionError::new(
                FusionErrorKind::InvalidInput,
                key,
                origin,
                format!("{key} 期望有限浮点数"),
            )
        })?;
    if !val.is_finite() {
        return Err(FusionError::new(
            FusionErrorKind::InvalidInput,
            key,
            origin,
            format!("{key} 含非有限值"),
        ));
    }
    Ok(val)
}

pub(crate) fn parse_init_spec(inputs: &Value, origin: &str) -> Result<InitSpec, FusionError> {
    match inputs.get("init_spec") {
        Some(v) => {
            let spec: InitSpec = serde_json::from_value(v.clone()).map_err(|_| {
                FusionError::new(
                    FusionErrorKind::InvalidConfig,
                    "init_spec",
                    origin,
                    "init_spec 字段类型无效或含未知字段",
                )
            })?;
            spec.validate(origin)?;
            Ok(spec)
        }
        None => Ok(InitSpec::default()),
    }
}

fn parse_tensor_impl(
    v: &Value,
    field: &str,
    origin: &str,
    allow_special: bool,
) -> Result<Tensor, FusionError> {
    const MAX_DEPTH: usize = 8;
    fn gather(
        v: &Value,
        shape: &mut Vec<usize>,
        data: &mut Vec<f32>,
        depth: usize,
        allow_special: bool,
    ) -> Result<(), String> {
        match v {
            Value::Array(arr) => {
                if depth >= MAX_DEPTH {
                    return Err("张量嵌套深度超限".into());
                }
                if arr.is_empty() {
                    return Err("张量维度不能为空".into());
                }
                if shape.len() == depth {
                    shape.push(arr.len());
                } else if shape[depth] != arr.len() {
                    return Err("锯齿数组".into());
                }
                for item in arr {
                    gather(item, shape, data, depth + 1, allow_special)?;
                }
                Ok(())
            }
            Value::Number(n) => {
                let x = n.as_f64().ok_or_else(|| "非有限数字".to_owned())?;
                if !allow_special && (!x.is_finite() || !(x as f32).is_finite()) {
                    return Err("非有限数字或超出 f32 范围".into());
                }
                data.push(x as f32);
                Ok(())
            }
            Value::String(s) if allow_special => {
                let x = match s.as_str() {
                    "nan" => f32::NAN,
                    "inf" => f32::INFINITY,
                    "-inf" => f32::NEG_INFINITY,
                    _ => return Err("非法特殊浮点标记".into()),
                };
                data.push(x);
                Ok(())
            }
            _ => Err("张量元素类型非法".into()),
        }
    }
    let mut shape = Vec::new();
    let mut data = Vec::new();
    gather(v, &mut shape, &mut data, 0, allow_special)
        .map_err(|r| FusionError::new(FusionErrorKind::InvalidInput, field, origin, r))?;
    if shape.is_empty() {
        return Err(FusionError::new(
            FusionErrorKind::InvalidInput,
            field,
            origin,
            "张量须至少为一维数组",
        ));
    }
    Tensor::from_vec(data, shape.as_slice(), &Device::Cpu).map_err(|e| c_err(origin, field, e))
}

pub(crate) fn parse_f32_tensor(
    v: &Value,
    field: &str,
    origin: &str,
) -> Result<Tensor, FusionError> {
    parse_tensor_impl(v, field, origin, false)
}

pub(crate) fn parse_special_f32_tensor(
    v: &Value,
    field: &str,
    origin: &str,
) -> Result<Tensor, FusionError> {
    parse_tensor_impl(v, field, origin, true)
}

pub(crate) fn parse_usize_vec(
    v: &Value,
    field: &str,
    origin: &str,
) -> Result<Vec<usize>, FusionError> {
    let arr = v.as_array().ok_or_else(|| {
        FusionError::new(FusionErrorKind::InvalidInput, field, origin, "期望整数数组")
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let u = item.as_u64().ok_or_else(|| {
            FusionError::new(FusionErrorKind::InvalidInput, field, origin, "期望非负整数")
        })?;
        let idx = usize::try_from(u).map_err(|_| {
            FusionError::new(FusionErrorKind::InvalidInput, field, origin, "索引溢出")
        })?;
        out.push(idx);
    }
    Ok(out)
}

pub(crate) fn tensor_to_json(t: &Tensor, origin: &str, key: &str) -> Result<Value, FusionError> {
    let shape = t.dims().to_vec();
    let vals = t
        .detach()
        .contiguous()
        .and_then(|c| c.flatten_all())
        .and_then(|c| c.to_vec1::<f32>())
        .map_err(|e| c_err(origin, key, e))?;
    if !vals.iter().all(|v| v.is_finite()) {
        return Err(FusionError::new(
            FusionErrorKind::Tensor,
            key,
            origin,
            "输出张量含非有限值",
        ));
    }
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

pub(crate) fn tensor_l2_f64(t: &Tensor, origin: &str, key: &str) -> Result<f64, FusionError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|c| c.flatten_all())
        .and_then(|c| c.to_vec1::<f32>())
        .map_err(|e| c_err(origin, key, e))?;
    Ok(vals
        .into_iter()
        .map(|v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt())
}

pub(crate) fn tensor_max_abs_f64(t: &Tensor, origin: &str, key: &str) -> Result<f64, FusionError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|c| c.flatten_all())
        .and_then(|c| c.to_vec1::<f32>())
        .map_err(|e| c_err(origin, key, e))?;
    Ok(vals
        .into_iter()
        .map(|v| (v as f64).abs())
        .fold(0.0_f64, f64::max))
}

pub(crate) fn tensor_all_finite(t: &Tensor, origin: &str, key: &str) -> Result<bool, FusionError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|c| c.flatten_all())
        .and_then(|c| c.to_vec1::<f32>())
        .map_err(|e| c_err(origin, key, e))?;
    Ok(vals.iter().all(|v| v.is_finite()))
}

pub(crate) fn init_model(
    id: &str,
    config_json: &Value,
    seed: u64,
    spec: &InitSpec,
) -> Result<FusionModel, FusionError> {
    match id {
        OAMNET_ID => {
            let cfg: OAMNetConfig = serde_json::from_value(config_json.clone()).map_err(|_| {
                FusionError::new(
                    FusionErrorKind::InvalidConfig,
                    "config",
                    id,
                    "OAMNet 配置字段类型无效或含未知字段",
                )
            })?;
            Ok(FusionModel::OAMNet(OAMNet::from_init_spec(
                cfg, seed, spec,
            )?))
        }
        WAFINET_ID => {
            let cfg: WaFiNetConfig = serde_json::from_value(config_json.clone()).map_err(|_| {
                FusionError::new(
                    FusionErrorKind::InvalidConfig,
                    "config",
                    id,
                    "WaFiNet 配置字段类型无效或含未知字段",
                )
            })?;
            Ok(FusionModel::WaFiNet(WaFiNet::from_init_spec(
                cfg, seed, spec,
            )?))
        }
        WAFINET_CTRL_ID => {
            let cfg: WaFiNetControlOnlyConfig = serde_json::from_value(config_json.clone())
                .map_err(|_| {
                    FusionError::new(
                        FusionErrorKind::InvalidConfig,
                        "config",
                        id,
                        "WaFiNetControlOnly 配置字段类型无效或含未知字段",
                    )
                })?;
            Ok(FusionModel::WaFiNetControlOnly(
                WaFiNetControlOnly::from_init_spec(cfg, seed, spec)?,
            ))
        }
        WAFINET_V2_ID => {
            let cfg: WaFiNetV2Config =
                serde_json::from_value(config_json.clone()).map_err(|_| {
                    FusionError::new(
                        FusionErrorKind::InvalidConfig,
                        "config",
                        id,
                        "WaFiNetV2 配置字段类型无效或含未知字段",
                    )
                })?;
            Ok(FusionModel::WaFiNetV2(WaFiNetV2::from_init_spec(
                cfg, seed, spec,
            )?))
        }
        other => Err(FusionError::new(
            FusionErrorKind::InvalidConfig,
            "id",
            other,
            "未知融合模型",
        )),
    }
}

pub(crate) fn rebuild_model(
    id: &str,
    config_json: &Value,
    params: &NamedTensors,
    f32_buf: &NamedTensors,
    i64_buf: &BTreeMap<String, i64>,
) -> Result<FusionModel, FusionError> {
    match id {
        OAMNET_ID => {
            let cfg: OAMNetConfig = serde_json::from_value(config_json.clone()).map_err(|_| {
                FusionError::new(
                    FusionErrorKind::InvalidConfig,
                    "config",
                    id,
                    "OAMNet 配置字段类型无效或含未知字段",
                )
            })?;
            Ok(FusionModel::OAMNet(OAMNet::from_state(cfg, params)?))
        }
        WAFINET_ID => {
            let cfg: WaFiNetConfig = serde_json::from_value(config_json.clone()).map_err(|_| {
                FusionError::new(
                    FusionErrorKind::InvalidConfig,
                    "config",
                    id,
                    "WaFiNet 配置字段类型无效或含未知字段",
                )
            })?;
            Ok(FusionModel::WaFiNet(WaFiNet::from_state(
                cfg, params, f32_buf, i64_buf,
            )?))
        }
        WAFINET_CTRL_ID => {
            let cfg: WaFiNetControlOnlyConfig = serde_json::from_value(config_json.clone())
                .map_err(|_| {
                    FusionError::new(
                        FusionErrorKind::InvalidConfig,
                        "config",
                        id,
                        "WaFiNetControlOnly 配置字段类型无效或含未知字段",
                    )
                })?;
            Ok(FusionModel::WaFiNetControlOnly(
                WaFiNetControlOnly::from_state(cfg, params, f32_buf, i64_buf)?,
            ))
        }
        WAFINET_V2_ID => {
            let cfg: WaFiNetV2Config =
                serde_json::from_value(config_json.clone()).map_err(|_| {
                    FusionError::new(
                        FusionErrorKind::InvalidConfig,
                        "config",
                        id,
                        "WaFiNetV2 配置字段类型无效或含未知字段",
                    )
                })?;
            Ok(FusionModel::WaFiNetV2(WaFiNetV2::from_state(
                cfg, params, f32_buf, i64_buf,
            )?))
        }
        other => Err(FusionError::new(
            FusionErrorKind::InvalidConfig,
            "id",
            other,
            "未知融合模型",
        )),
    }
}

/// 精确匹配 PyTorch `torch.optim.Adam(lr, betas=(0.9, 0.999), eps=eps)`。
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
        origin: &str,
    ) -> Result<NamedTensors, FusionError> {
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

fn params_to_vars(
    params: &NamedTensors,
    origin: &str,
) -> Result<(BTreeMap<String, Var>, NamedTensors), FusionError> {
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
    model: &mut FusionModel,
    xt: &Tensor,
    qv: &Tensor,
    qm: &Tensor,
    qa: &Tensor,
    train: bool,
) -> Result<Tensor, FusionError> {
    match model {
        FusionModel::OAMNet(m) => Ok(m.forward(xt, qv, qm, qa)?.mean),
        FusionModel::WaFiNet(m) => m.forward(xt, qv, train),
        FusionModel::WaFiNetControlOnly(m) => m.forward(xt, Some(qv), train),
        FusionModel::WaFiNetV2(m) => m.forward(xt, qv, train),
    }
}

fn population_mean_std(slice: &[f64], origin: &str) -> Result<(f64, f64), FusionError> {
    if slice.is_empty() {
        return Err(FusionError::new(
            FusionErrorKind::InvalidConfig,
            "values",
            origin,
            "训练切片不能为空",
        ));
    }
    let n = slice.len() as f64;
    let mean = slice.iter().copied().sum::<f64>() / n;
    let var = slice.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let std = var.sqrt();
    if !std.is_finite() {
        return Err(FusionError::new(
            FusionErrorKind::InvalidConfig,
            "values",
            origin,
            "训练段标准差非有限",
        ));
    }
    Ok((mean, if std == 0.0 { 1.0 } else { std }))
}

struct TrainDataset {
    mean: f64,
    scale: f64,
    xs: Vec<Vec<Vec<f32>>>,
    qs: Vec<Vec<f32>>,
    qms: Vec<Vec<f32>>,
    qas: Vec<Vec<f32>>,
    ys: Vec<Vec<Vec<f32>>>,
}

#[allow(clippy::too_many_arguments)]
fn build_train_dataset(
    series: &[f64],
    train_end: usize,
    seq_len: usize,
    control_dim: usize,
    quality_dim: usize,
    pred_len: usize,
    out_dim: usize,
    origin: &str,
) -> Result<TrainDataset, FusionError> {
    let (mean, scale) = population_mean_std(&series[..train_end], origin)?;
    let norm: Vec<f64> = series.iter().map(|v| (v - mean) / scale).collect();
    let total = norm.len();
    let span = seq_len.checked_add(pred_len).ok_or_else(|| {
        FusionError::new(
            FusionErrorKind::InvalidConfig,
            "window",
            origin,
            "窗口长度溢出",
        )
    })?;
    if total < span {
        return Err(FusionError::new(
            FusionErrorKind::InvalidInput,
            "values",
            origin,
            format!("序列长度 {total} 小于 seq_len + pred_len = {span}"),
        ));
    }
    let max_start = total - span;
    let mut xs = Vec::with_capacity(max_start + 1);
    let mut qs = Vec::with_capacity(max_start + 1);
    let mut qms = Vec::with_capacity(max_start + 1);
    let mut qas = Vec::with_capacity(max_start + 1);
    let mut ys = Vec::with_capacity(max_start + 1);

    for s in 0..=max_start {
        let mut win = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let mut row = Vec::with_capacity(control_dim);
            for c in 0..control_dim {
                let lag = if s + t >= c { norm[s + t - c] } else { norm[0] };
                row.push(
                    (0.72 * lag + 0.28 * (0.29 * ((s + t + 1) as f64) + 0.85 * (c as f64)).sin())
                        as f32,
                );
            }
            win.push(row);
        }
        xs.push(win);
        let q_row: Vec<f32> = (0..quality_dim)
            .map(|j| (0.35 + 0.2 * (0.41 * ((s + 1) as f64) + 0.7 * (j as f64)).cos()) as f32)
            .collect();
        qs.push(q_row);
        let mut qm_row: Vec<f32> = (0..quality_dim)
            .map(|j| if (s + j) % 5 != 0 { 1.0 } else { 0.0 })
            .collect();
        if qm_row.iter().sum::<f32>() == 0.0 {
            qm_row[0] = 1.0;
        }
        qms.push(qm_row);
        let qa_row: Vec<f32> = (0..quality_dim)
            .map(|j| (15.0 + 30.0 * (((s + j) % 4) as f64)) as f32)
            .collect();
        qas.push(qa_row);
        let mut y_win = Vec::with_capacity(pred_len);
        for h in 0..pred_len {
            let y_row: Vec<f32> = (0..out_dim)
                .map(|o| {
                    (norm[s + seq_len + h] + 0.1 * (o as f64) * (0.23 * ((s + h + 1) as f64)).sin())
                        as f32
                })
                .collect();
            y_win.push(y_row);
        }
        ys.push(y_win);
    }

    Ok(TrainDataset {
        mean,
        scale,
        xs,
        qs,
        qms,
        qas,
        ys,
    })
}

fn slice_batch(
    ds: &TrainDataset,
    indices: &[usize],
    seq_len: usize,
    control_dim: usize,
    quality_dim: usize,
    pred_len: usize,
    out_dim: usize,
    is_oamnet: bool,
    origin: &str,
) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor), FusionError> {
    if indices.is_empty() {
        return Err(FusionError::new(
            FusionErrorKind::InvalidInput,
            "indices",
            origin,
            "批次索引不能为空",
        ));
    }
    let batch = indices.len();
    let mut xf = Vec::with_capacity(batch * seq_len * control_dim);
    let mut qf = Vec::with_capacity(batch * quality_dim);
    let mut qmf = Vec::with_capacity(batch * quality_dim);
    let mut qaf = Vec::with_capacity(batch * quality_dim);
    let mut yf = Vec::with_capacity(batch * pred_len * out_dim);
    for &idx in indices {
        let xw = ds.xs.get(idx).ok_or_else(|| {
            FusionError::new(
                FusionErrorKind::InvalidInput,
                "indices",
                origin,
                "窗口索引越界",
            )
        })?;
        for row in xw {
            xf.extend_from_slice(row);
        }
        qf.extend_from_slice(&ds.qs[idx]);
        qmf.extend_from_slice(&ds.qms[idx]);
        qaf.extend_from_slice(&ds.qas[idx]);
        if is_oamnet {
            yf.extend_from_slice(&ds.ys[idx][0]);
        } else {
            for row in &ds.ys[idx] {
                yf.extend_from_slice(row);
            }
        }
    }
    let dev = &Device::Cpu;
    let xt = Tensor::from_vec(xf, (batch, seq_len, control_dim), dev)
        .map_err(|e| c_err(origin, "xb", e))?;
    let qt = Tensor::from_vec(qf, (batch, quality_dim), dev).map_err(|e| c_err(origin, "qb", e))?;
    let qmt =
        Tensor::from_vec(qmf, (batch, quality_dim), dev).map_err(|e| c_err(origin, "qmb", e))?;
    let qat =
        Tensor::from_vec(qaf, (batch, quality_dim), dev).map_err(|e| c_err(origin, "qab", e))?;
    let yt = if is_oamnet {
        Tensor::from_vec(yf, (batch, out_dim), dev)
    } else {
        Tensor::from_vec(yf, (batch, pred_len, out_dim), dev)
    }
    .map_err(|e| c_err(origin, "yb", e))?;
    Ok((xt, qt, qmt, qat, yt))
}

fn mse_loss(pred: &Tensor, target: &Tensor, origin: &str) -> Result<Tensor, FusionError> {
    pred.sub(target)
        .and_then(|d| d.sqr())
        .and_then(|s| s.mean_all())
        .map_err(|e| c_err(origin, "mse_loss", e))
}

fn metrics_mae_rmse(
    pred: &Tensor,
    target: &Tensor,
    origin: &str,
) -> Result<(f64, f64), FusionError> {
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

pub fn run_train_branch(id: &str, inputs: &Value, ctx: &RunContext) -> Result<Value, FusionError> {
    ctx.check().map_err(FusionError::from)?;
    let cfg_json = require_obj_field(inputs, "config", id)?;
    let seed = require_u64(inputs, "init_seed", id)?;
    let spec = parse_init_spec(inputs, id)?;
    let values: Vec<f64> = require_obj_field(inputs, "values", id)?
        .as_array()
        .ok_or_else(|| FusionError::new(FusionErrorKind::InvalidInput, "values", id, "期望数组"))?
        .iter()
        .map(|v| {
            v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| {
                FusionError::new(FusionErrorKind::InvalidInput, "values", id, "非有限数值")
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let train_end = require_usize(inputs, "train_end", id)?;
    if train_end == 0 || train_end > values.len() {
        return Err(FusionError::new(
            FusionErrorKind::InvalidInput,
            "train_end",
            id,
            format!("train_end={train_end} 越界"),
        ));
    }
    let seq_len = require_usize(inputs, "seq_len", id)?;
    let pred_len = require_usize(inputs, "pred_len", id)?;
    let control_dim = require_usize(inputs, "control_dim", id)?;
    let quality_dim = require_usize(inputs, "quality_dim", id)?;
    let out_dim = require_usize(inputs, "out_dim", id)?;
    let epochs = require_usize(inputs, "epochs", id)?;
    let batch_size = require_usize(inputs, "batch_size", id)?;
    if epochs == 0
        || batch_size == 0
        || seq_len == 0
        || pred_len == 0
        || control_dim == 0
        || quality_dim == 0
        || out_dim == 0
    {
        return Err(FusionError::new(
            FusionErrorKind::InvalidConfig,
            "config",
            id,
            "epochs、batch_size 与各维度必须大于 0",
        ));
    }
    let lr = require_f64(inputs, "lr", id)?;
    if lr <= 0.0 {
        return Err(FusionError::new(
            FusionErrorKind::InvalidConfig,
            "lr",
            id,
            "lr 须为正有限值",
        ));
    }
    if let Some(opt_name) = inputs.get("optimizer") {
        if opt_name.as_str() != Some("adam") {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "optimizer",
                id,
                "当前仅支持 optimizer == \"adam\"",
            ));
        }
    }
    let adam_eps = match inputs.get("adam_eps") {
        Some(v) => {
            let eps = v.as_f64().ok_or_else(|| {
                FusionError::new(
                    FusionErrorKind::InvalidInput,
                    "adam_eps",
                    id,
                    "adam_eps 期望正浮点数",
                )
            })?;
            if !eps.is_finite() || eps <= 0.0 {
                return Err(FusionError::new(
                    FusionErrorKind::InvalidConfig,
                    "adam_eps",
                    id,
                    "adam_eps 须为正有限值",
                ));
            }
            eps
        }
        None => 1e-8,
    };
    let missing_key = require_obj_field(inputs, "missing_key", id)?
        .as_str()
        .ok_or_else(|| {
            FusionError::new(
                FusionErrorKind::InvalidInput,
                "missing_key",
                id,
                "期望字符串",
            )
        })?;
    let train_idx = parse_usize_vec(require_obj_field(inputs, "train_idx", id)?, "train_idx", id)?;
    if train_idx.is_empty() {
        return Err(FusionError::new(
            FusionErrorKind::InvalidInput,
            "train_idx",
            id,
            "train_idx 不能为空",
        ));
    }
    let val_idx = parse_usize_vec(require_obj_field(inputs, "val_idx", id)?, "val_idx", id)?;
    let test_idx = parse_usize_vec(require_obj_field(inputs, "test_idx", id)?, "test_idx", id)?;
    let est_win = values
        .len()
        .saturating_sub(seq_len.saturating_add(pred_len))
        .saturating_add(1);
    let est_row_elems = seq_len
        .saturating_mul(control_dim)
        .saturating_add(quality_dim.saturating_mul(3))
        .saturating_add(pred_len.saturating_mul(out_dim));
    let est_bytes = values
        .len()
        .saturating_mul(std::mem::size_of::<f64>().saturating_mul(2))
        .saturating_add(
            train_idx
                .len()
                .saturating_add(val_idx.len())
                .saturating_add(test_idx.len())
                .saturating_mul(std::mem::size_of::<usize>()),
        )
        .saturating_add(
            est_win
                .saturating_mul(est_row_elems)
                .saturating_mul(std::mem::size_of::<f32>()),
        );
    let _train_permit = ctx.reserve(est_bytes).map_err(FusionError::from)?;

    let ds = build_train_dataset(
        &values,
        train_end,
        seq_len,
        control_dim,
        quality_dim,
        pred_len,
        out_dim,
        id,
    )?;
    let is_oamnet = id == OAMNET_ID;
    let mut model = init_model(id, cfg_json, seed, &spec)?;
    let init_sha = model.weights_sha256()?;
    let mut opt = AdamOptimizer::with_eps(lr, adam_eps);

    let mut batch_losses = Vec::new();
    let mut first_pred = Value::Null;
    let mut x_ctrl_grad = Value::Null;
    let mut x_qual_grad = Value::Null;
    let mut first_grad_l2 = serde_json::Map::new();
    let mut first_updated_l2 = serde_json::Map::new();
    let mut key_updated_weights = serde_json::Map::new();
    let mut val_maes = Vec::with_capacity(epochs);
    let mut val_rmses = Vec::with_capacity(epochs);
    let mut best_rmse = f64::INFINITY;
    let mut selected_epoch = 1usize;
    let mut best_state: Option<(NamedTensors, NamedTensors, BTreeMap<String, i64>)> = None;
    let mut step = 0usize;

    for epoch in 1..=epochs {
        ctx.check().map_err(FusionError::from)?;
        let mut start = 0usize;
        while start < train_idx.len() {
            ctx.check().map_err(FusionError::from)?;
            let end = (start + batch_size).min(train_idx.len());
            let chunk = &train_idx[start..end];
            let (xb, qb, qmb, qab, yb) = slice_batch(
                &ds,
                chunk,
                seq_len,
                control_dim,
                quality_dim,
                pred_len,
                out_dim,
                is_oamnet,
                id,
            )?;
            let params = model.named_parameters();
            let f32_buf = model.f32_buffers();
            let i64_buf = model.i64_buffers();
            let (vars, var_tensors) = params_to_vars(&params, id)?;
            let mut work = rebuild_model(id, cfg_json, &var_tensors, &f32_buf, &i64_buf)?;

            let (xb_in, qb_in, x_var, q_var) = if step == 0 {
                let xv = Var::from_tensor(&xb).map_err(|e| c_err(id, "xb_var", e))?;
                let qv = Var::from_tensor(&qb).map_err(|e| c_err(id, "qb_var", e))?;
                (
                    xv.as_tensor().clone(),
                    qv.as_tensor().clone(),
                    Some(xv),
                    Some(qv),
                )
            } else {
                (xb.clone(), qb.clone(), None, None)
            };

            let pred = forward_model(&mut work, &xb_in, &qb_in, &qmb, &qab, true)?;
            if !tensor_all_finite(&pred, id, "train_pred")? {
                return Err(FusionError::new(
                    FusionErrorKind::Tensor,
                    "train_pred",
                    id,
                    "训练前向含非有限值",
                ));
            }
            let loss = mse_loss(&pred, &yb, id)?;
            let loss_val = loss.to_scalar::<f32>().map_err(|e| c_err(id, "loss", e))? as f64;
            if !loss_val.is_finite() {
                return Err(FusionError::new(
                    FusionErrorKind::Tensor,
                    "loss",
                    id,
                    "训练损失非有限",
                ));
            }
            let grads_store = loss.backward().map_err(|e| c_err(id, "backward", e))?;
            batch_losses.push(loss_val);

            let mut named_grads = BTreeMap::new();
            for (k, v) in &vars {
                if let Some(g) = grads_store.get(v.as_tensor()) {
                    named_grads.insert(k.clone(), g.detach());
                }
            }
            if step == 0 {
                first_pred = tensor_to_json(&pred, id, "first_pred")?;
                let gx = match x_var.as_ref().and_then(|v| grads_store.get(v.as_tensor())) {
                    Some(g) => g.detach(),
                    None => Tensor::zeros(xb.dims(), DType::F32, &Device::Cpu)
                        .map_err(|e| c_err(id, "gx_zero", e))?,
                };
                let gq = match q_var.as_ref().and_then(|v| grads_store.get(v.as_tensor())) {
                    Some(g) => g.detach(),
                    None => Tensor::zeros(qb.dims(), DType::F32, &Device::Cpu)
                        .map_err(|e| c_err(id, "gq_zero", e))?,
                };
                x_ctrl_grad = tensor_to_json(&gx, id, "x_control_grad")?;
                x_qual_grad = tensor_to_json(&gq, id, "x_quality_grad")?;
                for k in params.keys() {
                    let l2 = match named_grads.get(k) {
                        Some(g) => tensor_l2_f64(g, id, k)?,
                        None => 0.0,
                    };
                    first_grad_l2.insert(k.clone(), json!(l2));
                }
            }

            let updated_params = opt.step(&params, &named_grads, id)?;
            let new_f32_buf = work.f32_buffers();
            let new_i64_buf = work.i64_buffers();
            if step == 0 {
                let keys: Vec<String> = updated_params.keys().cloned().collect();
                for k in &keys {
                    first_updated_l2
                        .insert(k.clone(), json!(tensor_l2_f64(&updated_params[k], id, k)?));
                }
                let mut picked = Vec::new();
                for k in keys.iter().take(2) {
                    picked.push(k.clone());
                }
                let tail_start = keys.len().saturating_sub(2);
                for k in keys.iter().skip(tail_start) {
                    picked.push(k.clone());
                }
                for k in picked {
                    key_updated_weights
                        .insert(k.clone(), tensor_to_json(&updated_params[&k], id, &k)?);
                }
            }
            model = rebuild_model(id, cfg_json, &updated_params, &new_f32_buf, &new_i64_buf)?;
            step += 1;
            start = end;
        }

        let (vx, vq, vqm, vqa, vy) = slice_batch(
            &ds,
            &val_idx,
            seq_len,
            control_dim,
            quality_dim,
            pred_len,
            out_dim,
            is_oamnet,
            id,
        )?;
        let vp = forward_model(&mut model, &vx, &vq, &vqm, &vqa, false)?;
        let vp_raw = vp
            .affine(ds.scale, ds.mean)
            .map_err(|e| c_err(id, "vp_raw", e))?;
        let vy_raw = vy
            .affine(ds.scale, ds.mean)
            .map_err(|e| c_err(id, "vy_raw", e))?;
        let (v_mae, v_rmse) = metrics_mae_rmse(&vp_raw, &vy_raw, id)?;
        if !v_mae.is_finite() || !v_rmse.is_finite() {
            return Err(FusionError::new(
                FusionErrorKind::Tensor,
                "val_metrics",
                id,
                "验证指标含非有限值",
            ));
        }
        val_maes.push(v_mae);
        val_rmses.push(v_rmse);
        if epoch == 1 || v_rmse < best_rmse {
            best_rmse = v_rmse;
            selected_epoch = epoch;
            best_state = Some((
                model.named_parameters(),
                model.f32_buffers(),
                model.i64_buffers(),
            ));
        }
    }

    let (bp, bfb, bib) = best_state.ok_or_else(|| {
        FusionError::new(FusionErrorKind::Core, "best_state", id, "缺少最佳检查点")
    })?;
    let mut best_model = rebuild_model(id, cfg_json, &bp, &bfb, &bib)?;
    let (tx, tq, tqm, tqa, ty) = slice_batch(
        &ds,
        &test_idx,
        seq_len,
        control_dim,
        quality_dim,
        pred_len,
        out_dim,
        is_oamnet,
        id,
    )?;
    let tp = forward_model(&mut best_model, &tx, &tq, &tqm, &tqa, false)?;
    let tp_raw = tp
        .affine(ds.scale, ds.mean)
        .map_err(|e| c_err(id, "tp_raw", e))?;
    let ty_raw = ty
        .affine(ds.scale, ds.mean)
        .map_err(|e| c_err(id, "ty_raw", e))?;
    let (t_mae, t_rmse) = metrics_mae_rmse(&tp_raw, &ty_raw, id)?;
    if !t_mae.is_finite() || !t_rmse.is_finite() {
        return Err(FusionError::new(
            FusionErrorKind::Tensor,
            "test_metrics",
            id,
            "测试指标含非有限值",
        ));
    }

    let tmp = tempfile::tempdir()
        .map_err(|e| FusionError::new(FusionErrorKind::Io, "tempdir", id, e.to_string()))?;
    let pkg_dir = tmp.path().join("pkg");
    best_model.save_inference(&pkg_dir, Some(ctx))?;
    let mut reloaded = FusionModel::load_inference(
        &pkg_dir,
        id,
        &best_model.config_json()?,
        best_model.control_channel_count(),
        ctx,
    )?;
    let rp = forward_model(&mut reloaded, &tx, &tq, &tqm, &tqa, false)?;
    let rp_raw = rp
        .affine(ds.scale, ds.mean)
        .map_err(|e| c_err(id, "rp_raw", e))?;

    let mut bad_p = bp.clone();
    let mut bad_fb = bfb.clone();
    let mut bad_ib = bib.clone();
    bad_p.remove(missing_key);
    bad_fb.remove(missing_key);
    bad_ib.remove(missing_key);
    let missing_err = match rebuild_model(id, cfg_json, &bad_p, &bad_fb, &bad_ib) {
        Ok(_) => "accepted",
        Err(e) => e.python_error_name(),
    };

    let mut out = serde_json::Map::new();
    out.insert("mean".into(), json!(ds.mean));
    out.insert("scale".into(), json!(ds.scale));
    out.insert("initial_weights_sha256".into(), json!(init_sha));
    out.insert("batch_losses".into(), json!(batch_losses));
    out.insert("first_pred".into(), first_pred);
    out.insert("x_control_grad".into(), x_ctrl_grad);
    out.insert("x_quality_grad".into(), x_qual_grad);
    out.insert("first_grad_l2".into(), Value::Object(first_grad_l2));
    out.insert("first_updated_l2".into(), Value::Object(first_updated_l2));
    out.insert(
        "key_updated_weights".into(),
        Value::Object(key_updated_weights),
    );
    out.insert("selected_epoch".into(), json!(selected_epoch));
    out.insert("val_maes".into(), json!(val_maes));
    out.insert("val_rmses".into(), json!(val_rmses));
    out.insert(
        "test_pred".into(),
        tensor_to_json(&tp_raw, id, "test_pred")?,
    );
    out.insert("test_mae".into(), json!(t_mae));
    out.insert("test_rmse".into(), json!(t_rmse));
    out.insert(
        "reloaded_test_pred".into(),
        tensor_to_json(&rp_raw, id, "reloaded_test_pred")?,
    );
    out.insert("missing_key_error".into(), json!(missing_err));

    if matches!(id, WAFINET_ID | WAFINET_CTRL_ID) {
        let mut f32_map = serde_json::Map::new();
        for (k, t) in &bfb {
            if k.ends_with("running_mean") || k.ends_with("running_var") {
                f32_map.insert(k.clone(), tensor_to_json(t, id, k)?);
            }
        }
        let mut i64_map = serde_json::Map::new();
        for (k, &v) in &bib {
            if k.ends_with("num_batches_tracked") {
                i64_map.insert(k.clone(), json!(v));
            }
        }
        out.insert("updated_f32_buffers".into(), Value::Object(f32_map));
        out.insert("updated_i64_buffers".into(), Value::Object(i64_map));
    }
    Ok(Value::Object(out))
}

fn parse_i64_vec(v: &Value, field: &str, origin: &str) -> Result<Vec<i64>, FusionError> {
    let arr = v.as_array().ok_or_else(|| {
        FusionError::new(FusionErrorKind::InvalidInput, field, origin, "期望整数数组")
    })?;
    arr.iter()
        .map(|item| {
            item.as_i64().ok_or_else(|| {
                FusionError::new(FusionErrorKind::InvalidInput, field, origin, "期望整数")
            })
        })
        .collect()
}

fn parse_assays(v: &Value, field: &str, origin: &str) -> Result<Vec<AssayRecord>, FusionError> {
    serde_json::from_value(v.clone()).map_err(|_| {
        FusionError::new(
            FusionErrorKind::InvalidInput,
            field,
            origin,
            "化验记录字段类型无效或含未知字段",
        )
    })
}

fn flatten_2d_f32(rows: &[Vec<f32>], origin: &str, field: &str) -> Result<Tensor, FusionError> {
    let r = rows.len();
    if r == 0 || rows[0].is_empty() {
        return Err(FusionError::new(
            FusionErrorKind::InvalidInput,
            field,
            origin,
            "二维数组不能为空",
        ));
    }
    let c = rows[0].len();
    let mut flat = Vec::with_capacity(r * c);
    for row in rows {
        if row.len() != c {
            return Err(FusionError::new(
                FusionErrorKind::InvalidInput,
                field,
                origin,
                "二维数组宽度不一致",
            ));
        }
        flat.extend_from_slice(row);
    }
    Tensor::from_vec(flat, (r, c), &Device::Cpu).map_err(|e| c_err(origin, field, e))
}

fn flatten_2d_f64_to_f32(
    rows: &[Vec<f64>],
    origin: &str,
    field: &str,
) -> Result<Tensor, FusionError> {
    let r = rows.len();
    if r == 0 || rows[0].is_empty() {
        return Err(FusionError::new(
            FusionErrorKind::InvalidInput,
            field,
            origin,
            "二维数组不能为空",
        ));
    }
    let c = rows[0].len();
    let mut flat = Vec::with_capacity(r * c);
    for row in rows {
        if row.len() != c {
            return Err(FusionError::new(
                FusionErrorKind::InvalidInput,
                field,
                origin,
                "二维数组宽度不一致",
            ));
        }
        for &v in row {
            if !v.is_finite() || !(v as f32).is_finite() {
                return Err(FusionError::new(
                    FusionErrorKind::InvalidInput,
                    field,
                    origin,
                    "二维数组包含非有限值或超出 f32 范围",
                ));
            }
            flat.push(v as f32);
        }
    }
    Tensor::from_vec(flat, (r, c), &Device::Cpu).map_err(|e| c_err(origin, field, e))
}

pub fn run_minute_trace(id: &str, inputs: &Value, ctx: &RunContext) -> Result<Value, FusionError> {
    ctx.check().map_err(FusionError::from)?;
    let cfg_json = require_obj_field(inputs, "config", id)?;
    let seed = require_u64(inputs, "init_seed", id)?;
    let spec = parse_init_spec(inputs, id)?;
    let fit_range = parse_usize_vec(require_obj_field(inputs, "fit_range", id)?, "fit_range", id)?;
    if fit_range.len() != 2 || fit_range[0] >= fit_range[1] {
        return Err(FusionError::new(
            FusionErrorKind::InvalidInput,
            "fit_range",
            id,
            "fit_range 须为严格递增的二元区间 [start, end]",
        ));
    }
    let mean = require_f64(inputs, "mean", id)?;
    let scale = require_f64(inputs, "scale", id)?;
    if scale <= 0.0 {
        return Err(FusionError::new(
            FusionErrorKind::InvalidInput,
            "scale",
            id,
            "scale 须为正有限值",
        ));
    }
    let timestamps_ms = parse_i64_vec(
        require_obj_field(inputs, "timestamps_ms", id)?,
        "timestamps_ms",
        id,
    )?;
    if timestamps_ms.is_empty() || timestamps_ms.windows(2).any(|w| w[1] <= w[0]) {
        return Err(FusionError::new(
            FusionErrorKind::InvalidInput,
            "timestamps_ms",
            id,
            "timestamps_ms 须非空且严格递增",
        ));
    }
    let cutoff_ms = require_obj_field(inputs, "cutoff_ms", id)?
        .as_i64()
        .ok_or_else(|| {
            FusionError::new(FusionErrorKind::InvalidInput, "cutoff_ms", id, "期望整数")
        })?;
    let probe_time_ms = require_obj_field(inputs, "probe_time_ms", id)?
        .as_i64()
        .ok_or_else(|| {
            FusionError::new(
                FusionErrorKind::InvalidInput,
                "probe_time_ms",
                id,
                "期望整数",
            )
        })?;
    let x_time = parse_f32_tensor(require_obj_field(inputs, "x_time", id)?, "x_time", id)?;
    if x_time.dims().first().copied() != Some(timestamps_ms.len()) {
        return Err(FusionError::new(
            FusionErrorKind::InvalidInput,
            "x_time",
            id,
            "x_time 首维须与 timestamps_ms 长度一致",
        ));
    }
    let _trace_permit = ctx
        .reserve(
            x_time
                .elem_count()
                .saturating_mul(std::mem::size_of::<f32>())
                .saturating_add(
                    timestamps_ms
                        .len()
                        .saturating_mul(std::mem::size_of::<i64>()),
                ),
        )
        .map_err(FusionError::from)?;
    let cutoff_count = timestamps_ms.iter().filter(|&&t| t <= cutoff_ms).count();
    if cutoff_count == 0 {
        return Err(FusionError::new(
            FusionErrorKind::InvalidInput,
            "cutoff_ms",
            id,
            "cutoff_ms 早于全部 timestamps_ms，无法执行因果前缀比对",
        ));
    }
    let assays_base_val = require_obj_field(inputs, "assays_base", id)?;
    let assays_rw_val = require_obj_field(inputs, "assays_future_rewritten", id)?;
    let assays_dl_val = require_obj_field(inputs, "assays_delayed", id)?;
    let raw_assay_count = [assays_base_val, assays_rw_val, assays_dl_val]
        .into_iter()
        .try_fold(0usize, |acc, v| {
            v.as_array()
                .map(|a| acc.saturating_add(a.len()))
                .ok_or_else(|| {
                    FusionError::new(
                        FusionErrorKind::InvalidInput,
                        "assays",
                        id,
                        "期望化验记录数组",
                    )
                })
        })?;
    let mut model = init_model(id, cfg_json, seed, &spec)?;
    let (quality_dim, max_age) = match &model {
        FusionModel::OAMNet(m) => (m.config.quality_dim, m.config.max_quality_age_minutes),
        FusionModel::WaFiNet(m) => (m.config.quality_input_size, 180.0),
        FusionModel::WaFiNetControlOnly(m) => (m.config.quality_input_size, 180.0),
        FusionModel::WaFiNetV2(m) => (m.config.quality_input_size, 180.0),
    };
    let res_cell_bytes = std::mem::size_of::<f32>()
        .saturating_mul(5)
        .saturating_add(std::mem::size_of::<f64>())
        .saturating_add(std::mem::size_of::<Option<i64>>());
    let pre_assays_bytes = raw_assay_count
        .saturating_mul(std::mem::size_of::<AssayRecord>().saturating_mul(2))
        .saturating_add(
            timestamps_ms
                .len()
                .saturating_mul(quality_dim)
                .saturating_mul(res_cell_bytes)
                .saturating_mul(3),
        );
    let _assays_permit = ctx.reserve(pre_assays_bytes).map_err(FusionError::from)?;
    let assays_base = parse_assays(assays_base_val, "assays_base", id)?;
    let assays_rw = parse_assays(assays_rw_val, "assays_future_rewritten", id)?;
    let assays_dl = parse_assays(assays_dl_val, "assays_delayed", id)?;
    let probe_idx = timestamps_ms
        .iter()
        .position(|&t| t == probe_time_ms)
        .ok_or_else(|| {
            FusionError::new(
                FusionErrorKind::InvalidInput,
                "probe_time_ms",
                id,
                "probe_time_ms 未出现在 timestamps_ms 中",
            )
        })?;

    let mut eval_assays = |assays: &[AssayRecord]| {
        let res = resolve_causal_quality(&timestamps_ms, assays, quality_dim, max_age)?;
        let qv = flatten_2d_f32(&res.values, id, "qv")?;
        let qm = flatten_2d_f32(&res.masks, id, "qm")?;
        let qa = flatten_2d_f64_to_f32(&res.ages_min, id, "qa")?;
        let raw = forward_model(&mut model, &x_time, &qv, &qm, &qa, false)?;
        let out = raw
            .affine(scale, mean)
            .map_err(|e| c_err(id, "trace_out", e))?;
        Ok::<_, FusionError>((out, res))
    };

    let (preds, res_base) = eval_assays(&assays_base)?;
    let (preds_rw, _res_rw) = eval_assays(&assays_rw)?;
    let (preds_dl, res_dl) = eval_assays(&assays_dl)?;

    ctx.check().map_err(FusionError::from)?;
    let rw_diff = tensor_max_abs_f64(
        &preds
            .narrow(0, 0, cutoff_count)
            .and_then(|a| a.sub(&preds_rw.narrow(0, 0, cutoff_count)?))
            .map_err(|e| c_err(id, "rw_diff", e))?,
        id,
        "rw_diff",
    )?;
    let dl_diff = tensor_max_abs_f64(
        &preds
            .narrow(0, probe_idx, 1)
            .and_then(|a| a.sub(&preds_dl.narrow(0, probe_idx, 1)?))
            .map_err(|e| c_err(id, "dl_diff", e))?,
        id,
        "dl_diff",
    )?;

    let is_ctrl_only = id == WAFINET_CTRL_ID;
    let (source, av_out, age_out, av_dl_out) = if is_ctrl_only {
        let null_av: Vec<Vec<Option<i64>>> = vec![vec![None; quality_dim]; timestamps_ms.len()];
        let null_age: Vec<Vec<Option<f64>>> = vec![vec![None; quality_dim]; timestamps_ms.len()];
        (
            "control_only",
            json!(null_av),
            json!(null_age),
            json!(null_av),
        )
    } else {
        (
            "control_and_causal_quality",
            json!(res_base.available_time_ms),
            json!(res_base.ages_min),
            json!(res_dl.available_time_ms),
        )
    };

    let mut out = serde_json::Map::new();
    out.insert("generator_model_id".into(), json!(id));
    out.insert("fit_range".into(), json!(fit_range));
    out.insert("source".into(), json!(source));
    out.insert("cutoff_ms".into(), json!(cutoff_ms));
    out.insert("probe_time_ms".into(), json!(probe_time_ms));
    out.insert("timestamps_ms".into(), json!(timestamps_ms));
    out.insert("quality_available_time_ms".into(), av_out);
    out.insert("quality_age_minutes".into(), age_out);
    out.insert(
        "predictions".into(),
        tensor_to_json(&preds, id, "predictions")?,
    );
    out.insert("future_rewrite_max_diff".into(), json!(rw_diff));
    out.insert("delayed_assay_effect".into(), json!(dl_diff));
    out.insert("delayed_quality_available_time_ms".into(), av_dl_out);
    if is_ctrl_only {
        out.insert("delayed_assay_max_diff".into(), json!(dl_diff));
    }
    Ok(Value::Object(out))
}
