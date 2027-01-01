//! Mamba-1 模型族（#22）原生 Adam 训练器、张量/JSON 解析与公共辅助。

use std::collections::BTreeMap;

use candle_core::{Device, Tensor, Var};
use its_core::RunContext;
use its_models::mamba::package::AnyMambaModel;
use its_models::mamba::{
    ITRANSFORMER_MAMBA_MOE_ID, ITransformerMambaMoe, ITransformerMambaMoeConfig, InitSpec,
    MAMBA_ID, MAMBA_SIMPLE_ID, MAMBA_SOFT_ID, Mamba, MambaConfig, MambaError, MambaErrorKind,
    MambaModel, MambaSimple, MambaSimpleConfig, MambaSoftSensor, MambaSoftSensorConfig,
    NamedTensors, POWER_MAMBA_ID, PowerMamba, PowerMambaConfig, weights_sha256,
};
use serde_json::{Map, Value, json};

pub mod reference;

pub(crate) fn c_err(origin: &str, field: &str, e: candle_core::Error) -> MambaError {
    MambaError::new(MambaErrorKind::Tensor, field, origin, e.to_string())
}

pub(crate) fn require_obj_field<'a>(
    inputs: &'a Value,
    key: &str,
    origin: &str,
) -> Result<&'a Value, MambaError> {
    inputs.get(key).ok_or_else(|| {
        MambaError::new(
            MambaErrorKind::InvalidInput,
            key,
            origin,
            format!("缺少字段 {key}"),
        )
    })
}

pub(crate) fn require_u64(inputs: &Value, key: &str, origin: &str) -> Result<u64, MambaError> {
    require_obj_field(inputs, key, origin)?
        .as_u64()
        .ok_or_else(|| {
            MambaError::new(
                MambaErrorKind::InvalidInput,
                key,
                origin,
                format!("{key} 期望非负整数"),
            )
        })
}

pub(crate) fn require_usize(inputs: &Value, key: &str, origin: &str) -> Result<usize, MambaError> {
    usize::try_from(require_u64(inputs, key, origin)?).map_err(|_| {
        MambaError::new(
            MambaErrorKind::InvalidInput,
            key,
            origin,
            format!("{key} 超出 usize 范围"),
        )
    })
}

pub(crate) fn require_f64(inputs: &Value, key: &str, origin: &str) -> Result<f64, MambaError> {
    let v = require_obj_field(inputs, key, origin)?
        .as_f64()
        .ok_or_else(|| {
            MambaError::new(
                MambaErrorKind::InvalidInput,
                key,
                origin,
                format!("{key} 期望有限浮点数"),
            )
        })?;
    if !v.is_finite() {
        return Err(MambaError::new(
            MambaErrorKind::InvalidInput,
            key,
            origin,
            format!("{key} 含非有限值"),
        ));
    }
    Ok(v)
}

pub(crate) fn require_str<'a>(
    inputs: &'a Value,
    key: &str,
    origin: &str,
) -> Result<&'a str, MambaError> {
    require_obj_field(inputs, key, origin)?
        .as_str()
        .ok_or_else(|| {
            MambaError::new(
                MambaErrorKind::InvalidInput,
                key,
                origin,
                format!("{key} 期望字符串"),
            )
        })
}

pub(crate) fn parse_init_spec(inputs: &Value, origin: &str) -> Result<InitSpec, MambaError> {
    match inputs.get("init_spec") {
        Some(v) => {
            let spec: InitSpec = serde_json::from_value(v.clone()).map_err(|_| {
                MambaError::new(
                    MambaErrorKind::InvalidConfig,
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

pub(crate) fn parse_f32_tensor(v: &Value, field: &str, origin: &str) -> Result<Tensor, MambaError> {
    const MAX_DEPTH: usize = 8;
    fn gather(
        v: &Value,
        shape: &mut Vec<usize>,
        data: &mut Vec<f32>,
        depth: usize,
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
                    return Err("张量各行长度不一致".into());
                }
                for item in arr {
                    gather(item, shape, data, depth + 1)?;
                }
                Ok(())
            }
            Value::Number(n) => {
                let val = n.as_f64().ok_or_else(|| "张量元素非有限数值".to_owned())?;
                if !val.is_finite() {
                    return Err("张量元素含非有限数值".into());
                }
                let f = val as f32;
                if !f.is_finite() {
                    return Err("张量元素转 f32 溢出".into());
                }
                data.push(f);
                Ok(())
            }
            _ => Err("张量元素须为数值或嵌套数组".into()),
        }
    }
    let mut shape = Vec::new();
    let mut data = Vec::new();
    gather(v, &mut shape, &mut data, 0)
        .map_err(|msg| MambaError::new(MambaErrorKind::InvalidInput, field, origin, msg))?;
    Tensor::from_vec(data, shape.as_slice(), &Device::Cpu).map_err(|e| c_err(origin, field, e))
}

pub(crate) fn parse_bool_matrix(
    v: &Value,
    field: &str,
    origin: &str,
) -> Result<Vec<Vec<bool>>, MambaError> {
    let rows = v.as_array().ok_or_else(|| {
        MambaError::new(
            MambaErrorKind::InvalidInput,
            field,
            origin,
            "期望二维布尔数组",
        )
    })?;
    if rows.is_empty() {
        return Err(MambaError::new(
            MambaErrorKind::InvalidInput,
            field,
            origin,
            "布尔矩阵不能为空",
        ));
    }
    let mut out = Vec::with_capacity(rows.len());
    let mut width = None;
    for row in rows {
        let cols = row.as_array().ok_or_else(|| {
            MambaError::new(
                MambaErrorKind::InvalidInput,
                field,
                origin,
                "布尔矩阵行须为数组",
            )
        })?;
        if cols.is_empty() {
            return Err(MambaError::new(
                MambaErrorKind::InvalidInput,
                field,
                origin,
                "布尔矩阵行不能为空",
            ));
        }
        match width {
            None => width = Some(cols.len()),
            Some(w) if w != cols.len() => {
                return Err(MambaError::new(
                    MambaErrorKind::InvalidInput,
                    field,
                    origin,
                    "布尔矩阵各行长度不一致",
                ));
            }
            Some(_) => {}
        }
        let mut r = Vec::with_capacity(cols.len());
        for cell in cols {
            r.push(cell.as_bool().ok_or_else(|| {
                MambaError::new(
                    MambaErrorKind::InvalidInput,
                    field,
                    origin,
                    "布尔矩阵元素须为 bool",
                )
            })?);
        }
        out.push(r);
    }
    Ok(out)
}

pub(crate) fn parse_f64_vec(
    inputs: &Value,
    key: &str,
    origin: &str,
) -> Result<Vec<f64>, MambaError> {
    let arr = require_obj_field(inputs, key, origin)?
        .as_array()
        .ok_or_else(|| {
            MambaError::new(MambaErrorKind::InvalidInput, key, origin, "期望浮点数组")
        })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let v = item.as_f64().ok_or_else(|| {
            MambaError::new(
                MambaErrorKind::InvalidInput,
                key,
                origin,
                "数组元素须为浮点数",
            )
        })?;
        if !v.is_finite() {
            return Err(MambaError::new(
                MambaErrorKind::InvalidInput,
                key,
                origin,
                "数组含非有限值",
            ));
        }
        out.push(v);
    }
    Ok(out)
}

pub(crate) fn parse_usize_vec(
    inputs: &Value,
    key: &str,
    origin: &str,
) -> Result<Vec<usize>, MambaError> {
    let arr = require_obj_field(inputs, key, origin)?
        .as_array()
        .ok_or_else(|| {
            MambaError::new(MambaErrorKind::InvalidInput, key, origin, "期望整数数组")
        })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let v = item.as_u64().ok_or_else(|| {
            MambaError::new(
                MambaErrorKind::InvalidInput,
                key,
                origin,
                "索引须为非负整数",
            )
        })?;
        out.push(usize::try_from(v).map_err(|_| {
            MambaError::new(
                MambaErrorKind::InvalidInput,
                key,
                origin,
                "索引超出 usize 范围",
            )
        })?);
    }
    Ok(out)
}

pub(crate) fn tensor_to_json(t: &Tensor, origin: &str, field: &str) -> Result<Value, MambaError> {
    let dims = t.dims();
    let flat = t
        .detach()
        .contiguous()
        .and_then(|c| c.flatten_all())
        .and_then(|c| c.to_vec1::<f32>())
        .map_err(|e| c_err(origin, field, e))?;
    if flat.iter().any(|v| !v.is_finite()) {
        return Err(MambaError::new(
            MambaErrorKind::Tensor,
            field,
            origin,
            "输出张量含非有限值",
        ));
    }
    fn build(slice: &[f32], dims: &[usize]) -> Result<Value, MambaError> {
        if dims.is_empty() {
            let n = serde_json::Number::from_f64(slice[0] as f64).ok_or_else(|| {
                MambaError::new(
                    MambaErrorKind::Tensor,
                    "json",
                    "tensor_to_json",
                    "非有限浮点数",
                )
            })?;
            return Ok(Value::Number(n));
        }
        let len = dims[0];
        let stride = if len == 0 { 0 } else { slice.len() / len };
        let mut arr = Vec::with_capacity(len);
        for i in 0..len {
            arr.push(build(&slice[i * stride..(i + 1) * stride], &dims[1..])?);
        }
        Ok(Value::Array(arr))
    }
    build(&flat, dims)
}

pub(crate) fn tensor_all_finite(t: &Tensor, origin: &str, field: &str) -> Result<bool, MambaError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|c| c.flatten_all())
        .and_then(|c| c.to_vec1::<f32>())
        .map_err(|e| c_err(origin, field, e))?;
    Ok(vals.iter().all(|v| v.is_finite()))
}

pub(crate) fn tensor_l2_f64(t: &Tensor, origin: &str, field: &str) -> Result<f64, MambaError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|c| c.flatten_all())
        .and_then(|c| c.to_vec1::<f32>())
        .map_err(|e| c_err(origin, field, e))?;
    Ok(vals
        .into_iter()
        .map(|v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt())
}

pub(crate) fn tensors_bit_equal(
    a: &Tensor,
    b: &Tensor,
    origin: &str,
    field: &str,
) -> Result<bool, MambaError> {
    if a.dims() != b.dims() {
        return Ok(false);
    }
    let va = a
        .detach()
        .contiguous()
        .and_then(|c| c.flatten_all())
        .and_then(|c| c.to_vec1::<f32>())
        .map_err(|e| c_err(origin, field, e))?;
    let vb = b
        .detach()
        .contiguous()
        .and_then(|c| c.flatten_all())
        .and_then(|c| c.to_vec1::<f32>())
        .map_err(|e| c_err(origin, field, e))?;
    Ok(va.len() == vb.len() && va.iter().zip(&vb).all(|(x, y)| x.to_bits() == y.to_bits()))
}

pub(crate) fn mse_loss(pred: &Tensor, target: &Tensor, origin: &str) -> Result<Tensor, MambaError> {
    pred.sub(target)
        .and_then(|d| d.sqr()?.mean_all())
        .map_err(|e| c_err(origin, "mse_loss", e))
}

pub(crate) fn mae_rmse_f64(
    pred: &Tensor,
    target: &Tensor,
    origin: &str,
) -> Result<(f64, f64), MambaError> {
    let p = pred
        .detach()
        .contiguous()
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| c_err(origin, "pred", e))?;
    let y = target
        .detach()
        .contiguous()
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| c_err(origin, "target", e))?;
    if p.len() != y.len() || p.is_empty() {
        return Err(MambaError::new(
            MambaErrorKind::InvalidInput,
            "metrics",
            origin,
            "预测与目标元素数不一致或为空",
        ));
    }
    let mut abs_sum = 0.0_f64;
    let mut sq_sum = 0.0_f64;
    for (pv, yv) in p.iter().zip(&y) {
        let d = (*pv as f64) - (*yv as f64);
        abs_sum += d.abs();
        sq_sum += d * d;
    }
    let n = p.len() as f64;
    Ok((abs_sum / n, (sq_sum / n).sqrt()))
}

pub struct AdamOptimizer {
    vars: Vec<(String, Var)>,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    steps: Vec<u64>,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
}

impl AdamOptimizer {
    pub fn new(params: &NamedTensors, lr: f64, origin: &str) -> Result<Self, MambaError> {
        if !lr.is_finite() || lr <= 0.0 {
            return Err(MambaError::new(
                MambaErrorKind::InvalidConfig,
                "lr",
                origin,
                "Adam 学习率须为正有限浮点数",
            ));
        }
        let mut vars = Vec::with_capacity(params.len());
        let mut m = Vec::with_capacity(params.len());
        let mut v = Vec::with_capacity(params.len());
        for (k, t) in params {
            let var = Var::from_tensor(t).map_err(|e| c_err(origin, k, e))?;
            let n = t.elem_count();
            vars.push((k.clone(), var));
            m.push(vec![0.0_f32; n]);
            v.push(vec![0.0_f32; n]);
        }
        let n_params = params.len();
        Ok(Self {
            vars,
            m,
            v,
            steps: vec![0; n_params],
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        })
    }

    pub fn params_map(&self) -> NamedTensors {
        self.vars
            .iter()
            .map(|(k, var)| (k.clone(), var.as_tensor().clone()))
            .collect()
    }

    pub fn snapshot_map(&self, origin: &str) -> Result<NamedTensors, MambaError> {
        let mut out = NamedTensors::new();
        for (k, var) in &self.vars {
            let copied = var
                .as_tensor()
                .detach()
                .copy()
                .map_err(|e| c_err(origin, k, e))?;
            out.insert(k.clone(), copied);
        }
        Ok(out)
    }

    pub fn grad_l2_map(
        &self,
        grads: &candle_core::backprop::GradStore,
        origin: &str,
    ) -> Result<Map<String, Value>, MambaError> {
        let mut out = Map::new();
        for (k, var) in &self.vars {
            let norm = match grads.get(var.as_tensor()) {
                Some(g) => tensor_l2_f64(g, origin, k)?,
                None => 0.0,
            };
            let n = serde_json::Number::from_f64(norm).ok_or_else(|| {
                MambaError::new(MambaErrorKind::Tensor, k, origin, "梯度 L2 非有限值")
            })?;
            out.insert(k.clone(), Value::Number(n));
        }
        Ok(out)
    }

    pub fn param_l2_map(&self, origin: &str) -> Result<Map<String, Value>, MambaError> {
        let mut out = Map::new();
        for (k, var) in &self.vars {
            let norm = tensor_l2_f64(var.as_tensor(), origin, k)?;
            let n = serde_json::Number::from_f64(norm).ok_or_else(|| {
                MambaError::new(MambaErrorKind::Tensor, k, origin, "参数 L2 非有限值")
            })?;
            out.insert(k.clone(), Value::Number(n));
        }
        Ok(out)
    }

    pub fn step(
        &mut self,
        grads: &candle_core::backprop::GradStore,
        origin: &str,
    ) -> Result<(), MambaError> {
        for (idx, (k, var)) in self.vars.iter().enumerate() {
            let Some(g_tensor) = grads.get(var.as_tensor()) else {
                continue;
            };
            // 对齐 torch.optim.Adam：仅在参数实际收到梯度时推进该参数的偏差校正步数。
            self.steps[idx] += 1;
            let bc1 = 1.0_f64 - self.beta1.powi(self.steps[idx] as i32);
            let bc2 = 1.0_f64 - self.beta2.powi(self.steps[idx] as i32);
            let shape = var.as_tensor().dims().to_vec();
            let g_vals = g_tensor
                .detach()
                .contiguous()
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| c_err(origin, k, e))?;
            let mut p_vals = var
                .as_tensor()
                .detach()
                .contiguous()
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| c_err(origin, k, e))?;
            for j in 0..p_vals.len() {
                let g = g_vals[j];
                if !g.is_finite() {
                    return Err(MambaError::new(
                        MambaErrorKind::Tensor,
                        k,
                        origin,
                        "参数梯度含非有限值",
                    ));
                }
                let m_new = (self.beta1 as f32) * self.m[idx][j] + (1.0 - self.beta1 as f32) * g;
                let v_new =
                    (self.beta2 as f32) * self.v[idx][j] + (1.0 - self.beta2 as f32) * g * g;
                self.m[idx][j] = m_new;
                self.v[idx][j] = v_new;
                let step_size = self.lr / bc1;
                let denom = ((v_new as f64) / bc2).sqrt() + self.eps;
                let updated = (p_vals[j] as f64) - step_size * ((m_new as f64) / denom);
                if !updated.is_finite() {
                    return Err(MambaError::new(
                        MambaErrorKind::Tensor,
                        k,
                        origin,
                        "Adam 更新后出现非有限值",
                    ));
                }
                p_vals[j] = updated as f32;
            }
            let new_t = Tensor::from_vec(p_vals, shape.as_slice(), &Device::Cpu)
                .map_err(|e| c_err(origin, k, e))?;
            var.set(&new_t).map_err(|e| c_err(origin, k, e))?;
        }
        Ok(())
    }
}

pub(crate) fn make_norm_series(
    values: &[f64],
    train_end: usize,
    origin: &str,
) -> Result<(f64, f64, Vec<f64>), MambaError> {
    if train_end <= 1 || train_end >= values.len() {
        return Err(MambaError::new(
            MambaErrorKind::InvalidInput,
            "train_end",
            origin,
            "train_end 越界",
        ));
    }
    let head = &values[..train_end];
    let mean = head.iter().copied().sum::<f64>() / (train_end as f64);
    let var = head
        .iter()
        .map(|v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / (train_end as f64);
    let scale = var.sqrt();
    if !scale.is_finite() || scale < 1e-6 {
        return Err(MambaError::new(
            MambaErrorKind::InvalidInput,
            "values",
            origin,
            "输入序列标准差过小或非有限",
        ));
    }
    let norm = values.iter().map(|v| (v - mean) / scale).collect();
    Ok((mean, scale, norm))
}

pub(crate) fn multichannel(series: &[f64], channels: usize, seed_offset: f64) -> Vec<Vec<f32>> {
    let mut rows = Vec::with_capacity(series.len());
    for (t, &v) in series.iter().enumerate() {
        let mut row = Vec::with_capacity(channels);
        for c in 0..channels {
            let phase = 0.31 * ((c + 1) as f64) * (t as f64) + seed_offset + 0.17 * (c as f64);
            let val = v * (0.85 + 0.15 * (c as f64)) + 0.18 * phase.sin();
            row.push(val as f32);
        }
        rows.push(row);
    }
    rows
}

fn make_time_marks(batch: usize, seq_len: usize, width: usize, seed_offset: f64) -> Vec<f32> {
    let mut out = Vec::with_capacity(batch * seq_len * width);
    for b in 0..batch {
        for t in 0..seq_len {
            for k in 0..width {
                let angle = 0.23 * ((t + 1) as f64)
                    + 0.37 * ((b + 1) as f64)
                    + 0.41 * (k as f64)
                    + seed_offset;
                out.push((0.5 * angle.sin()) as f32);
            }
        }
    }
    out
}

pub(crate) fn init_any_model(
    id: &str,
    cfg_json: &Value,
    spec: &InitSpec,
    seed: u64,
) -> Result<AnyMambaModel, MambaError> {
    match id {
        MAMBA_ID => {
            let cfg: MambaConfig = serde_json::from_value(cfg_json.clone()).map_err(|_| {
                MambaError::new(
                    MambaErrorKind::InvalidConfig,
                    "config",
                    id,
                    "Mamba 配置非法",
                )
            })?;
            Ok(AnyMambaModel::Mamba(Mamba::init(cfg, spec, seed)?))
        }
        MAMBA_SIMPLE_ID => {
            let cfg: MambaSimpleConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| {
                    MambaError::new(
                        MambaErrorKind::InvalidConfig,
                        "config",
                        id,
                        "MambaSimple 配置非法",
                    )
                })?;
            Ok(AnyMambaModel::MambaSimple(MambaSimple::init(
                cfg, spec, seed,
            )?))
        }
        MAMBA_SOFT_ID => {
            let cfg: MambaSoftSensorConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| {
                    MambaError::new(
                        MambaErrorKind::InvalidConfig,
                        "config",
                        id,
                        "MambaSoftSensor 配置非法",
                    )
                })?;
            Ok(AnyMambaModel::MambaSoftSensor(MambaSoftSensor::init(
                cfg, spec, seed,
            )?))
        }
        POWER_MAMBA_ID => {
            let cfg: PowerMambaConfig = serde_json::from_value(cfg_json.clone()).map_err(|_| {
                MambaError::new(
                    MambaErrorKind::InvalidConfig,
                    "config",
                    id,
                    "PowerMamba 配置非法",
                )
            })?;
            Ok(AnyMambaModel::PowerMamba(PowerMamba::init(
                cfg, spec, seed,
            )?))
        }
        ITRANSFORMER_MAMBA_MOE_ID => {
            let cfg: ITransformerMambaMoeConfig = serde_json::from_value(cfg_json.clone())
                .map_err(|_| {
                    MambaError::new(
                        MambaErrorKind::InvalidConfig,
                        "config",
                        id,
                        "iTransformer_Mamba_MOE 配置非法",
                    )
                })?;
            Ok(AnyMambaModel::ITransformerMambaMoe(
                ITransformerMambaMoe::init(cfg, spec, seed)?,
            ))
        }
        other => Err(MambaError::new(
            MambaErrorKind::InvalidConfig,
            "id",
            other,
            "未知 Mamba 模型 ID",
        )),
    }
}

pub(crate) fn rebuild_any_model(
    id: &str,
    cfg_json: &Value,
    params: &NamedTensors,
    buffers: Option<&NamedTensors>,
) -> Result<AnyMambaModel, MambaError> {
    match id {
        MAMBA_ID => {
            let cfg: MambaConfig = serde_json::from_value(cfg_json.clone()).map_err(|_| {
                MambaError::new(
                    MambaErrorKind::InvalidConfig,
                    "config",
                    id,
                    "Mamba 配置非法",
                )
            })?;
            Ok(AnyMambaModel::Mamba(Mamba::from_state(
                cfg, params, buffers,
            )?))
        }
        MAMBA_SIMPLE_ID => {
            let cfg: MambaSimpleConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| {
                    MambaError::new(
                        MambaErrorKind::InvalidConfig,
                        "config",
                        id,
                        "MambaSimple 配置非法",
                    )
                })?;
            Ok(AnyMambaModel::MambaSimple(MambaSimple::from_state(
                cfg, params, buffers,
            )?))
        }
        MAMBA_SOFT_ID => {
            let cfg: MambaSoftSensorConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| {
                    MambaError::new(
                        MambaErrorKind::InvalidConfig,
                        "config",
                        id,
                        "MambaSoftSensor 配置非法",
                    )
                })?;
            Ok(AnyMambaModel::MambaSoftSensor(MambaSoftSensor::from_state(
                cfg, params, buffers,
            )?))
        }
        POWER_MAMBA_ID => {
            let cfg: PowerMambaConfig = serde_json::from_value(cfg_json.clone()).map_err(|_| {
                MambaError::new(
                    MambaErrorKind::InvalidConfig,
                    "config",
                    id,
                    "PowerMamba 配置非法",
                )
            })?;
            Ok(AnyMambaModel::PowerMamba(PowerMamba::from_state(
                cfg, params,
            )?))
        }
        ITRANSFORMER_MAMBA_MOE_ID => {
            let cfg: ITransformerMambaMoeConfig = serde_json::from_value(cfg_json.clone())
                .map_err(|_| {
                    MambaError::new(
                        MambaErrorKind::InvalidConfig,
                        "config",
                        id,
                        "iTransformer_Mamba_MOE 配置非法",
                    )
                })?;
            Ok(AnyMambaModel::ITransformerMambaMoe(
                ITransformerMambaMoe::from_state(cfg, params, buffers)?,
            ))
        }
        other => Err(MambaError::new(
            MambaErrorKind::InvalidConfig,
            "id",
            other,
            "未知 Mamba 模型 ID",
        )),
    }
}

fn key_weights_for(id: &str, params: &NamedTensors) -> Result<Map<String, Value>, MambaError> {
    let want: &[&str] = match id {
        MAMBA_ID => &[
            "mamba.A_log",
            "mamba.D",
            "mamba.dt_proj.bias",
            "out_layer.weight",
        ],
        MAMBA_SIMPLE_ID => &[
            "layers.0.mixer.A_log",
            "layers.0.mixer.D",
            "layers.0.mixer.dt_proj.bias",
            "out_layer.weight",
        ],
        MAMBA_SOFT_ID => &[
            "mamba_layers.0.A_log",
            "mamba_layers.0.D",
            "mamba_layers.0.dt_proj.bias",
            "output_layer.weight",
        ],
        POWER_MAMBA_ID => &[
            "revin_layer.affine_weight",
            "mamba1.A_log",
            "mamba2.D",
            "lin3.weight",
        ],
        ITRANSFORMER_MAMBA_MOE_ID => &[
            "enc_embedding.mamba_embedding.A_log",
            "moe.gate.to_gates.weight",
            "projector.weight",
            "projector.bias",
        ],
        other => {
            return Err(MambaError::new(
                MambaErrorKind::InvalidConfig,
                "id",
                other,
                "未知模型",
            ));
        }
    };
    let mut out = Map::new();
    for &k in want {
        let t = params.get(k).ok_or_else(|| {
            MambaError::new(
                MambaErrorKind::IncompatibleCheckpoint,
                k,
                id,
                format!("缺少关键权重 {k}"),
            )
        })?;
        out.insert(k.to_owned(), tensor_to_json(t, id, k)?);
    }
    Ok(out)
}

pub(crate) fn run_train_branch(
    id: &str,
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, MambaError> {
    ctx.check().map_err(MambaError::from)?;
    let optimizer_name = require_str(inputs, "optimizer", id)?;
    if optimizer_name != "adam" {
        return Err(MambaError::new(
            MambaErrorKind::InvalidConfig,
            "optimizer",
            id,
            "仅支持 adam 优化器",
        ));
    }
    let cfg_json = require_obj_field(inputs, "config", id)?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id)?;
    let values = parse_f64_vec(inputs, "values", id)?;
    let train_end = require_usize(inputs, "train_end", id)?;
    let seq_len = require_usize(inputs, "seq_len", id)?;
    let pred_len = require_usize(inputs, "pred_len", id)?;
    let in_width = require_usize(inputs, "in_width", id)?;
    let c_out = require_usize(inputs, "c_out", id)?;
    let mark_width = require_usize(inputs, "mark_width", id)?;
    let train_idx = parse_usize_vec(inputs, "train_idx", id)?;
    let val_idx = parse_usize_vec(inputs, "val_idx", id)?;
    let test_idx = parse_usize_vec(inputs, "test_idx", id)?;
    let epochs = require_usize(inputs, "epochs", id)?;
    let batch_size = require_usize(inputs, "batch_size", id)?;
    let lr = require_f64(inputs, "lr", id)?;
    let missing_key = require_str(inputs, "missing_key", id)?;
    if train_idx.is_empty()
        || val_idx.is_empty()
        || test_idx.is_empty()
        || epochs == 0
        || batch_size == 0
    {
        return Err(MambaError::new(
            MambaErrorKind::InvalidInput,
            "train_idx",
            id,
            "训练/验证/测试索引、epochs 与 batch_size 均须非空/正数",
        ));
    }

    let is_soft = id == MAMBA_SOFT_ID;
    let use_moe = id == ITRANSFORMER_MAMBA_MOE_ID;
    let routing_table: Option<BTreeMap<String, Tensor>> = if use_moe {
        let obj = require_obj_field(inputs, "routing_probs", id)?
            .as_object()
            .ok_or_else(|| {
                MambaError::new(
                    MambaErrorKind::InvalidInput,
                    "routing_probs",
                    id,
                    "routing_probs 须为对象",
                )
            })?;
        let mut m = BTreeMap::new();
        for (k, v) in obj {
            m.insert(k.clone(), parse_f32_tensor(v, k, id)?);
        }
        Some(m)
    } else {
        None
    };

    let (mean, scale, norm) = make_norm_series(&values, train_end, id)?;
    let mc = multichannel(&norm, in_width.max(c_out), 0.13);
    let win_count = mc
        .len()
        .checked_sub(seq_len)
        .and_then(|v| v.checked_sub(pred_len))
        .map(|v| v + 1)
        .ok_or_else(|| {
            MambaError::new(
                MambaErrorKind::InvalidInput,
                "values",
                id,
                "序列长度不足以切窗",
            )
        })?;
    let check_idx = |indices: &[usize], label: &str| -> Result<(), MambaError> {
        if indices.iter().any(|&i| i >= win_count) {
            return Err(MambaError::new(
                MambaErrorKind::InvalidInput,
                label,
                id,
                "窗口索引越界",
            ));
        }
        Ok(())
    };
    check_idx(&train_idx, "train_idx")?;
    check_idx(&val_idx, "val_idx")?;
    check_idx(&test_idx, "test_idx")?;

    let slice_x = |indices: &[usize]| -> Result<Tensor, MambaError> {
        let mut flat = Vec::with_capacity(indices.len() * seq_len * in_width);
        for &i in indices {
            for t in 0..seq_len {
                flat.extend_from_slice(&mc[i + t][..in_width]);
            }
        }
        Tensor::from_vec(flat, (indices.len(), seq_len, in_width), &Device::Cpu)
            .map_err(|e| c_err(id, "batch_x", e))
    };
    let slice_y = |indices: &[usize]| -> Result<Tensor, MambaError> {
        if is_soft {
            let mut flat = Vec::with_capacity(indices.len() * c_out);
            for &i in indices {
                flat.extend_from_slice(&mc[i + seq_len + pred_len - 1][..c_out]);
            }
            Tensor::from_vec(flat, (indices.len(), c_out), &Device::Cpu)
                .map_err(|e| c_err(id, "batch_y", e))
        } else {
            let mut flat = Vec::with_capacity(indices.len() * pred_len * c_out);
            for &i in indices {
                for t in 0..pred_len {
                    flat.extend_from_slice(&mc[i + seq_len + t][..c_out]);
                }
            }
            Tensor::from_vec(flat, (indices.len(), pred_len, c_out), &Device::Cpu)
                .map_err(|e| c_err(id, "batch_y", e))
        }
    };
    let make_mark = |indices: &[usize], tag: &str| -> Result<Option<Tensor>, MambaError> {
        if mark_width == 0 {
            return Ok(None);
        }
        let sum_idx: usize = indices.iter().sum();
        let off = 0.07 * ((sum_idx % 17) as f64) + 0.01 * (tag.len() as f64);
        let data = make_time_marks(indices.len(), seq_len, mark_width, off);
        Ok(Some(
            Tensor::from_vec(data, (indices.len(), seq_len, mark_width), &Device::Cpu)
                .map_err(|e| c_err(id, "batch_mark", e))?,
        ))
    };

    let init_model = init_any_model(id, cfg_json, &spec, seed)?;
    let pe_buffers = init_model.as_model().f32_buffers();
    let init_params = init_model.as_model().named_parameters();
    let init_sha = weights_sha256(&init_params, id)?;
    let mut opt = AdamOptimizer::new(&init_params, lr, id)?;

    let buf_opt = if pe_buffers.is_empty() {
        None
    } else {
        Some(&pe_buffers)
    };
    let forward_with = |model: &AnyMambaModel,
                        x: &Tensor,
                        mark: Option<&Tensor>,
                        step_key: &str,
                        training: bool|
     -> Result<Tensor, MambaError> {
        match model {
            AnyMambaModel::Mamba(m) => m.forward_default(x, mark),
            AnyMambaModel::MambaSimple(m) => m.forward_default(x, mark),
            AnyMambaModel::MambaSoftSensor(m) => m.predict_with_mask(x, None),
            AnyMambaModel::PowerMamba(m) => m.forward_default(x, None),
            AnyMambaModel::ITransformerMambaMoe(m) => {
                let rp = routing_table.as_ref().and_then(|map| map.get(step_key));
                Ok(m.forward_detailed(x, mark, training, rp)?.output)
            }
        }
    };

    let mut batch_losses = Vec::new();
    let mut first_pred = Value::Null;
    let mut input_grad = Value::Null;
    let mut first_grad_l2 = Value::Null;
    let mut first_updated_l2 = Value::Null;
    let mut key_updated = Value::Null;
    let mut val_maes = Vec::new();
    let mut val_rmses = Vec::new();
    let mut best_rmse = f64::INFINITY;
    let mut selected_epoch = 1usize;
    let mut best_params = opt.snapshot_map(id)?;
    let mut step = 0usize;

    for epoch in 1..=epochs {
        ctx.check().map_err(MambaError::from)?;
        for chunk in train_idx.chunks(batch_size) {
            ctx.check().map_err(MambaError::from)?;
            let step_key = format!("{id}.train.{seed}.s{step}");
            let x_raw = slice_x(chunk)?;
            let y = slice_y(chunk)?;
            let mark = make_mark(chunk, &step_key)?;
            let x_var = if step == 0 && !use_moe {
                Some(Var::from_tensor(&x_raw).map_err(|e| c_err(id, "x_var", e))?)
            } else {
                None
            };
            let x_in = match &x_var {
                Some(v) => v.as_tensor().clone(),
                None => x_raw,
            };
            let cur_model = rebuild_any_model(id, cfg_json, &opt.params_map(), buf_opt)?;
            let out = forward_with(&cur_model, &x_in, mark.as_ref(), &step_key, true)?;
            let loss = mse_loss(&out, &y, id)?;
            let loss_val = loss.to_scalar::<f32>().map_err(|e| c_err(id, "loss", e))? as f64;
            if !loss_val.is_finite() {
                return Err(MambaError::new(
                    MambaErrorKind::Tensor,
                    "loss",
                    id,
                    "训练损失出现非有限值",
                ));
            }
            let grads = loss.backward().map_err(|e| c_err(id, "backward", e))?;
            if step == 0 {
                first_pred = tensor_to_json(&out, id, "first_pred")?;
                if let Some(xv) = &x_var {
                    let ig = grads.get(xv.as_tensor()).ok_or_else(|| {
                        MambaError::new(
                            MambaErrorKind::Tensor,
                            "input_gradient",
                            id,
                            "缺少输入梯度",
                        )
                    })?;
                    input_grad = tensor_to_json(ig, id, "input_gradient")?;
                }
                first_grad_l2 = Value::Object(opt.grad_l2_map(&grads, id)?);
            }
            opt.step(&grads, id)?;
            if step == 0 {
                first_updated_l2 = Value::Object(opt.param_l2_map(id)?);
                key_updated = Value::Object(key_weights_for(id, &opt.snapshot_map(id)?)?);
            }
            batch_losses.push(loss_val);
            step += 1;
        }
        let vkey = format!("{id}.val.{seed}.e{epoch}");
        let vx = slice_x(&val_idx)?;
        let vy = slice_y(&val_idx)?;
        let vmark = make_mark(&val_idx, &vkey)?;
        let v_model = rebuild_any_model(id, cfg_json, &opt.snapshot_map(id)?, buf_opt)?;
        let vo = forward_with(&v_model, &vx, vmark.as_ref(), &vkey, false)?;
        let vp = vo
            .affine(scale, mean)
            .map_err(|e| c_err(id, "val_pred", e))?;
        let vt = vy
            .affine(scale, mean)
            .map_err(|e| c_err(id, "val_target", e))?;
        let (v_mae, v_rmse) = mae_rmse_f64(&vp, &vt, id)?;
        val_maes.push(v_mae);
        val_rmses.push(v_rmse);
        if v_rmse < best_rmse {
            best_rmse = v_rmse;
            selected_epoch = epoch;
            best_params = opt.snapshot_map(id)?;
        }
    }

    let best_model = rebuild_any_model(id, cfg_json, &best_params, buf_opt)?;
    let tkey = format!("{id}.test.{seed}");
    let tx = slice_x(&test_idx)?;
    let ty = slice_y(&test_idx)?;
    let tmark = make_mark(&test_idx, &tkey)?;
    let to = forward_with(&best_model, &tx, tmark.as_ref(), &tkey, false)?;
    let tp = to
        .affine(scale, mean)
        .map_err(|e| c_err(id, "test_pred", e))?;
    let tt = ty
        .affine(scale, mean)
        .map_err(|e| c_err(id, "test_target", e))?;
    let (test_mae, test_rmse) = mae_rmse_f64(&tp, &tt, id)?;

    let blob = best_model.encode_safetensors()?;
    let reloaded = AnyMambaModel::decode_from_safetensors(id, cfg_json, &blob)?;
    let ro = forward_with(&reloaded, &tx, tmark.as_ref(), &tkey, false)?;
    let rp = ro
        .affine(scale, mean)
        .map_err(|e| c_err(id, "reloaded_test_pred", e))?;

    let mut bad_params = best_params.clone();
    let mut bad_bufs = pe_buffers.clone();
    let removed_p = bad_params.remove(missing_key).is_some();
    let removed_b = bad_bufs.remove(missing_key).is_some();
    if !removed_p && !removed_b {
        return Err(MambaError::new(
            MambaErrorKind::InvalidInput,
            "missing_key",
            id,
            "missing_key 不存在于模型状态字典",
        ));
    }
    let bad_buf_opt = if pe_buffers.is_empty() {
        None
    } else {
        Some(&bad_bufs)
    };
    let missing_err = match rebuild_any_model(id, cfg_json, &bad_params, bad_buf_opt) {
        Ok(_) => "accepted",
        Err(e) => e.python_error_name(),
    };

    let mut out = Map::new();
    out.insert("mean".into(), json!(mean));
    out.insert("scale".into(), json!(scale));
    out.insert("initial_weights_sha256".into(), json!(init_sha));
    out.insert("batch_losses".into(), json!(batch_losses));
    out.insert("first_pred".into(), first_pred);
    out.insert("first_grad_l2".into(), first_grad_l2);
    out.insert("first_updated_l2".into(), first_updated_l2);
    out.insert("key_updated_weights".into(), key_updated);
    out.insert("selected_epoch".into(), json!(selected_epoch));
    out.insert("val_maes".into(), json!(val_maes));
    out.insert("val_rmses".into(), json!(val_rmses));
    out.insert("test_pred".into(), tensor_to_json(&tp, id, "test_pred")?);
    out.insert("test_mae".into(), json!(test_mae));
    out.insert("test_rmse".into(), json!(test_rmse));
    out.insert(
        "reloaded_test_pred".into(),
        tensor_to_json(&rp, id, "reloaded_test_pred")?,
    );
    out.insert("missing_key_error".into(), json!(missing_err));
    if use_moe {
        let status = if let AnyMambaModel::ITransformerMambaMoe(m) = &best_model
            && m.has_inplace_input_backward_error()
        {
            "inplace_version"
        } else {
            "ok"
        };
        out.insert("input_backward".into(), json!(status));
    } else {
        out.insert("input_gradient".into(), input_grad);
    }
    Ok(Value::Object(out))
}
