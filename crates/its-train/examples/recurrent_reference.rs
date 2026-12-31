//! 按分支从 stdin 读取 `{"id","scenario","branch","inputs"}`，向 stdout 输出与
//! `evidence/references/18.json` 同构的 `outputs` JSON（覆盖全部 31 条公开合成分支）。

use std::collections::BTreeMap;
use std::error::Error;
use std::io::{self, Read, Write};

use candle_core::{Device, Tensor};
use its_core::RunContext;
use its_models::recurrent::{
    CoreState, DropoutMasks, ModelConfig, ModelKind, NamedTensors, RecurrentModel,
    mask_from_bool_3d, resolve_model, resolve_model_for_category,
};
use its_train::recurrent::{TargetStarts, TrainConfig, train_synthetic};
use serde::Deserialize;
use serde_json::{Map, Value, json};

#[derive(Deserialize)]
struct Request {
    id: String,
    #[serde(default)]
    scenario: Option<String>,
    branch: String,
    inputs: Value,
}

#[derive(Deserialize)]
struct RawState {
    hidden: Vec<Vec<Vec<f32>>>,
    #[serde(default)]
    cell: Option<Vec<Vec<Vec<f32>>>>,
}

#[derive(Deserialize)]
struct OptimizerSpec {
    name: String,
    lr: f32,
}

fn tensor_from_json(value: &Value) -> Result<Tensor, Box<dyn Error>> {
    match value {
        Value::Array(rows) if !rows.is_empty() => match &rows[0] {
            Value::Number(_) => {
                let data: Vec<f32> = serde_json::from_value(value.clone())?;
                Ok(Tensor::from_vec(data, rows.len(), &Device::Cpu)?)
            }
            Value::Array(inner) if !inner.is_empty() => match &inner[0] {
                Value::Number(_) => {
                    let data: Vec<Vec<f32>> = serde_json::from_value(value.clone())?;
                    let r = data.len();
                    let c = data[0].len();
                    let flat: Vec<f32> = data.into_iter().flatten().collect();
                    Ok(Tensor::from_vec(flat, (r, c), &Device::Cpu)?)
                }
                Value::Array(_) => {
                    let data: Vec<Vec<Vec<f32>>> = serde_json::from_value(value.clone())?;
                    let d0 = data.len();
                    let d1 = data[0].len();
                    let d2 = data[0][0].len();
                    let flat: Vec<f32> = data.into_iter().flatten().flatten().collect();
                    Ok(Tensor::from_vec(flat, (d0, d1, d2), &Device::Cpu)?)
                }
                _ => Err("不支持的张量元素类型".into()),
            },
            _ => Err("不支持的张量元素类型".into()),
        },
        _ => Err("张量必须为非空数组".into()),
    }
}

fn tensor_to_json(t: &Tensor) -> Result<Value, Box<dyn Error>> {
    match t.dims().len() {
        1 => Ok(json!(t.to_vec1::<f32>()?)),
        2 => Ok(json!(t.to_vec2::<f32>()?)),
        3 => Ok(json!(t.to_vec3::<f32>()?)),
        d => Err(format!("不支持 {d} 维张量序列化").into()),
    }
}

fn weights_from_json(value: &Value) -> Result<NamedTensors, Box<dyn Error>> {
    let map = value.as_object().ok_or("weights 必须为 JSON 对象")?;
    let mut out = NamedTensors::new();
    for (k, v) in map {
        out.insert(k.clone(), tensor_from_json(v)?);
    }
    Ok(out)
}

fn weights_to_json(map: &NamedTensors) -> Result<Value, Box<dyn Error>> {
    let mut out = Map::new();
    for (k, v) in map {
        out.insert(k.clone(), tensor_to_json(v)?);
    }
    Ok(Value::Object(out))
}

fn state_from_raw(raw: RawState) -> Result<CoreState, Box<dyn Error>> {
    let h_dims = (
        raw.hidden.len(),
        raw.hidden[0].len(),
        raw.hidden[0][0].len(),
    );
    let h_flat: Vec<f32> = raw.hidden.into_iter().flatten().flatten().collect();
    let hidden = Tensor::from_vec(h_flat, h_dims, &Device::Cpu)?;
    let cell = match raw.cell {
        Some(c) => {
            let c_dims = (c.len(), c[0].len(), c[0][0].len());
            let c_flat: Vec<f32> = c.into_iter().flatten().flatten().collect();
            Some(Tensor::from_vec(c_flat, c_dims, &Device::Cpu)?)
        }
        None => None,
    };
    Ok(CoreState { hidden, cell })
}

fn dropout_masks_from_json(value: &Value) -> Result<DropoutMasks, Box<dyn Error>> {
    let obj = value
        .as_object()
        .ok_or("dropout_masks 条目必须为 JSON 对象")?;
    let mut interlayer = Vec::new();
    if let Some(m) = obj.get("interlayer") {
        let bools: Vec<Vec<Vec<bool>>> = serde_json::from_value(m.clone())?;
        interlayer.push(mask_from_bool_3d(&bools)?);
    }
    let readout = match obj.get("readout") {
        Some(m) => {
            let bools: Vec<Vec<Vec<bool>>> = serde_json::from_value(m.clone())?;
            Some(mask_from_bool_3d(&bools)?)
        }
        None => None,
    };
    Ok(DropoutMasks {
        interlayer,
        readout,
    })
}

fn permute_axis(x: &Tensor, axis: usize, order: &[usize]) -> Result<Tensor, Box<dyn Error>> {
    let mut parts = Vec::with_capacity(order.len());
    for &idx in order {
        parts.push(x.narrow(axis, idx, 1)?);
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Ok(Tensor::cat(&refs, axis)?.contiguous()?)
}

fn masked_fill_zero_3d(x: &Tensor, mask: &[Vec<Vec<bool>>]) -> Result<Tensor, Box<dyn Error>> {
    let vals = x.to_vec3::<f32>()?;
    let (b, s, d) = (vals.len(), vals[0].len(), vals[0][0].len());
    let mut flat = Vec::with_capacity(b * s * d);
    for bi in 0..b {
        for si in 0..s {
            for di in 0..d {
                flat.push(if mask[bi][si][di] {
                    vals[bi][si][di]
                } else {
                    0.0
                });
            }
        }
    }
    Ok(Tensor::from_vec(flat, (b, s, d), &Device::Cpu)?)
}

fn bool_mask_to_tensor(mask: &[Vec<Vec<bool>>]) -> Result<Tensor, Box<dyn Error>> {
    Ok(mask_from_bool_3d(mask)?)
}

fn invert_bool_mask(mask: &[Vec<Vec<bool>>]) -> Vec<Vec<Vec<bool>>> {
    mask.iter()
        .map(|b| b.iter().map(|s| s.iter().map(|&v| !v).collect()).collect())
        .collect()
}

fn run_axis(kind: ModelKind, inputs: &Value, ctx: &RunContext) -> Result<Value, Box<dyn Error>> {
    let name = inputs["name"].as_str().ok_or("axis 缺少 name")?;
    let resolved = resolve_model(name)?;
    if resolved != kind || resolve_model(kind.canonical_name())? != kind {
        return Err(format!("{name} 的注册目标不符：{}", resolved.id()).into());
    }
    let cfg = ModelConfig::from_json(kind, &inputs["config"])?;
    let weights = weights_from_json(&inputs["weights"])?;
    let model = RecurrentModel::from_named(kind, cfg, weights)?;
    let x = tensor_from_json(&inputs["x"])?;
    let prediction = model.forward_eval(&x, None, ctx)?;
    let batch = x.dim(0)?;
    let mut singles = Vec::with_capacity(batch);
    for i in 0..batch {
        let win = x.narrow(0, i, 1)?.contiguous()?;
        singles.push(model.forward_eval(&win, None, ctx)?);
    }
    let single_refs: Vec<&Tensor> = singles.iter().collect();
    let single_predictions = Tensor::cat(&single_refs, 0)?;

    let perm: Vec<usize> = serde_json::from_value(inputs["permutation"].clone())?;
    let time_perm: Vec<usize> = serde_json::from_value(inputs["time_permutation"].clone())?;
    let permuted_prediction = model.forward_eval(&permute_axis(&x, 2, &perm)?, None, ctx)?;
    let time_permuted_prediction =
        model.forward_eval(&permute_axis(&x, 1, &time_perm)?, None, ctx)?;

    let wrong_category = inputs["wrong_category"]
        .as_str()
        .ok_or("axis 缺少 wrong_category")?;
    let wrong_task_allowed = kind.category() == wrong_category;
    if resolve_model_for_category(name, wrong_category).is_ok() {
        return Err("构造前类别门禁未拦截错误类别".into());
    }
    let wrong_call_error = match ModelConfig::from_json(kind, &inputs["wrong_config"])
        .and_then(|bad_cfg| RecurrentModel::from_named(kind, bad_cfg, BTreeMap::new()))
    {
        Ok(_) => return Err("模型未拒绝错误任务配置".into()),
        Err(err) => err.python_error_name(),
    };
    let bad_width = tensor_from_json(&inputs["bad_width_input"])?;
    let width_error = match model.forward_eval(&bad_width, None, ctx) {
        Ok(_) => return Err("模型未拒绝错误输入宽度".into()),
        Err(err) => err.python_error_name(),
    };

    Ok(json!({
        "resolved_id": kind.id(),
        "implementation": kind.implementation(),
        "wrong_task_allowed": wrong_task_allowed,
        "wrong_call_error": wrong_call_error,
        "width_error": width_error,
        "prediction": tensor_to_json(&prediction)?,
        "single_predictions": tensor_to_json(&single_predictions)?,
        "permuted_prediction": tensor_to_json(&permuted_prediction)?,
        "time_permuted_prediction": tensor_to_json(&time_permuted_prediction)?,
    }))
}

fn run_states(kind: ModelKind, inputs: &Value, ctx: &RunContext) -> Result<Value, Box<dyn Error>> {
    let cfg = ModelConfig::from_json(kind, &inputs["config"])?;
    let weights = weights_from_json(&inputs["weights"])?;
    let model = RecurrentModel::from_named(kind, cfg, weights)?;
    let x = tensor_from_json(&inputs["x"])?;
    let sequence = if kind == ModelKind::ForecastingLstm {
        x.transpose(1, 2)?.contiguous()?
    } else {
        x.clone()
    };
    let initial = state_from_raw(serde_json::from_value(inputs["initial_state"].clone())?)?;
    let warm = state_from_raw(serde_json::from_value(inputs["warm_state"].clone())?)?;
    let masks = dropout_masks_from_json(&inputs["dropout_masks"])?;

    let eval_prediction = model.forward_eval(&x, None, ctx)?;
    let train_prediction = model.forward_train(&x, None, &masks, ctx)?;
    let eval_trace = model.forward_core(&sequence, Some(&initial), false, &[], ctx)?;
    let eval_zero = model.forward_core(&sequence, None, false, &[], ctx)?;
    if eval_trace.sequence.to_vec3::<f32>()? != eval_zero.sequence.to_vec3::<f32>()? {
        return Err("显式零初态与默认零初态输出不一致".into());
    }
    let train_trace =
        model.forward_core(&sequence, Some(&initial), true, &masks.interlayer, ctx)?;
    let warm_trace = model.forward_core(&sequence, Some(&warm), false, &[], ctx)?;

    let mut out = Map::new();
    out.insert("eval_prediction".into(), tensor_to_json(&eval_prediction)?);
    out.insert(
        "train_prediction".into(),
        tensor_to_json(&train_prediction)?,
    );
    for (mode, trace) in [
        ("eval", eval_trace),
        ("train", train_trace),
        ("warm", warm_trace),
    ] {
        out.insert(format!("{mode}_sequence"), tensor_to_json(&trace.sequence)?);
        out.insert(format!("{mode}_hidden"), tensor_to_json(&trace.hidden)?);
        if let Some(cell) = trace.cell {
            out.insert(format!("{mode}_cell"), tensor_to_json(&cell)?);
        }
    }
    Ok(Value::Object(out))
}

fn run_dispatch(
    kind: ModelKind,
    task: &str,
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, Box<dyn Error>> {
    let cfg = ModelConfig::from_json(kind, &inputs["config"])?;
    let weights = weights_from_json(&inputs["weights"])?;
    let model = RecurrentModel::from_named(kind, cfg.clone(), weights)?;
    let raw_x = tensor_from_json(&inputs["x"])?;
    let (x, mask_tensor, opp_mask_tensor) = if task == "imputation" {
        let bool_mask: Vec<Vec<Vec<bool>>> = serde_json::from_value(inputs["mask"].clone())?;
        let masked_x = masked_fill_zero_3d(&raw_x, &bool_mask)?;
        let mt = bool_mask_to_tensor(&bool_mask)?;
        let omt = bool_mask_to_tensor(&invert_bool_mask(&bool_mask))?;
        (masked_x, Some(mt), Some(omt))
    } else {
        (raw_x, None, None)
    };
    let prediction = model.forward_eval(&x, mask_tensor.as_ref(), ctx)?;
    let mut out = Map::new();
    out.insert("prediction".into(), tensor_to_json(&prediction)?);
    if task == "classification" {
        let rows = prediction.to_vec2::<f32>()?;
        let classes: Vec<usize> = rows
            .iter()
            .map(|r| {
                r.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap()
            })
            .collect();
        out.insert("classes".into(), json!(classes));
    }
    if task == "imputation" {
        let opposite = model.forward_eval(&x, opp_mask_tensor.as_ref(), ctx)?;
        out.insert(
            "opposite_mask_prediction".into(),
            tensor_to_json(&opposite)?,
        );
    }
    let bytes = model.encode_safetensors()?;
    let restored = RecurrentModel::decode_safetensors_strict(kind, cfg, &bytes)?;
    let replay = restored.forward_eval(&x, mask_tensor.as_ref(), ctx)?;
    if tensor_to_json(&prediction)? != tensor_to_json(&replay)? {
        return Err("严格重载未复现任务分派输出".into());
    }
    out.insert("restored_output".into(), tensor_to_json(&replay)?);
    Ok(Value::Object(out))
}

fn run_training(
    kind: ModelKind,
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, Box<dyn Error>> {
    let cfg = ModelConfig::from_json(kind, &inputs["config"])?;
    let weights = weights_from_json(&inputs["weights"])?;
    let mut model = RecurrentModel::from_named(kind, cfg, weights)?;
    let opt: OptimizerSpec = serde_json::from_value(inputs["optimizer"].clone())?;
    if opt.name != "SGD" {
        return Err(format!("不支持的优化器：{}", opt.name).into());
    }
    let values: Vec<f64> = serde_json::from_value(inputs["values"].clone())?;
    let lags: [usize; 3] = serde_json::from_value(inputs["lags"].clone())?;
    let split: [usize; 4] = serde_json::from_value(inputs["split"].clone())?;
    let target_starts: TargetStarts = serde_json::from_value(inputs["target_starts"].clone())?;
    let batch_size = inputs["batch_size"].as_u64().ok_or("缺少 batch_size")? as usize;
    let epochs = inputs["epochs"].as_u64().ok_or("缺少 epochs")? as usize;
    let history_length = inputs["history_length"]
        .as_u64()
        .ok_or("缺少 history_length")? as usize;
    let missing_key = inputs["missing_key"].as_str().ok_or("缺少 missing_key")?;
    let raw_masks = inputs["dropout_masks"]
        .as_array()
        .ok_or("dropout_masks 必须为数组")?;
    let mut dropout_masks = Vec::with_capacity(raw_masks.len());
    for item in raw_masks {
        dropout_masks.push(dropout_masks_from_json(item)?);
    }
    let train_cfg = TrainConfig {
        batch_size,
        epochs,
        lr: opt.lr,
        history_length,
        lags,
        split,
        target_starts,
    };
    let trace = train_synthetic(
        ctx,
        &mut model,
        &values,
        &train_cfg,
        &dropout_masks,
        missing_key,
    )?;
    let mut epoch_weights_json = Vec::with_capacity(trace.epoch_weights.len());
    for w in &trace.epoch_weights {
        epoch_weights_json.push(weights_to_json(w)?);
    }
    Ok(json!({
        "mean": trace.mean,
        "scale": trace.scale,
        "first_x": tensor_to_json(&trace.first_x)?,
        "first_target": tensor_to_json(&trace.first_target)?,
        "first_prediction": tensor_to_json(&trace.first_prediction)?,
        "batch_losses": trace.batch_losses,
        "input_gradient": tensor_to_json(&trace.input_gradient)?,
        "gradients": weights_to_json(&trace.gradients)?,
        "updated_weights": weights_to_json(&trace.updated_weights)?,
        "epoch_weights": epoch_weights_json,
        "validation_prediction": trace.validation_prediction,
        "validation_mae": trace.validation_mae,
        "validation_rmse": trace.validation_rmse,
        "selected_epoch": trace.selected_epoch,
        "test_prediction": trace.test_prediction,
        "test_mae": trace.test_mae,
        "test_rmse": trace.test_rmse,
        "reloaded_prediction": trace.reloaded_prediction,
        "incompatible_checkpoint": trace.incompatible_checkpoint,
    }))
}

fn dispatch_request(reader: impl Read, writer: impl Write) -> Result<(), Box<dyn Error>> {
    let req: Request = serde_json::from_reader(reader)?;
    let _ = req.scenario;
    if req.inputs["device"].as_str() != Some("cpu")
        || req.inputs["dtype"].as_str() != Some("float32")
    {
        return Err("仅支持 cpu float32 参考请求".into());
    }
    let kind = resolve_model(&req.id)?;
    if kind.id() != req.id {
        return Err(format!("请求 ID 必须为规范 ID：{}", kind.id()).into());
    }
    let ctx = RunContext::new(32 << 20, None);
    let output = match req.branch.as_str() {
        "axis" => run_axis(kind, &req.inputs, &ctx)?,
        "layer" | "stacked" | "bidirectional" => run_states(kind, &req.inputs, &ctx)?,
        "long_term_forecast" | "classification" | "imputation" | "anomaly_detection" => {
            run_dispatch(kind, &req.branch, &req.inputs, &ctx)?
        }
        "train_401" | "train_402" | "train_403" => run_training(kind, &req.inputs, &ctx)?,
        other => return Err(format!("未知分支：{other}").into()),
    };
    serde_json::to_writer(writer, &output)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    dispatch_request(io::stdin().lock(), io::stdout().lock())
}
