//! 循环与线性基线（#18）统一 JSON 参考分派入口，供示例与 Python 绑定复用。

use std::collections::BTreeMap;

use candle_core::{Device, Tensor};
use its_core::{Error, RunContext};
use its_models::recurrent::{
    CoreState, DropoutMasks, ModelConfig, ModelKind, NamedTensors, RecurrentModel,
    mask_from_bool_3d, resolve_model, resolve_model_for_category,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::{TargetStarts, TrainConfig, train_synthetic};

const ORIGIN: &str = "recurrent_reference";

fn ref_err(field: &str, reason: impl Into<String>) -> Error {
    Error::new("invalid_model", field, ORIGIN, reason)
}

fn c_err(err: candle_core::Error) -> Error {
    Error::new("tensor_error", "tensor", ORIGIN, err.to_string())
}

fn json_err(err: serde_json::Error) -> Error {
    ref_err("request", err.to_string())
}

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

fn tensor_from_json(value: &Value) -> Result<Tensor, Error> {
    match value {
        Value::Array(rows) if !rows.is_empty() => match &rows[0] {
            Value::Number(_) => {
                let data: Vec<f32> = serde_json::from_value(value.clone()).map_err(json_err)?;
                Tensor::from_vec(data, rows.len(), &Device::Cpu).map_err(c_err)
            }
            Value::Array(inner) if !inner.is_empty() => match &inner[0] {
                Value::Number(_) => {
                    let data: Vec<Vec<f32>> =
                        serde_json::from_value(value.clone()).map_err(json_err)?;
                    let r = data.len();
                    let c = data[0].len();
                    let flat: Vec<f32> = data.into_iter().flatten().collect();
                    Tensor::from_vec(flat, (r, c), &Device::Cpu).map_err(c_err)
                }
                Value::Array(_) => {
                    let data: Vec<Vec<Vec<f32>>> =
                        serde_json::from_value(value.clone()).map_err(json_err)?;
                    let d0 = data.len();
                    let d1 = data[0].len();
                    let d2 = data[0][0].len();
                    let flat: Vec<f32> = data.into_iter().flatten().flatten().collect();
                    Tensor::from_vec(flat, (d0, d1, d2), &Device::Cpu).map_err(c_err)
                }
                _ => Err(ref_err("tensor", "不支持的张量元素类型")),
            },
            _ => Err(ref_err("tensor", "不支持的张量元素类型")),
        },
        _ => Err(ref_err("tensor", "张量必须为非空数组")),
    }
}

fn tensor_to_json(t: &Tensor) -> Result<Value, Error> {
    match t.dims().len() {
        1 => Ok(json!(t.to_vec1::<f32>().map_err(c_err)?)),
        2 => Ok(json!(t.to_vec2::<f32>().map_err(c_err)?)),
        3 => Ok(json!(t.to_vec3::<f32>().map_err(c_err)?)),
        d => Err(ref_err("tensor", format!("不支持 {d} 维张量序列化"))),
    }
}

fn weights_from_json(value: &Value) -> Result<NamedTensors, Error> {
    let map = value
        .as_object()
        .ok_or_else(|| ref_err("weights", "weights 必须为 JSON 对象"))?;
    let mut out = NamedTensors::new();
    for (k, v) in map {
        out.insert(k.clone(), tensor_from_json(v)?);
    }
    Ok(out)
}

fn weights_to_json(map: &NamedTensors) -> Result<Value, Error> {
    let mut out = Map::new();
    for (k, v) in map {
        out.insert(k.clone(), tensor_to_json(v)?);
    }
    Ok(Value::Object(out))
}

fn state_from_raw(raw: RawState) -> Result<CoreState, Error> {
    let h_dims = (
        raw.hidden.len(),
        raw.hidden[0].len(),
        raw.hidden[0][0].len(),
    );
    let h_flat: Vec<f32> = raw.hidden.into_iter().flatten().flatten().collect();
    let hidden = Tensor::from_vec(h_flat, h_dims, &Device::Cpu).map_err(c_err)?;
    let cell = match raw.cell {
        Some(c) => {
            let c_dims = (c.len(), c[0].len(), c[0][0].len());
            let c_flat: Vec<f32> = c.into_iter().flatten().flatten().collect();
            Some(Tensor::from_vec(c_flat, c_dims, &Device::Cpu).map_err(c_err)?)
        }
        None => None,
    };
    Ok(CoreState { hidden, cell })
}

fn dropout_masks_from_json(value: &Value) -> Result<DropoutMasks, Error> {
    let obj = value
        .as_object()
        .ok_or_else(|| ref_err("dropout_masks", "dropout_masks 条目必须为 JSON 对象"))?;
    let mut interlayer = Vec::new();
    if let Some(m) = obj.get("interlayer") {
        let bools: Vec<Vec<Vec<bool>>> = serde_json::from_value(m.clone()).map_err(json_err)?;
        interlayer.push(mask_from_bool_3d(&bools).map_err(c_err)?);
    }
    let readout = match obj.get("readout") {
        Some(m) => {
            let bools: Vec<Vec<Vec<bool>>> = serde_json::from_value(m.clone()).map_err(json_err)?;
            Some(mask_from_bool_3d(&bools).map_err(c_err)?)
        }
        None => None,
    };
    Ok(DropoutMasks {
        interlayer,
        readout,
    })
}

fn permute_axis(x: &Tensor, axis: usize, order: &[usize]) -> Result<Tensor, Error> {
    let mut parts = Vec::with_capacity(order.len());
    for &idx in order {
        parts.push(x.narrow(axis, idx, 1).map_err(c_err)?);
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::cat(&refs, axis)
        .and_then(|t| t.contiguous())
        .map_err(c_err)
}

fn masked_fill_zero_3d(x: &Tensor, mask: &[Vec<Vec<bool>>]) -> Result<Tensor, Error> {
    let vals = x.to_vec3::<f32>().map_err(c_err)?;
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
    Tensor::from_vec(flat, (b, s, d), &Device::Cpu).map_err(c_err)
}

fn bool_mask_to_tensor(mask: &[Vec<Vec<bool>>]) -> Result<Tensor, Error> {
    mask_from_bool_3d(mask).map_err(c_err)
}

fn invert_bool_mask(mask: &[Vec<Vec<bool>>]) -> Vec<Vec<Vec<bool>>> {
    mask.iter()
        .map(|b| b.iter().map(|s| s.iter().map(|&v| !v).collect()).collect())
        .collect()
}

fn run_axis(kind: ModelKind, inputs: &Value, ctx: &RunContext) -> Result<Value, Error> {
    let name = inputs["name"]
        .as_str()
        .ok_or_else(|| ref_err("name", "axis 缺少 name"))?;
    let resolved = resolve_model(name).map_err(|e| e.to_its_error())?;
    if resolved != kind
        || resolve_model(kind.canonical_name()).map_err(|e| e.to_its_error())? != kind
    {
        return Err(ref_err(
            "id",
            format!("{name} 的注册目标不符：{}", resolved.id()),
        ));
    }
    let cfg = ModelConfig::from_json(kind, &inputs["config"]).map_err(|e| e.to_its_error())?;
    let weights = weights_from_json(&inputs["weights"])?;
    let model = RecurrentModel::from_named(kind, cfg, weights).map_err(|e| e.to_its_error())?;
    let x = tensor_from_json(&inputs["x"])?;
    let prediction = model
        .forward_eval(&x, None, ctx)
        .map_err(|e| e.to_its_error())?;
    let batch = x.dim(0).map_err(c_err)?;
    let mut singles = Vec::with_capacity(batch);
    for i in 0..batch {
        let win = x
            .narrow(0, i, 1)
            .and_then(|t| t.contiguous())
            .map_err(c_err)?;
        singles.push(
            model
                .forward_eval(&win, None, ctx)
                .map_err(|e| e.to_its_error())?,
        );
    }
    let single_refs: Vec<&Tensor> = singles.iter().collect();
    let single_predictions = Tensor::cat(&single_refs, 0).map_err(c_err)?;

    let perm: Vec<usize> =
        serde_json::from_value(inputs["permutation"].clone()).map_err(json_err)?;
    let time_perm: Vec<usize> =
        serde_json::from_value(inputs["time_permutation"].clone()).map_err(json_err)?;
    let permuted_prediction = model
        .forward_eval(&permute_axis(&x, 2, &perm)?, None, ctx)
        .map_err(|e| e.to_its_error())?;
    let time_permuted_prediction = model
        .forward_eval(&permute_axis(&x, 1, &time_perm)?, None, ctx)
        .map_err(|e| e.to_its_error())?;

    let wrong_category = inputs["wrong_category"]
        .as_str()
        .ok_or_else(|| ref_err("wrong_category", "axis 缺少 wrong_category"))?;
    let wrong_task_allowed = kind.category() == wrong_category;
    if resolve_model_for_category(name, wrong_category).is_ok() {
        return Err(ref_err("wrong_category", "构造前类别门禁未拦截错误类别"));
    }
    let wrong_call_error = match ModelConfig::from_json(kind, &inputs["wrong_config"])
        .and_then(|bad_cfg| RecurrentModel::from_named(kind, bad_cfg, BTreeMap::new()))
    {
        Ok(_) => return Err(ref_err("wrong_config", "模型未拒绝错误任务配置")),
        Err(err) => err.python_error_name(),
    };
    let bad_width = tensor_from_json(&inputs["bad_width_input"])?;
    let width_error = match model.forward_eval(&bad_width, None, ctx) {
        Ok(_) => return Err(ref_err("bad_width_input", "模型未拒绝错误输入宽度")),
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

fn run_states(kind: ModelKind, inputs: &Value, ctx: &RunContext) -> Result<Value, Error> {
    let cfg = ModelConfig::from_json(kind, &inputs["config"]).map_err(|e| e.to_its_error())?;
    let weights = weights_from_json(&inputs["weights"])?;
    let model = RecurrentModel::from_named(kind, cfg, weights).map_err(|e| e.to_its_error())?;
    let x = tensor_from_json(&inputs["x"])?;
    let sequence = if kind == ModelKind::ForecastingLstm {
        x.transpose(1, 2)
            .and_then(|t| t.contiguous())
            .map_err(c_err)?
    } else {
        x.clone()
    };
    let initial =
        state_from_raw(serde_json::from_value(inputs["initial_state"].clone()).map_err(json_err)?)?;
    let warm =
        state_from_raw(serde_json::from_value(inputs["warm_state"].clone()).map_err(json_err)?)?;
    let masks = dropout_masks_from_json(&inputs["dropout_masks"])?;

    let eval_prediction = model
        .forward_eval(&x, None, ctx)
        .map_err(|e| e.to_its_error())?;
    let train_prediction = model
        .forward_train(&x, None, &masks, ctx)
        .map_err(|e| e.to_its_error())?;
    let eval_trace = model
        .forward_core(&sequence, Some(&initial), false, &[], ctx)
        .map_err(|e| e.to_its_error())?;
    let eval_zero = model
        .forward_core(&sequence, None, false, &[], ctx)
        .map_err(|e| e.to_its_error())?;
    if eval_trace.sequence.to_vec3::<f32>().map_err(c_err)?
        != eval_zero.sequence.to_vec3::<f32>().map_err(c_err)?
    {
        return Err(ref_err("initial_state", "显式零初态与默认零初态输出不一致"));
    }
    let train_trace = model
        .forward_core(&sequence, Some(&initial), true, &masks.interlayer, ctx)
        .map_err(|e| e.to_its_error())?;
    let warm_trace = model
        .forward_core(&sequence, Some(&warm), false, &[], ctx)
        .map_err(|e| e.to_its_error())?;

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
) -> Result<Value, Error> {
    let cfg = ModelConfig::from_json(kind, &inputs["config"]).map_err(|e| e.to_its_error())?;
    let weights = weights_from_json(&inputs["weights"])?;
    let model =
        RecurrentModel::from_named(kind, cfg.clone(), weights).map_err(|e| e.to_its_error())?;
    let raw_x = tensor_from_json(&inputs["x"])?;
    let (x, mask_tensor, opp_mask_tensor) = if task == "imputation" {
        let bool_mask: Vec<Vec<Vec<bool>>> =
            serde_json::from_value(inputs["mask"].clone()).map_err(json_err)?;
        let masked_x = masked_fill_zero_3d(&raw_x, &bool_mask)?;
        let mt = bool_mask_to_tensor(&bool_mask)?;
        let omt = bool_mask_to_tensor(&invert_bool_mask(&bool_mask))?;
        (masked_x, Some(mt), Some(omt))
    } else {
        (raw_x, None, None)
    };
    let prediction = model
        .forward_eval(&x, mask_tensor.as_ref(), ctx)
        .map_err(|e| e.to_its_error())?;
    let mut out = Map::new();
    out.insert("prediction".into(), tensor_to_json(&prediction)?);
    if task == "classification" {
        let rows = prediction.to_vec2::<f32>().map_err(c_err)?;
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
        let opposite = model
            .forward_eval(&x, opp_mask_tensor.as_ref(), ctx)
            .map_err(|e| e.to_its_error())?;
        out.insert(
            "opposite_mask_prediction".into(),
            tensor_to_json(&opposite)?,
        );
    }
    let bytes = model.encode_safetensors().map_err(|e| e.to_its_error())?;
    let restored = RecurrentModel::decode_safetensors_strict(kind, cfg, &bytes)
        .map_err(|e| e.to_its_error())?;
    let replay = restored
        .forward_eval(&x, mask_tensor.as_ref(), ctx)
        .map_err(|e| e.to_its_error())?;
    if tensor_to_json(&prediction)? != tensor_to_json(&replay)? {
        return Err(ref_err("checkpoint", "严格重载未复现任务分派输出"));
    }
    out.insert("restored_output".into(), tensor_to_json(&replay)?);
    Ok(Value::Object(out))
}

fn run_training(kind: ModelKind, inputs: &Value, ctx: &RunContext) -> Result<Value, Error> {
    let cfg = ModelConfig::from_json(kind, &inputs["config"]).map_err(|e| e.to_its_error())?;
    let weights = weights_from_json(&inputs["weights"])?;
    let mut model = RecurrentModel::from_named(kind, cfg, weights).map_err(|e| e.to_its_error())?;
    let opt: OptimizerSpec =
        serde_json::from_value(inputs["optimizer"].clone()).map_err(json_err)?;
    if opt.name != "SGD" {
        return Err(ref_err(
            "optimizer",
            format!("不支持的优化器：{}", opt.name),
        ));
    }
    let values: Vec<f64> = serde_json::from_value(inputs["values"].clone()).map_err(json_err)?;
    let lags: [usize; 3] = serde_json::from_value(inputs["lags"].clone()).map_err(json_err)?;
    let split: [usize; 4] = serde_json::from_value(inputs["split"].clone()).map_err(json_err)?;
    let target_starts: TargetStarts =
        serde_json::from_value(inputs["target_starts"].clone()).map_err(json_err)?;
    let batch_size = inputs["batch_size"]
        .as_u64()
        .ok_or_else(|| ref_err("batch_size", "缺少 batch_size"))? as usize;
    let epochs = inputs["epochs"]
        .as_u64()
        .ok_or_else(|| ref_err("epochs", "缺少 epochs"))? as usize;
    let history_length = inputs["history_length"]
        .as_u64()
        .ok_or_else(|| ref_err("history_length", "缺少 history_length"))?
        as usize;
    let missing_key = inputs["missing_key"]
        .as_str()
        .ok_or_else(|| ref_err("missing_key", "缺少 missing_key"))?;
    let raw_masks = inputs["dropout_masks"]
        .as_array()
        .ok_or_else(|| ref_err("dropout_masks", "dropout_masks 必须为数组"))?;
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
    )
    .map_err(|e| e.to_its_error())?;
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

pub fn run_reference_json(raw: &str, ctx: &RunContext) -> Result<Value, Error> {
    ctx.check()?;
    let req: Request = serde_json::from_str(raw).map_err(json_err)?;
    let _ = req.scenario;
    if req.inputs["device"].as_str() != Some("cpu")
        || req.inputs["dtype"].as_str() != Some("float32")
    {
        return Err(Error::new(
            "unsupported_device",
            "device",
            ORIGIN,
            "仅支持 cpu float32 参考请求",
        ));
    }
    let kind = resolve_model(&req.id).map_err(|e| e.to_its_error())?;
    if kind.id() != req.id {
        return Err(ref_err(
            "id",
            format!("请求 ID 必须为规范 ID：{}", kind.id()),
        ));
    }
    match req.branch.as_str() {
        "axis" => run_axis(kind, &req.inputs, ctx),
        "layer" | "stacked" | "bidirectional" => run_states(kind, &req.inputs, ctx),
        "long_term_forecast" | "classification" | "imputation" | "anomaly_detection" => {
            run_dispatch(kind, &req.branch, &req.inputs, ctx)
        }
        "train_401" | "train_402" | "train_403" => run_training(kind, &req.inputs, ctx),
        other => Err(ref_err("branch", format!("未知分支：{other}"))),
    }
}
