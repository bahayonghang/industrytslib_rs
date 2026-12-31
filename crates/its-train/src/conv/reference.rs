//! 卷积、时序分类与多输出卷积预测（#17）统一 JSON 参考分派入口。

use std::collections::BTreeMap;

use candle_core::{Device, Tensor};
use its_core::{Error, RunContext};
use its_models::conv::classification::{
    LabelTable, evaluate_classification, validate_classification_target_shape,
    validate_regression_target_shape,
};
use its_models::conv::{
    Cnn1dConfig, CnnConfig, ConvConfig, ConvError, ConvModel, ConvModelKind, ForecastingTcnConfig,
    LstmState, NamedTensors, SoftSensorTcnConfig, mask_from_bool_2d, mask_from_bool_3d,
    resolve_conv_model, resolve_conv_model_for_category,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::{Cnn1dTrainSpec, RegressionTrainSpec, TargetStarts, train_cnn1d, train_regression};

const ORIGIN: &str = "conv_reference";

fn ref_err(field: &str, reason: impl Into<String>) -> Error {
    Error::new("invalid_model", field, ORIGIN, reason)
}

fn c_err(err: candle_core::Error) -> Error {
    Error::new("tensor_error", "tensor", ORIGIN, err.to_string())
}

fn j_err(err: serde_json::Error) -> Error {
    ref_err("request", err.to_string())
}

#[derive(Deserialize)]
struct Request {
    id: String,
    #[serde(default)]
    #[allow(dead_code)]
    scenario: Option<String>,
    branch: String,
    inputs: Value,
}

#[derive(Deserialize)]
struct RawState {
    hidden: Vec<Vec<Vec<f32>>>,
    cell: Vec<Vec<Vec<f32>>>,
}

#[derive(Deserialize)]
struct OptimizerSpec {
    #[allow(dead_code)]
    name: String,
    lr: f64,
}

fn tensor_from_json(value: &Value) -> Result<Tensor, Error> {
    match value {
        Value::Array(rows) if !rows.is_empty() => match &rows[0] {
            Value::Number(_) => {
                let data: Vec<f32> = serde_json::from_value(value.clone()).map_err(j_err)?;
                Tensor::from_vec(data, rows.len(), &Device::Cpu).map_err(c_err)
            }
            Value::Array(inner) if !inner.is_empty() => match &inner[0] {
                Value::Number(_) => {
                    let data: Vec<Vec<f32>> =
                        serde_json::from_value(value.clone()).map_err(j_err)?;
                    let r = data.len();
                    let c = data[0].len();
                    let flat: Vec<f32> = data.into_iter().flatten().collect();
                    Tensor::from_vec(flat, (r, c), &Device::Cpu).map_err(c_err)
                }
                Value::Array(_) => {
                    let data: Vec<Vec<Vec<f32>>> =
                        serde_json::from_value(value.clone()).map_err(j_err)?;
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

fn split_state_from_json(value: &Value) -> Result<(NamedTensors, BTreeMap<String, i64>), Error> {
    let map = value
        .as_object()
        .ok_or_else(|| ref_err("weights", "weights 须为对象"))?;
    let mut f32_map = NamedTensors::new();
    let mut i64_map = BTreeMap::new();
    for (k, v) in map {
        if let Some(n) = v.as_i64() {
            i64_map.insert(k.clone(), n);
        } else {
            f32_map.insert(k.clone(), tensor_from_json(v)?);
        }
    }
    Ok((f32_map, i64_map))
}

fn weights_to_json(map: &NamedTensors) -> Result<Value, Error> {
    let mut out = Map::new();
    for (k, v) in map {
        out.insert(k.clone(), tensor_to_json(v)?);
    }
    Ok(Value::Object(out))
}

fn buffers_to_json(
    f32_map: &NamedTensors,
    i64_map: &BTreeMap<String, i64>,
) -> Result<Value, Error> {
    let mut out = Map::new();
    for (k, v) in f32_map {
        out.insert(k.clone(), tensor_to_json(v)?);
    }
    for (k, &v) in i64_map {
        out.insert(k.clone(), json!(v));
    }
    Ok(Value::Object(out))
}

fn state_from_raw(raw: RawState) -> Result<LstmState, Error> {
    let hd = (
        raw.hidden.len(),
        raw.hidden[0].len(),
        raw.hidden[0][0].len(),
    );
    let hf: Vec<f32> = raw.hidden.into_iter().flatten().flatten().collect();
    let cd = (raw.cell.len(), raw.cell[0].len(), raw.cell[0][0].len());
    let cf: Vec<f32> = raw.cell.into_iter().flatten().flatten().collect();
    Ok(LstmState {
        hidden: Tensor::from_vec(hf, hd, &Device::Cpu).map_err(c_err)?,
        cell: Tensor::from_vec(cf, cd, &Device::Cpu).map_err(c_err)?,
    })
}

fn slice_state(state: &LstmState, idx: usize) -> Result<LstmState, Error> {
    Ok(LstmState {
        hidden: state
            .hidden
            .narrow(1, idx, 1)
            .and_then(|t| t.contiguous())
            .map_err(c_err)?,
        cell: state
            .cell
            .narrow(1, idx, 1)
            .and_then(|t| t.contiguous())
            .map_err(c_err)?,
    })
}

fn parse_config(kind: ConvModelKind, value: &Value) -> Result<ConvConfig, Error> {
    Ok(match kind {
        ConvModelKind::Cnn => {
            ConvConfig::Cnn(serde_json::from_value::<CnnConfig>(value.clone()).map_err(j_err)?)
        }
        ConvModelKind::Cnn1d => {
            ConvConfig::Cnn1d(serde_json::from_value::<Cnn1dConfig>(value.clone()).map_err(j_err)?)
        }
        ConvModelKind::ForecastingTcn => ConvConfig::ForecastingTcn(
            serde_json::from_value::<ForecastingTcnConfig>(value.clone()).map_err(j_err)?,
        ),
        ConvModelKind::SoftSensorTcn => ConvConfig::SoftSensorTcn(
            serde_json::from_value::<SoftSensorTcnConfig>(value.clone()).map_err(j_err)?,
        ),
    })
}

fn parse_mask_list(value: &Value) -> Result<Vec<Tensor>, Error> {
    let arr = value
        .as_array()
        .ok_or_else(|| ref_err("masks", "掩码须为数组"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let rows = item
            .as_array()
            .ok_or_else(|| ref_err("mask", "掩码元素须为数组"))?;
        let is_3d = rows
            .first()
            .and_then(Value::as_array)
            .and_then(|r| r.first())
            .is_some_and(Value::is_array);
        if is_3d {
            let b3: Vec<Vec<Vec<bool>>> = serde_json::from_value(item.clone()).map_err(j_err)?;
            out.push(mask_from_bool_3d(&b3).map_err(c_err)?);
        } else {
            let b2: Vec<Vec<bool>> = serde_json::from_value(item.clone()).map_err(j_err)?;
            out.push(mask_from_bool_2d(&b2).map_err(c_err)?);
        }
    }
    Ok(out)
}

fn permute_features(x: &Tensor, perm: &[usize]) -> Result<Tensor, Error> {
    let slices: Vec<Tensor> = perm
        .iter()
        .map(|&idx| x.narrow(2, idx, 1).map_err(c_err))
        .collect::<Result<Vec<_>, _>>()?;
    let refs: Vec<&Tensor> = slices.iter().collect();
    Tensor::cat(&refs, 2)
        .and_then(|t| t.contiguous())
        .map_err(c_err)
}

fn permute_time(x: &Tensor, perm: &[usize]) -> Result<Tensor, Error> {
    let slices: Vec<Tensor> = perm
        .iter()
        .map(|&idx| x.narrow(1, idx, 1).map_err(c_err))
        .collect::<Result<Vec<_>, _>>()?;
    let refs: Vec<&Tensor> = slices.iter().collect();
    Tensor::cat(&refs, 1)
        .and_then(|t| t.contiguous())
        .map_err(c_err)
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32, Error> {
    a.sub(b)
        .and_then(|d| d.abs())
        .and_then(|d| d.flatten_all())
        .and_then(|d| d.max(0))
        .and_then(|m| m.to_scalar::<f32>())
        .map_err(c_err)
}

fn req<'a>(v: &'a Value, k: &str) -> Result<&'a Value, Error> {
    v.get(k).ok_or_else(|| ref_err(k, format!("缺少字段：{k}")))
}

fn map_conv_err(err: ConvError) -> Error {
    err.to_its_error()
}

fn run_axis(kind: ConvModelKind, inputs: &Value) -> Result<Value, Error> {
    let name = req(inputs, "name")?
        .as_str()
        .ok_or_else(|| ref_err("name", "须为字符串"))?;
    let resolved = resolve_conv_model(name).map_err(map_conv_err)?;
    if resolved != kind {
        return Err(ref_err("name", "解析的模型 ID 与请求不符"));
    }
    let wrong_cat = req(inputs, "wrong_category")?
        .as_str()
        .ok_or_else(|| ref_err("wrong_category", "须为字符串"))?;
    let wrong_task_allowed = resolve_conv_model_for_category(name, wrong_cat).is_ok();
    let cfg = parse_config(kind, req(inputs, "config")?)?;
    let (f32_map, i64_map) = split_state_from_json(req(inputs, "weights")?)?;
    let model =
        ConvModel::from_config_and_state(kind, cfg.clone(), f32_map.clone(), i64_map.clone())
            .map_err(map_conv_err)?;
    let x = tensor_from_json(req(inputs, "x")?)?;
    let perm: Vec<usize> =
        serde_json::from_value(req(inputs, "permutation")?.clone()).map_err(j_err)?;
    let tperm: Vec<usize> =
        serde_json::from_value(req(inputs, "time_permutation")?.clone()).map_err(j_err)?;
    let bad_width = tensor_from_json(req(inputs, "bad_width_input")?)?;
    let bad_lbl_shape: Vec<usize> =
        serde_json::from_value(req(inputs, "bad_label_shape")?.clone()).map_err(j_err)?;

    let init = if kind == ConvModelKind::Cnn {
        Some(state_from_raw(
            serde_json::from_value(req(inputs, "initial_state")?.clone()).map_err(j_err)?,
        )?)
    } else {
        None
    };

    let pred = model
        .forward_eval(&x, init.as_ref())
        .map_err(map_conv_err)?;
    let batch = x.dims3().map_err(c_err)?.0;
    let mut single_list = Vec::with_capacity(batch);
    for i in 0..batch {
        let xi = x
            .narrow(0, i, 1)
            .and_then(|t| t.contiguous())
            .map_err(c_err)?;
        let si = init.as_ref().map(|st| slice_state(st, i)).transpose()?;
        single_list.push(model.forward_eval(&xi, si.as_ref()).map_err(map_conv_err)?);
    }
    let single_refs: Vec<&Tensor> = single_list.iter().collect();
    let singles = Tensor::cat(&single_refs, 0).map_err(c_err)?;
    let xp = permute_features(&x, &perm)?;
    let permuted = model
        .forward_eval(&xp, init.as_ref())
        .map_err(map_conv_err)?;
    let xt = permute_time(&x, &tperm)?;
    let time_permuted = model
        .forward_eval(&xt, init.as_ref())
        .map_err(map_conv_err)?;

    let width_error = match model.forward_eval(&bad_width, init.as_ref()) {
        Ok(_) => "accepted",
        Err(e) => e.python_error_name(),
    };
    let bad_lbl_res = if kind == ConvModelKind::Cnn1d {
        validate_classification_target_shape(batch, &bad_lbl_shape)
    } else {
        validate_regression_target_shape(pred.dims(), &bad_lbl_shape)
    };
    let bad_label_shape_rejected = if bad_lbl_res.is_err() {
        "shape_mismatch"
    } else {
        "accepted"
    };

    let wrong_cat = match kind.category() {
        "soft_sensor" => "forecasting",
        _ => "soft_sensor",
    };
    let wrong_call_error =
        match its_models::conv::resolve_conv_model_for_category(kind.canonical_name(), wrong_cat) {
            Err(e) if e.kind == its_models::conv::ConvErrorKind::WrongCategory => {
                "category_mismatch"
            }
            Ok(_) => {
                return Err(Error::new(
                    "invalid_config",
                    "category",
                    kind.id(),
                    "未拒绝错误类别调用",
                ));
            }
            Err(e) => return Err(map_conv_err(e)),
        };

    let mut out = Map::new();
    out.insert("resolved_id".into(), json!(kind.id()));
    out.insert("implementation".into(), json!(kind.implementation()));
    out.insert("wrong_task_allowed".into(), json!(wrong_task_allowed));
    out.insert("wrong_call_error".into(), json!(wrong_call_error));
    out.insert("width_error".into(), json!(width_error));
    out.insert(
        "bad_label_shape_rejected".into(),
        json!(bad_label_shape_rejected),
    );
    out.insert("prediction".into(), tensor_to_json(&pred)?);
    out.insert("single_predictions".into(), tensor_to_json(&singles)?);
    out.insert("permuted_prediction".into(), tensor_to_json(&permuted)?);
    out.insert(
        "time_permuted_prediction".into(),
        tensor_to_json(&time_permuted)?,
    );

    match kind {
        ConvModelKind::Cnn => {
            out.insert("unused_modules".into(), json!(["dense", "relu"]));
        }
        ConvModelKind::Cnn1d => {
            let long_x = tensor_from_json(req(inputs, "long_x")?)?;
            let long_pred = model.forward_eval(&long_x, None).map_err(map_conv_err)?;
            let train_masks = parse_mask_list(req(inputs, "train_dropout_masks")?)?;
            let mut bn_model = ConvModel::from_config_and_state(kind, cfg, f32_map, i64_map)
                .map_err(map_conv_err)?;
            let train_logits = bn_model
                .forward_train(&x, None, &train_masks)
                .map_err(map_conv_err)?;
            let bn_bufs = buffers_to_json(&bn_model.f32_buffers(), &bn_model.i64_buffers())?;
            let eval_logits = bn_model.forward_eval(&x, None).map_err(map_conv_err)?;
            out.insert("short_prediction".into(), tensor_to_json(&pred)?);
            out.insert("long_prediction".into(), tensor_to_json(&long_pred)?);
            out.insert("train_mode_logits".into(), tensor_to_json(&train_logits)?);
            out.insert("eval_mode_logits".into(), tensor_to_json(&eval_logits)?);
            out.insert("bn_buffers_after_train".into(), bn_bufs);
        }
        ConvModelKind::ForecastingTcn => {
            let (in_ch, out_ch, has_ds) =
                model.first_forecasting_tcn_geometry().ok_or_else(|| {
                    Error::new(
                        "invalid_model",
                        "blocks",
                        kind.id(),
                        "缺少 Forecasting_TCN 首层卷积块",
                    )
                })?;
            out.insert("first_conv_in_channels".into(), json!(in_ch));
            out.insert("first_conv_out_channels".into(), json!(out_ch));
            out.insert("has_downsample".into(), json!(has_ds));
        }
        ConvModelKind::SoftSensorTcn => {}
    }
    Ok(Value::Object(out))
}

fn run_random_state(inputs: &Value) -> Result<Value, Error> {
    let cfg = parse_config(ConvModelKind::Cnn, req(inputs, "config")?)?;
    let (f32_map, i64_map) = split_state_from_json(req(inputs, "weights")?)?;
    let model = ConvModel::from_config_and_state(ConvModelKind::Cnn, cfg, f32_map, i64_map)
        .map_err(map_conv_err)?;
    let x = tensor_from_json(req(inputs, "x")?)?;
    let eval_init = state_from_raw(
        serde_json::from_value(req(inputs, "eval_initial_state")?.clone()).map_err(j_err)?,
    )?;
    let alt_init = state_from_raw(
        serde_json::from_value(req(inputs, "alt_initial_state")?.clone()).map_err(j_err)?,
    )?;
    let train_init = state_from_raw(
        serde_json::from_value(req(inputs, "train_initial_state")?.clone()).map_err(j_err)?,
    )?;
    let masks = parse_mask_list(req(inputs, "dropout_masks")?)?;

    let d1 = model
        .forward_cnn_detail(&x, &eval_init, false, None)
        .map_err(map_conv_err)?;
    let d_rep = model
        .forward_cnn_detail(&x, &eval_init, false, None)
        .map_err(map_conv_err)?;
    let d_alt = model
        .forward_cnn_detail(&x, &alt_init, false, None)
        .map_err(map_conv_err)?;
    let d_tr = model
        .forward_cnn_detail(&x, &train_init, true, masks.first())
        .map_err(map_conv_err)?;
    let repeat_fixed_diff = max_abs_diff(&d1.pred, &d_rep.pred)?;
    let resampled_diff_nonzero = max_abs_diff(&d1.pred, &d_alt.pred)? > 1e-6;
    Ok(json!({
        "conv_output": tensor_to_json(&d1.conv_output)?,
        "lstm_sequence": tensor_to_json(&d1.lstm_sequence)?,
        "lstm_hidden": tensor_to_json(&d1.lstm_hidden)?,
        "lstm_cell": tensor_to_json(&d1.lstm_cell)?,
        "eval_prediction": tensor_to_json(&d1.pred)?,
        "train_prediction": tensor_to_json(&d_tr.pred)?,
        "repeat_fixed_diff": repeat_fixed_diff,
        "resampled_diff_nonzero": resampled_diff_nonzero,
    }))
}

fn run_tail_batch(kind: ConvModelKind, inputs: &Value) -> Result<Value, Error> {
    let cfg = parse_config(kind, req(inputs, "config")?)?;
    let (f32_map, i64_map) = split_state_from_json(req(inputs, "weights")?)?;
    let model =
        ConvModel::from_config_and_state(kind, cfg, f32_map, i64_map).map_err(map_conv_err)?;
    let x = tensor_from_json(req(inputs, "x")?)?;
    let init = if kind == ConvModelKind::Cnn {
        Some(state_from_raw(
            serde_json::from_value(req(inputs, "initial_state")?.clone()).map_err(j_err)?,
        )?)
    } else {
        None
    };
    let pred = model
        .forward_eval(&x, init.as_ref())
        .map_err(map_conv_err)?;
    let batch = x.dims3().map_err(c_err)?.0;
    let mut singles = Vec::with_capacity(batch);
    for i in 0..batch {
        let xi = x
            .narrow(0, i, 1)
            .and_then(|t| t.contiguous())
            .map_err(c_err)?;
        let si = init.as_ref().map(|st| slice_state(st, i)).transpose()?;
        singles.push(model.forward_eval(&xi, si.as_ref()).map_err(map_conv_err)?);
    }
    let refs: Vec<&Tensor> = singles.iter().collect();
    let cat = Tensor::cat(&refs, 0).map_err(c_err)?;
    Ok(json!({
        "tail_prediction": tensor_to_json(&pred)?,
        "tail_single_predictions": tensor_to_json(&cat)?,
    }))
}

fn run_cnn1d_contract(inputs: &Value) -> Result<Value, Error> {
    let cfg = parse_config(ConvModelKind::Cnn1d, req(inputs, "config")?)?;
    let (f32_map, i64_map) = split_state_from_json(req(inputs, "weights")?)?;
    let model = ConvModel::from_config_and_state(ConvModelKind::Cnn1d, cfg, f32_map, i64_map)
        .map_err(map_conv_err)?;
    let x = tensor_from_json(req(inputs, "x")?)?;
    let label_names: Vec<String> =
        serde_json::from_value(req(inputs, "label_table")?.clone()).map_err(j_err)?;
    let table = LabelTable::new(&label_names)?;
    let targets: Vec<usize> =
        serde_json::from_value(req(inputs, "targets")?.clone()).map_err(j_err)?;
    let unknown = req(inputs, "unknown_label")?
        .as_str()
        .ok_or_else(|| ref_err("unknown_label", "须为字符串"))?;
    let bad_shape: Vec<usize> =
        serde_json::from_value(req(inputs, "bad_label_shape")?.clone()).map_err(j_err)?;
    let logits = model.forward_eval(&x, None).map_err(map_conv_err)?;
    let (pred, metrics) = evaluate_classification(&logits, &targets, &table)?;
    let batch = x.dims3().map_err(c_err)?.0;
    let bad_label_shape_rejected =
        if validate_classification_target_shape(batch, &bad_shape).is_err() {
            "shape_mismatch"
        } else {
            "accepted"
        };
    Ok(json!({
        "label_table": table.labels(),
        "logits": pred.logits,
        "probabilities": pred.probabilities,
        "predicted_indices": pred.predicted_indices,
        "predicted_labels": pred.predicted_labels,
        "confusion_matrix": metrics.confusion_matrix,
        "macro_f1": metrics.macro_f1,
        "unknown_label_rejected": table.encode(&[unknown]).is_err(),
        "bad_label_shape_rejected": bad_label_shape_rejected,
    }))
}

fn run_ftcn_dispatch(inputs: &Value, ctx: &RunContext) -> Result<Value, Error> {
    let cfg = parse_config(ConvModelKind::ForecastingTcn, req(inputs, "config")?)?;
    let (f32_map, i64_map) = split_state_from_json(req(inputs, "weights")?)?;
    let model = ConvModel::from_config_and_state(
        ConvModelKind::ForecastingTcn,
        cfg.clone(),
        f32_map,
        i64_map,
    )
    .map_err(map_conv_err)?;
    let x = tensor_from_json(req(inputs, "x")?)?;
    let pred = model.forward_eval(&x, None).map_err(map_conv_err)?;
    let tmp = tempfile::tempdir().map_err(|e| ref_err("tempdir", e.to_string()))?;
    let pkg = tmp.path().join("ftcn_pkg");
    model
        .save_inference(&pkg, Some(ctx))
        .map_err(map_conv_err)?;
    let restored = ConvModel::load_inference(&pkg, ConvModelKind::ForecastingTcn, &cfg, ctx)
        .map_err(map_conv_err)?;
    let replay = restored.forward_eval(&x, None).map_err(map_conv_err)?;
    let mut out = Map::new();
    out.insert("prediction".into(), tensor_to_json(&pred)?);
    out.insert("restored_output".into(), tensor_to_json(&replay)?);
    if let ConvConfig::ForecastingTcn(fc) = &cfg
        && fc.task_name == "classification"
    {
        let targets: Vec<usize> =
            serde_json::from_value(req(inputs, "targets")?.clone()).map_err(j_err)?;
        let n_cls = fc.num_class.unwrap_or(0);
        let names: Vec<String> = (0..n_cls).map(|i| format!("c{i}")).collect();
        let table = LabelTable::new(&names)?;
        let (cp, cm) = evaluate_classification(&pred, &targets, &table)?;
        out.insert("classes".into(), json!(cp.predicted_indices));
        out.insert("confusion_matrix".into(), json!(cm.confusion_matrix));
        out.insert("macro_f1".into(), json!(cm.macro_f1));
    }
    Ok(Value::Object(out))
}

fn run_ftcn_unsupported(inputs: &Value) -> Result<Value, Error> {
    let cfg = parse_config(ConvModelKind::ForecastingTcn, req(inputs, "config")?)?;
    let err_name = match ConvModel::from_config_and_state(
        ConvModelKind::ForecastingTcn,
        cfg,
        NamedTensors::new(),
        BTreeMap::new(),
    ) {
        Ok(_) => "accepted",
        Err(e) => e.python_error_name(),
    };
    Ok(json!({ "unsupported_task_error": err_name }))
}

fn run_stcn_multi_output(inputs: &Value) -> Result<Value, Error> {
    let x = tensor_from_json(req(inputs, "x")?)?;
    let cfg_s = parse_config(ConvModelKind::SoftSensorTcn, req(inputs, "config_single")?)?;
    let (ws, is) = split_state_from_json(req(inputs, "weights_single")?)?;
    let ms = ConvModel::from_config_and_state(ConvModelKind::SoftSensorTcn, cfg_s, ws, is)
        .map_err(map_conv_err)?;
    let cfg_m = parse_config(ConvModelKind::SoftSensorTcn, req(inputs, "config_multi")?)?;
    let (wm, im) = split_state_from_json(req(inputs, "weights_multi")?)?;
    let mm = ConvModel::from_config_and_state(ConvModelKind::SoftSensorTcn, cfg_m, wm, im)
        .map_err(map_conv_err)?;
    let os = ms.forward_eval(&x, None).map_err(map_conv_err)?;
    let om = mm.forward_eval(&x, None).map_err(map_conv_err)?;
    Ok(json!({
        "single_out_prediction": tensor_to_json(&os)?,
        "multi_out_prediction": tensor_to_json(&om)?,
    }))
}

fn run_train(kind: ConvModelKind, inputs: &Value, ctx: &RunContext) -> Result<Value, Error> {
    let cfg = parse_config(kind, req(inputs, "config")?)?;
    let (weights, _) = split_state_from_json(req(inputs, "weights")?)?;
    let values: Vec<f64> = serde_json::from_value(req(inputs, "values")?.clone()).map_err(j_err)?;
    let starts: TargetStarts =
        serde_json::from_value(req(inputs, "target_starts")?.clone()).map_err(j_err)?;
    let opt: OptimizerSpec =
        serde_json::from_value(req(inputs, "optimizer")?.clone()).map_err(j_err)?;
    let epochs = req(inputs, "epochs")?
        .as_u64()
        .ok_or_else(|| ref_err("epochs", "须为整数"))? as usize;
    let batch_size = req(inputs, "batch_size")?
        .as_u64()
        .ok_or_else(|| ref_err("batch_size", "须为整数"))? as usize;
    let missing_key = req(inputs, "missing_key")?
        .as_str()
        .ok_or_else(|| ref_err("missing_key", "须为字符串"))?;
    let raw_masks = req(inputs, "dropout_masks")?
        .as_array()
        .ok_or_else(|| ref_err("dropout_masks", "须为数组"))?;
    let dropout_masks: Vec<Vec<Tensor>> = raw_masks
        .iter()
        .map(parse_mask_list)
        .collect::<Result<Vec<_>, _>>()?;

    if kind == ConvModelKind::Cnn1d {
        let (buf_f32, buf_i64) = split_state_from_json(req(inputs, "buffers")?)?;
        let label_names: Vec<String> =
            serde_json::from_value(req(inputs, "label_table")?.clone()).map_err(j_err)?;
        let table = LabelTable::new(&label_names)?;
        let res = train_cnn1d(
            Cnn1dTrainSpec {
                config: cfg,
                initial_params: weights,
                initial_f32_buffers: buf_f32,
                initial_i64_buffers: buf_i64,
                label_table: &table,
                values: &values,
                starts: &starts,
                lr: opt.lr,
                epochs,
                batch_size,
                dropout_masks: &dropout_masks,
                missing_key,
            },
            ctx,
        )
        .map_err(map_conv_err)?;
        let epoch_weights: Vec<Value> = res
            .epoch_weights
            .iter()
            .map(weights_to_json)
            .collect::<Result<_, _>>()?;
        let epoch_buffers: Vec<Value> = res
            .epoch_f32_buffers
            .iter()
            .zip(&res.epoch_i64_buffers)
            .map(|(f, i)| buffers_to_json(f, i))
            .collect::<Result<_, _>>()?;
        return Ok(json!({
            "mean": res.mean,
            "scale": res.scale,
            "first_x": res.first_x,
            "first_target": res.first_target_cls,
            "first_prediction": res.first_prediction,
            "batch_losses": res.batch_losses,
            "input_gradient": res.input_gradient,
            "gradients": weights_to_json(&res.gradients)?,
            "unused": res.unused,
            "updated_weights": weights_to_json(&res.updated_weights)?,
            "updated_buffers": buffers_to_json(&res.updated_f32_buffers, &res.updated_i64_buffers)?,
            "epoch_weights": epoch_weights,
            "epoch_buffers": epoch_buffers,
            "validation_logits": res.validation_logits,
            "validation_macro_f1": res.validation_macro_f1,
            "validation_confusion": res.validation_confusion,
            "selected_epoch": res.selected_epoch,
            "test_logits": res.test_logits,
            "test_probabilities": res.test_probabilities,
            "test_predicted_indices": res.test_predicted_indices,
            "test_predicted_labels": res.test_predicted_labels,
            "test_macro_f1": res.test_macro_f1,
            "test_confusion": res.test_confusion,
            "reloaded_logits": res.reloaded_logits,
            "incompatible_checkpoint": res.incompatible_checkpoint,
        }));
    }

    let train_states = if kind == ConvModelKind::Cnn {
        let raw: Vec<RawState> =
            serde_json::from_value(req(inputs, "initial_states")?.clone()).map_err(j_err)?;
        Some(
            raw.into_iter()
                .map(state_from_raw)
                .collect::<Result<Vec<_>, _>>()?,
        )
    } else {
        None
    };
    let eval_states = if kind == ConvModelKind::Cnn {
        let raw: Vec<RawState> =
            serde_json::from_value(req(inputs, "eval_initial_states")?.clone()).map_err(j_err)?;
        Some(
            raw.into_iter()
                .map(state_from_raw)
                .collect::<Result<Vec<_>, _>>()?,
        )
    } else {
        None
    };
    let test_state = if kind == ConvModelKind::Cnn {
        Some(state_from_raw(
            serde_json::from_value(req(inputs, "test_initial_state")?.clone()).map_err(j_err)?,
        )?)
    } else {
        None
    };

    let res = train_regression(
        RegressionTrainSpec {
            kind,
            config: cfg,
            initial_params: weights,
            values: &values,
            starts: &starts,
            lr: opt.lr,
            epochs,
            batch_size,
            dropout_masks: &dropout_masks,
            train_initial_states: train_states.as_deref(),
            eval_initial_states: eval_states.as_deref(),
            test_initial_state: test_state.as_ref(),
            missing_key,
        },
        ctx,
    )
    .map_err(map_conv_err)?;
    let epoch_weights: Vec<Value> = res
        .epoch_weights
        .iter()
        .map(weights_to_json)
        .collect::<Result<_, _>>()?;
    let first_target = if kind == ConvModelKind::ForecastingTcn {
        json!(res.first_target_reg)
    } else {
        json!(res.first_target_reg_2d)
    };
    let first_prediction = if kind == ConvModelKind::ForecastingTcn {
        json!(res.first_prediction_3d)
    } else {
        json!(res.first_prediction)
    };
    Ok(json!({
        "mean": res.mean,
        "scale": res.scale,
        "first_x": res.first_x,
        "first_target": first_target,
        "first_prediction": first_prediction,
        "batch_losses": res.batch_losses,
        "input_gradient": res.input_gradient,
        "gradients": weights_to_json(&res.gradients)?,
        "unused": res.unused,
        "updated_weights": weights_to_json(&res.updated_weights)?,
        "epoch_weights": epoch_weights,
        "validation_prediction": res.validation_prediction,
        "validation_mae": res.validation_mae,
        "validation_rmse": res.validation_rmse,
        "selected_epoch": res.selected_epoch,
        "test_prediction": res.test_prediction,
        "test_mae": res.test_mae,
        "test_rmse": res.test_rmse,
        "reloaded_prediction": res.reloaded_prediction,
        "incompatible_checkpoint": res.incompatible_checkpoint,
    }))
}

pub fn run_reference_json(raw: &str, ctx: &RunContext) -> Result<Value, Error> {
    ctx.check()?;
    let req_obj: Request = serde_json::from_str(raw).map_err(j_err)?;
    let kind = resolve_conv_model(&req_obj.id).map_err(map_conv_err)?;
    match (kind, req_obj.branch.as_str()) {
        (k, "axis") => run_axis(k, &req_obj.inputs),
        (ConvModelKind::Cnn, "random_state") => run_random_state(&req_obj.inputs),
        (k @ (ConvModelKind::Cnn | ConvModelKind::SoftSensorTcn), "tail_batch") => {
            run_tail_batch(k, &req_obj.inputs)
        }
        (ConvModelKind::Cnn1d, "contract") => run_cnn1d_contract(&req_obj.inputs),
        (
            ConvModelKind::ForecastingTcn,
            "long_term_forecast" | "imputation" | "anomaly_detection" | "classification",
        ) => run_ftcn_dispatch(&req_obj.inputs, ctx),
        (ConvModelKind::ForecastingTcn, "unsupported_task") => {
            run_ftcn_unsupported(&req_obj.inputs)
        }
        (ConvModelKind::SoftSensorTcn, "multi_output") => run_stcn_multi_output(&req_obj.inputs),
        (k, b) if b.starts_with("train_") => run_train(k, &req_obj.inputs, ctx),
        (_, b) => Err(ref_err(
            "branch",
            format!("不支持的参考分支：{}/{b}", kind.id()),
        )),
    }
}
