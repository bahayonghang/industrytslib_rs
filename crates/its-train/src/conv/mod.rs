//! 卷积、时序分类与多输出卷积预测（#17）原生 SGD 训练与检查点闭环。

use std::collections::BTreeMap;

use candle_core::{Device, Tensor, Var};
use its_core::RunContext;
use its_models::conv::classification::{LabelTable, evaluate_classification};
use its_models::conv::{
    ConvConfig, ConvError, ConvErrorKind, ConvModel, ConvModelKind, LstmState, NamedTensors,
    cross_entropy_mean,
};
use serde::Deserialize;

pub mod reference;

#[derive(Debug, Clone, Deserialize)]
pub struct TargetStarts {
    pub train: Vec<usize>,
    pub validation: Vec<usize>,
    pub test: Vec<usize>,
}

pub struct ConvTrainResult {
    pub mean: f64,
    pub scale: f64,
    pub first_x: Vec<Vec<Vec<f32>>>,
    pub first_target_reg: Vec<Vec<Vec<f32>>>,
    pub first_target_reg_2d: Vec<Vec<f32>>,
    pub first_target_cls: Vec<i64>,
    pub first_prediction: Vec<Vec<f32>>,
    pub first_prediction_3d: Vec<Vec<Vec<f32>>>,
    pub batch_losses: Vec<f32>,
    pub input_gradient: Vec<Vec<Vec<f32>>>,
    pub gradients: NamedTensors,
    pub unused: Vec<String>,
    pub updated_weights: NamedTensors,
    pub updated_f32_buffers: NamedTensors,
    pub updated_i64_buffers: BTreeMap<String, i64>,
    pub epoch_weights: Vec<NamedTensors>,
    pub epoch_f32_buffers: Vec<NamedTensors>,
    pub epoch_i64_buffers: Vec<BTreeMap<String, i64>>,
    pub validation_prediction: Vec<Vec<f64>>,
    pub validation_mae: Vec<f64>,
    pub validation_rmse: Vec<f64>,
    pub validation_logits: Vec<Vec<Vec<f32>>>,
    pub validation_macro_f1: Vec<f32>,
    pub validation_confusion: Vec<Vec<Vec<i64>>>,
    pub selected_epoch: usize,
    pub test_prediction: Vec<f64>,
    pub test_mae: f64,
    pub test_rmse: f64,
    pub reloaded_prediction: Vec<f64>,
    pub test_logits: Vec<Vec<f32>>,
    pub test_probabilities: Vec<Vec<f32>>,
    pub test_predicted_indices: Vec<usize>,
    pub test_predicted_labels: Vec<String>,
    pub test_macro_f1: f32,
    pub test_confusion: Vec<Vec<i64>>,
    pub reloaded_logits: Vec<Vec<f32>>,
    pub incompatible_checkpoint: &'static str,
}

fn c_err(origin: &str, err: candle_core::Error) -> ConvError {
    ConvError::new(ConvErrorKind::Tensor, "tensor", origin, err.to_string())
}

fn population_mean_std(slice: &[f64], origin: &str) -> Result<(f64, f64), ConvError> {
    if slice.is_empty() {
        return Err(ConvError::new(
            ConvErrorKind::InvalidConfig,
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
        return Err(ConvError::new(
            ConvErrorKind::InvalidConfig,
            "values",
            origin,
            "训练段标准差须为正有限值",
        ));
    }
    Ok((mean, std))
}

fn build_series_data(
    values: &[f64],
    origin: &str,
) -> Result<(f64, f64, Vec<[f32; 3]>, Vec<Vec<[f32; 3]>>), ConvError> {
    if values.len() != 64 || values.iter().any(|v| !v.is_finite()) {
        return Err(ConvError::new(
            ConvErrorKind::InvalidConfig,
            "values",
            origin,
            "需要连续 64 分钟有限单通道值",
        ));
    }
    let (mean, scale) = population_mean_std(&values[..48], origin)?;
    let norm: Vec<f32> = values.iter().map(|v| ((v - mean) / scale) as f32).collect();
    let channels: Vec<[f32; 3]> = (0..62)
        .map(|t| [norm[t], norm[t + 1], norm[t + 2]])
        .collect();
    let windows: Vec<Vec<[f32; 3]>> = (0..58).map(|w| channels[w..w + 5].to_vec()).collect();
    Ok((mean, scale, channels, windows))
}

fn windows_tensor(
    windows: &[Vec<[f32; 3]>],
    start: usize,
    len: usize,
    origin: &str,
) -> Result<Tensor, ConvError> {
    let mut flat = Vec::with_capacity(len * 5 * 3);
    for w in &windows[start..start + len] {
        for step in w {
            flat.extend_from_slice(step);
        }
    }
    Tensor::from_vec(flat, (len, 5, 3), &Device::Cpu).map_err(|e| c_err(origin, e))
}

fn labels_from_windows(windows: &[Vec<[f32; 3]>], num_classes: usize) -> Vec<usize> {
    windows
        .iter()
        .map(|w| {
            let delta = w[4][2] - w[0][2];
            if delta < -0.25 {
                0
            } else if delta > 0.25 {
                num_classes - 1
            } else {
                1
            }
        })
        .collect()
}

fn sgd_step(
    params: &NamedTensors,
    grads: &candle_core::backprop::GradStore,
    lr: f64,
    origin: &str,
) -> Result<(NamedTensors, NamedTensors, Vec<String>), ConvError> {
    let mut grad_map = NamedTensors::new();
    let mut updated = NamedTensors::new();
    let mut unused = Vec::new();
    for (name, p) in params {
        if let Some(g) = grads.get(p) {
            let g_det = g.detach();
            let next = p
                .detach()
                .sub(&g_det.affine(lr, 0.0).map_err(|e| c_err(origin, e))?)
                .map_err(|e| c_err(origin, e))?;
            grad_map.insert(name.clone(), g_det);
            updated.insert(name.clone(), next);
        } else {
            unused.push(name.clone());
            updated.insert(name.clone(), p.detach());
        }
    }
    Ok((grad_map, updated, unused))
}

fn order_unused_for_model(kind: ConvModelKind, mut unused: Vec<String>) -> Vec<String> {
    if kind == ConvModelKind::Cnn {
        let mut ordered = Vec::new();
        for key in ["dense.weight", "dense.bias"] {
            if let Some(pos) = unused.iter().position(|k| k == key) {
                ordered.push(unused.remove(pos));
            }
        }
        ordered.extend(unused);
        ordered
    } else {
        unused
    }
}

fn detach_map(map: &NamedTensors) -> NamedTensors {
    map.iter().map(|(k, v)| (k.clone(), v.detach())).collect()
}

fn metrics_err(preds: &[f64], actual: &[f64]) -> (f64, f64) {
    let n = preds.len() as f64;
    let mae = preds
        .iter()
        .zip(actual)
        .map(|(p, a)| (p - a).abs())
        .sum::<f64>()
        / n;
    let rmse = (preds
        .iter()
        .zip(actual)
        .map(|(p, a)| (p - a) * (p - a))
        .sum::<f64>()
        / n)
        .sqrt();
    (mae, rmse)
}

pub struct RegressionTrainSpec<'a> {
    pub kind: ConvModelKind,
    pub config: ConvConfig,
    pub initial_params: NamedTensors,
    pub values: &'a [f64],
    pub starts: &'a TargetStarts,
    pub lr: f64,
    pub epochs: usize,
    pub batch_size: usize,
    pub dropout_masks: &'a [Vec<Tensor>],
    pub train_initial_states: Option<&'a [LstmState]>,
    pub eval_initial_states: Option<&'a [LstmState]>,
    pub test_initial_state: Option<&'a LstmState>,
    pub missing_key: &'a str,
}

pub fn train_regression(
    spec: RegressionTrainSpec<'_>,
    ctx: &RunContext,
) -> Result<ConvTrainResult, ConvError> {
    ctx.check().map_err(ConvError::from)?;
    let origin = spec.kind.id();
    let (mean, scale, channels, windows) = build_series_data(spec.values, origin)?;
    let forecasting = spec.kind == ConvModelKind::ForecastingTcn;
    let mut model = ConvModel::from_config_and_state(
        spec.kind,
        spec.config.clone(),
        spec.initial_params,
        BTreeMap::new(),
    )?;

    let mut batch_losses = Vec::new();
    let mut epoch_weights = Vec::new();
    let mut val_preds = Vec::new();
    let mut val_maes = Vec::new();
    let mut val_rmses = Vec::new();
    let mut first_x = Vec::new();
    let mut first_target_3d = Vec::new();
    let mut first_target_2d = Vec::new();
    let mut first_pred_2d = Vec::new();
    let mut first_pred_3d = Vec::new();
    let mut input_gradient = Vec::new();
    let mut first_grads = NamedTensors::new();
    let mut first_unused = Vec::new();
    let mut first_updated = NamedTensors::new();
    let mut selected_epoch = 1usize;
    let mut best_rmse = f64::INFINITY;
    let mut best_model: Option<ConvModel> = None;

    let mut step = 0usize;
    for epoch in 1..=spec.epochs {
        ctx.check().map_err(ConvError::from)?;
        for chunk in spec.starts.train.chunks(spec.batch_size) {
            let start = chunk[0];
            let b = chunk.len();
            let x_raw = windows_tensor(&windows, start - 7, b, origin)?;
            let first = batch_losses.is_empty();
            let x_var = if first {
                Some(Var::from_tensor(&x_raw).map_err(|e| c_err(origin, e))?)
            } else {
                None
            };
            let x_in = x_var.as_ref().map_or(&x_raw, |v| v.as_tensor());
            let target = if forecasting {
                let mut tflat = Vec::with_capacity(b * 2 * 3);
                for idx in (start - 2)..(start - 2 + b) {
                    tflat.extend_from_slice(&channels[idx]);
                    tflat.extend_from_slice(&channels[idx + 1]);
                }
                Tensor::from_vec(tflat, (b, 2, 3), &Device::Cpu).map_err(|e| c_err(origin, e))?
            } else {
                let tflat: Vec<f32> = ((start - 2)..(start - 2 + b))
                    .map(|idx| channels[idx][2])
                    .collect();
                Tensor::from_vec(tflat, (b, 1), &Device::Cpu).map_err(|e| c_err(origin, e))?
            };
            let init = spec.train_initial_states.map(|list| &list[step]);
            let masks = &spec.dropout_masks[step];
            let pred = model.forward_train(x_in, init, masks)?;
            let loss = pred
                .sub(&target)
                .and_then(|d| d.sqr())
                .and_then(|s| s.mean_all())
                .map_err(|e| c_err(origin, e))?;
            let loss_val = loss.to_scalar::<f32>().map_err(|e| c_err(origin, e))?;
            if !loss_val.is_finite() {
                return Err(ConvError::new(
                    ConvErrorKind::Tensor,
                    "loss",
                    origin,
                    "训练损失非有限",
                ));
            }
            let grads = loss.backward().map_err(|e| c_err(origin, e))?;
            let cur_params = model.named_parameters();
            let (grad_map, updated, unused) = sgd_step(&cur_params, &grads, spec.lr, origin)?;
            batch_losses.push(loss_val);
            if first {
                first_x = x_raw.to_vec3::<f32>().map_err(|e| c_err(origin, e))?;
                if forecasting {
                    first_target_3d = target.to_vec3::<f32>().map_err(|e| c_err(origin, e))?;
                    first_pred_3d = pred
                        .detach()
                        .to_vec3::<f32>()
                        .map_err(|e| c_err(origin, e))?;
                } else {
                    first_target_2d = target.to_vec2::<f32>().map_err(|e| c_err(origin, e))?;
                    first_pred_2d = pred
                        .detach()
                        .to_vec2::<f32>()
                        .map_err(|e| c_err(origin, e))?;
                }
                input_gradient = grads
                    .get(x_var.as_ref().expect("first batch").as_tensor())
                    .ok_or_else(|| {
                        ConvError::new(
                            ConvErrorKind::Tensor,
                            "input_gradient",
                            origin,
                            "缺少输入梯度",
                        )
                    })?
                    .to_vec3::<f32>()
                    .map_err(|e| c_err(origin, e))?;
                first_grads = grad_map;
                first_unused = order_unused_for_model(spec.kind, unused);
                first_updated = detach_map(&updated);
            }
            model = ConvModel::from_config_and_state(
                spec.kind,
                spec.config.clone(),
                updated,
                BTreeMap::new(),
            )?;
            step += 1;
        }
        epoch_weights.push(detach_map(&model.named_parameters()));

        let v_first = spec.starts.validation[0];
        let v_len = spec.starts.validation.len();
        let val_x = windows_tensor(&windows, v_first - 7, v_len, origin)?;
        let val_init = spec.eval_initial_states.map(|list| &list[epoch - 1]);
        let val_y = model.forward_eval(&val_x, val_init)?;
        let cur_f32: Vec<f32> = if forecasting {
            val_y
                .to_vec3::<f32>()
                .map_err(|e| c_err(origin, e))?
                .into_iter()
                .map(|row| row[0][2])
                .collect()
        } else {
            val_y
                .to_vec2::<f32>()
                .map_err(|e| c_err(origin, e))?
                .into_iter()
                .map(|row| row[0])
                .collect()
        };
        let pred_raw: Vec<f64> = cur_f32
            .iter()
            .map(|&v| f64::from(v) * scale + mean)
            .collect();
        let actual_raw: Vec<f64> = spec
            .starts
            .validation
            .iter()
            .map(|&t| spec.values[t])
            .collect();
        let (mae, rmse) = metrics_err(&pred_raw, &actual_raw);
        if epoch == 1 || rmse < best_rmse {
            best_rmse = rmse;
            selected_epoch = epoch;
            best_model = Some(model.clone());
        }
        val_preds.push(pred_raw);
        val_maes.push(mae);
        val_rmses.push(rmse);
    }

    let best = best_model.expect("epochs >= 1");
    let t_first = spec.starts.test[0];
    let t_len = spec.starts.test.len();
    let test_x = windows_tensor(&windows, t_first - 7, t_len, origin)?;
    let test_y = best.forward_eval(&test_x, spec.test_initial_state)?;
    let t_cur: Vec<f32> = if forecasting {
        test_y
            .to_vec3::<f32>()
            .map_err(|e| c_err(origin, e))?
            .into_iter()
            .map(|row| row[0][2])
            .collect()
    } else {
        test_y
            .to_vec2::<f32>()
            .map_err(|e| c_err(origin, e))?
            .into_iter()
            .map(|row| row[0])
            .collect()
    };
    let test_prediction: Vec<f64> = t_cur.iter().map(|&v| f64::from(v) * scale + mean).collect();
    let t_actual: Vec<f64> = spec.starts.test.iter().map(|&t| spec.values[t]).collect();
    let (test_mae, test_rmse) = metrics_err(&test_prediction, &t_actual);

    let tmp = tempfile::tempdir()
        .map_err(|e| ConvError::new(ConvErrorKind::Io, "tempdir", origin, e.to_string()))?;
    let pkg_dir = tmp.path().join("best_pkg");
    best.save_inference(&pkg_dir, Some(ctx))?;
    let restored = ConvModel::load_inference(&pkg_dir, spec.kind, &spec.config, ctx)?;
    let replay_y = restored.forward_eval(&test_x, spec.test_initial_state)?;
    let r_cur: Vec<f32> = if forecasting {
        replay_y
            .to_vec3::<f32>()
            .map_err(|e| c_err(origin, e))?
            .into_iter()
            .map(|row| row[0][2])
            .collect()
    } else {
        replay_y
            .to_vec2::<f32>()
            .map_err(|e| c_err(origin, e))?
            .into_iter()
            .map(|row| row[0])
            .collect()
    };
    let reloaded_prediction: Vec<f64> =
        r_cur.iter().map(|&v| f64::from(v) * scale + mean).collect();

    let mut damaged = best.named_parameters();
    damaged.remove(spec.missing_key);
    let incompatible_checkpoint = match ConvModel::from_config_and_state(
        spec.kind,
        spec.config.clone(),
        damaged,
        BTreeMap::new(),
    ) {
        Ok(_) => "accepted",
        Err(err) => err.python_error_name(),
    };

    Ok(ConvTrainResult {
        mean,
        scale,
        first_x,
        first_target_reg: first_target_3d,
        first_target_reg_2d: first_target_2d,
        first_target_cls: Vec::new(),
        first_prediction: first_pred_2d,
        first_prediction_3d: first_pred_3d,
        batch_losses,
        input_gradient,
        gradients: first_grads,
        unused: first_unused,
        updated_weights: first_updated,
        updated_f32_buffers: NamedTensors::new(),
        updated_i64_buffers: BTreeMap::new(),
        epoch_weights,
        epoch_f32_buffers: Vec::new(),
        epoch_i64_buffers: Vec::new(),
        validation_prediction: val_preds,
        validation_mae: val_maes,
        validation_rmse: val_rmses,
        validation_logits: Vec::new(),
        validation_macro_f1: Vec::new(),
        validation_confusion: Vec::new(),
        selected_epoch,
        test_prediction,
        test_mae,
        test_rmse,
        reloaded_prediction,
        test_logits: Vec::new(),
        test_probabilities: Vec::new(),
        test_predicted_indices: Vec::new(),
        test_predicted_labels: Vec::new(),
        test_macro_f1: 0.0,
        test_confusion: Vec::new(),
        reloaded_logits: Vec::new(),
        incompatible_checkpoint,
    })
}

pub struct Cnn1dTrainSpec<'a> {
    pub config: ConvConfig,
    pub initial_params: NamedTensors,
    pub initial_f32_buffers: NamedTensors,
    pub initial_i64_buffers: BTreeMap<String, i64>,
    pub label_table: &'a LabelTable,
    pub values: &'a [f64],
    pub starts: &'a TargetStarts,
    pub lr: f64,
    pub epochs: usize,
    pub batch_size: usize,
    pub dropout_masks: &'a [Vec<Tensor>],
    pub missing_key: &'a str,
}

pub fn train_cnn1d(
    spec: Cnn1dTrainSpec<'_>,
    ctx: &RunContext,
) -> Result<ConvTrainResult, ConvError> {
    ctx.check().map_err(ConvError::from)?;
    let kind = ConvModelKind::Cnn1d;
    let origin = kind.id();
    let (mean, scale, _channels, windows) = build_series_data(spec.values, origin)?;
    let all_labels = labels_from_windows(&windows, spec.label_table.len());
    let mut model = ConvModel::from_config_and_state(
        kind,
        spec.config.clone(),
        spec.initial_params
            .into_iter()
            .chain(spec.initial_f32_buffers)
            .collect(),
        spec.initial_i64_buffers,
    )?;

    let mut batch_losses = Vec::new();
    let mut epoch_weights = Vec::new();
    let mut epoch_f32_buffers = Vec::new();
    let mut epoch_i64_buffers = Vec::new();
    let mut val_logits_all = Vec::new();
    let mut val_f1_all = Vec::new();
    let mut val_conf_all = Vec::new();
    let mut first_x = Vec::new();
    let mut first_target_cls = Vec::new();
    let mut first_pred = Vec::new();
    let mut input_gradient = Vec::new();
    let mut first_grads = NamedTensors::new();
    let mut first_unused = Vec::new();
    let mut first_updated = NamedTensors::new();
    let mut first_up_f32 = NamedTensors::new();
    let mut first_up_i64 = BTreeMap::new();
    let mut selected_epoch = 1usize;
    let mut best_f1 = f32::NEG_INFINITY;
    let mut best_model: Option<ConvModel> = None;

    let mut step = 0usize;
    for epoch in 1..=spec.epochs {
        ctx.check().map_err(ConvError::from)?;
        for chunk in spec.starts.train.chunks(spec.batch_size) {
            let start = chunk[0];
            let b = chunk.len();
            let idx = start - 7;
            let x_raw = windows_tensor(&windows, idx, b, origin)?;
            let first = batch_losses.is_empty();
            let x_var = if first {
                Some(Var::from_tensor(&x_raw).map_err(|e| c_err(origin, e))?)
            } else {
                None
            };
            let x_in = x_var.as_ref().map_or(&x_raw, |v| v.as_tensor());
            let target = &all_labels[idx..idx + b];
            let masks = &spec.dropout_masks[step];
            let logits = model.forward_train(x_in, None, masks)?;
            let loss = cross_entropy_mean(&logits, target).map_err(|e| c_err(origin, e))?;
            let loss_val = loss.to_scalar::<f32>().map_err(|e| c_err(origin, e))?;
            let grads = loss.backward().map_err(|e| c_err(origin, e))?;
            let cur_params = model.named_parameters();
            let cur_f32 = model.f32_buffers();
            let cur_i64 = model.i64_buffers();
            let (grad_map, updated, unused) = sgd_step(&cur_params, &grads, spec.lr, origin)?;
            batch_losses.push(loss_val);
            if first {
                first_x = x_raw.to_vec3::<f32>().map_err(|e| c_err(origin, e))?;
                first_target_cls = target.iter().map(|&v| v as i64).collect();
                first_pred = logits
                    .detach()
                    .to_vec2::<f32>()
                    .map_err(|e| c_err(origin, e))?;
                input_gradient = grads
                    .get(x_var.as_ref().expect("first batch").as_tensor())
                    .ok_or_else(|| {
                        ConvError::new(
                            ConvErrorKind::Tensor,
                            "input_gradient",
                            origin,
                            "缺少输入梯度",
                        )
                    })?
                    .to_vec3::<f32>()
                    .map_err(|e| c_err(origin, e))?;
                first_grads = grad_map;
                first_unused = unused;
                first_updated = detach_map(&updated);
                first_up_f32 = detach_map(&cur_f32);
                first_up_i64 = cur_i64.clone();
            }
            let combined: NamedTensors = updated.into_iter().chain(cur_f32).collect();
            model = ConvModel::from_config_and_state(kind, spec.config.clone(), combined, cur_i64)?;
            step += 1;
        }
        epoch_weights.push(detach_map(&model.named_parameters()));
        epoch_f32_buffers.push(detach_map(&model.f32_buffers()));
        epoch_i64_buffers.push(model.i64_buffers());

        let v_idx = spec.starts.validation[0] - 7;
        let v_len = spec.starts.validation.len();
        let val_x = windows_tensor(&windows, v_idx, v_len, origin)?;
        let val_logits = model.forward_eval(&val_x, None)?;
        let (v_pred, v_metrics) = evaluate_classification(
            &val_logits,
            &all_labels[v_idx..v_idx + v_len],
            spec.label_table,
        )
        .map_err(ConvError::from)?;
        if epoch == 1 || v_metrics.macro_f1 > best_f1 {
            best_f1 = v_metrics.macro_f1;
            selected_epoch = epoch;
            best_model = Some(model.clone());
        }
        val_logits_all.push(v_pred.logits);
        val_f1_all.push(v_metrics.macro_f1);
        val_conf_all.push(v_metrics.confusion_matrix);
    }

    let best = best_model.expect("epochs >= 1");
    let t_idx = spec.starts.test[0] - 7;
    let t_len = spec.starts.test.len();
    let test_x = windows_tensor(&windows, t_idx, t_len, origin)?;
    let t_logits = best.forward_eval(&test_x, None)?;
    let (t_pred, t_metrics) = evaluate_classification(
        &t_logits,
        &all_labels[t_idx..t_idx + t_len],
        spec.label_table,
    )
    .map_err(ConvError::from)?;

    let tmp = tempfile::tempdir()
        .map_err(|e| ConvError::new(ConvErrorKind::Io, "tempdir", origin, e.to_string()))?;
    let pkg_dir = tmp.path().join("best_cnn1d");
    best.save_inference(&pkg_dir, Some(ctx))?;
    let restored = ConvModel::load_inference(&pkg_dir, kind, &spec.config, ctx)?;
    let reloaded_logits = restored
        .forward_eval(&test_x, None)?
        .to_vec2::<f32>()
        .map_err(|e| c_err(origin, e))?;

    let mut damaged: NamedTensors = best
        .named_parameters()
        .into_iter()
        .chain(best.f32_buffers())
        .collect();
    let mut damaged_i64 = best.i64_buffers();
    damaged.remove(spec.missing_key);
    damaged_i64.remove(spec.missing_key);
    let incompatible_checkpoint =
        match ConvModel::from_config_and_state(kind, spec.config.clone(), damaged, damaged_i64) {
            Ok(_) => "accepted",
            Err(err) => err.python_error_name(),
        };

    Ok(ConvTrainResult {
        mean,
        scale,
        first_x,
        first_target_reg: Vec::new(),
        first_target_reg_2d: Vec::new(),
        first_target_cls,
        first_prediction: first_pred,
        first_prediction_3d: Vec::new(),
        batch_losses,
        input_gradient,
        gradients: first_grads,
        unused: first_unused,
        updated_weights: first_updated,
        updated_f32_buffers: first_up_f32,
        updated_i64_buffers: first_up_i64,
        epoch_weights,
        epoch_f32_buffers,
        epoch_i64_buffers,
        validation_prediction: Vec::new(),
        validation_mae: Vec::new(),
        validation_rmse: Vec::new(),
        validation_logits: val_logits_all,
        validation_macro_f1: val_f1_all,
        validation_confusion: val_conf_all,
        selected_epoch,
        test_prediction: Vec::new(),
        test_mae: 0.0,
        test_rmse: 0.0,
        reloaded_prediction: Vec::new(),
        test_logits: t_pred.logits,
        test_probabilities: t_pred.probabilities,
        test_predicted_indices: t_pred.predicted_indices,
        test_predicted_labels: t_pred.predicted_labels,
        test_macro_f1: t_metrics.macro_f1,
        test_confusion: t_metrics.confusion_matrix,
        reloaded_logits,
        incompatible_checkpoint,
    })
}
