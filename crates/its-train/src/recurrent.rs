//! 循环与线性基线模型的合成训练闭环与严格重载校验（Issue #18）。

use std::collections::BTreeMap;

use candle_core::{Device, Tensor, Var};
use its_core::RunContext;
use its_models::recurrent::{
    DropoutMasks, ErrorKind, ModelConfig, NamedTensors, RecurrentError, RecurrentModel,
    decode_named_safetensors, encode_named_safetensors,
};
use serde::{Deserialize, Serialize};

pub mod reference;

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TargetStarts {
    pub train: Vec<usize>,
    pub validation: Vec<usize>,
    pub test: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub batch_size: usize,
    pub epochs: usize,
    pub lr: f32,
    pub history_length: usize,
    pub lags: [usize; 3],
    pub split: [usize; 4],
    pub target_starts: TargetStarts,
}

#[derive(Debug, Clone)]
pub struct TrainTrace {
    pub mean: f64,
    pub scale: f64,
    pub first_x: Tensor,
    pub first_target: Tensor,
    pub first_prediction: Tensor,
    pub batch_losses: Vec<f32>,
    pub input_gradient: Tensor,
    pub gradients: NamedTensors,
    pub updated_weights: NamedTensors,
    pub epoch_weights: Vec<NamedTensors>,
    pub validation_prediction: Vec<Vec<f64>>,
    pub validation_mae: Vec<f64>,
    pub validation_rmse: Vec<f64>,
    pub selected_epoch: usize,
    pub test_prediction: Vec<f64>,
    pub test_mae: f64,
    pub test_rmse: f64,
    pub reloaded_prediction: Vec<f64>,
    pub incompatible_checkpoint: &'static str,
}

fn cfg_err(origin: &str, field: &str, msg: impl Into<String>) -> RecurrentError {
    RecurrentError::new(ErrorKind::InvalidConfig, field, origin, msg)
}

fn tensor_err(origin: &str, err: candle_core::Error) -> RecurrentError {
    RecurrentError::new(ErrorKind::Tensor, "tensor", origin, err.to_string())
}

/// 前 `train_end` 点的总体均值与总体标准差（`pstdev`，分母为 `n`），用 `f64` 计算以对齐 Python `statistics`。
pub fn population_mean_std(values: &[f64]) -> Result<(f64, f64), RecurrentError> {
    if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
        return Err(cfg_err(
            "recurrent_train",
            "values",
            "训练段必须非空且全为有限值",
        ));
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let scale = var.sqrt();
    if !scale.is_finite() || scale == 0.0 {
        return Err(cfg_err(
            "recurrent_train",
            "values",
            "训练段没有可用的标准差",
        ));
    }
    Ok((mean, scale))
}

fn build_windows_and_targets(
    series: &[f32],
    history_length: usize,
    forecasting: bool,
    origin: &str,
) -> Result<(Tensor, Tensor), RecurrentError> {
    if series.len() != 64 || series.iter().any(|v| !v.is_finite()) {
        return Err(cfg_err(origin, "values", "需要连续 64 分钟的有限单通道值"));
    }
    if history_length != 5 {
        return Err(cfg_err(
            origin,
            "history_length",
            "仅支持 history_length = 5",
        ));
    }
    // channels[j] = [series[j], series[j+1], series[j+2]]（滞后 [2, 1, 0]）。
    let n_ch = series.len() - 2; // 62
    let mut channels = Vec::with_capacity(n_ch * 3);
    for j in 0..n_ch {
        channels.push(series[j]);
        channels.push(series[j + 1]);
        channels.push(series[j + 2]);
    }
    // windows[j][t][c] = channels[(j + t) * 3 + c]
    let n_win = n_ch - history_length + 1; // 58
    let mut windows = Vec::with_capacity(n_win * history_length * 3);
    for j in 0..n_win {
        for t in 0..history_length {
            let base = (j + t) * 3;
            windows.extend_from_slice(&channels[base..base + 3]);
        }
    }
    let windows_tensor = Tensor::from_vec(windows, (n_win, history_length, 3), &Device::Cpu)
        .map_err(|e| tensor_err(origin, e))?;
    let target_tensor = if forecasting {
        let n_tgt = n_ch - 1; // 61
        let mut tgt = Vec::with_capacity(n_tgt * 2 * 3);
        for j in 0..n_tgt {
            let b0 = j * 3;
            let b1 = (j + 1) * 3;
            tgt.extend_from_slice(&channels[b0..b0 + 3]);
            tgt.extend_from_slice(&channels[b1..b1 + 3]);
        }
        Tensor::from_vec(tgt, (n_tgt, 2, 3), &Device::Cpu).map_err(|e| tensor_err(origin, e))?
    } else {
        let mut tgt = Vec::with_capacity(n_ch);
        for j in 0..n_ch {
            tgt.push(channels[j * 3 + 2]);
        }
        Tensor::from_vec(tgt, (n_ch, 1), &Device::Cpu).map_err(|e| tensor_err(origin, e))?
    };
    Ok((windows_tensor, target_tensor))
}

fn evaluate_split(
    model: &RecurrentModel,
    windows: &Tensor,
    starts: &[usize],
    values: &[f64],
    mean: f64,
    scale: f64,
    ctx: &RunContext,
) -> Result<(Vec<f64>, f64, f64), RecurrentError> {
    let origin = model.kind().id();
    if starts.is_empty() {
        return Err(cfg_err(origin, "target_starts", "评估起点列表不能为空"));
    }
    let first = starts[0];
    let last = *starts.last().unwrap();
    if first < 7 || last - first + 1 != starts.len() || starts.windows(2).any(|w| w[1] != w[0] + 1)
    {
        return Err(cfg_err(
            origin,
            "target_starts",
            "评估起点必须连续且不小于 7",
        ));
    }
    let x = windows
        .narrow(0, first - 7, starts.len())
        .and_then(|t| t.contiguous())
        .map_err(|e| tensor_err(origin, e))?;
    let y = model.forward_eval(&x, None, ctx)?;
    let current = if model.kind().is_forecasting() {
        y.narrow(1, 0, 1)
            .and_then(|t| t.squeeze(1))
            .and_then(|t| t.narrow(1, 2, 1))
            .and_then(|t| t.squeeze(1))
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| tensor_err(origin, e))?
    } else {
        y.narrow(1, 0, 1)
            .and_then(|t| t.squeeze(1))
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| tensor_err(origin, e))?
    };
    let mut predictions = Vec::with_capacity(current.len());
    let mut abs_sum = 0.0_f64;
    let mut sq_sum = 0.0_f64;
    for (v, &t) in current.into_iter().zip(starts) {
        let pred = f64::from(v) * scale + mean;
        let err = pred - values[t];
        predictions.push(pred);
        abs_sum += err.abs();
        sq_sum += err * err;
    }
    let n = starts.len() as f64;
    Ok((predictions, abs_sum / n, (sq_sum / n).sqrt()))
}

fn clone_detached_map(params: &NamedTensors) -> NamedTensors {
    params
        .iter()
        .map(|(k, v)| (k.clone(), v.detach()))
        .collect()
}

/// 按 `recurrent.py` 精确约定执行 2 轮无动量 SGD 训练、按首个最小验证 RMSE 选优并执行严格重载验证。
pub fn train_synthetic(
    ctx: &RunContext,
    model: &mut RecurrentModel,
    values: &[f64],
    cfg: &TrainConfig,
    dropout_masks: &[DropoutMasks],
    missing_key: &str,
) -> Result<TrainTrace, RecurrentError> {
    ctx.check()?;
    let origin = model.kind().id();
    if cfg.split != [0, 48, 56, 64]
        || cfg.lags != [2, 1, 0]
        || cfg.batch_size == 0
        || cfg.epochs == 0
    {
        return Err(cfg_err(
            origin,
            "config",
            "训练划分、滞后、轮数或批次配置不符",
        ));
    }
    if !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        return Err(cfg_err(origin, "optimizer.lr", "SGD 学习率必须为有限正数"));
    }
    let (mean, scale) = population_mean_std(&values[..48])?;
    let series: Vec<f32> = values.iter().map(|v| ((v - mean) / scale) as f32).collect();
    let forecasting = model.kind().is_forecasting();
    let (windows, targets) =
        build_windows_and_targets(&series, cfg.history_length, forecasting, origin)?;
    let steps_per_epoch = cfg.target_starts.train.len().div_ceil(cfg.batch_size);
    let total_steps = steps_per_epoch * cfg.epochs;
    if dropout_masks.len() != total_steps {
        return Err(cfg_err(
            origin,
            "dropout_masks",
            format!(
                "需要 {total_steps} 组 dropout 掩码，收到 {}",
                dropout_masks.len()
            ),
        ));
    }

    let mut batch_losses = Vec::with_capacity(total_steps);
    let mut epoch_weights = Vec::with_capacity(cfg.epochs);
    let mut validation_prediction = Vec::with_capacity(cfg.epochs);
    let mut validation_mae = Vec::with_capacity(cfg.epochs);
    let mut validation_rmse = Vec::with_capacity(cfg.epochs);

    let mut first_x = None;
    let mut first_target = None;
    let mut first_prediction = None;
    let mut input_gradient = None;
    let mut gradients = None;
    let mut updated_weights = None;

    let mut best_model: Option<RecurrentModel> = None;
    let mut selected_epoch = 0usize;
    let mut best_rmse = f64::INFINITY;
    let mut step_idx = 0usize;

    for epoch in 1..=cfg.epochs {
        for chunk in cfg.target_starts.train.chunks(cfg.batch_size) {
            ctx.check()?;
            let start = chunk[0];
            let count = chunk.len();
            if chunk.windows(2).any(|w| w[1] != w[0] + 1) || start < 7 {
                return Err(cfg_err(
                    origin,
                    "target_starts.train",
                    "训练批次起点必须连续且不小于 7",
                ));
            }
            let x = windows
                .narrow(0, start - 7, count)
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(origin, e))?;
            let target = targets
                .narrow(0, start - 2, count)
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(origin, e))?;
            let is_first = batch_losses.is_empty();
            let x_var = Var::from_tensor(&x).map_err(|e| tensor_err(origin, e))?;
            let prediction =
                model.forward_train(x_var.as_tensor(), None, &dropout_masks[step_idx], ctx)?;
            step_idx += 1;
            let loss =
                candle_nn::loss::mse(&prediction, &target).map_err(|e| tensor_err(origin, e))?;
            let loss_val = loss.to_scalar::<f32>().map_err(|e| tensor_err(origin, e))?;
            if !loss_val.is_finite() {
                return Err(RecurrentError::new(
                    ErrorKind::Tensor,
                    "loss",
                    origin,
                    "训练损失非有限",
                ));
            }
            let grads = loss.backward().map_err(|e| tensor_err(origin, e))?;
            batch_losses.push(loss_val);

            let mut step_grads = BTreeMap::new();
            let mut next_params = NamedTensors::new();
            let lr = f64::from(cfg.lr);
            for (name, param) in model.parameters() {
                let Some(g) = grads.get(param) else {
                    return Err(RecurrentError::new(
                        ErrorKind::Tensor,
                        name,
                        origin,
                        format!("反向传播缺少参数梯度：{name}"),
                    ));
                };
                let g_det = g.detach();
                let step = g_det.affine(lr, 0.0).map_err(|e| tensor_err(origin, e))?;
                let updated = param
                    .detach()
                    .sub(&step)
                    .map_err(|e| tensor_err(origin, e))?;
                if is_first {
                    step_grads.insert(name.clone(), g_det);
                }
                next_params.insert(name.clone(), updated);
            }
            if is_first {
                let Some(gx) = grads.get(x_var.as_tensor()) else {
                    return Err(RecurrentError::new(
                        ErrorKind::Tensor,
                        "x",
                        origin,
                        "反向传播缺少输入梯度",
                    ));
                };
                first_x = Some(x);
                first_target = Some(target);
                first_prediction = Some(prediction.detach());
                input_gradient = Some(gx.detach());
                gradients = Some(step_grads);
            }
            *model = model.with_parameters(next_params)?;
            if is_first {
                updated_weights = Some(clone_detached_map(model.parameters()));
            }
        }
        epoch_weights.push(clone_detached_map(model.parameters()));
        let (vp, vmae, vrmse) = evaluate_split(
            model,
            &windows,
            &cfg.target_starts.validation,
            values,
            mean,
            scale,
            ctx,
        )?;
        // 严格小于保证并列时取首个最小验证 RMSE 轮次。
        if epoch == 1 || vrmse < best_rmse {
            best_rmse = vrmse;
            best_model = Some(model.clone());
            selected_epoch = epoch;
        }
        validation_prediction.push(vp);
        validation_mae.push(vmae);
        validation_rmse.push(vrmse);
    }

    let best = best_model.expect("至少执行一轮训练");
    let test = evaluate_split(
        &best,
        &windows,
        &cfg.target_starts.test,
        values,
        mean,
        scale,
        ctx,
    )?;

    // 真实落盘 safetensors 检查点并执行 strict=True 重载验证。
    let tmp = tempfile::tempdir()
        .map_err(|e| RecurrentError::new(ErrorKind::Io, "checkpoint", origin, e.to_string()))?;
    let ckpt_path = tmp.path().join("best.safetensors");
    best.save_checkpoint(&ckpt_path)?;
    let kind = model.kind();
    let model_cfg = model.config().clone();
    let restored = RecurrentModel::load_checkpoint_strict(&ckpt_path, kind, model_cfg.clone())?;
    let replay = evaluate_split(
        &restored,
        &windows,
        &cfg.target_starts.test,
        values,
        mean,
        scale,
        ctx,
    )?;
    if replay.0 != test.0 || replay.1 != test.1 || replay.2 != test.2 {
        return Err(RecurrentError::new(
            ErrorKind::IncompatibleCheckpoint,
            "checkpoint",
            origin,
            "严格重载未复现留出集结果",
        ));
    }

    // 删除 missing_key 后严格重载必须拒绝并报不兼容错误。
    let raw_bytes = std::fs::read(&ckpt_path)
        .map_err(|e| RecurrentError::new(ErrorKind::Io, "checkpoint", origin, e.to_string()))?;
    let mut corrupt = decode_named_safetensors(&raw_bytes, origin)?;
    if corrupt.remove(missing_key).is_none() {
        return Err(cfg_err(
            origin,
            "missing_key",
            format!("检查点不存在待删除的键：{missing_key}"),
        ));
    }
    let corrupt_bytes = encode_named_safetensors(&corrupt, origin)?;
    let incompatible_checkpoint =
        match RecurrentModel::decode_safetensors_strict(kind, model_cfg, &corrupt_bytes) {
            Ok(_) => {
                return Err(RecurrentError::new(
                    ErrorKind::IncompatibleCheckpoint,
                    "checkpoint",
                    origin,
                    "缺键检查点未被严格重载拒绝",
                ));
            }
            Err(err) if err.kind == ErrorKind::IncompatibleCheckpoint => err.python_error_name(),
            Err(err) => return Err(err),
        };

    Ok(TrainTrace {
        mean,
        scale,
        first_x: first_x.unwrap(),
        first_target: first_target.unwrap(),
        first_prediction: first_prediction.unwrap(),
        batch_losses,
        input_gradient: input_gradient.unwrap(),
        gradients: gradients.unwrap(),
        updated_weights: updated_weights.unwrap(),
        epoch_weights,
        validation_prediction,
        validation_mae,
        validation_rmse,
        selected_epoch,
        test_prediction: test.0,
        test_mae: test.1,
        test_rmse: test.2,
        reloaded_prediction: replay.0,
        incompatible_checkpoint,
    })
}

/// 便捷解析 `ModelConfig` 的重导出（避免训练调用方重复依赖细节）。
pub fn parse_model_config(
    kind: its_models::recurrent::ModelKind,
    val: &serde_json::Value,
) -> Result<ModelConfig, RecurrentError> {
    ModelConfig::from_json(kind, val)
}
