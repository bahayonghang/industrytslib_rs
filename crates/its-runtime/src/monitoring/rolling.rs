//! 滚动时间折 Ridge 调参（复用 `its_models::ridge` 的标准化与 SVD 求解器）。

use super::{invalid, mae_rmse, mean};
use crate::Error;
use its_core::RunContext;
use its_models::ridge::{RidgeModel, RidgePlan, Solver, Standardize, Structure};
use serde::{Deserialize, Serialize};

const ORIGIN: &str = "monitoring.rolling";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fold {
    pub train: [usize; 2],
    pub validation: [usize; 2],
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RollingInput {
    pub values: Vec<f64>,
    pub lag: usize,
    pub folds: Vec<Fold>,
    pub test: [usize; 2],
    pub scaler: String,
    pub model: String,
    pub alpha: Vec<f64>,
    pub solver: Solver,
    pub fit_intercept: bool,
    pub objective: String,
    pub tie_break: String,
    pub fit_budget: usize,
    pub test_model: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RollingOutput {
    pub mean: Vec<f64>,
    pub scale: Vec<f64>,
    pub coefficient: Vec<Vec<f64>>,
    pub intercept: Vec<Vec<f64>>,
    pub validation_prediction: Vec<Vec<Vec<f64>>>,
    pub fold_mae: Vec<Vec<f64>>,
    pub fold_rmse: Vec<Vec<f64>>,
    pub score: Vec<f64>,
    pub winner: usize,
    pub fits_used: usize,
    pub validation_rows: usize,
    pub test_prediction: Vec<f64>,
    pub test_mae: f64,
    pub test_rmse: f64,
}

fn validate_range(
    field: &str,
    range: [usize; 2],
    lag: usize,
    len: usize,
    msg: &str,
) -> Result<(), Error> {
    if range[0] < lag || range[0] >= range[1] || range[1] > len {
        return Err(invalid(field, ORIGIN, msg));
    }
    Ok(())
}

fn validate_input(input: &RollingInput) -> Result<usize, Error> {
    if input.lag != 1 {
        return Err(invalid("lag", ORIGIN, "当前时间折参考仅支持 lag = 1"));
    }
    if input.values.is_empty() || input.values.iter().any(|v| !v.is_finite()) {
        return Err(invalid("values", ORIGIN, "输入序列必须非空且全为有限数"));
    }
    if input.folds.is_empty() {
        return Err(invalid("folds", ORIGIN, "时间折列表不能为空"));
    }
    if input.alpha.is_empty() || input.alpha.iter().any(|a| !a.is_finite() || *a < 0.0) {
        return Err(invalid(
            "alpha",
            ORIGIN,
            "正则系数列表必须非空且全为非负有限数",
        ));
    }
    if input.scaler != "StandardScaler" {
        return Err(invalid("scaler", ORIGIN, "scaler 必须为 StandardScaler"));
    }
    if input.model != "Ridge" {
        return Err(invalid("model", ORIGIN, "model 必须为 Ridge"));
    }
    if input.objective != "min_mean_fold_mae" {
        return Err(invalid(
            "objective",
            ORIGIN,
            "objective 必须为 min_mean_fold_mae",
        ));
    }
    if input.tie_break != "first" {
        return Err(invalid("tie_break", ORIGIN, "tie_break 必须为 first"));
    }
    if input.test_model != "last_fold_winner" {
        return Err(invalid(
            "test_model",
            ORIGIN,
            "test_model 必须为 last_fold_winner",
        ));
    }

    let total_fits = input
        .folds
        .len()
        .checked_mul(input.alpha.len())
        .ok_or_else(|| invalid("fit_budget", ORIGIN, "拟合次数溢出"))?;
    if total_fits > input.fit_budget {
        return Err(invalid("fit_budget", ORIGIN, "时间折拟合次数超出预算"));
    }

    let len = input.values.len();
    validate_range(
        "test",
        input.test,
        input.lag,
        len,
        "测试区间必须满足 lag <= start < stop <= len",
    )?;

    for fold in &input.folds {
        validate_range("folds", fold.train, input.lag, len, "训练区间越界或为空")?;
        validate_range(
            "folds",
            fold.validation,
            input.lag,
            len,
            "验证区间越界或为空",
        )?;
        if fold.train[1] > fold.validation[0] {
            return Err(invalid("folds", ORIGIN, "训练区间与验证区间存在重叠泄漏"));
        }
        if fold.validation[1] > input.test[0] {
            return Err(invalid("folds", ORIGIN, "时间折与测试区间存在重叠泄漏"));
        }
    }

    Ok(total_fits)
}

fn standardize_lag1(
    values: &[f64],
    range: [usize; 2],
    mean: f64,
    scale: f64,
) -> Result<Vec<f64>, Error> {
    let mut out = Vec::with_capacity(range[1] - range[0]);
    for &x in &values[range[0] - 1..range[1] - 1] {
        let z = (x - mean) / scale;
        if !z.is_finite() {
            return Err(invalid("values", ORIGIN, "标准化特征超出有限数范围"));
        }
        out.push(z);
    }
    Ok(out)
}

pub fn run_rolling(input: &RollingInput, ctx: &RunContext) -> Result<RollingOutput, Error> {
    ctx.check()?;
    validate_input(input)?;

    let columns = vec!["value".to_owned()];
    let fold_count = input.folds.len();
    let alpha_count = input.alpha.len();

    let mut fold_means = Vec::with_capacity(fold_count);
    let mut fold_scales = Vec::with_capacity(fold_count);
    let mut coefficients = Vec::with_capacity(fold_count);
    let mut intercepts = Vec::with_capacity(fold_count);
    let mut validation_predictions = Vec::with_capacity(fold_count);
    let mut fold_mae = Vec::with_capacity(fold_count);
    let mut fold_rmse = Vec::with_capacity(fold_count);

    let mut fits_used = 0usize;
    let mut validation_rows = 0usize;
    let mut last_fold_models: Vec<RidgeModel> = Vec::new();
    let mut last_scaler: Option<(f64, f64)> = None;

    for (fold_idx, fold) in input.folds.iter().enumerate() {
        ctx.check()?;
        let is_last_fold = fold_idx + 1 == fold_count;
        let [train_start, train_stop] = fold.train;
        let [val_start, val_stop] = fold.validation;

        let train_rows: Vec<Vec<f64>> = input.values[train_start - 1..train_stop - 1]
            .iter()
            .map(|&v| vec![v])
            .collect();
        let fit_range = [0, train_rows.len()];
        let fitted_scaler = Standardize::fit(&train_rows, fit_range, ctx)?;
        let fold_mean = fitted_scaler.mean[0];
        let fold_scale = fitted_scaler.scale[0];
        drop(fitted_scaler);

        let x_train = standardize_lag1(&input.values, fold.train, fold_mean, fold_scale)?;
        let y_train = &input.values[train_start..train_stop];
        let x_valid = standardize_lag1(&input.values, fold.validation, fold_mean, fold_scale)?;
        let y_valid = &input.values[val_start..val_stop];

        let mut coef_row = Vec::with_capacity(alpha_count);
        let mut intercept_row = Vec::with_capacity(alpha_count);
        let mut pred_row = Vec::with_capacity(alpha_count);
        let mut mae_row = Vec::with_capacity(alpha_count);
        let mut rmse_row = Vec::with_capacity(alpha_count);
        if is_last_fold {
            last_fold_models = Vec::with_capacity(alpha_count);
        }

        for &alpha in &input.alpha {
            if fits_used >= input.fit_budget {
                return Err(invalid("fit_budget", ORIGIN, "时间折拟合次数超出预算"));
            }
            ctx.check()?;
            let transform = Standardize {
                fit_range,
                mean: vec![fold_mean],
                scale: vec![fold_scale],
            }
            .into_fitted(ctx)?;
            let structure = Structure {
                seq_len: input.lag,
                pred_len: 1,
                target_columns: columns.clone(),
                alpha,
                fit_intercept: input.fit_intercept,
                solver: input.solver,
            };
            let plan = RidgePlan::new(columns.clone(), structure, transform, ctx)?;
            // 上游参考仅标准化输入特征，目标保持原始单位。
            let model = plan.fit(&x_train, y_train, ctx)?;
            let preds = model.predict_standardized(&x_valid, ctx)?;
            let pred_vec = preds.to_vec();
            let (mae, rmse) = mae_rmse(
                pred_vec.iter().zip(y_valid).map(|(&p, &y)| p - y),
                y_valid.len(),
            );
            coef_row.push(model.coefficients()[0][0]);
            intercept_row.push(model.intercept()[0]);
            pred_row.push(pred_vec);
            mae_row.push(mae);
            rmse_row.push(rmse);
            fits_used += 1;
            validation_rows += y_valid.len();
            if is_last_fold {
                last_fold_models.push(model);
            }
        }

        fold_means.push(fold_mean);
        fold_scales.push(fold_scale);
        coefficients.push(coef_row);
        intercepts.push(intercept_row);
        validation_predictions.push(pred_row);
        fold_mae.push(mae_row);
        fold_rmse.push(rmse_row);
        if is_last_fold {
            last_scaler = Some((fold_mean, fold_scale));
        }
    }

    let mut score = Vec::with_capacity(alpha_count);
    for a in 0..alpha_count {
        let col: Vec<f64> = fold_mae.iter().map(|row| row[a]).collect();
        score.push(mean(&col));
    }

    let mut winner = 0usize;
    let mut best_score = score[0];
    for (idx, &candidate) in score.iter().enumerate().skip(1) {
        if candidate < best_score {
            best_score = candidate;
            winner = idx;
        }
    }

    let (last_mean, last_scale) =
        last_scaler.ok_or_else(|| invalid("folds", ORIGIN, "缺少最后一折标准化参数"))?;
    let x_test = standardize_lag1(&input.values, input.test, last_mean, last_scale)?;
    let y_test = &input.values[input.test[0]..input.test[1]];
    let test_values = last_fold_models[winner].predict_standardized(&x_test, ctx)?;
    let test_prediction = test_values.to_vec();
    let (test_mae, test_rmse) = mae_rmse(
        test_prediction.iter().zip(y_test).map(|(&p, &y)| p - y),
        y_test.len(),
    );
    drop(test_values);
    drop(last_fold_models);
    ctx.check()?;

    Ok(RollingOutput {
        mean: fold_means,
        scale: fold_scales,
        coefficient: coefficients,
        intercept: intercepts,
        validation_prediction: validation_predictions,
        fold_mae,
        fold_rmse,
        score,
        winner,
        fits_used,
        validation_rows,
        test_prediction,
        test_mae,
        test_rmse,
    })
}
