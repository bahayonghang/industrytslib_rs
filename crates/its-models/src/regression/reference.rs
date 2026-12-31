//! 经典回归与 `direct:external:pls`（#34）统一 JSON 参考分派入口，供示例与 Python 绑定复用。

use std::path::Path;

use its_core::{Error, RunContext};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    CvSplit, ELASTIC_NET_ID, Gamma, KNEIGHBORS_ID, KNeighbors, KNeighborsModel,
    KNeighborsStructure, LASSO_ID, LINEAR_ID, LinearRegression, LinearRegressionModel,
    LinearStructure, Matrix, NeighborWeights, PLS_ID, PlsPipelineModel, PlsStructure,
    RegularizedConfig, RegularizedModel, RegularizedRegressionModel, RegularizedStructure, SVR_ID,
    Standardize1D, Svr, SvrConfig, SvrModel, SvrStructure, WeightsKind, build_windows,
    regression_metrics, restore_values, select_pls_grid, summarize_control_windows,
};

const ORIGIN: &str = "regression_reference";

fn ref_err(field: &str, reason: impl Into<String>) -> Error {
    Error::new("invalid_regression", field, ORIGIN, reason)
}

fn json_err(err: serde_json::Error) -> Error {
    ref_err("request", err.to_string())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    id: String,
    #[allow(dead_code)]
    scenario: String,
    branch: String,
    inputs: Value,
}

#[derive(Serialize)]
struct MetricOut {
    mae: f64,
    rmse: f64,
}

#[derive(Serialize)]
struct FoldOut {
    train: Vec<usize>,
    validation: Vec<usize>,
}

fn to_rows(flat: &[f64], cols: usize) -> Vec<Vec<f64>> {
    flat.chunks_exact(cols).map(|r| r.to_vec()).collect()
}

fn to_rows_f32(flat: &[f32], cols: usize) -> Vec<Vec<f32>> {
    flat.chunks_exact(cols).map(|r| r.to_vec()).collect()
}

fn metrics_out(target: &[f64], pred: &[f64]) -> Result<MetricOut, Error> {
    let m = regression_metrics(target, pred)?;
    Ok(MetricOut {
        mae: m.mae,
        rmse: m.rmse,
    })
}

fn parse_cv(ml_params: &Value) -> Result<CvSplit, Error> {
    match ml_params.get("cv") {
        None | Some(Value::Null) => Ok(CvSplit::KFold { n_splits: 5 }),
        Some(cv) => Ok(CvSplit::TimeSeriesSplit {
            n_splits: cv["n_splits"]
                .as_u64()
                .ok_or_else(|| ref_err("cv.n_splits", "缺少 n_splits"))?
                as usize,
            test_size: cv["test_size"]
                .as_u64()
                .ok_or_else(|| ref_err("cv.test_size", "缺少 test_size"))?
                as usize,
            gap: cv["gap"]
                .as_u64()
                .ok_or_else(|| ref_err("cv.gap", "缺少 gap"))? as usize,
        }),
    }
}

fn parse_f64_vec(v: &Value, field: &str) -> Result<Vec<f64>, Error> {
    let arr = v
        .as_array()
        .ok_or_else(|| ref_err(field, format!("{field} 必须是数组")))?;
    arr.iter()
        .map(|x| {
            x.as_f64()
                .ok_or_else(|| ref_err(field, format!("{field} 元素必须是数字")))
        })
        .collect()
}

fn parse_usize_vec(v: &Value, field: &str) -> Result<Vec<usize>, Error> {
    let arr = v
        .as_array()
        .ok_or_else(|| ref_err(field, format!("{field} 必须是数组")))?;
    arr.iter()
        .map(|x| {
            x.as_u64()
                .map(|n| n as usize)
                .ok_or_else(|| ref_err(field, format!("{field} 元素必须是整数")))
        })
        .collect()
}

fn parse_str_vec(v: &Value, field: &str) -> Result<Vec<String>, Error> {
    let arr = v
        .as_array()
        .ok_or_else(|| ref_err(field, format!("{field} 必须是字符串数组")))?;
    arr.iter()
        .map(|x| {
            x.as_str()
                .map(str::to_owned)
                .ok_or_else(|| ref_err(field, format!("{field} 元素必须是字符串")))
        })
        .collect()
}

fn parse_2d_f64(v: &Value, field: &str) -> Result<(Vec<f64>, usize, usize), Error> {
    let rows = v
        .as_array()
        .ok_or_else(|| ref_err(field, format!("{field} 必须是二维数组")))?;
    if rows.is_empty() {
        return Err(ref_err(field, format!("{field} 不能为空")));
    }
    let cols = rows[0]
        .as_array()
        .ok_or_else(|| ref_err(field, format!("{field} 行必须是数组")))?
        .len();
    let mut flat = Vec::with_capacity(rows.len() * cols);
    for row in rows {
        let r = row
            .as_array()
            .ok_or_else(|| ref_err(field, format!("{field} 行必须是数组")))?;
        if r.len() != cols {
            return Err(ref_err(field, format!("{field} 行宽不一致")));
        }
        for cell in r {
            flat.push(
                cell.as_f64()
                    .ok_or_else(|| ref_err(field, format!("{field} 元素必须是数字")))?,
            );
        }
    }
    Ok((flat, rows.len(), cols))
}

fn handle_linear(
    inputs: &Value,
    export_dir: Option<&Path>,
    ctx: &RunContext,
) -> Result<Value, Error> {
    let raw = parse_f64_vec(&inputs["values"], "values")?;
    let history = inputs["history"]
        .as_u64()
        .ok_or_else(|| ref_err("history", "缺少 history"))? as usize;
    let horizon = inputs["parameters"]["pred_len"]
        .as_u64()
        .ok_or_else(|| ref_err("pred_len", "缺少 pred_len"))? as usize;
    let fit_intercept = inputs["parameters"]["ml_params"]["fit_intercept"]
        .as_bool()
        .ok_or_else(|| ref_err("fit_intercept", "缺少 fit_intercept"))?;
    let split = parse_usize_vec(&inputs["split"], "split")?;
    let batch_size = inputs["batch_size"]
        .as_u64()
        .ok_or_else(|| ref_err("batch_size", "缺少 batch_size"))? as usize;
    let columns = parse_str_vec(&inputs["features"], "features")?;
    let targets = parse_str_vec(&inputs["targets"], "targets")?;
    let seeds = parse_usize_vec(&inputs["seeds"], "seeds")?;

    let train: Vec<usize> = (history..(split[1] + 1 - horizon)).collect();
    let val: Vec<usize> = (split[1]..(split[2] + 1 - horizon)).collect();
    let test: Vec<usize> = (split[2]..(split[3] + 1 - horizon)).collect();

    let batch_rows = &train[..batch_size];
    let batch_std = Standardize1D::fit(
        &raw,
        [0, batch_rows[batch_rows.len() - 1] + horizon],
        LINEAR_ID,
        ctx,
    )?;
    let (bx, x_cols, by, y_cols) = build_windows(
        &raw,
        batch_rows,
        history,
        horizon,
        batch_std.mean,
        batch_std.scale,
    )?;
    let (bvx, _, _, _) = build_windows(
        &raw,
        &val,
        history,
        horizon,
        batch_std.mean,
        batch_std.scale,
    )?;
    let batch_model = LinearRegression::fit(
        Matrix::new(&bx, x_cols, LINEAR_ID, ctx)?,
        Matrix::new(&by, y_cols, LINEAR_ID, ctx)?,
        fit_intercept,
        ctx,
    )?;
    let batch_pred = restore_values(
        &batch_model.predict(Matrix::new(&bvx, x_cols, LINEAR_ID, ctx)?, ctx)?,
        horizon,
        batch_std.mean,
        batch_std.scale,
    );

    let std = Standardize1D::fit(&raw, [0, train[train.len() - 1] + horizon], LINEAR_ID, ctx)?;
    let (x, _, y, _) = build_windows(&raw, &train, history, horizon, std.mean, std.scale)?;
    let (vx, _, vy, _) = build_windows(&raw, &val, history, horizon, std.mean, std.scale)?;
    let (tx, _, ty, _) = build_windows(&raw, &test, history, horizon, std.mean, std.scale)?;
    let val_target = restore_values(&vy, horizon, std.mean, std.scale);
    let test_target = restore_values(&ty, horizon, std.mean, std.scale);

    let x_mat = Matrix::new(&x, x_cols, LINEAR_ID, ctx)?;
    let y_mat = Matrix::new(&y, y_cols, LINEAR_ID, ctx)?;
    let vx_mat = Matrix::new(&vx, x_cols, LINEAR_ID, ctx)?;
    let tx_mat = Matrix::new(&tx, x_cols, LINEAR_ID, ctx)?;
    let model = LinearRegression::fit(x_mat, y_mat, fit_intercept, ctx)?;
    let val_pred = restore_values(&model.predict(vx_mat, ctx)?, horizon, std.mean, std.scale);
    let test_pred = restore_values(&model.predict(tx_mat, ctx)?, horizon, std.mean, std.scale);
    let val_metric = metrics_out(&val_target, &val_pred)?;
    let seed_metrics: Vec<MetricOut> = seeds
        .iter()
        .map(|_| MetricOut {
            mae: val_metric.mae,
            rmse: val_metric.rmse,
        })
        .collect();

    let structure = LinearStructure {
        seq_len: history,
        pred_len: horizon,
        target_columns: targets,
        fit_intercept,
    };
    let wrapped = LinearRegressionModel {
        columns: columns.clone(),
        structure: structure.clone(),
        standardize: std.clone(),
        model,
    };
    let temp = tempfile::tempdir().map_err(|e| ref_err("package", e.to_string()))?;
    let pkg_dir = export_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| temp.path().join("linear-pkg"));
    wrapped.save(&pkg_dir, "regression-linear-ref")?;
    let loaded = LinearRegressionModel::load(&pkg_dir, columns, &structure, ctx)?;
    let reloaded_pred = restore_values(
        &loaded.model.predict(tx_mat, ctx)?,
        horizon,
        loaded.standardize.mean,
        loaded.standardize.scale,
    );

    Ok(json!({
        "design": to_rows(&x, x_cols),
        "labels": to_rows(&y, y_cols),
        "mean": std.mean,
        "scale": std.scale,
        "coefficients": loaded.model.coefficients(),
        "intercept": loaded.model.intercept(),
        "rank": loaded.model.rank(),
        "singular": loaded.model.singular(),
        "batch_validation_prediction": to_rows(&batch_pred, y_cols),
        "seed_validation_metrics": seed_metrics,
        "validation_metrics": val_metric,
        "validation_prediction": to_rows(&val_pred, y_cols),
        "test_prediction": to_rows(&test_pred, y_cols),
        "test_metrics": metrics_out(&test_target, &test_pred)?,
        "reloaded_prediction": to_rows(&reloaded_pred, y_cols),
    }))
}

fn handle_regularized(
    id: &'static str,
    branch: &str,
    inputs: &Value,
    export_dir: Option<&Path>,
    ctx: &RunContext,
) -> Result<Value, Error> {
    let ml = &inputs["parameters"]["ml_params"];
    let alphas = parse_f64_vec(&ml["alphas"], "alphas")?;
    let l1_ratios = match ml.get("l1_ratio") {
        Some(v) if v.is_array() => parse_f64_vec(v, "l1_ratio")?,
        Some(v) => vec![
            v.as_f64()
                .ok_or_else(|| ref_err("l1_ratio", "l1_ratio 无效"))?,
        ],
        None => vec![1.0],
    };
    let fit_intercept = ml["fit_intercept"]
        .as_bool()
        .ok_or_else(|| ref_err("fit_intercept", "缺少 fit_intercept"))?;
    let max_iter = ml["max_iter"]
        .as_u64()
        .ok_or_else(|| ref_err("max_iter", "缺少 max_iter"))? as usize;
    let tol = ml["tol"]
        .as_f64()
        .ok_or_else(|| ref_err("tol", "缺少 tol"))?;
    let cv = parse_cv(ml)?;
    let cfg = RegularizedConfig {
        alphas,
        l1_ratios,
        fit_intercept,
        max_iter,
        tol,
        cv,
    };

    if branch == "multi_target" {
        let (x, _, x_cols) = parse_2d_f64(&inputs["design"], "design")?;
        let (y, _, y_cols) = parse_2d_f64(&inputs["labels"], "labels")?;
        let err = RegularizedModel::fit(
            Matrix::new(&x, x_cols, id, ctx)?,
            Matrix::new(&y, y_cols, id, ctx)?,
            &cfg,
            id,
            ctx,
        )
        .unwrap_err();
        if err.reason.contains("multi-task") || err.reason.contains("1d array") {
            return Ok(json!({ "error": "ValueError" }));
        }
        return Err(err);
    }

    let raw = parse_f64_vec(&inputs["values"], "values")?;
    let history = inputs["history"]
        .as_u64()
        .ok_or_else(|| ref_err("history", "缺少 history"))? as usize;
    let horizon = inputs["parameters"]["pred_len"]
        .as_u64()
        .ok_or_else(|| ref_err("pred_len", "缺少 pred_len"))? as usize;
    let split = parse_usize_vec(&inputs["split"], "split")?;
    let batch_size = inputs["batch_size"]
        .as_u64()
        .ok_or_else(|| ref_err("batch_size", "缺少 batch_size"))? as usize;
    let columns = parse_str_vec(&inputs["features"], "features")?;
    let targets = parse_str_vec(&inputs["targets"], "targets")?;
    let seeds = parse_usize_vec(&inputs["seeds"], "seeds")?;

    let train: Vec<usize> = (history..(split[1] + 1 - horizon)).collect();
    let val: Vec<usize> = (split[1]..(split[2] + 1 - horizon)).collect();
    let test: Vec<usize> = (split[2]..(split[3] + 1 - horizon)).collect();

    let (bx, x_cols, by, y_cols) =
        build_windows(&raw, &train[..batch_size], history, horizon, 0.0, 1.0)?;
    let (bvx, _, _, _) = build_windows(&raw, &val, history, horizon, 0.0, 1.0)?;
    let batch_model = RegularizedModel::fit(
        Matrix::new(&bx, x_cols, id, ctx)?,
        Matrix::new(&by, y_cols, id, ctx)?,
        &cfg,
        id,
        ctx,
    )?;
    let batch_pred = batch_model.predict(Matrix::new(&bvx, x_cols, id, ctx)?, ctx)?;

    let (x, _, y, _) = build_windows(&raw, &train, history, horizon, 0.0, 1.0)?;
    let (vx, _, vy, _) = build_windows(&raw, &val, history, horizon, 0.0, 1.0)?;
    let (tx, _, ty, _) = build_windows(&raw, &test, history, horizon, 0.0, 1.0)?;
    let x_mat = Matrix::new(&x, x_cols, id, ctx)?;
    let y_mat = Matrix::new(&y, y_cols, id, ctx)?;
    let vx_mat = Matrix::new(&vx, x_cols, id, ctx)?;
    let tx_mat = Matrix::new(&tx, x_cols, id, ctx)?;
    let model = RegularizedModel::fit(x_mat, y_mat, &cfg, id, ctx)?;
    let val_pred = model.predict(vx_mat, ctx)?;
    let test_pred = model.predict(tx_mat, ctx)?;
    let val_metric = metrics_out(&vy, &val_pred)?;
    let seed_metrics: Vec<MetricOut> = seeds
        .iter()
        .map(|_| MetricOut {
            mae: val_metric.mae,
            rmse: val_metric.rmse,
        })
        .collect();

    let folds: Vec<FoldOut> = model
        .folds()
        .iter()
        .map(|f| FoldOut {
            train: f.train.clone(),
            validation: f.validation.clone(),
        })
        .collect();
    let alphas = model.alphas().to_vec();
    let ratios = model.ratios().to_vec();
    let coef_path = model.coefficient_path().to_vec();
    let mse_path = model.mse_path().to_vec();
    let active = model.active().to_vec();

    let structure = RegularizedStructure {
        seq_len: history,
        pred_len: horizon,
        target_columns: targets,
        fit_intercept,
        alpha: model.alpha(),
        l1_ratio: model.l1_ratio(),
    };
    let wrapped = RegularizedRegressionModel {
        id,
        columns: columns.clone(),
        structure: structure.clone(),
        model,
    };
    let temp = tempfile::tempdir().map_err(|e| ref_err("package", e.to_string()))?;
    let pkg_dir = export_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| temp.path().join("reg-pkg"));
    wrapped.save(&pkg_dir, "regression-cv-ref")?;
    let loaded = RegularizedRegressionModel::load(&pkg_dir, id, columns, &structure, ctx)?;
    let reloaded_pred = loaded.model.predict(tx_mat, ctx)?;

    Ok(json!({
        "design": to_rows(&x, x_cols),
        "labels": y,
        "folds": folds,
        "ratios": ratios,
        "alphas": alphas,
        "alpha": loaded.model.alpha(),
        "l1_ratio": loaded.model.l1_ratio(),
        "coefficients": loaded.model.coefficients(),
        "intercept": loaded.model.intercept(),
        "coefficient_path": coef_path,
        "mse_path": mse_path,
        "active": active,
        "batch_validation_prediction": batch_pred,
        "seed_validation_metrics": seed_metrics,
        "validation_metrics": val_metric,
        "validation_prediction": val_pred,
        "test_prediction": test_pred,
        "test_metrics": metrics_out(&ty, &test_pred)?,
        "reloaded_prediction": reloaded_pred,
    }))
}

fn handle_knn(
    branch: &str,
    inputs: &Value,
    export_dir: Option<&Path>,
    ctx: &RunContext,
) -> Result<Value, Error> {
    let ml = &inputs["parameters"]["ml_params"];
    let n_neighbors = ml["n_neighbors"]
        .as_u64()
        .ok_or_else(|| ref_err("n_neighbors", "缺少 n_neighbors"))? as usize;
    let weights_kind = match ml["weights"]
        .as_str()
        .ok_or_else(|| ref_err("weights", "缺少 weights"))?
    {
        "distance" => WeightsKind::Distance,
        "uniform" => WeightsKind::Uniform,
        other => return Err(ref_err("weights", format!("不支持的 KNN weights: {other}"))),
    };
    let weights: NeighborWeights = weights_kind.into();

    if branch == "ties" {
        let windows = inputs["windows"]
            .as_array()
            .ok_or_else(|| ref_err("windows", "缺少 windows"))?;
        let seq_len = windows[0]
            .as_array()
            .ok_or_else(|| ref_err("windows", "windows 格式无效"))?
            .len();
        let mut x = Vec::new();
        for win in windows {
            for step in win
                .as_array()
                .ok_or_else(|| ref_err("windows", "win 无效"))?
            {
                for cell in step
                    .as_array()
                    .ok_or_else(|| ref_err("windows", "step 无效"))?
                {
                    x.push(
                        cell.as_f64()
                            .ok_or_else(|| ref_err("windows", "windows 元素非数字"))?,
                    );
                }
            }
        }
        let x_cols = x.len() / windows.len();
        let (y, _, y_cols) = parse_2d_f64(&inputs["targets"], "targets")?;
        let (q, _, q_cols) = parse_2d_f64(&inputs["queries"], "queries")?;
        let model = KNeighbors::fit(
            Matrix::new(&x, x_cols, KNEIGHBORS_ID, ctx)?,
            Matrix::new(&y, y_cols, KNEIGHBORS_ID, ctx)?,
            n_neighbors,
            weights,
            ctx,
        )?;
        let q_mat = Matrix::new(&q, q_cols, KNEIGHBORS_ID, ctx)?;
        let pred = model.predict(q_mat, ctx)?;
        let columns: Vec<String> = (0..x_cols / seq_len).map(|i| format!("c{i}")).collect();
        let targets: Vec<String> = (0..y_cols).map(|i| format!("y{i}")).collect();
        let structure = KNeighborsStructure {
            seq_len,
            pred_len: 1,
            target_columns: targets,
            n_neighbors,
            weights: weights_kind,
            p: 2,
            standardized: false,
        };
        let wrapped = KNeighborsModel {
            columns: columns.clone(),
            structure: structure.clone(),
            standardize: None,
            model,
        };
        let temp = tempfile::tempdir().map_err(|e| ref_err("package", e.to_string()))?;
        let pkg_dir = export_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(|| temp.path().join("knn-ties-pkg"));
        wrapped.save(&pkg_dir, "regression-knn-ties-ref")?;
        let loaded = KNeighborsModel::load(&pkg_dir, columns, &structure, ctx)?;
        let (distances, indices) = loaded.model.kneighbors(q_mat, ctx)?;
        let reloaded_pred = loaded.model.predict(q_mat, ctx)?;
        return Ok(json!({
            "distances": distances,
            "indices": indices,
            "prediction": to_rows(&pred, y_cols),
            "reloaded_prediction": to_rows(&reloaded_pred, y_cols),
        }));
    }

    let raw = parse_f64_vec(&inputs["values"], "values")?;
    let history = inputs["history"]
        .as_u64()
        .ok_or_else(|| ref_err("history", "缺少 history"))? as usize;
    let horizon = inputs["parameters"]["pred_len"]
        .as_u64()
        .ok_or_else(|| ref_err("pred_len", "缺少 pred_len"))? as usize;
    let split = parse_usize_vec(&inputs["split"], "split")?;
    let batch_size = inputs["batch_size"]
        .as_u64()
        .ok_or_else(|| ref_err("batch_size", "缺少 batch_size"))? as usize;
    let columns = parse_str_vec(&inputs["features"], "features")?;
    let targets = parse_str_vec(&inputs["targets"], "targets")?;
    let seeds = parse_usize_vec(&inputs["seeds"], "seeds")?;

    let train: Vec<usize> = (history..(split[1] + 1 - horizon)).collect();
    let val: Vec<usize> = (split[1]..(split[2] + 1 - horizon)).collect();
    let test: Vec<usize> = (split[2]..(split[3] + 1 - horizon)).collect();

    let batch_rows = &train[..batch_size];
    let batch_std = Standardize1D::fit(
        &raw,
        [0, batch_rows[batch_rows.len() - 1] + horizon],
        KNEIGHBORS_ID,
        ctx,
    )?;
    let (bx, x_cols, by, y_cols) = build_windows(
        &raw,
        batch_rows,
        history,
        horizon,
        batch_std.mean,
        batch_std.scale,
    )?;
    let (bvx, _, _, _) = build_windows(
        &raw,
        &val,
        history,
        horizon,
        batch_std.mean,
        batch_std.scale,
    )?;
    let batch_model = KNeighbors::fit(
        Matrix::new(&bx, x_cols, KNEIGHBORS_ID, ctx)?,
        Matrix::new(&by, y_cols, KNEIGHBORS_ID, ctx)?,
        n_neighbors,
        weights,
        ctx,
    )?;
    let batch_pred = restore_values(
        &batch_model.predict(Matrix::new(&bvx, x_cols, KNEIGHBORS_ID, ctx)?, ctx)?,
        horizon,
        batch_std.mean,
        batch_std.scale,
    );

    let std = Standardize1D::fit(
        &raw,
        [0, train[train.len() - 1] + horizon],
        KNEIGHBORS_ID,
        ctx,
    )?;
    let (x, _, y, _) = build_windows(&raw, &train, history, horizon, std.mean, std.scale)?;
    let (vx, _, vy, _) = build_windows(&raw, &val, history, horizon, std.mean, std.scale)?;
    let (tx, _, ty, _) = build_windows(&raw, &test, history, horizon, std.mean, std.scale)?;
    let val_target = restore_values(&vy, horizon, std.mean, std.scale);
    let test_target = restore_values(&ty, horizon, std.mean, std.scale);

    let vx_mat = Matrix::new(&vx, x_cols, KNEIGHBORS_ID, ctx)?;
    let tx_mat = Matrix::new(&tx, x_cols, KNEIGHBORS_ID, ctx)?;
    let model = KNeighbors::fit(
        Matrix::new(&x, x_cols, KNEIGHBORS_ID, ctx)?,
        Matrix::new(&y, y_cols, KNEIGHBORS_ID, ctx)?,
        n_neighbors,
        weights,
        ctx,
    )?;
    let val_pred = restore_values(&model.predict(vx_mat, ctx)?, horizon, std.mean, std.scale);
    let test_pred = restore_values(&model.predict(tx_mat, ctx)?, horizon, std.mean, std.scale);
    let val_metric = metrics_out(&val_target, &val_pred)?;
    let seed_metrics: Vec<MetricOut> = seeds
        .iter()
        .map(|_| MetricOut {
            mae: val_metric.mae,
            rmse: val_metric.rmse,
        })
        .collect();

    let structure = KNeighborsStructure {
        seq_len: history,
        pred_len: horizon,
        target_columns: targets,
        n_neighbors,
        weights: weights_kind,
        p: 2,
        standardized: true,
    };
    let wrapped = KNeighborsModel {
        columns: columns.clone(),
        structure: structure.clone(),
        standardize: Some(std.clone()),
        model,
    };
    let temp = tempfile::tempdir().map_err(|e| ref_err("package", e.to_string()))?;
    let pkg_dir = export_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| temp.path().join("knn-pkg"));
    wrapped.save(&pkg_dir, "regression-knn-ref")?;
    let loaded = KNeighborsModel::load(&pkg_dir, columns, &structure, ctx)?;
    let (distances, indices) = loaded.model.kneighbors(tx_mat, ctx)?;
    let loaded_std = loaded.standardize.as_ref().expect("已启用标准化");
    let reloaded_pred = restore_values(
        &loaded.model.predict(tx_mat, ctx)?,
        horizon,
        loaded_std.mean,
        loaded_std.scale,
    );

    Ok(json!({
        "design": to_rows(&x, x_cols),
        "labels": to_rows(&y, y_cols),
        "mean": std.mean,
        "scale": std.scale,
        "distances": distances,
        "indices": indices,
        "batch_validation_prediction": to_rows(&batch_pred, y_cols),
        "seed_validation_metrics": seed_metrics,
        "validation_metrics": val_metric,
        "validation_prediction": to_rows(&val_pred, y_cols),
        "test_prediction": to_rows(&test_pred, y_cols),
        "test_metrics": metrics_out(&test_target, &test_pred)?,
        "reloaded_prediction": to_rows(&reloaded_pred, y_cols),
    }))
}

fn handle_svr(
    branch: &str,
    inputs: &Value,
    export_dir: Option<&Path>,
    ctx: &RunContext,
) -> Result<Value, Error> {
    let ml = &inputs["parameters"]["ml_params"];
    let c = ml["C"].as_f64().ok_or_else(|| ref_err("C", "缺少 C"))?;
    let epsilon = ml["epsilon"]
        .as_f64()
        .ok_or_else(|| ref_err("epsilon", "缺少 epsilon"))?;
    let tol = ml["tol"]
        .as_f64()
        .ok_or_else(|| ref_err("tol", "缺少 tol"))?;
    let gamma = match ml.get("gamma") {
        Some(Value::String(s)) if s == "scale" => Gamma::Scale,
        Some(v) => Gamma::Value(v.as_f64().ok_or_else(|| ref_err("gamma", "gamma 无效"))?),
        None => Gamma::Scale,
    };
    let cfg = SvrConfig {
        gamma,
        c,
        epsilon,
        tol,
        max_iter: 200_000,
    };

    if branch == "multi_target" {
        let (x, _, x_cols) = parse_2d_f64(&inputs["design"], "design")?;
        let (y, _, y_cols) = parse_2d_f64(&inputs["labels"], "labels")?;
        let err = Svr::fit(
            Matrix::new(&x, x_cols, SVR_ID, ctx)?,
            Matrix::new(&y, y_cols, SVR_ID, ctx)?,
            cfg,
            ctx,
        )
        .unwrap_err();
        if err.reason.contains("multi-task") || err.reason.contains("1d array") {
            return Ok(json!({ "error": "ValueError" }));
        }
        return Err(err);
    }

    let raw = parse_f64_vec(&inputs["values"], "values")?;
    let history = inputs["history"]
        .as_u64()
        .ok_or_else(|| ref_err("history", "缺少 history"))? as usize;
    let horizon = inputs["parameters"]["pred_len"]
        .as_u64()
        .ok_or_else(|| ref_err("pred_len", "缺少 pred_len"))? as usize;
    let split = parse_usize_vec(&inputs["split"], "split")?;
    let batch_size = inputs["batch_size"]
        .as_u64()
        .ok_or_else(|| ref_err("batch_size", "缺少 batch_size"))? as usize;
    let columns = parse_str_vec(&inputs["features"], "features")?;
    let targets = parse_str_vec(&inputs["targets"], "targets")?;
    let seeds = parse_usize_vec(&inputs["seeds"], "seeds")?;

    let train: Vec<usize> = (history..(split[1] + 1 - horizon)).collect();
    let val: Vec<usize> = (split[1]..(split[2] + 1 - horizon)).collect();
    let test: Vec<usize> = (split[2]..(split[3] + 1 - horizon)).collect();

    let batch_rows = &train[..batch_size];
    let batch_std = Standardize1D::fit(
        &raw,
        [0, batch_rows[batch_rows.len() - 1] + horizon],
        SVR_ID,
        ctx,
    )?;
    let (bx, x_cols, by, y_cols) = build_windows(
        &raw,
        batch_rows,
        history,
        horizon,
        batch_std.mean,
        batch_std.scale,
    )?;
    let (bvx, _, _, _) = build_windows(
        &raw,
        &val,
        history,
        horizon,
        batch_std.mean,
        batch_std.scale,
    )?;
    let batch_model = Svr::fit(
        Matrix::new(&bx, x_cols, SVR_ID, ctx)?,
        Matrix::new(&by, y_cols, SVR_ID, ctx)?,
        cfg,
        ctx,
    )?;
    let batch_pred = restore_values(
        &batch_model.predict(Matrix::new(&bvx, x_cols, SVR_ID, ctx)?, ctx)?,
        horizon,
        batch_std.mean,
        batch_std.scale,
    );

    let std = Standardize1D::fit(&raw, [0, train[train.len() - 1] + horizon], SVR_ID, ctx)?;
    let (x, _, y, _) = build_windows(&raw, &train, history, horizon, std.mean, std.scale)?;
    let (vx, _, vy, _) = build_windows(&raw, &val, history, horizon, std.mean, std.scale)?;
    let (tx, _, ty, _) = build_windows(&raw, &test, history, horizon, std.mean, std.scale)?;
    let val_target = restore_values(&vy, horizon, std.mean, std.scale);
    let test_target = restore_values(&ty, horizon, std.mean, std.scale);

    let x_mat = Matrix::new(&x, x_cols, SVR_ID, ctx)?;
    let y_mat = Matrix::new(&y, y_cols, SVR_ID, ctx)?;
    let vx_mat = Matrix::new(&vx, x_cols, SVR_ID, ctx)?;
    let tx_mat = Matrix::new(&tx, x_cols, SVR_ID, ctx)?;
    let model = Svr::fit(x_mat, y_mat, cfg, ctx)?;
    let val_pred = restore_values(&model.predict(vx_mat, ctx)?, horizon, std.mean, std.scale);
    let test_pred = restore_values(&model.predict(tx_mat, ctx)?, horizon, std.mean, std.scale);
    let val_metric = metrics_out(&val_target, &val_pred)?;
    let seed_metrics: Vec<MetricOut> = seeds
        .iter()
        .map(|_| MetricOut {
            mae: val_metric.mae,
            rmse: val_metric.rmse,
        })
        .collect();

    let structure = SvrStructure {
        seq_len: history,
        pred_len: horizon,
        target_columns: targets,
        c,
        epsilon,
        gamma: model.gamma(),
    };
    let wrapped = SvrModel {
        columns: columns.clone(),
        structure: structure.clone(),
        standardize: std.clone(),
        model,
    };
    let temp = tempfile::tempdir().map_err(|e| ref_err("package", e.to_string()))?;
    let pkg_dir = export_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| temp.path().join("svr-pkg"));
    wrapped.save(&pkg_dir, "regression-svr-ref")?;
    let loaded = SvrModel::load(&pkg_dir, columns, &structure, ctx)?;
    let epsilon_loss = loaded.model.epsilon_loss(x_mat, y_mat, ctx)?;
    let reloaded_pred = restore_values(
        &loaded.model.predict(tx_mat, ctx)?,
        horizon,
        loaded.standardize.mean,
        loaded.standardize.scale,
    );

    Ok(json!({
        "design": to_rows(&x, x_cols),
        "labels": y,
        "mean": std.mean,
        "scale": std.scale,
        "gamma": loaded.model.gamma(),
        "support": loaded.model.support(),
        "support_vectors": loaded.model.support_vectors(),
        "dual_coefficients": [loaded.model.dual_coefficients()],
        "intercept": [loaded.model.intercept()],
        "epsilon_loss": epsilon_loss,
        "batch_validation_prediction": batch_pred,
        "seed_validation_metrics": seed_metrics,
        "validation_metrics": val_metric,
        "validation_prediction": val_pred,
        "test_prediction": test_pred,
        "test_metrics": metrics_out(&test_target, &test_pred)?,
        "reloaded_prediction": reloaded_pred,
    }))
}

fn handle_pls(inputs: &Value, export_dir: Option<&Path>, ctx: &RunContext) -> Result<Value, Error> {
    let raw = parse_f64_vec(&inputs["values"], "values")?;
    let history = inputs["history"]
        .as_u64()
        .ok_or_else(|| ref_err("history", "缺少 history"))? as usize;
    let window = inputs["window"]
        .as_u64()
        .ok_or_else(|| ref_err("window", "缺少 window"))? as usize;
    let lags = parse_usize_vec(&inputs["channel_lags"], "channel_lags")?;
    let split = parse_usize_vec(&inputs["split"], "split")?;
    let components = parse_usize_vec(&inputs["components"], "components")?;
    let batch_size = inputs["batch_size"]
        .as_u64()
        .ok_or_else(|| ref_err("batch_size", "缺少 batch_size"))? as usize;
    let scale = inputs["scale"]
        .as_bool()
        .ok_or_else(|| ref_err("scale", "缺少 scale"))?;
    let max_iter = inputs["max_iter"]
        .as_u64()
        .ok_or_else(|| ref_err("max_iter", "缺少 max_iter"))? as usize;
    let tol = inputs["tol"]
        .as_f64()
        .ok_or_else(|| ref_err("tol", "缺少 tol"))?;
    let seeds = parse_usize_vec(&inputs["seeds"], "seeds")?;

    let summ = summarize_control_windows(&raw, history, window, &lags, ctx)?;
    let cols = summ.columns.len();
    let missing_rows = inputs["missing"]
        .as_array()
        .ok_or_else(|| ref_err("missing", "缺少 missing"))?;
    if missing_rows.len() != summ.rows {
        return Err(ref_err("missing", "missing 行数与摘要不匹配"));
    }
    let mut features = summ.summary.clone();
    for (r, row) in missing_rows.iter().enumerate() {
        let cells = row
            .as_array()
            .ok_or_else(|| ref_err("missing", "missing 行必须是布尔数组"))?;
        if cells.len() != cols {
            return Err(ref_err("missing", "missing 列数与摘要不匹配"));
        }
        for (c, cell) in cells.iter().enumerate() {
            if cell
                .as_bool()
                .ok_or_else(|| ref_err("missing", "missing 元素必须是布尔"))?
            {
                features[r * cols + c] = f32::NAN;
            }
        }
    }

    let collect = |pred: &dyn Fn(usize, usize) -> bool| -> (Vec<f32>, Vec<f64>, usize) {
        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut count = 0usize;
        for r in 0..summ.rows {
            let start = history + r;
            if pred(r, start) {
                x.extend_from_slice(&features[r * cols..(r + 1) * cols]);
                y.push(raw[start]);
                count += 1;
            }
        }
        (x, y, count)
    };

    let (b_tr_x, b_tr_y, b_tr_n) = collect(&|r, start| r < batch_size && start < split[1]);
    let (val_x, val_y, val_n) = collect(&|_, start| start >= split[1] && start < split[2]);
    let (tr_x, tr_y, tr_n) = collect(&|_, start| start < split[1]);
    let (te_x, te_y, te_n) = collect(&|_, start| start >= split[2]);

    let batch_sel = select_pls_grid(
        &b_tr_x,
        &b_tr_y,
        b_tr_n,
        &val_x,
        &val_y,
        val_n,
        cols,
        &components,
        scale,
        max_iter,
        tol,
        ctx,
    )?;
    let chosen = select_pls_grid(
        &tr_x,
        &tr_y,
        tr_n,
        &val_x,
        &val_y,
        val_n,
        cols,
        &components,
        scale,
        max_iter,
        tol,
        ctx,
    )?;

    let val_metric = metrics_out(&val_y, &chosen.validation_prediction)?;
    let seed_metrics: Vec<MetricOut> = seeds
        .iter()
        .map(|_| MetricOut {
            mae: val_metric.mae,
            rmse: val_metric.rmse,
        })
        .collect();

    let structure = PlsStructure {
        history,
        window,
        channel_lags: lags,
        components: chosen.model.components(),
        scale,
    };
    let wrapped = PlsPipelineModel {
        columns: summ.columns.clone(),
        structure: structure.clone(),
        imputer: chosen.imputer,
        model: chosen.model,
    };
    let te_imp = wrapped.imputer.transform(&te_x, te_n, cols, ctx)?;
    let test_pred = wrapped.model.predict_f32_centered(&te_imp, te_n, ctx)?;

    // 仅作为当次拟合管道的转换核验，不代表历史归档权重。
    let temp = tempfile::tempdir().map_err(|e| ref_err("package", e.to_string()))?;
    let pkg_dir = export_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| temp.path().join("pls-pkg"));
    wrapped.save(&pkg_dir, "regression-pls-pipeline-ref")?;
    let loaded = PlsPipelineModel::load(&pkg_dir, summ.columns.clone(), &structure, ctx)?;
    let loaded_te_imp = loaded.imputer.transform(&te_x, te_n, cols, ctx)?;
    let reloaded_pred = loaded
        .model
        .predict_f32_centered(&loaded_te_imp, te_n, ctx)?;

    Ok(json!({
        "summary": to_rows_f32(&summ.summary, cols),
        "columns": summ.columns,
        "medians": loaded.imputer.medians(),
        "x_mean": loaded.model.x_mean(),
        "x_std": loaded.model.x_std(),
        "y_mean": loaded.model.y_mean(),
        "y_std": loaded.model.y_std(),
        "components": loaded.model.components(),
        "coefficients": loaded.model.coefficients(),
        "intercept": loaded.model.intercept(),
        "candidates": chosen.candidates,
        "candidate_validation_prediction": chosen.candidate_validation_prediction,
        "candidate_rmse": chosen.candidate_rmse,
        "batch_validation_prediction": batch_sel.validation_prediction,
        "seed_validation_metrics": seed_metrics,
        "validation_metrics": val_metric,
        "validation_prediction": chosen.validation_prediction,
        "test_prediction": test_pred,
        "test_metrics": metrics_out(&te_y, &test_pred)?,
        "reloaded_prediction": reloaded_pred,
        "portable_prediction": reloaded_pred,
    }))
}

pub fn predict_from_package_json(
    raw: &str,
    pkg_dir: &Path,
    ctx: &RunContext,
) -> Result<Value, Error> {
    ctx.check()?;
    let req: Value = serde_json::from_str(raw).map_err(json_err)?;
    let id = req["id"].as_str().ok_or_else(|| ref_err("id", "缺少 id"))?;
    let columns = parse_str_vec(&req["columns"], "columns")?;
    match id {
        LINEAR_ID => {
            let structure: LinearStructure =
                serde_json::from_value(req["structure"].clone()).map_err(json_err)?;
            let model = LinearRegressionModel::load(pkg_dir, columns, &structure, ctx)?;
            let (x, _, x_cols) = parse_2d_f64(&req["design"], "design")?;
            let raw_pred = model
                .model
                .predict(Matrix::new(&x, x_cols, LINEAR_ID, ctx)?, ctx)?;
            let pred = restore_values(
                &raw_pred,
                structure.pred_len,
                model.standardize.mean,
                model.standardize.scale,
            );
            Ok(
                json!({ "prediction": to_rows(&pred, structure.pred_len * structure.target_columns.len()) }),
            )
        }
        LASSO_ID | ELASTIC_NET_ID => {
            let canon = if id == LASSO_ID {
                LASSO_ID
            } else {
                ELASTIC_NET_ID
            };
            let structure: RegularizedStructure =
                serde_json::from_value(req["structure"].clone()).map_err(json_err)?;
            let model = RegularizedRegressionModel::load(pkg_dir, canon, columns, &structure, ctx)?;
            let (x, _, x_cols) = parse_2d_f64(&req["design"], "design")?;
            let pred = model
                .model
                .predict(Matrix::new(&x, x_cols, canon, ctx)?, ctx)?;
            Ok(json!({ "prediction": pred }))
        }
        KNEIGHBORS_ID => {
            let structure: KNeighborsStructure =
                serde_json::from_value(req["structure"].clone()).map_err(json_err)?;
            let model = KNeighborsModel::load(pkg_dir, columns, &structure, ctx)?;
            let (x, _, x_cols) = parse_2d_f64(&req["design"], "design")?;
            let raw_pred = model
                .model
                .predict(Matrix::new(&x, x_cols, KNEIGHBORS_ID, ctx)?, ctx)?;
            let pred = match &model.standardize {
                Some(std) => restore_values(&raw_pred, structure.pred_len, std.mean, std.scale),
                None => raw_pred,
            };
            Ok(json!({ "prediction": to_rows(&pred, model.model.outputs()) }))
        }
        SVR_ID => {
            let structure: SvrStructure =
                serde_json::from_value(req["structure"].clone()).map_err(json_err)?;
            let model = SvrModel::load(pkg_dir, columns, &structure, ctx)?;
            let (x, _, x_cols) = parse_2d_f64(&req["design"], "design")?;
            let raw_pred = model
                .model
                .predict(Matrix::new(&x, x_cols, SVR_ID, ctx)?, ctx)?;
            let pred = restore_values(
                &raw_pred,
                structure.pred_len,
                model.standardize.mean,
                model.standardize.scale,
            );
            Ok(json!({ "prediction": pred }))
        }
        PLS_ID => {
            let structure: PlsStructure =
                serde_json::from_value(req["structure"].clone()).map_err(json_err)?;
            let model = PlsPipelineModel::load(pkg_dir, columns, &structure, ctx)?;
            let (x_f64, rows, cols) = parse_2d_f64(&req["features"], "features")?;
            let x_f32: Vec<f32> = x_f64.into_iter().map(|v| v as f32).collect();
            let imp = model.imputer.transform(&x_f32, rows, cols, ctx)?;
            let pred = model.model.predict_f32_centered(&imp, rows, ctx)?;
            Ok(json!({ "prediction": pred }))
        }
        other => Err(ref_err("id", format!("不支持的规范 ID: {other}"))),
    }
}

pub fn run_reference_with_export(
    raw: &str,
    export_dir: Option<&Path>,
    ctx: &RunContext,
) -> Result<Value, Error> {
    ctx.check()?;
    let req: Request = serde_json::from_str(raw).map_err(json_err)?;
    match (req.id.as_str(), req.branch.as_str()) {
        (LINEAR_ID, "rank_deficient") => handle_linear(&req.inputs, export_dir, ctx),
        (LASSO_ID, b @ ("default_kfold" | "expanding" | "multi_target")) => {
            handle_regularized(LASSO_ID, b, &req.inputs, export_dir, ctx)
        }
        (ELASTIC_NET_ID, b @ ("default_kfold" | "expanding" | "multi_target")) => {
            handle_regularized(ELASTIC_NET_ID, b, &req.inputs, export_dir, ctx)
        }
        (KNEIGHBORS_ID, b @ ("weighted" | "ties")) => handle_knn(b, &req.inputs, export_dir, ctx),
        (SVR_ID, b @ ("rbf" | "multi_target")) => handle_svr(b, &req.inputs, export_dir, ctx),
        (PLS_ID, "control_summary") => handle_pls(&req.inputs, export_dir, ctx),
        (id, branch) => Err(ref_err(
            "branch",
            format!("未知规范 ID 或分支：{id}/{branch}"),
        )),
    }
}

pub fn run_reference_json(raw: &str, ctx: &RunContext) -> Result<Value, Error> {
    run_reference_with_export(raw, None, ctx)
}
