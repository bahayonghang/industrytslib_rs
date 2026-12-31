#![cfg(feature = "regression")]

//! 无 Python 运行时核验 #34 的 9 份离线转换合成 joblib JSON（含 direct:external:pls 当次拟合管道）。
//! 需显式设置 `ITS_CONVERTED_DIR`（含 `joblib-conversion.json`）与 `ITS_PRIVATE_DIR`（原合成 `.joblib` 目录）。

use std::env;
use std::fs;
use std::path::Path;

use its_core::RunContext;
use its_models::regression::{
    ELASTIC_NET_ID, KNEIGHBORS_ID, KNeighbors, KNeighborsModel, KNeighborsStructure, LASSO_ID,
    LINEAR_ID, LinearRegression, LinearRegressionModel, LinearStructure, Matrix, MedianImputer,
    NeighborWeights, PLS_ID, PlsModel, PlsPipelineModel, PlsStructure, RegularizedModel,
    RegularizedRegressionModel, RegularizedStructure, SVR_ID, Standardize1D, Svr, SvrModel,
    SvrStructure, WeightsKind, build_windows, restore_values, summarize_control_windows,
};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn sha256_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn max_abs_diff_slice(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "长度不符：{} vs {}", a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn json_f64_vec(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn json_f64_mat(v: &Value) -> Vec<Vec<f64>> {
    v.as_array().unwrap().iter().map(json_f64_vec).collect()
}

fn json_str_vec(v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap().to_owned())
        .collect()
}

#[test]
#[ignore = "需受控环境提供 ITS_CONVERTED_DIR 与 ITS_PRIVATE_DIR"]
fn verify_9_converted_regression_objects_without_python() {
    let conv_dir = env::var_os("ITS_CONVERTED_DIR").expect("缺少 ITS_CONVERTED_DIR");
    let priv_dir = env::var_os("ITS_PRIVATE_DIR").expect("缺少 ITS_PRIVATE_DIR");
    let conv_root = Path::new(&conv_dir);
    let priv_root = Path::new(&priv_dir);

    let manifest: Value =
        serde_json::from_slice(&fs::read(conv_root.join("joblib-conversion.json")).unwrap())
            .unwrap();
    let ref_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/references/34.json");
    let ref_pack: Value = serde_json::from_slice(&fs::read(ref_path).unwrap()).unwrap();
    let ctx = RunContext::new(8 << 20, None);

    let files: Vec<&Value> = manifest["files"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["ticket"].as_u64() == Some(34))
        .collect();
    assert_eq!(files.len(), 9, "期望 #34 有 9 份转换对象");

    let mut worst = 0.0_f64;
    for entry in files {
        let filename = entry["file"].as_str().unwrap();
        let id = entry["id"].as_str().unwrap();
        let branch = entry["branch"].as_str().unwrap();
        let src_name = entry["source_reference"]
            .as_str()
            .unwrap()
            .strip_prefix("controlled:")
            .unwrap();
        let raw_src = fs::read(priv_root.join(src_name)).unwrap();
        assert_eq!(
            sha256_hex(&raw_src),
            entry["source_sha256"].as_str().unwrap(),
            "原 joblib 摘要不匹配：{src_name}"
        );
        let payload_bytes = fs::read(conv_root.join(filename)).unwrap();
        assert_eq!(
            sha256_hex(&payload_bytes),
            entry["payload_sha256"].as_str().unwrap(),
            "转换 JSON 摘要不匹配：{filename}"
        );
        let payload: Value = serde_json::from_slice(&payload_bytes).unwrap();
        let case = &ref_pack["items"][id][branch];
        let inputs = &case["inputs"];
        let outputs = &case["outputs"];
        let tmp = tempfile::tempdir().unwrap();
        let pkg = tmp.path().join("pkg");

        match id {
            LINEAR_ID => {
                let coef = json_f64_mat(&payload["coefficients"]);
                let intercept = json_f64_vec(&payload["intercept"]);
                let rank = payload["rank"].as_u64().unwrap() as usize;
                let singular = json_f64_vec(&payload["singular"]);
                let model =
                    LinearRegression::from_parts(coef, intercept, rank, singular, &ctx).unwrap();
                let raw = json_f64_vec(&inputs["values"]);
                let history = inputs["history"].as_u64().unwrap() as usize;
                let horizon = inputs["parameters"]["pred_len"].as_u64().unwrap() as usize;
                let split: Vec<usize> = inputs["split"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
                    .collect();
                let train: Vec<usize> = (history..(split[1] + 1 - horizon)).collect();
                let test: Vec<usize> = (split[2]..(split[3] + 1 - horizon)).collect();
                let std = Standardize1D::fit(
                    &raw,
                    [0, train[train.len() - 1] + horizon],
                    LINEAR_ID,
                    &ctx,
                )
                .unwrap();
                let (tx, x_cols, _, y_cols) =
                    build_windows(&raw, &test, history, horizon, std.mean, std.scale).unwrap();
                let structure = LinearStructure {
                    seq_len: history,
                    pred_len: horizon,
                    target_columns: json_str_vec(&inputs["targets"]),
                    fit_intercept: inputs["parameters"]["ml_params"]["fit_intercept"]
                        .as_bool()
                        .unwrap(),
                };
                let cols = json_str_vec(&inputs["features"]);
                let wrapped = LinearRegressionModel {
                    columns: cols.clone(),
                    structure: structure.clone(),
                    standardize: std,
                    model,
                };
                wrapped.save(&pkg, "legacy-linear").unwrap();
                let loaded = LinearRegressionModel::load(&pkg, cols, &structure, &ctx).unwrap();
                let pred = restore_values(
                    &loaded
                        .model
                        .predict(Matrix::new(&tx, x_cols, LINEAR_ID, &ctx).unwrap(), &ctx)
                        .unwrap(),
                    horizon,
                    loaded.standardize.mean,
                    loaded.standardize.scale,
                );
                let exp: Vec<f64> = json_f64_mat(&outputs["test_prediction"])
                    .into_iter()
                    .flatten()
                    .collect();
                assert_eq!(pred.len(), test.len() * y_cols);
                worst = worst.max(max_abs_diff_slice(&pred, &exp));
                assert_eq!(
                    loaded.model.rank(),
                    outputs["rank"].as_u64().unwrap() as usize
                );
            }
            LASSO_ID | ELASTIC_NET_ID => {
                let canon = if id == LASSO_ID {
                    LASSO_ID
                } else {
                    ELASTIC_NET_ID
                };
                let coef = json_f64_vec(&payload["coefficients"]);
                let intercept = payload["intercept"].as_f64().unwrap();
                let alpha = payload["alpha"].as_f64().unwrap();
                let l1_ratio = payload["l1_ratio"].as_f64().unwrap();
                let model =
                    RegularizedModel::from_parts(coef, intercept, alpha, l1_ratio, &ctx).unwrap();
                let raw = json_f64_vec(&inputs["values"]);
                let history = inputs["history"].as_u64().unwrap() as usize;
                let horizon = inputs["parameters"]["pred_len"].as_u64().unwrap() as usize;
                let split: Vec<usize> = inputs["split"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
                    .collect();
                let test: Vec<usize> = (split[2]..(split[3] + 1 - horizon)).collect();
                let (tx, x_cols, _, _) =
                    build_windows(&raw, &test, history, horizon, 0.0, 1.0).unwrap();
                let structure = RegularizedStructure {
                    seq_len: history,
                    pred_len: horizon,
                    target_columns: json_str_vec(&inputs["targets"]),
                    fit_intercept: inputs["parameters"]["ml_params"]["fit_intercept"]
                        .as_bool()
                        .unwrap(),
                    alpha,
                    l1_ratio,
                };
                let cols = json_str_vec(&inputs["features"]);
                let wrapped = RegularizedRegressionModel {
                    id: canon,
                    columns: cols.clone(),
                    structure: structure.clone(),
                    model,
                };
                wrapped.save(&pkg, "legacy-reg").unwrap();
                let loaded =
                    RegularizedRegressionModel::load(&pkg, canon, cols, &structure, &ctx).unwrap();
                let pred = loaded
                    .model
                    .predict(Matrix::new(&tx, x_cols, canon, &ctx).unwrap(), &ctx)
                    .unwrap();
                let exp = json_f64_vec(&outputs["test_prediction"]);
                worst = worst.max(max_abs_diff_slice(&pred, &exp));
            }
            KNEIGHBORS_ID => {
                let fx = json_f64_mat(&payload["fit_x"]);
                let rows = fx.len();
                let features = fx[0].len();
                let fx_flat: Vec<f64> = fx.into_iter().flatten().collect();
                let (fy_flat, outputs_dim) = match &payload["fit_y"][0] {
                    Value::Array(_) => {
                        let m = json_f64_mat(&payload["fit_y"]);
                        let d = m[0].len();
                        (m.into_iter().flatten().collect(), d)
                    }
                    _ => (json_f64_vec(&payload["fit_y"]), 1),
                };
                let k = payload["n_neighbors"].as_u64().unwrap() as usize;
                let wk = match payload["weights"].as_str().unwrap() {
                    "distance" => WeightsKind::Distance,
                    "uniform" => WeightsKind::Uniform,
                    other => panic!("未知 KNN weights: {other}"),
                };
                let model = KNeighbors::from_parts(
                    fx_flat,
                    fy_flat,
                    rows,
                    features,
                    outputs_dim,
                    k,
                    NeighborWeights::from(wk),
                    &ctx,
                )
                .unwrap();
                let (q, q_cols, seq_len, std, cols, targets, exp) = if branch == "ties" {
                    let qm = json_f64_mat(&inputs["queries"]);
                    let qc = qm[0].len();
                    let w0_len = inputs["windows"][0].as_array().unwrap().len();
                    let c: Vec<String> = (0..features / w0_len).map(|i| format!("c{i}")).collect();
                    let t: Vec<String> = (0..outputs_dim).map(|i| format!("y{i}")).collect();
                    let e: Vec<f64> = json_f64_mat(&outputs["prediction"])
                        .into_iter()
                        .flatten()
                        .collect();
                    (
                        qm.into_iter().flatten().collect::<Vec<f64>>(),
                        qc,
                        w0_len,
                        None,
                        c,
                        t,
                        e,
                    )
                } else {
                    let raw = json_f64_vec(&inputs["values"]);
                    let history = inputs["history"].as_u64().unwrap() as usize;
                    let horizon = inputs["parameters"]["pred_len"].as_u64().unwrap() as usize;
                    let split: Vec<usize> = inputs["split"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_u64().unwrap() as usize)
                        .collect();
                    let train: Vec<usize> = (history..(split[1] + 1 - horizon)).collect();
                    let test: Vec<usize> = (split[2]..(split[3] + 1 - horizon)).collect();
                    let std = Standardize1D::fit(
                        &raw,
                        [0, train[train.len() - 1] + horizon],
                        KNEIGHBORS_ID,
                        &ctx,
                    )
                    .unwrap();
                    let (tx, qc, _, _) =
                        build_windows(&raw, &test, history, horizon, std.mean, std.scale).unwrap();
                    let e: Vec<f64> = json_f64_mat(&outputs["test_prediction"])
                        .into_iter()
                        .flatten()
                        .collect();
                    (
                        tx,
                        qc,
                        history,
                        Some(std),
                        json_str_vec(&inputs["features"]),
                        json_str_vec(&inputs["targets"]),
                        e,
                    )
                };
                let structure = KNeighborsStructure {
                    seq_len,
                    pred_len: if branch == "ties" {
                        1
                    } else {
                        inputs["parameters"]["pred_len"].as_u64().unwrap() as usize
                    },
                    target_columns: targets,
                    n_neighbors: k,
                    weights: wk,
                    p: 2,
                    standardized: std.is_some(),
                };
                let wrapped = KNeighborsModel {
                    columns: cols.clone(),
                    structure: structure.clone(),
                    standardize: std,
                    model,
                };
                wrapped.save(&pkg, "legacy-knn").unwrap();
                let loaded = KNeighborsModel::load(&pkg, cols, &structure, &ctx).unwrap();
                let raw_pred = loaded
                    .model
                    .predict(Matrix::new(&q, q_cols, KNEIGHBORS_ID, &ctx).unwrap(), &ctx)
                    .unwrap();
                let pred = match &loaded.standardize {
                    Some(s) => restore_values(&raw_pred, structure.pred_len, s.mean, s.scale),
                    None => raw_pred,
                };
                worst = worst.max(max_abs_diff_slice(&pred, &exp));
            }
            SVR_ID => {
                let gamma = payload["gamma"].as_f64().unwrap();
                let epsilon = payload["epsilon"].as_f64().unwrap();
                let c = payload["c"].as_f64().unwrap();
                let support: Vec<usize> = payload["support"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
                    .collect();
                let svs = json_f64_mat(&payload["support_vectors"]);
                let dual = json_f64_mat(&payload["dual_coefficients"])
                    .into_iter()
                    .next()
                    .unwrap();
                let intercept = json_f64_vec(&payload["intercept"])[0];
                let model =
                    Svr::from_parts(gamma, epsilon, support, svs, dual, intercept, &ctx).unwrap();
                let raw = json_f64_vec(&inputs["values"]);
                let history = inputs["history"].as_u64().unwrap() as usize;
                let horizon = inputs["parameters"]["pred_len"].as_u64().unwrap() as usize;
                let split: Vec<usize> = inputs["split"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
                    .collect();
                let train: Vec<usize> = (history..(split[1] + 1 - horizon)).collect();
                let test: Vec<usize> = (split[2]..(split[3] + 1 - horizon)).collect();
                let std =
                    Standardize1D::fit(&raw, [0, train[train.len() - 1] + horizon], SVR_ID, &ctx)
                        .unwrap();
                let (tx, x_cols, _, _) =
                    build_windows(&raw, &test, history, horizon, std.mean, std.scale).unwrap();
                let structure = SvrStructure {
                    seq_len: history,
                    pred_len: horizon,
                    target_columns: json_str_vec(&inputs["targets"]),
                    c,
                    epsilon,
                    gamma,
                };
                let cols = json_str_vec(&inputs["features"]);
                let wrapped = SvrModel {
                    columns: cols.clone(),
                    structure: structure.clone(),
                    standardize: std,
                    model,
                };
                wrapped.save(&pkg, "legacy-svr").unwrap();
                let loaded = SvrModel::load(&pkg, cols, &structure, &ctx).unwrap();
                let pred = restore_values(
                    &loaded
                        .model
                        .predict(Matrix::new(&tx, x_cols, SVR_ID, &ctx).unwrap(), &ctx)
                        .unwrap(),
                    horizon,
                    loaded.standardize.mean,
                    loaded.standardize.scale,
                );
                let exp = json_f64_vec(&outputs["test_prediction"]);
                worst = worst.max(max_abs_diff_slice(&pred, &exp));
            }
            PLS_ID => {
                // 仅核验当次拟合管道转换，不作为历史权重包。
                let medians: Vec<f32> = json_f64_vec(&payload["medians"])
                    .into_iter()
                    .map(|v| v as f32)
                    .collect();
                let imputer = MedianImputer::from_medians(medians, &ctx).unwrap();
                let model = PlsModel::from_parts(
                    json_f64_vec(&payload["x_mean"]),
                    json_f64_vec(&payload["x_std"]),
                    json_f64_vec(&payload["y_mean"]),
                    json_f64_vec(&payload["y_std"]),
                    payload["components"].as_u64().unwrap() as usize,
                    json_f64_mat(&payload["coefficients"]),
                    json_f64_vec(&payload["intercept"]),
                    &ctx,
                )
                .unwrap();
                let raw = json_f64_vec(&inputs["values"]);
                let history = inputs["history"].as_u64().unwrap() as usize;
                let window = inputs["window"].as_u64().unwrap() as usize;
                let lags: Vec<usize> = inputs["channel_lags"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
                    .collect();
                let split: Vec<usize> = inputs["split"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
                    .collect();
                let summ = summarize_control_windows(&raw, history, window, &lags, &ctx).unwrap();
                let cols = summ.columns.len();
                let mut features = summ.summary.clone();
                for (r, row) in inputs["missing"].as_array().unwrap().iter().enumerate() {
                    for (c, cell) in row.as_array().unwrap().iter().enumerate() {
                        if cell.as_bool().unwrap() {
                            features[r * cols + c] = f32::NAN;
                        }
                    }
                }
                let mut te_x = Vec::new();
                let mut te_n = 0;
                for r in 0..summ.rows {
                    if history + r >= split[2] {
                        te_x.extend_from_slice(&features[r * cols..(r + 1) * cols]);
                        te_n += 1;
                    }
                }
                let structure = PlsStructure {
                    history,
                    window,
                    channel_lags: lags,
                    components: model.components(),
                    scale: inputs["scale"].as_bool().unwrap(),
                };
                let wrapped = PlsPipelineModel {
                    columns: summ.columns.clone(),
                    structure: structure.clone(),
                    imputer,
                    model,
                };
                wrapped.save(&pkg, "legacy-pls-pipeline").unwrap();
                let loaded = PlsPipelineModel::load(&pkg, summ.columns, &structure, &ctx).unwrap();
                let imp = loaded.imputer.transform(&te_x, te_n, cols, &ctx).unwrap();
                let pred = loaded.model.predict_f32_centered(&imp, te_n, &ctx).unwrap();
                let exp = json_f64_vec(&outputs["test_prediction"]);
                worst = worst.max(max_abs_diff_slice(&pred, &exp));
            }
            other => panic!("未知 #34 模型：{other}"),
        }
        eprintln!("LEGACY_34_OK {id}/{branch}");
    }
    assert!(worst <= 1e-8, "转换后 #34 预测最大误差超限：{worst:e}");
    eprintln!("LEGACY_34_ALL_9_OK max_abs={worst:e}");
}
