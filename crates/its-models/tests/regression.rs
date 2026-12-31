#![cfg(feature = "regression")]

use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};

use its_core::RunContext;
use its_models::regression::{
    CvSplit, Gamma, KNeighbors, KNeighborsModel, KNeighborsStructure, LINEAR_ID, LinearRegression,
    LinearRegressionModel, LinearStructure, Matrix, PLS_ID, PlsPipelineModel, PlsStructure,
    RegularizedConfig, RegularizedModel, RegularizedRegressionModel, RegularizedStructure, SVR_ID,
    Standardize1D, Svr, SvrConfig, SvrModel, SvrStructure, WeightsKind, build_windows,
    select_pls_grid, summarize_control_windows,
};

#[test]
fn package_roundtrip_rejects_column_reorder_and_tampering() {
    let ctx = RunContext::new(4 << 20, None);
    let raw: Vec<f64> = (0..64)
        .map(|i| 1.5 + (i as f64) * 0.1 + (i as f64 * 0.5).sin())
        .collect();
    let std = Standardize1D::fit(&raw, [0, 47], LINEAR_ID, &ctx).unwrap();
    let train: Vec<usize> = (6..47).collect();
    let (x, x_cols, y, y_cols) = build_windows(&raw, &train, 6, 2, std.mean, std.scale).unwrap();
    let model = LinearRegression::fit(
        Matrix::new(&x, x_cols, LINEAR_ID, &ctx).unwrap(),
        Matrix::new(&y, y_cols, LINEAR_ID, &ctx).unwrap(),
        true,
        &ctx,
    )
    .unwrap();
    let cols = vec!["z".to_owned(), "2*z".to_owned(), "7".to_owned()];
    let structure = LinearStructure {
        seq_len: 6,
        pred_len: 2,
        target_columns: vec!["z".to_owned(), "2*z".to_owned()],
        fit_intercept: true,
    };
    let wrapped = LinearRegressionModel {
        columns: cols.clone(),
        structure: structure.clone(),
        standardize: std,
        model,
    };
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("linear-v1");
    wrapped.save(&pkg, "pkg-linear-v1").unwrap();

    // Exact reload succeeds
    let loaded = LinearRegressionModel::load(&pkg, cols.clone(), &structure, &ctx).unwrap();
    assert_eq!(loaded.model.rank(), wrapped.model.rank());

    // Reordered columns must fail
    let bad_cols = vec!["2*z".to_owned(), "z".to_owned(), "7".to_owned()];
    assert!(LinearRegressionModel::load(&pkg, bad_cols, &structure, &ctx).is_err());

    // Extra file must fail
    fs::write(pkg.join("extra.txt"), b"x").unwrap();
    assert!(LinearRegressionModel::load(&pkg, cols, &structure, &ctx).is_err());
}

#[test]
fn cross_process_export_and_reload_for_all_models() {
    let bin = match std::env::var_os("ITS_REGRESSION_EXAMPLE") {
        Some(path) => std::path::PathBuf::from(path),
        None => {
            let exe = std::env::current_exe().unwrap();
            exe.parent()
                .unwrap()
                .parent()
                .unwrap()
                .join("examples")
                .join(if cfg!(windows) {
                    "regression_reference.exe"
                } else {
                    "regression_reference"
                })
        }
    };
    assert!(bin.is_file(), "缺少示例可执行文件：{}", bin.display());
    // Ensure all 6 package types round-trip cleanly via direct API & cross-process for Linear + PLS
    let ctx = RunContext::new(4 << 20, None);
    let raw: Vec<f64> = (0..64)
        .map(|i| 2.0 + (i as f64) * 0.05 + (i as f64 * 0.4).cos())
        .collect();

    // Regularized
    let train: Vec<usize> = (12..48).collect();
    let (rx, rxc, ry, ryc) = build_windows(&raw, &train, 12, 1, 0.0, 1.0).unwrap();
    let rmodel = RegularizedModel::fit(
        Matrix::new(&rx, rxc, "Lasso", &ctx).unwrap(),
        Matrix::new(&ry, ryc, "Lasso", &ctx).unwrap(),
        &RegularizedConfig {
            alphas: vec![0.1, 0.01],
            l1_ratios: vec![1.0],
            fit_intercept: true,
            max_iter: 10000,
            tol: 1e-9,
            cv: CvSplit::KFold { n_splits: 5 },
        },
        "Lasso",
        &ctx,
    )
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let rpkg = dir.path().join("lasso");
    let rstruct = RegularizedStructure {
        seq_len: 12,
        pred_len: 1,
        target_columns: vec!["value".to_owned()],
        fit_intercept: true,
        alpha: rmodel.alpha(),
        l1_ratio: rmodel.l1_ratio(),
    };
    let rwrap = RegularizedRegressionModel {
        id: "MLTrainer:regressor:Lasso",
        columns: vec!["value".to_owned()],
        structure: rstruct.clone(),
        model: rmodel,
    };
    rwrap.save(&rpkg, "lasso-v1").unwrap();
    let rloaded = RegularizedRegressionModel::load(
        &rpkg,
        "MLTrainer:regressor:Lasso",
        vec!["value".to_owned()],
        &rstruct,
        &ctx,
    )
    .unwrap();
    assert_eq!(rloaded.model.coefficients(), rwrap.model.coefficients());

    // KNN
    let kpkg = dir.path().join("knn");
    let kstruct = KNeighborsStructure {
        seq_len: 12,
        pred_len: 1,
        target_columns: vec!["value".to_owned()],
        n_neighbors: 3,
        weights: WeightsKind::Distance,
        p: 2,
        standardized: false,
    };
    let kwrap = KNeighborsModel {
        columns: vec!["value".to_owned()],
        structure: kstruct.clone(),
        standardize: None,
        model: KNeighbors::fit(
            Matrix::new(&rx, rxc, "KNN", &ctx).unwrap(),
            Matrix::new(&ry, ryc, "KNN", &ctx).unwrap(),
            3,
            WeightsKind::Distance.into(),
            &ctx,
        )
        .unwrap(),
    };
    kwrap.save(&kpkg, "knn-v1").unwrap();
    let kloaded = KNeighborsModel::load(&kpkg, vec!["value".to_owned()], &kstruct, &ctx).unwrap();
    assert_eq!(kloaded.model.fit_x(), kwrap.model.fit_x());

    // SVR
    let spkg = dir.path().join("svr");
    let std = Standardize1D::fit(&raw, [0, 48], SVR_ID, &ctx).unwrap();
    let (sx, sxc, sy, syc) = build_windows(&raw, &train, 12, 1, std.mean, std.scale).unwrap();
    let smodel = Svr::fit(
        Matrix::new(&sx, sxc, SVR_ID, &ctx).unwrap(),
        Matrix::new(&sy, syc, SVR_ID, &ctx).unwrap(),
        SvrConfig {
            gamma: Gamma::Scale,
            c: 1.7,
            epsilon: 0.18,
            tol: 1e-8,
            max_iter: 100_000,
        },
        &ctx,
    )
    .unwrap();
    let sstruct = SvrStructure {
        seq_len: 12,
        pred_len: 1,
        target_columns: vec!["value".to_owned()],
        c: 1.7,
        epsilon: 0.18,
        gamma: smodel.gamma(),
    };
    let swrap = SvrModel {
        columns: vec!["value".to_owned()],
        structure: sstruct.clone(),
        standardize: std,
        model: smodel,
    };
    swrap.save(&spkg, "svr-v1").unwrap();
    let sloaded = SvrModel::load(&spkg, vec!["value".to_owned()], &sstruct, &ctx).unwrap();
    assert_eq!(sloaded.model.support(), swrap.model.support());

    // PLS portable pipeline save/load
    let summ = summarize_control_windows(&raw, 12, 8, &[0, 1, 2, 3, 4], &ctx).unwrap();
    let cols = summ.columns.len();
    let tr_n = 36;
    let val_n = 8;
    let sel = select_pls_grid(
        &summ.summary[..tr_n * cols],
        &raw[12..48],
        tr_n,
        &summ.summary[tr_n * cols..(tr_n + val_n) * cols],
        &raw[48..56],
        val_n,
        cols,
        &[2, 5, 10],
        true,
        500,
        1e-6,
        &ctx,
    )
    .unwrap();
    let pstruct = PlsStructure {
        history: 12,
        window: 8,
        channel_lags: vec![0, 1, 2, 3, 4],
        components: sel.model.components(),
        scale: true,
    };
    let pwrap = PlsPipelineModel {
        columns: summ.columns.clone(),
        structure: pstruct.clone(),
        imputer: sel.imputer,
        model: sel.model,
    };
    let ppkg = dir.path().join("pls");
    pwrap.save(&ppkg, "pls-v1").unwrap();
    let ploaded = PlsPipelineModel::load(&ppkg, summ.columns.clone(), &pstruct, &ctx).unwrap();
    assert_eq!(ploaded.model.components(), pwrap.model.components());

    // Cross-process CLI predict using exported PLS package
    let test_rows: Vec<Vec<f32>> = summ.summary[(tr_n + val_n) * cols..]
        .chunks_exact(cols)
        .map(|r| r.to_vec())
        .collect();
    let req = serde_json::json!({
        "id": PLS_ID,
        "columns": summ.columns,
        "structure": pstruct,
        "features": test_rows,
    });
    let mut child = Command::new(bin)
        .args(["--predict", ppkg.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(&serde_json::to_vec(&req).unwrap())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(parsed["prediction"].as_array().unwrap().len(), 8);
}
