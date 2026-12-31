//! 推理包导出/严格重载、篡改拒收及受检导入测试。

use its_core::RunContext;
use its_ml::ensemble::{Forest, ForestKind, ForestParams, HistGradientBoosting, HistParams};
use sha2::{Digest, Sha256};

use super::{
    EnsembleKind, EnsembleModel, NativeEnsemble, Standardize, Structure, TransformSpec,
    verify_source_sha256,
};

#[test]
fn export_and_reload_forest_package_and_reject_tamper() {
    let ctx = RunContext::new(1 << 22, None);
    let cols = vec!["lag0".to_owned(), "lag1".to_owned()];
    let x = vec![0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, f64::NAN, 2.5];
    let y = vec![0.0, 1.0, 2.0, 4.0, 1.5];
    let forest = Forest::fit(
        &x,
        5,
        2,
        &y,
        1,
        None,
        &ForestParams {
            kind: ForestKind::ExtraTrees,
            n_estimators: 3,
            max_depth: 2,
            max_features: 2,
            bootstrap: false,
            random_state: 17,
        },
        &ctx,
    )
    .unwrap();
    let structure = Structure {
        kind: EnsembleKind::ExtraTrees,
        seq_len: 2,
        pred_len: 1,
        target_columns: vec!["lag0".to_owned()],
        n_features: 2,
        n_outputs: 1,
        random_state: 17,
        max_depth: 2,
        n_estimators: Some(3),
        max_features: Some(2),
        bootstrap: Some(false),
        max_iter: None,
        learning_rate: None,
        min_samples_leaf: None,
        max_bins: None,
        categorical_features: None,
        early_stopping: None,
        n_iter_no_change: None,
        tol: None,
    };
    let model = EnsembleModel::from_native(
        cols.clone(),
        structure.clone(),
        TransformSpec::Standardize(
            Standardize::fit_1d(&[0.0, 1.0, 2.0, 3.0], [0, 4], &ctx).unwrap(),
        ),
        NativeEnsemble::Forest(forest),
    )
    .unwrap();
    let orig = model.predict_matrix(&x, 5, &ctx).unwrap();

    let tmp = tempfile::tempdir().unwrap();
    let pkg = tmp.path().join("pkg-1");
    model.save(&pkg, "pkg-1").unwrap();

    let reloaded = EnsembleModel::load(&pkg, cols.clone(), &structure, &ctx).unwrap();
    assert_eq!(reloaded.predict_matrix(&x, 5, &ctx).unwrap(), orig);

    // 篡改分区后必须拒绝加载。
    std::fs::write(pkg.join("model.json"), b"{}").unwrap();
    let err = EnsembleModel::load(&pkg, cols, &structure, &ctx).unwrap_err();
    assert_eq!(err.code, "invalid_package");
}

#[test]
fn export_and_reload_hist_with_categorical_and_verify_sha256() {
    let ctx = RunContext::new(1 << 22, None);
    let cols = vec!["cat".to_owned()];
    let x = [10.0, 20.0, 30.0, 40.0, f64::NAN].repeat(12);
    let y = [0.0, 9.0, 0.0, 9.0, 0.0].repeat(12);
    let hist = HistGradientBoosting::fit(
        &x,
        60,
        1,
        &y,
        1,
        None,
        None,
        &HistParams {
            max_iter: 3,
            learning_rate: 0.25,
            max_depth: 1,
            min_samples_leaf: 2,
            max_bins: 8,
            categorical_features: vec![0],
            early_stopping: false,
            n_iter_no_change: 10,
            tol: 1e-7,
            random_state: 17,
        },
        &ctx,
    )
    .unwrap();
    let structure = Structure {
        kind: EnsembleKind::HistGradientBoosting,
        seq_len: 1,
        pred_len: 1,
        target_columns: cols.clone(),
        n_features: 1,
        n_outputs: 1,
        random_state: 17,
        max_depth: 1,
        n_estimators: None,
        max_features: None,
        bootstrap: None,
        max_iter: Some(3),
        learning_rate: Some(0.25),
        min_samples_leaf: Some(2),
        max_bins: Some(8),
        categorical_features: Some(vec![0]),
        early_stopping: Some(false),
        n_iter_no_change: Some(10),
        tol: Some(1e-7),
    };
    let model = EnsembleModel::from_native(
        cols.clone(),
        structure.clone(),
        TransformSpec::None,
        NativeEnsemble::HistGradientBoosting(Box::new(hist)),
    )
    .unwrap();
    let probes = vec![10.0, 20.0, 30.0, 40.0, f64::NAN, 50.0];
    let orig = model.predict_matrix(&probes, 6, &ctx).unwrap();

    let tmp = tempfile::tempdir().unwrap();
    let pkg = tmp.path().join("hist-1");
    model.save(&pkg, "hist-1").unwrap();
    let reloaded = EnsembleModel::load(&pkg, cols, &structure, &ctx).unwrap();
    assert_eq!(reloaded.predict_matrix(&probes, 6, &ctx).unwrap(), orig);

    let raw = b"frozen-seed-17";
    let mut hex = String::with_capacity(64);
    for b in Sha256::digest(raw) {
        hex.push_str(&format!("{b:02x}"));
    }
    verify_source_sha256(raw, &hex).unwrap();
    assert!(verify_source_sha256(b"tampered", &hex).is_err());
}

#[test]
fn standardize_fit_1d_matches_neumaier_population_std() {
    let ctx = RunContext::new(1 << 20, None);
    let values: Vec<f64> = (0..48)
        .map(|i| 6.8 + ((i as f64) * 0.37).sin() * 0.07)
        .collect();
    let stdz = Standardize::fit_1d(&values, [0, 48], &ctx).unwrap();
    fn neumaier(xs: impl IntoIterator<Item = f64>) -> f64 {
        let mut sum = 0.0_f64;
        let mut corr = 0.0_f64;
        for x in xs {
            let next = sum + x;
            corr += if sum.abs() >= x.abs() {
                (sum - next) + x
            } else {
                (x - next) + sum
            };
            sum = next;
        }
        sum + corr
    }
    let mean = neumaier(values.iter().copied()) / 48.0;
    let var = neumaier(values.iter().map(|&v| {
        let d = v - stdz.mean[0];
        d * d
    })) / 48.0;
    assert!((stdz.mean[0] - mean).abs() <= 4.0 * f64::EPSILON * mean.abs());
    assert_eq!(stdz.scale[0].to_bits(), var.sqrt().to_bits());
}
