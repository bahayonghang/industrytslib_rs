#![cfg(feature = "regression")]

use its_core::RunContext;
use its_ml::regression::{
    CvSplit, Gamma, KNeighbors, LinearRegression, Matrix, MedianImputer, NeighborWeights, PlsModel,
    RegularizedConfig, RegularizedModel, Svr, SvrConfig, summarize_control_windows,
};

fn close(actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= tol, "index {i}: {a} vs {b} (tol={tol})");
    }
}

#[test]
fn linear_regression_handles_rank_deficiency_and_multi_output() {
    let ctx = RunContext::new(1 << 20, None);
    // z, 2*z, constant 7.0 -> 3 columns, rank 1
    let x_data = [-1.0, -2.0, 7.0, 0.0, 0.0, 7.0, 1.0, 2.0, 7.0, 2.0, 4.0, 7.0];
    let y_data = [1.0, 2.0, 3.0, 6.0, 5.0, 10.0, 7.0, 14.0];
    let x = Matrix::new(&x_data, 3, "test", &ctx).unwrap();
    let y = Matrix::new(&y_data, 2, "test", &ctx).unwrap();
    let model = LinearRegression::fit(x, y, true, &ctx).unwrap();
    assert_eq!(model.rank(), 1);
    assert_eq!(model.singular().len(), 3);
    assert_eq!(model.coefficients().len(), 2);
    // minimum-norm: coef[1] = 2 * coef[0], coef[2] = 0
    for row in model.coefficients() {
        assert!((row[1] - 2.0 * row[0]).abs() < 1e-12);
        assert!(row[2].abs() < 1e-12);
    }
    close(&model.predict(x, &ctx).unwrap(), &y_data, 1e-12);
}

#[test]
fn lasso_and_elastic_net_reject_multi_target_and_respect_kkt() {
    let ctx = RunContext::new(1 << 20, None);
    let x_data: Vec<f64> = (0..24).map(|i| i as f64).collect();
    let y_multi: Vec<f64> = (0..12)
        .flat_map(|i| [(2 * i) as f64, ((2 * i + 1) * (2 * i + 1)) as f64])
        .collect();
    let x = Matrix::new(&x_data, 2, "test", &ctx).unwrap();
    let ym = Matrix::new(&y_multi, 2, "test", &ctx).unwrap();
    let cfg = RegularizedConfig {
        alphas: vec![0.1, 0.5],
        l1_ratios: vec![1.0],
        fit_intercept: true,
        max_iter: 10000,
        tol: 1e-9,
        cv: CvSplit::KFold { n_splits: 3 },
    };
    let err = RegularizedModel::fit(x, ym, &cfg, "Lasso", &ctx).unwrap_err();
    assert!(err.reason.contains("multi-task") || err.reason.contains("1d array"));

    // Expanding time series split with gap=1, n=36
    let x_seq: Vec<f64> = (0..36 * 3).map(|i| ((i as f64) * 0.37).sin()).collect();
    let y_seq: Vec<f64> = (0..36)
        .map(|i| 1.5 + 2.0 * x_seq[3 * i] - 0.5 * x_seq[3 * i + 1])
        .collect();
    let xs = Matrix::new(&x_seq, 3, "test", &ctx).unwrap();
    let ys = Matrix::new(&y_seq, 1, "test", &ctx).unwrap();
    let ts_cfg = RegularizedConfig {
        alphas: vec![0.01, 0.1, 0.5],
        l1_ratios: vec![0.5, 0.9],
        fit_intercept: true,
        max_iter: 50000,
        tol: 1e-9,
        cv: CvSplit::TimeSeriesSplit {
            n_splits: 3,
            test_size: 5,
            gap: 1,
        },
    };
    let model = RegularizedModel::fit(xs, ys, &ts_cfg, "ElasticNet", &ctx).unwrap();
    assert_eq!(model.alphas(), &[0.5, 0.1, 0.01]);
    assert_eq!(model.ratios(), &[0.5, 0.9]);
    assert_eq!(model.folds().len(), 3);
    assert_eq!(model.folds()[0].validation, vec![21, 22, 23, 24, 25]);
    assert_eq!(model.folds()[0].train, (0..20).collect::<Vec<_>>());
    assert_eq!(model.mse_path().len(), 2);
    assert_eq!(model.mse_path()[0].len(), 3);
    assert_eq!(model.mse_path()[0][0].len(), 3);
    // KKT check on full fit
    let n = 36.0;
    let pred = model.predict(xs, &ctx).unwrap();
    let resid: Vec<f64> = pred.iter().zip(&y_seq).map(|(p, y)| p - y).collect();
    let mean_r: f64 = resid.iter().sum::<f64>() / n;
    assert!(mean_r.abs() < 1e-9);
    let penalty = model.alpha() * model.l1_ratio();
    for j in 0..3 {
        let g: f64 = (0..36).map(|i| x_seq[3 * i + j] * resid[i]).sum::<f64>() / n
            + model.alpha() * (1.0 - model.l1_ratio()) * model.coefficients()[j];
        let w = model.coefficients()[j];
        if w != 0.0 {
            assert!((g + penalty * w.signum()).abs() < 1e-7);
        } else {
            assert!(g.abs() <= penalty + 1e-7);
        }
    }
}

#[test]
fn knn_handles_ties_zero_distances_and_multi_target() {
    let ctx = RunContext::new(1 << 20, None);
    let x_data = [
        0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 4.0, 0.0,
    ];
    let y_data = [
        1.0, 20.0, 5.0, 4.0, 9.0, 0.0, 17.0, 2.0, 24.0, 11.0, 30.0, 12.0, 40.0, 23.0,
    ];
    let q_data = [0.0, 0.0, 1.0, 1.0, 3.0, 0.0];
    let x = Matrix::new(&x_data, 2, "test", &ctx).unwrap();
    let y = Matrix::new(&y_data, 2, "test", &ctx).unwrap();
    let q = Matrix::new(&q_data, 2, "test", &ctx).unwrap();
    let model = KNeighbors::fit(x, y, 3, NeighborWeights::Distance, &ctx).unwrap();
    let (dists, idx) = model.kneighbors(q, &ctx).unwrap();
    assert_eq!(idx, vec![vec![1, 0, 2], vec![5, 2, 1], vec![6, 2, 1]]);
    close(&dists[0], &[0.0, 0.0, 1.0], 1e-12);
    let pred = model.predict(q, &ctx).unwrap();
    close(&pred[0..2], &[3.0, 12.0], 1e-12);
    close(
        &pred[4..6],
        &[
            (40.0 * 6.0 + 9.0 * 3.0 + 5.0 * 2.0) / 11.0,
            (23.0 * 6.0 + 4.0 * 2.0) / 11.0,
        ],
        1e-12,
    );
}

#[test]
fn svr_rejects_multi_target_and_satisfies_dual_balance() {
    let ctx = RunContext::new(1 << 20, None);
    let x_data: Vec<f64> = (0..24).map(|i| i as f64).collect();
    let y_multi: Vec<f64> = (0..12).flat_map(|i| [i as f64, (i * i) as f64]).collect();
    let x = Matrix::new(&x_data, 2, "test", &ctx).unwrap();
    let ym = Matrix::new(&y_multi, 2, "test", &ctx).unwrap();
    let cfg = SvrConfig {
        gamma: Gamma::Scale,
        c: 1.7,
        epsilon: 0.18,
        tol: 1e-8,
        max_iter: 100_000,
    };
    let err = Svr::fit(x, ym, cfg, &ctx).unwrap_err();
    assert!(err.reason.contains("multi-task") || err.reason.contains("1d array"));

    let xs_data: Vec<f64> = (0..16).map(|i| (i as f64) * 0.4).collect();
    let ys_data: Vec<f64> = xs_data.iter().map(|v| v.sin()).collect();
    let xs = Matrix::new(&xs_data, 1, "test", &ctx).unwrap();
    let ys = Matrix::new(&ys_data, 1, "test", &ctx).unwrap();
    let model = Svr::fit(xs, ys, cfg, &ctx).unwrap();
    let dual_sum: f64 = model.dual_coefficients().iter().sum();
    assert!(dual_sum.abs() < 1e-8, "dual sum = {dual_sum}");
    let loss = model.epsilon_loss(xs, ys, &ctx).unwrap();
    assert_eq!(loss.len(), 16);
    assert!(loss.iter().all(|&v| v >= 0.0 && v.is_finite()));
}

#[test]
fn pls_summary_imputer_and_fit_preserve_f32_boundary() {
    let ctx = RunContext::new(1 << 20, None);
    let values: Vec<f64> = (0..20)
        .map(|i| (i as f64) * 0.5 + (i as f64).sin())
        .collect();
    let summ = summarize_control_windows(&values, 12, 8, &[0, 1, 2, 3, 4], &ctx).unwrap();
    assert_eq!(summ.rows, 8);
    assert_eq!(summ.columns.len(), 30);
    assert_eq!(summ.columns[0], "last__lag_0");
    assert_eq!(summ.columns[29], "slope__lag_4");

    // All-NaN column must impute to 0.0_f32
    let raw = vec![1.0_f32, f32::NAN, 3.0, f32::NAN, 5.0, f32::NAN];
    let imp = MedianImputer::fit(&raw, 3, 2, &ctx).unwrap();
    assert_eq!(imp.medians(), &[3.0_f32, 0.0_f32]);
    let transformed = imp.transform(&[f32::NAN, 9.0], 1, 2, &ctx).unwrap();
    assert_eq!(transformed, vec![3.0_f32, 9.0_f32]);

    // Simple rank-1 PLS fit + portable prediction
    let x_f32: Vec<f32> = (0..12)
        .flat_map(|i| [i as f32, (2 * i) as f32, 0.0_f32])
        .collect();
    let y: Vec<f64> = (0..12).map(|i| 1.0 + 3.0 * (i as f64)).collect();
    let model = PlsModel::fit(&x_f32, &y, 12, 3, 1, 2, true, 500, 1e-6, &ctx).unwrap();
    assert_eq!(model.x_std()[2], 1.0);
    assert_eq!(model.coefficients()[0][2], 0.0);
    let pred = model.predict_f32_centered(&x_f32, 12, &ctx).unwrap();
    close(&pred, &y, 1e-5);
}
