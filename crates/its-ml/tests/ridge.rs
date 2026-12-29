use std::time::Instant;

use its_core::RunContext;
use its_ml::ridge::{Matrix, Ridge};

#[test]
fn stopped_runs_do_not_start_fitting_or_prediction() {
    let prep = RunContext::new(1024, None);
    let x = Matrix::new(&[1., 2.], 1, &prep).unwrap();
    let model = Ridge::from_parts(vec![vec![1.]], vec![0.], &prep).unwrap();
    let cancelled = RunContext::new(1 << 20, None);
    cancelled.cancel();
    let expired = RunContext::new(1 << 20, Some(Instant::now()));
    for (ctx, code) in [(cancelled, "cancelled"), (expired, "deadline_exceeded")] {
        assert_eq!(Ridge::fit(x, x, 1., true, &ctx).unwrap_err().code, code);
        assert_eq!(model.predict(x, &ctx).unwrap_err().code, code);
        assert_eq!(ctx.peak_bytes(), 0);
    }
}

#[test]
fn training_reserves_svd_space_and_retains_only_the_fitted_parameters() {
    let ctx = RunContext::new(1 << 20, None);
    let data = [1.; 128];
    let x = Matrix::new(&data, 2, &ctx).unwrap();
    let y = Matrix::new(&data[..64], 1, &ctx).unwrap();
    // 单是薄分解的 U 就需要 64 × 2 个 f64，尚未包含分解工作区。
    let small = RunContext::new(size_of_val(&data), None);
    let err = Ridge::fit(x, y, 1., false, &small).unwrap_err();
    assert_eq!(err.code, "resource_exhausted");
    assert_eq!(small.used_bytes(), 0);

    let model = Ridge::fit(x, y, 1., true, &ctx).unwrap();
    assert_eq!(
        ctx.used_bytes(),
        size_of::<Vec<f64>>() + 3 * size_of::<f64>()
    );
    drop(model);
    assert_eq!(ctx.used_bytes(), 0);
}

#[test]
fn prediction_accounts_for_all_samples_and_outputs_until_drop() {
    let ctx = RunContext::new(4 * size_of::<f64>(), None);
    let x = Matrix::new(&[1., 2.], 1, &ctx).unwrap();
    let prep = RunContext::new(1024, None);
    let model = Ridge::from_parts(vec![vec![1.], vec![2.]], vec![0., 1.], &prep).unwrap();
    let first = model.predict(x, &ctx).unwrap();
    assert_eq!(
        model.predict(x, &ctx).unwrap_err().code,
        "resource_exhausted"
    );
    drop(first);
    close(&model.predict(x, &ctx).unwrap(), &[1., 3., 2., 5.]);
    assert_eq!(ctx.used_bytes(), 0);
}

#[test]
fn cancellation_during_prediction_discards_partial_rows_and_releases_workspace() {
    let ctx = RunContext::new(1024, None);
    let model = Ridge::from_parts(vec![vec![1.]], vec![0.], &ctx).unwrap();
    let held = ctx.used_bytes();
    let mut visited = 0;
    let error = model
        .predict_with(4, &ctx, |i, row| {
            visited += 1;
            row[0] = i as f64;
            if i == 1 {
                ctx.cancel();
            }
            Ok(())
        })
        .unwrap_err();
    assert_eq!((error.code, visited), ("cancelled", 2));
    assert_eq!(ctx.used_bytes(), held);
}

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-12, "{actual:?} != {expected:?}");
    }
}

#[test]
fn constant_large_feature_and_label_have_zero_rank_and_exact_intercept() {
    let ctx = RunContext::new(1 << 20, None);
    let constant = 4_503_599_627_370_499.;
    let data = [constant; 16];
    let column = Matrix::new(&data, 1, &ctx).unwrap();
    let model = Ridge::fit(column, column, 1., true, &ctx).unwrap();
    assert_eq!(model.coefficients()[0], [0.]);
    assert_eq!(model.intercept(), [constant]);
    let zero = Matrix::new(&[0.], 1, &ctx).unwrap();
    assert_eq!(*model.predict(zero, &ctx).unwrap(), [constant]);
}

#[test]
fn duplicated_features_share_penalty_but_intercepts_are_unpenalized() {
    // 中心化后两列都是 [-1, 0, 1]，正则项取 2，法方程每行之和为 6。
    let ctx = RunContext::new(1 << 20, None);
    let x = Matrix::new(&[1., 1., 2., 2., 3., 3.], 2, &ctx).unwrap();
    let y = Matrix::new(&[4., 8., 7., 2., 10., -4.], 2, &ctx).unwrap();
    let model = Ridge::fit(x, y, 2., true, &ctx).unwrap();
    close(&model.coefficients()[0], &[1., 1.]);
    close(&model.coefficients()[1], &[-2., -2.]);
    close(model.intercept(), &[3., 10.]);
    close(&model.predict(x, &ctx).unwrap(), &[5., 6., 7., 2., 9., -2.]);
}

#[test]
fn imported_parameters_require_a_finite_rectangular_output_per_bias() {
    let ctx = RunContext::new(1 << 20, None);
    let model = Ridge::from_parts(vec![vec![2., 1.], vec![0., -3.]], vec![1., 4.], &ctx).unwrap();
    let x = Matrix::new(&[5., 3.], 2, &ctx).unwrap();
    close(&model.predict(x, &ctx).unwrap(), &[14., -5.]);
    let short = Matrix::new(&[1.], 1, &ctx).unwrap();
    assert!(model.predict(short, &ctx).is_err());
    for (weights, bias) in [
        (vec![], vec![]),
        (vec![vec![]], vec![0.]),
        (vec![vec![1.], vec![2., 3.]], vec![0., 1.]),
        (vec![vec![1.]], vec![0., 1.]),
        (vec![vec![f64::NAN]], vec![0.]),
        (vec![vec![1.]], vec![f64::INFINITY]),
    ] {
        assert!(Ridge::from_parts(weights, bias, &ctx).is_err());
    }
}

#[test]
fn uncentered_solver_respects_cutoff_without_squaring_huge_singular_values() {
    let ctx = RunContext::new(1 << 20, None);
    let large = Matrix::new(&[1e155], 1, &ctx).unwrap();
    let model = Ridge::fit(large, large, 0., false, &ctx).unwrap();
    close(&model.coefficients()[0], &[1.]);
    close(model.intercept(), &[0.]);

    let wide = Matrix::new(&[3., 4., 0., 0., 0., 1e-16], 3, &ctx).unwrap();
    let labels = Matrix::new(&[5., 1.], 1, &ctx).unwrap();
    let model = Ridge::fit(wide, labels, 0., false, &ctx).unwrap();
    close(&model.coefficients()[0], &[0.6, 0.8, 0.]);
    for alpha in [-1., f64::NAN, f64::INFINITY] {
        assert_eq!(
            Ridge::fit(wide, labels, alpha, false, &ctx)
                .unwrap_err()
                .field,
            "alpha"
        );
    }
    assert!(Ridge::fit(wide, large, 1., true, &ctx).is_err());
    assert!(Matrix::new(&[1., 2., 3.], 2, &ctx).is_err());
    assert!(Matrix::new(&[f64::NAN], 1, &ctx).is_err());
    assert!(Matrix::new(&[], 0, &ctx).is_err());
}
