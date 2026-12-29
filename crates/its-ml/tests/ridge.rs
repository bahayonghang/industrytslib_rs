use its_ml::ridge::{Matrix, Ridge};

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-12, "{actual:?} != {expected:?}");
    }
}

#[test]
fn duplicated_features_share_penalty_but_intercepts_are_unpenalized() {
    // 中心化后两列都是 [-1, 0, 1]，正则项取 2，法方程每行之和为 6。
    let x = Matrix::new(&[1., 1., 2., 2., 3., 3.], 2).unwrap();
    let y = Matrix::new(&[4., 8., 7., 2., 10., -4.], 2).unwrap();
    let model = Ridge::fit(x, y, 2., true).unwrap();
    close(&model.coefficients()[0], &[1., 1.]);
    close(&model.coefficients()[1], &[-2., -2.]);
    close(model.intercept(), &[3., 10.]);
    close(&model.predict(x).unwrap(), &[5., 6., 7., 2., 9., -2.]);
}

#[test]
fn imported_parameters_require_a_finite_rectangular_output_per_bias() {
    let model = Ridge::from_parts(vec![vec![2., 1.], vec![0., -3.]], vec![1., 4.]).unwrap();
    let x = Matrix::new(&[5., 3.], 2).unwrap();
    close(&model.predict(x).unwrap(), &[14., -5.]);
    assert!(model.predict(Matrix::new(&[1.], 1).unwrap()).is_err());
    for (weights, bias) in [
        (vec![], vec![]),
        (vec![vec![]], vec![0.]),
        (vec![vec![1.], vec![2., 3.]], vec![0., 1.]),
        (vec![vec![1.]], vec![0., 1.]),
        (vec![vec![f64::NAN]], vec![0.]),
        (vec![vec![1.]], vec![f64::INFINITY]),
    ] {
        assert!(Ridge::from_parts(weights, bias).is_err());
    }
}

#[test]
fn uncentered_solver_respects_cutoff_without_squaring_huge_singular_values() {
    let large = Matrix::new(&[1e155], 1).unwrap();
    let model = Ridge::fit(large, large, 0., false).unwrap();
    close(&model.coefficients()[0], &[1.]);
    close(model.intercept(), &[0.]);

    let wide = Matrix::new(&[3., 4., 0., 0., 0., 1e-16], 3).unwrap();
    let labels = Matrix::new(&[5., 1.], 1).unwrap();
    let model = Ridge::fit(wide, labels, 0., false).unwrap();
    close(&model.coefficients()[0], &[0.6, 0.8, 0.]);
    for alpha in [-1., f64::NAN, f64::INFINITY] {
        assert_eq!(
            Ridge::fit(wide, labels, alpha, false).unwrap_err().field,
            "alpha"
        );
    }
    assert!(Ridge::fit(wide, large, 1., true).is_err());
    assert!(Matrix::new(&[1., 2., 3.], 2).is_err());
    assert!(Matrix::new(&[f64::NAN], 1).is_err());
    assert!(Matrix::new(&[], 0).is_err());
}
