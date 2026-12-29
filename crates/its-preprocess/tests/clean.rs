use its_preprocess::{CleanPlan, CleanStep, Mode, Transform};

#[test]
fn online_median_after_forward_fill_matches_stream_without_future_rows() {
    let mut steps = vec![
        CleanStep::Causal(Transform::ForwardFill { limit: Some(1) }),
        CleanStep::Median {
            window_size: 4,
            center: false,
            min_periods: None,
        },
    ];
    let plan = CleanPlan::new(Mode::Online, steps.clone()).unwrap();
    let input = vec![Some(9.), Some(3.), None, Some(7.), Some(5.), None, None];
    let expected = vec![None, None, None, Some(5.), Some(4.), Some(5.), None];
    let mut stream = plan.stream().unwrap();
    for (&value, &median) in input.iter().zip(&expected) {
        assert_eq!(stream.update(value).unwrap(), median);
    }
    let mut changed = input.clone();
    changed[5..].fill(Some(-999.));
    assert_eq!(
        &plan.run(None, changed).unwrap().values[..5],
        &expected[..5]
    );
    assert_eq!(plan.run(None, input).unwrap().values, expected);
    steps.push(CleanStep::Median {
        window_size: 3,
        center: true,
        min_periods: None,
    });
    assert!(CleanPlan::new(Mode::Online, steps).is_err());
}

#[test]
fn quantiles_keep_full_window_alignment_even_with_min_periods() {
    use its_preprocess::Interpolation::*;
    let step = |center, interpolation| CleanStep::Quantile {
        window_size: 4,
        center,
        min_periods: Some(2),
        quantile: 0.25,
        interpolation,
    };
    let input = vec![Some(12.), Some(4.), Some(0.), Some(8.), None];
    for (method, value) in [
        (Linear, 3.),
        (Higher, 4.),
        (Nearest, 4.),
        (Lower, 0.),
        (Midpoint, 2.),
        (Equiprobable, 0.),
    ] {
        let plan = CleanPlan::new(Mode::Online, vec![step(false, method)]).unwrap();
        let out = plan.run(None, input.clone()).unwrap();
        assert_eq!(out.values, [None, None, None, Some(value), None]);
    }
    let plan = CleanPlan::new(Mode::Offline, vec![step(true, Higher)]).unwrap();
    assert_eq!(
        plan.run(None, input).unwrap().values,
        [None, None, Some(4.), None, None]
    );
    assert!(plan.stream().is_err());
    assert!(CleanPlan::new(Mode::Online, vec![step(true, Higher)]).is_err());
}

#[test]
fn detectors_preserve_the_signal_and_report_scores_at_each_step() {
    let steps = vec![
        CleanStep::Iqr { iqr_factor: 1.5 },
        CleanStep::ZScore { threshold: 2. },
    ];
    for step in &steps {
        assert!(CleanPlan::new(Mode::Online, vec![step.clone()]).is_err());
    }
    let plan = CleanPlan::new(Mode::Offline, steps).unwrap();
    let input = [-4., -3., 0., 0., 1., 2., 2., 5., 6.].map(Some);
    let out = plan.run(None, input.to_vec()).unwrap();
    assert_eq!(out.values, input);
    assert_eq!(
        out.detections[0].flags,
        [true, false, false, false, false, false, false, false, true]
    );
    assert_eq!(
        out.detections[0].scores,
        [0.5, 0., 0., 0., 0., 0., 0., 0., 0.5]
    );
    let mut boundary = [-2., 0., 0., 0., 0., 0., 0., 2.].map(Some).to_vec();
    boundary.push(None);
    let out = plan.run(None, boundary).unwrap();
    assert_eq!(out.detections[0].scores, [0.; 9]);
    let z = &out.detections[1];
    assert_eq!(z.step, 1);
    assert_eq!(z.flags, [false; 9]);
    assert_eq!(z.scores[0], 2.);
    assert!(z.scores[8].is_nan());
    let out = plan.run(None, vec![Some(7.); 6]).unwrap();
    assert_eq!(out.detections[1].scores, [0.; 6]);
}

#[test]
fn linear_distinguishes_elapsed_time_from_row_and_keeps_boundary_kind() {
    use its_preprocess::Direction::*;
    let step = |consider_trend, limit_direction, limit| CleanStep::Linear {
        missing_threshold: 1.,
        consider_trend,
        limit_direction,
        limit,
    };
    let input = vec![None, Some(2.), None, None, Some(8.), None];
    let row = CleanPlan::new(Mode::Offline, vec![step(false, Both, None)]).unwrap();
    let time = CleanPlan::new(Mode::Offline, vec![step(true, Both, None)]).unwrap();
    assert_eq!(
        row.run(None, input.clone()).unwrap().values,
        [None, Some(2.), Some(4.), Some(6.), Some(8.), None]
    );
    let out = time.run(Some(&[0, 1, 2, 6, 7, 8]), input.clone()).unwrap();
    assert_eq!(&out.values[1..5], &[Some(2.), Some(3.), Some(7.), Some(8.)]);
    assert!(out.values[0].unwrap().is_nan() && out.values[5].unwrap().is_nan());
    assert!(time.run(None, input.clone()).is_err());
    for step in [
        step(true, Forward, None),
        step(false, Backward, None),
        step(false, Both, None),
    ] {
        assert!(CleanPlan::new(Mode::Online, vec![step]).is_err());
    }
    let limited = CleanPlan::new(Mode::Offline, vec![step(false, Forward, Some(1))]).unwrap();
    let out = limited.run(None, input).unwrap();
    assert_eq!(out.values[2], Some(2.));
    assert!(out.values[3].unwrap().is_nan());
}

#[test]
fn spline_extrapolates_but_never_overwrites_observations() {
    let step = CleanStep::ImputeSpline {
        missing_threshold: 1.,
        consider_trend: true,
        degree: 3,
        smoothing_factor: Some(0.),
    };
    assert!(CleanPlan::new(Mode::Online, vec![step.clone()]).is_err());
    let plan = CleanPlan::new(Mode::Offline, vec![step]).unwrap();
    let input = vec![None, Some(1.), Some(8.), None, Some(64.), Some(125.), None];
    let out = plan
        .run(Some(&[0, 1, 2, 3, 4, 5, 7]), input.clone())
        .unwrap();
    for (i, expected) in [0., 1., 8., 27., 64., 125., 343.].iter().enumerate() {
        assert!((out.values[i].unwrap() - expected).abs() < 1e-10);
        if input[i].is_some() {
            assert_eq!(out.values[i], input[i]);
        }
    }
    let short = &input[..4];
    assert_eq!(
        plan.run(Some(&[0, 1, 2, 3]), short.to_vec())
            .unwrap()
            .values,
        short
    );
}

#[test]
fn smoothing_spline_keeps_gaps_and_fits_only_valid_points() {
    let step = |degree, s| CleanStep::SmoothSpline {
        degree,
        smoothing_factor: Some(s),
    };
    assert!(CleanPlan::new(Mode::Online, vec![step(3, 4.)]).is_err());
    assert!(CleanPlan::new(Mode::Offline, vec![step(6, 0.)]).is_err());
    let input = vec![Some(0.), Some(2.), None, Some(2.), Some(0.)];
    let plan = CleanPlan::new(Mode::Offline, vec![step(1, 8.)]).unwrap();
    let out = plan.run(None, input).unwrap();
    assert!(out.values[2].unwrap().is_nan());
    for i in [0, 1, 3, 4] {
        assert!((out.values[i].unwrap() - 1.).abs() < 1e-12);
    }
    let input = [0., 2., 3., 4., 2., 0., 0.].map(Some);
    for degree in 1..=5 {
        let plan = CleanPlan::new(Mode::Offline, vec![step(degree, 0.)]).unwrap();
        let out = plan.run(None, input.to_vec()).unwrap();
        for (a, b) in out.values.iter().zip(input) {
            assert!((a.unwrap() - b.unwrap()).abs() < 1e-11, "{degree}");
        }
    }
}

#[test]
fn gaussian_uses_original_distances_without_filling_nulls() {
    let step = CleanStep::GaussianKernel { bandwidth: 1. };
    assert!(CleanPlan::new(Mode::Online, vec![step.clone()]).is_err());
    assert!(
        CleanPlan::new(
            Mode::Offline,
            vec![CleanStep::GaussianKernel { bandwidth: 0. }]
        )
        .is_err()
    );
    let plan = CleanPlan::new(Mode::Offline, vec![step]).unwrap();
    let out = plan
        .run(None, vec![Some(0.), None, Some(1.), Some(0.)])
        .unwrap();
    assert!(out.values[1].unwrap().is_nan());
    let near = (-2_f64).exp();
    let far = (-4.5_f64).exp();
    assert!((out.values[0].unwrap() - near / (1. + near + far)).abs() < 1e-13);
    let short = plan.run(None, vec![None, Some(1.), Some(9.)]).unwrap();
    assert_eq!(&short.values[1..], &[Some(1.), Some(9.)]);
}

#[test]
fn loess_is_a_tricube_average_not_local_regression() {
    let step = CleanStep::Loess {
        frac: 0.1,
        it: 3,
        delta: 0.,
    };
    assert!(CleanPlan::new(Mode::Online, vec![step.clone()]).is_err());
    let plan = CleanPlan::new(Mode::Offline, vec![step]).unwrap();
    let input = vec![
        Some(1.),
        Some(3.),
        Some(5.),
        None,
        None,
        None,
        None,
        Some(42.),
    ];
    let out = plan.run(None, input).unwrap();
    // 端点距离为 0、1、2，权重为 1、343/512、0。
    assert!((out.values[0].unwrap() - 1541. / 855.).abs() < 1e-12);
    assert_eq!(out.values[3], Some(5.));
    assert_eq!(out.values[4], Some(0.));
    assert_eq!(out.values[7], Some(42.));
    let tied = plan.run(None, vec![Some(2.), None, Some(8.)]).unwrap();
    assert_eq!(tied.values[1], Some(2.));
}

#[test]
fn savgol_fits_endpoints_and_splits_contiguous_runs() {
    use its_preprocess::Boundary;
    let filter = |window_length, polyorder, mode| CleanStep::SavitzkyGolay {
        window_length,
        polyorder,
        mode,
    };
    let step = filter(5, 2, Boundary::Interp);
    assert!(CleanPlan::new(Mode::Online, vec![step.clone()]).is_err());
    for bad in [
        filter(4, 2, Boundary::Interp),
        filter(5, 5, Boundary::Interp),
    ] {
        assert!(CleanPlan::new(Mode::Offline, vec![bad]).is_err());
    }
    let plan = CleanPlan::new(Mode::Offline, vec![step]).unwrap();
    let out = plan
        .run(
            None,
            vec![
                Some(7.),
                None,
                Some(0.),
                Some(0.),
                Some(35.),
                Some(0.),
                Some(0.),
            ],
        )
        .unwrap();
    assert!(out.values[0].unwrap().is_nan() && out.values[1].unwrap().is_nan());
    for (actual, expected) in out.values[2..].iter().zip([-3., 12., 17., 12., -3.]) {
        assert!((actual.unwrap() - expected).abs() < 1e-12);
    }
    let short = plan.run(None, vec![Some(7.), None, Some(8.)]).unwrap();
    assert_eq!(short.values[0], Some(7.));
    assert!(short.values[1].unwrap().is_nan());
    for (mode, expected) in [
        (Boundary::Mirror, 5.),
        (Boundary::Nearest, 4.),
        (Boundary::Constant, 3.),
        (Boundary::Wrap, 6.),
    ] {
        let plan = CleanPlan::new(Mode::Offline, vec![filter(3, 1, mode)]).unwrap();
        let out = plan.run(None, vec![Some(3.), Some(6.), Some(9.)]).unwrap();
        assert!((out.values[0].unwrap() - expected).abs() < 1e-12);
    }
}

#[test]
fn row_forward_uses_null_only_and_forbids_global_threshold_online() {
    let step = |missing_threshold| CleanStep::Linear {
        missing_threshold,
        consider_trend: false,
        limit_direction: its_preprocess::Direction::Forward,
        limit: None,
    };
    assert!(CleanPlan::new(Mode::Online, vec![step(0.5)]).is_err());
    let plan = CleanPlan::new(Mode::Online, vec![step(1.)]).unwrap();
    let mut stream = plan.stream().unwrap();
    assert_eq!(stream.update(None).unwrap(), None);
    assert_eq!(stream.update(Some(2.)).unwrap(), Some(2.));
    assert!(stream.update(Some(f64::NAN)).unwrap().unwrap().is_nan());
    assert!(stream.update(None).unwrap().unwrap().is_nan());
    let steps: Vec<CleanStep> =
        serde_json::from_slice(&serde_json::to_vec(plan.steps()).unwrap()).unwrap();
    assert_eq!(steps, plan.steps());
    let plan = CleanPlan::new(Mode::Offline, vec![step(0.5)]).unwrap();
    let sparse = vec![Some(2.), None, None];
    assert_eq!(plan.run(None, sparse.clone()).unwrap().values, sparse);
}
