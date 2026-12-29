use its_preprocess::{ColumnState, Point, Transform};

fn reload(state: &ColumnState) -> ColumnState {
    serde_json::from_slice(&serde_json::to_vec(state).unwrap()).unwrap()
}

#[test]
fn forward_fill_keeps_original_mask_and_gap_across_chunks() {
    let data = [None, None, Some(0.0), None, None, None, Some(8.75), None];
    for limit in [Some(2), None] {
        let transform = Transform::ForwardFill { limit };
        let mut state = ColumnState::new(transform.clone()).unwrap();
        let mut points = Vec::new();
        for chunk in data.chunks(4) {
            points.extend(chunk.iter().map(|&x| state.update(x).unwrap()));
            state = reload(&state);
        }
        let missing = Point {
            value: None,
            original_missing: true,
            filled: false,
        };
        let zero = Point {
            value: Some(0.0),
            original_missing: true,
            filled: true,
        };
        assert_eq!(
            points,
            [
                missing,
                missing,
                Point {
                    original_missing: false,
                    filled: false,
                    ..zero
                },
                zero,
                zero,
                if limit.is_some() { missing } else { zero },
                Point {
                    value: Some(8.75),
                    original_missing: false,
                    filled: false
                },
                Point {
                    value: Some(8.75),
                    original_missing: true,
                    filled: true
                }
            ]
        );
        assert_eq!(state.transform(), &transform);
        // 新工况段没有上一段可供填补的历史。
        assert_eq!(
            ColumnState::new(transform).unwrap().update(None).unwrap(),
            missing
        );
    }
}

#[test]
fn rejects_nonfinite_observations_and_incompatible_checkpoints() {
    let mut state = ColumnState::new(Transform::ForwardFill { limit: Some(1) }).unwrap();
    state.update(Some(17.0)).unwrap();
    for bad in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert!(state.update(Some(bad)).is_err());
    }
    assert_eq!(state.update(None).unwrap().value, Some(17.0));
    let mut saved = serde_json::to_value(&state).unwrap();
    saved["version"] = 999.into();
    assert!(serde_json::from_value::<ColumnState>(saved).is_err());
}

fn run(
    transform: Transform,
    data: &[Option<f64>],
    chunk: usize,
) -> (Vec<Option<f64>>, ColumnState) {
    let mut state = ColumnState::new(transform).unwrap();
    let mut output = Vec::new();
    for block in data.chunks(chunk) {
        for &value in block {
            let point = state.update(value).unwrap();
            assert_eq!(point.original_missing, value.is_none());
            assert!(!point.filled);
            output.push(point.value);
        }
        state = reload(&state);
    }
    (output, state)
}

#[test]
fn difference_uses_each_order_then_the_seasonal_lag() {
    let data = [1., 2., 5., 10., 19., 21., 34.].map(Some);
    for (order, period, suffix, expected) in [
        (
            1,
            None,
            "_diff_1",
            [
                None,
                Some(1.),
                Some(3.),
                Some(5.),
                Some(9.),
                Some(2.),
                Some(13.),
            ],
        ),
        (
            2,
            None,
            "_diff_2",
            [
                None,
                None,
                Some(2.),
                Some(2.),
                Some(4.),
                Some(-7.),
                Some(11.),
            ],
        ),
        (
            2,
            Some(1),
            "_diff_2_seasonal_1",
            [
                None,
                None,
                Some(2.),
                Some(2.),
                Some(4.),
                Some(-7.),
                Some(11.),
            ],
        ),
        (
            2,
            Some(3),
            "_diff_2_seasonal_3",
            [None, None, None, None, None, Some(-9.), Some(9.)],
        ),
    ] {
        let transform = Transform::Difference {
            order,
            seasonal_periods: period,
        };
        for chunk in 1..=data.len() {
            let (values, state) = run(transform.clone(), &data, chunk);
            assert_eq!(values, expected);
            let info = state.difference_info("x").unwrap();
            assert_eq!(info.differenced_column, format!("x{suffix}"));
            assert_eq!(info.original_length, 7);
            assert_eq!(info.differenced_length, expected.iter().flatten().count());
            assert_eq!(info.lost_observations, 7 - info.differenced_length);
            assert_eq!(info.seasonal_periods, period);
        }
    }
}

#[test]
fn difference_counts_missing_pairs_and_rejects_auto() {
    let transform = Transform::Difference {
        order: 1,
        seasonal_periods: None,
    };
    let (values, state) = run(transform, &[Some(1.), None, Some(4.), Some(8.)], 2);
    assert_eq!(values, [None, None, None, Some(4.)]);
    assert_eq!(state.difference_info("x").unwrap().lost_observations, 3);
    let err = ColumnState::new(Transform::AutoDifference).unwrap_err();
    assert_eq!(err.code, "unsupported_preprocess");
    assert!(
        ColumnState::new(Transform::Difference {
            order: 1,
            seasonal_periods: Some(0)
        })
        .is_err()
    );
}

#[test]
fn rolling_means_require_complete_windows_and_use_oldest_weight_first() {
    let data = [
        Some(1.),
        Some(2.),
        Some(6.),
        Some(4.),
        None,
        Some(2.),
        Some(1.),
        Some(0.),
    ];
    for (transform, expected) in [
        (
            Transform::Simple { window: 3 },
            [None, None, Some(3.), Some(4.), None, None, None, Some(1.)],
        ),
        (
            Transform::Weighted {
                weights: vec![1., 1., 2.],
            },
            [
                None,
                None,
                Some(3.75),
                Some(4.),
                None,
                None,
                None,
                Some(0.75),
            ],
        ),
    ] {
        for chunk in 1..=data.len() {
            assert_eq!(run(transform.clone(), &data, chunk).0, expected);
        }
    }
}

#[test]
fn expired_large_values_cannot_affect_a_reloaded_window() {
    let data = [2_f64.powi(120), 2_f64.powi(60), 1., 1.].map(Some);
    for chunk in 1..=4 {
        let (values, _) = run(Transform::Simple { window: 2 }, &data, chunk);
        assert_eq!(values[3], Some(1.));
    }
}

#[test]
fn cancellation_in_the_window_does_not_depend_on_the_stream_start() {
    let a = 2_f64.powi(120);
    let b = 2_f64.powi(60);
    let readings = [0., a, b, 1., -b, -a].map(Some);
    for start in 0..=1 {
        for chunk in 1..=6 {
            let (out, _) = run(Transform::Simple { window: 5 }, &readings[start..], chunk);
            assert_eq!(out.last(), Some(&Some(0.2)));
        }
    }
}

#[test]
fn restoring_a_cancelled_sum_does_not_overflow_on_a_partial_window() {
    let a = 2_f64.powi(1023);
    let values = [-a, a, a, -a, -a].map(Some);
    for chunk in 1..=5 {
        let (out, _) = run(Transform::Simple { window: 4 }, &values, chunk);
        assert_eq!(out, [None, None, None, Some(0.), Some(0.)]);
    }
}

#[test]
fn a_rejected_mean_does_not_consume_the_oldest_value() {
    let mut state = ColumnState::new(Transform::Simple { window: 2 }).unwrap();
    state.update(Some(f64::MAX)).unwrap();
    assert!(state.update(Some(f64::MAX)).is_err());
    assert_eq!(state.update(Some(-f64::MAX)).unwrap().value, Some(0.));
}

#[test]
fn exponential_mean_accounts_for_missing_intervals_and_adjustment() {
    let data = [None, Some(2.), Some(6.), None, Some(10.)];
    for (adjust, second, last) in [(true, 14. / 3., 94. / 11.), (false, 4., 8.)] {
        let transform = Transform::Exponential { alpha: 0.5, adjust };
        let (full, _) = run(transform.clone(), &data, 5);
        assert_eq!(full[..4], [None, Some(2.), Some(second), None]);
        assert!((full[4].unwrap() - last).abs() < 1e-14);
        assert_eq!(full, run(transform, &data, 1).0);
    }
}

#[test]
fn invalid_smoothing_cannot_start_or_replace_history() {
    for transform in [
        Transform::Simple { window: 0 },
        Transform::Weighted { weights: vec![] },
        Transform::Weighted {
            weights: vec![0., 0.],
        },
        Transform::Weighted {
            weights: vec![1., f64::NAN],
        },
        Transform::Exponential {
            alpha: 0.,
            adjust: false,
        },
        Transform::Exponential {
            alpha: 1.1,
            adjust: true,
        },
    ] {
        assert!(ColumnState::new(transform).is_err());
    }
    let (_, state) = run(Transform::Simple { window: 3 }, &[Some(2.), Some(8.)], 2);
    let mut checkpoint = serde_json::to_value(&state).unwrap();
    checkpoint["transform"] = serde_json::to_value(Transform::ForwardFill { limit: None }).unwrap();
    assert!(serde_json::from_value::<ColumnState>(checkpoint).is_err());
}

#[test]
fn arithmetic_failure_does_not_advance_the_stream() {
    let mut state = ColumnState::new(Transform::Difference {
        order: 2,
        seasonal_periods: None,
    })
    .unwrap();
    state.update(Some(-f64::MAX)).unwrap();
    state.update(Some(0.)).unwrap();
    assert!(state.update(Some(-f64::MAX)).is_err());
    assert_eq!(state.update(Some(0.)).unwrap().value, Some(-f64::MAX));
    assert_eq!(state.difference_info("x").unwrap().original_length, 3);
}
