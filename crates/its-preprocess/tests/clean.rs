use its_core::RunContext;
use its_preprocess::{CleanPlan, CleanStep, Mode, Transform};
use std::time::Instant;

fn context() -> RunContext {
    RunContext::new(1 << 20, None)
}

#[test]
fn filled_mask_survives_warmup_and_differs_from_observed_values() {
    let steps = vec![
        CleanStep::Causal(Transform::ForwardFill { limit: Some(1) }),
        CleanStep::Causal(Transform::Simple { window: 3 }),
    ];
    let input = [Some(2.), None, None, Some(2.), Some(2.), Some(2.)];
    let missing = [false, true, true, false, false, false];
    let filled = [false, true, false, false, false, false];
    let expected = [None, None, None, None, None, Some(2.)];
    for mode in [Mode::Online, Mode::Offline] {
        let plan = CleanPlan::new(mode, steps.clone()).unwrap();
        let result = plan.run(&context(), None, input.to_vec()).unwrap();
        assert_eq!(result.original_missing(), missing);
        assert_eq!(result.filled(), filled);
        assert_eq!(result.values(), expected);
        if mode == Mode::Online {
            let mut stream = plan.stream(&context()).unwrap();
            for (i, value) in input.into_iter().enumerate() {
                let point = stream.update(value).unwrap();
                assert_eq!(point.original_missing, missing[i]);
                assert_eq!(point.filled, filled[i]);
                assert_eq!(point.value, expected[i]);
            }
        }
    }
}

#[test]
fn cleaning_charges_held_buffers_and_releases_scratch_and_cancelled_history() {
    let plan = CleanPlan::new(
        Mode::Offline,
        vec![
            CleanStep::Loess {
                frac: 1.,
                it: 0,
                delta: 0.,
            },
            CleanStep::ZScore { threshold: 2. },
        ],
    )
    .unwrap();
    let input = vec![Some(4.); 32];
    let run = |ctx: &RunContext| plan.run(ctx, None, input.clone());
    let ctx = context();
    let result = run(&ctx).unwrap();
    let held = ctx.used_bytes();
    assert_eq!(
        held,
        size_of_val(result.values())
            + size_of_val(result.original_missing())
            + size_of_val(result.filled())
            + size_of_val(result.detections())
            + size_of_val(result.detections()[0].scores.as_slice())
            + size_of_val(result.detections()[0].flags.as_slice())
    );
    assert!(ctx.peak_bytes() > held);
    drop(result);
    assert_eq!(ctx.used_bytes(), 0);
    let small = RunContext::new(held, None);
    assert_eq!(run(&small).unwrap_err().code, "resource_exhausted");
    assert_eq!(small.used_bytes(), 0);
    let expired = RunContext::new(1 << 20, Some(Instant::now()));
    assert_eq!(run(&expired).unwrap_err().code, "deadline_exceeded");
    let online = CleanPlan::new(Mode::Online, vec![limited_forward()]).unwrap();
    assert!(online.stream(&RunContext::new(1, None)).is_err());
    let mut stream = online.stream(&ctx).unwrap();
    stream.update(Some(2.)).unwrap();
    assert!(ctx.used_bytes() > 0);
    ctx.cancel();
    assert_eq!(stream.update(None).unwrap_err().code, "cancelled");
    assert_eq!(ctx.used_bytes(), 0);
    assert_eq!(run(&ctx).unwrap_err().code, "cancelled");
    assert!(online.stream(&ctx).is_err());
}

#[test]
fn smoothing_overflow_is_not_a_missing_sample() {
    let step = CleanStep::GaussianKernel { bandwidth: 1. };
    let plan = CleanPlan::new(Mode::Offline, vec![step]).unwrap();
    let ctx = context();
    let err = plan.run(&ctx, None, vec![Some(f64::MAX); 3]).unwrap_err();
    assert_eq!(err.code, "invalid_preprocess");
    assert_eq!(ctx.used_bytes(), 0);
}

fn limited_forward() -> CleanStep {
    CleanStep::Linear {
        missing_threshold: 1.,
        consider_trend: false,
        limit_direction: its_preprocess::Direction::Forward,
        limit: Some(1),
    }
}

#[test]
fn rejected_difference_keeps_the_last_accepted_forward_fill() {
    let plan = CleanPlan::new(
        Mode::Online,
        vec![
            CleanStep::Linear {
                missing_threshold: 1.,
                consider_trend: false,
                limit_direction: its_preprocess::Direction::Forward,
                limit: None,
            },
            CleanStep::Causal(Transform::Difference {
                order: 1,
                seasonal_periods: None,
            }),
        ],
    )
    .unwrap();
    let mut stream = plan.stream(&context()).unwrap();
    assert_eq!(stream.update(Some(-f64::MAX)).unwrap().value, None);
    assert_eq!(
        stream.update(Some(f64::MAX)).unwrap_err().code,
        "invalid_preprocess"
    );
    let next = stream.update(None).unwrap();
    assert_eq!(next.value, Some(0.));
    assert!(next.original_missing && next.filled);
    assert_eq!(stream.update(Some(0.)).unwrap().value, Some(f64::MAX));
}

#[test]
fn rejected_difference_does_not_evict_the_oldest_rolling_sample() {
    let plan = CleanPlan::new(
        Mode::Online,
        vec![
            CleanStep::Median {
                window_size: 3,
                center: false,
                min_periods: None,
            },
            CleanStep::Causal(Transform::Difference {
                order: 1,
                seasonal_periods: None,
            }),
        ],
    )
    .unwrap();
    let ctx = context();
    let mut stream = plan.stream(&ctx).unwrap();
    let held = ctx.used_bytes();
    for value in [-f64::MAX, -f64::MAX, f64::MAX] {
        assert_eq!(stream.update(Some(value)).unwrap().value, None);
    }
    // 接受的窗口仍是 [-MAX, -MAX, MAX]，下一行移入 -MAX 后中位数不变。
    assert_eq!(
        stream.update(Some(f64::MAX)).unwrap_err().field,
        "difference"
    );
    assert_eq!(stream.update(Some(-f64::MAX)).unwrap().value, Some(0.));
    assert_eq!(stream.update(Some(0.)).unwrap().value, Some(f64::MAX));
    assert_eq!(ctx.used_bytes(), held);
    assert_eq!(ctx.peak_bytes(), held);
    ctx.cancel();
    assert_eq!(stream.update(None).unwrap_err().code, "cancelled");
    assert_eq!(ctx.used_bytes(), 0);
    assert_eq!(stream.update(None).unwrap_err().code, "cancelled");
}

#[test]
fn rejected_second_difference_preserves_the_average_and_both_difference_levels() {
    let max = f64::MAX;
    for (average, prefix, rejected, expected) in [
        (Transform::Simple { window: 2 }, [max, 0., -max], max, max),
        (
            Transform::Weighted {
                weights: vec![1., 1.],
            },
            [max, 0., -max],
            max,
            max,
        ),
        (
            Transform::Exponential {
                alpha: 0.5,
                adjust: false,
            },
            [0., 0., max],
            -max,
            -0.75 * max,
        ),
    ] {
        let plan = CleanPlan::new(
            Mode::Online,
            vec![
                CleanStep::Causal(average),
                CleanStep::Causal(Transform::Difference {
                    order: 2,
                    seasonal_periods: None,
                }),
            ],
        )
        .unwrap();
        let mut stream = plan.stream(&context()).unwrap();
        for value in prefix {
            stream.update(Some(value)).unwrap();
        }
        assert_eq!(
            stream.update(Some(rejected)).unwrap_err().field,
            "difference"
        );
        assert_eq!(stream.update(Some(0.)).unwrap().value, Some(expected));
    }
}

#[test]
fn rejected_row_keeps_the_seasonal_lag_and_the_previous_level() {
    let plan = CleanPlan::new(
        Mode::Online,
        vec![
            CleanStep::Causal(Transform::Difference {
                order: 1,
                seasonal_periods: Some(2),
            }),
            CleanStep::Causal(Transform::Difference {
                order: 1,
                seasonal_periods: None,
            }),
        ],
    )
    .unwrap();
    let mut stream = plan.stream(&context()).unwrap();
    for value in [0., 0., 0., f64::MAX] {
        assert_eq!(stream.update(Some(value)).unwrap().value, None);
    }
    assert_eq!(stream.update(Some(0.)).unwrap_err().field, "difference");
    // 排除被拒的行后，季节差分依次为 MAX、0、-MAX。
    for _ in 0..2 {
        assert_eq!(
            stream.update(Some(f64::MAX)).unwrap().value,
            Some(-f64::MAX)
        );
    }
}

#[test]
fn limited_forward_keeps_nan_windows_distinct_from_warmup() {
    let steps = vec![
        limited_forward(),
        CleanStep::Causal(Transform::Simple { window: 2 }),
    ];
    let input = [None, Some(2.), None, None, Some(8.), Some(10.)];
    let check = |values: &[Option<f64>]| {
        assert_eq!(values[0], None);
        for i in [1, 3, 4] {
            assert!(values[i].unwrap().is_nan());
        }
        assert_eq!(values[2], Some(2.));
        assert_eq!(values[5], Some(9.));
    };
    for mode in [Mode::Online, Mode::Offline] {
        let plan = CleanPlan::new(mode, steps.clone()).unwrap();
        check(plan.run(&context(), None, input.to_vec()).unwrap().values());
        if mode == Mode::Online {
            let mut stream = plan.stream(&context()).unwrap();
            check(&input.map(|x| stream.update(x).unwrap().value));
        }
    }
}

#[test]
fn nan_from_limited_fill_propagates_through_each_causal_transform() {
    let input = [None, Some(2.), None, None, Some(8.), Some(10.)];
    for (transform, first, last) in [
        (
            Transform::Difference {
                order: 1,
                seasonal_periods: None,
            },
            Some(0.),
            Some(2.),
        ),
        (
            Transform::Weighted {
                weights: vec![1., 2.],
            },
            Some(2.),
            Some(9.333333333333332),
        ),
        (
            Transform::Exponential {
                alpha: 0.5,
                adjust: true,
            },
            None,
            None,
        ),
    ] {
        let steps = vec![limited_forward(), CleanStep::Causal(transform)];
        let plan = CleanPlan::new(Mode::Online, steps).unwrap();
        let result = plan.run(&context(), None, input.to_vec()).unwrap();
        let mut stream = plan.stream(&context()).unwrap();
        for (i, value) in input.into_iter().enumerate() {
            let point = stream.update(value).unwrap();
            assert_eq!(point.original_missing, value.is_none());
            assert_eq!(point.filled, i == 2);
            assert_eq!(result.filled()[i], point.filled);
            assert_eq!(result.original_missing()[i], point.original_missing);
            for actual in [point.value, result.values()[i]] {
                match i {
                    0 if first.is_some() => assert_eq!(actual, None),
                    2 if first.is_some() => assert_eq!(actual, first),
                    5 if last.is_some() => assert_eq!(actual, last),
                    _ => assert!(actual.unwrap().is_nan()),
                }
            }
        }
    }
}

#[test]
fn limited_fill_preserves_float_missing_and_does_not_report_a_nan_fill() {
    let plan = CleanPlan::new(Mode::Online, vec![limited_forward()]).unwrap();
    let mut stream = plan.stream(&context()).unwrap();
    for input in [None, Some(2.), Some(f64::NAN), None, None] {
        let point = stream.update(input).unwrap();
        assert!(!point.filled);
        if input == Some(2.) {
            assert!(!point.original_missing);
            assert_eq!(point.value, input);
        } else {
            assert!(point.original_missing);
            assert!(point.value.unwrap().is_nan());
        }
    }
    let plan = CleanPlan::new(
        Mode::Online,
        vec![CleanStep::Causal(Transform::Simple { window: 2 })],
    )
    .unwrap();
    let mut stream = plan.stream(&context()).unwrap();
    assert!(stream.update(Some(f64::NAN)).is_err());
    assert!(plan.run(&context(), None, vec![Some(f64::NAN)]).is_err());
}

#[test]
fn batch_charges_input_capacity_and_stream_reserves_all_windows() {
    let step = CleanStep::Median {
        window_size: 128,
        center: false,
        min_periods: None,
    };
    let one = CleanPlan::new(Mode::Online, vec![step.clone()]).unwrap();
    let two = CleanPlan::new(Mode::Online, vec![step.clone(), step]).unwrap();
    let ctx = context();
    let stream = one.stream(&ctx).unwrap();
    let one_history = ctx.used_bytes();
    drop(stream);
    assert_eq!(ctx.used_bytes(), 0);
    let small = RunContext::new(one_history, None);
    assert!(two.stream(&small).is_err());
    assert_eq!(small.used_bytes(), 0);
    let mut input = Vec::with_capacity(1024);
    input.push(Some(2.));
    let small = RunContext::new(1024, None);
    let err = one.run(&small, None, input).unwrap_err();
    assert_eq!(err.code, "resource_exhausted");
    let result = one.run(&small, None, vec![Some(2.)]).unwrap();
    assert_eq!(result.values(), [None]);
}

#[test]
fn zscore_matches_numpy_reduction_for_decimal_constants() {
    let plan = CleanPlan::new(Mode::Offline, vec![CleanStep::ZScore { threshold: 0.5 }]).unwrap();
    // 4.0.1 对压紧后的有限观测做 NumPy 归约，舍入后并非所有常数列的标准差都为零。
    for (n, score) in [(9, 0.), (6, 1.), (12, 1.), (16, 0.), (128, 1.), (129, 1.)] {
        let out = plan.run(&context(), None, vec![Some(0.1); n]).unwrap();
        assert_eq!(out.detections()[0].scores, vec![score; n], "{n}");
        assert_eq!(out.detections()[0].flags, vec![score > 0.5; n], "{n}");
    }
}

#[test]
fn median_of_opposite_finite_extremes_is_zero() {
    let step = CleanStep::Median {
        window_size: 2,
        center: false,
        min_periods: None,
    };
    let plan = CleanPlan::new(Mode::Online, vec![step]).unwrap();
    let out = plan
        .run(&context(), None, vec![Some(-f64::MAX), Some(f64::MAX)])
        .unwrap();
    assert_eq!(out.values(), [None, Some(0.)]);
}

#[test]
fn linear_interpolation_handles_opposite_finite_extremes() {
    for consider_trend in [false, true] {
        let step = CleanStep::Linear {
            missing_threshold: 1.,
            consider_trend,
            limit_direction: its_preprocess::Direction::Both,
            limit: None,
        };
        let plan = CleanPlan::new(Mode::Offline, vec![step]).unwrap();
        let input = vec![Some(-f64::MAX), None, Some(f64::MAX)];
        let out = plan.run(&context(), Some(&[0, 1, 2]), input).unwrap();
        assert_eq!(out.values()[1], Some(0.));
    }
}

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
    let mut stream = plan.stream(&context()).unwrap();
    for (&value, &median) in input.iter().zip(&expected) {
        assert_eq!(stream.update(value).unwrap().value, median);
    }
    let mut changed = input.clone();
    changed[5..].fill(Some(-999.));
    assert_eq!(
        &plan.run(&context(), None, changed).unwrap().values()[..5],
        &expected[..5]
    );
    assert_eq!(
        plan.run(&context(), None, input).unwrap().values(),
        expected
    );
    steps.push(CleanStep::Median {
        window_size: 3,
        center: true,
        min_periods: None,
    });
    assert!(CleanPlan::new(Mode::Online, steps).is_err());
}

#[test]
fn rolling_marks_the_output_time_only_when_a_missing_value_becomes_finite() {
    let steps = |center| {
        [
            CleanStep::Median {
                window_size: 3,
                center,
                min_periods: None,
            },
            CleanStep::Quantile {
                window_size: 3,
                center,
                min_periods: None,
                quantile: 0.25,
                interpolation: its_preprocess::Interpolation::Higher,
            },
        ]
    };
    for nan in [Some(f64::NAN), Some(-f64::NAN)] {
        for step in steps(false) {
            let plan = CleanPlan::new(Mode::Online, vec![step]).unwrap();
            let input = [Some(1.), Some(2.), nan, Some(3.), None, nan];
            let batch = plan.run(&context(), None, input.to_vec()).unwrap();
            assert_eq!(
                batch.values(),
                &[None, None, Some(2.), Some(3.), None, None]
            );
            assert_eq!(batch.filled(), &[false, false, true, false, false, false]);
            let mut stream = plan.stream(&context()).unwrap();
            for (i, value) in input.into_iter().enumerate() {
                let point = stream.update(value).unwrap();
                assert_eq!(point.value, batch.values()[i]);
                assert_eq!(point.filled, batch.filled()[i]);
                assert_eq!(point.original_missing, batch.original_missing()[i]);
            }
        }
        for step in steps(true) {
            let plan = CleanPlan::new(Mode::Offline, vec![step]).unwrap();
            let input = vec![Some(1.), nan, Some(2.), Some(3.), nan];
            let out = plan.run(&context(), None, input).unwrap();
            assert_eq!(out.values(), &[None, Some(2.), Some(3.), Some(3.), None]);
            assert_eq!(out.original_missing(), &[false, true, false, false, true]);
            assert_eq!(out.filled(), &[false, true, false, false, false]);
        }
    }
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
        let out = plan.run(&context(), None, input.clone()).unwrap();
        assert_eq!(out.values(), [None, None, None, Some(value), None]);
    }
    let plan = CleanPlan::new(Mode::Offline, vec![step(true, Higher)]).unwrap();
    assert_eq!(
        plan.run(&context(), None, input).unwrap().values(),
        [None, None, Some(4.), None, None]
    );
    assert!(plan.stream(&context()).is_err());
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
    let out = plan.run(&context(), None, input.to_vec()).unwrap();
    assert_eq!(out.values(), input);
    assert_eq!(
        out.detections()[0].flags,
        [true, false, false, false, false, false, false, false, true]
    );
    assert_eq!(
        out.detections()[0].scores,
        [0.5, 0., 0., 0., 0., 0., 0., 0., 0.5]
    );
    let mut boundary = [-2., 0., 0., 0., 0., 0., 0., 2.].map(Some).to_vec();
    boundary.push(None);
    let out = plan.run(&context(), None, boundary).unwrap();
    assert_eq!(out.detections()[0].scores, [0.; 9]);
    let z = &out.detections()[1];
    assert_eq!(z.step, 1);
    assert_eq!(z.flags, [false; 9]);
    assert_eq!(z.scores[0], 2.);
    assert!(z.scores[8].is_nan());
    let out = plan.run(&context(), None, vec![Some(7.); 6]).unwrap();
    assert_eq!(out.detections()[1].scores, [0.; 6]);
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
        row.run(&context(), None, input.clone()).unwrap().values(),
        [None, Some(2.), Some(4.), Some(6.), Some(8.), None]
    );
    let out = time
        .run(&context(), Some(&[0, 1, 2, 6, 7, 8]), input.clone())
        .unwrap();
    assert_eq!(
        &out.values()[1..5],
        &[Some(2.), Some(3.), Some(7.), Some(8.)]
    );
    assert!(out.values()[0].unwrap().is_nan() && out.values()[5].unwrap().is_nan());
    assert_eq!(
        out.original_missing(),
        [true, false, true, true, false, true]
    );
    assert_eq!(out.filled(), [false, false, true, true, false, false]);
    assert!(time.run(&context(), None, input.clone()).is_err());
    // 后一步按时刻插值，不得把同一份坐标用于前一步的按行插值。
    let mixed = CleanPlan::new(
        Mode::Offline,
        vec![step(false, Both, None), step(true, Both, None)],
    )
    .unwrap();
    let result = mixed
        .run(&context(), Some(&[0, 1, 3]), vec![Some(0.), None, Some(9.)])
        .unwrap();
    assert_eq!(result.values()[1], Some(4.5));
    for step in [
        step(true, Forward, None),
        step(false, Backward, None),
        step(false, Both, None),
    ] {
        assert!(CleanPlan::new(Mode::Online, vec![step]).is_err());
    }
    let limited = CleanPlan::new(Mode::Offline, vec![step(false, Forward, Some(1))]).unwrap();
    let out = limited.run(&context(), None, input).unwrap();
    assert_eq!(out.values()[2], Some(2.));
    assert!(out.values()[3].unwrap().is_nan());
}

fn time_interpolators() -> [CleanStep; 2] {
    [
        CleanStep::Linear {
            missing_threshold: 1.,
            consider_trend: true,
            limit_direction: its_preprocess::Direction::Both,
            limit: None,
        },
        CleanStep::ImputeSpline {
            missing_threshold: 1.,
            consider_trend: true,
            degree: 1,
            smoothing_factor: Some(0.),
        },
    ]
}

#[test]
fn interior_ticks_near_a_finite_extreme_do_not_overflow_when_the_span_rounds() {
    let r = 3_i64 << 54;
    let [_, spline] = time_interpolators();
    let plan = CleanPlan::new(Mode::Offline, vec![spline]).unwrap();
    for sign in [1., -1.] {
        let near = sign * f64::MAX;
        let mut times = [-r, -4, -3, r];
        let mut values = vec![Some(near), Some(near), None, Some(-sign)];
        for index in [2, 1] {
            // 间距 r+4 舍入到 r，但一格权重不足以使结果离开最近的有限端点。
            let out = plan.run(&context(), Some(&times), values.clone()).unwrap();
            assert_eq!(out.values()[index], Some(near));
            assert!(out.filled()[index]);
            times = times.map(|t| -t);
            times.reverse();
            values.reverse();
        }
    }
}

#[test]
fn spline_keeps_adjacent_extrapolations_when_both_distances_round() {
    // 两点确定 y = s - 1 - t，最后两刻须分开。
    let s = 1_i64 << 54;
    let [_, spline] = time_interpolators();
    let plan = CleanPlan::new(Mode::Offline, vec![spline]).unwrap();
    let out = plan
        .run(
            &context(),
            Some(&[0, 1, 3, s - 1, s]),
            vec![None, Some((s - 2) as f64), Some((s - 4) as f64), None, None],
        )
        .unwrap();
    assert_eq!(&out.values()[3..], &[Some(0.), Some(-1.)]);
    assert_eq!(out.filled(), [true, false, false, true, true]);
}

#[test]
fn extrapolated_zero_keeps_both_product_remainders_in_either_direction() {
    // y = (4h - t) / 5。反转时间轴后在左侧求同一零点。
    let h = 1_i64 << 53;
    let [_, spline] = time_interpolators();
    let plan = CleanPlan::new(Mode::Offline, vec![spline]).unwrap();
    for direction in [1, -1] {
        let mut times = [-4 * h, -h + 5, -h + 70, 4 * h];
        let mut values = vec![None, Some((h - 1) as f64), Some((h - 14) as f64), None];
        if direction < 0 {
            times = times.map(|t| -t);
            times.reverse();
            values.reverse();
        }
        let out = plan.run(&context(), Some(&times), values).unwrap();
        let end = if direction > 0 { 3 } else { 0 };
        assert_eq!(out.values()[end], Some(0.));
        assert!(out.filled()[end]);
    }
}

#[test]
fn long_gap_keeps_neighboring_ticks_distinct_across_zero() {
    let a = 3_i64 << 51;
    let times = [0, a + 1, a + 2, 2 * a];
    for step in time_interpolators() {
        let plan = CleanPlan::new(Mode::Offline, vec![step]).unwrap();
        let values = vec![Some(-(a as f64)), None, None, Some(a as f64)];
        let out = plan.run(&context(), Some(&times), values).unwrap();
        assert_eq!(out.filled(), [false, true, true, false]);
        assert_eq!(&out.values()[1..3], &[Some(1.), Some(2.)]);
    }
}

#[test]
fn long_gap_preserves_the_remainder_of_the_opposite_distance() {
    // 跨度、查询坐标都能精确表示，但跨度减 1 不能。直线 y = (span + 1)x - span。
    let span = 1_i64 << 54;
    let s = span as f64;
    for step in time_interpolators() {
        let plan = CleanPlan::new(Mode::Offline, vec![step]).unwrap();
        let out = plan
            .run(
                &context(),
                Some(&[0, 1, span]),
                vec![Some(-s), None, Some(s * s)],
            )
            .unwrap();
        assert_eq!(out.values()[1], Some(1.));
    }
}

#[test]
fn long_gap_weights_preserve_a_single_tick_at_either_end() {
    let span = 3_i64 << 51;
    let height = span as f64;
    let [linear, spline] = time_interpolators();
    let ctx = context();
    let fill = |step, t, left, right| {
        let out = CleanPlan::new(Mode::Offline, vec![step])
            .unwrap()
            .run(
                &ctx,
                Some(&[0, t, span]),
                vec![Some(left), None, Some(right)],
            )
            .unwrap();
        assert_eq!(out.filled(), [false, true, false]);
        out.values()[1].unwrap()
    };
    for (t, left, right) in [(span - 1, height, 0.), (1, 0., height)] {
        assert_eq!(
            [
                fill(linear.clone(), t, left, right),
                fill(spline.clone(), t, left, right)
            ],
            [1., 1.]
        );
    }
    for step in [linear, spline.clone()] {
        assert_eq!(fill(step, span / 2, -f64::MAX, f64::MAX), 0.);
    }
    let extrapolated = CleanPlan::new(Mode::Offline, vec![spline])
        .unwrap()
        .run(
            &ctx,
            Some(&[0, span, span + 1]),
            vec![Some(height), Some(0.), None],
        )
        .unwrap();
    assert_eq!(extrapolated.values()[2], Some(-1.));
}

#[test]
fn time_interpolation_does_not_merge_distinct_integer_ticks() {
    let spline = CleanStep::ImputeSpline {
        missing_threshold: 1.,
        consider_trend: true,
        degree: 1,
        smoothing_factor: Some(0.),
    };
    let plan = CleanPlan::new(Mode::Offline, vec![spline]).unwrap();
    let large = 1_i64 << 53;
    let input = vec![Some(0.), Some(0.), None, Some(2.)];
    let ctx = context();
    for times in [
        [0, large, large + 1, large + 2],
        [i64::MAX - 4, i64::MAX - 2, i64::MAX - 1, i64::MAX],
        [i64::MIN, i64::MIN + 2, i64::MIN + 3, i64::MIN + 4],
    ] {
        let out = plan.run(&ctx, Some(&times), input.clone()).unwrap();
        assert_eq!(out.values()[2], Some(1.));
        assert_eq!(out.filled(), [false, false, true, false]);
    }
    let err = plan
        .run(
            &ctx,
            Some(&[i64::MIN, i64::MAX - 2, i64::MAX - 1, i64::MAX]),
            input,
        )
        .err()
        .unwrap();
    assert_eq!(err.field, "times");
    let linear = CleanPlan::new(
        Mode::Offline,
        vec![CleanStep::Linear {
            missing_threshold: 1.,
            consider_trend: true,
            limit_direction: its_preprocess::Direction::Both,
            limit: None,
        }],
    )
    .unwrap();
    let err = linear
        .run(
            &ctx,
            Some(&[i64::MIN, i64::MAX - 1, i64::MAX]),
            vec![Some(0.), None, Some(2.)],
        )
        .err()
        .unwrap();
    assert_eq!(err.field, "times");
    assert_eq!(ctx.used_bytes(), 0);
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
        .run(&context(), Some(&[0, 1, 2, 3, 4, 5, 7]), input.clone())
        .unwrap();
    for (i, expected) in [0., 1., 8., 27., 64., 125., 343.].iter().enumerate() {
        assert_eq!(out.filled()[i], input[i].is_none());
        assert!((out.values()[i].unwrap() - expected).abs() < 1e-10);
        if input[i].is_some() {
            assert_eq!(out.values()[i], input[i]);
        }
    }
    let short = &input[..4];
    assert_eq!(
        plan.run(&context(), Some(&[0, 1, 2, 3]), short.to_vec())
            .unwrap()
            .values(),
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
    let out = plan.run(&context(), None, input).unwrap();
    assert!(out.values()[2].unwrap().is_nan());
    for i in [0, 1, 3, 4] {
        assert!((out.values()[i].unwrap() - 1.).abs() < 1e-12);
    }
    let input = [0., 2., 3., 4., 2., 0., 0.].map(Some);
    for degree in 1..=5 {
        let plan = CleanPlan::new(Mode::Offline, vec![step(degree, 0.)]).unwrap();
        let out = plan.run(&context(), None, input.to_vec()).unwrap();
        for (a, b) in out.values().iter().zip(input) {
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
        .run(&context(), None, vec![Some(0.), None, Some(1.), Some(0.)])
        .unwrap();
    assert!(out.values()[1].unwrap().is_nan());
    let near = (-2_f64).exp();
    let far = (-4.5_f64).exp();
    assert!((out.values()[0].unwrap() - near / (1. + near + far)).abs() < 1e-13);
    let short = plan
        .run(&context(), None, vec![None, Some(1.), Some(9.)])
        .unwrap();
    assert_eq!(&short.values()[1..], &[Some(1.), Some(9.)]);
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
    let out = plan.run(&context(), None, input).unwrap();
    // 端点距离为 0、1、2，权重为 1、343/512、0。
    assert!((out.values()[0].unwrap() - 1541. / 855.).abs() < 1e-12);
    assert_eq!(out.values()[3], Some(5.));
    assert_eq!(out.values()[4], Some(0.));
    assert_eq!(out.values()[7], Some(42.));
    let tied = plan
        .run(&context(), None, vec![Some(2.), None, Some(8.)])
        .unwrap();
    assert_eq!(tied.values()[1], Some(2.));
    assert_eq!(tied.filled(), &[false, true, false]);
    let isolated = plan
        .run(&context(), None, vec![Some(f64::NAN), None])
        .unwrap();
    assert_eq!(isolated.values(), &[Some(0.), Some(0.)]);
    assert_eq!(isolated.filled(), &[true, true]);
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
            &context(),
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
    assert!(out.values()[0].unwrap().is_nan() && out.values()[1].unwrap().is_nan());
    for (actual, expected) in out.values()[2..].iter().zip([-3., 12., 17., 12., -3.]) {
        assert!((actual.unwrap() - expected).abs() < 1e-12);
    }
    let short = plan
        .run(&context(), None, vec![Some(7.), None, Some(8.)])
        .unwrap();
    assert_eq!(short.values()[0], Some(7.));
    assert!(short.values()[1].unwrap().is_nan());
    for (mode, expected) in [
        (Boundary::Mirror, 5.),
        (Boundary::Nearest, 4.),
        (Boundary::Constant, 3.),
        (Boundary::Wrap, 6.),
    ] {
        let plan = CleanPlan::new(Mode::Offline, vec![filter(3, 1, mode)]).unwrap();
        let out = plan
            .run(&context(), None, vec![Some(3.), Some(6.), Some(9.)])
            .unwrap();
        assert!((out.values()[0].unwrap() - expected).abs() < 1e-12);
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
    let mut stream = plan.stream(&context()).unwrap();
    assert_eq!(stream.update(None).unwrap().value, None);
    assert_eq!(stream.update(Some(2.)).unwrap().value, Some(2.));
    assert!(
        stream
            .update(Some(f64::NAN))
            .unwrap()
            .value
            .unwrap()
            .is_nan()
    );
    assert!(stream.update(None).unwrap().value.unwrap().is_nan());
    let steps: Vec<CleanStep> =
        serde_json::from_slice(&serde_json::to_vec(plan.steps()).unwrap()).unwrap();
    assert_eq!(steps, plan.steps());
    let plan = CleanPlan::new(Mode::Offline, vec![step(0.5)]).unwrap();
    let sparse = vec![Some(2.), None, None];
    assert_eq!(
        plan.run(&context(), None, sparse.clone()).unwrap().values(),
        sparse
    );
}
