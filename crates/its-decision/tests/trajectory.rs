//! 独立单元测试：验证参数化、下发聚合、决策状态、标定 Ridge 响应与虚拟跟踪。

use its_decision::decision::{
    DecisionStatus, KpiMetricRule, KpiPhysicalConfig, RuleProfile, resolve_decision_status,
    validate_kpi_physical,
};
use its_decision::dispatch::{
    EnvelopeConfig, EnvelopeVariable, ViolationKind, build_dispatch_plan, build_stepped_curve,
    evaluate_motion, project_curve,
};
use its_decision::parameterization::{
    BasisKind, ParameterizationConfig, decode_curve, normalize_weights_geometric_mean_bounded,
};
use its_decision::tracking::{
    TrackingConfig, TrackingRequest, build_history_target, plan_virtual_tracking,
};

fn base_curve_config(terminal_hard: bool) -> ParameterizationConfig {
    ParameterizationConfig {
        horizon: 30,
        dispatch_steps: 30,
        dispatch_mode: "move_blocking".to_owned(),
        action_block_count: 6,
        aggregation_strategy: "mean".to_owned(),
        n_control_points: 6,
        degree: 3,
        weight_lower: 0.5,
        weight_upper: 1.5,
        weight_normalization: "geometric_mean_v1".to_owned(),
        dispatch_history_band_per_var: vec![0.75; 5],
        dispatch_max_block_jump_per_var: vec![0.0625, 0.03125, 0.0625, 0.03125, 0.0625],
        control_point_rate_band_per_var: vec![0.5; 5],
        terminal_band_ratio: 0.25,
        terminal_band_hard_kill: terminal_hard,
        max_step_delta_ratio: 0.25,
        max_second_diff_ratio: 0.2,
        max_direction_changes_per_var: 1,
    }
}

fn base_envelope() -> EnvelopeConfig {
    EnvelopeConfig {
        baseline_window_points: 2,
        terminal_window_points: 5,
        terminal_final_band_ratio: 0.1,
        terminal_target_policy: "candidate_terminal".to_owned(),
        projection_mode: "clip_then_smooth".to_owned(),
        variables: (0..5)
            .map(|i| EnvelopeVariable {
                name: format!("cv_{i}"),
                max_abs_delta_from_recent_mean: 0.375,
            })
            .collect(),
    }
}

fn sample_theta(kind: BasisKind, scales: &[f64]) -> Vec<f64> {
    let current = [-0.5_f64, -0.25, 0.0, 0.25, 0.5];
    let dir = [1.0_f64, -1.0, 1.0, -1.0, -1.0];
    let offsets = [1.75_f64, 0.625, 0.6875, 0.71875, 0.75];
    let free_cp = if kind == BasisKind::PolynomialD4 {
        4
    } else {
        5
    };
    let mut theta = Vec::new();
    for v in 0..4 {
        for &offset in &offsets[..free_cp] {
            theta.push(current[v] + dir[v] * offset);
        }
    }
    let last = [0.45_f64, 0.425, 0.4125, 0.40625, 0.4];
    theta.extend_from_slice(&last[..free_cp]);
    if kind == BasisKind::Nurbs {
        let base_w = [0.25_f64, 0.75, 1.0, 1.125, 1.25, 2.0];
        for (i, &s) in scales.iter().enumerate() {
            for j in 0..6 {
                let idx = (j + 6 - (i % 6)) % 6;
                theta.push(base_w[idx] * s);
            }
        }
    }
    theta
}

#[test]
fn nurbs_weight_normalization_and_scale_invariance() {
    let raw = [0.25_f64, 0.75, 1.0, 1.125, 1.25, 2.0];
    let w1 = normalize_weights_geometric_mean_bounded(&raw, 0.5, 1.5).unwrap();
    let scaled: Vec<f64> = raw.iter().map(|x| x * 4.0).collect();
    let w2 = normalize_weights_geometric_mean_bounded(&scaled, 0.5, 1.5).unwrap();
    let prod: f64 = w1.iter().product();
    assert!((prod - 1.0).abs() < 1e-12);
    for (&a, &b) in w1.iter().zip(&w2) {
        assert!((0.5..=1.5).contains(&a));
        assert!((a - b).abs() < 1e-12);
    }
}

#[test]
fn nurbs_and_fixed_basis_endpoints_and_step5() {
    let cfg = base_curve_config(false);
    let current = [-0.5_f64, -0.25, 0.0, 0.25, 0.5];
    let lower = [-1.0_f64; 5];
    let upper = [1.0_f64; 5];

    let nurbs = decode_curve(
        BasisKind::Nurbs,
        &cfg,
        &sample_theta(BasisKind::Nurbs, &[1.0; 5]),
        &current,
        &lower,
        &upper,
    )
    .unwrap();
    assert_eq!(nurbs.parameter_dim, 55);
    assert_eq!(nurbs.effective_parameter_dim, 50);
    assert_eq!(nurbs.degree, 3);
    assert!(nurbs.geometry_feasible);
    assert!(nurbs.tail_stable);
    assert!((nurbs.control_points[0][1] - 0.0).abs() < 1e-12);

    let rejected = decode_curve(
        BasisKind::Nurbs,
        &base_curve_config(true),
        &sample_theta(BasisKind::Nurbs, &[1.0; 5]),
        &current,
        &lower,
        &upper,
    )
    .unwrap();
    assert!(!rejected.geometry_feasible);

    for kind in [
        BasisKind::Bspline,
        BasisKind::PolynomialD4,
        BasisKind::PiecewiseLinear,
    ] {
        let dec = decode_curve(
            kind,
            &cfg,
            &sample_theta(kind, &[]),
            &current,
            &lower,
            &upper,
        )
        .unwrap();
        assert_eq!(dec.full_curve[0], current);
        let p = &dec.control_points[0];
        let expected_end: Vec<f64> = dec
            .control_points
            .iter()
            .map(|r| *r.last().unwrap())
            .collect();
        for (&a, &b) in dec.full_curve[30].iter().zip(&expected_end) {
            assert!((a - b).abs() < 1e-12);
        }
        let expected_s5 = match kind {
            BasisKind::Bspline => (12.0 * p[0] + 57.0 * p[1] + 25.0 * p[2] + 2.0 * p[3]) / 96.0,
            BasisKind::PiecewiseLinear => (p[0] + 5.0 * p[1]) / 6.0,
            BasisKind::PolynomialD4 => {
                let x = 2.0_f64 / 3.0;
                (0..5)
                    .map(|i| {
                        let basis: f64 = (0..5)
                            .filter(|&j| j != i)
                            .map(|j| (x - j as f64) / (i as f64 - j as f64))
                            .product();
                        p[i] * basis
                    })
                    .sum()
            }
            BasisKind::Nurbs => unreachable!(),
        };
        assert!((dec.full_curve[5][0] - expected_s5).abs() < 1e-11);
    }
}

#[test]
fn dispatch_projection_move_blocking_and_stepped_violations() {
    let cfg = base_curve_config(false);
    let current = [-0.5_f64, -0.25, 0.0, 0.25, 0.5];
    let dir = [1.0_f64, -1.0, 1.0, -1.0, -1.0];
    let hist = vec![
        (0..5).map(|i| current[i] + dir[i] * 0.125).collect(),
        current.to_vec(),
    ];
    let lower = [-1.0_f64; 5];
    let upper = [1.0_f64; 5];
    let dec = decode_curve(
        BasisKind::Nurbs,
        &cfg,
        &sample_theta(BasisKind::Nurbs, &[1.0; 5]),
        &current,
        &lower,
        &upper,
    )
    .unwrap();
    let proj = project_curve(
        &dec.curve,
        &lower,
        &upper,
        Some(&hist),
        &current,
        &base_envelope(),
    )
    .unwrap();
    let plan = build_dispatch_plan(&proj.curve, &current, &cfg).unwrap();
    assert_eq!(
        plan.block_ranges,
        vec![[0, 5], [5, 10], [10, 15], [15, 20], [20, 25], [25, 30]]
    );
    let mot = evaluate_motion(
        &plan.dense_curve,
        &current,
        &lower,
        &upper,
        &cfg.dispatch_max_block_jump_per_var,
    )
    .unwrap();
    assert!(mot.violations.is_empty());

    let stepped = build_stepped_curve(&plan.dense_curve, &current, 3, "nurbs_terminal").unwrap();
    let stepped_mot = evaluate_motion(
        &stepped,
        &current,
        &lower,
        &upper,
        &cfg.dispatch_max_block_jump_per_var,
    )
    .unwrap();
    assert!(
        stepped_mot
            .violations
            .iter()
            .any(|v| v.kind == ViolationKind::Rate && v.step == 0 && v.channel == 0)
    );
    assert!(
        stepped_mot
            .violations
            .iter()
            .any(|v| v.kind == ViolationKind::Rate && v.step == 10 && v.channel == 0)
    );
    assert!(
        stepped_mot
            .violations
            .iter()
            .any(|v| v.kind == ViolationKind::Rate && v.step == 20 && v.channel == 0)
    );
}

#[test]
fn decision_status_and_kpi_physical_validation() {
    assert_eq!(
        resolve_decision_status(&[], false),
        DecisionStatus::AcceptedAction
    );
    assert_eq!(
        resolve_decision_status(&[], true),
        DecisionStatus::AcceptedNoop
    );
    assert_eq!(
        resolve_decision_status(&["kpi_physical_invalid".to_owned()], false),
        DecisionStatus::NoDeployableCandidate
    );
    assert_eq!(
        RuleProfile::parse("apc_nominal_keep_last").unwrap(),
        RuleProfile::KeepLast
    );
    assert_eq!(
        RuleProfile::parse("rule_based_smoothing").unwrap(),
        RuleProfile::RuleSmoothing
    );

    let pred = vec![vec![-0.488_f64, 0.074]; 30];
    let baseline = [-0.613_f64, 0.137];
    let kpi = KpiPhysicalConfig {
        enabled: true,
        metrics: vec![
            KpiMetricRule {
                name: "response_0".to_owned(),
                valid_min: -5.0,
                valid_max: 5.0,
                max_step_jump: 0.25,
                max_history_tail_jump: 0.09375,
            },
            KpiMetricRule {
                name: "response_1".to_owned(),
                valid_min: -5.0,
                valid_max: 5.0,
                max_step_jump: 0.25,
                max_history_tail_jump: 0.09375,
            },
        ],
    };
    let (fails, cost) = validate_kpi_physical(&pred, &baseline, &kpi).unwrap();
    assert_eq!(fails.len(), 1);
    assert_eq!(fails[0].metric, "response_0");
    assert_eq!(fails[0].step, 0);
    assert_eq!(fails[0].reason, "history_tail_jump_exceeded");
    assert!((cost - 1.0 / 60.0).abs() < 1e-12);
}

#[test]
fn virtual_tracking_covers_deadzone_reversal_and_history_target() {
    let mut cfg = TrackingConfig {
        max_delta_ratio: 0.5,
        deadzone_ratio: 0.0,
        hysteresis_ratio: 0.03,
        direction_memory_ratio: 0.05,
        curve_penalty_weight: 1.0,
        curve_penalty_hard_threshold: 0.0,
        invalid_command_ratio_hard_threshold: 1.0,
        hysteresis_flip_hard_threshold: 0.0,
        direction_memory_breach_hard_threshold: 0.0,
        reachability_cost_hard_threshold: 0.5,
        variant: "full".to_owned(),
    };
    let one = plan_virtual_tracking(&TrackingRequest {
        config: cfg.clone(),
        current_cv: vec![0.1],
        current_mv: vec![0.1],
        cv_lower_bounds: vec![0.0],
        cv_upper_bounds: vec![1.0],
        mv_lower_bounds: vec![0.0],
        mv_upper_bounds: vec![1.0],
        cv_to_mv_matrix: vec![vec![1.0]],
        mv_to_cv_matrix: vec![vec![1.0]],
        reference_curve: vec![vec![0.8]],
    })
    .unwrap();
    assert_eq!(one.iterations, vec![4]);
    assert_eq!(one.selected_iteration, vec![1]);
    assert!((one.commanded[0][0] - 0.7215625).abs() < 1e-12);
    assert!((one.tracking_error[0][0] - 0.0784375).abs() < 1e-12);

    cfg.deadzone_ratio = 0.5;
    cfg.curve_penalty_weight = 2.0;
    cfg.curve_penalty_hard_threshold = 0.125;
    let dz_ok = plan_virtual_tracking(&TrackingRequest {
        config: cfg.clone(),
        current_cv: vec![0.0],
        current_mv: vec![0.0],
        cv_lower_bounds: vec![0.0],
        cv_upper_bounds: vec![1.0],
        mv_lower_bounds: vec![0.0],
        mv_upper_bounds: vec![1.0],
        cv_to_mv_matrix: vec![vec![1.0]],
        mv_to_cv_matrix: vec![vec![1.0]],
        reference_curve: vec![vec![0.125]],
    })
    .unwrap();
    assert!(dz_ok.hard_threshold_pass);
    assert_eq!(dz_ok.effective, vec![vec![0.0]]);
    assert!((dz_ok.invalid_command_ratio - 0.41875).abs() < 1e-12);

    cfg.curve_penalty_hard_threshold = 0.124999;
    let dz_fail = plan_virtual_tracking(&TrackingRequest {
        config: cfg,
        current_cv: vec![0.0],
        current_mv: vec![0.0],
        cv_lower_bounds: vec![0.0],
        cv_upper_bounds: vec![1.0],
        mv_lower_bounds: vec![0.0],
        mv_upper_bounds: vec![1.0],
        cv_to_mv_matrix: vec![vec![1.0]],
        mv_to_cv_matrix: vec![vec![1.0]],
        reference_curve: vec![vec![0.125]],
    })
    .unwrap();
    assert!(!dz_fail.hard_threshold_pass);
    assert!((dz_fail.hard_block_penalty - 1e-6).abs() < 1e-12);

    let rev = plan_virtual_tracking(&TrackingRequest {
        config: TrackingConfig {
            max_delta_ratio: 0.5,
            deadzone_ratio: 0.02,
            hysteresis_ratio: 0.03,
            direction_memory_ratio: 0.05,
            curve_penalty_weight: 1.0,
            curve_penalty_hard_threshold: 0.01,
            invalid_command_ratio_hard_threshold: 1.0,
            hysteresis_flip_hard_threshold: 0.0,
            direction_memory_breach_hard_threshold: 0.0,
            reachability_cost_hard_threshold: 0.5,
            variant: "full".to_owned(),
        },
        current_cv: vec![0.5],
        current_mv: vec![0.5],
        cv_lower_bounds: vec![0.0],
        cv_upper_bounds: vec![1.0],
        mv_lower_bounds: vec![0.0],
        mv_upper_bounds: vec![1.0],
        cv_to_mv_matrix: vec![vec![1.0]],
        mv_to_cv_matrix: vec![vec![1.0]],
        reference_curve: vec![vec![0.9], vec![0.1], vec![0.95], vec![0.15]],
    })
    .unwrap();
    assert!(!rev.hard_threshold_pass);
    assert!((rev.hysteresis_flip_ratio - 0.75).abs() < 1e-12);
    assert_eq!(rev.direction_memory_breach_ratio, 0.0);
    assert_eq!(rev.reasons, vec!["curve_penalty", "hysteresis_flip_ratio"]);

    let tgt = build_history_target(&[0.1], &[0.0, 2.0], 6).unwrap();
    assert_eq!(tgt.len(), 6);
    assert!((tgt[5][0] - 1.0 / (1.0 + (-1.0_f64).exp())).abs() < 1e-12);
}

#[cfg(feature = "ridge")]
#[test]
fn calibrated_response_uses_its_models_ridge() {
    use its_core::RunContext;
    use its_decision::decision::ResponseSpec;
    use its_decision::decision::calibrated::{CalibratedResponse, evaluate_rule_profile};

    let ctx = RunContext::new(1 << 20, None);
    let spec = ResponseSpec {
        history_samples: vec![0.0, 2.0],
        fit_range: [0, 2],
        history_index: 1,
        design: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        labels: vec![1.0, 2.0],
        alpha: 1.0,
        fit_intercept: false,
        solver: "svd".to_owned(),
        limit: 0.75,
        aim: 0.0,
        tolerance: 1.0,
    };
    let resp = CalibratedResponse::fit(&spec, &ctx).unwrap();
    assert!((resp.history() - 1.0).abs() < 1e-12);
    assert!((resp.coefficients()[0] - 0.5).abs() < 1e-12);
    assert!((resp.coefficients()[1] - 1.0).abs() < 1e-12);

    let env = EnvelopeConfig {
        baseline_window_points: 1,
        terminal_window_points: 0,
        terminal_final_band_ratio: 0.0,
        terminal_target_policy: "candidate_terminal".to_owned(),
        projection_mode: "diagnostic_only".to_owned(),
        variables: vec![
            EnvelopeVariable {
                name: "cv_0".to_owned(),
                max_abs_delta_from_recent_mean: 1.0,
            },
            EnvelopeVariable {
                name: "cv_1".to_owned(),
                max_abs_delta_from_recent_mean: 1.0,
            },
        ],
    };
    let kpi = KpiPhysicalConfig {
        enabled: true,
        metrics: (0..2)
            .map(|j| KpiMetricRule {
                name: format!("response_{j}"),
                valid_min: -5.0,
                valid_max: 5.0,
                max_step_jump: 0.25,
                max_history_tail_jump: 0.25,
            })
            .collect(),
    };
    let out = evaluate_rule_profile(
        RuleProfile::RuleSmoothing,
        30,
        &[-0.5, 0.25],
        &[-1.0, -1.0],
        &[1.0, 1.0],
        &[0.125, 0.125],
        &env,
        &kpi,
        &resp,
        &ctx,
    )
    .unwrap();
    assert_eq!(out.status, DecisionStatus::AcceptedAction);
    assert_eq!(out.candidate, vec![-0.375, 0.1875]);
    assert_eq!(out.score_output.work.model_calls, 2);
    assert_eq!(out.score_output.work.model_rows, 62);
    assert_eq!(out.score_output.work.baseline_rows, Some(2));
    assert_eq!(out.score_output.work.evolution_evaluations, Some(0));
    assert_eq!(out.score_output.work.generations, Some(0));
    assert!((out.score_output.prediction[0][0] - (0.5 - 0.375)).abs() < 1e-12);
}

#[cfg(feature = "ridge")]
#[test]
fn rule_profile_score_includes_nonzero_quality_cost() {
    use its_core::RunContext;
    use its_decision::decision::calibrated::{CalibratedResponse, evaluate_rule_profile};
    use its_decision::decision::{KpiMetricRule, KpiPhysicalConfig, ResponseSpec, RuleProfile};
    use its_decision::dispatch::{EnvelopeConfig, EnvelopeVariable};

    let ctx = RunContext::new(4 << 20, None);
    let spec = ResponseSpec {
        history_samples: (0..48).map(|i| i as f64).collect(),
        fit_range: [0, 48],
        history_index: 47,
        design: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        labels: vec![1.0, 2.0],
        alpha: 1.0,
        fit_intercept: false,
        solver: "svd".to_owned(),
        limit: 0.1,
        aim: 0.0,
        tolerance: 0.5,
    };
    let resp = CalibratedResponse::fit(&spec, &ctx).unwrap();
    let env = EnvelopeConfig {
        baseline_window_points: 1,
        terminal_window_points: 0,
        terminal_final_band_ratio: 0.0,
        terminal_target_policy: "candidate_terminal".to_owned(),
        projection_mode: "diagnostic_only".to_owned(),
        variables: vec![
            EnvelopeVariable {
                name: "cv_0".to_owned(),
                max_abs_delta_from_recent_mean: 1.0,
            },
            EnvelopeVariable {
                name: "cv_1".to_owned(),
                max_abs_delta_from_recent_mean: 1.0,
            },
        ],
    };
    let kpi = KpiPhysicalConfig {
        enabled: true,
        metrics: (0..2)
            .map(|j| KpiMetricRule {
                name: format!("response_{j}"),
                valid_min: -5.0,
                valid_max: 5.0,
                max_step_jump: 0.5,
                max_history_tail_jump: 0.5,
            })
            .collect(),
    };
    let out = evaluate_rule_profile(
        RuleProfile::KeepLast,
        4,
        &[0.4, 0.6],
        &[0.0, 0.0],
        &[1.0, 1.0],
        &[0.5, 0.5],
        &env,
        &kpi,
        &resp,
        &ctx,
    )
    .unwrap();
    assert!(out.costs.quality > 0.0);
    let expected = out.costs.tracking + out.costs.quality + out.costs.reachability;
    assert!((out.score - expected).abs() < 1e-15);
}
