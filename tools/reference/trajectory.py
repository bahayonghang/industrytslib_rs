"""固定候选的离线参考。曲线、动作和评价行分开，不接入在线控制。"""

SCORE_OUTPUTS = {
    'history': 'normalized', 'coefficients': 'coefficient', 'prediction': 'normalized',
    'f': 'score', 'g': 'score', 'h': 'score', 'cv': 'score', 'work': 'exact',
}
TRACKING_OUTPUTS = {
    'target': 'trajectory', 'commanded': 'trajectory', 'effective': 'trajectory', 'proxy': 'trajectory',
    'tracking_error': 'normalized', 'iterations': 'exact', 'iteration_errors': 'normalized',
    'iteration_commands': 'trajectory', 'iteration_effective': 'trajectory', 'selected_iteration': 'exact',
    'invalid_command_ratio': 'normalized', 'hysteresis_flip_ratio': 'normalized',
    'direction_memory_breach_ratio': 'normalized', 'curve_penalty': 'score', 'hard_block_penalty': 'score',
    'soft_penalty': 'score', 'hard_threshold_pass': 'exact', 'reasons': 'exact', 'work': 'exact',
}
FIXED_TARGETS = ('one_step', 'two_mv', 'reversal', 'deadzone_boundary', 'deadzone_excess')


NURBS = 'direct:trajectory:nurbs'
FIXED = 'direct:trajectory:fixed_basis'
KEEP = 'direct:search:keep_last'
SMOOTH = 'direct:search:rule_smoothing'
TRACKING = 'direct:world:virtual_tracking'
SYNTHETIC_ONLY = {TRACKING: set(FIXED_TARGETS)}
_RULE = {
    **SCORE_OUTPUTS, 'candidate': 'trajectory', 'projected_curve': 'trajectory', 'scored_curve': 'trajectory',
    'step_delta': 'trajectory', 'violations': 'exact', 'status': 'exact', 'reasons': 'exact',
    'primary_reason': 'exact', 'hold_reason': 'exact', 'suggestion': 'trajectory',
    'baseline_prediction': 'normalized', 'score': 'score', 'costs': 'score', 'selected_index': 'exact',
    'feasible': 'exact', 'acceptable': 'exact', 'deployable': 'exact', 'upstream_masks': 'exact',
    'kpi_failures': 'exact', 'dispatched_cv_rate_cost': 'score', 'dispatched_cv_curvature_cost': 'score',
}
_CURVE = {
    **SCORE_OUTPUTS,
    'parameter_dim': 'exact', 'effective_parameter_dim': 'exact', 'degree': 'exact',
    'parameter_lower': 'trajectory', 'parameter_upper': 'trajectory', 'repaired_theta': 'trajectory',
    'control_points': 'trajectory', 'weights': 'coefficient', 'decoded_curve': 'trajectory',
    'geometry_feasible': 'exact', 'geometry_penalty': 'score', 'projection_penalty': 'score',
    'tail_stable': 'exact', 'projected_curve': 'trajectory', 'envelope_low': 'trajectory',
    'envelope_high': 'trajectory', 'block_ranges': 'exact', 'block_means': 'trajectory',
    'blocks': 'trajectory', 'scored_curve': 'trajectory', 'step_delta': 'trajectory',
    'violations': 'exact', 'dispatched_cv_rate_cost': 'score', 'dispatched_cv_curvature_cost': 'score',
    'status': 'exact', 'reasons': 'exact', 'primary_reason': 'exact', 'geometry_costs': 'score',
}
OUTPUTS = {
    NURBS: {**_CURVE, 'dispatched_curve': 'trajectory', 'dispatch_prediction': 'normalized',
            'dispatch_motion': 'score'},
    FIXED: _CURVE,
    KEEP: _RULE,
    SMOOTH: _RULE,
    TRACKING: TRACKING_OUTPUTS,
}


def _motion(curve, current, lower, upper, limits):
    import numpy as np
    from industrytslib.core.decision_agents.decision_agents_seq.world_model.reachability import (
        dispatched_cv_smoothness_costs,
    )

    deltas = np.diff(curve, axis=0, prepend=current[None, :])
    violations = []
    for kind, mask in (('amplitude', (curve < lower) | (curve > upper)), ('rate', np.abs(deltas) > limits)):
        for step, channel in np.argwhere(mask):
            violations.append([kind, int(step), int(channel)])
    return {
        'step_delta': deltas.tolist(), 'violations': violations,
        **dispatched_cv_smoothness_costs(curve=curve, anchor_point=current, step_limits=limits),
    }


def _decision(reasons, *, hold=False):
    from industrytslib.core.decision_agents.decision_agents_seq.world_model.gates import WorldModelGateMixin

    status = WorldModelGateMixin._resolve_decision_status(
        fallback_triggered=bool(reasons), blocking_gate=reasons[0] if reasons else None,
        deployable_count=int(not reasons), is_noop_dispatch=hold,
    )
    return {'status': status, 'reasons': reasons, 'primary_reason': reasons[0] if reasons else None}


def _curve(response, kind, *, stepped=False, terminal_hard=False):
    import numpy as np
    from industrytslib.core.decision_agents.decision_agents_seq.world_model.configuration import (
        WorldModelConfigurationMixin,
    )
    from industrytslib.core.decision_agents.decision_agents_seq.world_model.gates import WorldModelGateMixin
    from industrytslib.core.decision_agents.decision_agents_seq.world_model.parameterization.fixed_basis import (
        build_reference_parameterizer,
    )
    from industrytslib.core.decision_agents.decision_agents_seq.world_model.parameterization.nurbs import (
        NURBSParameterizationConfig,
    )
    from industrytslib.core.decision_agents.decision_agents_seq.world_model.reachability import (
        dispatched_cv_smoothness_costs,
    )

    current = np.array([-.5, -.25, 0., .25, .5])
    lower, upper = -np.ones(5), np.ones(5)
    rates = [.0625, .03125, .0625, .03125, .0625]
    config = dict(horizon=30, dispatch_steps=30, dispatch_mode='move_blocking', action_block_count=6,
                  aggregation_strategy='mean', n_control_points=6, degree=3, weight_lower=.5,
                  weight_upper=1.5, weight_normalization='geometric_mean_v1',
                  dispatch_history_band_per_var=[.75] * 5, dispatch_max_block_jump_per_var=rates,
                  control_point_rate_band_per_var=[.5] * 5, terminal_band_ratio=.25,
                  terminal_band_hard_kill=terminal_hard, max_step_delta_ratio=.25,
                  max_second_diff_ratio=.2, max_direction_changes_per_var=1)
    basis = build_reference_parameterizer(kind, NURBSParameterizationConfig(**config))
    names = [f'cv_{i}' for i in range(len(current))]
    envelope = {
        'defaults': {'baseline_window_points': 2, 'terminal_window_points': 5,
                     'terminal_final_band_ratio': .1, 'terminal_target_policy': 'candidate_terminal',
                     'projection_mode': 'clip_then_smooth'},
        'variables': [{'name': name, 'max_abs_delta_from_recent_mean': .375} for name in names],
    }
    direction = np.array([1., -1., 1., -1., -1.])
    history = [(current + direction * .125).tolist(), current.tolist()]
    offsets = np.array([1.75, .625, .6875, .71875, .75])[:basis.config.n_control_points - 1]
    free = current[:, None] + direction[:, None] * offsets
    # 前四路有意越界；留一路小幅动作，防止不同基函数经限速后退化成同一条评分曲线。
    free[-1] = [.45, .425, .4125, .40625, .4][:len(offsets)]
    theta = free.ravel()
    if kind == 'nurbs':
        weights = np.array([.25, .75, 1., 1.125, 1.25, 2.])
        # 换用不同的每路公共尺度；阶梯化之前的轨迹应保持不变。
        scales = [2., .5, 8., 4., .25] if stepped else [1.] * 5
        theta = np.concatenate((theta, np.stack([np.roll(weights, i) * s for i, s in enumerate(scales)]).ravel()))
    bounds = dict(current_point=current, lower_bounds=lower, upper_bounds=upper)
    lo, hi = basis.build_parameter_bounds(**bounds)
    repaired = basis.repair_theta(theta, lower_vector=lo, upper_vector=hi)
    decoded = basis.decode(repaired, **bounds)
    projected, audit = WorldModelConfigurationMixin()._project_decoded_reference_curve(
        decoded=decoded, **bounds, variable_names=names, replay_config={'reference_envelope': envelope},
        reference_context={'tracking_history_curve': history},
    )
    plan = basis.build_dispatch_plan(projected)
    geometry = basis._geometry_penalty_components(
        decoded.curve, current=current, lower=lower, upper=upper, control_points=decoded.control_points,
    )
    scored = plan.dense_curve
    application = {'mode': 'move_blocking'}
    extra = {}
    score = response.score(scored, current)
    if stepped:
        gates = WorldModelGateMixin()
        gates.applied_step_count = 3
        gates.applied_target_anchor = 'nurbs_terminal'
        application = {'mode': 'stepped', 'steps': gates.applied_step_count, 'target': gates.applied_target_anchor}
        extra = {
            'dispatched_curve': scored.tolist(), 'dispatch_prediction': score['prediction'],
            'dispatch_motion': dispatched_cv_smoothness_costs(curve=scored, anchor_point=current, step_limits=rates),
        }
        scored = gates._build_stepped_applied_curve(nurbs_reference_curve=scored, actual_current_point=current)
        first_work = score['work']
        score = response.score(scored, current)
        for key in ('model_calls', 'model_rows'):
            score['work'][key] += first_work[key]
        score['work']['recheck_rows'] = scored.size
    motion = _motion(scored, current, lower, upper, rates)
    reasons = [] if projected.geometry_feasible else ['geometry_infeasible']
    reasons.extend(dict.fromkeys(f'{kind}_exceeded' for kind, _, _ in motion['violations']))
    return {
        'inputs': {
            'kind': kind, 'config': config, 'application': application, 'theta': theta.tolist(),
            'current_point': current.tolist(),
            'lower_bounds': lower.tolist(), 'upper_bounds': upper.tolist(), 'variable_names': names,
            'reference_envelope': envelope, 'tracking_history_curve': history, 'response': response.inputs,
        },
        'outputs': {
            'parameter_dim': basis.parameter_dim(len(current)),
            'effective_parameter_dim': basis.effective_parameter_dim(len(current)), 'degree': basis.config.degree,
            'parameter_lower': lo.tolist(), 'parameter_upper': hi.tolist(), 'repaired_theta': repaired.tolist(),
            'control_points': decoded.control_points.tolist(), 'weights': decoded.weights.tolist(),
            'decoded_curve': decoded.full_curve.tolist(), 'geometry_feasible': bool(decoded.geometry_feasible),
            'geometry_penalty': decoded.geometry_penalty, 'projection_penalty': audit['reference_projection_penalty'],
            'envelope_low': audit['reference_envelope_low_map'], 'envelope_high': audit['reference_envelope_high_map'],
            'tail_stable': audit['reference_tail_stable_pass'], 'projected_curve': projected.curve.tolist(),
            'block_ranges': [list(pair) for pair in plan.block_ranges],
            'block_means': [projected.curve[a:b].mean(axis=0).tolist() for a, b in plan.block_ranges],
            'blocks': plan.block_reference.tolist(), 'scored_curve': scored.tolist(), 'geometry_costs': geometry,
            **motion, **score, **extra, **_decision(reasons),
        },
    }


def _rule(response, profile, branch):
    import numpy as np
    from trajectory_score import RuleDecision

    decision = RuleDecision()
    if branch == 'outside_bounds':
        current, lower, upper = np.array([.4, .6]), np.zeros(2), np.full(2, .5)
    else:
        current, lower, upper = np.array([-.5, .25]), -np.ones(2), np.ones(2)
    bounds = dict(current_point=current, lower_bounds=lower, upper_bounds=upper)
    rates = [.125 - 1e-6 if branch == 'first_jump' else .125, .125]
    history_band = [1., 1.]
    kpi = {'enabled': True, 'metrics': {
        f'response_{j}': dict(valid_min=-5., valid_max=5., max_step_jump=.25,
                              max_history_tail_jump=.09375 if branch == 'kpi_jump' else .25)
        for j in range(2)
    }}
    summary, scored, score, baseline = decision.evaluate(response, profile, bounds, rates, kpi, history_band, 30)
    candidate = summary.selected_candidate
    evaluation = summary.evaluations[0]
    metadata = evaluation.metadata
    # 规则臂直接评价原建议。包络只作诊断，不能偷偷用裁剪后的建议换掉评分输入。
    variables = ['cv_0', 'cv_1']
    envelope = {'defaults': {'terminal_window_points': 0},
                'variables': [{'name': name, 'max_abs_delta_from_recent_mean': band}
                              for name, band in zip(variables, history_band, strict=True)]}
    projected, audit = decision._project_reference_curve_with_envelope(
        **bounds, curve=np.broadcast_to(candidate, scored.shape), variable_names=variables,
        replay_config={'reference_envelope': envelope}, reference_context=None,
    )
    motion = _motion(scored, current, lower, upper, rates)
    reasons = list(dict.fromkeys(f'{kind}_exceeded' for kind, _, _ in motion['violations']))
    reasons.extend(metadata['candidate_blocking_reasons'])
    masks = [bool(mask[0]) for mask in (summary.feasible_mask, summary.acceptable_mask, summary.deployable_mask)]
    feasible, acceptable, deployable = [passed and not motion['violations'] for passed in masks]
    hold = deployable and np.array_equal(candidate, current)
    failures = [
        [metric, violation['step'], reason]
        for metric, detail in metadata['kpi_physical_details'].items()
        for violation in detail['violations'] for reason in violation['reasons']
    ]
    return {
        'inputs': {
            'profile': profile.label, 'decision_horizon': decision.decision_horizon,
            'current_point': current.tolist(), 'lower_bounds': lower.tolist(), 'upper_bounds': upper.tolist(),
            'rate_limits': rates, 'reference_envelope': envelope, 'projection_mode': 'diagnostic_only',
            'candidate_dtype': 'float32', 'kpi_physical_validity': kpi, 'response': response.inputs,
        },
        'outputs': {
            'candidate': candidate.tolist(), 'scored_curve': scored.tolist(), 'projected_curve': projected.tolist(),
            'selected_index': int(summary.selected_index), 'baseline_prediction': baseline,
            'score': float(summary.candidate_scores[0]), 'upstream_masks': masks, 'kpi_failures': failures,
            'costs': {
                'tracking': evaluation.tracking_cost, 'quality': evaluation.quality_risk,
                'movement': evaluation.smoothness_cost, 'reachability': evaluation.reachability_cost,
                'projection': audit['reference_projection_penalty'], 'kpi': metadata['kpi_physical_violation'],
                'profile_rate': evaluation.raw_metrics['dispatched_cv_rate_cost'],
                'profile_curvature': evaluation.raw_metrics['dispatched_cv_curvature_cost'],
            },
            'feasible': feasible, 'acceptable': acceptable, 'deployable': deployable,
            'hold_reason': profile.label if hold else None, 'suggestion': scored[0].tolist() if deployable else None,
            **score, **motion, **_decision(reasons, hold=hold),
        },
    }


def generate(values):
    from trajectory_score import CalibratedResponse, RuleDecision
    from trajectory_tracking import tracking

    response = CalibratedResponse(values)
    keep, smooth = RuleDecision()._resolve_paper_profiles({
        'comparison_modes': ['apc_nominal_keep_last', 'rule_based_smoothing'],
    })
    return {
        NURBS: {
            'move_blocking': _curve(response, 'nurbs'),
            'stepped': _curve(response, 'nurbs', stepped=True),
            'terminal_drift': _curve(response, 'nurbs', terminal_hard=True),
        },
        FIXED: {kind: _curve(response, kind) for kind in ('bspline', 'polynomial_d4', 'piecewise_linear')},
        KEEP: {name: _rule(response, keep, name) for name in ('nominal', 'outside_bounds')},
        SMOOTH: {name: _rule(response, smooth, name)
                 for name in ('nominal', 'outside_bounds', 'first_jump', 'kpi_jump')},
        TRACKING: {name: tracking(name, response) for name in (*FIXED_TARGETS, 'history_target')},
    }
