"""固定代理矩阵；保留原版跟踪器每一步选中结果及内部试探。"""

from dataclasses import asdict

import numpy as np
from industrytslib.core.decision_agents.decision_agents_seq.world_model.reachability import (
    ReachabilityConfig, WorldModelReachabilityProxy,
)


class _TrackingTrace(WorldModelReachabilityProxy):
    def __init__(self, config):
        super().__init__(config)
        self.steps = []
        self._previous = None

    def _apply_command_constraints(self, **kwargs):
        result = super()._apply_command_constraints(**kwargs)
        # 原版仅在提交新时间步时更新上一次生效增量，步内多次试探共享它。
        previous = kwargs['previous_eff_delta']
        if not self.steps or previous is not self._previous:
            self.steps.append([])
            self._previous = previous
        self.steps[-1].append(result[:2])
        return result


def tracking(branch, response):
    config = ReachabilityConfig(max_delta_ratio=.5, deadzone_ratio=0.)
    current_cv, current_mv, target = [.1], [.1], [[.8]]
    forward, inverse = [[1.]], [[1.]]
    if branch in ('two_mv', 'history_target'):
        current_mv = [.3, .5]
        forward, inverse = [[1.], [.5]], [[.5, .5]]
        target = [[.2], [.4], [.6]]
        config.curve_penalty_hard_threshold = .2
    elif branch == 'reversal':
        current_cv, current_mv = [.5], [.5]
        target = [[.9], [.1], [.95], [.15]]
        config.deadzone_ratio = .02
        config.curve_penalty_hard_threshold = .01
    elif branch in ('deadzone_boundary', 'deadzone_excess'):
        current_cv, current_mv, target = [0.], [0.], [[.125]]
        config.deadzone_ratio = .5
        config.curve_penalty_weight = 2.
        config.curve_penalty_hard_threshold = .125 if branch == 'deadzone_boundary' else .124999
    inputs = dict(current_cv=current_cv, current_mv=current_mv, cv_lower_bounds=[0.], cv_upper_bounds=[1.],
                  mv_lower_bounds=[0.] * len(current_mv), mv_upper_bounds=[1.] * len(current_mv),
                  cv_to_mv_matrix=forward, mv_to_cv_matrix=inverse)
    arrays = {key: np.asarray(value) for key, value in inputs.items()}
    inputs['config'] = asdict(config)
    if branch == 'history_target':
        # 用同一可见历史冻结目标，扰动未来验证/测试段不能改变当前跟踪。
        inputs['history_samples'] = response.inputs['history_samples']
        inputs['target_policy'] = 'linear_from_current_to_sigmoid_last_standardized'
        inputs['horizon'] = 6
        terminal = 1. / (1. + np.exp(-response.history))
        curve = np.linspace(current_cv, [terminal], inputs['horizon'] + 1)[1:]
    else:
        inputs['reference_curve'] = target
        curve = np.asarray(target)
    proxy = _TrackingTrace(config)
    plan = proxy.plan_virtual_tracking(reference_curve=curve, **arrays)
    span = arrays['cv_upper_bounds'] - arrays['cv_lower_bounds']
    commands, effective, errors, selected = [], [], [], []
    previous_mv, previous_cv = arrays['current_mv'], arrays['current_cv']
    for step, (trials, chosen_mv, chosen_cv) in enumerate(zip(proxy.steps, plan.u_eff_seq, plan.y_proxy_seq, strict=True)):
        cmd, eff = np.asarray(trials).transpose(1, 0, 2)
        # 根据实际试探的生效量独立复核代理响应；选中量及硬软门均来自原件。
        predictions = np.clip(previous_cv + (eff - previous_mv) @ arrays['mv_to_cv_matrix'].T,
                              arrays['cv_lower_bounds'], arrays['cv_upper_bounds'])
        index = next(i for i in range(len(trials)) if np.array_equal(eff[i], chosen_mv)
                     and np.array_equal(cmd[i], plan.u_cmd_seq[step]))
        np.testing.assert_allclose(predictions[index], chosen_cv, rtol=1e-12, atol=1e-12)
        commands.append(cmd.tolist())
        effective.append(eff.tolist())
        errors.append((np.abs(predictions - curve[step]) / span).tolist())
        selected.append(index)
        previous_mv, previous_cv = chosen_mv, chosen_cv
    reasons = [name for name, threshold in (
        ('curve_penalty', config.curve_penalty_hard_threshold),
        ('invalid_command_ratio', config.invalid_command_ratio_hard_threshold),
        ('hysteresis_flip_ratio', config.hysteresis_flip_hard_threshold),
        ('direction_memory_breach_ratio', config.direction_memory_breach_hard_threshold),
    ) if getattr(plan, name) > threshold]
    return {'inputs': inputs, 'outputs': {
        'target': curve.tolist(), 'commanded': plan.u_cmd_seq.tolist(), 'effective': plan.u_eff_seq.tolist(),
        'proxy': plan.y_proxy_seq.tolist(), 'tracking_error': (np.abs(plan.y_proxy_seq - curve) / span).tolist(),
        'iterations': [len(step) for step in proxy.steps], 'iteration_errors': errors,
        'iteration_commands': commands, 'iteration_effective': effective, 'selected_iteration': selected,
        'work': {'proxy_rows': sum(map(len, proxy.steps)), 'steps': len(curve)},
        'reasons': reasons if not plan.feasible else [], **plan.metrics(),
    }}
