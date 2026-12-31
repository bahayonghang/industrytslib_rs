"""4.0.1 PG-MOEA/D-IEpsilon 偏好搜索（#30）的 CPU 参考采集（跨语言自包含输入）。"""

import numpy as np


_ID = 'direct:search:pg_moead_iepsilon'
_FREE_SEEDS = (401, 402, 403, 404, 405)

# 随机统计协议分支不绑定确定性逐元素容差，单独由 casebook_cpu3.STOCHASTIC 管理。
OUTPUTS = {
    _ID: {
        'uniform_truncated_3d': 'direction',
        'corners_dedup_dirs': 'direction',
        'guided_dirs': 'direction',
        'guided_sources': 'exact',
        'neighbors': 'exact',
        'normalized_weights': 'coefficient',
        'invalid_prob_error': 'exact',
        'invalid_method_error': 'exact',
        'invalid_weights_error': 'exact',
        'invalid_nobj_error': 'exact',
        'single_seed_thetas': 'trajectory',
        'cycle_seeds_thetas': 'trajectory',
        'theta_box_thetas': 'trajectory',
        'memory_thetas': 'trajectory',
        'shifted_memory_count': 'exact',
        'band_lower': 'trajectory',
        'band_upper': 'trajectory',
        'shared_init_thetas': 'trajectory',
        'shared_init_mismatch_error': 'exact',
        'neighbor_index': 'exact',
        'children_objectives': 'score',
        'children_cv': 'score',
        'epsilon_trace': 'score',
        'ideal_point': 'score',
        'generation_representatives': 'score',
        'archive_objectives': 'score',
        'archive_cv': 'score',
        'acceptable_count': 'exact',
        'selected_index': 'exact',
        'selected_objectives': 'score',
        'selected_score': 'score',
        'neighborhood_mating_count': 'exact',
        'global_mating_count': 'exact',
        'budget_accounting': 'exact',
        'fixed_epsilon_trace': 'score',
        'zero_epsilon_trace': 'score',
        'tiebreak_count': 'exact',
        'tiebreak_selected_objectives': 'score',
        'rescue_triggered_count': 'exact',
        'rescue_acceptable_count': 'exact',
        'rescue_selected_objectives': 'score',
    },
}
TASKS = {
    _ID: {
        'directions_and_neighbors': 'search',
        'bootstrap_and_memory': 'search',
        'replay_strict_dynamic': 'search',
        'replay_schedules_tiebreak_rescue': 'search',
        'free_search_multiseed': 'search',
    },
}


class _RecordingRng:
    """包装 numpy RNG 并记录全部 normal/uniform 抽样，使 Rust 端可脱离 Python 随机流精确复算。"""

    def __init__(self, inner):
        self._inner = inner
        self.normal_draws = []
        self.uniform_draws = []

    def normal(self, *args, **kwargs):
        out = self._inner.normal(*args, **kwargs)
        self.normal_draws.append(np.asarray(out, dtype=float).tolist())
        return out

    def uniform(self, *args, **kwargs):
        out = self._inner.uniform(*args, **kwargs)
        self.uniform_draws.append(np.asarray(out, dtype=float).tolist())
        return out

    def random(self, *args, **kwargs):
        return self._inner.random(*args, **kwargs)

    def choice(self, *args, **kwargs):
        return self._inner.choice(*args, **kwargs)


def _bounds_from_series(values):
    # 由 64 分钟控制序列确定性导出锚点与上下界（不读取未来化验或 S42 文件）。
    arr = np.asarray(values, dtype=float)
    span = max(float(np.ptp(arr[:48])), 1.0)
    a0 = float(arr[47]) / span
    a1 = float(arr[46]) / span
    current = np.array([a0 * 0.1, a1 * 0.1], dtype=float)
    lower = current - 1.0
    upper = current + 1.0
    return current, lower, upper


def _parameterizer():
    from industrytslib.core.decision_agents.decision_agents_seq.world_model.parameterization.nurbs import (
        NURBSParameterizationConfig,
        NURBSReferenceParameterizer,
    )

    return NURBSReferenceParameterizer(
        NURBSParameterizationConfig(horizon=6, n_control_points=3, degree=2, dispatch_steps=2, action_block_count=1)
    )


def _eval_curve(current, decoded, *, force_infeasible=False, soft_cost=None):
    from industrytslib.core.decision_agents.decision_agents_seq.world_model.search_engines.pg_moead_iepsilon import (
        CurveEvaluation,
    )

    curve = np.asarray(decoded.curve, dtype=float)
    diff = curve - current[None, :]
    f0 = float(np.mean(np.square(diff[:, 0] - 0.15)))
    f1 = float(np.mean(np.square(diff[:, 1] + 0.10)))
    f2 = float(np.mean(np.abs(diff)) + 0.05 * float(np.mean(np.square(np.diff(curve, axis=0)))))
    cv = max(0.0, float(np.max(np.abs(diff)) - (0.05 if force_infeasible else 0.35)))
    feasible = cv <= 1e-12
    acceptable = (not force_infeasible) and feasible
    meta = {} if soft_cost is None else {'stability_soft_cost': float(soft_cost)}
    return CurveEvaluation(
        objectives=np.array([f0, f1, f2], dtype=float),
        cv=cv, feasible=feasible, acceptable=acceptable, deployable=acceptable, metadata=meta,
    )


def _hypervolume_3d(points, ref):
    # 针对小规模非支配解集用严格 3D 支配切片积分，纯标准库/NumPy 精确计算。
    pts = [tuple(float(v) for v in p) for p in points if all(p[i] < ref[i] for i in range(3))]
    if not pts:
        return 0.0
    zs = sorted({p[2] for p in pts} | {float(ref[2])})
    total = 0.0
    for i in range(len(zs) - 1):
        z0, z1 = zs[i], zs[i + 1]
        active = [(p[0], p[1]) for p in pts if p[2] <= z0]
        if not active:
            continue
        active.sort()
        frontier = []
        best_y = float(ref[1])
        for x, y in active:
            if y < best_y:
                frontier.append((x, y))
                best_y = y
        area = 0.0
        for idx, (x, y) in enumerate(frontier):
            x_next = frontier[idx + 1][0] if idx + 1 < len(frontier) else float(ref[0])
            area += (x_next - x) * (float(ref[1]) - y)
        total += area * (z1 - z0)
    return float(total)


def _reject(call):
    try:
        call()
    except ValueError as error:
        return type(error).__name__
    raise AssertionError('预期抛出 ValueError')


def _trace_search(engine, *, current, lower, upper, rng, pop_size, history_band_per_var=None):
    """运行一次搜索并捕获冻结重放所需的参考方向、初代、交配事件、子代与救援序列。"""
    events = []
    sub_idx_box = [0]
    orig_select = engine._select_parent_b

    def trace_select(*, representatives, neighborhood, rng):
        use_nb = bool(rng.random() < float(engine.config.prob_neighbor_mating))
        cands = neighborhood if use_nb else np.arange(len(representatives))
        if use_nb:
            engine._neighborhood_mating_count += 1
        else:
            engine._global_mating_count += 1
        chosen = int(rng.choice(cands))
        events.append([sub_idx_box[0] // pop_size, sub_idx_box[0] % pop_size, int(use_nb), chosen])
        sub_idx_box[0] += 1
        return representatives[chosen]

    engine._select_parent_b = trace_select
    try:
        res = engine.search(
            current_point=current, lower_bounds=lower, upper_bounds=upper,
            history_band_per_var=history_band_per_var, rng=rng,
        )
    finally:
        engine._select_parent_b = orig_select

    evol_gens = engine.config.generation_count - int(engine.config.bootstrap_counts_toward_generation_budget)
    children_thetas = [[e.theta.tolist() for e in gen] for gen in res.evaluation_entries[1:]]
    rescue_thetas = []
    if engine.config.enable_rescue_search and len(res.generation_entries) > 1 + evol_gens:
        rescue_thetas = [e.theta.tolist() for e in res.generation_entries[-1]]
    return res, events, children_thetas, rescue_thetas


def _directions_and_neighbors(values):
    from industrytslib.core.decision_agents.decision_agents_seq.world_model.search_engines.pg_moead_iepsilon import (
        PGMOEADIEpsilonConfig,
        PGMOEADIEpsilonSearchEngine,
        build_reference_direction_lattice,
    )

    param = _parameterizer()
    ref3 = build_reference_direction_lattice(n_obj=3, population_size=6, method='uniform_truncated')
    eng3 = build_reference_direction_lattice(n_obj=3, population_size=6, method='energy')
    eng4 = build_reference_direction_lattice(n_obj=4, population_size=8, method='energy')

    def make(cfg):
        return PGMOEADIEpsilonSearchEngine(parameterizer=param, evaluator=lambda c, d: _eval_curve(c, d), config=cfg)

    eng_corners = make(PGMOEADIEpsilonConfig(
        population_size=6, objective_count=3, n_neighbors=3,
        preference_corners=((0.8, 0.1, 0.1), (0.1, 0.8, 0.1), (0.8, 0.1, 0.1)),
        reference_direction_method='energy',
        preference_weights=(2.0, 1.0, 1.0),
    ))
    corners_dirs = eng_corners._build_reference_directions(
        n_obj=3, population_size=6, preference_corners=eng_corners.config.preference_corners)
    # 一般位置方向矩阵用于确定性验证 build_neighbor_index，避免 Das-Dennis 网格对称顶点等距平局受快排实现影响。
    neighbor_dirs = np.random.default_rng(42).dirichlet(np.array([2.0, 3.0, 5.0], dtype=float), size=6)
    neighbors = [arr.tolist() for arr in eng_corners._build_neighbor_index(neighbor_dirs, 3)]

    eng_guided = make(PGMOEADIEpsilonConfig(
        population_size=6, objective_count=3, n_neighbors=2,
        reference_direction_method='energy',
        preference_global_direction_count=4, preference_local_direction_count=2,
        preference_local_concentration=40.0, preference_local_seed=42,
        preference_weights=(0.5, 0.3, 0.2),
    ))
    base_guided_global = build_reference_direction_lattice(n_obj=3, population_size=4, method='energy')
    center = np.array([0.5, 0.3, 0.2], dtype=float)
    center /= float(np.sum(center))
    base_guided_local = np.random.default_rng(42).dirichlet(center * 40.0, size=2)
    guided_dirs = eng_guided._build_reference_directions(n_obj=3, population_size=6)

    return {
        'inputs': {
            'population_size': 6, 'n_obj': 3, 'n_neighbors': 3,
            'preference_weights_raw': [2.0, 1.0, 1.0],
            'preference_corners': [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.8, 0.1, 0.1]],
            'neighbor_dirs': neighbor_dirs.tolist(),
            'guided_global': 4, 'guided_local': 2, 'guided_concentration': 40.0, 'guided_seed': 42,
            'guided_weights': [0.5, 0.3, 0.2], 'sample_anchor': float(values[47]),
            'base_energy_3d': eng3.tolist(),
            'base_energy_4d': eng4.tolist(),
            'base_guided_global': base_guided_global.tolist(),
            'base_guided_local': base_guided_local.tolist(),
        },
        'outputs': {
            'uniform_truncated_3d': ref3.tolist(),
            'corners_dedup_dirs': corners_dirs.tolist(),
            'guided_dirs': guided_dirs.tolist(),
            'guided_sources': list(eng_guided._reference_direction_sources),
            'neighbors': neighbors,
            'normalized_weights': list(eng_corners.config.preference_weights),
            'invalid_prob_error': _reject(lambda: make(PGMOEADIEpsilonConfig(prob_neighbor_mating=float('nan')))),
            'invalid_method_error': _reject(
                lambda: build_reference_direction_lattice(n_obj=3, population_size=6, method='bad')),
            'invalid_weights_error': _reject(
                lambda: make(PGMOEADIEpsilonConfig(objective_count=3, preference_weights=(1.0, 2.0)))),
            'invalid_nobj_error': _reject(
                lambda: build_reference_direction_lattice(n_obj=1, population_size=4, method='energy')),
        },
    }


def _bootstrap_and_memory(values):
    from industrytslib.core.decision_agents.decision_agents_seq.world_model.search_engines.pg_moead_iepsilon import (
        PGMOEADIEpsilonConfig,
        PGMOEADIEpsilonSearchEngine,
        RollingMemoryEntry,
    )

    param = _parameterizer()
    current, lower, upper = _bounds_from_series(values)
    band = np.array([0.6, 0.5], dtype=float)
    lo_vec, hi_vec = param.build_parameter_bounds(
        anchor_point=current, lower_bounds=lower, upper_bounds=upper, history_band_per_var=band)

    def make(mode):
        return PGMOEADIEpsilonSearchEngine(
            parameterizer=param, evaluator=lambda c, d: _eval_curve(c, d),
            config=PGMOEADIEpsilonConfig(population_size=6, bootstrap_fill_mode=mode, objective_count=3),
        )

    out = {'band_lower': lo_vec.tolist(), 'band_upper': hi_vec.tolist()}
    draws = {}
    for mode in ('single_seed', 'cycle_seeds', 'theta_box'):
        rec = _RecordingRng(np.random.default_rng(2026))
        thetas, _, _ = make(mode)._build_bootstrap_thetas(
            current_point=current, anchor_point=current, lower_bounds=lower, upper_bounds=upper,
            lower_vec=lo_vec, upper_vec=hi_vec, nominal_curve=None, reference_history_curve=None,
            rolling_memory=None, memory_shift_steps=0, rng=rec,
        )
        out[f'{mode}_thetas'] = [t.tolist() for t in thetas]
        draws[mode] = rec

    prev_anchor = current - 0.05
    mem_theta = param.encode_safe_template(anchor_point=prev_anchor, lower_bounds=lower, upper_bounds=upper)
    mem_rec = _RecordingRng(np.random.default_rng(2026))
    mem_thetas, _, shifted_cnt = make('cycle_seeds')._build_bootstrap_thetas(
        current_point=current, anchor_point=current, lower_bounds=lower, upper_bounds=upper,
        lower_vec=lo_vec, upper_vec=hi_vec, nominal_curve=None, reference_history_curve=None,
        rolling_memory=[RollingMemoryEntry(theta=mem_theta, anchor_point=prev_anchor)],
        memory_shift_steps=1, rng=mem_rec,
    )
    out['memory_thetas'] = [t.tolist() for t in mem_thetas]
    out['shifted_memory_count'] = int(shifted_cnt)

    shared_input = list(out['theta_box_thetas'])
    shared = [np.asarray(t, dtype=float) for t in shared_input]
    res = make('single_seed').search(
        current_point=current, lower_bounds=lower, upper_bounds=upper,
        history_band_per_var=band, initial_thetas=shared, rng=np.random.default_rng(2026),
    )
    out['shared_init_thetas'] = [e.theta.tolist() for e in res.generation_entries[0]]
    out['shared_init_mismatch_error'] = _reject(
        lambda: make('single_seed').search(
            current_point=current, lower_bounds=lower, upper_bounds=upper,
            initial_thetas=shared[:2], rng=np.random.default_rng(2026),
        )
    )
    return {
        'inputs': {
            'current_point': current.tolist(), 'lower_bounds': lower.tolist(), 'upper_bounds': upper.tolist(),
            'history_band_per_var': band.tolist(), 'prev_anchor': prev_anchor.tolist(),
            'memory_theta': mem_theta.tolist(), 'memory_shift_steps': 1, 'seed': 2026,
            'population_size': 6,
            'single_seed_noise': draws['single_seed'].normal_draws,
            'cycle_seeds_noise': draws['cycle_seeds'].normal_draws,
            'theta_box_draws': draws['theta_box'].uniform_draws,
            'memory_noise': mem_rec.normal_draws,
            'shared_init_input': shared_input,
        },
        'outputs': out,
    }


def _replay_strict_dynamic(values):
    from industrytslib.core.decision_agents.decision_agents_seq.world_model.search_engines.pg_moead_iepsilon import (
        PGMOEADIEpsilonConfig,
        PGMOEADIEpsilonSearchEngine,
    )

    param = _parameterizer()
    current, lower, upper = _bounds_from_series(values)
    cfg = PGMOEADIEpsilonConfig(
        population_size=6, generation_count=4, n_neighbors=2,
        prob_neighbor_mating=0.7, pbi_theta=5.0, mutation_scale=0.08,
        bootstrap_counts_toward_generation_budget=True,
        record_population_snapshots=True, enable_rescue_search=False,
        epsilon_schedule='dynamic', objective_count=3,
        preference_weights=(0.4, 0.4, 0.2),
        reference_direction_method='energy',
    )
    engine = PGMOEADIEpsilonSearchEngine(
        parameterizer=param, evaluator=lambda c, d: _eval_curve(c, d), config=cfg)
    res, events, children_thetas, _ = _trace_search(
        engine, current=current, lower=lower, upper=upper, rng=np.random.default_rng(401), pop_size=6)
    seen_unique = {tuple(np.round(entry.theta, 12).tolist()) for entry in res.archive}
    total_evals = len(res.archive)
    unique_count = len(seen_unique)
    pool = res.acceptable_archive or res.generation_entries[-1]
    sel_idx = next(i for i, e in enumerate(pool) if np.array_equal(e.theta, res.selected.theta))
    return {
        'inputs': {
            'current_point': current.tolist(), 'lower_bounds': lower.tolist(), 'upper_bounds': upper.tolist(),
            'seed': 401, 'population_size': 6, 'generation_count': 4, 'n_neighbors': 2,
            'prob_neighbor_mating': 0.7, 'pbi_theta': 5.0, 'mutation_scale': 0.08,
            'preference_weights': [0.4, 0.4, 0.2], 'reference_direction_method': 'energy',
            'reference_directions': res.reference_directions.tolist(),
            'bootstrap_thetas': [e.theta.tolist() for e in res.generation_entries[0]],
            'bootstrap_template_types': list(res.bootstrap_template_types),
            'evolution_events': events,
            'children_thetas': children_thetas,
        },
        'outputs': {
            'neighbor_index': [arr.tolist() for arr in engine._build_neighbor_index(res.reference_directions, 2)],
            'children_objectives': [[e.evaluation.objectives.tolist() for e in gen] for gen in res.evaluation_entries[1:]],
            'children_cv': [[float(e.evaluation.cv) for e in gen] for gen in res.evaluation_entries[1:]],
            'epsilon_trace': [float(v) for v in res.epsilon_trace],
            'ideal_point': res.ideal_point.tolist(),
            'generation_representatives': [[e.evaluation.objectives.tolist() for e in gen] for gen in res.generation_entries],
            'archive_objectives': [e.evaluation.objectives.tolist() for e in res.archive],
            'archive_cv': [float(e.evaluation.cv) for e in res.archive],
            'acceptable_count': len(res.acceptable_archive),
            'selected_index': int(sel_idx),
            'selected_objectives': res.selected.evaluation.objectives.tolist(),
            'selected_score': float(engine._preference_weighted_score(res.selected)),
            'neighborhood_mating_count': int(res.neighborhood_mating_count),
            'global_mating_count': int(res.global_mating_count),
            'budget_accounting': {
                'bootstrap': len(res.evaluation_entries[0]),
                'offspring': total_evals - len(res.evaluation_entries[0]),
                'total_events': total_evals,
                'unique': unique_count,
                'duplicates': total_evals - unique_count,
                'cache_hits': 0,
                'model_rows': total_evals,
            },
        },
    }


def _replay_schedules_tiebreak_rescue(values):
    from industrytslib.core.decision_agents.decision_agents_seq.world_model.search_engines.pg_moead_iepsilon import (
        CurveEvaluation,
        PGMOEADIEpsilonConfig,
        PGMOEADIEpsilonSearchEngine,
    )

    param = _parameterizer()
    current, lower, upper = _bounds_from_series(values)

    def run_sched(schedule):
        eng = PGMOEADIEpsilonSearchEngine(
            parameterizer=param,
            evaluator=lambda c, d: _eval_curve(c, d, force_infeasible=True),
            config=PGMOEADIEpsilonConfig(
                population_size=6, generation_count=4, n_neighbors=2,
                bootstrap_counts_toward_generation_budget=True,
                record_population_snapshots=True, enable_rescue_search=False,
                epsilon_schedule=schedule, objective_count=3,
                reference_direction_method='energy',
            ),
        )
        return _trace_search(eng, current=current, lower=lower, upper=upper, rng=np.random.default_rng(402), pop_size=6)

    fixed_res, fixed_events, fixed_children, _ = run_sched('fixed')
    zero_res, _, _, _ = run_sched('zero')

    # PBI 同分叠加 stability_tie_break 必触发。
    call_idx = [0]

    def tie_eval(c, d):
        k = call_idx[0]
        call_idx[0] += 1
        return CurveEvaluation(
            objectives=np.array([0.5, 0.5, 0.5], dtype=float),
            cv=0.0, feasible=True, acceptable=True, deployable=True,
            metadata={'stability_soft_cost': float(1.0 / (k + 1))},
        )

    tie_eng = PGMOEADIEpsilonSearchEngine(
        parameterizer=param, evaluator=tie_eval,
        config=PGMOEADIEpsilonConfig(
            population_size=6, generation_count=3, n_neighbors=2,
            bootstrap_counts_toward_generation_budget=True,
            record_population_snapshots=True, enable_rescue_search=False,
            pbi_tie_tolerance=1e-6, stability_tie_break=True,
            objective_count=3, reference_direction_method='energy',
        ),
    )
    tie_res, tie_events, tie_children, _ = _trace_search(
        tie_eng, current=current, lower=lower, upper=upper, rng=np.random.default_rng(403), pop_size=6)

    # 全无可接受解触发救援，但救援仍无合格解，返回诊断。
    rescue_eng = PGMOEADIEpsilonSearchEngine(
        parameterizer=param,
        evaluator=lambda c, d: _eval_curve(c, d, force_infeasible=True),
        config=PGMOEADIEpsilonConfig(
            population_size=4, generation_count=2, n_neighbors=2, rescue_trials=3,
            bootstrap_counts_toward_generation_budget=True,
            record_population_snapshots=True, enable_rescue_search=True,
            objective_count=3, reference_direction_method='energy',
        ),
    )
    rescue_res, rescue_events, rescue_children, rescue_trials = _trace_search(
        rescue_eng, current=current, lower=lower, upper=upper, rng=np.random.default_rng(404), pop_size=4)

    return {
        'inputs': {
            'current_point': current.tolist(), 'lower_bounds': lower.tolist(), 'upper_bounds': upper.tolist(),
            'seeds': [402, 403, 404], 'pbi_tie_tolerance': 1e-6, 'rescue_trials': 3,
            'fixed_zero': {
                'reference_directions': fixed_res.reference_directions.tolist(),
                'bootstrap_thetas': [e.theta.tolist() for e in fixed_res.generation_entries[0]],
                'evolution_events': fixed_events,
                'children_thetas': fixed_children,
            },
            'tiebreak': {
                'reference_directions': tie_res.reference_directions.tolist(),
                'bootstrap_thetas': [e.theta.tolist() for e in tie_res.generation_entries[0]],
                'evolution_events': tie_events,
                'children_thetas': tie_children,
            },
            'rescue': {
                'reference_directions': rescue_res.reference_directions.tolist(),
                'bootstrap_thetas': [e.theta.tolist() for e in rescue_res.generation_entries[0]],
                'evolution_events': rescue_events,
                'children_thetas': rescue_children,
                'rescue_trial_thetas': rescue_trials,
            },
        },
        'outputs': {
            'fixed_epsilon_trace': [float(v) for v in fixed_res.epsilon_trace],
            'zero_epsilon_trace': [float(v) for v in zero_res.epsilon_trace],
            'tiebreak_count': int(tie_res.stability_tie_break_count),
            'tiebreak_selected_objectives': tie_res.selected.evaluation.objectives.tolist(),
            'rescue_triggered_count': len(rescue_res.archive) - 4 * 2,
            'rescue_acceptable_count': len(rescue_res.acceptable_archive),
            'rescue_selected_objectives': rescue_res.selected.evaluation.objectives.tolist(),
        },
    }


def _free_search_multiseed(values):
    from industrytslib.core.decision_agents.decision_agents_seq.world_model.search_engines.pg_moead_iepsilon import (
        PGMOEADIEpsilonConfig,
        PGMOEADIEpsilonSearchEngine,
    )

    param = _parameterizer()
    current, lower, upper = _bounds_from_series(values)
    hv_ref = [2.0, 2.0, 2.0]
    runs = []
    for seed in _FREE_SEEDS:
        eng = PGMOEADIEpsilonSearchEngine(
            parameterizer=param, evaluator=lambda c, d: _eval_curve(c, d),
            config=PGMOEADIEpsilonConfig(
                population_size=8, generation_count=4, n_neighbors=3,
                bootstrap_counts_toward_generation_budget=True,
                record_population_snapshots=True, enable_rescue_search=False,
                epsilon_schedule='dynamic', objective_count=3,
                preference_weights=(0.4, 0.4, 0.2),
                reference_direction_method='energy',
            ),
        )
        res = eng.search(current_point=current, lower_bounds=lower, upper_bounds=upper,
                         rng=np.random.default_rng(seed))
        feas = [e.evaluation.objectives for e in res.archive if e.evaluation.feasible]
        uniq = len({tuple(np.round(e.theta, 12).tolist()) for e in res.archive})
        hv = _hypervolume_3d(feas, hv_ref)
        runs.append({
            'seed': seed,
            'evaluations': len(res.archive),
            'unique': uniq,
            'duplicates': len(res.archive) - uniq,
            'cache_hits': 0,
            'model_rows': len(res.archive),
            'feasible_rate': len(feas) / len(res.archive),
            'best_score': float(eng._preference_weighted_score(res.selected)),
            'hv': hv,
        })
    return {
        'inputs': {
            'current_point': current.tolist(), 'lower_bounds': lower.tolist(), 'upper_bounds': upper.tolist(),
            'seeds': list(_FREE_SEEDS), 'population_size': 8, 'generation_count': 4,
            'budget_per_seed': 32, 'hv_reference_point': hv_ref,
        },
        'outputs': {
            'free_runs': runs,
            'free_median_hv': float(np.median([r['hv'] for r in runs])),
            'free_median_feasible_rate': float(np.median([r['feasible_rate'] for r in runs])),
            'hv_reference_point': hv_ref,
        },
    }


def generate(values):
    return {
        _ID: {
            'directions_and_neighbors': _directions_and_neighbors(values),
            'bootstrap_and_memory': _bootstrap_and_memory(values),
            'replay_strict_dynamic': _replay_strict_dynamic(values),
            'replay_schedules_tiebreak_rescue': _replay_schedules_tiebreak_rescue(values),
            'free_search_multiseed': _free_search_multiseed(values),
        }
    }
