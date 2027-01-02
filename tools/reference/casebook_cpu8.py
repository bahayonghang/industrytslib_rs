"""把 #25 独立 Python 参考绑定到 4.0.1-cpu-8 待批规则表，不签署批准。"""

from evidence import digest

VERSION = '4.0.1-cpu-8'
APPROVAL = dict(
    reviewer='bahayonghang',
    date='2027-01-02T06:50:56Z',
    sha256='1194317c3045f2dc3e222e27107af2651aecc4cdb14c39e84d3bfc05c6a30145',
)
GENERATORS = {25: 'graph_lf_world'}
IDS = {
    25: (
        'time_series:forecasting:DAG',
        'time_series:forecasting:FutureCVAdapterTimeMixer',
        'time_series:forecasting:GCGNet',
        'time_series:forecasting:GTFTS',
        'time_series:forecasting:LFCondMambaMoEWorld',
        'time_series:forecasting:LFCondPatchTSTWorld',
        'time_series:forecasting:LFCondTimeMixerWorld',
        'time_series:forecasting:TimeMixer',
    ),
}
UNITS = {'synthetic': 'synthetic', 'yangquan': 'degC'}


def link(number, scene):
    if scene == 'yangquan':
        return f'controlled:reference-{VERSION}-{number}.json'
    if scene == 'synthetic':
        return f'references/{number}.json'
    raise ValueError('未登记的参考场景')


def _tolerance(precision, unit):
    if precision == 'float32':
        if unit in ('gradient', 'loss'):
            return 1e-4, 1e-5, 1e-4
        if unit in UNITS.values():
            return 1e-3, 1e-4, 2e-6
        return 1e-4, 1e-5, 5e-5
    if unit in UNITS.values():
        return 1e-6, 1e-8, 1e-9
    return 1e-8, 1e-10, 1e-8


def _unit(task, unit, scene):
    if unit == 'metric' and task not in ('classification', 'anomaly_detection'):
        return UNITS[scene]
    return UNITS[scene] if unit == 'sample' else unit


def scope(name, task, field, unit, scene, precision):
    if unit == 'exact':
        return None
    return dict(id=name, task=task, output=field, device='cpu', precision=precision,
                unit=_unit(task, unit, scene))


def _case(name, branch, case, units, task, precision, scene, rules):
    if (not isinstance(branch, str) or not branch or not isinstance(task, str) or not task
            or not isinstance(case, dict) or case.keys() != {'inputs', 'outputs'}
            or not all(isinstance(v, dict) and v for v in case.values())):
        raise ValueError(f'参考分支格式不符：{name}/{branch}')
    for field in case['outputs']:
        unit = units.get(field)
        if not isinstance(unit, str) or not unit:
            raise ValueError(f'输出未绑定：{name}/{branch}/{field}')
        target = scope(name, task, field, unit, scene, precision)
        if target is None:
            continue
        key = name, task, field, target['precision'], target['unit']
        if key not in rules:
            resolution, atol, rtol = _tolerance(target['precision'], target['unit'])
            rules[key] = dict(**target, near_zero=10 * resolution, resolution=resolution, atol=atol, rtol=rtol)
    return dict(task=task, input_sha256=digest(case['inputs']), result_sha256=digest(case['outputs']))


def describe(number, packs, module, rules):
    names = IDS[number]
    precision = 'float32'
    bindings = module.OUTPUTS
    tasks = module.TASKS
    if bindings.keys() != set(names) or tasks.keys() != set(names) or packs.keys() != UNITS.keys():
        raise ValueError(f'#{number} 的规则、任务或场景范围不完整')
    references = {}
    used = {name: set() for name in names}
    for scene in UNITS:
        pack = packs[scene]
        items = pack['items']
        if items.keys() != set(names):
            raise ValueError(f'#{number} 的 {scene} 规范 ID 与票面不同')
        entries = {}
        for name in names:
            branches = items[name]
            if not isinstance(branches, dict) or not branches:
                raise ValueError(f'#{number} 缺少参考分支：{name}')
            if tasks[name].keys() != branches.keys():
                raise ValueError(f'任务分支与参考不符：{name}')
            if scene == 'yangquan':
                synth = references['synthetic']['cases'][name]
                if branches.keys() != synth.keys():
                    raise ValueError(f'受控分支与合成分支的适用范围不符：{name}')
            entries[name] = {}
            for branch, case in branches.items():
                task = tasks[name][branch]
                entries[name][branch] = _case(name, branch, case, bindings[name], task, precision, scene, rules)
                if scene == 'yangquan' and entries[name][branch]['input_sha256'] == synth[branch]['input_sha256']:
                    raise ValueError(f'原阳泉参考重复使用合成输入：{name}/{branch}')
                used[name].update(case['outputs'])
        references[scene] = dict(reference=link(number, scene), reference_sha256=digest(pack), cases=entries)
    for name in names:
        if used[name] != bindings[name].keys():
            raise ValueError(f'存在无参考的输出绑定：{name}，{sorted(bindings[name].keys() - used[name])}')
    return dict(precision=precision, bindings=bindings, references=references)


def candidate(tickets, rules, frozen_at):
    if tickets.keys() != GENERATORS.keys():
        raise ValueError('冻结前须覆盖全部归属票')
    return dict(
        version=VERSION,
        frozen_at=frozen_at,
        approval=APPROVAL,
        device='cpu',
        sample_units=UNITS,
        exact=[
            'shape', 'axis_order', 'column_order', 'mask', 'time', 'row_id', 'discrete', 'eligibility',
            'initial_weights_sha256', 'backward_reachable', 'const_all_finite', 'compute_layer',
            'cuda_fast_path_used', 'mamba_ssm_used', 'pinned_mamba_ssm_rev', 'missing_key_error',
            'selected_epoch', 'moe_invoked', 'aux_in_forward_loss', 'overflow_counts',
            'overflow_dropped', 'reset_vs_cold_exact_zero', 'dwt_shapes',
            'conv_downsample_error', 'zero_layers_error', 'unknown_task_error',
            'unsupported_task_error', 'ffn_grad_exact_zero', 'missing_exog_train_error',
            'adj_symmetry_exact', 'row_l1_norm_holds', 'eval_ignores_y_future_and_x_dec',
            'y_future_pred_grad_exact_zero', 'y_future_aux_grad_nonzero',
            'invalid_nfft_high_error', 'invalid_nfft_low_error', 'enc_in_mismatch_error',
            'c_out_mismatch_error', 'const_graph_finite', 'adjacency_binary',
            'x_mark_dec_invariant', 'historical_aux_zero', 'beta_scale_exact',
            'invalid_series_dim_error', 'no_exog_error', 'short_seq_error',
            'single_branch_error', 'unknown_criterion_error', 'missing_x_dec_train_error',
            'missing_n_lf_error', 'film_zero_init_identity', 'x_dec_mark_invariant',
            'main_lf_invariant_when_no_mod', 'quality_lf_sensitive', 'main_lf_sensitive_when_mod',
            'ood_below_min_zero', 'nll_sigma_clamped', 'aligned_mark_width',
            'pretrain_returns_single', 'pretrain_has_quality_head',
            'future_cv_sensitive', 'hidden_future_invariant',
            'quality_head_zero_init', 'quality_grad_to_main_zero',
            'legacy_full_missing_ok', 'legacy_partial_missing_error',
            'respond_eligible', 'non_responsive_rejected',
            'num_classes', 'out_dims', 'source_license', 'input_backward',
        ],
        acceptance='逐项比较每个冻结种子和每个分支；任一超差、形状或离散判定不符即失败，不取均值抵消。',
        statistics=dict(
            seeds={'25': [401, 402, 403]},
            budget='按各输入冻结的批次、轮数、窗口长度、通道数、多尺度层数、图参数、噪声抽样序列与学习率执行；所有冻结分支 dropout=0.0',
            statistic='确定性项逐元素绝对差 <= atol + rtol * |ref|；exact 项逐位相等',
            minimize=['loss', 'mae', 'rmse'],
            maximize=[],
            rejection=[
                'non_finite', 'missing_seed', 'mismatched_budget', 'cuda_fast_path_requested',
                'missing_key', 'conv_downsample_unregistered', 'down_sampling_layers_zero',
                'invalid_nfft', 'channel_alias_mismatch', 'invalid_series_dim',
                'seq_len_lt_pred_len', 'partial_legacy_quality_head',
            ],
        ),
        tickets={str(n): ticket for n, ticket in tickets.items()},
        rules=[rules[key] for key in sorted(rules)],
    )
