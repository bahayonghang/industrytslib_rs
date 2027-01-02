"""把 #26 独立 Python 参考绑定到 4.0.1-cpu-9 已预批规则表。"""

from evidence import digest

VERSION = '4.0.1-cpu-9'
APPROVAL = dict(
    reviewer='bahayonghang',
    date='2027-01-02T10:42:57Z',
    sha256='01649179857f192cb1e1989d2518214759bc583ad8c5e8db591b61ae1d0f4a7f',
)
GENERATORS = {26: 'future_cv_world'}
IDS = {
    26: (
        'time_series:forecasting:FutureCVCondMambaMoEWorld',
        'time_series:forecasting:FutureCVDirectFusionWorldModel',
        'time_series:forecasting:FutureCVInvertedWorldModel',
        'time_series:forecasting:FutureCVMambaCrossAttnOnly',
        'time_series:forecasting:FutureCVPaperAlignedWorldModel',
        'time_series:forecasting:FutureCVPaperAlignedWorldModelConcatFusion',
        'time_series:forecasting:FutureCVPaperAlignedWorldModelOracleZeroed',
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
            'cuda_fast_path_used', 'mamba_ssm_used', 'pinned_mamba_ssm_rev',
            'gru_compute_layer', 'gru_mamba_ssm_used', 'train_compute_layer', 'train_mamba_ssm_used',
            'missing_key_error', 'selected_epoch', 'reset_vs_cold_exact_zero',
            'quality_axis', 'quality_horizon_steps', 'fcao_alias_exact',
            'pretrain_returns_single', 'pretrain_has_quality_head', 'pretrain_matches_joint_main',
            'hidden_future_invariant', 'future_cv_sensitive', 'respond_eligible', 'non_responsive_rejected',
            'future_cv_grad_is_none', 'future_cv_order_sensitive', 'cv_channel_perm_sensitive',
            'moe_invoked', 'moe_top_k', 'moe_num_experts',
            'target_hist_sensitive', 'neutral_init_history_film_identity',
            'neutral_init_future_gate_identity', 'neutral_init_matches_baseline_and_zero_quality',
            'ood_below_min_zero', 'nll_sigma_clamped', 'cv_skip_zeros_init_exact',
            'output_var_start', 'linear_n_tokens', 'patch_n_tokens', 'residual_film_freeze_grads_disabled',
            'dwt_shapes', 'no_cv_branch_future_invariant', 'no_quality_ctx_invariant',
            'zero_head_match_shortcut_equals_baseline', 'zero_head_default_shortcut_differs_baseline',
            'has_fusion_attn', 'fusion_attn_removed_from_state_dict', 'has_fusion_concat_proj',
            'stepwise_concat_fuse_exact',
            'last_cv_nonzero', 'matches_parent_with_last_cv',
            'shortcut_matches_parent_with_last_cv', 'shortcut_differs_from_all_zeros_cv',
            'inner_enable_moe', 'inner_enable_attn_res', 'inner_enable_mamba_in_blocks',
            'quality_head_zero_init', 'quality_not_alias_of_main', 'quality_grad_to_main_zero',
            'legacy_full_missing_ok', 'legacy_partial_missing_error',
            'bypassed_moe_grad_all_none', 'bypassed_attn_res_grad_all_none',
            'moe_replacement_grad_nonzero', 'cross_attn_grad_nonzero',
            'invalid_seq_mixer_error', 'invalid_future_mixer_error', 'invalid_target_hist_error',
            'invalid_attn_backend_error', 'invalid_main_mode_error', 'invalid_hybrid_blend_error',
            'bad_baseline_shape_error', 'invalid_cv_skip_init_error',
            'hist_lt_target_error', 'invalid_cv_encoder_mode_error',
            'invalid_cv_patch_size_error', 'invalid_cv_injection_mode_error',
            'invalid_residual_head_init_error', 'invalid_residual_shortcut_init_error',
            'invalid_safe_mode_error',
        ],
        acceptance='逐项比较每个冻结种子和每个分支；任一超差、形状或离散判定不符即失败，不取均值抵消。',
        statistics=dict(
            seeds={'26': [401, 402, 403]},
            budget='按各输入冻结的批次、轮数、窗口长度、通道数、混合层类型（Mamba 方案 A / GRU / FFN）、小波与图参数、MoE 专家数、adam_eps=1e-5 与学习率执行；所有冻结分支 dropout=0.0',
            statistic='确定性项逐元素绝对差 <= atol + rtol * |ref|；exact 项逐位相等',
            minimize=['loss', 'mae', 'rmse'],
            maximize=[],
            rejection=[
                'non_finite', 'missing_seed', 'mismatched_budget', 'cuda_fast_path_requested',
                'missing_key', 'invalid_sequence_mixer_type', 'invalid_future_sequence_mixer_type',
                'invalid_target_history_encoder_type', 'invalid_attention_backend',
                'invalid_main_output_mode', 'invalid_hybrid_direct_residual_blend',
                'baseline_shape_mismatch', 'invalid_cv_skip_init', 'hist_dim_lt_target_dim',
                'invalid_cv_encoder_mode', 'invalid_cv_patch_size', 'invalid_cv_injection_mode',
                'invalid_residual_head_init', 'invalid_residual_shortcut_init',
                'invalid_safe_mode', 'partial_legacy_quality_head',
            ],
        ),
        tickets={str(n): ticket for n, ticket in tickets.items()},
        rules=[rules[key] for key in sorted(rules)],
    )
