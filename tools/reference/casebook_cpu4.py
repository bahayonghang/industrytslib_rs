"""把 #23 独立 Python 参考绑定到 4.0.1-cpu-4 待批规则表，不签署批准。"""

from evidence import digest

VERSION = '4.0.1-cpu-4'
APPROVAL = dict(
    reviewer='bahayonghang',
    date='2026-12-31T18:44:03Z',
    sha256='4ebfd5f2f3a3dd1b0071e790ec243b9d92241a13f2dad3637c0b24104c2249d0',
)
GENERATORS = {23: 'frequency'}
IDS = {
    23: (
        'time_series:forecasting:FreqMoE',
        'time_series:forecasting:WaveForM',
        'time_series:forecasting:WaveForMSharedAdjacency',
        'time_series:forecasting:WaveMOE',
        'time_series:forecasting:MTWaveMOE',
        'time_series:forecasting:WPMixer',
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
        approval=None,
        device='cpu',
        sample_units=UNITS,
        exact=[
            'shape', 'axis_order', 'column_order', 'mask', 'time', 'row_id', 'discrete', 'eligibility',
            'initial_weights_sha256', 'dwt_shapes', 'out_dims', 'adj_build_calls', 'band_indices',
            'input_w_dim', 'pred_w_dim', 'patch_nums', 'alias_resolved', 'backward_reachable',
            'moe_invoked', 'aux_in_forward_loss',
        ],
        acceptance='逐项比较每个冻结种子和每个分支；任一超差、形状或离散判定不符即失败，不取均值抵消。',
        statistics=dict(
            seeds={'23': [401, 402, 403]},
            budget='按各输入冻结的批次、轮数、小波层级、专家容量与学习率执行；显式传入 routing_probs 消除随机路由漂移',
            statistic='确定性项逐元素绝对差 <= atol + rtol * |ref|；exact 项逐位相等',
            minimize=['loss', 'mae', 'rmse'],
            maximize=[],
            rejection=['non_finite', 'missing_seed', 'mismatched_budget', 'unsupported_task', 'odd_sum_length', 'extra_column'],
        ),
        tickets={str(n): ticket for n, ticket in tickets.items()},
        rules=[rules[key] for key in sorted(rules)],
    )
