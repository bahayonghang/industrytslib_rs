"""把独立 Python 参考按票、实际任务和场景绑定到候选规则，不签署批准。"""

from evidence import digest

VERSION = '4.0.1-cpu-2'
APPROVAL = dict(reviewer='bahayonghang', date='2026-12-31T00:54:16.891Z',
                sha256='13d437c62b438837268e46be8b01f0e4e6030ee4a64a8aa683780d3ff310c890')
GENERATORS = {18: 'recurrent', 19: 'attention', 29: 'trajectory', 34: 'regression',
              35: 'ensemble', 72: 'monitoring'}
IDS = {
    18: ('time_series:forecasting:Forecasting_LSTM', 'time_series:soft_sensor:VanillaLSTM',
         'time_series:soft_sensor:GRU', 'time_series:forecasting:Linear'),
    19: ('time_series:forecasting:Transformer', 'time_series:forecasting:iTransformer',
         'time_series:forecasting:PatchTST'),
    29: ('direct:trajectory:fixed_basis', 'direct:trajectory:nurbs', 'direct:search:keep_last',
         'direct:search:rule_smoothing', 'direct:world:virtual_tracking'),
    34: ('MLTrainer:regressor:ElasticNet', 'MLTrainer:regressor:Lasso', 'MLTrainer:regressor:KNeighbors',
         'MLTrainer:regressor:LinearRegression', 'MLTrainer:regressor:SVR', 'direct:external:pls'),
    35: ('MLTrainer:regressor:ExtraTrees', 'MLTrainer:regressor:GradientBoosting',
         'MLTrainer:regressor:HistGradientBoosting', 'MLTrainer:regressor:RandomForest'),
    72: (),
}
UNITS = {'synthetic': 'synthetic', 'yangquan': 'degC'}


def link(number, scene):
    if scene == 'yangquan':
        return f'controlled:reference-{VERSION}-{number}.json'
    if scene == 'synthetic':
        return f'references/{number}.json'
    raise ValueError('未登记的参考场景')


def _tolerance(name, precision, unit):
    # 刻度、绝对容差、相对容差。离散分支和类型永不套用浮点误差限。
    if precision == 'float32':
        if unit in ('gradient', 'loss'):
            return 1e-4, 1e-5, 1e-4
        if unit in UNITS.values():
            return 1e-3, 1e-4, 2e-6
        return 1e-4, 1e-5, 5e-5
    if name in IDS[29]:
        return 1e-8, 1e-10, 1e-10
    if name in IDS[34][:2] and unit in ('coefficient', 'loss'):
        return 1e-5, 1e-6, 1e-6
    if unit in UNITS.values() or unit == 'kPa':
        return 1e-6, 1e-8, 1e-9
    return 1e-8, 1e-10, 1e-8


def _unit(name, task, field, unit, scene):
    if task == 'delayed_labels' and unit in ('sample', 'metric'):
        return 'kPa'
    if unit == 'metric' and task not in ('classification', 'anomaly_detection'):
        return UNITS[scene]
    if name is None and task == 'regressor' and field == 'coefficient':
        return UNITS[scene]
    return UNITS[scene] if unit == 'sample' else unit


def scope(name, task, field, unit, scene, precision):
    if unit == 'exact':
        return None
    if (name == 'direct:external:pls' and field in ('summary', 'medians')
            or name in IDS[35] and unit == 'metric'
            or name == 'MLTrainer:regressor:HistGradientBoosting' and field == 'negative_gradient'):
        precision = 'float32'
    return dict(id=name, task=task, output=field, device='cpu', precision=precision,
                unit=_unit(name, task, field, unit, scene))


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
        key = name or '', task, field, target['precision'], target['unit']
        if key not in rules:
            resolution, atol, rtol = _tolerance(name, target['precision'], target['unit'])
            rules[key] = dict(**target, near_zero=10 * resolution, resolution=resolution, atol=atol, rtol=rtol)
    return dict(task=task, input_sha256=digest(case['inputs']), result_sha256=digest(case['outputs']))


def describe(number, packs, module, rules):
    """两个场景都必须覆盖本票每一项，监测契约按场景寻址，不虚构算法 ID。"""
    names = IDS[number] or ('monitoring',)
    precision = 'float32' if number in (18, 19) else 'float64'
    bindings = module.OUTPUTS
    tasks = getattr(module, 'TASKS', {})
    public_only = getattr(module, 'SYNTHETIC_ONLY', {})
    if (bindings.keys() != set(names) or not tasks.keys() <= bindings.keys()
            or not public_only.keys() <= bindings.keys() or packs.keys() != UNITS.keys()):
        raise ValueError(f'#{number} 的规则、任务或场景范围不完整')
    references = {}
    used = {name: set() for name in names}
    for scene in UNITS:
        pack = packs[scene]
        items = pack['items']
        if items.keys() != (set(names) if IDS[number] else {scene}):
            raise ValueError(f'#{number} 的 {scene} 规范 ID 与票面不同')
        entries = {}
        for name in names:
            lookup = name if IDS[number] else scene
            branches = items[lookup]
            if not isinstance(branches, dict) or not branches:
                raise ValueError(f'#{number} 缺少参考分支：{lookup}')
            if scene == 'synthetic':
                if (name in tasks and tasks[name].keys() != branches.keys()
                        or not set(public_only.get(name, ())) <= branches.keys()):
                    raise ValueError(f'任务分支与参考不符：{lookup}')
            else:
                synth = references['synthetic']['cases'][name if IDS[number] else 'synthetic']
                if branches.keys() != synth.keys() - set(public_only.get(name, ())):
                    raise ValueError(f'受控分支与合成分支的适用范围不符：{lookup}')
            default = name.split(':')[1] if IDS[number] else 'monitoring'
            entries[lookup] = {}
            for branch, case in branches.items():
                task = tasks[name][branch] if name in tasks else default
                entries[lookup][branch] = _case(name if IDS[number] else None, branch, case,
                                                bindings[name], task, precision, scene, rules)
                if scene == 'yangquan' and entries[lookup][branch]['input_sha256'] == synth[branch]['input_sha256']:
                    raise ValueError(f'原阳泉参考重复使用合成输入：{lookup}/{branch}')
                used[name].update(case['outputs'])
        references[scene] = dict(reference=link(number, scene), reference_sha256=digest(pack), cases=entries)
    for name in names:
        if used[name] != bindings[name].keys():
            raise ValueError(f'存在无参考的输出绑定：{name}，{sorted(bindings[name].keys() - used[name])}')
    result = dict(precision=precision, bindings=bindings, references=references)
    if number == 72:
        result['related_ids'] = ['MLTrainer:regressor:Ridge', 'MLTrainer:regressor:LinearRegression']
    return result


def candidate(tickets, rules, frozen_at):
    if tickets.keys() != GENERATORS.keys():
        raise ValueError('冻结前须覆盖全部归属票')
    return dict(version=VERSION, frozen_at=frozen_at, approval=None, device='cpu',
                sample_units=UNITS, exact=['shape', 'axis_order', 'column_order', 'mask', 'time', 'row_id',
                                         'discrete', 'eligibility'],
                acceptance='逐项比较每个冻结种子和每个分支；任一超差、形状或离散判定不符即失败，不取均值抵消。',
                statistics=dict(seeds={'18': [401, 402, 403], '19': [401, 402, 403],
                                       '34': [2025, 2026, 2027], '35': [17, 31, 47, 73, 101]},
                                budget='按各输入冻结的批次、轮数、树数、折数和有效轮次，禁止只保留胜者',
                                statistic='所有种子逐元素绝对差减去对应的 atol + rtol × |ref|，最大值不得大于零',
                                minimize=['loss', 'mae', 'rmse', 'false_positive_rate', 'delay'],
                                maximize=['macro_f1', 'recall'],
                                rejection=['non_finite', 'missing_seed', 'mismatched_budget', 'changed_decision']),
                tickets={str(n): ticket for n, ticket in tickets.items()}, rules=[rules[key] for key in sorted(rules)])
