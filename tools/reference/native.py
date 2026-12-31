"""按预批表核对 SDK 产物。这里只裁定指定算子或分支，不更新迁移清单。"""

import math
import re
from collections import Counter, defaultdict
from typing import NamedTuple

from casebook import VERSION as CPU2_VERSION, scope as cpu2_scope
from evidence import difference, digest, load, missing_field, numerical_rule, preapproved
from freeze import DL, NSGA, RIDGE, SCAN
from measure import PLATFORMS, statistics
from provenance import committed
from ridge_import import IMPORT, verify_conversion
from rules import VERSION
from zdt1 import assess

PREPROCESS = ('direct:preprocess:impute_forward_fill', 'direct:preprocess:series_difference',
              'direct:preprocess:smooth_moving_average')

CLEANING = tuple('direct:preprocess:' + name for name in (
    'impute_linear', 'impute_spline', 'outlier_iqr', 'outlier_zscore', 'smooth_gaussian_kernel',
    'smooth_loess', 'smooth_median', 'smooth_quantile', 'smooth_savgol', 'smooth_spline'))


class Ticket(NamedTuple):
    ids: tuple
    package: str
    example: str
    capability: str
    features: tuple = ()


P1_TICKETS = {4: Ticket(PREPROCESS, 'its-preprocess', 'preprocess_reference', 'preprocess'),
              5: Ticket(CLEANING, 'its-preprocess', 'clean_reference', 'preprocess'),
              10: Ticket((RIDGE,), 'its-models', 'ridge_reference', 'train_predict', ('ridge',)),
              11: Ticket((DL,), 'its-train', 'dlinear_reference', 'train_predict', ('dlinear',)),
              13: Ticket((NSGA,), 'its-opt', 'solver_reference', 'solve'),
              14: Ticket((SCAN,), 'its-nn', 'scan_reference', 'selective_scan')}
CPU2_TICKETS = {
    18: Ticket((
        'time_series:forecasting:Forecasting_LSTM', 'time_series:soft_sensor:VanillaLSTM',
        'time_series:soft_sensor:GRU', 'time_series:forecasting:Linear',
    ), 'its-train', 'recurrent_reference', 'train_predict', ('recurrent',)),
    19: Ticket((
        'time_series:forecasting:Transformer', 'time_series:forecasting:iTransformer',
        'time_series:forecasting:PatchTST',
    ), 'its-train', 'attention_reference', 'train_predict', ('attention',)),
    29: Ticket((
        'direct:trajectory:fixed_basis', 'direct:trajectory:nurbs', 'direct:search:keep_last',
        'direct:search:rule_smoothing', 'direct:world:virtual_tracking',
    ), 'its-decision', 'trajectory_reference', 'decide', ('ridge',)),
    34: Ticket((
        'MLTrainer:regressor:ElasticNet', 'MLTrainer:regressor:Lasso', 'MLTrainer:regressor:KNeighbors',
        'MLTrainer:regressor:LinearRegression', 'MLTrainer:regressor:SVR', 'direct:external:pls',
    ), 'its-models', 'regression_reference', 'train_predict', ('regression',)),
    35: Ticket((
        'MLTrainer:regressor:ExtraTrees', 'MLTrainer:regressor:GradientBoosting',
        'MLTrainer:regressor:HistGradientBoosting', 'MLTrainer:regressor:RandomForest',
    ), 'its-models', 'ensemble_reference', 'train_predict', ('ensemble',)),
    72: Ticket((), 'its-runtime', 'monitoring_reference', 'monitoring', ('monitoring',)),
}
TICKETS = {**P1_TICKETS, **CPU2_TICKETS}
SDK_VERSION = '0.1.0'
ZDT1 = 'synthetic_zdt1_2d'
ZDT1_SHA = '753d0957632f865ec1b0dd47dc9996f495db79fb8e4874cb2c6c528a096cebb5'


def allowed_tasks(book, number):
    ticket = book['tickets'][str(number)]
    tasks = {}
    for entry in ticket['references'].values():
        for lookup, branches in entry['cases'].items():
            name = None if number == 72 else lookup
            bucket = tasks.setdefault(name, set())
            for item in branches.values():
                bucket.add(item['task'])
    return tasks


def workload(branch, inputs, *, issue=None):
    if issue in CPU2_TICKETS:
        if isinstance(inputs.get('values'), list) and inputs['values']:
            return len(inputs['values']), 'rows'
        if isinstance(inputs.get('x'), list) and inputs['x']:
            return len(inputs['x']), 'windows'
        if isinstance(inputs.get('design'), list) and inputs['design']:
            return len(inputs['design']), 'rows'
        if isinstance(inputs.get('windows'), list) and inputs['windows']:
            return len(inputs['windows']), 'windows'
        if isinstance(inputs.get('events'), list) and inputs['events']:
            return len(inputs['events']), 'rows'
        if isinstance(inputs.get('rows'), list) and inputs['rows']:
            return len(inputs['rows']), 'rows'
        if isinstance(inputs.get('reference_curve'), list) and inputs['reference_curve']:
            return len(inputs['reference_curve']), 'steps'
        if isinstance(inputs.get('current_point'), list) and inputs['current_point']:
            return len(inputs['current_point']), 'rows'
        return 1, 'rows'
    if branch in ('rank_deficient', IMPORT):
        return len(inputs['windows']) + len(inputs['holdout']), 'windows'
    if branch.startswith(('individual_', 'shared_')):
        return len(inputs['x']), 'windows'
    if branch == ZDT1:
        return len(inputs['seeds']) * inputs['evaluations_per_seed'], 'evaluations'
    if branch == 'fixed_population':
        return len(inputs['X']), 'proposals'
    if branch == 'selective_scan':
        return len(inputs['x'][0]), 'steps'
    return len(inputs['values'][inputs['columns'][0]]), 'rows'


def _scan_order(path, blocks):
    # A、D 不带时间轴。前向按采样步定位，反传先报告局部梯度，再看参数汇总。
    mode, _, tensor = path.partition('.')
    name, _, axes = tensor.partition('[')
    field, _, member = name.partition('.')
    if not field or field == 'scan_inputs' and member in ('', 'A', 'D'):
        return 0, -1, 0
    # 整组缺失时，以组内最早的采样步为准。两个模式使用各自的块起点。
    index = re.match(r'0\]\[(\d+)\]', axes)
    step = int(index[1]) if index else 0
    if field == 'block_initial_states':
        lengths = (sum(blocks),) if mode == 'whole' else blocks
        return 0, sum(lengths[:step]), 0
    if field in ('scan_inputs', 'states', 'prediction'):
        return 0, step, {'scan_inputs': 1, 'states': 2, 'prediction': 3}[field]
    if field in ('final_state', 'loss'):
        return 1, 0, int(field == 'loss')
    if field in ('state_gradients', 'scan_gradients', 'input_gradient') and member not in ('A', 'D'):
        return 2, step, int(field != 'state_gradients')
    return 3, 0, int(field == 'updated_weights')


def _evaluate_cpu2(book, issue, name, scenario, case, outputs, task, stamp):
    if not preapproved(book, stamp):
        return 'difference_only', None
    ticket = book['tickets'][str(issue)]
    binding_key = 'monitoring' if issue == 72 else name
    bindings = ticket['bindings'][binding_key]
    precision = ticket['precision']
    ref = case['outputs']
    if not isinstance(outputs, dict):
        return 'failed', {'max_abs': {}, 'first_difference': 'outputs'}
    maximum = {}
    first = missing_field(ref, outputs, '', None)
    for field, expected in ref.items():
        if field not in outputs:
            continue
        unit = bindings.get(field)
        if not isinstance(unit, str) or not unit:
            raise ValueError(f'输出未绑定：{binding_key}/{field}')
        target = cpu2_scope(name, task, field, unit, scenario, precision)
        if target is None:
            issue_path = difference(expected, outputs[field], field, None, maximum, None)
        else:
            rule = numerical_rule(book, target)
            if rule is None:
                raise ValueError(f'没有唯一的预批档位：{target}')
            issue_path = difference(expected, outputs[field], field, rule, maximum, None)
        if issue_path and not first:
            first = issue_path
    return ('failed' if first else 'passed'), {'max_abs': maximum, 'first_difference': first}


def evaluate(book, name, branch, scenario, case, outputs, stamp, *, issue=None, task=None):
    if issue in CPU2_TICKETS:
        if task is None:
            lookup = scenario if issue == 72 else name
            task = book['tickets'][str(issue)]['references'][scenario]['cases'][lookup][branch]['task']
        return _evaluate_cpu2(book, issue, name, scenario, case, outputs, task, stamp)
    if not preapproved(book, stamp):
        return 'difference_only', None
    ref = case['outputs']
    if name == RIDGE and scenario == 'synthetic':
        # 旧文件身份由离线转换验证。原生端只读版本化推理包，不应回传 joblib 摘要。
        ref = {key: value for key, value in ref.items() if key != 'joblib_sha256'}
    if branch == ZDT1:
        if name != NSGA or scenario != 'synthetic':
            raise ValueError('随机协议只覆盖合成 ZDT1')
        try:
            return assess(case['inputs'], ref, outputs, book)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            # 协议明确拒绝的返回值也保留原始合成输出，供核对失败原因。
            return 'failed', {'first_difference': 'runs', 'rejection': str(exc)}

    bindings = book['bindings'][name]
    maximum = {}
    order = (lambda path: _scan_order(path, case['inputs']['chunk_lengths'])) if name == SCAN else None

    def inspect(expected, actual, path, key):
        if key not in bindings:
            if not isinstance(expected, dict) or not expected:
                raise ValueError(f'输出未绑定：{name}/{path}')
            if not isinstance(actual, dict):
                return path or 'outputs'
            first = missing_field(expected, actual, path, order)
            for child, value in expected.items():
                if child not in actual:
                    continue
                nested = child if key in ('', 'whole', 'chunk_diagnostic') else f'{key}.{child}'
                location = f'{path}.{child}' if path else child
                issue = inspect(value, actual[child], location, nested)
                if issue and (not first or order and order(issue) < order(first)):
                    first = issue
            return first
        field = bindings[key]
        if field['output'] == 'exact':
            return difference(expected, actual, path, None, maximum, order)
        scope = dict(id=name, task=name.split(':')[1], output=field['output'], device='cpu',
                     precision='float32' if name in (DL, SCAN) else 'float64',
                     unit=field['unit'].replace('$sample', book['sample_units'][scenario]))
        rule = numerical_rule(book, scope)
        if rule is None:
            raise ValueError(f'没有唯一的预批档位：{name}/{key}')
        return difference(expected, actual, path, rule, maximum, order)

    first = inspect(ref, outputs, '', '')
    return ('failed' if first else 'passed'), {'max_abs': maximum, 'first_difference': first}


def expected_records(root, number):
    if number in CPU2_TICKETS:
        book = load(root / f'rules/{CPU2_VERSION}.json')
        ticket = book['tickets'][str(number)]
        precision = ticket['precision']
        related = list(ticket.get('related_ids', ()))
        rows = {}
        for scenario, info in ticket['references'].items():
            for lookup, branches in info['cases'].items():
                name = None if number == 72 else lookup
                for branch, meta in branches.items():
                    rows[name, branch, scenario] = dict(
                        id=name, task=meta['task'], capability=TICKETS[number].capability,
                        device='cpu', precision=precision, rule_version=CPU2_VERSION,
                        scenario=scenario, branch=branch, related_ids=related,
                        applicability=f'{scenario}/{branch}',
                        reference=info['reference'], reference_sha256=info['reference_sha256'],
                        input_sha256=meta['input_sha256'],
                    )
        return rows
    records = load(root / 'issues/3.json')['records']
    rows = {(r['id'], r['branch'], r['scenario']): r for r in records
            if r['id'] in TICKETS[number].ids and not (number == 14 and r['scenario'] != 'synthetic')}
    for (_, branch, scenario), row in rows.items():
        row['applicability'] = 'CPU 短序列扫描，不含整模型' if number == 14 else f'{scenario}/{branch}'
        row['capability'] = TICKETS[number].capability
    if number == 10:
        verify_conversion(root / 'references')
        manifest = load(root / 'references/ridge-conversion.json')['manifest_sha256']
        rows[RIDGE, IMPORT, 'synthetic'] = dict(rows[RIDGE, 'rank_deficient', 'synthetic'],
            branch=IMPORT, capability='load_predict', applicability=f'合成 joblib 离线转换包：{manifest}')
    if number == 13:
        pack = load(root / 'references/zdt1.json')
        if digest(pack) != ZDT1_SHA:
            raise ValueError('五种子参考被修改')
        case = pack['items'][NSGA][ZDT1]
        rows[NSGA, ZDT1, 'synthetic'] = dict(rows[NSGA, 'fixed_population', 'synthetic'],
            branch=ZDT1, applicability='二维合成 ZDT1 五种子等预算末代前沿，不含现场搜索',
            reference='references/zdt1.json', reference_sha256=ZDT1_SHA,
            input_sha256=digest(case['inputs']))
    return rows


def validate_index(root, number, records, book, *, partial=False):
    expected = expected_records(root, number)
    required_keys = {k for k in expected if not partial or k[2] == 'synthetic'}
    batches = defaultdict(Counter)
    for row in records:
        group = row['platform'], row['client'], row['batch'], tuple(row['features'])
        batches[group][row['id'], row['branch'], row['scenario']] += 1
    required = Counter(required_keys)
    if not batches or any(group != required for group in batches.values()):
        raise ValueError(f'#{number} 分支或场景不完整')
    builds = {}
    expected_version = CPU2_VERSION if number in CPU2_TICKETS else VERSION
    for row in records:
        source = expected[row['id'], row['branch'], row['scenario']]
        if (any(row[k] != source[k] for k in ('reference', 'reference_sha256', 'input_sha256',
                                             'task', 'device', 'precision', 'rule_version', 'applicability', 'related_ids'))
                or row['implementation_version'] != SDK_VERSION or row['features'] != list(TICKETS[number].features)
                or row['rule_version'] != expected_version or row['approval'] != book['approval']
                or not preapproved(book, row['comparison_at'])
                or row['capability'] != source['capability'] or row['client'] != 'rust-sdk'
                or row['platform'] not in PLATFORMS or row['status'] not in ('passed', 'failed', 'blocked')):
            raise ValueError(f'#{number} 记录与冻结来源、适用范围或批准不匹配')
        if row['result'] is None:
            if (row['status'] == 'passed' or row['result_sha256'] is not None
                    or not isinstance(row['reason'], str) or not row['reason'].strip()):
                raise ValueError('无输出时须明确记录失败原因')
            continue
        if (row['status'] == 'blocked'
                or row['result'].startswith('controlled:') != (row['scenario'] == 'yangquan')):
            raise ValueError('实际结果与场景不匹配')
        perf = row['performance']
        host = PLATFORMS[row['platform']]
        if (not isinstance(perf, dict) or perf.get('method') != 'cold_process_with_json'
                or perf.get('memory') != host.memory
                or not isinstance(perf.get('binary_sha256'), str)
                or not re.fullmatch('[a-f0-9]{64}', perf['binary_sha256'])
                or any(not isinstance(perf.get(k), str) or not perf[k].strip() for k in ('cpu', 'os'))
                or type(perf.get('threads')) is not int or perf['threads'] != 1
                or type(perf.get('warmups')) is not int or perf['warmups'] != 0):
            raise ValueError('缺少独立进程测量')
        build = perf.get('build')
        group = row['platform'], row['batch']
        target = host.target
        if (not isinstance(build, dict) or build.get('profile') != 'release' or build.get('dirty') is not False
                or build.get('package') != TICKETS[number].package or build.get('target') != target
                or build.get('version') != row['implementation_version'] or build.get('features') != row['features']
                or not re.fullmatch('[0-9a-f]{40}', build.get('commit', ''))
                or any(not re.fullmatch('[0-9a-f]{64}', build.get(k, '')) for k in ('lock_sha256', 'source_sha256'))
                or not re.fullmatch('[0-9a-f]{40}', build.get('rustc_commit', ''))
                or not build.get('rustc', '').startswith('rustc ')
                or f"({build['rustc_commit'][:9]} " not in build['rustc']
                or build.get('binary_sha256') != perf['binary_sha256']
                or builds.setdefault(group, build) != build):
            raise ValueError('缺少匹配的 release 构建回执')
        if (build['source_sha256'], build['lock_sha256']) != committed(build['commit']):
            raise ValueError('源码或锁文件与声明的提交不符')
        _validate_cost(perf, perf.get('units'), perf.get('unit'))
        if number == 11:
            sample = perf.get('reload')
            if not isinstance(sample, dict) or not re.fullmatch('[0-9a-f]{64}', sample.get('prediction_sha256', '')):
                raise ValueError('缺少 DLinear 独立重载的预测摘要')
            _validate_cost(sample, perf['units'], 'windows')
        if number == 14:
            if set(perf.get('lengths', {})) != {'7', '128', '1024', '4096'}:
                raise ValueError('缺少扫描长度与峰值内存对照')
            for length, sample in perf['lengths'].items():
                if type(sample.get('checksum')) is not float or not math.isfinite(sample['checksum']):
                    raise ValueError('扫描长度测量缺少有效校验值')
                _validate_cost(sample, int(length), 'steps')


def _validate_cost(sample, units, unit):
    for key in ('wall_ns', 'peak_bytes'):
        values = sample.get(key)
        if not isinstance(values, list) or len(values) != 3 or any(type(x) is not int or x <= 0 for x in values):
            raise ValueError('缺少实际耗时或峰值内存')
    if (type(units) is not int or units <= 0 or unit not in ('steps', 'rows', 'proposals', 'evaluations', 'windows')
            or any(sample.get(k) != v for k, v in statistics(sample['wall_ns'], units, unit).items())):
        raise ValueError('工作量、延迟分位或吞吐量不符')


def validate_measurement(book, row, reference, result, *, issue=None):
    if row['id'] == DL:
        checksum = row['performance']['reload']['prediction_sha256']
        if any(digest(result['outputs'][key]) != checksum for key in ('updated_prediction', 'reloaded_prediction')):
            raise ValueError('DLinear 独立重载预测与实测不符')
    status, errors = evaluate(book, row['id'], row['branch'], row['scenario'], reference,
                              result['outputs'], row['comparison_at'], issue=issue, task=row['task'])
    if (workload(row['branch'], reference['inputs'], issue=issue) != (row['performance']['units'], row['performance']['unit'])
            or status != row['status'] or digest(errors) != digest(row['error'])
            or result['performance'] != row['performance'] or result['platform'] != row['platform']):
        raise ValueError(f"原生判定不符：{row['id']}/{row['branch']}")
