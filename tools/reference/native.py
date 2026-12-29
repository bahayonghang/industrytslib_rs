"""按预批表核对 SDK 产物。这里只裁定指定算子或分支，不更新迁移清单。"""

import re

from evidence import difference, digest, load, numerical_rule, preapproved
from freeze import NSGA, SCAN
from rules import VERSION
from zdt1 import assess

PREPROCESS = ('direct:preprocess:impute_forward_fill', 'direct:preprocess:series_difference',
              'direct:preprocess:smooth_moving_average')
TICKETS = {4: PREPROCESS, 13: (NSGA,), 14: (SCAN,)}
EXAMPLES = {4: 'preprocess_reference', 13: 'solver_reference', 14: 'scan_reference'}
CAPABILITIES = {4: 'preprocess', 13: 'solve', 14: 'selective_scan'}
SDK_VERSION = '0.1.0'
PEAK_METHOD = {'win32-AMD64': 'PeakWorkingSetSize', 'linux-x86_64': 'wait4_maxrss'}
ZDT1 = 'synthetic_zdt1_2d'
ZDT1_SHA = '753d0957632f865ec1b0dd47dc9996f495db79fb8e4874cb2c6c528a096cebb5'


def evaluate(book, name, branch, scenario, case, outputs, stamp):
    if not preapproved(book, stamp):
        return 'difference_only', None
    ref = case['outputs']
    if branch == ZDT1:
        if name != NSGA or scenario != 'synthetic':
            raise ValueError('随机协议只覆盖合成 ZDT1')
        return assess(case['inputs'], ref, outputs, book)

    bindings = book['bindings'][name]
    maximum = {}

    def inspect(expected, actual, path, key):
        if key not in bindings:
            if not isinstance(expected, dict) or not expected:
                raise ValueError(f'输出未绑定：{name}/{path}')
            if not isinstance(actual, dict) or expected.keys() != actual.keys():
                return path or 'outputs'
            first = None
            for child, value in expected.items():
                nested = child if key in ('', 'whole', 'chunk_diagnostic') else f'{key}.{child}'
                location = f'{path}.{child}' if path else child
                issue = inspect(value, actual[child], location, nested)
                first = first or issue
            return first
        field = bindings[key]
        if field['output'] == 'exact':
            return difference(expected, actual, path, None, maximum)
        scope = dict(id=name, task=name.split(':')[1], output=field['output'], device='cpu',
                     precision='float32' if name == SCAN else 'float64',
                     unit=field['unit'].replace('$sample', book['sample_units'][scenario]))
        rule = numerical_rule(book, scope)
        if rule is None:
            raise ValueError(f'没有唯一的预批档位：{name}/{key}')
        return difference(expected, actual, path, rule, maximum)

    first = inspect(ref, outputs, '', '')
    return ('failed' if first else 'passed'), {'max_abs': maximum, 'first_difference': first}


def expected_records(root, number):
    records = load(root / 'issues/3.json')['records']
    rows = {(r['id'], r['branch'], r['scenario']): r for r in records
            if r['id'] in TICKETS[number] and not (number == 14 and r['scenario'] != 'synthetic')}
    for (_, branch, scenario), row in rows.items():
        row['applicability'] = 'CPU 短序列扫描，不含整模型' if number == 14 else f'{scenario}/{branch}'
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


def validate_index(root, number, records, book):
    expected = expected_records(root, number)
    if (len(records) != len(expected)
            or {(r['id'], r['branch'], r['scenario']) for r in records} != expected.keys()):
        raise ValueError(f'#{number} 分支或场景不完整')
    for row in records:
        source = expected[row['id'], row['branch'], row['scenario']]
        if (any(row[k] != source[k] for k in ('reference', 'reference_sha256', 'input_sha256',
                                             'task', 'device', 'precision', 'rule_version', 'applicability', 'related_ids'))
                or row['implementation_version'] != SDK_VERSION or row['features']
                or row['rule_version'] != VERSION or row['approval'] != book['approval']
                or not preapproved(book, row['comparison_at'])
                or row['capability'] != CAPABILITIES[number] or row['client'] != 'rust-sdk'
                or row['status'] not in ('passed', 'failed') or row['result'] is None
                or row['result'].startswith('controlled:') != (row['scenario'] == 'yangquan')):
            raise ValueError(f'#{number} 记录与冻结来源、适用范围或批准不匹配')
        perf = row['performance']
        if (not isinstance(perf, dict) or perf.get('method') != 'cold_process_with_json'
                or row['platform'] not in PEAK_METHOD or perf.get('memory') != PEAK_METHOD[row['platform']]
                or not isinstance(perf.get('binary_sha256'), str)
                or not re.fullmatch('[a-f0-9]{64}', perf['binary_sha256'])
                or any(not isinstance(perf.get(k), str) or not perf[k].strip() for k in ('cpu', 'os'))
                or type(perf.get('threads')) is not int or perf['threads'] != 1
                or type(perf.get('warmups')) is not int or perf['warmups'] != 0):
            raise ValueError('缺少独立进程测量')
        samples = [perf]
        if number == 14:
            if set(perf.get('lengths', {})) != {'7', '128', '1024', '4096'}:
                raise ValueError('缺少扫描长度与峰值内存对照')
            samples.extend(perf['lengths'].values())
        for sample in samples:
            for key in ('wall_ns', 'peak_bytes'):
                values = sample.get(key)
                if not isinstance(values, list) or len(values) != 3 or any(type(x) is not int or x <= 0 for x in values):
                    raise ValueError('缺少实际耗时或峰值内存')


def validate_measurement(book, row, reference, result):
    status, errors = evaluate(book, row['id'], row['branch'], row['scenario'], reference,
                              result['outputs'], row['comparison_at'])
    if (status != row['status'] or digest(errors) != digest(row['error'])
            or result['performance'] != row['performance'] or result['platform'] != row['platform']):
        raise ValueError(f"原生判定不符：{row['id']}/{row['branch']}")
