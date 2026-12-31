"""按冻结参考、原生求解和绑定索引逐项复核三端项目。公开核验无需安装 wheel。"""

import math
import re
from collections import Counter
from datetime import UTC, datetime

from bindings import FEATURES, ISSUE as BINDING_ISSUE
from bindings import _check_copies, _positive, key, validate_environment
from evidence import _instant, digest, load, preapproved, verify
from freeze import NSGA
from measure import PLATFORMS, statistics
from native import SDK_VERSION, ZDT1, _validate_cost, evaluate, workload
from provenance import git

ISSUE = 16
CLIENTS = ('rust-sdk', 'cli', 'pyo3')
_PACKAGES = {'rust-sdk': 'its-runtime', 'cli': 'its-cli', 'pyo3': 'its-python'}
_FEATURES = {'rust-sdk': ['dlinear', 'project', 'publication', 'ridge'], 'cli': ['project'], 'pyo3': FEATURES}
_SOURCE = ('id', 'task', 'branch', 'scenario', 'device', 'precision', 'capability', 'applicability',
           'related_ids', 'reference', 'reference_sha256', 'input_sha256', 'rule_version', 'approval')
_META = {'client', 'batch', 'input_sha256', 'comparison_at', 'platform'}
_RESPONSE = {'manifest', 'outputs', 'search'}
_HARDWARE = {'cpu', 'os', 'binary_sha256', 'threads', 'method', 'warmups', 'memory', 'build', 'measurement_sha256'}
_COLUMNS = ('wall_ns', 'peak_bytes')
_BINDING = ('call_ns', 'binding_ns', 'compute_ns', 'copies')
_SUMMARY = {'units', 'unit', 'latency_ns', 'units_per_second', 'receipt_sha256', 'response_sha256',
            'origin', 'observation_sha256'}


def sources(root, ids):
    # #15 的完整核验已包含冻结清单、#3 和每项上游 SDK。无需上一轮受控输出。
    cases = {}
    for number in (BINDING_ISSUE, 13):
        path = root / f'issues/{number}.json'
        verify(path, ids)
        for row in load(path)['records']:
            case = key(row)
            if case in cases or row['status'] != 'passed' or row['reason'] is not None:
                raise ValueError(f'#{number} 缺少唯一通过的来源：{case}')
            if number == 13:
                batch = row['batch']
                link = f'controlled:{batch}.json' if case[2] == 'yangquan' else 'runs/13.json'
                if not re.fullmatch(r'native-13-\d{8}T\d{12}Z', batch) or row['result'] != link:
                    raise ValueError(f'#13 求解来源与场景不符：{case}')
            cases[case] = row
    if (len({name for name, _, _ in cases}) != 16
            or Counter(scene for _, _, scene in cases) != {'synthetic': 41, 'yangquan': 39}):
        raise ValueError('项目来源必须覆盖 16 个规范 ID、41 个合成和 39 个受控分支')
    return cases


def command(controlled):
    invocation = 'python -B tools/reference/capture_projects.py --wheel "$WHEEL" --output "$OUT"'
    return invocation + (' --controlled "$PRIVATE"' if controlled else '')


def _origin(source):
    # 整行摘要也覆盖上一票的构建、成本、预批和原生引用，不能只凭相同输出跨场景借用。
    return dict(issue=13 if source['id'] == NSGA else BINDING_ISSUE, client=source['client'],
                batch=source['batch'], platform=source['platform'], result_sha256=source['result_sha256'],
                record_sha256=digest(source))


def _observation(row, result_sha256, perf):
    # 无原件时也能发现索引字段移位。受控原件的真实性仍待持有者按 receipt_sha256 复核。
    return digest(dict(metadata={k: row[k] for k in _META}, result_sha256=result_sha256,
                       performance={k: v for k, v in perf.items() if k != 'observation_sha256'}))


def _columns(client):
    return _COLUMNS + _BINDING if client == 'pyo3' else _COLUMNS


def _hardware(client):
    return _HARDWARE | {'python', 'numpy'} if client == 'pyo3' else _HARDWARE


def _check_times(perf, client):
    if any(not isinstance(perf.get(k), list) or len(perf[k]) != 3 for k in _columns(client)):
        raise ValueError('项目计量须有三个独立冷进程')
    if not all(map(_positive, perf['wall_ns'])) or not all(map(_positive, perf['peak_bytes'])):
        raise ValueError('项目耗时或峰值内存不符')
    if client != 'pyo3':
        return
    sizes = set()
    for wall, call, binding, compute, copies in zip(perf['wall_ns'], *(perf[k] for k in _BINDING), strict=True):
        _check_copies(copies)
        if set(copies) != {'project_json'} or copies['project_json']['count'] != 1:
            raise ValueError('项目绑定只计一次实际 JSON 交接')
        cost = copies['project_json']
        sizes.add(cost['bytes'])
        if (not all(map(_positive, (call, binding, compute))) or call > wall
                or call != binding + compute + cost['ns']):
            raise ValueError('绑定、复制和计算时间不能还原实际调用耗时')
    if len(sizes) != 1:
        raise ValueError('项目绑定三次复制字节数不同')


def _summary(measured, origin, units, unit):
    if not isinstance(measured, dict) or set(measured) != _META | _RESPONSE | {'hardware', 'trials'}:
        raise ValueError('项目实测回执字段不符')
    client, hardware, trials = measured['client'], measured['hardware'], measured['trials']
    if (client not in CLIENTS or not isinstance(hardware, dict) or set(hardware) != _hardware(client)
            or not isinstance(trials, list) or len(trials) != 3):
        raise ValueError('项目需要同一实测环境下三个独立冷进程')
    response = digest({k: measured[k] for k in _RESPONSE})
    columns = {k: [] for k in _columns(client)}
    fields = columns.keys() | {'response_sha256'}
    if client == 'pyo3':
        fields.add('extension_sha256')
    for trial in trials:
        if (not isinstance(trial, dict) or set(trial) != fields or trial['response_sha256'] != response
                or client == 'pyo3' and trial['extension_sha256'] != hardware['binary_sha256']):
            raise ValueError('项目各次实测的响应或加载的扩展不同')
        for field, column in columns.items():
            column.append(trial[field])
    _check_times(columns, client)
    perf = dict(**hardware, **columns, **statistics(columns['wall_ns'], units, unit),
                origin=origin, receipt_sha256=digest(measured), response_sha256=response)
    perf['observation_sha256'] = _observation(measured, digest(measured['outputs']), perf)
    return perf


def summarize(measured, source, units, unit):
    return _summary(measured, _origin(source), units, unit)


def _sha(value):
    return isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value)


def _check_builds(environments, host):
    # 以核过历史提交、工具链和测量目录的 wheel 为锚点，只允许包、特性和产物本身不同。
    wheel = environments['pyo3']
    validate_environment(wheel, host)
    build = wheel['build']
    if not git('ls-tree', '--name-only', build['commit'], '--', 'tools/reference/capture_projects.py'):
        raise ValueError('构建提交缺少三端项目采集入口')
    if len({env['binary_sha256'] for env in environments.values()}) != len(CLIENTS):
        raise ValueError('三端不得复用同一构建产物')
    common = {k: v for k, v in build.items() if k != 'wheel_sha256'}
    for client in ('rust-sdk', 'cli'):
        env = environments[client]
        expected = dict(common, package=_PACKAGES[client], features=_FEATURES[client], binary_sha256=env['binary_sha256'])
        if (env['build'] != expected or env['build']['dirty'] is not False
                or any(env[k] != wheel[k] for k in ('cpu', 'os', 'measurement_sha256'))):
            raise ValueError(f'{client} 构建、测量源码或主机与同批 wheel 不符')


def _check_cost(row, source, host):
    client, perf = row['client'], row['performance']
    if not isinstance(perf, dict) or set(perf) != _hardware(client) | set(_columns(client)) | _SUMMARY:
        raise ValueError('项目计量字段与调用端不符')
    if perf['origin'] != _origin(source):
        raise ValueError('项目来源摘要或批次不符')
    if (perf['method'] != 'cold_process_with_json' or perf['memory'] != host.memory
            or type(perf['threads']) is not int or perf['threads'] != 1
            or type(perf['warmups']) is not int or perf['warmups'] != 0):
        raise ValueError('项目独立进程计量环境不符')
    build = perf['build']
    if (not isinstance(build, dict) or build.get('package') != _PACKAGES[client]
            or not _sha(perf['binary_sha256']) or build.get('binary_sha256') != perf['binary_sha256']
            or build.get('dirty') is not False or build.get('features') != row['features']):
        raise ValueError('项目构建与调用端不符')
    _check_times(perf, client)
    previous = source['performance']
    _validate_cost(perf, previous['units'], previous['unit'])
    if (type(perf['units']) is not int or type(perf['units_per_second']) is not float
            or not all(map(_positive, perf['latency_ns'].values()))):
        raise ValueError('项目工作量、延迟或吞吐量类型不符')
    if (not _sha(perf['response_sha256']) or not _sha(perf['receipt_sha256'])
            or perf['observation_sha256'] != _observation(row, row['result_sha256'], perf)):
        raise ValueError('项目实测摘要与调用端、结果或计量不符')
    return {k: perf[k] for k in _hardware(client)}


def validate_projects(root, ids, records, book, *, partial):
    expected = sources(root, ids)
    required = {(case, client) for case in expected if not partial or case[2] == 'synthetic' for client in CLIENTS}
    if len(records) != len(required) or {(key(r), r['client']) for r in records} != required:
        raise ValueError('项目三端分支或场景缺失、重复或越界')
    batch, platform = records[0]['batch'], records[0]['platform']
    if not re.fullmatch(r'projects-16-\d{8}T\d{12}Z', batch) or platform not in PLATFORMS:
        raise ValueError('项目批次或平台不符')
    started = datetime.strptime(batch, 'projects-16-%Y%m%dT%H%M%S%fZ').replace(tzinfo=UTC)
    if not preapproved(book, started.isoformat()):
        raise ValueError('项目批次缺少预批')
    environments, responses, receipts = {}, {}, set()
    branches = {}
    for row in records:
        case, client = key(row), row['client']
        source = expected[case]
        if (any(row[k] != source[k] for k in _SOURCE)
                or row['implementation_version'] != SDK_VERSION
                or row['features'] != _FEATURES[client]
                or row['platform'] != platform or row['batch'] != batch
                or row['command'] != command(not partial)
                or not preapproved(book, row['comparison_at']) or _instant(row['comparison_at']) < started):
            raise ValueError(f'项目来源、批准、批次或调用范围不符：{case}/{client}')
        link = f'controlled:{batch}-{client}.json' if case[2] == 'yangquan' else f'runs/16-{client}.json'
        if (row['result'] != link or not _sha(row['result_sha256'])
                or row['status'] != 'passed' or row['reason'] is not None):
            raise ValueError(f'项目产物或通过状态不符：{case}/{client}')
        branches.setdefault(link, {}).setdefault(case[0], set()).add(case[1])
        error = row['error']
        if case[1] != ZDT1 and (
            not isinstance(error, dict) or set(error) != {'first_difference', 'max_abs'}
            or error['first_difference'] is not None or not isinstance(error['max_abs'], dict)
            or error['max_abs'].keys() != source['error']['max_abs'].keys()
            or any(type(v) is not float or not math.isfinite(v) or v < 0 for v in error['max_abs'].values())
        ):
            raise ValueError('项目误差字段或通过判定不符')
        env = _check_cost(row, source, PLATFORMS[platform])
        if environments.setdefault(client, env) != env:
            raise ValueError(f'{client} 项目构建或运行环境不一致')
        perf = row['performance']
        fingerprint = row['result_sha256'], perf['response_sha256'], digest(error)
        if responses.setdefault(case, fingerprint) != fingerprint or perf['receipt_sha256'] in receipts:
            raise ValueError(f'三端项目结果、清单或误差摘要不一致，或复用了回执：{case}')
        receipts.add(perf['receipt_sha256'])
    _check_builds(environments, PLATFORMS[platform])
    return branches


def validate_run(book, row, ref, measured):
    from project_case import check_result

    name, branch, scenario = key(row)
    if (any(measured.get(k) != row[k] for k in _META) or digest(ref['inputs']) != row['input_sha256']
            or digest(measured['outputs']) != row['result_sha256']):
        raise ValueError('项目原件与调用端、批次或输入输出摘要不符')
    perf = _summary(measured, row['performance']['origin'], *workload(branch, ref['inputs']))
    check_result(row, ref['inputs'], {k: measured[k] for k in _RESPONSE})
    status, error = evaluate(book, name, branch, scenario, ref, measured['outputs'], row['comparison_at'])
    if (status != 'passed' or row['status'] != status or digest(error) != digest(row['error'])
            or digest(perf) != digest(row['performance'])):
        raise ValueError(f'项目原件与预批判定或实测不符：{name}/{branch}')
