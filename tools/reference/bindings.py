"""用标准库复核已安装 wheel 的分支、构建来源和三个独立进程的回执。"""

import hashlib
import re
import subprocess
import tomllib

from freeze import DL, RIDGE
from measure import PLATFORMS, statistics
from native import SDK_VERSION, _validate_cost, evaluate, workload
from provenance import committed, git
from ridge_import import IMPORT

from evidence import digest, load, preapproved, verify, verify_freeze

ISSUE = 15
NATIVE_ISSUES = (4, 5, 10, 11)
CLIENT = 'pyo3'
FEATURES = ['cpu']
MEASUREMENT_PATH = 'tools/reference'


def measurement_digest(commit):
    # 父进程、冷进程和两者导入的本地模块都在同一棵树中，不改变原生源码摘要口径。
    tree = git('ls-tree', '-r', commit, '--', MEASUREMENT_PATH)
    return hashlib.sha256(tree).hexdigest()


def key(row):
    return row['id'], row['branch'], row['scenario']


def sources(root, ids):
    """只读已发布的 SDK 索引。新受控复算无需持有上一轮私有输出。"""
    verify_freeze(root)
    verify(root / 'issues/3.json', ids)
    references = {key(row): row['result_sha256'] for row in load(root / 'issues/3.json')['records']}
    cases = {}
    for number in NATIVE_ISSUES:
        path = root / f'issues/{number}.json'
        # SDK 复核负责按 expected_records 校验完整分支（含转换包）、预批、输入和实测。
        verify(path, ids)
        for row in load(path)['records']:
            case = key(row)
            if row['status'] != 'passed' or case in cases:
                raise ValueError(f'#{number} 缺少唯一通过的 SDK 对照：{case}')
            source = {
                k: row[k]
                for k in (
                    'id',
                    'task',
                    'branch',
                    'scenario',
                    'device',
                    'precision',
                    'capability',
                    'applicability',
                    'related_ids',
                    'reference',
                    'reference_sha256',
                    'input_sha256',
                    'rule_version',
                    'approval',
                )
            }
            # 平台属于各自的实测。Linux 复算也要指明所引用的 Windows SDK 批次。
            reference = (RIDGE, 'rank_deficient', 'synthetic') if case[1] == IMPORT else case
            source['native'] = {
                'issue': number,
                'batch': row['batch'],
                'platform': row['platform'],
                'result_sha256': row['result_sha256'],
                'reference_output_sha256': references[reference],
            }
            cases[case] = source
    return cases


def command(controlled):
    invocation = 'python -B tools/reference/capture_bindings.py --wheel "$WHEEL" --output "$OUT"'
    return invocation + (' --controlled "$PRIVATE"' if controlled else '')


def exception_code(name):
    if name == DL:
        return 'invalid_shape'
    if name == RIDGE:
        return 'invalid_ridge'
    return 'invalid_preprocess'


def _check_project(commit):
    # 旧版 SDK 同样有真实的源码和锁摘要，但当时可能还没有 Python 扩展。
    def manifest(path):
        try:
            return tomllib.loads(git('cat-file', 'blob', f'{commit}:{path}').decode())
        except subprocess.CalledProcessError as exc:
            raise ValueError(f'绑定源码提交缺少 {path}') from exc

    workspace = manifest('Cargo.toml')['workspace']['package']
    crate = manifest('crates/its-python/Cargo.toml')
    pyproject = manifest('crates/its-python/pyproject.toml')
    lock = [p['version'] for p in manifest('Cargo.lock')['package'] if p['name'] == 'its-python']
    package = crate['package']
    project = pyproject['project']
    maturin = pyproject['tool']['maturin']
    if (
        workspace['version'] != SDK_VERSION
        or package['name'] != 'its-python'
        or package['version'] not in (SDK_VERSION, {'workspace': True})
        or 'cpu' not in crate['features']
        or lock != [SDK_VERSION]
        or project['name'] != 'industrytslib-rs'
        or not (project.get('version') == SDK_VERSION or 'version' in project.get('dynamic', []))
        or maturin['module-name'] != 'industrytslib_rs._native'
        or maturin['bindings'] != 'pyo3'
        or maturin['features'] != FEATURES
        or not maturin['locked']
        or not maturin['no-default-features']
    ):
        raise ValueError('绑定项目版本、特性或扩展名称与源码不符')


def validate_environment(environment, host):
    build = environment['build']
    if (
        not isinstance(build, dict)
        or build.get('dirty') is not False
        or build.get('package') != 'its-python'
        or build.get('version') != SDK_VERSION
        or build.get('profile') != 'release'
        or build.get('features') != FEATURES
        or build.get('target') != host.target
        or build.get('binary_sha256') != environment['binary_sha256']
        or any(
            not isinstance(build.get(k), str) or not re.fullmatch('[0-9a-f]{64}', build[k])
            for k in ('binary_sha256', 'wheel_sha256')
        )
        or any(
            not isinstance(build.get(k), str) or not re.fullmatch('[0-9a-f]{40}', build[k])
            for k in ('commit', 'rustc_commit')
        )
        or not isinstance(build.get('rustc'), str)
        or not build['rustc'].startswith('rustc ')
        or f'({build["rustc_commit"][:9]} ' not in build['rustc']
        or any(
            not isinstance(environment[k], str) or not environment[k].strip() for k in ('cpu', 'os', 'python', 'numpy')
        )
        or not re.fullmatch(r'CPython 3\.(?:1[2-9]|[2-9]\d)\.\d+', environment['python'])
        or not re.fullmatch(r'2\.\d+\.\d+', environment['numpy'])
    ):
        raise ValueError('绑定 release 构建、解释器或平台不匹配')
    if committed(build['commit']) != (build.get('source_sha256'), build.get('lock_sha256')):
        raise ValueError('绑定源码或锁文件与声明的提交不符')
    _check_project(build['commit'])
    if environment.get('measurement_sha256') != measurement_digest(build['commit']):
        raise ValueError('绑定测量脚本与登记提交不符')


def _positive(value):
    return type(value) is int and value > 0


def _check_copies(copies):
    if not isinstance(copies, dict) or not copies:
        raise ValueError('绑定缺少实际复制原因')
    for reason, cost in copies.items():
        if (
            not isinstance(reason, str)
            or not reason.strip()
            or not isinstance(cost, dict)
            or set(cost) != {'count', 'bytes', 'ns'}
            or not _positive(cost['count'])
            or not _positive(cost['bytes'])
            or type(cost['ns']) is not int
            or cost['ns'] < 0
        ):
            raise ValueError('绑定复制次数、字节数或耗时不符')


def mask_digest(name, case):
    """每个预处理分支只执行一步。原来缺失且变成有效数值才算填补。"""
    if not name.startswith('direct:preprocess:'):
        return None
    inputs = case['inputs']
    masks = []
    for column in inputs['parameters']['columns']:
        before = inputs['missing'][column]
        after = case['outputs']['missing'][column]
        filled = [old and not new for old, new in zip(before, after, strict=True)]
        masks.append([column, before, filled])
    return digest(masks)


def summarize(measured, units, unit, *, masks):
    """保留一份原始输出，另外两次用逐次输出摘要复核；计量不参与确定性比较。"""
    trials = measured.get('trials')
    if (
        not isinstance(trials, list)
        or len(trials) != 3
        or not isinstance(measured.get('hardware'), dict)
        or 'binary_sha256' not in measured['hardware']
        or not isinstance(measured.get('exception_code'), str)
    ):
        raise ValueError('绑定须有三个独立冷进程')
    hardware = measured['hardware']
    result = digest(measured['outputs'])
    columns = {k: [] for k in ('wall_ns', 'peak_bytes', 'call_ns', 'binding_ns', 'compute_ns', 'copies')}
    fields = columns.keys() | {'result_sha256', 'exception_code', 'extension_sha256'}
    if masks is not None:
        fields.add('mask_sha256')
    for trial in trials:
        if (
            not isinstance(trial, dict)
            or set(trial) != fields
            or trial.get('mask_sha256') != masks
            or trial['result_sha256'] != result
            or trial['exception_code'] != measured['exception_code']
            or trial['extension_sha256'] != hardware['binary_sha256']
        ):
            raise ValueError('绑定各次实测的结果、掩码、异常或加载的扩展不同')
        for field, values in columns.items():
            values.append(trial[field])
    return dict(**hardware, **columns, **statistics(columns['wall_ns'], units, unit), receipt_sha256=digest(measured))


def validate_run(book, row, ref, measured):
    name, branch, scenario = key(row)
    status, error = evaluate(book, name, branch, scenario, ref, measured['outputs'], row['comparison_at'])
    performance = summarize(measured, *workload(branch, ref['inputs']), masks=mask_digest(name, ref))
    if (
        measured.get('platform') != row['platform']
        or digest(performance) != digest(row['performance'])
        or digest(ref['outputs']) != performance['native']['reference_output_sha256']
        or status != row['status']
        or digest(dict(error, exception_code=measured['exception_code'])) != digest(row['error'])
    ):
        raise ValueError(f'绑定回执与预批判定或实测不符：{name}/{branch}')


def validate_bindings(root, ids, records, book, *, partial):
    expected = sources(root, ids)
    required = {k for k in expected if not partial or k[2] == 'synthetic'}
    if len(records) != len(required) or {key(row) for row in records} != required:
        raise ValueError('绑定分支或场景重复、不完整')
    batch = records[0]['batch']
    platform = records[0]['platform']
    if not re.fullmatch(r'bindings-15-\d{8}T\d{12}Z', batch) or platform not in PLATFORMS:
        raise ValueError('绑定批次或平台不符')
    host = PLATFORMS[platform]
    environment = None
    for row in records:
        name, branch, scenario = key(row)
        source = expected[name, branch, scenario]
        native = source.pop('native')
        if (
            any(row[k] != v for k, v in source.items())
            or not preapproved(book, row['comparison_at'])
            or row['client'] != CLIENT
            or row['features'] != FEATURES
            or row['implementation_version'] != SDK_VERSION
            or row['platform'] != platform
            or row['batch'] != batch
            or row['command'] != command(not partial)
            or row['status'] not in ('passed', 'failed')
            or row['status'] == 'passed'
            and row['reason'] is not None
        ):
            raise ValueError(f'绑定来源、范围或批准不符：{name}/{branch}')
        if row['result'] is None:
            if (
                row['status'] != 'failed'
                or row['performance'] is not None
                or row['error'] != {'first_difference': 'execution', 'native': native}
            ):
                raise ValueError('绑定无输出须明确记录失败')
            continue
        link = f'controlled:{batch}.json' if scenario == 'yangquan' else 'runs/15.json'
        perf = row['performance']
        if (
            row['result'] != link
            or not isinstance(perf, dict)
            or perf.get('native') != native
            or not isinstance(row['error'], dict)
            or row['error'].get('exception_code') != exception_code(name)
            or set(row['error']) != {'exception_code', 'max_abs', 'first_difference'}
            or not isinstance(row['error']['max_abs'], dict)
            or (row['status'] == 'passed') != (row['error'].get('first_difference') is None)
        ):
            raise ValueError(f'绑定实测、原生摘要或异常不符：{name}/{branch}')
        current = {k: perf.get(k) for k in (
            'build', 'binary_sha256', 'measurement_sha256', 'os', 'cpu', 'python', 'numpy'
        )}
        if environment is None:
            validate_environment(current, host)
            environment = current
        if (
            environment != current
            or perf.get('method') != 'cold_process_with_json'
            or perf.get('memory') != host.memory
            or type(perf.get('threads')) is not int
            or perf['threads'] != 1
            or type(perf.get('warmups')) is not int
            or perf['warmups'] != 0
            or not isinstance(perf.get('receipt_sha256'), str)
            or not re.fullmatch('[a-f0-9]{64}', perf['receipt_sha256'])
            or any(not isinstance(perf.get(k), list) or len(perf[k]) != 3
                   for k in ('call_ns', 'binding_ns', 'compute_ns', 'copies'))
        ):
            raise ValueError('绑定运行环境或独立进程计量不符')
        _validate_cost(perf, perf.get('units'), perf.get('unit'))
        for wall, call, binding, compute, copies in zip(
            perf['wall_ns'], perf['call_ns'], perf['binding_ns'], perf['compute_ns'], perf['copies'], strict=True
        ):
            _check_copies(copies)
            if (not all(map(_positive, (call, binding, compute))) or call > wall
                    or call != binding + compute + sum(cost['ns'] for cost in copies.values())):
                raise ValueError('绑定、快照和计算时间不能还原实际调用耗时')
