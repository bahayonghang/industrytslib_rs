"""按真实执行的测试名称核对数据源；不把测试进程耗时当作单次查询延迟。"""

import hashlib
import re
from typing import NamedTuple

from evidence import ROOT, _instant, digest, load
from measure import PLATFORMS, statistics
from provenance import committed


class Suite(NamedTuple):
    issue: int
    package: str
    target: str
    features: tuple
    containers: tuple = ()
    exact: str | None = None

    @property
    def binary(self):
        # 两代服务和停服场景必须来自同一个客户端构建。
        return self.package, self.target, self.features


SUITES = {
    'sqlite': Suite(6, 'its-data', 'sql', ('files', 'sqlite')),
    'postgres': Suite(6, 'its-data', 'sql', ('files', 'postgres'), ('PG',)),
    'influx2': Suite(8, 'its-data', 'influx_service', ('influx',), ('INFLUX2',), 'influx2_flux_history'),
    'influx3': Suite(8, 'its-data', 'influx_service', ('influx',), ('INFLUX3',), 'influx3_sql_history'),
    'disconnected': Suite(8, 'its-data', 'influx_service', ('influx',), ('INFLUX2', 'INFLUX3'),
                          'disconnected_read_retries_once_but_never_replays_write'),
    'live': Suite(9, 'its-data', 'live', ('files',)),
    'live_windows': Suite(9, 'its-dataset', 'live_windows', ('files',)),
}
# SQL Server 独立引用契约，不改动已发布 #6/#8/#9 锁定的 history.json 摘要。
OPTIONAL_SUITES = {
    'mssql': Suite(7, 'its-data', 'mssql', ('files', 'mssql'), ('MSSQL',)),
}
ALL_SUITES = {**SUITES, **OPTIONAL_SUITES}
ISSUES = {suite.issue for suite in SUITES.values()}
CAPTURE_ISSUES = {suite.issue for suite in ALL_SUITES.values()}
REFERENCE = 'references/history.json'
REFERENCE_DIGEST = 'a41225c196c42caa247a154c61b986db14f7b37f91ab4abbc5764461e24798e1'
MSSQL_REFERENCE = 'references/history-mssql.json'
MSSQL_REFERENCE_DIGEST = 'b2e1ce731d8a24b766ba506ce5708f858bdcc07a57a08e2847e75df8b1e2d0a7'
SCENARIO = 'revision-history'


def contracts(root, *, include_optional=False):
    pack = load(root / REFERENCE)
    if digest(pack) != REFERENCE_DIGEST:
        raise ValueError('服务版本、输入或验收用例与冻结记录不符')
    cases = dict(pack['items'][SCENARIO])
    fixture = cases['live']['inputs']
    actual = hashlib.sha256((ROOT / fixture['fixture']).read_bytes()).hexdigest()
    if cases.keys() != SUITES.keys() or any(c['inputs']['fixture_sha256'] != actual for c in cases.values()):
        raise ValueError('数据源未共用冻结的修订记录')
    if include_optional:
        mssql_pack = load(root / MSSQL_REFERENCE)
        if MSSQL_REFERENCE_DIGEST is not None and digest(mssql_pack) != MSSQL_REFERENCE_DIGEST:
            raise ValueError('SQL Server 参考契约摘要不符')
        mssql_cases = mssql_pack['items'][SCENARIO]
        if mssql_cases.keys() != OPTIONAL_SUITES.keys() or any(
                c['inputs']['fixture_sha256'] != actual for c in mssql_cases.values()):
            raise ValueError('SQL Server 数据源未共用冻结的修订记录')
        cases.update(mssql_cases)
    return cases


def reference_info(name, root=None):
    if name in OPTIONAL_SUITES:
        checksum = MSSQL_REFERENCE_DIGEST
        if checksum is None and root is not None:
            checksum = digest(load(root / MSSQL_REFERENCE))
        return MSSQL_REFERENCE, checksum
    return REFERENCE, REFERENCE_DIGEST


def check_observed(name, case, outputs):
    if outputs != case['outputs']:
        raise ValueError(f'{name} 实测用例与指定协议、预期行为不符')


def checked_tests(suite, text):
    spec = ALL_SUITES[suite]
    names = sorted(re.findall(r'^test ([^\s]+) \.\.\. ok\s*$', text, re.M))
    result = re.findall(r'^test result: ok\. (\d+) passed; 0 failed; 0 ignored; 0 measured;', text, re.M)
    if (not names or len(set(names)) != len(names) or result != [str(len(names))]
            or spec.exact and names != [spec.exact]
            or spec.target == 'sql' and not all(name.startswith(suite + '::') for name in names)):
        raise ValueError(f'{suite} 未实际执行完整的指定测试')
    return names


def summarize(trials):
    if len(trials) != 3 or not trials[0]['tests'] or any(t['tests'] != trials[0]['tests'] for t in trials):
        raise ValueError('三个冷进程没有执行相同的测试用例')
    times = [t['wall_ns'] for t in trials]
    peaks = [t['peak_bytes'] for t in trials]
    if not all(type(v) is int and v > 0 for v in times + peaks):
        raise ValueError('缺少实测时间或峰值')
    return dict(wall_ns=times, peak_bytes=peaks, **statistics(times, 1, 'suite'))


def require_suites(issue, records):
    required = {name for name, suite in ALL_SUITES.items() if suite.issue == issue}
    if len(records) != len(required) or {r['branch'] for r in records} != required:
        raise ValueError(f'#{issue} 数据源场景重复或不完整')


def identity(name, case, *, root=None):
    suite = ALL_SUITES[name]
    ref, ref_sha = reference_info(name, root=root)
    return dict(id=None, related_ids=case['inputs']['downstream'], scenario=SCENARIO,
                task='data', branch=name, client='rust-sdk', device='cpu', precision='exact',
                capability=suite.target, features=list(suite.features), rule_version='history-v1',
                applicability=case['inputs']['protocol'], reference=ref, reference_sha256=ref_sha,
                input_sha256=digest(case['inputs']), result=f'runs/{suite.issue}.json',
                status='contract_verified', error=None, reason=None,
                approval=None,
                command=f'python -B -S tools/reference/capture_services.py --issue {suite.issue} --output "$OUT"')


def validate_release(name, suite, row, tests):
    """核对冷启动集成测试共同的构建来源、计量范围和三个样本。"""
    platform = PLATFORMS.get(row['platform'])
    perf = row['performance']
    if (not platform or not _instant(row['comparison_at'])
            or not re.fullmatch('[0-9a-f]{40}', row['implementation_version'])
            or not isinstance(perf, dict) or perf.get('method') != 'cold_release_test'
            or perf.get('memory') != platform.memory or type(perf.get('threads')) is not int
            or perf['threads'] != 1 or type(perf.get('warmups')) is not int or perf['warmups'] != 0
            or not all(isinstance(perf.get(k), str) and perf[k].strip() for k in ('cpu', 'os'))
            or not isinstance(perf.get('binary_sha256'), str)
            or not re.fullmatch('[0-9a-f]{64}', perf['binary_sha256'])):
        raise ValueError(f'{name} 缺少实测环境或程序摘要')
    build = perf.get('build')
    if (not isinstance(build, dict) or build.get('commit') != row['implementation_version']
            or build.get('dirty') is not False or build.get('profile') != 'release'
            or build.get('binary_sha256') != perf['binary_sha256']
            or build.get('package') != suite.package or build.get('features') != list(suite.features)
            or build.get('test') != suite.target or build.get('target') != platform.target
            or not isinstance(build.get('rustc_commit'), str) or not isinstance(build.get('rustc'), str)
            or not re.fullmatch('[0-9a-f]{40}', build['rustc_commit'])
            or f"({build['rustc_commit'][:9]} " not in build['rustc']
            or (build.get('source_sha256'), build.get('lock_sha256')) != committed(build['commit'])):
        raise ValueError(f'{name} 实测与原生构建不符')
    if not all(isinstance(perf.get(k), list) and len(perf[k]) == 3 for k in ('wall_ns', 'peak_bytes')):
        raise ValueError(f'{name} 缺少三个独立进程')
    cost = summarize([dict(tests=tests, wall_ns=t, peak_bytes=p)
                      for t, p in zip(perf['wall_ns'], perf['peak_bytes'])])
    if any(perf.get(k) != v or type(perf[k]) is not type(v) for k, v in cost.items()):
        raise ValueError(f'{name} 延迟或吞吐不符')
    return build


def validate_services(root, issue, records):
    require_suites(issue, records)
    cases = contracts(root, include_optional=issue == 7)
    groups = set()
    binaries = {}
    images = {}
    for row in records:
        name = row['branch']
        case = cases[name]
        suite = ALL_SUITES[name]
        if any(row[k] != v for k, v in identity(name, case, root=root).items()):
            raise ValueError(f'{name} 数据源记录与版本、范围或命令不匹配')
        batch = row['batch'], row['platform'], row['implementation_version']
        perf = row['performance']
        build = validate_release(name, suite, row, case['outputs']['tests'])
        # libsqlite3-sys 0.40.0 的 bundled 引擎。编译器可随主机变化，但须有名字和版本。
        if name == 'sqlite' and (
                perf.get('sqlite') != '3.54.1' or not isinstance(perf.get('cc'), str)
                or not re.fullmatch(r'(?:msvc|gcc|clang)-[0-9][A-Za-z0-9 ._()+-]{0,95}', perf['cc'])):
            raise ValueError('SQLite 版本或 C 编译器版本不符')
        if name == 'mssql' and (
                not isinstance(perf.get('sql_server'), str)
                or not re.fullmatch(r'16\.[0-9]+\.[0-9]+\.[0-9]+', perf['sql_server'])):
            raise ValueError('SQL Server 版本不符')
        refs = case['inputs']['images']
        ids = perf.get('image_ids')
        if perf.get('images') != refs or not isinstance(ids, list) or len(ids) != len(refs):
            raise ValueError(f'{name} 缺少实测镜像或与冻结版本不符')
        for ref, image in zip(refs, ids):
            if (not isinstance(image, str) or not re.fullmatch(r'sha256:[a-f0-9]{64}', image)
                    or images.setdefault(ref, image) != image):
                raise ValueError(f'{name} 运行和停服的镜像身份不符')
        if binaries.setdefault(suite.binary, build['binary_sha256']) != build['binary_sha256']:
            raise ValueError(f'{name} 实测与原生构建不符')
        groups.add((*batch, build['rustc_commit']))
    if len(groups) != 1:
        raise ValueError(f'#{issue} 实测批次或来源不一致')
