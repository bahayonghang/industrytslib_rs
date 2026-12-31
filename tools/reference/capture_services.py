"""运行修订历史的 release 验收。每次实库测量都启动全新容器，启动和编译不计入测试进程。"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from build import compiler_tools, sha256, source, target_dir, toolchain
from evidence import ROOT, digest, inventory, load, save, verify
from measure import HOST, PLATFORMS, describe, run
from native import SDK_VERSION
from services import (ALL_SUITES, CAPTURE_ISSUES, ISSUES, SCENARIO, check_observed, checked_tests,
                      contracts, identity, summarize)


def compile_tests(suite, compiler, *, build_path=None):
    target = PLATFORMS[HOST].target
    build = target_dir(compiler)
    cargo, env = compiler_tools(build_path)
    args = [cargo, 'test', '--locked', '--release', '--no-run', '--no-default-features',
            '--target', target, '--target-dir', str(build), '-p', suite.package,
            '--features', ','.join(suite.features), '--test', suite.target,
            '--message-format=json-render-diagnostics']
    messages = subprocess.check_output(args, cwd=ROOT, env=env)
    artifacts = [m for m in map(json.loads, messages.splitlines()) if m['reason'] == 'compiler-artifact'
                 and m['target']['kind'] in (['test'], ['bin'])]
    return (build / target / 'release').resolve(), artifacts


def release_program(suite, release, item):
    if not item.get('executable'):
        raise ValueError(f'{suite.target} 缺少可执行文件')
    program = Path(item['executable']).resolve(strict=True)
    manifest = ROOT / 'crates' / suite.package / 'Cargo.toml'
    profile = item['profile']
    if (Path(item['manifest_path']).resolve() != manifest.resolve()
            or not item['package_id'].endswith('#' + SDK_VERSION)
            or item['features'] != list(suite.features) or item['reason'] != 'compiler-artifact'
            or profile['test'] is not (item['target']['kind'] == ['test'])
            or profile['debug_assertions'] or profile['opt_level'] != '3'
            # Cargo 可按包和单元哈希拆分目录，不能假设测试总在 release/deps。
            or not program.is_relative_to(release) or not program.is_file()
            or profile['test'] and not program.stem.startswith(suite.target + '-')):
        raise ValueError(f'{suite.target} 不是指定后端的 release 程序')
    return program


def test_details(suite, origin, compiler, program):
    details = describe(program)
    receipt = dict(**origin, **compiler, package=suite.package, features=list(suite.features),
                   profile='release', test=suite.target, target=PLATFORMS[HOST].target,
                   binary_sha256=details['binary_sha256'])
    details.update(method='cold_release_test', build=receipt)
    return details


def build_test(suite, origin, compiler):
    release, artifacts = compile_tests(suite, compiler)
    item, = [m for m in artifacts if m['target']['kind'] == ['test'] and m['target']['name'] == suite.target]
    program = release_program(suite, release, item)
    return program, test_details(suite, origin, compiler, program)


def observed_images(name, case):
    # 按容器实际使用的镜像 ID 反查，不能以脚本里的标签代替启动结果。
    refs = case['inputs']['images']
    ids = []
    for driver, ref in zip(ALL_SUITES[name].containers, refs, strict=True):
        cid = os.environ[f'ITS_{driver}_CONTAINER']
        actual = subprocess.check_output(
            ['docker', 'container', 'inspect', '--format', '{{.Image}}', cid], text=True).strip()
        expected = subprocess.check_output(
            ['docker', 'image', 'inspect', '--format', '{{.Id}}', ref], text=True).strip()
        if actual != expected or not re.fullmatch(r'sha256:[a-f0-9]{64}', actual):
            raise ValueError(f'{name} 实际启动的容器与冻结镜像不符')
        ids.append(actual)
    if ids:
        print(f'{name} 镜像核验：{", ".join(ids)}', flush=True)
    return dict(images=refs, image_ids=ids)


def trial(name, program, case):
    suite = ALL_SUITES[name]
    command = [program, '--test-threads=1', '--color', 'never', '--format', 'pretty']
    forward = ()
    if name == 'sqlite':
        command.append('--show-output')
    elif name == 'postgres':
        forward = ('ITS_PG_ADMIN_URL', 'ITS_PG_READER_URL', 'ITS_PG_WRITER_URL')
        command.extend(['--ignored', 'postgres::'])
    elif name == 'mssql':
        forward = (
            'ITS_MSSQL_PORT',
            'ITS_MSSQL_ADMIN_USER', 'ITS_MSSQL_ADMIN_PASSWORD',
            'ITS_MSSQL_READER_USER', 'ITS_MSSQL_READER_PASSWORD',
            'ITS_MSSQL_WRITER_USER', 'ITS_MSSQL_WRITER_PASSWORD',
            'ITS_MSSQL_CERT_PATH', 'ITS_MSSQL_WRONG_CERT_PATH',
        )
        command.extend(['--show-output', '--ignored'])
    elif suite.exact:
        forward = tuple(f'ITS_{driver}_{field}' for driver in suite.containers for field in ('URL', 'TOKEN'))
        command.extend(['--ignored', '--exact', suite.exact])
    runtime = observed_images(name, case)
    try:
        data, elapsed, peak = run(command, b'', cwd=ROOT / 'crates' / suite.package, forward=forward)
    except RuntimeError:
        if name == 'mssql':
            temp_dir = tempfile.gettempdir()
            diag_env = {
                'PATH': '', 'RAYON_NUM_THREADS': '1',
                'TMPDIR': temp_dir, 'TMP': temp_dir, 'TEMP': temp_dir,
            }
            if sys.platform == 'win32':
                diag_env['SYSTEMROOT'] = os.environ['SYSTEMROOT']
            for key in forward:
                diag_env[key] = os.environ[key]
            proc = subprocess.run(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, env=diag_env, cwd=ROOT / 'crates' / suite.package,
            )
            secrets = sorted(
                {
                    os.environ[k] for k in forward
                    if any(tag in k for tag in ('PASSWORD', 'USER', 'CERT', 'TOKEN', 'URL'))
                    and os.environ.get(k)
                },
                key=len, reverse=True,
            )
            pattern = re.compile(r'^(running |test |failures:|---- |thread |panicked at|  left:| right:|test result:)')
            for line in proc.stdout.decode('utf-8', errors='replace').splitlines():
                for secret in secrets:
                    line = line.replace(secret, '<redacted>')
                if pattern.match(line):
                    print(line, file=sys.stderr, flush=True)
        raise
    text = data.decode()
    tests = checked_tests(name, text)
    if name == 'sqlite':
        (version, compiler), = re.findall(r'^ITS_SQLITE_VERSION=(\S+) ITS_SQLITE_CC=([^\r\n]+)', text, re.M)
        runtime.update(sqlite=version, cc=compiler)
        print(f'SQLite {version} / {compiler}', flush=True)
    elif name == 'mssql':
        # --show-output 与汇总段可能各打印一次版本行；去重后仍强制要求唯一且非空。
        (version,) = set(re.findall(r'^ITS_MSSQL_VERSION=([0-9]+\.[0-9]+\.[0-9]+\.[0-9]+)', text, re.M))
        runtime.update(sql_server=version)
        print(f'SQL Server {version}', flush=True)
    check_observed(name, case, {'tests': tests})
    print(f'{name}: {len(tests)} 项，{elapsed} ns，{peak} bytes', flush=True)
    return dict(tests=tests, wall_ns=elapsed, peak_bytes=peak, runtime=runtime)


# 一次脚本启动共用一个测试程序。停服验证沿用正常阶段的两个端点。
PHASES = {
    'postgres': {'connected': ('postgres',)},
    'mssql': {'connected': ('mssql',)},
    'influx': {'connected': ('influx2', 'influx3'), 'disconnected': ('disconnected',)},
}


def worker(driver, directory, program, cases):
    phase = os.environ['ITS_INFLUX_PHASE'] if driver == 'influx' else 'connected'
    for name in PHASES[driver][phase]:
        save(directory / f'{name}.json', trial(name, program, cases[name]))


def samples(programs, compiler, cases):
    records = {key: [] for key in programs}
    env = dict(os.environ, CARGO_TARGET_DIR=str(target_dir(compiler)), CARGO_BUILD_TARGET=PLATFORMS[HOST].target)
    local = [name for name in programs if not ALL_SUITES[name].containers]
    groups = []
    for driver, phases in PHASES.items():
        names = [name for phase in phases.values() for name in phase if name in programs]
        if names:
            program, = {programs[name][0] for name in names}
            groups.append((driver, program, names))
    for _ in range(3):
        for name in local:
            records[name].append(trial(name, programs[name][0], cases[name]))
        for driver, program, names in groups:
            with tempfile.TemporaryDirectory() as folder:
                # Windows 直接执行裸 bash 会优先找到 System32 的 WSL 启动器。
                bash = shutil.which('bash')
                if not bash:
                    raise FileNotFoundError('实库验收需要 Bash，Windows 请在 Git Bash 中运行')
                subprocess.run([bash, f'ci/{driver}.sh', sys.executable, '-B', '-S',
                                str(Path(__file__).resolve()), '--worker', driver, folder, str(program)],
                               cwd=ROOT, env=env, check=True)
                for branch in names:
                    records[branch].append(load(Path(folder) / f'{branch}.json'))
    return records


def capture(output, issues, cases):
    root = ROOT / 'evidence'
    if output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError('不得覆盖已发布的证据目录')
    output.mkdir(parents=True, exist_ok=False)
    origin, compiler = source(), toolchain()
    targets, programs = {}, {}
    for name, suite in ALL_SUITES.items():
        if suite.issue in issues:
            if suite.binary not in targets:
                targets[suite.binary] = build_test(suite, origin, compiler)
            programs[name] = targets[suite.binary]
    batch = datetime.now(UTC).strftime('history-%Y%m%dT%H%M%S%fZ')
    trials = samples(programs, compiler, cases)
    if origin != source():
        raise ValueError('实测期间原生源码或锁文件发生变更')
    for issue in sorted(issues):
        rows, results = [], {}
        for name, (program, env) in programs.items():
            if ALL_SUITES[name].issue != issue:
                continue
            if env['binary_sha256'] != sha256(program):
                raise ValueError(f'{name} 实测期间测试程序发生变更')
            case = cases[name]
            cost = summarize(trials[name])
            runtime = trials[name][0]['runtime']
            if any(trial['runtime'] != runtime for trial in trials[name]):
                raise ValueError(f'{name} 各次运行的库或容器镜像不一致')
            observed = {'tests': trials[name][0]['tests']}
            check_observed(name, case, observed)
            row = identity(name, case, root=root)
            row.update(platform=HOST, implementation_version=origin['commit'], batch=batch,
                       comparison_at=datetime.now(UTC).isoformat(), performance=dict(**env, **cost, **runtime),
                       result_sha256=digest(observed))
            results[name] = dict(client=row['client'], batch=batch, input_sha256=row['input_sha256'],
                                 comparison_at=row['comparison_at'], outputs=observed)
            rows.append(row)
        save(output / f'runs/{issue}.json', {'items': {SCENARIO: results}})
        index = output / f'issues/{issue}.json'
        save(index, dict(schema_version=1, issue=issue, records=rows))
        if verify(index, set(inventory()), frozen=root) != (len(rows), 0):
            raise ValueError(f'#{issue} 实测回执不完整')
        print(f'#{issue} 核实 {len(rows)} 组')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--issue', type=int, choices=sorted(CAPTURE_ISSUES), action='append')
    parser.add_argument('--worker', nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    cases = contracts(ROOT / 'evidence', include_optional=bool(args.worker and args.worker[0] == 'mssql' or args.issue and 7 in args.issue))
    if args.worker:
        driver, directory, program = args.worker
        worker(driver, Path(directory), Path(program), cases)
    elif args.output:
        capture(args.output.resolve(), set(args.issue or ISSUES), cases)
    else:
        parser.error('请指定新的 --output 目录')
