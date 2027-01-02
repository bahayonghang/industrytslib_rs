"""构建并登记可复算的原生示例；公开回执不含工作树绝对路径。"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from evidence import ROOT, load, save
from measure import HOST, PLATFORMS
from native import CPU2_TICKETS, CPU3_TICKETS, CPU4_TICKETS, CPU5_TICKETS, CPU6_TICKETS, CPU7_TICKETS, CPU8_TICKETS, CPU9_TICKETS, P1_TICKETS, SDK_VERSION, TICKETS
from provenance import PATHS, committed, git


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def source():
    if git('status', '--porcelain', '-uall', '--', *PATHS):
        raise ValueError('原生源码或锁文件尚未提交，不能登记正式构建')
    commit = git('rev-parse', 'HEAD').decode().strip()
    tree, lock = committed(commit)
    if sha256(ROOT / 'Cargo.lock') != lock:
        raise ValueError('实际构建锁文件与提交字节不符')
    return dict(commit=commit, source_sha256=tree, lock_sha256=lock, dirty=False)


def toolchain():
    compiler = subprocess.check_output(['rustc', '-Vv'], cwd=ROOT, text=True).splitlines()
    if f'host: {PLATFORMS[HOST].target}' not in compiler:
        raise ValueError('正式对照需要在目标主机上构建')
    commit, = [line.split()[1] for line in compiler if line.startswith('commit-hash:')]
    if not re.fullmatch('[a-f0-9]{40}', commit):
        raise ValueError('编译器缺少提交标识')
    return dict(rustc=compiler[0], rustc_commit=commit)


def target_dir(identity):
    return ROOT / 'target' / identity['rustc_commit'][:16]


def directory(identity):
    return (target_dir(identity) / PLATFORMS[HOST].target / 'release/examples').resolve()


def executable(binary, number):
    return binary / (TICKETS[number].example + ('.exe' if sys.platform == 'win32' else ''))


def compiler_tools(build_path=None):
    env = os.environ.copy()
    for key in ('PYTHONHOME', 'PYTHONPATH', 'VIRTUAL_ENV', 'CUDA_PATH', 'CUDA_HOME',
                'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER', 'RUSTC', 'RUSTDOC'):
        env.pop(key, None)
    if build_path:
        env['PATH'] = build_path
    sysroot = subprocess.check_output(['rustc', '--print', 'sysroot'], cwd=ROOT, text=True).strip()
    suffix = '.exe' if sys.platform == 'win32' else ''
    tools = Path(sysroot) / 'bin'
    env['RUSTC'] = str(tools / ('rustc' + suffix))
    return str(tools / ('cargo' + suffix)), env


def build(build_path, numbers=None):
    identity = source()
    tool = toolchain()
    target = PLATFORMS[HOST].target
    cargo, env = compiler_tools(build_path)
    selected = tuple(P1_TICKETS if numbers is None else numbers)
    command = [cargo, 'build', '--release', '--locked', '--no-default-features',
               '--target', target, '--target-dir', str(target_dir(tool)),
               '--message-format=json-render-diagnostics']
    # 按特性分次构建，避免 DLinear 把 Candle 带进扫描，或让 Ridge 链接神经网络。
    groups = {}
    for number in selected:
        ticket = TICKETS[number]
        groups.setdefault((ticket.package, ticket.features), {})[ticket.example] = number
    artifacts = {}
    for (package, features), targets in groups.items():
        options = ['-p', package]
        for feature in features:
            options.extend(['--features', f'{package}/{feature}'])
        # 逐个显式传 --example，防止高特性集合（如 mamba,multiscale-mamba）重建并覆盖已登记的低特性同名示例。
        for example_name in sorted(targets):
            options.extend(['--example', example_name])
        messages = subprocess.check_output(command + options, cwd=ROOT, env=env)
        for line in messages.splitlines():
            message = json.loads(line)
            if message['reason'] != 'compiler-artifact' or message['target']['kind'] != ['example']:
                continue
            name = message['target']['name']
            if name not in targets:
                continue
            n = targets[name]
            profile = message['profile']
            expected = ROOT / 'crates' / TICKETS[n].package / 'Cargo.toml'
            path = executable(directory(tool), n)
            if (name in artifacts or Path(message['manifest_path']).resolve() != expected.resolve()
                    or not message['package_id'].endswith('#' + SDK_VERSION)
                    or message['features'] != list(features)
                    or profile['test'] or profile['debug_assertions'] or profile['opt_level'] != '3'
                    or not message['executable'] or Path(message['executable']).resolve() != path):
                raise ValueError(f'构建来源或 release 配置不符：{name}')
            artifacts[name] = dict(**identity, **tool, target=target,
                                   package=TICKETS[n].package, version=SDK_VERSION, features=message['features'],
                                   profile='release', binary_sha256=sha256(path))
    if len(artifacts) != len(selected) or source() != identity:
        raise ValueError('缺少原生示例或构建期间源码发生变更')
    manifest = directory(tool) / 'build.json'
    if manifest.is_file():
        existing = load(manifest)
        existing.update(artifacts)
        artifacts = existing
    save(manifest, artifacts)
    print(f'{target}：已登记 {len(selected)} 个 release 示例，源码 {identity["commit"]}')


def receipts(binary, numbers):
    manifest = binary / 'build.json'
    if not manifest.is_file():
        raise ValueError('需要本工作树 release 示例的构建回执，请先运行 tools/reference/build.py')
    records = load(manifest)
    tool = toolchain()
    if binary != directory(tool):
        raise ValueError('构建回执目录不属于当前工作树或编译器')
    current = {**source(), **tool}
    for n in numbers:
        row = records[TICKETS[n].example]
        if (any(row[key] != value for key, value in current.items())
                or row['target'] != PLATFORMS[HOST].target or row['package'] != TICKETS[n].package
                or row['profile'] != 'release' or row['version'] != SDK_VERSION
                or row['features'] != list(TICKETS[n].features)
                or row['binary_sha256'] != sha256(executable(binary, n))):
            raise ValueError(f'#{n} 构建回执与当前源码、锁文件或二进制不符')
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-path', help='CI 仅向 Cargo 提供工具链和链接工具目录')
    parser.add_argument('--group', choices=('p1', 'cpu2', 'cpu3', 'cpu4', 'cpu5', 'cpu6', 'cpu7', 'cpu8', 'cpu9', 'all'), default='p1')
    parser.add_argument('--issue', type=int, choices=sorted(TICKETS), action='append')
    args = parser.parse_args()
    if args.issue:
        selected = args.issue
    elif args.group == 'cpu2':
        selected = sorted(CPU2_TICKETS)
    elif args.group == 'cpu3':
        selected = sorted(CPU3_TICKETS)
    elif args.group == 'cpu4':
        selected = sorted(CPU4_TICKETS)
    elif args.group == 'cpu5':
        selected = sorted(CPU5_TICKETS)
    elif args.group == 'cpu6':
        selected = sorted(CPU6_TICKETS)
    elif args.group == 'cpu7':
        selected = sorted(CPU7_TICKETS)
    elif args.group == 'cpu8':
        selected = sorted(CPU8_TICKETS)
    elif args.group == 'cpu9':
        selected = sorted(CPU9_TICKETS)
    elif args.group == 'all':
        selected = sorted(TICKETS)
    else:
        selected = sorted(P1_TICKETS)
    build(args.build_path, selected)
