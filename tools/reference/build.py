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
from native import SDK_VERSION, TICKETS

TARGETS = {'win32': 'x86_64-pc-windows-msvc', 'linux': 'x86_64-unknown-linux-gnu'}


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def source():
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT)

    paths = ['Cargo.toml', 'Cargo.lock', 'crates']
    if git('status', '--porcelain', '-uall', '--', *paths):
        raise ValueError('原生源码或锁文件尚未提交，不能登记正式构建')
    commit = git('rev-parse', 'HEAD').decode().strip()
    tree = git('ls-tree', '-r', commit, '--', *paths)
    return dict(commit=commit, source_sha256=hashlib.sha256(tree).hexdigest(),
                lock_sha256=sha256(ROOT / 'Cargo.lock'), dirty=False)


def toolchain():
    compiler = subprocess.check_output(['rustc', '-Vv'], cwd=ROOT, text=True).splitlines()
    if f'host: {TARGETS[sys.platform]}' not in compiler:
        raise ValueError('正式对照需要在目标主机上构建')
    commit, = [line.split()[1] for line in compiler if line.startswith('commit-hash:')]
    if not re.fullmatch('[a-f0-9]{40}', commit):
        raise ValueError('编译器缺少提交标识')
    return dict(rustc=compiler[0], rustc_commit=commit)


def target_dir(identity):
    return ROOT / 'target' / identity['rustc_commit'][:16]


def directory(identity):
    return (target_dir(identity) / TARGETS[sys.platform] / 'release/examples').resolve()


def executable(binary, number):
    return binary / (TICKETS[number].example + ('.exe' if sys.platform == 'win32' else ''))


def build(build_path):
    identity = source()
    tool = toolchain()
    target = TARGETS[sys.platform]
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
    command = [str(tools / ('cargo' + suffix)), 'build', '--release', '--locked', '--no-default-features',
               '--target', target, '--target-dir', str(target_dir(tool)), '--examples',
               '--message-format=json-render-diagnostics']
    for ticket in TICKETS.values():
        command.extend(['-p', ticket.package])
    messages = subprocess.check_output(command, cwd=ROOT, env=env)
    artifacts = {}
    targets = {ticket.example: n for n, ticket in TICKETS.items()}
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
                or not message['package_id'].endswith('#' + SDK_VERSION) or message['features']
                or profile['test'] or profile['debug_assertions'] or profile['opt_level'] != '3'
                or not message['executable'] or Path(message['executable']).resolve() != path):
            raise ValueError(f'构建来源或 release 配置不符：{name}')
        artifacts[name] = dict(**identity, **tool, target=target,
                               package=TICKETS[n].package, version=SDK_VERSION, features=message['features'],
                               profile='release', binary_sha256=sha256(path))
    if artifacts.keys() != targets.keys() or source() != identity:
        raise ValueError('缺少原生示例或构建期间源码发生变更')
    save(directory(tool) / 'build.json', artifacts)
    print(f'{target}：已登记 {len(artifacts)} 个 release 示例，源码 {identity["commit"]}')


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
                or row['target'] != TARGETS[sys.platform] or row['package'] != TICKETS[n].package
                or row['profile'] != 'release' or row['version'] != SDK_VERSION or row['features']
                or row['binary_sha256'] != sha256(executable(binary, n))):
            raise ValueError(f'#{n} 构建回执与当前源码、锁文件或二进制不符')
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-path', help='CI 仅向 Cargo 提供工具链和链接工具目录')
    build(parser.parse_args().build_path)
