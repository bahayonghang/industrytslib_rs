"""构建项目消费程序和已装配的 CLI，逐件核对 Cargo 实际生成的 release 目标。"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from bindings import measurement_digest
from build import compiler_tools, directory, sha256, source, target_dir, toolchain
from evidence import ROOT, load, save
from measure import HOST, PLATFORMS, describe
from native import SDK_VERSION


TARGETS = {
    'rust-sdk': ('its-runtime', 'example', 'project_consumer', ['dlinear', 'project', 'publication', 'ridge']),
    'cli': ('its-cli', 'bin', 'industryts-rs', ['project']),
}


def executable(tool, client):
    _, kind, name, _ = TARGETS[client]
    base = directory(tool)
    return (base if kind == 'example' else base.parent) / (name + ('.exe' if sys.platform == 'win32' else ''))


def receipt(identity, tool, client):
    package, _, _, features = TARGETS[client]
    return dict(**identity, **tool, target=PLATFORMS[HOST].target, package=package, version=SDK_VERSION,
                features=features, profile='release', binary_sha256=sha256(executable(tool, client)))


def build(build_path):
    tool, identity = toolchain(), source()
    cargo, env = compiler_tools(build_path)
    receipts = {}
    for client, (package, kind, name, features) in TARGETS.items():
        messages = subprocess.check_output([
            cargo, 'build', '--release', '--locked', '--no-default-features', '--features', 'project',
            '-p', package, '--' + kind, name, '--target', PLATFORMS[HOST].target,
            '--target-dir', str(target_dir(tool)), '--message-format=json-render-diagnostics',
        ], cwd=ROOT, env=env)
        artifact, = (m for m in map(json.loads, messages.splitlines())
                     if m['reason'] == 'compiler-artifact' and m['target']['kind'] == [kind]
                     and m['target']['name'] == name)
        profile = artifact['profile']
        manifest = ROOT / 'crates' / package / 'Cargo.toml'
        if (Path(artifact['manifest_path']).resolve() != manifest.resolve()
                or artifact['features'] != features or not artifact['package_id'].endswith('#' + SDK_VERSION)
                or profile['test'] or profile['debug_assertions'] or profile['opt_level'] != '3'
                or Path(artifact['executable']).resolve() != executable(tool, client)):
            raise ValueError(f'{client} 的 Cargo 产物、特性或配置不符')
        receipts[client] = receipt(identity, tool, client)
    if source() != identity or toolchain() != tool:
        raise ValueError('构建期间源码、工具链或锁文件改变')
    save(directory(tool) / 'projects.json', receipts)
    print(f'CPU 项目消费者与 CLI 已构建：{identity["commit"]}')


def installed_native():
    tool, identity = toolchain(), source()
    registered = load(directory(tool) / 'projects.json')
    if registered != {c: receipt(identity, tool, c) for c in TARGETS}:
        raise ValueError('请从当前提交重新构建原生项目入口')
    result = {}
    for client, build_info in registered.items():
        path = executable(tool, client)
        hardware = describe(path)
        if hardware['binary_sha256'] != build_info['binary_sha256']:
            raise ValueError('登记后的消费程序发生改变')
        result[client] = path, dict(hardware, build=build_info, measurement_sha256=measurement_digest(identity['commit']))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-path', help='只含本机编译和链接工具的搜索路径')
    build(parser.parse_args().build_path)
