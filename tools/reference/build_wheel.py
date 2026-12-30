"""按当前解释器和本机工具链生成单一 CPU wheel 及同目录回执。"""

import argparse
import hashlib
import importlib.metadata
import subprocess
import sys
import sysconfig
import zipfile
from pathlib import Path

from build import compiler_tools, sha256, source, target_dir, toolchain
from evidence import ROOT, save
from measure import HOST, PLATFORMS
from native import SDK_VERSION


def build(output):
    if (sys.implementation.name != 'cpython' or sys.version_info < (3, 12)
            or sysconfig.get_config_var('Py_GIL_DISABLED')):
        raise ValueError('只验收常规 CPython 3.12 及以上版本')
    if importlib.metadata.version('maturin') != '1.17.1':
        raise ValueError('构建器版本须与 pyproject.toml 一致')
    original, compiler = source(), toolchain()
    target = PLATFORMS[HOST].target
    _, env = compiler_tools()
    for key in ('PYO3_PYTHON', 'PYO3_CONFIG_FILE', 'PYO3_NO_PYTHON', 'PYO3_CROSS',
                'PYO3_USE_ABI3_FORWARD_COMPATIBILITY', 'MATURIN_PEP517_ARGS'):
        env.pop(key, None)
    env['CARGO_TARGET_DIR'] = str(target_dir(compiler))
    output.mkdir(parents=True, exist_ok=False)
    package = ROOT / 'crates/its-python'
    command = [sys.executable, '-I', '-B', '-m', 'maturin', 'build', '--release', '--locked',
               '--target', target, '--interpreter', sys.executable, '--out', str(output),
               '--no-default-features', '--features', 'cpu']
    if sys.platform == 'linux':
        # 只声明实测的本机 Linux，不把宿主链接结果当成跨发行版 manylinux 保证。
        command.extend(['--compatibility', 'linux'])
    subprocess.run(command, check=True, cwd=package, env=env)
    wheel, = output.glob('*.whl')
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    if not wheel.name.startswith(f'industrytslib_rs-{SDK_VERSION}-{tag}-{tag}-'):
        raise ValueError('wheel 不是当前解释器的专用构建')
    with zipfile.ZipFile(wheel) as archive:
        module = 'industrytslib_rs/_native' + sysconfig.get_config_var('EXT_SUFFIX')
        with archive.open(module) as stream:
            binary = hashlib.file_digest(stream, 'sha256').hexdigest()
    if source() != original or toolchain() != compiler:
        raise ValueError('构建期间源码、锁文件或编译器发生变化')
    receipt = dict(**original, **compiler, target=target, package='its-python', version=SDK_VERSION,
                   features=['cpu'], profile='release', wheel_sha256=sha256(wheel), binary_sha256=binary)
    save(wheel.with_suffix('.whl.json'), receipt)
    print(f'{target}：{wheel.name}，源码 {original["commit"]}，SHA256 {receipt["wheel_sha256"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='尚不存在的 wheel 输出目录')
    build(parser.parse_args().output.resolve())
