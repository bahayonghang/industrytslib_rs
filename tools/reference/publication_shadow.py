"""核对发布时的离散选择。闭式解和固定投影只作排序参照，不扩充模型误差规则。"""

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

from build import compiler_tools, sha256, source, target_dir, toolchain
from capture_publication import SHADOW, SHADOW_SOURCE, release_pair
from evidence import ROOT, digest, encode, resolve_output, save
from measure import HOST, PLATFORMS, describe, measure, statistics
from native import SDK_VERSION
from publication import MEMORY_SCOPE, contract, suite
from samples import synthetic, yangquan


def ridge(series, end):
    # 单列，alpha=1，截距不惩罚。用训练段的总体方差把标准化空间的正则换回原单位。
    x = series[:end - 1]
    y = series[1:end]
    mean = math.fsum(series[:end]) / end
    variance = math.fsum((v - mean) ** 2 for v in series[:end]) / end
    left, right = math.fsum(x) / len(x), math.fsum(y) / len(y)
    covariance = math.fsum((a - left) * (b - right) for a, b in zip(x, y))
    slope = covariance / (math.fsum((a - left) ** 2 for a in x) + variance)
    return [right + slope * (series[i - 1] - left) for i in range(48, 56)]


def reference(series):
    def choose(candidates):
        def loss(name):
            return math.fsum((a - b) ** 2 for a, b in zip(candidates[name], series[48:56], strict=True)) / 8
        return min(candidates, key=loss)

    # DLinear 的趋势、残差两路使用同一组投影，因此结果分别为倒数第二步和末步。
    return {'ridge': choose({f'fit-{n}': ridge(series, n) for n in (40, 48)}),
            'dlinear': choose({'lag': series[46:54], 'last': series[47:55]})}


def build_shadow(build_path):
    case = contract(ROOT / 'evidence')
    spec = suite(case)
    inputs = case['inputs']
    origin, compiler = source(), toolchain()
    target = PLATFORMS[HOST].target
    build = target_dir(compiler)
    cargo, env = compiler_tools(build_path)
    command = [cargo, 'build', '--locked', '--release', '--no-default-features',
               '--target', target, '--target-dir', str(build), '-p', spec.package,
               '--features', ','.join(spec.features), '--example', SHADOW, '--bin', inputs['verifier'],
               '--message-format=json-render-diagnostics']
    messages = subprocess.check_output(command, cwd=ROOT, env=env)
    artifacts = [m for m in map(json.loads, messages.splitlines()) if m['reason'] == 'compiler-artifact'
                 and m['target']['kind'] in (['example'], ['bin'])]
    example, verifier = release_pair(case, (build / target / 'release').resolve(), artifacts, shadow=True)
    if origin != source() or compiler != toolchain():
        raise ValueError('影子回放构建期间源码、锁文件或编译器发生变更')
    receipt = dict(**origin, **compiler, platform=HOST, target=target, profile='release',
                   package=spec.package, version=SDK_VERSION, features=list(spec.features),
                   example=SHADOW, consumer=SHADOW_SOURCE, verifier=inputs['verifier'],
                   verifier_source=inputs['verifier_source'], verifier_sha256=sha256(verifier),
                   **describe(example))
    return example, verifier, receipt


def replay(data, output, build_path):
    if data is None:
        output = output.resolve()
        series = synthetic()
    else:
        _, output = resolve_output(ROOT / 'evidence', output)
        _, series = yangquan(data)
    if output.exists():
        raise FileExistsError('请指定新的回执路径')
    expected = reference(series)
    example, verifier, receipt = build_shadow(build_path)
    # 受控数据只经标准输入送入隔离进程，临时包与输入始终在仓库外。
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        raw, cost = measure(example, encode(series).encode(), str(verifier), scratch=scratch)
    current = dict(**source(), **toolchain(), binary_sha256=sha256(example), verifier_sha256=sha256(verifier))
    if any(receipt[key] != value for key, value in current.items()):
        raise ValueError('重放过程中构建来源或二进制发生变化')
    actual = json.loads(raw)
    if actual != expected:
        raise ValueError('选包结果与独立验证集排序不符')
    scope = 'shadow-parent' if HOST == 'win32-AMD64' else 'shadow-parent-and-waited-descendants'
    save(output, dict(**receipt, input_sha256=digest(series), selected=actual, split=[48, 8, 8],
                      scope=scope, memory_scope=MEMORY_SCOPE[HOST], **cost, **statistics(cost['wall_ns'], 1, 'suite')))
    print(f'发布回放：两种模型选优、替换测试区、跨进程重载和回滚均通过，3 个冷进程，峰值口径 {MEMORY_SCOPE[HOST]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--build-path', help='CI 仅向 Cargo 提供工具链和链接工具目录')
    args = parser.parse_args()
    replay(args.data, args.output, args.build_path)
