"""核对发布时的离散选择。闭式解和固定投影只作排序参照，不扩充模型误差规则。"""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

from build import directory, sha256, source, toolchain
from evidence import ROOT, digest, encode, resolve_output, save
from measure import describe, measure, statistics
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


def replay(data, output):
    if data is None:
        series = synthetic()
    else:
        resolve_output(ROOT / 'evidence', output)
        _, series = yangquan(data)
    if output.exists():
        raise FileExistsError('请指定新的回执路径')
    expected = reference(series)
    origin, compiler = source(), toolchain()
    folder = directory(compiler)
    suffix = '.exe' if sys.platform == 'win32' else ''
    example, verifier = folder / ('publication_shadow' + suffix), folder.parent / ('its-verify' + suffix)
    env, worker = describe(example), sha256(verifier)
    # 受控数据只经标准输入送入隔离进程，临时包与输入始终在仓库外。
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        raw, cost = measure(example, encode(series).encode(), str(verifier), scratch=scratch)
    if origin != source() or worker != sha256(verifier) or env['binary_sha256'] != sha256(example):
        raise ValueError('重放过程中构建来源或二进制发生变化')
    actual = json.loads(raw)
    if actual != expected:
        raise ValueError('选包结果与独立验证集排序不符')
    save(output, dict(**origin, **compiler, verifier_sha256=worker, input_sha256=digest(series),
                      selected=actual, split=[48, 8, 8], scope='shadow-parent',
                      **env, **cost, **statistics(cost['wall_ns'], 1, 'suite')))
    print('发布回放：两种模型选优、替换测试区、跨进程重载和回滚均通过，3 个冷进程')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    replay(args.data, args.output.resolve())
