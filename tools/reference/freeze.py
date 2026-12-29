"""从固定 Python 源码生成合成参考包，以及不进入 Git 的阳泉参考包。"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import os
import platform
import sys
import tempfile
import tomllib
from contextlib import chdir
from pathlib import Path

import neural
import preprocessing
import ridge
import solver
from evidence import ROOT, digest, inventory, save
from samples import CHANNEL, SOURCES, synthetic, yangquan

COMMIT = '6e4c6938bb58fdf5f7d747aea1da39b2f36c7254'
LOCK = 'f55f8aff3afad4170a273e28476c4b8343ccfa1da08d32b952b0d4375114d85f'
DL = 'time_series:forecasting:DLinear'
SCAN = 'time_series:forecasting:MambaSimple'
RIDGE = 'MLTrainer:regressor:Ridge'
NSGA = 'optimization:solver:NSGA2'


def environment():
    source = Path(importlib.util.find_spec('industrytslib').origin).resolve().parents[2]
    version = tomllib.loads((source / 'pyproject.toml').read_text(encoding='utf-8'))['project']['version']
    if version != '4.0.1' or hashlib.sha256((source / 'uv.lock').read_bytes()).hexdigest() != LOCK:
        raise ValueError('上游版本或锁文件不匹配')
    tree = hashlib.sha256()
    for path in sorted((source / 'src').rglob('*.py'), key=lambda p: p.as_posix()):
        tree.update(path.relative_to(source).as_posix().encode() + b'\0')
        tree.update(hashlib.sha256(path.read_bytes()).digest())
    if tree.hexdigest() != '3d1ad6ccdf20fd1e2d7cc06a4380cf6ce343e7efd4aacf07b77b67650fd01c2d':
        raise ValueError('上游 Python 源码与固定提交不匹配')
    if sys.prefix == sys.base_prefix or platform.python_version() != '3.12.12':
        raise ValueError('必须使用隔离的 CPython 3.12.12')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise ValueError('CPU 对照须在启动前设置 CUDA_VISIBLE_DEVICES=-1')
    packages = {d.name.lower().replace('_', '-'): d.version for d in importlib.metadata.distributions()}
    if packages.get('statsmodels') != '0.15.0':
        raise ValueError('statsmodels 与 uv.lock 不一致')
    if digest(packages) != '1b02d71e6812db3233acf4703b1cf47c9efdcfc6f71eeda4d0cf59d3ba33f3f2':
        raise ValueError('与冻结的 Windows 核心环境不匹配')
    return {'commit': COMMIT, 'version': version, 'uv_lock_sha256': LOCK, 'source_sha256': tree.hexdigest(),
            'python': platform.python_version(), 'platform': sys.platform + '-' + platform.machine(),
            'device': 'cpu', 'packages': packages}


def capture(values, synthetic_model=None):
    items = {}
    for module in (preprocessing, ridge, neural, solver):
        cases = ridge.generate(values, synthetic_model) if module is ridge else module.generate(values)
        for name, result in cases.items():
            if name in items:
                raise ValueError(f'重复规范 ID：{name}')
            if name.startswith('direct:preprocess:') or name == DL:
                inputs, outputs = result['inputs'], result['outputs']
                if inputs.keys() != outputs.keys():
                    raise ValueError(f'分支不匹配：{name}')
                items[name] = {b: {'inputs': inputs[b], 'outputs': outputs[b]} for b in inputs}
            else:
                scope = {SCAN: 'selective_scan', RIDGE: 'rank_deficient', NSGA: 'fixed_population'}
                items[name] = {scope[name]: result}
    expected = {name for name, row in inventory().items() if row['阶段'] == 'P1'} | {SCAN}
    if items.keys() != expected:
        raise ValueError(f'首批 ID 差集：{sorted(expected ^ items.keys())}')
    return items


def reference_records(pack, link, scenario, rule_version):
    checksum = digest(pack)
    for name, branches in sorted(pack['items'].items()):
        for branch, case in sorted(branches.items()):
            yield {
                'id': name, 'related_ids': [], 'task': name.split(':')[1], 'branch': branch,
                'scenario': scenario, 'implementation_version': '4.0.1', 'capability': 'reference',
                'platform': pack['environment']['platform'], 'device': 'cpu',
                'precision': 'float32' if name in (DL, SCAN) else 'float64',
                'features': ['core'], 'rule_version': rule_version, 'client': 'python', 'batch': '1',
                'applicability': '仅选择性扫描' if name == SCAN else '首批固定输入',
                'reference': link, 'reference_sha256': checksum, 'result': link, 'comparison_at': None,
                'input_sha256': digest(case['inputs']), 'result_sha256': digest(case['outputs']),
                'approval': None, 'command': 'python tools/reference/freeze.py --dataset "$YQ" --controlled "$PRIVATE" --output "$OUT"',
                'status': 'reference', 'error': None, 'performance': None, 'reason': None,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--controlled', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    private, output, dataset = (p.resolve() for p in (args.controlled, args.output, args.dataset))
    if (any((p / '.git').exists() for p in (private, *private.parents))
            or private.is_relative_to(output) or output.is_relative_to(private)
            or private.is_relative_to(dataset) or output.is_relative_to(dataset)
            or (private / 'yangquan.json').is_symlink() or (private / 'synthetic.joblib').is_symlink()):
        parser.error('请分开指定库外受控目录、公开输出目录和只读数据源')
    env = environment()
    line, real = yangquan(dataset)
    private.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=private) as sandbox, chdir(sandbox):
        public = {'environment': env, 'source': 'synthetic-v1',
                  'items': capture(synthetic(), private / 'synthetic.joblib')}
        controlled = {'environment': env, 'source': {'files': SOURCES, 'first_line': line, 'length': len(real),
                      'channel': CHANNEL, 'unit': 'degC', 'quality_used': False}, 'items': capture(real)}
    # 控制台只输出集合大小与摘要，不输出任何输入或参数值。
    from rules import VERSION
    records = list(reference_records(public, 'references/synthetic.json', 'synthetic', VERSION))
    records.extend(reference_records(controlled, 'controlled:yangquan.json', 'yangquan', VERSION))
    save(private / 'yangquan.json', controlled)
    save(output / 'references/synthetic.json', public)
    save(output / 'issues/3.json', {'schema_version': 1, 'issue': 3, 'records': records})
    print(f'{len(public["items"])} IDs, {len(records)} records; synthetic={digest(public)}, yangquan={digest(controlled)}')


if __name__ == '__main__':
    main()
