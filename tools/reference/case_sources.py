"""只对合成序列导出旧格式；复核只读原始字节，不从路径反序列化。"""

import hashlib
import importlib.util
from pathlib import Path

from casebook import VERSION

# 固定上游提交中示例目录的 Git 对象内容。Windows 工作副本仅归一化 CRLF。
EXAMPLES = {
    '__init__.py': 'de82683089be0e49a9fcb69aa719a015572419566a75bbc29a806e795f0c41ba',
    'audit_fcao_model_baselines.py': 'd5efe6ec5d8940ebb0decd7f04cf88d0076aaedb6ab08cd8da3f5497a8103dfa',
    'audit_fcao_matching.py': '5926d5d90934da6f03970d4b93020c0b910bc9c3f0995ba1a535027aae04c24d',
    'root_cause_common.py': '9185eb52a47c477a384bb29f9cf5ff73ea059912acbd535114026a0cefac0904',
    'audit_fcao_data_labels.py': 'c61e01f921efe0a08fc64aae1aa15651a793fcd27ed842bb04d7c9b772144f9a',
}


def check_examples():
    source = Path(importlib.util.find_spec('industrytslib').origin).resolve().parents[2]
    examples = source / 'examples/scripts/tie_oamnet'
    for name, expected in EXAMPLES.items():
        data = (examples / name).read_bytes().replace(b'\r\n', b'\n')
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'PLS 示例依赖与固定提交不一致：{name}')


def _models(number, items):
    for name, branches in items.items():
        for branch, case in branches.items():
            if (number == 19 and case['inputs']['seed'] == 401
                    or number == 34 and branch != 'multi_target'
                    or number == 35 and branch == 'seed_17'):
                yield name, branch


def _file(number, name, branch):
    extension = 'pth' if number == 19 else 'joblib'
    return f'{VERSION}-{number}-{name.split(":")[-1]}-{branch}.{extension}'


def synthetic_reference(number, module, private):
    if number == 19:
        from samples import synthetic
        items = module.generate(synthetic())
        blobs = {(name, branch): module.legacy_checkpoint(items[name][branch]['inputs'])
                 for name, branch in _models(number, items)}
    else:
        items, blobs = module.generate_synthetic_with_joblibs()
    if blobs.keys() != set(_models(number, items)) or {k[0] for k in blobs} != items.keys():
        raise ValueError(f'#{number} 的合成转换对象不完整')
    for (name, branch), data in blobs.items():
        with (private / _file(number, name, branch)).open('xb') as stream:
            stream.write(data)
    return items


def register_objects(number, ticket, private, items):
    """摘要和用途进入签核对象，路径只由已核准的键生成。"""
    if number == 34:
        ticket['examples'] = EXAMPLES
    for name, branch in _models(number, items):
        relative = _file(number, name, branch)
        path = private / relative
        if path.is_symlink() or not path.resolve().is_relative_to(private) or path.stat().st_size == 0:
            raise ValueError(f'#{number} 合成对象路径或内容无效')
        with path.open('rb') as stream:
            sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        row = ticket['references']['synthetic']['cases'][name][branch]
        row['object'] = dict(reference=f'controlled:{relative}', sha256=sha,
                             purpose='fitted_pipeline' if name == 'direct:external:pls' else 'weights')
