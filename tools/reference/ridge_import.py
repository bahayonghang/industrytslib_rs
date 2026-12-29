"""仅在隔离环境读取已批准的合成 joblib。公开核验和原生预测均不加载旧对象。"""

import argparse
import hashlib
import io
from pathlib import Path

from evidence import (ROOT, SYNTHETIC_JOBLIB, digest, encode, load, resolve_output,
                      verify_freeze, verify_model)
from freeze import RIDGE, environment

IMPORT = 'joblib_import'
PACKAGE = 'ridge-v1'
COLUMNS = ['value', 'double_value']


def _files(reference, weights):
    case = reference['items'][RIDGE]['rank_deficient']
    inputs = case['inputs']
    params = inputs['parameters']
    mean, scale = inputs['mean'], inputs['scale']
    files = {}

    def put(path, value):
        content = (encode(value) + '\n').encode()
        files[path] = content
        return dict(path=path, length=len(content), sha256=hashlib.sha256(content).hexdigest())

    structure = put('structure.json', dict(seq_len=len(inputs['windows'][0]), pred_len=params['pred_len'],
                                           target_columns=COLUMNS, **params['ml_params']))
    # 第二个输入是 2*z，反变换为 scale*(2*z)+2*mean，而非重新拟合第二列。
    transform = put('transform.json', dict(fit_range=inputs['fit_range'], mean=[mean, 2 * mean],
                                           scale=[scale, scale]))
    partition = put('weights.json', weights)
    manifest = put('manifest.json', dict(schema_version=1, structure_version=1, id=RIDGE, task='regressor',
                                         implementation_version='1', package_id='synthetic-ridge-v1',
                                         kind='inference', columns=COLUMNS, structure=structure,
                                         transforms=[dict(name='standardize', file=transform)],
                                         partitions=[dict(name='main', file=partition)]))
    shape = [len(weights['intercept']), len(weights['coefficients'][0])]
    receipt = dict(id=RIDGE, source='sklearn.linear_model.Ridge/joblib', source_sha256=SYNTHETIC_JOBLIB,
                   environment_sha256=digest(reference['environment']), input_sha256=digest(inputs),
                   layout=['horizon*targets', 'history*features'], shape=shape, manifest_sha256=manifest['sha256'],
                   command='python tools/reference/ridge_import.py --controlled "$PRIVATE" --output "$OUT"')
    return files, (encode(receipt) + '\n').encode()


def _expected_weights(case):
    if case['outputs']['joblib_sha256'] != SYNTHETIC_JOBLIB:
        raise ValueError('旧权重 joblib 身份不符')
    return {key: case['outputs'][key] for key in ('coefficients', 'intercept')}


def convert(controlled, output):
    root = ROOT / 'evidence'
    output, private = resolve_output(output, controlled)
    raw = verify_model(root, private)
    verify_freeze(root)
    reference = load(root / 'references/synthetic.json')
    if environment() != reference['environment']:
        raise ValueError('旧权重只在与冻结参考匹配的隔离环境转换')
    import joblib
    from sklearn.linear_model import Ridge

    model = joblib.load(io.BytesIO(raw))
    case = reference['items'][RIDGE]['rank_deficient']
    params = case['inputs']['parameters']['ml_params']
    if (type(model) is not Ridge or any(getattr(model, k) != v for k, v in params.items())
            or model.coef_.dtype.name != 'float64' or model.intercept_.dtype.name != 'float64'
            or model.n_features_in_ != len(case['outputs']['design'][0])):
        raise ValueError('旧模型不是指定参数和精度的 Ridge')
    weights = dict(coefficients=model.coef_.tolist(), intercept=model.intercept_.tolist())
    if digest(weights) != digest(_expected_weights(case)):
        raise ValueError('旧权重布局、系数或截距不符')
    files, receipt = _files(reference, weights)
    output.mkdir(parents=True, exist_ok=False)
    directory = output / PACKAGE
    directory.mkdir()
    for name, content in files.items():
        (directory / name).write_bytes(content)
    (output / 'ridge-conversion.json').write_bytes(receipt)


def verify_conversion(references):
    reference = load(references / 'synthetic.json')
    directory = references / PACKAGE
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError('合成 Ridge 转换包缺失或路径不安全')
    weights = _expected_weights(reference['items'][RIDGE]['rank_deficient'])
    files, receipt = _files(reference, weights)
    if {p.name for p in directory.iterdir()} != files.keys():
        raise ValueError('Ridge 转换包文件集合不符')
    for name, content in files.items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != content:
            raise ValueError(f'Ridge 转换包内容不符：{name}')
    path = references / 'ridge-conversion.json'
    if path.is_symlink() or not path.is_file() or path.read_bytes() != receipt:
        raise ValueError('旧权重转换回执不符')
    return directory


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controlled', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    convert(args.controlled, args.output)
    print('合成 Ridge 转换通过：', SYNTHETIC_JOBLIB)
