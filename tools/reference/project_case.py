"""按 #3 冻结输入构造可离线运行的项目。回归搜索只验组合契约，不批准新的业务阈值。"""

import hashlib
import math
import re

from evidence import ROOT, digest, encode, load
from freeze import NSGA, RIDGE
from native import ZDT1
from ridge_import import IMPORT


def _task(row):
    name, branch = row['id'], row['branch']
    if name == NSGA:
        return 'zdt1' if branch == ZDT1 else 'fixed_population'
    if name.startswith('direct:preprocess:'):
        return 'transform'
    return 'load' if branch == IMPORT else 'train'


def _search(inputs):
    # 只取冻结窗口中的已知历史。动作是独立列，既不是第二个历史通道，也不来自未来监督。
    history = inputs['holdout'][0][-1][0]
    return dict(feature='action', window=[[history, 0.]], target='history', step=0,
                lower=-1., upper=1., limit=.75, aim=0.,
                tolerance=1., population=8, budget=24, seed=17)


def _run_id(row):
    return '-'.join((row['scenario'], row['id'].split(':')[-1], row['branch']))


def project(row, inputs):
    config = dict(schema_version=1, run_id=_run_id(row), id=row['id'], operation=_task(row),
                  device='cpu', input='input.json')
    if row['branch'] == IMPORT:
        config['package'] = 'synthetic-ridge-v1'
    lines = [f'{key} = {encode(value)}' for key, value in config.items()]
    if row['id'] == RIDGE and row['branch'] == 'rank_deficient':
        # 独立标定：I₂、无截距、α=1，解析权重为 [1/2, 1]。项目摘要同时固定两组数据。
        lines.extend(('[response]', 'design = [[1.0, 0.0], [0.0, 1.0]]', 'labels = [1.0, 2.0]', '[search]'))
        lines.extend(f'{key} = {encode(value)}' for key, value in _search(inputs).items())
    return ('\n'.join(lines) + '\n').encode()


def _check_search(config, report):
    budget, size = config['budget'], config['population']
    batches = budget // size
    counts = dict(issued=budget, committed=budget, completed=budget, actual_rows=budget, prediction_rows=budget,
                  prediction_calls=batches, calls=batches, budget=budget, remaining=0, failed=0, uncommitted=0,
                  cache_hits=0, merged=0)
    if (not isinstance(report, dict) or report.get('stop') != 'budget'
            or not re.fullmatch('[a-f0-9]{64}', report.get('package_sha256', ''))
            or any(type(report.get(k)) is not int or report[k] != v for k, v in counts.items())
            or len(report.get('events', [])) != budget or len(report.get('snapshots', [])) != batches):
        raise ValueError('候选事件、提交预算或实际预测行数不符')
    by_id = {}
    for i, event in enumerate(report['events']):
        batch, row = divmod(i, size)
        expected = dict(batch=batch, row=row, stage='offspring' if batch else 'initial')
        x, y = event['x'], event['y']
        history, current = config['window'][0]
        delta = x - current
        g, h = y - config['limit'], y - config['aim']
        cv = max(0., g) + max(0., abs(h) - config['tolerance'])
        if (digest(event['id']) != digest(expected) or not config['lower'] <= x <= config['upper']
                or not math.isfinite(y) or y != .5 * history + x
                or event['f'] != [y, delta * delta] or event['g'] != [g]
                or event['h'] != [h] or event['cv'] != cv or event['feasible'] is not (cv == 0)):
            raise ValueError('候选身份、响应、目标或可行性不符')
        by_id[encode(expected)] = event
    if len({e['y'] for e in report['events'][:size]}) < 2:
        raise ValueError('只改变候选特征未能改变回归预测')
    for batch, snapshot in enumerate(report['snapshots']):
        survivors = snapshot['survivors']
        if (len(survivors) != size or len(set(map(encode, survivors))) != size
                or any(encode(i) not in by_id or i['batch'] > batch for i in survivors)):
            raise ValueError('种群缺行、重复或引用了未来候选')
    if report['population'] != report['snapshots'][-1]['survivors']:
        raise ValueError('末代种群与快照不符')
    for key in ('archive', 'final_front'):
        for identity in report[key]:
            event = by_id.get(encode(identity))
            if (not event or not event['feasible'] or key == 'final_front' and identity not in report['population']):
                raise ValueError('可行档案或末代前沿含无效事件')
    if report['no_solution'] is not (not any(e['feasible'] for e in by_id.values())):
        raise ValueError('无解标记与逐行可行性不符')


def check_result(row, inputs, response):
    if not isinstance(response, dict) or response.keys() != {'manifest', 'outputs', 'search'}:
        raise ValueError('项目回执字段不符')
    manifest = response['manifest']
    package = manifest.get('package_sha256')
    if _task(row) == 'train':
        if not isinstance(package, str) or not re.fullmatch('[a-f0-9]{64}', package):
            raise ValueError('缺少训练后重载的推理包摘要')
    elif _task(row) == 'load':
        package = load(ROOT / 'evidence/references/ridge-conversion.json')['manifest_sha256']
    else:
        package = None
    expected = dict(schema_version=1, run_id=_run_id(row), id=row['id'], operation=_task(row),
                    device='cpu', device_source='project', implementation_version=row['implementation_version'],
                    memory_bytes=256 << 20, project_sha256=hashlib.sha256(project(row, inputs)).hexdigest(),
                    input_sha256=digest(inputs), package_sha256=package)
    if digest(expected) != digest(manifest) or expected['input_sha256'] != row['input_sha256']:
        raise ValueError('项目、输入、版本或推理包与实验清单不符')
    if row['id'] == RIDGE and row['branch'] == 'rank_deficient':
        _check_search(_search(inputs), response['search'])
        if response['search']['package_sha256'] == package:
            raise ValueError('历史预测包不能代替独立候选响应包')
    elif response['search'] is not None:
        raise ValueError('未请求候选搜索的任务不能登记搜索结果')
