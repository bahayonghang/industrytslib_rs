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


# 组合项目沿用 its-opt 的 Config::new：可行档案不限容量，不可行诊断只保留违规量最小的若干行。
_INFEASIBLE_CAPACITY = 10


def _front(rows):
    # 响应和动作变化平方都最小化。直接逐对判断，等目标不构成严格支配。
    feasible = [row for row in rows if row['feasible']]

    def dominates(a, b):
        return a[0] <= b[0] and a[1] <= b[1] and a != b

    return [row for row in feasible if not any(dominates(other['f'], row['f']) for other in feasible)]


def _crowded_first(layer):
    # 只截断容量边界上的一层。两目标的平均距离与总距离同序；并列时联合池后行优先。
    distances = {row['x']: 0. for row in layer}
    for axis in range(2):
        ordered = sorted(layer, key=lambda row: row['f'][axis])
        span = ordered[-1]['f'][axis] - ordered[0]['f'][axis]
        if not span:
            continue
        distances[ordered[0]['x']] = distances[ordered[-1]['x']] = math.inf
        for i in range(1, len(ordered) - 1):
            gap = ordered[i + 1]['f'][axis] - ordered[i - 1]['f'][axis]
            distances[ordered[i]['x']] += gap / span
    return sorted(reversed(layer), key=lambda row: distances[row['x']], reverse=True)


def _survivors(pool, size):
    # 默认算子对本批和上一代种群精确去重；更早淘汰的输入可以再次发出。
    remaining = {row['x']: row for row in pool}
    if len(remaining) != len(pool):
        raise ValueError('联合种群含重复候选')
    selected = []
    while len(selected) < size:
        layer = _front(remaining.values())
        slots = size - len(selected)
        if not layer:
            selected.extend(sorted(remaining.values(), key=lambda row: row['cv'])[:slots])
            break
        if len(layer) > slots:
            selected.extend(_crowded_first(layer)[:slots])
            break
        selected.extend(layer)
        for row in layer:
            del remaining[row['x']]
    return selected


def _ids(rows):
    # 对完整有序身份逐项比对，不能用集合掩盖重复事件，也不能把布尔值当行号。
    return encode([row['id'] for row in rows])


def _check_generations(report, size):
    events = report['events']
    first = {}
    population = []
    archive = []
    stagnant = 0
    for batch, snapshot in enumerate(report['snapshots']):
        if not isinstance(snapshot, dict):
            raise ValueError('候选快照必须是对象')
        added = events[batch * size:(batch + 1) * size]
        parents = {encode(row['id']) for row in population}
        for row in added:
            pair = row['parents']
            if (not batch and pair is not None) or (batch and (
                    not isinstance(pair, list) or len(pair) != 2 or any(encode(p) not in parents for p in pair))):
                raise ValueError('候选亲本与上一代幸存者不符')
            # 同一冻结窗口内 F 是 X 的确定函数。内容标识区分正负零，同输入同目标只留最早事件。
            first.setdefault(float(row['x']).hex(), row)
        population = _survivors(population + added, size)
        if encode(snapshot.get('survivors')) != _ids(population):
            raise ValueError('快照幸存者与联合种群分层、拥挤截断不符')
        front = _front(first.values())
        if any(type(snapshot.get(k)) is not int or snapshot[k] != len(front)
               for k in ('archive_before', 'archive_after')):
            raise ValueError('快照档案数量与历代非支配事件不符')
        stagnant = stagnant + 1 if archive == front else 0
        archive = front

    if type(report.get('unique')) is not int or report['unique'] != len(first):
        raise ValueError('候选唯一输入数不符')
    if type(report.get('stagnant_generations')) is not int or report['stagnant_generations'] != stagnant:
        raise ValueError('档案停滞代数不符')
    if encode(report.get('population')) != _ids(population):
        raise ValueError('末代种群与快照不符')
    if encode(report.get('archive')) != _ids(archive):
        raise ValueError('跨代可行档案与非支配事件不符')
    if encode(report.get('final_front')) != _ids(_front(population)):
        raise ValueError('末代前沿与种群非支配事件不符')
    # 诊断不按内容去重；稳定排序使同违规量的事件保持发出顺序。
    invalid = sorted((row for row in events if not row['feasible']), key=lambda row: row['cv'])
    if encode(report.get('infeasible')) != _ids(invalid[:_INFEASIBLE_CAPACITY]):
        raise ValueError('不可行诊断与逐行违规量不符')
    if report.get('no_solution') is not (not archive):
        raise ValueError('无解标记与逐行可行性不符')


def _finite(value):
    # bool 是 int 的子类，但不是评价矩阵中的数值。
    return type(value) is int or type(value) is float and math.isfinite(value)


def _check_search(config, report):
    budget, size = config['budget'], config['population']
    batches = budget // size
    counts = dict(issued=budget, committed=budget, completed=budget, actual_rows=budget, prediction_rows=budget,
                  prediction_calls=batches, calls=batches, budget=budget, remaining=0, failed=0, uncommitted=0,
                  cache_hits=0, merged=0)
    if (not isinstance(report, dict) or report.get('stop') != 'budget'
            or type(report.get('discarded')) is not int or report['discarded'] < 0
            or not isinstance(report.get('package_sha256'), str)
            or not re.fullmatch('[a-f0-9]{64}', report['package_sha256'])
            or any(type(report.get(k)) is not int or report[k] != v for k, v in counts.items())
            or not isinstance(report.get('events'), list) or len(report['events']) != budget
            or not isinstance(report.get('snapshots'), list) or len(report['snapshots']) != batches):
        raise ValueError('候选事件、提交预算或实际预测行数不符')
    for i, event in enumerate(report['events']):
        batch, row = divmod(i, size)
        expected = dict(batch=batch, row=row, stage='offspring' if batch else 'initial')
        if (not isinstance(event, dict) or any(not _finite(event.get(k)) for k in ('x', 'y', 'cv'))
                or any(not isinstance(event.get(k), list) or len(event[k]) != width
                       or not all(map(_finite, event[k])) for k, width in (('f', 2), ('g', 1), ('h', 1)))):
            raise ValueError('候选响应和目标、约束、违规量必须是有限数值')
        x, y = event['x'], event['y']
        history, current = config['window'][0]
        if not config['lower'] <= x <= config['upper'] or y != .5 * history + x:
            raise ValueError('候选动作越界或响应不符')
        delta = x - current
        g, h = y - config['limit'], y - config['aim']
        cv = max(0., g) + max(0., abs(h) - config['tolerance'])
        if ('parents' not in event or encode(event.get('id')) != encode(expected)
                or event['f'] != [y, delta * delta] or event['g'] != [g]
                or event['h'] != [h] or event['cv'] != cv or event['feasible'] is not (cv == 0)):
            raise ValueError('候选身份、响应、目标或可行性不符')
    if len({e['y'] for e in report['events'][:size]}) < 2:
        raise ValueError('只改变候选特征未能改变回归预测')
    _check_generations(report, size)


def check_result(row, inputs, response):
    if not isinstance(response, dict) or response.keys() != {'manifest', 'outputs', 'search'}:
        raise ValueError('项目回执字段不符')
    manifest = response['manifest']
    if not isinstance(manifest, dict) or not isinstance(response['outputs'], dict):
        raise ValueError('项目清单和输出必须是对象')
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
