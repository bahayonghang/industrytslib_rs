"""不导入私库即可核对公开参考及分票索引。"""

import argparse
import csv
import hashlib
import json
import math
import re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IDENTITY = ('id', 'implementation_version', 'task', 'capability', 'platform', 'device',
            'precision', 'rule_version', 'scenario', 'branch', 'client', 'batch')
FIELDS = set(IDENTITY) | {'features', 'related_ids', 'applicability', 'reference', 'reference_sha256',
                          'input_sha256', 'result_sha256', 'approval', 'command', 'status', 'reason',
                          'error', 'performance'}
SCOPE = {'id', 'task', 'output', 'precision', 'device', 'unit'}


def _unique(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f'重复 JSON 字段：{k}')
        obj[k] = v
    return obj


def _reject_number(value):
    raise ValueError(f'非法 JSON 数字：{value}')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_unique, parse_constant=_reject_number)


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encode(value) + '\n', encoding='utf-8', newline='\n')


def _matches(ref, actual, rule):
    if isinstance(ref, list):
        return (isinstance(actual, list) and len(ref) == len(actual)
                and all(_matches(x, y, rule) for x, y in zip(ref, actual)))
    if type(ref) is float:
        return (type(actual) is float and math.isfinite(ref) and math.isfinite(actual)
                and abs(ref - actual) <= rule['atol'] + rule['rtol'] * abs(ref))
    # 时间、掩码、离散判定和位置编号不走浮点容差。
    return type(ref) is type(actual) and ref == actual


def compare(book, scope, reference, actual):
    """对单个有序输出比较。审批绑定整张规则表，不能在修改门槛后沿用。"""
    approval = book['approval']
    if (set(scope) != SCOPE or not approval or not approval.get('reviewer') or not approval.get('date')
            or approval.get('sha256') != digest({k: v for k, v in book.items() if k != 'approval'})):
        return 'difference_only'
    date.fromisoformat(approval['date'])
    rules = [r for r in book['rules'] if all(r[k] == v for k, v in scope.items())]
    if len(rules) != 1:
        return 'difference_only'
    rule = rules[0]
    for field in ('atol', 'rtol', 'near_zero', 'resolution'):
        if type(rule[field]) not in (int, float) or not math.isfinite(rule[field]) or rule[field] < 0:
            raise ValueError(f'非法容差：{field}')
    return 'passed' if _matches(reference, actual, rule) else 'failed'


def _record_key(record, ids):
    if not isinstance(record, dict) or set(record) != FIELDS:
        raise ValueError('记录缺字段或含未声明字段')
    for key in (*IDENTITY[1:], 'applicability', 'reference', 'command'):
        if not isinstance(record[key], str) or not record[key].strip():
            raise ValueError(f'无效字段：{key}')
    for key in ('features', 'related_ids'):
        values = record[key]
        if (not isinstance(values, list) or not all(isinstance(v, str) and v for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f'无效集合：{key}')
    name = record['id']
    if (name is not None and (name not in ids or name.split(':')[1] != record['task'])
            or not set(record['related_ids']) <= ids or (name is None and not record['related_ids'])):
        raise ValueError('规范 ID、任务或关联项不符')
    for key in ('reference_sha256', 'input_sha256', 'result_sha256'):
        if not isinstance(record[key], str) or not re.fullmatch('[0-9a-f]{64}', record[key]):
            raise ValueError(f'无效摘要：{key}')
    if record['status'] not in ('reference', 'build_verified', 'blocked', 'failed', 'difference_only'):
        raise ValueError('参考记录不得代签算法通过')
    if record['status'] in ('failed', 'blocked') and not record['reason']:
        raise ValueError('缺少失败原因')
    return tuple(record[k] for k in IDENTITY) + (tuple(sorted(record['features'])),)


def verify(path, ids, controlled=None):
    index = load(path)
    if (set(index) != {'schema_version', 'issue', 'records'} or type(index['schema_version']) is not int
            or index['schema_version'] != 1
            or type(index['issue']) is not int or index['issue'] < 1 or path.name != f"{index['issue']}.json"
            or not isinstance(index['records'], list) or not index['records']):
        raise ValueError('证据格式、票号或记录数组不符')
    seen, packs = set(), {}
    pending = 0
    for record in index['records']:
        key = _record_key(record, ids)
        if key in seen:
            raise ValueError(f'重复记录：{key}')
        seen.add(key)
        link = record['reference']
        private = link.startswith('controlled:')
        rel = link.removeprefix('controlled:')
        if not re.fullmatch(r'(?:[a-zA-Z0-9_-]+/)*[a-zA-Z0-9_-]+\.json', rel):
            raise ValueError('引用必须是包内相对路径')
        if private and controlled is None:
            pending += 1
            continue
        if link not in packs:
            root = (controlled if private else path.parent.parent).resolve()
            source = (root / rel).resolve()
            if not source.is_relative_to(root) or not source.is_file():
                raise ValueError(f'失效引用：{link}')
            pack = load(source)
            packs[link] = pack['items'], digest(pack)
        items, expected = packs[link]
        if record['reference_sha256'] != expected:
            raise ValueError(f'参考包摘要不符：{link}')
        case = items.get(record['id'] or record['scenario'], {}).get(record['branch'])
        if not case or not case.get('inputs') or not case.get('outputs'):
            raise ValueError(f'找不到输入或结果：{key}')
        if digest(case['inputs']) != record['input_sha256'] or digest(case['outputs']) != record['result_sha256']:
            raise ValueError(f'输入或结果摘要不符：{key}')
    return len(seen) - pending, pending


def inventory():
    with (ROOT / 'docs/算法迁移清单.csv').open(encoding='utf-8-sig', newline='') as stream:
        return {row['规范ID']: row for row in csv.DictReader(stream)}


def verify_freeze(root):
    """冻结快照只约束本批，不阻止后续各票自建记录。"""
    manifest = load(root / 'freeze.json')
    expected = {'issues/2.json', 'issues/3.json', 'references/catalog-core.json',
                'references/catalog-optional.json', 'references/extra-sources.json',
                'references/native-config.json', 'references/synthetic.json',
                'rules/4.0.1-p1-candidate-1.json'}
    if manifest['schema_version'] != 1 or set(manifest['files']) != expected:
        raise ValueError('本批冻结文件不完整')
    for link, checksum in manifest['files'].items():
        if digest(load(root / link)) != checksum:
            raise ValueError(f'冻结文件摘要不符：{link}')
    records = load(root / 'issues/3.json')['records']
    synthetic = load(root / 'references/synthetic.json')
    if synthetic['environment']['commit'] != manifest['upstream']:
        raise ValueError('上游提交不匹配')
    book = load(root / 'rules/4.0.1-p1-candidate-1.json')
    scopes = [tuple(row[k] for k in sorted(SCOPE)) for row in book['rules']]
    if len(scopes) != len(set(scopes)):
        raise ValueError('规则出现重复适用范围')
    items = synthetic['items']
    if set(items) != {r['id'] for r in book['rules']}:
        raise ValueError('首批参考与验收表不对应')
    needed = {(name, branch, sample) for name, entries in items.items()
              for branch in entries for sample in ('synthetic', 'yangquan')}
    if len(records) != len(needed) or {(r['id'], r['branch'], r['scenario']) for r in records} != needed:
        raise ValueError('合成和受控分支未完整配对')
    for record in records:
        if (record['rule_version'] != book['version']
                or not any(all(record[k] == row[k] for k in ('id', 'task', 'precision', 'device'))
                           for row in book['rules'])):
            raise ValueError('首批记录缺少对应规则')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controlled', type=Path, help='受控参考包所在目录，不提供时单列待复核数')
    parser.add_argument('--root', type=Path, default=ROOT / 'evidence')
    args = parser.parse_args()
    ids = set(inventory())
    verify_freeze(args.root)
    paths = sorted((args.root / 'issues').glob('*.json'))
    if not paths:
        parser.error('未找到分票记录')
    for path in paths:
        verified, pending = verify(path, ids, args.controlled)
        print(f'#{path.stem} 摘要核对 {verified}，受控待复核 {pending}')
