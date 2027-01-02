"""不导入私库即可核对公开参考及分票索引。"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IDENTITY = ('id', 'implementation_version', 'task', 'capability', 'platform', 'device',
            'precision', 'rule_version', 'scenario', 'branch', 'client', 'batch')
FIELDS = set(IDENTITY) | {'features', 'related_ids', 'applicability', 'reference', 'reference_sha256',
                          'input_sha256', 'result_sha256', 'approval', 'command', 'status', 'reason',
                          'error', 'performance', 'result', 'comparison_at'}
SCOPE = {'id', 'task', 'output', 'precision', 'device', 'unit'}


def _check_controlled_root(public, path):
    private = path.resolve()
    # 工作树内的 target 可能被构建器重定向到库外缓存；两个方向的链接都不能绕过隔离。
    for candidate in (Path(os.path.abspath(path)), private):
        if (any((p / '.git').exists() for p in (candidate, *candidate.parents))
                or public.is_relative_to(candidate) or candidate.is_relative_to(public)):
            raise ValueError('受控结果必须与 Git 工作树和公开目录隔离')
    return private


def resolve_output(output, controlled):
    public = output.resolve()
    if controlled is None:
        return public, None
    if isinstance(controlled, (list, tuple)):
        if not controlled:
            return public, None
        return public, [_check_controlled_root(public, p) for p in controlled]
    return public, _check_controlled_root(public, controlled)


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


def missing_field(reference, actual, path, order):
    if reference.keys() == actual.keys():
        return None
    paths = (f'{path}.{key}' if path else key or 'outputs' for key in reference.keys() ^ actual.keys())
    return min(paths, key=(lambda p: (order(p), p)) if order else None)


def difference(reference, actual, path, rule, peak, order=None):
    """精确项不接受类型转换；数值项保留首个偏离坐标和本字段的最大绝对误差。"""
    if type(reference) is not type(actual):
        return path
    missing = None
    if isinstance(reference, dict):
        missing = missing_field(reference, actual, path, order)
        pairs = ((v, actual[k], f'{path}.{k}') for k, v in reference.items() if k in actual)
    elif isinstance(reference, list):
        if len(reference) != len(actual):
            missing = f'{path}[{min(len(reference), len(actual))}]'
        pairs = ((x, y, f'{path}[{i}]') for i, (x, y) in enumerate(zip(reference, actual)))
    elif type(reference) is float:
        if not math.isfinite(reference) or not math.isfinite(actual):
            return path
        if rule is None:
            return None if reference == actual else path
        delta = abs(reference - actual)
        field = path.partition('[')[0]
        peak[field] = max(peak.get(field, 0.0), delta)
        return None if delta <= rule['atol'] + rule['rtol'] * abs(reference) else path
    else:
        return None if reference == actual else path
    first = None
    for left, right, child in pairs:
        issue = difference(left, right, child, rule, peak, order)
        if issue and (not first or order and order(issue) < order(first)):
            first = issue
    if missing and (not first or order and order(missing) < order(first)):
        return missing
    return first


def _instant(value):
    if not isinstance(value, str):
        return None
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    return timestamp if timestamp.tzinfo else None


def _approved_at(book):
    import casebook
    import casebook_cpu3
    import casebook_cpu4
    import casebook_cpu5
    import casebook_cpu6
    import casebook_cpu7
    import casebook_cpu8
    import casebook_cpu9
    import rules
    expected = {
        rules.VERSION: rules.APPROVAL,
        casebook.VERSION: casebook.APPROVAL,
        casebook_cpu3.VERSION: casebook_cpu3.APPROVAL,
        casebook_cpu4.VERSION: casebook_cpu4.APPROVAL,
        casebook_cpu5.VERSION: casebook_cpu5.APPROVAL,
        casebook_cpu6.VERSION: casebook_cpu6.APPROVAL,
        casebook_cpu7.VERSION: casebook_cpu7.APPROVAL,
        casebook_cpu8.VERSION: casebook_cpu8.APPROVAL,
        casebook_cpu9.VERSION: casebook_cpu9.APPROVAL,
    }.get(book.get('version'))
    approval = book.get('approval')
    if (not expected or approval != expected
            or expected['sha256'] != digest({k: v for k, v in book.items() if k != 'approval'})):
        return None
    frozen, approved = map(_instant, (book.get('frozen_at'), approval.get('date')))
    return approved if frozen and approved and frozen <= approved <= datetime.now(UTC) else None


def numerical_rule(book, scope):
    if set(scope) != SCOPE:
        return None
    rules = [r for r in book['rules'] if all(r[k] == v for k, v in scope.items())]
    if len(rules) != 1:
        return None
    rule = rules[0]
    for field in ('atol', 'rtol', 'near_zero', 'resolution'):
        if type(rule[field]) not in (int, float) or not math.isfinite(rule[field]) or rule[field] < 0:
            raise ValueError(f'非法容差：{field}')
    return rule


def preapproved(book, generated_at):
    approved, measured = _approved_at(book), _instant(generated_at)
    return bool(approved and measured and approved < measured <= datetime.now(UTC))


def compare(book, scope, reference, actual, *, generated_at=None):
    """按带时区的时刻核对冻结、预批、对照生成顺序。"""
    if not preapproved(book, generated_at) or (rule := numerical_rule(book, scope)) is None:
        return 'difference_only'
    return 'failed' if difference(reference, actual, 'output', rule, {}) else 'passed'


def _record_key(record, ids, *, allowed_tasks=None):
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
    if allowed_tasks is not None:
        if (name not in allowed_tasks or record['task'] not in allowed_tasks[name]
                or not set(record['related_ids']) <= ids or (name is None and not record['related_ids'])):
            raise ValueError('规范 ID、任务或关联项不符')
    elif (name is not None and (name not in ids or name.split(':')[1] != record['task'])
            or not set(record['related_ids']) <= ids or (name is None and not record['related_ids'])):
        raise ValueError('规范 ID、任务或关联项不符')
    if record['result'] is None:
        if record['status'] not in ('failed', 'blocked') or record['result_sha256'] is not None:
            raise ValueError('只有失败或受阻记录可以没有产物')
    elif not isinstance(record['result'], str):
        raise ValueError('无效结果引用')
    elif record['result'] != record['reference']:
        if not _instant(record['comparison_at']):
            raise ValueError('独立结果需要带时区的生成时间')
    elif record['status'] not in ('reference', 'build_verified') or record['comparison_at'] is not None:
        raise ValueError('实际对照不能复用参考产物')
    for key in ('reference_sha256', 'input_sha256', 'result_sha256'):
        if key == 'result_sha256' and record['result'] is None:
            continue
        if not isinstance(record[key], str) or not re.fullmatch('[0-9a-f]{64}', record[key]):
            raise ValueError(f'无效摘要：{key}')
    if record['status'] not in ('reference', 'build_verified', 'contract_verified', 'blocked', 'failed',
                                'difference_only', 'passed'):
        raise ValueError('参考记录不得代签算法通过')
    if record['status'] in ('failed', 'blocked'):
        if not isinstance(record['reason'], str) or not record['reason'].strip():
            raise ValueError('缺少失败原因')
    return tuple(record[k] for k in IDENTITY) + (tuple(sorted(record['features'])),)


def _locate_controlled(roots, rel, link):
    matches = []
    for root in roots:
        resolved_root = root.resolve()
        candidate = (resolved_root / rel).resolve()
        if not candidate.is_relative_to(resolved_root):
            raise ValueError(f'失效引用：{link}')
        if candidate.is_file():
            matches.append(candidate)
    if not matches:
        raise ValueError(f'失效引用：{link}')
    if len(matches) > 1:
        first = matches[0].read_bytes()
        for other in matches[1:]:
            if other.read_bytes() != first:
                raise ValueError(f'受控目录冲突：{link}')
    return matches[0]


def _case(link, record, public, controlled, packs, *, branches=None):
    private = link.startswith('controlled:')
    rel = link.removeprefix('controlled:')
    if not re.fullmatch(r'(?:[a-zA-Z0-9_-]+/)*[a-zA-Z0-9_-]+(?:\.[a-zA-Z0-9_-]+)*\.json', rel):
        raise ValueError('引用必须是包内相对路径')
    if private and controlled is None:
        return None
    if link not in packs:
        if private:
            roots = controlled if isinstance(controlled, (list, tuple)) else [controlled]
            source = _locate_controlled(roots, rel, link)
        else:
            root = public.resolve()
            source = (root / rel).resolve()
            if not source.is_relative_to(root) or not source.is_file():
                raise ValueError(f'失效引用：{link}')
        pack = load(source)
        if branches is not None:
            # 结果包只含索引登记的原件。逐行查找无法发现改名后另存的回执或多余分组。
            items = pack.get('items') if isinstance(pack, dict) else None
            if (not isinstance(items, dict) or pack.keys() != {'items'} or items.keys() != branches.keys()
                    or any(not isinstance(group, dict) or group.keys() != branches[name]
                           for name, group in items.items())):
                raise ValueError(f'项目结果包与索引分支不符：{link}')
        if link == 'controlled:yangquan.json':
            from samples import CHANNEL, SOURCES
            expected = {'files': SOURCES, 'first_line': 2, 'length': 64, 'channel': CHANNEL,
                        'unit': 'degC', 'quality_used': False}
            if pack.get('source') != expected:
                raise ValueError('受控样本来源不匹配')
        packs[link] = pack['items'], digest(pack)
    items, checksum = packs[link]
    if link == record['reference'] and record['reference_sha256'] != checksum:
        raise ValueError(f'参考包摘要不符：{link}')
    branch = record['branch']
    if link == record['reference'] and link == 'references/synthetic.json':
        from ridge_import import IMPORT, RIDGE
        # 导入与重训共用同一套冻结输入和真值，实际输出必须来自各自分支。
        if record['id'] == RIDGE and branch == IMPORT:
            branch = 'rank_deficient'
    case = items.get(record['id'] or record['scenario'], {}).get(branch)
    if not isinstance(case, dict) or not case.get('outputs'):
        raise ValueError(f'失效分支：{link}')
    return case


def _pack_branches(records):
    by_result = {}
    for row in records:
        result = row['result']
        if result is None:
            continue
        group = row['id'] or row['scenario']
        by_result.setdefault(result, {}).setdefault(group, set()).add(row['branch'])
    return by_result


def verify(path, ids, controlled=None, *, frozen=None):
    index = load(path)
    if (set(index) != {'schema_version', 'issue', 'records'} or type(index['schema_version']) is not int
            or index['schema_version'] != 1
            or type(index['issue']) is not int or index['issue'] < 1 or path.name != f"{index['issue']}.json"
            or not isinstance(index['records'], list) or not index['records']):
        raise ValueError('证据格式、票号或记录数组不符')
    seen, packs = set(), {}
    pending = 0
    results = path.parent.parent
    public = frozen if frozen is not None else results
    from bindings import ISSUE as BINDING_ISSUE
    from bindings import validate_bindings, validate_run
    from casebook import VERSION as CPU2_VERSION
    from casebook_cpu3 import VERSION as CPU3_VERSION
    from casebook_cpu4 import VERSION as CPU4_VERSION
    from casebook_cpu5 import VERSION as CPU5_VERSION
    from casebook_cpu6 import VERSION as CPU6_VERSION
    from casebook_cpu7 import VERSION as CPU7_VERSION
    from casebook_cpu8 import VERSION as CPU8_VERSION
    from casebook_cpu9 import VERSION as CPU9_VERSION
    from native import (CPU2_TICKETS, CPU3_TICKETS, CPU4_TICKETS, CPU5_TICKETS, CPU6_TICKETS,
                        CPU7_TICKETS, CPU8_TICKETS, CPU9_TICKETS, TICKETS, allowed_tasks,
                        validate_index, validate_measurement)
    from projects import ISSUE as PROJECT_ISSUE
    from projects import validate_projects, validate_run as validate_project_run
    from publication import ISSUE, validate_observations, validate_publication
    from services import CAPTURE_ISSUES, check_observed, validate_services
    number = index['issue']
    cpu2 = number in CPU2_TICKETS
    cpu3 = number in CPU3_TICKETS
    cpu4 = number in CPU4_TICKETS
    cpu5 = number in CPU5_TICKETS
    cpu6 = number in CPU6_TICKETS
    cpu7 = number in CPU7_TICKETS
    cpu8 = number in CPU8_TICKETS
    cpu9 = number in CPU9_TICKETS
    native = number in TICKETS
    service = number in CAPTURE_ISSUES
    publication = number == ISSUE
    binding = number == BINDING_ISSUE
    project = number == PROJECT_ISSUE
    if cpu2 or cpu3 or cpu4 or cpu5 or cpu6 or cpu7 or cpu8 or cpu9:
        version = (
            CPU9_VERSION if cpu9
            else CPU8_VERSION if cpu8
            else CPU7_VERSION if cpu7
            else CPU6_VERSION if cpu6
            else CPU5_VERSION if cpu5
            else CPU4_VERSION if cpu4
            else CPU3_VERSION if cpu3
            else CPU2_VERSION
        )
        book = load(public / f'rules/{version}.json')
        if not _approved_at(book):
            raise ValueError(f'{version} 规则表缺少有效预批记录')
        tasks = allowed_tasks(book, number)
    else:
        book = load(public / 'rules/4.0.1-p1-candidate-1.json') if native or binding or project or number == 3 else None
        tasks = None
    for record in index['records']:
        key = _record_key(record, ids, allowed_tasks=tasks)
        if key in seen:
            raise ValueError(f'重复记录：{key}')
        seen.add(key)
        if (record['status'] == 'passed' and not (native or binding or project)
                or record['status'] == 'contract_verified' and not (service or publication)):
            raise ValueError('参考记录不得代签算法通过')
    partial = frozen is not None and path.parent.name == 'public' and controlled is None
    branches = None
    if native:
        validate_index(public, number, index['records'], book, partial=partial)
        branches = _pack_branches(index['records'])
    elif service:
        validate_services(public, number, index['records'])
    elif publication:
        validate_publication(public, index['records'])
    elif binding or project:
        if controlled is not None:
            resolve_output(results, controlled)
        # 仅独立输出的 public/ 可按合成子集复算。issues/ 必须包含全部受控条目。
        if project:
            branches = validate_projects(public, ids, index['records'], book, partial=partial)
        else:
            validate_bindings(public, ids, index['records'], book, partial=partial)
    for record in index['records']:
        key = (record['id'], record['branch'], record['scenario'])
        ref = _case(record['reference'], record, public, controlled, packs)
        if ref is not None and number == 3:
            _check_outputs(book, record, ref['outputs'])
        if ref is not None and (not ref.get('inputs') or digest(ref['inputs']) != record['input_sha256']):
            raise ValueError(f'输入摘要不符：{key}')
        result = record['result']
        if result is None:
            pending += ref is None
            continue
        measured = ref if result == record['reference'] else _case(
            result, record, results, controlled, packs,
            branches=branches[result] if branches is not None and (project or native) else None)
        if measured is not None:
            if measured is not ref and any(measured.get(field) != record[field]
                                           for field in ('client', 'batch', 'input_sha256', 'comparison_at')):
                raise ValueError(f'产物与调用端、批次或输入不符：{key}')
            if digest(measured['outputs']) != record['result_sha256']:
                raise ValueError(f'实际结果摘要不符：{key}')
            if native and ref is not None:
                validate_measurement(book, record, ref, measured, issue=number)
            elif binding and ref is not None:
                validate_run(book, record, ref, measured)
            elif project and ref is not None:
                validate_project_run(book, record, ref, measured)
            elif service:
                check_observed(record['branch'], ref, measured['outputs'])
            elif publication:
                validate_observations(ref, record['performance'], measured['outputs'])
        pending += ref is None or measured is None
    return len(seen) - pending, pending


def inventory():
    with (ROOT / 'docs/算法迁移清单.csv').open(encoding='utf-8-sig', newline='') as stream:
        return {row['规范ID']: row for row in csv.DictReader(stream)}


def _fields(outputs):
    """枚举具有独立单位的输出，张量内部的参数名由递归数值比较核对。"""
    for key, value in outputs.items():
        if key in ('whole', 'chunk_diagnostic'):
            yield from _fields(value)
        elif key == 'values':
            yield from ('values.' + col for col in value)
        elif key == 'selected':
            for mode, selection in value.items():
                yield from (f'selected.{mode}.{field}' for field in selection)
        else:
            yield key


def _check_outputs(book, record, outputs):
    name = record['id']
    sample_unit = book['sample_units'][record['scenario']]
    for field in _fields(outputs):
        binding = book['bindings'][name].get(field)
        if not binding:
            raise ValueError(f'输出未绑定：{name}/{field}')
        if binding['output'] == 'exact':
            continue
        unit = binding['unit'].replace('$sample', sample_unit)
        scope = dict(record, unit=unit, output=binding['output'])
        if not any(all(scope[k] == row[k] for k in SCOPE) for row in book['rules']):
            raise ValueError(f'首批输出缺少规则：{name}/{field}')


# 只允许 #3 在锁定环境生成的可分发合成对象；不能通过替换参考包来授权反序列化。
SYNTHETIC_JOBLIB = '4aedd1e7687c754e8488525c005baaa4c9587e90c1dfd48050f55e7f9afbf6a9'


def verify_model(root, controlled):
    roots = controlled if isinstance(controlled, (list, tuple)) else [controlled]
    model = _locate_controlled(roots, 'synthetic.joblib', 'controlled:synthetic.joblib')
    if model.is_symlink() or not model.is_file():
        raise ValueError('受控目录缺少合成 Ridge 的 joblib 普通文件')
    public = load(root / 'references/synthetic.json')
    expected = public['items']['MLTrainer:regressor:Ridge']['rank_deficient']['outputs']['joblib_sha256']
    # 返回核过摘要的同一份字节，避免校验与转换之间重开路径。
    with model.open('rb') as stream:
        raw = stream.read(776)
    if len(raw) != 775 or expected != SYNTHETIC_JOBLIB or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('合成 Ridge 的 joblib 原始字节摘要不符')
    return raw


def verify_catalogs(root, directory):
    for profile in ('core', 'optional'):
        frozen = load(root / f'references/catalog-{profile}.json')['report']
        if digest(load(directory / f'{profile}.json')) != digest(frozen):
            raise ValueError(f'{profile} 目录复算不一致')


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
    if synthetic['source'] != 'synthetic-v1' or synthetic['environment']['commit'] != manifest['upstream']:
        raise ValueError('上游提交不匹配')
    book = load(root / 'rules/4.0.1-p1-candidate-1.json')
    if not _approved_at(book):
        raise ValueError('已发布规则缺少有效的预批记录')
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
    targets = {'synthetic': 'references/synthetic.json', 'yangquan': 'controlled:yangquan.json'}
    for record in records:
        if record['reference'] != targets[record['scenario']] or record['result'] != record['reference']:
            raise ValueError('场景与参考来源不符')
        if record['rule_version'] != book['version']:
            raise ValueError('规则版本不匹配')


def issue_paths(root):
    from bindings import ISSUE as BINDING_ISSUE
    from native import (
        CPU2_TICKETS, CPU3_TICKETS, CPU4_TICKETS, CPU5_TICKETS,
        CPU6_TICKETS, CPU7_TICKETS, CPU8_TICKETS, CPU9_TICKETS, P1_TICKETS,
    )
    from projects import ISSUE as PROJECT_ISSUE
    from publication import ISSUE
    from services import ISSUES
    paths = sorted((root / 'issues').glob('*.json'))
    required = {
        2, 3, *P1_TICKETS, *CPU2_TICKETS, *CPU3_TICKETS, *CPU4_TICKETS,
        *CPU5_TICKETS, *CPU6_TICKETS, *CPU7_TICKETS, *CPU8_TICKETS, *CPU9_TICKETS,
        *ISSUES, ISSUE, BINDING_ISSUE, PROJECT_ISSUE,
    }
    missing = required - {int(p.stem) for p in paths}
    if missing:
        raise ValueError(f'缺少分票记录：{sorted(missing)}')
    return paths


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controlled', type=Path, action='append',
                        help='受控参考包所在目录（可重复传入多个根），不提供时单列待复核数')
    parser.add_argument('--root', type=Path, default=ROOT / 'evidence')
    parser.add_argument('--catalogs', type=Path, help='核对复算目录 core.json、optional.json')
    args = parser.parse_args()
    controlled = None
    if args.controlled:
        controlled = args.controlled[0] if len(args.controlled) == 1 else args.controlled
    ids = set(inventory())
    verify_freeze(args.root)
    if args.catalogs:
        verify_catalogs(args.root, args.catalogs)
        print('两套目录复算一致')
    if controlled:
        verify_model(args.root, controlled)
        print('合成 Ridge joblib 字节摘要一致')
    else:
        print('合成 Ridge joblib 待受控复核')
    for path in issue_paths(args.root):
        verified, pending = verify(path, ids, controlled)
        print(f'#{path.stem} 摘要核对 {verified}，受控待复核 {pending}')
        if any(row['status'] in ('blocked', 'failed') for row in load(path)['records']):
            parser.error(f'#{path.stem} 仍有失败或受阻项')
