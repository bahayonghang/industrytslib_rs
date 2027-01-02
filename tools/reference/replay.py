"""用已封存输入驱动独立原生示例。标准库只负责计量、复核和分票归档。"""

import argparse
import hashlib
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from build import executable, receipts
from casebook import VERSION as CPU2_VERSION
from casebook_cpu3 import VERSION as CPU3_VERSION
from casebook_cpu4 import VERSION as CPU4_VERSION
from casebook_cpu5 import VERSION as CPU5_VERSION
from casebook_cpu6 import VERSION as CPU6_VERSION
from casebook_cpu7 import VERSION as CPU7_VERSION
from casebook_cpu8 import VERSION as CPU8_VERSION
from casebook_cpu9 import VERSION as CPU9_VERSION
from evidence import (ROOT, _case, _reject_number, _unique, digest, encode, inventory,
                      load, preapproved, resolve_output, save, verify, verify_freeze)
from measure import HOST, checksum, describe, measure, run, statistics
from native import CPU2_TICKETS, CPU3_TICKETS, CPU4_TICKETS, CPU5_TICKETS, CPU6_TICKETS, CPU7_TICKETS, CPU8_TICKETS, CPU9_TICKETS, P1_TICKETS, TICKETS, evaluate, expected_records, workload
from ridge_import import IMPORT, PACKAGE
from rules import VERSION


def current_time():
    return datetime.now(UTC).isoformat()


def reload_dlinear(program, request, inputs, expected, scratch):
    config = {key: inputs['config'][key] for key in ('seq_len', 'pred_len', 'moving_avg')}
    config.update(channels=inputs['channels'], individual=inputs['individual'])
    features = encode(dict(config=config, x=inputs['x'])).encode()
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        package = Path(folder) / 'updated'
        saved, _, _ = run([program, '--export', package], request, scratch=scratch)
        data, sample = measure(program, features, '--predict', package, scratch=scratch)
    result = json.loads(data, parse_constant=_reject_number)
    if (digest(result) != digest(expected['updated_prediction'])
            or digest(result) != digest(expected['reloaded_prediction'])
            or digest(json.loads(saved, object_pairs_hook=_unique, parse_constant=_reject_number)) != digest(expected)):
        raise ValueError('独立重载与更新后的预测不一致')
    return dict(**sample, **statistics(sample['wall_ns'], len(inputs['x']), 'windows'),
                prediction_sha256=digest(result))


def run_case(program, request, case, build, number, branch, *, scratch=None, args=()):
    stage = 'execution'
    try:
        data, cost = measure(program, request, *args, scratch=scratch)
        stage = 'outputs'
        outputs = json.loads(data, object_pairs_hook=_unique, parse_constant=_reject_number)
        if not isinstance(outputs, dict) or not outputs:
            raise ValueError('原生结果不是非空对象')
        digest(outputs)
        cost.update(statistics(cost['wall_ns'], *workload(branch, case['inputs'], issue=number)))
        if number == 11:
            stage = 'reload'
            cost['reload'] = reload_dlinear(program, request, case['inputs'], outputs, scratch)
        if number == 14:
            cost['lengths'] = {}
            for length in (7, 128, 1024, 4096):
                stage = f'lengths.{length}'
                data, sample = measure(program, request, '--length', str(length), scratch=scratch)
                sample.update(statistics(sample['wall_ns'], length, 'steps'), checksum=checksum(data))
                cost['lengths'][str(length)] = sample
        return outputs, dict(build, **cost), None
    except (OSError, RuntimeError, ValueError, OverflowError) as exc:
        # 原始错误可能带有受控值；公开记录只保留阶段、错误类别和诊断摘要。
        reason = str(exc) if isinstance(exc, RuntimeError) else (
            f'{type(exc).__name__}，诊断摘要 {hashlib.sha256(str(exc).encode()).hexdigest()}')
        return None, None, dict(first_difference=stage, reason=reason)


def _first_root(private):
    if private is None:
        return None
    return private[0] if isinstance(private, (list, tuple)) else private


def collect(root, binary, public, private, number, book, build, *, write_private=None):
    program = executable(binary, number)
    hardware = dict(describe(program), build=build)
    if hardware['binary_sha256'] != build['binary_sha256']:
        raise ValueError('原生程序在复核后发生变化')
    sources, results, records = {}, {}, []
    scratch_root = _first_root(write_private if write_private is not None else private)
    # 每次受控复算保留自己的时间、性能和输出，不能覆盖已封存的测量。
    private_name = f'native-{number}-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}.json'
    for (name, branch, scenario), source in expected_records(root, number).items():
        controlled = scenario == 'yangquan'
        if controlled and private is None:
            continue
        case = _case(source['reference'], source, root, private, sources)
        if digest(case['inputs']) != source['input_sha256']:
            raise ValueError(f'输入摘要不同：{name}/{branch}')
        args = ('--package', root / 'references' / PACKAGE) if branch == IMPORT else ()
        payload = dict(id=name, branch='rank_deficient' if branch == IMPORT else branch,
                       inputs=case['inputs'])
        if (number in CPU2_TICKETS or number in CPU3_TICKETS or number in CPU4_TICKETS
                or number in CPU5_TICKETS or number in CPU6_TICKETS or number in CPU7_TICKETS
                or number in CPU8_TICKETS or number in CPU9_TICKETS):
            payload['scenario'] = scenario
        request = encode(payload).encode()
        if not preapproved(book, current_time()):
            raise ValueError('生成结果前必须有有效预批')
        outputs, performance, failure = run_case(program, request, case, hardware, number, branch,
                                                 scratch=scratch_root if controlled else None, args=args)
        stamp = current_time()
        metadata = dict(client='rust-sdk', batch=private_name.removesuffix('.json'), comparison_at=stamp,
                        platform=HOST, input_sha256=source['input_sha256'], performance=performance)
        if failure:
            status, errors, reason = 'failed', failure, failure['reason']
            link = output_sha = None
        else:
            status, errors = evaluate(book, name, branch, scenario, case, outputs, stamp,
                                      issue=number, task=source['task'])
            group = name if name is not None else scenario
            result = results.setdefault(scenario, {}).setdefault(group, {})
            result[branch] = dict(metadata, outputs=outputs)
            link = f'controlled:{private_name}' if controlled else f'runs/{number}.json'
            output_sha = digest(outputs)
            reason = None if status == 'passed' else '未通过预批判定'
        cmd = ('python -B -S tools/reference/build.py '
               + (f'--issue {number} && ' if (number in CPU2_TICKETS or number in CPU3_TICKETS or number in CPU4_TICKETS or number in CPU5_TICKETS or number in CPU6_TICKETS or number in CPU7_TICKETS or number in CPU8_TICKETS or number in CPU9_TICKETS) else '&& ')
               + f'python -B -S tools/reference/replay.py --bin "$EXAMPLES" --output "$OUT" --issue {number}')
        if controlled:
            cmd += ' --controlled "$PRIVATE"'
        records.append({**source, **metadata,
                        'implementation_version': build['version'], 'features': build['features'],
                        'approval': book['approval'], 'command': cmd, 'status': status, 'error': errors,
                        'reason': reason, 'result': link, 'result_sha256': output_sha})
        print(number, scenario, name or scenario, branch, status, errors.get('first_difference') or '' if errors else '')
    if 'synthetic' in results:
        save(public / f'runs/{number}.json', {'items': results['synthetic']})
    if 'yangquan' in results:
        out_private = scratch_root
        with (out_private / private_name).open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(encode({'items': results['yangquan']}) + '\n')
    # 公开复算不允许用缺少受控分支的记录替换完整验收索引。
    directory = 'issues' if private or number == 14 else 'public'
    path = public / f'{directory}/{number}.json'
    save(path, {'schema_version': 1, 'issue': number, 'records': records})
    if directory == 'issues':
        check_roots = private if isinstance(private, list) else [private] if private is not None else None
        if check_roots is not None and scratch_root is not None and scratch_root not in check_roots:
            check_roots = [*check_roots, scratch_root]
        verified, pending = verify(path, set(inventory()), check_roots, frozen=root)
        if pending or verified != len(records):
            raise ValueError('本轮实际测量有未复核的记录')
    return all(r['status'] == 'passed' for r in records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bin', type=Path, required=True, help='已构建的示例二进制目录')
    parser.add_argument('--output', type=Path, required=True, help='新的独立输出目录')
    parser.add_argument('--controlled', type=Path, action='append',
                        help='库外受控包目录（可重复传多个只读根）')
    parser.add_argument('--private-output', type=Path, help='私有运行结果写入目录，默认同首个 --controlled')
    parser.add_argument('--issue', type=int, choices=sorted(TICKETS), action='append')
    args = parser.parse_args()
    root = ROOT / 'evidence'
    controlled = args.controlled[0] if args.controlled and len(args.controlled) == 1 else args.controlled
    public, private = resolve_output(args.output, controlled)
    write_private = None
    if args.private_output is not None:
        _, write_private = resolve_output(args.output, args.private_output)
        write_private.mkdir(parents=True, exist_ok=True)
    if public.is_relative_to(root) or root.is_relative_to(public):
        parser.error('不得直接改写已发布证据')
    numbers = args.issue or sorted(P1_TICKETS)
    if len(set(numbers)) != len(numbers):
        parser.error('重复票号会覆盖首次输出')
    binary = args.bin.resolve()
    builds = receipts(binary, numbers)
    verify_freeze(root)
    if any(n in P1_TICKETS for n in numbers):
        verify(root / 'issues/3.json', set(inventory()), private)
    p1_book = load(root / f'rules/{VERSION}.json')
    cpu2_book = load(root / f'rules/{CPU2_VERSION}.json') if any(n in CPU2_TICKETS for n in numbers) else None
    cpu3_book = load(root / f'rules/{CPU3_VERSION}.json') if any(n in CPU3_TICKETS for n in numbers) else None
    cpu4_book = load(root / f'rules/{CPU4_VERSION}.json') if any(n in CPU4_TICKETS for n in numbers) else None
    cpu5_book = load(root / f'rules/{CPU5_VERSION}.json') if any(n in CPU5_TICKETS for n in numbers) else None
    cpu6_book = load(root / f'rules/{CPU6_VERSION}.json') if any(n in CPU6_TICKETS for n in numbers) else None
    cpu7_book = load(root / f'rules/{CPU7_VERSION}.json') if any(n in CPU7_TICKETS for n in numbers) else None
    cpu8_book = load(root / f'rules/{CPU8_VERSION}.json') if any(n in CPU8_TICKETS for n in numbers) else None
    cpu9_book = load(root / f'rules/{CPU9_VERSION}.json') if any(n in CPU9_TICKETS for n in numbers) else None
    public.mkdir(parents=True, exist_ok=False)
    passed = True
    for number in numbers:
        book = (
            cpu9_book if number in CPU9_TICKETS
            else cpu8_book if number in CPU8_TICKETS
            else cpu7_book if number in CPU7_TICKETS
            else cpu6_book if number in CPU6_TICKETS
            else cpu5_book if number in CPU5_TICKETS
            else cpu4_book if number in CPU4_TICKETS
            else cpu3_book if number in CPU3_TICKETS
            else cpu2_book if number in CPU2_TICKETS
            else p1_book
        )
        passed &= collect(root, binary, public, private, number, book, builds[TICKETS[number].example],
                          write_private=write_private)
    if not passed:
        raise SystemExit('原生对照未通过，保留本次报告和输出')


if __name__ == '__main__':
    main()
