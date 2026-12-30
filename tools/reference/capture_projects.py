"""用独立的 SDK、CLI 和已安装 wheel 冷进程重放冻结项目，分端保存实测回执。"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from zipfile import BadZipFile

from build_projects import installed_native
from capture_bindings import installed
from evidence import (
    ROOT, _case, _reject_number, _unique, digest, encode, inventory, load, preapproved,
    resolve_output, save, verify,
)
from measure import HOST, run
from native import SDK_VERSION, evaluate, workload
from project_case import check_result, project
from projects import CLIENTS, ISSUE, command, sources, summarize
from ridge_import import IMPORT, verify_conversion
from rules import VERSION

WORKER = Path(__file__).resolve().with_name('project_worker.py')
FROZEN = ROOT / 'evidence'


def programs(wheel):
    clients = installed_native()
    python = installed(wheel)
    identity = ('commit', 'target', 'lock_sha256', 'source_sha256', 'rustc', 'rustc_commit')
    for _, hardware in clients.values():
        if (any(hardware['build'][k] != python['build'][k] for k in identity)
                or hardware['measurement_sha256'] != python['measurement_sha256']):
            raise ValueError('三端构建或计量源码不一致')
    return {**clients, 'pyo3': (sys.executable, python)}


def request(source, inputs):
    # 只把规范输入和项目配置交给调用方，不传参考包或以往的实测回执。
    raw = encode(inputs).encode()
    if hashlib.sha256(raw).hexdigest() != source['input_sha256']:
        raise ValueError('冻结输入摘要不符')
    files = {'input.json': raw, 'project.toml': project(source, inputs)}
    if source['branch'] == IMPORT:
        directory = verify_conversion(FROZEN / 'references')
        for name in ('manifest.json', 'structure.json', 'transform.json', 'weights.json'):
            files['synthetic-ridge-v1/' + name] = (directory / name).read_bytes()
    return files


def execute(client, program, hardware, files, scratch):
    # 每次重建相同的普通文件，防止上一进程留下的模型或输入影响本次执行。
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        folder = Path(directory)
        for name, content in files.items():
            path = folder / name
            if path.parent != folder:
                path.parent.mkdir(exist_ok=True)
            path.write_bytes(content)
        path = folder / 'project.toml'
        if client == 'pyo3':
            args = [program, '-I', '-B', WORKER, path, hardware['binary_sha256']]
        elif client == 'cli':
            args = [program, 'run', path]
        else:
            args = [program, path]
        return run(args, b'', scratch=folder, cwd=folder)


def receipt(client, data, wall, peak):
    response = json.loads(data, object_pairs_hook=_unique, parse_constant=_reject_number)
    trial = {}
    if client == 'pyo3':
        fields = {'response', 'call_ns', 'compute_ns', 'copies', 'binding_ns', 'extension_sha256'}
        if sys.platform == 'win32':
            fields.add('process_peak_bytes')
        if not isinstance(response, dict) or set(response) != fields:
            raise ValueError('项目绑定进程回执不完整')
        trial = response
        response = trial.pop('response')
        if sys.platform == 'win32':
            peak = trial.pop('process_peak_bytes')
    if not isinstance(response, dict) or set(response) != {'manifest', 'outputs', 'search'}:
        raise ValueError('项目返回未包含完整的清单、输出和搜索记录')
    trial.update(wall_ns=wall, peak_bytes=peak, response_sha256=digest(response))
    return response, trial


def capture(row, source, case, book, hardware, read_trial, failed):
    client = row['client']
    trials = []
    measured = dict(client=client, batch=row['batch'], input_sha256=row['input_sha256'],
                    platform=HOST, hardware=hardware, trials=trials)
    try:
        for number in range(1, 4):
            stage = f'执行第 {number} 次冷进程'
            data, wall, peak = read_trial()
            stage = f'核对第 {number} 次回执'
            try:
                response, trial = receipt(client, data, wall, peak)
                if trials and trial['response_sha256'] != trials[0]['response_sha256']:
                    raise ValueError('同一项目的冷进程回执不同')
            except (ValueError, OverflowError):
                # 无法合并为三次相同回执时，保留偏离的原始字节；受控原件绝不写入公开目录。
                with failed.with_suffix(f'.{number}.json').open('x', encoding='utf-8') as stream:
                    stream.write(encode({'raw_hex': data.hex(), 'wall_ns': wall, 'peak_bytes': peak}))
                raise
            if not trials:
                measured.update(response)
            trials.append(trial)
        stage = '比对参考输出'
        stamp = datetime.now(UTC).isoformat()
        measured['comparison_at'] = row['comparison_at'] = stamp
        status, error = evaluate(book, row['id'], row['branch'], row['scenario'], case, measured['outputs'], stamp)
        row.update(status=status, error=error, reason=None if status == 'passed' else '项目输出未通过预批判定')
        stage = '复核计量与项目清单'
        row['performance'] = summarize(measured, source, *workload(row['branch'], case['inputs']))
        check_result(row, case['inputs'], response)
    except (RuntimeError, OSError, ValueError, OverflowError, LookupError, TypeError) as exc:
        # measure.run 已对进程退出诊断脱敏；其余错误不得暴露受控值或绝对路径。
        detail = str(exc) if isinstance(exc, RuntimeError) else f'{type(exc).__name__}，诊断摘要 {digest(str(exc))}'
        row.update(status='failed', reason=f'{stage}失败：{detail}')
        if not row['comparison_at']:
            measured['comparison_at'] = row['comparison_at'] = datetime.now(UTC).isoformat()
    if trials:
        row['result_sha256'] = digest(measured['outputs'])
        return measured
    row['result'] = None
    return None


def collect(public, private, scratch, wheel):
    print(f'#{ISSUE}：核对冻结来源、预批和三端构建', flush=True)
    ids = set(inventory())
    cases = sources(FROZEN, ids)
    if private is not None:
        verify(FROZEN / 'issues/3.json', ids, private)
    book = load(FROZEN / f'rules/{VERSION}.json')
    clients = programs(wheel)
    public.mkdir(parents=True, exist_ok=False)
    batch = f'projects-{ISSUE}-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}'
    references, results, records = {}, {}, []
    for (name, branch, scenario), source in cases.items():
        controlled = scenario == 'yangquan'
        if controlled and private is None:
            continue
        case = _case(source['reference'], source, FROZEN, private, references)
        files = request(source, case['inputs'])
        expected = None
        for client in CLIENTS:
            if not preapproved(book, datetime.now(UTC).isoformat()):
                raise ValueError('生成项目结果前须有有效预批')
            link = f'controlled:{batch}-{client}.json' if controlled else f'runs/{ISSUE}-{client}.json'
            row = dict(source, client=client, platform=HOST, batch=batch, implementation_version=SDK_VERSION,
                       features=clients[client][1]['build']['features'], command=command(private is not None),
                       result=link, result_sha256=None, comparison_at=None, error=None, performance=None,
                       status=None, reason=None)
            failed = (private if controlled else public) / f'{batch}-{client}-{len(records)}'
            program, hardware = clients[client]
            read_trial = partial(execute, client, program, hardware, files, private if controlled else scratch)
            measured = capture(row, source, case, book, hardware, read_trial, failed)
            if measured is not None:
                items = results.setdefault(link, {})
                items.setdefault(name, {})[branch] = measured
                # 失败端的原件照常保留，但不能把它当成后续端的一致性基准。
                if row['status'] == 'passed':
                    actual = measured['trials'][0]['response_sha256']
                    if expected is None:
                        expected = actual
                    elif actual != expected:
                        row.update(status='failed', reason='三端清单、输出或搜索记录不一致')
            records.append(row)
            print(ISSUE, scenario, name, branch, client, row['status'], row['reason'] or '', flush=True)

    print(f'#{ISSUE} {batch}：核对源码和二进制，归档实测回执', flush=True)
    for link, items in results.items():
        if link.startswith('controlled:'):
            path = private / link.removeprefix('controlled:')
            with path.open('x', encoding='utf-8', newline='\n') as stream:
                stream.write(encode({'items': items}) + '\n')
        else:
            save(public / link, {'items': items})
    if programs(wheel) != clients:
        raise SystemExit('采集期间源码、计量环境或二进制发生变化，仅保留原始回执')
    path = public / ('issues' if private is not None else 'public') / f'{ISSUE}.json'
    save(path, {'schema_version': 1, 'issue': ISSUE, 'records': records})
    print(f'#{ISSUE} {batch}：已保留报告与输出，复算 {len(records)} 条', flush=True)
    if verify(path, ids, private, frozen=FROZEN) != (len(records), 0) or any(r['status'] != 'passed' for r in records):
        raise SystemExit('项目对照未通过，已保留本批报告和输出')
    print(f'#{ISSUE} {batch}：三端项目实测与复核通过 {len(records)} 条')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wheel', type=Path, required=True, help='当前解释器安装的 CPU wheel 原件')
    parser.add_argument('--output', type=Path, required=True, help='新的公开输出目录')
    parser.add_argument('--controlled', type=Path, help='库外受控参考包与私有结果目录')
    args = parser.parse_args()
    public, private = resolve_output(args.output, args.controlled)
    if public.is_relative_to(FROZEN) or FROZEN.is_relative_to(public):
        parser.error('不得直接改写已发布证据')
    with tempfile.TemporaryDirectory() as directory:
        # TMP 也可能指向工作树，按与受控目录相同的隔离条件检查合成项目的暂存位置。
        _, scratch = resolve_output(public, Path(directory))
        collect(public, private, scratch, args.wheel.resolve())


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, ValueError, OverflowError, LookupError, TypeError, ImportError,
            subprocess.CalledProcessError, BadZipFile) as exc:
        raise SystemExit(f'项目采集或复核失败：{type(exc).__name__}，诊断摘要 {digest(str(exc))}') from None
