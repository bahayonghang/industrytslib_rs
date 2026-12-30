"""采集整包发布的三次 release 冷启动；按主机记录单进程峰值的计量范围。"""

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from build import sha256, source, toolchain
from capture_services import compile_tests, release_program, test_details
from evidence import ROOT, digest, inventory, save, verify
from measure import HOST, run
from native import SDK_VERSION
from publication import BRANCH, ISSUE, MEMORY_SCOPE, SCENARIO, checked_publication, contract, identity, suite
from services import summarize

SHADOW = 'publication_shadow'
SHADOW_SOURCE = f'examples/{SHADOW}.rs'


def release_pair(case, release, artifacts, *, shadow=False):
    """只认同一轮 Cargo 回执中的指定消费端和校验器，不从目录补齐缺失程序。"""
    spec = suite(case)
    inputs = case['inputs']
    kind, name, consumer = ('example', SHADOW, SHADOW_SOURCE) if shadow else ('test', spec.target, inputs['consumer'])
    main, = [m for m in artifacts if m['target']['kind'] == [kind] and m['target']['name'] == name]
    child, = [m for m in artifacts if m['target']['kind'] == ['bin'] and m['target']['name'] == inputs['verifier']]
    program = release_program(spec, release, main)
    verifier = release_program(spec, release, child)
    package = ROOT / 'crates' / spec.package
    suffix = '.exe' if sys.platform == 'win32' else ''
    if (child['package_id'] != main['package_id'] or program.samefile(verifier)
            or verifier != release / (inputs['verifier'] + suffix)
            or shadow and program != release / 'examples' / (name + suffix)
            or Path(main['target']['src_path']).resolve() != (package / consumer).resolve()
            or Path(child['target']['src_path']).resolve() != (package / inputs['verifier_source']).resolve()):
        raise ValueError('整包发布消费端与校验器不是指定源码的同批 release 产物')
    return program, verifier


def capture(output, build_path):
    root = ROOT / 'evidence'
    if output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError('不得覆盖已发布的证据目录')
    output.mkdir(parents=True, exist_ok=False)
    case = contract(root)
    spec = suite(case)
    origin, compiler = source(), toolchain()
    release, artifacts = compile_tests(spec, compiler, build_path=build_path)
    program, verifier = release_pair(case, release, artifacts)
    perf = test_details(spec, origin, compiler, program)
    perf.update(memory_scope=MEMORY_SCOPE[HOST], verifier_sha256=sha256(verifier))
    perf['build'].update(version=SDK_VERSION, verifier_sha256=perf['verifier_sha256'],
                         **{k: case['inputs'][k] for k in ('consumer', 'verifier', 'verifier_source')})

    # 不经 Cargo 启动，不传入工作树环境变量，禁止误入仅供竞争写者使用的子进程分支。
    command = [program, '--test-threads=1', '--color', 'never', '--format', 'pretty']
    batch = datetime.now(UTC).strftime('publication-%Y%m%dT%H%M%S%fZ')
    trials = []
    for _ in range(3):
        data, elapsed, peak = run(command, b'', cwd=ROOT / 'crates' / spec.package)
        text = data.decode()
        tests = checked_publication(case, text)
        if sha256(program) != perf['binary_sha256'] or sha256(verifier) != perf['verifier_sha256']:
            raise ValueError('实测期间发布测试程序或校验器发生变更')
        trials.append(dict(tests=tests, stdout=text, wall_ns=elapsed, peak_bytes=peak))
        print(f"整包发布：{len(tests)} 项，{elapsed} ns，峰值 {peak} bytes（{perf['memory_scope']}）", flush=True)
    if origin != source() or compiler != toolchain():
        raise ValueError('实测期间源码、锁文件或编译器发生变更')

    perf.update(summarize(trials))
    outputs = dict(tests=trials[0]['tests'], trials=[t['stdout'] for t in trials], performance_sha256=digest(perf))
    row = identity(case)
    row.update(platform=HOST, implementation_version=origin['commit'], batch=batch,
               comparison_at=datetime.now(UTC).isoformat(), performance=perf, result_sha256=digest(outputs))
    result = {key: row[key] for key in ('client', 'batch', 'comparison_at', 'input_sha256')}
    result['outputs'] = outputs
    save(output / row['result'], {'items': {SCENARIO: {BRANCH: result}}})
    index = output / f'issues/{ISSUE}.json'
    save(index, dict(schema_version=1, issue=ISSUE, records=[row]))
    if verify(index, set(inventory()), frozen=root) != (1, 0):
        raise ValueError('整包发布回执不完整')
    print(f'#{ISSUE} 核实 1 组整包发布契约')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--build-path', help='CI 仅向 Cargo 提供工具链和链接工具目录')
    args = parser.parse_args()
    capture(args.output.resolve(), args.build_path)
