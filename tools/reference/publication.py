"""整包发布只核对真实消费端的契约，不为模型算法或人工复核签字。"""

import re

from evidence import digest, load
from native import SDK_VERSION
from provenance import git
from services import Suite, check_observed, validate_release

ISSUE = 12
SCENARIO = 'model-publication'
BRANCH = 'publication'
REFERENCE = 'references/publication.json'
REFERENCE_DIGEST = '15795affae58b0119b5477043521ff42d7beaa6cfb1db440821c46fd4e3f1bdd'

# Linux wait4 可能带回已等待后代的更大峰值，不是同时驻留量之和。
MEMORY_SCOPE = {
    'win32-AMD64': 'test_parent_process',
    'linux-x86_64': 'max_single_process_rss_including_waited_descendants',
}


def contract(root):
    pack = load(root / REFERENCE)
    if digest(pack) != REFERENCE_DIGEST:
        raise ValueError('整包发布的输入、模型或验收用例与冻结记录不符')
    return pack['items'][SCENARIO][BRANCH]


def identity(case):
    inputs = case['inputs']
    return dict(id=None, related_ids=inputs['models'], scenario=SCENARIO, task='publication',
                branch=BRANCH, client='rust-sdk', device='cpu', precision='exact',
                capability='publication', features=inputs['features'], rule_version='publication-v1',
                applicability=inputs['protocol'], reference=REFERENCE, reference_sha256=REFERENCE_DIGEST,
                input_sha256=digest(inputs), result=f'runs/{ISSUE}.json', status='contract_verified',
                error=None, reason=None, approval=None,
                command='python -B -S tools/reference/capture_publication.py --output "$OUT"')


def suite(case):
    inputs = case['inputs']
    return Suite(ISSUE, inputs['package'], BRANCH, tuple(inputs['features']))


def validate_publication(root, records):
    case = contract(root)
    if len(records) != 1 or any(records[0][k] != v for k, v in identity(case).items()):
        raise ValueError('整包发布记录与指定场景、模型或命令不符')
    row = records[0]
    build = validate_release('整包发布', suite(case), row, case['outputs']['tests'])
    perf = row['performance']
    verifier = perf.get('verifier_sha256')
    if (not re.fullmatch(r'publication-\d{8}T\d{12}Z', row['batch'])
            or perf.get('memory_scope') != MEMORY_SCOPE[row['platform']]
            or build.get('version') != SDK_VERSION
            or any(build.get(k) != case['inputs'][k] for k in ('consumer', 'verifier', 'verifier_source'))
            or not isinstance(verifier, str) or not re.fullmatch('[0-9a-f]{64}', verifier)
            or verifier == perf['binary_sha256'] or build.get('verifier_sha256') != verifier):
        raise ValueError('整包发布的批次、计量范围或同批校验器不符')
    # 旧版回执也有真实的锁和源码树摘要；提交本身还必须同时包含这两个入口。
    sources = {f"crates/{build['package']}/{build[k]}" for k in ('consumer', 'verifier_source')}
    tracked = git('ls-tree', '-r', '--name-only', build['commit'], '--', *sorted(sources))
    if set(tracked.decode().splitlines()) != sources:
        raise ValueError('整包发布的源码提交缺少消费端或校验器')


def checked_publication(case, text):
    # 不接受过滤、忽略、仅子进程片段或多个测试进程拼接出的成功摘要。
    lines = [line for line in text.splitlines() if line]
    count = len(case['outputs']['tests'])
    if (len(lines) != count + 2 or lines[0] != f'running {count} tests'
            or not re.fullmatch(rf'test result: ok\. {count} passed; 0 failed; 0 ignored; '
                                r'0 measured; 0 filtered out; finished in \d+\.\d+s', lines[-1])):
        raise ValueError('未完整运行整包发布测试')
    tests = sorted(m[1] for line in lines[1:-1] if (m := re.fullmatch(r'test (\S+) \.\.\. ok', line)))
    check_observed(BRANCH, case, {'tests': tests})
    return tests


def validate_observations(case, perf, outputs):
    # 三份原始 libtest 输出和构建、计量摘要一起进入 result_sha256，归档后仍可逐次复查。
    if (not isinstance(outputs, dict) or set(outputs) != {'tests', 'trials', 'performance_sha256'}
            or outputs['performance_sha256'] != digest(perf)
            or not isinstance(outputs['trials'], list) or len(outputs['trials']) != 3):
        raise ValueError('整包发布缺少三次实测输出或构建计量摘要不符')
    for text in outputs['trials']:
        if not isinstance(text, str) or checked_publication(case, text) != outputs['tests']:
            raise ValueError('整包发布的实测用例与结果不符')
