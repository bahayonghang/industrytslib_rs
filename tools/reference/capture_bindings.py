"""从已安装 wheel 的 CPython 启动三个冷进程，分别归档合成和受控绑定结果。"""

import argparse
import hashlib
import json
import platform
import sys
import sysconfig
from datetime import UTC, datetime
from email.parser import BytesParser
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.metadata import distribution, version
from pathlib import Path
from zipfile import ZipFile

from bindings import (
    CLIENT, FEATURES, ISSUE, MEASUREMENT_PATH, command, exception_code, mask_digest,
    measurement_digest, sources, summarize, validate_environment,
)
from build import sha256, source, toolchain
from measure import HOST, PLATFORMS, describe, run
from native import SDK_VERSION, evaluate, workload
from provenance import git
from ridge_import import IMPORT, PACKAGE
from rules import VERSION

from evidence import (
    ROOT,
    _case,
    _reject_number,
    _unique,
    digest,
    encode,
    inventory,
    load,
    preapproved,
    resolve_output,
    save,
    verify,
)

WORKER = Path(__file__).resolve().with_name('wheel_worker.py')
MODULE = 'industrytslib_rs'
DIST = 'industrytslib-rs'


def measurement_source():
    if git('status', '--porcelain', '-uall', '--', MEASUREMENT_PATH):
        raise ValueError('绑定测量脚本或本地依赖尚未提交，不能登记正式对照')
    return source()


def installed(wheel):
    """不能只信构建回执：同一扩展与 Python 源码须实际来自此次 wheel。"""
    if (
        sys.implementation.name != 'cpython'
        or sys.version_info < (3, 12)
        or sysconfig.get_config_var('Py_GIL_DISABLED')
        or sys.prefix == sys.base_prefix
    ):
        raise ValueError('要求独立虚拟环境的常规 CPython 3.12 以上版本')
    receipt = wheel.with_name(wheel.name + '.json')
    if not receipt.is_file():
        raise ValueError('缺少 wheel 构建回执，请先运行 tools/reference/build_wheel.py')
    build = load(receipt)
    identity = dict(**measurement_source(), **toolchain(), wheel_sha256=sha256(wheel))
    if any(build.get(k) != v for k, v in identity.items()):
        raise ValueError('wheel 与当前提交、工具链、锁文件或构建摘要不符')
    dist = distribution(DIST)
    package = Path(dist.locate_file(MODULE)).resolve()
    if (
        dist.version != SDK_VERSION
        or package != (Path(sysconfig.get_path('platlib')) / MODULE).resolve()
        or not package.is_relative_to(Path(sys.prefix).resolve())
    ):
        raise ValueError('安装目录或发行版本与当前环境不符')
    src = ROOT / 'crates/its-python/python' / MODULE
    files = {p.relative_to(src).as_posix() for p in src.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    prefix = f'{MODULE}-{SDK_VERSION}-{tag}-{tag}-'
    if not wheel.name.startswith(prefix) or wheel.suffix != '.whl':
        raise ValueError('wheel 解释器或发行版本不匹配')
    with ZipFile(wheel) as archive:
        names = [member.filename for member in archive.infolist() if not member.is_dir()]
        members = {n.removeprefix(MODULE + '/') for n in names if n.startswith(MODULE + '/')}
        extensions = members & {'_native' + suffix for suffix in EXTENSION_SUFFIXES}
        on_disk = {
            p.relative_to(package).as_posix()
            for p in package.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts
        }
        if (
            len(names) != len(set(names))
            or len(extensions) != 1
            or members != files | extensions
            or members != on_disk
            or not {'__init__.py', '__init__.pyi', 'py.typed'} <= files
        ):
            raise ValueError('wheel、源码与安装目录中的扩展或 Python 文件集合不符')
        metadata = f'{MODULE}-{SDK_VERSION}.dist-info'
        for name in ('METADATA', 'WHEEL'):
            content = archive.read(f'{metadata}/{name}')
            if content != Path(dist.locate_file(f'{metadata}/{name}')).read_bytes():
                raise ValueError('已安装的发行元数据与 wheel 不符')
        wheel_info = BytesParser().parsebytes(content)
        generator = wheel_info['Generator']
        tags = wheel_info.get_all('Tag', [])
        platform_tag = 'win_amd64' if sys.platform == 'win32' else 'linux'
        if (
            not generator
            or not generator.lower().startswith('maturin')
            or not any(t.startswith(f'{tag}-{tag}-') and platform_tag in t for t in tags)
        ):
            raise ValueError('绑定未由 maturin 为当前解释器和平台打包')
        for name in files:
            content = archive.read(f'{MODULE}/{name}')
            if content != (src / name).read_bytes() or content != (package / name).read_bytes():
                raise ValueError(f'绑定 Python 文件与源码或安装内容不一致：{name}')
        (extension,) = extensions
        with archive.open(f'{MODULE}/{extension}') as stream:
            checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    hardware = describe(package / extension)
    if checksum != hardware['binary_sha256']:
        raise ValueError('wheel 与已安装的扩展摘要不一致')
    hardware.update(build=build, python=f'CPython {platform.python_version()}', numpy=version('numpy'),
                    measurement_sha256=measurement_digest(build['commit']))
    validate_environment(hardware, PLATFORMS[HOST])
    import industrytslib_rs as its
    from industrytslib_rs import _native

    if (
        Path(its.__file__).resolve() != package / '__init__.py'
        or Path(_native.__file__).resolve() != package / extension
        or its.capabilities() != {'version': SDK_VERSION, 'devices': ['cpu'], 'features': FEATURES}
    ):
        raise ValueError('实际导入的模块、版本或 CPU 特性不符')
    return hardware


def measure_case(payload, metadata, hardware, scratch):
    trials = []
    measured = dict(metadata, hardware=hardware, trials=trials)
    for _ in range(3):
        data, wall, peak = run([sys.executable, '-I', '-B', WORKER], payload, scratch=scratch, cwd=scratch)
        trial = json.loads(data, object_pairs_hook=_unique, parse_constant=_reject_number)
        fields = {'outputs', 'copies', 'exception_code', 'extension_sha256', 'compute_ns', 'call_ns', 'binding_ns'}
        # 是否必须有掩码、掩码与独立参考是否一致，由 summarize 按规范 ID 判定。
        if isinstance(trial, dict) and 'mask_sha256' in trial:
            fields.add('mask_sha256')
        if sys.platform == 'win32':
            fields.add('process_peak_bytes')
        if not isinstance(trial, dict) or set(trial) != fields:
            raise ValueError('绑定进程回执字段不完整')
        # Windows 的 venv 启动器可能不是解释器进程，取解释器本身报告的工作集峰值。
        if sys.platform == 'win32':
            peak = trial.pop('process_peak_bytes')
        outputs = trial.pop('outputs')
        if not isinstance(outputs, dict) or not outputs:
            raise ValueError('绑定没有返回实际输出')
        if not trials:
            measured.update(outputs=outputs, exception_code=trial['exception_code'])
        trials.append(dict(**trial, result_sha256=digest(outputs), wall_ns=wall, peak_bytes=peak))
    return measured


def collect(root, public, private, hardware, ids):
    cases = sources(root, ids)
    book = load(root / f'rules/{VERSION}.json')
    if private:
        verify(root / 'issues/3.json', ids, private)
    batch = f'bindings-15-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}'
    references, results, records = {}, {}, []
    for (name, branch, scenario), source_row in cases.items():
        controlled = scenario == 'yangquan'
        if controlled and private is None:
            continue
        native = source_row.pop('native')
        case = _case(source_row['reference'], source_row, root, private, references)
        if (
            digest(case['inputs']) != source_row['input_sha256']
            or digest(case['outputs']) != native['reference_output_sha256']
        ):
            raise ValueError(f'冻结输入或参考输出摘要不同：{name}/{branch}')
        package = str(root / 'references' / PACKAGE) if branch == IMPORT else None
        payload = encode({'id': name, 'branch': branch, 'inputs': case['inputs'], 'package': package}).encode()
        row = dict(
            source_row,
            client=CLIENT,
            platform=HOST,
            batch=batch,
            features=FEATURES,
            implementation_version=SDK_VERSION,
            command=command(private is not None),
        )
        metadata = {k: row[k] for k in ('client', 'platform', 'batch', 'input_sha256')}
        if not preapproved(book, datetime.now(UTC).isoformat()):
            raise ValueError('启动绑定前必须已有有效预批')
        try:
            measured = measure_case(payload, metadata, dict(hardware, native=native), private if controlled else None)
            stamp = datetime.now(UTC).isoformat()
            measured['comparison_at'] = stamp
            if measured['exception_code'] != exception_code(name):
                raise ValueError('绑定未触发指定的拒绝异常')
            perf = summarize(measured, *workload(branch, case['inputs']), masks=mask_digest(name, case))
        except (RuntimeError, OSError, ValueError, OverflowError) as exc:
            # 子进程的 stderr 由 measure.run 脱敏；其它异常也不能泄露受控值。
            reason = str(exc) if isinstance(exc, RuntimeError) else f'{type(exc).__name__}，诊断摘要 {digest(str(exc))}'
            row.update(
                status='failed',
                reason=reason,
                result=None,
                result_sha256=None,
                performance=None,
                error={'first_difference': 'execution', 'native': native},
                comparison_at=datetime.now(UTC).isoformat(),
            )
        else:
            outputs = measured['outputs']
            status, errors = evaluate(book, name, branch, scenario, case, outputs, stamp)
            results.setdefault(scenario, {}).setdefault(name, {})[branch] = measured
            link = f'controlled:{batch}.json' if controlled else 'runs/15.json'
            row.update(
                status=status,
                reason=None if status == 'passed' else '绑定输出超出预批范围',
                result=link,
                result_sha256=digest(outputs),
                performance=perf,
                comparison_at=stamp,
                error=dict(errors, exception_code=measured['exception_code']),
            )
        records.append(row)
        print(ISSUE, scenario, name, branch, row['status'], row['reason'] or '')
    # 脚本从工作树启动，不能在采集中途切换版本后把计量归给原提交。
    if any(hardware['build'][k] != v for k, v in measurement_source().items()):
        raise ValueError('绑定采集期间源码、锁文件或测量脚本版本发生变化')
    if 'synthetic' in results:
        save(public / 'runs/15.json', {'items': results['synthetic']})
    if 'yangquan' in results:
        with (private / f'{batch}.json').open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(encode({'items': results['yangquan']}) + '\n')
    directory = 'issues' if private else 'public'
    path = public / directory / '15.json'
    save(path, {'schema_version': 1, 'issue': ISSUE, 'records': records})
    if verify(path, ids, private, frozen=root) != (len(records), 0):
        raise ValueError('本批绑定实测存在未核对记录')
    if any(row['status'] != 'passed' for row in records):
        raise SystemExit('绑定对照未通过，已保留本批报告和输出')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wheel', type=Path, required=True, help='当前解释器安装的 CPU wheel 原件')
    parser.add_argument('--output', type=Path, required=True, help='新的公开输出目录')
    parser.add_argument('--controlled', type=Path, help='库外受控包及对应私有结果目录')
    args = parser.parse_args()
    root = ROOT / 'evidence'
    public, private = resolve_output(args.output, args.controlled)
    if public.is_relative_to(root) or root.is_relative_to(public):
        parser.error('不得直接改写已发布证据')
    hardware = installed(args.wheel.resolve())
    public.mkdir(parents=True, exist_ok=False)
    collect(root, public, private, hardware, set(inventory()))


if __name__ == '__main__':
    main()
