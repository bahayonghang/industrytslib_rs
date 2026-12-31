"""从隔离解释器调用已安装的项目入口，只回传实测结果与本次调用的开销。"""

import hashlib
import json
import sys
import sysconfig
from pathlib import Path
from time import perf_counter_ns

import industrytslib_rs as its
from industrytslib_rs import _native


def main():
    path = Path(sys.argv[1])
    package = (Path(sysconfig.get_path('platlib')) / 'industrytslib_rs').resolve()
    extension = Path(_native.__file__).resolve()
    if (
        not package.is_relative_to(Path(sys.prefix).resolve())
        or Path(its.__file__).resolve() != package / '__init__.py'
        or extension.parent != package
    ):
        raise RuntimeError('项目入口或扩展不属于当前安装环境')
    with extension.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    if checksum != sys.argv[2]:
        raise RuntimeError('加载的扩展与已核验的 wheel 不一致')

    token = its.CancelToken()
    started = perf_counter_ns()
    response = its.run(path, token=token)
    call_ns = perf_counter_ns() - started
    if token.used_bytes:
        raise RuntimeError('项目返回后仍持有 Rust 许可')
    copies = token.copies
    compute_ns = token.compute_ns
    binding_ns = call_ns - compute_ns - sum(item['ns'] for item in copies.values())
    record = dict(response=response, extension_sha256=checksum, copies=copies,
                  call_ns=call_ns, compute_ns=compute_ns, binding_ns=binding_ns)
    data = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
    output = sys.stdout.buffer
    if sys.platform == 'win32':
        # venv 的启动器可能另起解释器。完整写出响应再由实际解释器补交一个小型峰值回执。
        output.write(memoryview(data)[:-1])
        output.flush()
        import ctypes
        from types import SimpleNamespace

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from measure import _windows_peak

        peak = _windows_peak(SimpleNamespace(_handle=ctypes.windll.kernel32.GetCurrentProcess()))
        output.write(b',"process_peak_bytes":%d}' % peak)
    else:
        output.write(data)


if __name__ == '__main__':
    main()
