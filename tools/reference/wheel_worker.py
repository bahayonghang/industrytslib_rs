"""隔离解释器消费一条冻结输入。只向标准输出写本次调用的实际结果。"""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import industrytslib_rs as its


def main():
    # -I 阻止工作区遮蔽已安装的包；确认已加载的二进制后才引入消费示例。
    extension = Path(its._native.__file__).resolve()
    if not extension.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError('扩展不属于当前安装环境')
    with extension.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evidence import _reject_number, _unique, digest, encode
    from freeze import DL, RIDGE

    request = json.load(sys.stdin.buffer, object_pairs_hook=_unique, parse_constant=_reject_number)
    name = request['id']
    if name == DL:
        from wheel_cases.dlinear import exercise
    elif name == RIDGE:
        from wheel_cases.ridge import exercise
    elif name.startswith('direct:preprocess:'):
        from wheel_cases.preprocess import exercise
    else:
        raise ValueError('不属于绑定验收范围的规范 ID')
    package = Path(request['package']) if request['package'] is not None else None
    token = its.CancelToken()
    with tempfile.TemporaryDirectory() as directory:
        outputs, code, call_ns = exercise(name, request['branch'], request['inputs'], token=token,
                                          package=package, scratch=Path(directory))
    if token.used_bytes:
        raise RuntimeError('释放调用结果后仍持有 Rust 许可')
    copies = token.copies
    binding_ns = call_ns - token.compute_ns - sum(item['ns'] for item in copies.values())
    record = dict(outputs=outputs, exception_code=code, copies=copies, call_ns=call_ns,
                  compute_ns=token.compute_ns, binding_ns=binding_ns, extension_sha256=checksum)
    if name.startswith('direct:preprocess:'):
        record['mask_sha256'] = digest(outputs.pop('masks'))
    if sys.platform == 'win32':
        # 虚拟环境的 python.exe 可能只是重定向器；取实际加载扩展的当前进程。
        import ctypes
        from types import SimpleNamespace
        from measure import _windows_peak
        record['process_peak_bytes'] = _windows_peak(
            SimpleNamespace(_handle=ctypes.windll.kernel32.GetCurrentProcess()))
    sys.stdout.buffer.write(encode(record).encode('utf-8'))


if __name__ == '__main__':
    main()
