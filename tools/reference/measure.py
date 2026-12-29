"""直接启动已构建的 Rust 示例，测冷进程墙钟时间和内核记录的峰值驻留内存。"""

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from time import perf_counter_ns
from typing import NamedTuple


class Platform(NamedTuple):
    target: str
    memory: str


PLATFORMS = {'win32-AMD64': Platform('x86_64-pc-windows-msvc', 'PeakWorkingSetSize'),
             'linux-x86_64': Platform('x86_64-unknown-linux-gnu', 'wait4_maxrss')}
HOST = sys.platform + '-' + platform.machine()


def _windows_peak(process):
    import ctypes as c
    from ctypes import wintypes

    class Counters(c.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD), ('peak', c.c_size_t),
                    ('remaining', c.c_size_t * 7)]

    values = Counters()
    values.cb = c.sizeof(values)
    handle = wintypes.HANDLE(int(process._handle))
    if not c.windll.psapi.GetProcessMemoryInfo(handle, c.byref(values), values.cb):
        raise c.WinError()
    return values.peak


def run(command, payload, *, scratch=None, cwd=None, forward=()):
    # 直接启动二进制，不经 cargo、shell 或中间启动器，否则峰值会记到另一个进程。
    # Rust 的重载试验也会写临时模型。子进程与计量器必须使用同一授权目录。
    directory = os.fspath(scratch) if scratch is not None else tempfile.gettempdir()
    env = {'PATH': '', 'RAYON_NUM_THREADS': '1', 'TMPDIR': directory, 'TMP': directory, 'TEMP': directory}
    if sys.platform == 'win32':
        env['SYSTEMROOT'] = os.environ['SYSTEMROOT']
    for key in forward:
        env[key] = os.environ[key]
    with tempfile.TemporaryFile(dir=scratch) as source, tempfile.TemporaryFile(dir=scratch) as result:
        source.write(payload)
        source.seek(0)
        started = perf_counter_ns()
        with subprocess.Popen(command, stdin=source, stdout=result, stderr=subprocess.PIPE, env=env, cwd=cwd) as process:
            if sys.platform == 'win32':
                error = process.communicate()[1]
                peak = _windows_peak(process)
            else:
                error = process.stderr.read()
                _, status, usage = os.wait4(process.pid, 0)
                process.returncode = os.waitstatus_to_exitcode(status)
                peak = usage.ru_maxrss * 1024
            elapsed = perf_counter_ns() - started
            if process.returncode:
                # 不把可能含受控输入的子进程诊断串到公开日志。
                raise RuntimeError(f'原生进程退出 {process.returncode}，诊断摘要 {hashlib.sha256(error).hexdigest()}')
        if not peak:
            raise RuntimeError('无法读取实际峰值内存')
        result.seek(0)
        return result.read(), elapsed, peak


def describe(executable):
    if HOST not in PLATFORMS:
        raise ValueError('只核对 Windows 与 Linux CPU')
    cpu = platform.processor()
    if sys.platform == 'linux':
        with open('/proc/cpuinfo', encoding='utf-8') as stream:
            cpu = next(line.split(':', 1)[1].strip() for line in stream if line.startswith('model name'))
    with executable.open('rb') as stream:
        binary = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(cpu=cpu, os=platform.release(), binary_sha256=binary, threads=1,
                method='cold_process_with_json', warmups=0,
                memory=PLATFORMS[HOST].memory)


def statistics(times, units, unit):
    """三次独立冷启动，最近秩分位；吞吐按累计工作量除以总时间。"""
    ordered = sorted(times)
    latency = {f'p{p}': ordered[(len(times) * p - 1) // 100] for p in (50, 95, 99)}
    return dict(latency_ns=latency, units=units, unit=unit,
                units_per_second=units * len(times) * 1_000_000_000 / sum(times))


def checksum(data):
    from evidence import _unique
    result = json.loads(data, object_pairs_hook=_unique)
    if (not isinstance(result, dict) or set(result) != {'checksum'}
            or type(result['checksum']) is not float or not math.isfinite(result['checksum'])):
        raise ValueError('扫描长度测量缺少有效校验值')
    return result['checksum']


def measure(executable, payload, *args, scratch=None):
    times, peaks = [], []
    output = None
    for _ in range(3):
        data, elapsed, peak = run([executable, *args], payload, scratch=scratch)
        if output is not None and data != output:
            raise ValueError('固定请求的独立进程结果不一致')
        output = data
        times.append(elapsed)
        peaks.append(peak)
    return output, dict(wall_ns=times, peak_bytes=peaks)
