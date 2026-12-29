"""取阳泉原始过程序列。化验时间是采样时间，不能据此推定发布时间。"""

import csv
import hashlib
import math
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import TextIO


CHANNEL = '分解炉出口温度'
SOURCES = {
    'data_in_control.csv': '3bee1cb622275c4fa0dd712b4a07b266d52615725b132232c403d08cf2c17988',
    'data_in_quality.csv': '9247ab9633da0987b8d323a06789701dd59802ef5668edc75940518ef83adbd8',
    'data_out.csv': '092af65e5c14a9ea624a2439fb5bdf111d946fb85803377a94c18101181282c0',
}


def first_window(source: TextIO, size: int) -> tuple[int, list[float]]:
    """取首个连续、有限且非常量的分钟窗口，返回起始物理行号（含表头）。"""
    window = deque(maxlen=size)
    previous = None
    reader = csv.DictReader(source)
    for row in reader:
        time = datetime.strptime(row['DateTime'], '%Y-%m-%d %H:%M:%S')
        if previous is not None and time - previous != timedelta(minutes=1):
            window.clear()
        previous = time
        value = float(row[CHANNEL] or 'nan')
        if not math.isfinite(value):
            window.clear()
            continue
        window.append(value)
        if len(window) == size and min(window) != max(window):
            return reader.line_num - size + 1, list(window)
    raise ValueError('无符合要求的连续分钟窗口')


def yangquan(directory: Path) -> tuple[int, list[float]]:
    for name, expected in SOURCES.items():
        with (directory / name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'{name} 与已冻结的阳泉孪生样本不符')
    with (directory / 'data_in_control.csv').open(encoding='utf-8-sig', newline='') as source:
        return first_window(source, 64)


def synthetic() -> list[float]:
    """独立生成的可再分发算例，不由工厂记录归一化或扰动而来。"""
    return [2.0 + (i % 11 - 5) / 4 + ((i * i) % 7) / 8 for i in range(64)]
