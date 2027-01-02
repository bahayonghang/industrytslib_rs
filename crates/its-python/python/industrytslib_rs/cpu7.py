"""CPU-7（#24）多尺度 Mamba 与多任务质量输出离线参考入口：接受 JSON 字符串或映射并返回解码后的字典。"""

from collections.abc import Mapping
import json
from typing import Any

from ._native import (
    CancelToken,
    run_multiscale_mamba as _run_multiscale_mamba,
)


def _encode(request: Mapping[str, Any] | str) -> str:
    if isinstance(request, str):
        return request
    if isinstance(request, Mapping):
        return json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    raise TypeError('request must be a JSON string or mapping')


def run_multiscale_mamba(
    request: Mapping[str, Any] | str, *, token: CancelToken | None = None
) -> dict[str, Any]:
    return _run_multiscale_mamba(_encode(request), token=token)
