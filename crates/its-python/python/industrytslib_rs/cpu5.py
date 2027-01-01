"""CPU-5（#27）分钟级质量融合模型离线参考入口：接受 JSON 字符串或映射并返回解码后的字典。"""

from collections.abc import Mapping
import json
from typing import Any

from ._native import (
    CancelToken,
    run_fusion as _run_fusion,
)


def _encode(request: Mapping[str, Any] | str) -> str:
    if isinstance(request, str):
        return request
    if isinstance(request, Mapping):
        return json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    raise TypeError('request must be a JSON string or mapping')


def run_fusion(request: Mapping[str, Any] | str, *, token: CancelToken | None = None) -> dict[str, Any]:
    return _run_fusion(_encode(request), token=token)
