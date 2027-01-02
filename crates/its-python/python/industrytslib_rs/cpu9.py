"""CPU-9（#26）FutureCV 条件世界模型族离线参考入口：接受 JSON 字符串或映射并返回解码后的字典。"""

from collections.abc import Mapping
import json
from typing import Any

from ._native import (
    CancelToken,
    run_future_cv_world as _run_future_cv_world,
)


def _encode(request: Mapping[str, Any] | str) -> str:
    if isinstance(request, str):
        return request
    if isinstance(request, Mapping):
        return json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    raise TypeError('request must be a JSON string or mapping')


def run_future_cv_world(
    request: Mapping[str, Any] | str, *, token: CancelToken | None = None
) -> dict[str, Any]:
    return _run_future_cv_world(_encode(request), token=token)
