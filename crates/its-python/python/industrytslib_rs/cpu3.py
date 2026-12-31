"""三票 CPU-3 离线参考入口：接受 JSON 字符串或映射并返回解码后的字典。"""

from collections.abc import Mapping
import json
from typing import Any

from ._native import (
    CancelToken,
    run_conv as _run_conv,
    run_future_cv as _run_future_cv,
    run_pg_moead as _run_pg_moead,
)


def _encode(request: Mapping[str, Any] | str) -> str:
    if isinstance(request, str):
        return request
    if isinstance(request, Mapping):
        return json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    raise TypeError('request must be a JSON string or mapping')


def run_conv(request: Mapping[str, Any] | str, *, token: CancelToken | None = None) -> dict[str, Any]:
    return _run_conv(_encode(request), token=token)


def run_future_cv(request: Mapping[str, Any] | str, *, token: CancelToken | None = None) -> dict[str, Any]:
    return _run_future_cv(_encode(request), token=token)


def run_pg_moead(request: Mapping[str, Any] | str, *, token: CancelToken | None = None) -> dict[str, Any]:
    return _run_pg_moead(_encode(request), token=token)
