"""六票 CPU 离线参考入口：接受 JSON 字符串或映射并返回解码后的字典。"""

from collections.abc import Mapping
import json
from typing import Any

from ._native import (
    CancelToken,
    run_attention as _run_attention,
    run_ensemble as _run_ensemble,
    run_monitoring as _run_monitoring,
    run_recurrent as _run_recurrent,
    run_regression as _run_regression,
    run_trajectory as _run_trajectory,
)


def _encode(request: Mapping[str, Any] | str) -> str:
    if isinstance(request, str):
        return request
    if isinstance(request, Mapping):
        return json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    raise TypeError('request must be a JSON string or mapping')


def run_recurrent(request: Mapping[str, Any] | str, *, token: CancelToken | None = None) -> dict[str, Any]:
    return _run_recurrent(_encode(request), token=token)


def run_attention(request: Mapping[str, Any] | str, *, token: CancelToken | None = None) -> dict[str, Any]:
    return _run_attention(_encode(request), token=token)


def run_trajectory(request: Mapping[str, Any] | str, *, token: CancelToken | None = None) -> dict[str, Any]:
    return _run_trajectory(_encode(request), token=token)


def run_regression(request: Mapping[str, Any] | str, *, token: CancelToken | None = None) -> dict[str, Any]:
    return _run_regression(_encode(request), token=token)


def run_ensemble(request: Mapping[str, Any] | str, *, token: CancelToken | None = None) -> dict[str, Any]:
    return _run_ensemble(_encode(request), token=token)


def run_monitoring(request: Mapping[str, Any] | str, *, token: CancelToken | None = None) -> dict[str, Any]:
    return _run_monitoring(_encode(request), token=token)
