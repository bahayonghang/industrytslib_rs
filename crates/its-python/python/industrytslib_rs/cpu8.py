"""CPU-8（#25）图预测、TimeMixer、低频条件世界模型与 FutureCV 适配器离线参考入口：接受 JSON 字符串或映射并返回解码后的字典。"""

from collections.abc import Mapping
import json
from typing import Any

from ._native import (
    CancelToken,
    run_graph_lf_world as _run_graph_lf_world,
)


def _encode(request: Mapping[str, Any] | str) -> str:
    if isinstance(request, str):
        return request
    if isinstance(request, Mapping):
        return json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    raise TypeError('request must be a JSON string or mapping')


def run_graph_lf_world(
    request: Mapping[str, Any] | str, *, token: CancelToken | None = None
) -> dict[str, Any]:
    return _run_graph_lf_world(_encode(request), token=token)
