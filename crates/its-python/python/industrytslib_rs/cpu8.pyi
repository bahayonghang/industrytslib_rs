from collections.abc import Mapping
from typing import Any

from . import CancelToken

def run_graph_lf_world(request: Mapping[str, Any] | str, *, token: CancelToken | None = ...) -> dict[str, Any]: ...
