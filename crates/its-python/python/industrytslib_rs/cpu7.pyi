from collections.abc import Mapping
from typing import Any

from . import CancelToken

def run_multiscale_mamba(request: Mapping[str, Any] | str, *, token: CancelToken | None = ...) -> dict[str, Any]: ...
