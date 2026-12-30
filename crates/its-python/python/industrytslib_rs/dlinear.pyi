from collections.abc import Sequence
from os import PathLike
from typing import Self, TypedDict

import numpy as np
from numpy.typing import NDArray

from . import CancelToken

type _Values = NDArray[np.float32]
type _Mask = NDArray[np.bool_]

class _Step(TypedDict):
    padded: _Values
    residual: _Values
    trend: _Values
    seasonal_projection: _Values
    trend_projection: _Values
    prediction: _Values
    loss: float
    input_gradient: _Values
    gradients: dict[str, _Values]

class DLinear:
    def __init__(
        self,
        *,
        seq_len: int,
        pred_len: int,
        moving_avg: int,
        individual: bool,
        channels: Sequence[str],
        weights: dict[str, _Values],
        copy: bool = ...,
        token: CancelToken | None = ...,
    ) -> None: ...
    @classmethod
    def load_inference(
        cls,
        directory: str | PathLike[str],
        *,
        seq_len: int,
        pred_len: int,
        moving_avg: int,
        individual: bool,
        channels: Sequence[str],
        token: CancelToken | None = ...,
    ) -> Self: ...
    def save_inference(
        self,
        directory: str | PathLike[str],
        *,
        token: CancelToken | None = ...,
    ) -> None: ...
    def parameters(self, *, token: CancelToken | None = ...) -> dict[str, _Values]: ...
    def predict(
        self,
        x: _Values,
        *,
        channels: Sequence[str],
        valid: _Mask | None = ...,
        copy: bool = ...,
        token: CancelToken | None = ...,
    ) -> _Values: ...
    def step(
        self,
        x: _Values,
        target: _Values,
        *,
        channels: Sequence[str],
        lr: float,
        valid: _Mask | None = ...,
        target_valid: _Mask | None = ...,
        copy: bool = ...,
        token: CancelToken | None = ...,
    ) -> _Step: ...
