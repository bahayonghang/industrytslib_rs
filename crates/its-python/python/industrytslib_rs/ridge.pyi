from collections.abc import Sequence
from os import PathLike
from typing import Literal, Never, Self

import numpy as np
from numpy.typing import NDArray

from . import CancelToken

type _Values = NDArray[np.float64]
type _Names = list[str] | tuple[str, ...]

class Ridge:
    def __new__(cls, _private: Never, /) -> Self: ...
    @classmethod
    def fit(
        cls,
        windows: _Values,
        targets: _Values,
        *,
        columns: _Names,
        target_columns: _Names,
        pred_len: int,
        mean: Sequence[float],
        scale: Sequence[float],
        fit_range: Sequence[int],
        alpha: float = ...,
        fit_intercept: bool = ...,
        solver: Literal["svd"] = ...,
        standardized: bool = ...,
        copy: bool = ...,
        token: CancelToken | None = ...,
    ) -> Self: ...
    @classmethod
    def load(
        cls,
        path: str | PathLike[str],
        *,
        columns: _Names,
        target_columns: _Names,
        seq_len: int,
        pred_len: int,
        alpha: float = ...,
        fit_intercept: bool = ...,
        solver: Literal["svd"] = ...,
        token: CancelToken | None = ...,
    ) -> Self: ...
    def save(
        self,
        path: str | PathLike[str],
        *,
        package_id: str,
        token: CancelToken | None = ...,
    ) -> None: ...
    def predict(
        self,
        windows: _Values,
        *,
        columns: Sequence[str],
        standardized: bool = ...,
        original_units: bool = ...,
        copy: bool = ...,
        token: CancelToken | None = ...,
    ) -> _Values: ...
    def design(
        self,
        windows: _Values,
        *,
        columns: Sequence[str],
        standardized: bool = ...,
        copy: bool = ...,
        token: CancelToken | None = ...,
    ) -> _Values: ...
    def labels(
        self,
        targets: _Values,
        *,
        target_columns: Sequence[str],
        standardized: bool = ...,
        copy: bool = ...,
        token: CancelToken | None = ...,
    ) -> _Values: ...
    @property
    def coefficients(self) -> _Values: ...
    @property
    def intercept(self) -> _Values: ...
