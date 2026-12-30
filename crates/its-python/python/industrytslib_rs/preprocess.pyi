from typing import Literal, NotRequired, Self, TypeAlias, TypedDict

from . import CancelToken

_Name: TypeAlias = Literal[
    "impute_forward_fill",
    "series_difference",
    "smooth_moving_average",
    "impute_linear",
    "impute_spline",
    "outlier_iqr",
    "outlier_zscore",
    "smooth_median",
    "smooth_quantile",
    "smooth_gaussian_kernel",
    "smooth_loess",
    "smooth_savgol",
    "smooth_spline",
]
_Columns: TypeAlias = list[str] | tuple[str, ...]
_Data: TypeAlias = dict[str, list[float | None]]
_Masks: TypeAlias = dict[str, list[bool]]

class _Difference(TypedDict):
    difference_order: int
    seasonal_difference: bool
    seasonal_periods: int | None

class _DifferenceColumn(_Difference):
    original_column: str
    differenced_column: str
    original_length: int
    differenced_length: int
    lost_observations: int

class _Summary(_Difference):
    total_columns: int
    successful_difference: int

class _Info(TypedDict):
    columns: dict[str, _DifferenceColumn]
    summary: _Summary

class _Result(TypedDict):
    values: dict[str, list[float | None] | list[bool]]
    missing: _Masks
    original_missing: _Masks
    filled: _Masks
    info: NotRequired[_Info]

class Preprocessor:
    def __init__(
        self,
        name: _Name,
        *,
        columns: _Columns,
        online: bool = ...,
        token: CancelToken | None = ...,
        **options: object,
    ) -> None: ...
    def transform(self, data: _Data, *, times: list[int] | None = ...) -> _Result: ...
    def dumps(self) -> bytes: ...
    @classmethod
    def loads(cls, state: bytes, *, token: CancelToken | None = ...) -> Self: ...

def preprocess(
    name: _Name,
    data: _Data,
    *,
    columns: _Columns | None = ...,
    online: bool = ...,
    times: list[int] | None = ...,
    token: CancelToken | None = ...,
    **options: object,
) -> _Result: ...
