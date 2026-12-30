from collections.abc import Iterator
from typing import Never, NotRequired, Protocol, Self, TypedDict, Unpack, overload

import numpy as np
from numpy.typing import NDArray
from polars import DataFrame as _DataFrame

from . import CancelToken

type _Names = list[str] | tuple[str, ...]
type _Values = NDArray[np.float64]
type _Mask = NDArray[np.bool_]
type _Time = NDArray[np.int64]

class _Stream(Protocol):
    def __arrow_c_stream__(self) -> object: ...

class _Plan(TypedDict):
    features: _Names
    targets: _Names
    history: int
    horizon: int
    train_end: int
    validation_end: int
    strict: NotRequired[bool]
    standardize: NotRequired[bool]

class _Stats(TypedDict):
    count: int
    mean: float
    scale: float

class _Fit(TypedDict):
    features: dict[str, _Stats]
    targets: dict[str, _Stats]

class DatasetBatch:
    def __new__(cls, _private: Never, /) -> Self: ...
    @property
    def anchors(self) -> _Time: ...
    @property
    def inputs(self) -> _Values: ...
    @property
    def valid(self) -> _Mask: ...
    @property
    def labels(self) -> _Values: ...
    @property
    def label_valid(self) -> _Mask: ...

class DatasetPartition:
    def __new__(cls, _private: Never, /) -> Self: ...
    def __len__(self) -> int: ...
    def batches(self, batch_size: int) -> Iterator[DatasetBatch]: ...

class Dataset:
    def __new__(cls, _private: Never, /) -> Self: ...
    @overload
    @staticmethod
    def from_numpy(
        values: _Values,
        *,
        time: _Time,
        valid: _Mask,
        columns: _Names,
        step_ms: int,
        available_at: _Time | None = ...,
        copy: bool = ...,
        token: CancelToken | None = ...,
        **options: Unpack[_Plan],
    ) -> Dataset: ...
    @overload
    @staticmethod
    def from_numpy(
        values: _Values,
        *,
        time: _Time,
        valid: _Mask,
        columns: _Names,
        step_ms: int,
        state: bytes,
        available_at: _Time | None = ...,
        copy: bool = ...,
        token: CancelToken | None = ...,
    ) -> Dataset: ...
    @overload
    @staticmethod
    def from_arrow(
        table: _Stream,
        *,
        time: str,
        columns: _Names,
        step_ms: int,
        available_at: str | None = ...,
        copy: bool = ...,
        token: CancelToken | None = ...,
        **options: Unpack[_Plan],
    ) -> Dataset: ...
    @overload
    @staticmethod
    def from_arrow(
        table: _Stream,
        *,
        time: str,
        columns: _Names,
        step_ms: int,
        state: bytes,
        available_at: str | None = ...,
        copy: bool = ...,
        token: CancelToken | None = ...,
    ) -> Dataset: ...
    @overload
    @staticmethod
    def from_polars(
        frame: _DataFrame,
        *,
        time: str,
        columns: _Names,
        step_ms: int,
        available_at: str | None = ...,
        copy: bool = ...,
        token: CancelToken | None = ...,
        **options: Unpack[_Plan],
    ) -> Dataset: ...
    @overload
    @staticmethod
    def from_polars(
        frame: _DataFrame,
        *,
        time: str,
        columns: _Names,
        step_ms: int,
        state: bytes,
        available_at: str | None = ...,
        copy: bool = ...,
        token: CancelToken | None = ...,
    ) -> Dataset: ...
    @property
    def train(self) -> DatasetPartition: ...
    @property
    def validation(self) -> DatasetPartition: ...
    @property
    def test(self) -> DatasetPartition: ...
    @property
    def features(self) -> list[str]: ...
    @property
    def targets(self) -> list[str]: ...
    @property
    def fit(self) -> _Fit: ...
    def save(self) -> bytes: ...
