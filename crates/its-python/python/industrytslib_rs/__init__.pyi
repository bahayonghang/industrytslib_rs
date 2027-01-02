from os import PathLike
from typing import Any, TypedDict

from . import cpu8 as cpu8
from . import cpu9 as cpu9
from . import opt as opt

from .cpu2 import (
    run_attention as run_attention,
    run_ensemble as run_ensemble,
    run_monitoring as run_monitoring,
    run_recurrent as run_recurrent,
    run_regression as run_regression,
    run_trajectory as run_trajectory,
)
from .cpu3 import (
    run_conv as run_conv,
    run_future_cv as run_future_cv,
    run_pg_moead as run_pg_moead,
)
from .cpu4 import (
    run_frequency as run_frequency,
)
from .cpu5 import (
    run_fusion as run_fusion,
)
from .cpu6 import (
    run_mamba as run_mamba,
)
from .cpu7 import (
    run_multiscale_mamba as run_multiscale_mamba,
)
from .cpu8 import (
    run_graph_lf_world as run_graph_lf_world,
)
from .cpu9 import (
    run_future_cv_world as run_future_cv_world,
)
from .dataset import Dataset as Dataset, DatasetBatch as DatasetBatch, DatasetPartition as DatasetPartition
from .dlinear import DLinear as DLinear
from .preprocess import Preprocessor as Preprocessor, preprocess as preprocess
from .ridge import Ridge as Ridge

class IndustryTSError(Exception):
    code: str
    field: str
    origin: str
    reason: str
    run_id: str | int | None
    batch_id: int | None
    stage: str | None
    stats: opt.Stats | None

class ConfigurationError(IndustryTSError): ...
class DataSourceError(IndustryTSError): ...
class DataQualityError(IndustryTSError): ...
class ShapeError(IndustryTSError): ...
class DeviceError(IndustryTSError): ...
class ModelError(IndustryTSError): ...
class NumericalError(IndustryTSError): ...
class OptimizationError(IndustryTSError): ...
class ResourceError(IndustryTSError): ...
class CancelledError(IndustryTSError): ...
class TimeoutError(IndustryTSError): ...

class _CopyCost(TypedDict):
    bytes: int
    ns: int
    count: int

class CancelToken:
    def __init__(self, *, memory_bytes: int = ..., timeout_ms: int | None = ..., device: str = ...) -> None: ...
    def cancel(self) -> None: ...
    @property
    def used_bytes(self) -> int: ...
    @property
    def peak_bytes(self) -> int: ...
    @property
    def active_calls(self) -> int: ...
    @property
    def copies(self) -> dict[str, _CopyCost]: ...
    @property
    def compute_ns(self) -> int: ...

class _Capabilities(TypedDict):
    version: str
    devices: list[str]
    features: list[str]

def capabilities() -> _Capabilities: ...

class _RunResult(TypedDict):
    manifest: dict[str, Any]
    outputs: dict[str, Any]
    search: dict[str, Any] | None

def run(project: str | PathLike[str], *, token: CancelToken | None = ...) -> _RunResult: ...
