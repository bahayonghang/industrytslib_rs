"""批量评价与独立 NSGA-II。求解、候选身份、约束判定和提交均由 its-opt 管理。"""

from dataclasses import dataclass
from typing import NamedTuple

from . import _native
from ._native import CandidateBatch, EventId, Individual, SolveResult, Stats

__all__ = [
    'Real', 'Integer', 'Binary', 'Choice', 'ProblemSpec', 'Problem', 'EventId',
    'CandidateBatch', 'EvaluationBatch', 'NSGA2', 'AskTell', 'SolveResult', 'Stats',
    'Individual',
]


class Real(NamedTuple):
    lower: float
    upper: float


class Integer(NamedTuple):
    lower: int
    upper: int
    step: int = 1


class Binary(NamedTuple):
    pass


class Choice(NamedTuple):
    """候选列为从零开始的字典下标，字典顺序与 values 一致。"""

    values: tuple[str, ...] | list[str]


@dataclass(frozen=True, slots=True)
class ProblemSpec:
    """容差和尺度可以是整组共用的标量或逐列给出的列表、元组。"""

    variables: list | tuple
    directions: list | tuple
    n_ineq: int = 0
    n_eq: int = 0
    ineq_tolerance: float | list | tuple = 0.
    eq_tolerance: float | list | tuple = 0.
    ineq_scale: float | list | tuple = 1.
    eq_scale: float | list | tuple = 1.


class EvaluationBatch(NamedTuple):
    """每行由发出时的事件 ID 标识。只有零列的 G、H 可省略。"""

    ids: tuple | list
    F: object
    G: object = None
    H: object = None


@dataclass(frozen=True, slots=True)
class Problem:
    spec: ProblemSpec
    evaluate_batch: object


class AskTell:
    """一次会话只允许一批在途，整批校验通过才更新种群。"""

    __slots__ = ('_handle', '_token')

    def __init__(self, handle, token):
        self._handle = handle
        self._token = token

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._handle.close()

    def ask(self):
        return self._handle.ask()

    def tell(self, scores):
        self._handle.tell(scores)

    def result(self):
        return self._handle.result()

    @property
    def stats(self):
        return self._handle.stats

    def cancel(self):
        # 不借用正在执行 ask/tell 的会话，允许另一线程立即发出停止信号。
        self._token.cancel()


@dataclass(frozen=True, slots=True)
class NSGA2:
    population_size: int = 100
    eliminate_duplicates: bool = True

    def _open(self, spec, budget, seed, token, copy):
        return _native._OptSession(
            ((Real, Integer, Binary, Choice), spec.variables), spec.directions,
            (spec.n_ineq, spec.ineq_tolerance, spec.ineq_scale),
            (spec.n_eq, spec.eq_tolerance, spec.eq_scale),
            (self.population_size, self.eliminate_duplicates, budget, seed), token, copy,
        )

    def start(self, spec, *, budget, seed, token=None, copy=True):
        """创建外部整批评价会话；提前退出 with 会取消未完成的请求。"""
        if token is None:
            token = _native.CancelToken()
        return AskTell(self._open(spec, budget, seed, token, copy), token)

    def solve(self, problem, *, budget, seed, token=None, copy=True):
        """在调用线程逐批执行 evaluate_batch，Rust 提议和生存选择期间释放 GIL。"""
        if token is None:
            token = _native.CancelToken()
        return self._open(problem.spec, budget, seed, token, copy).solve(problem.evaluate_batch)
