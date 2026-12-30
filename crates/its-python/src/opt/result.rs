//! 只读解和计数。初代、重复事件、已完成但未提交的工作均直接取自 SDK 报告。

use super::{batch::EventId, invalid};
use crate::{CancelToken, error};
use its_core::MemoryPermit;
use its_opt::{Gene, Report, Stop};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use std::sync::Arc;

#[pyclass(frozen, get_all, module = "industrytslib_rs.opt")]
pub(super) struct Stats {
    issued: usize,
    committed: usize,
    completed: usize,
    failed: usize,
    discarded: usize,
    unique: usize,
    merged: usize,
    cache_hits: usize,
    actual_rows: usize,
    calls: usize,
    evaluation_ns: u128,
}

impl From<its_opt::Stats> for Stats {
    fn from(s: its_opt::Stats) -> Self {
        Self {
            issued: s.issued,
            committed: s.committed,
            completed: s.completed,
            failed: s.failed,
            discarded: s.discarded,
            unique: s.unique,
            merged: s.merged,
            cache_hits: s.cache_hits,
            actual_rows: s.actual_rows,
            calls: s.calls,
            evaluation_ns: s.evaluation_time.as_nanos(),
        }
    }
}

#[pyclass(frozen, module = "industrytslib_rs.opt")]
pub(super) struct Individual {
    row: its_opt::Individual,
    #[pyo3(get)]
    id: Py<EventId>,
    _permit: MemoryPermit,
}

#[pymethods]
impl Individual {
    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            self.row.candidate.x().iter().map(|&gene| match gene {
                Gene::Real(x) => x.into_pyobject(py).unwrap().into_any(),
                Gene::Integer(x) => x.into_pyobject(py).unwrap().into_any(),
                Gene::Binary(x) => x.into_pyobject(py).unwrap().to_owned().into_any(),
                Gene::Choice(x) => x.into_pyobject(py).unwrap().into_any(),
            }),
        )
    }
    #[getter(F)]
    fn f<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.row.values.f)
    }
    #[getter(G)]
    fn g<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.row.values.g)
    }
    #[getter(H)]
    fn h<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.row.values.h)
    }
    #[getter]
    fn cv(&self) -> f64 {
        self.row.cv
    }
    #[getter]
    fn feasible(&self) -> bool {
        self.row.cv == 0.
    }
    #[getter]
    fn rank(&self) -> Option<usize> {
        self.row.rank
    }
    #[getter]
    fn crowding(&self) -> Option<f64> {
        self.row.crowding
    }
}

#[pyclass(frozen, get_all, module = "industrytslib_rs.opt")]
pub(super) struct SolveResult {
    termination: &'static str,
    budget: usize,
    remaining: usize,
    no_solution: bool,
    stats: Py<Stats>,
    archive: Py<PyTuple>,
    population: Py<PyTuple>,
    infeasible: Py<PyTuple>,
    final_front: Py<PyTuple>,
}

pub(super) fn publish<'py>(
    py: Python<'py>,
    token: &CancelToken,
    report: &Report,
) -> PyResult<Bound<'py, SolveResult>> {
    token.ctx.check().map_err(error)?;
    let termination = match report.stop {
        Some(Stop::Budget) => "budget",
        Some(Stop::Remainder) => "remainder",
        Some(Stop::Termination) => "termination",
        Some(Stop::NoValidRows) => "no_valid_rows",
        Some(_) => return Err(invalid("closed", "session", "中断的求解不能发布结果")),
        None => return Err(invalid("unfinished", "session", "尚未正常停止，请继续 ask")),
    };
    let count = report.population.len() + report.archive.len() + report.infeasible.len();
    let bytes = count.saturating_mul(
        size_of::<Individual>() + size_of::<EventId>() + size_of::<Py<Individual>>(),
    );
    let mut permit = token.ctx.reserve(bytes).map_err(error)?;
    let mut rows = |source: &[its_opt::Individual]| -> PyResult<Bound<'py, PyTuple>> {
        let mut entries = Vec::with_capacity(source.len());
        for row in source {
            token.ctx.check().map_err(error)?;
            let id = Py::new(
                py,
                EventId {
                    raw: row.candidate.id,
                    _slot: None,
                    _permit: Arc::new(permit.split_off(size_of::<EventId>()).map_err(error)?),
                },
            )?;
            entries.push(Bound::new(
                py,
                Individual {
                    row: row.clone(),
                    id,
                    _permit: permit.split_off(size_of::<Individual>()).map_err(error)?,
                },
            )?);
        }
        PyTuple::new(py, entries)
    };
    let population = rows(&report.population)?;
    let mut front = Vec::with_capacity(report.population.len());
    for (i, row) in report.population.iter().enumerate() {
        if row.rank == Some(0) {
            front.push(population.get_item(i)?);
        }
    }
    let result = Bound::new(
        py,
        SolveResult {
            termination,
            budget: report.budget,
            remaining: report.remaining(),
            no_solution: report.no_solution(),
            stats: Py::new(py, Stats::from(report.stats))?,
            archive: rows(&report.archive)?.unbind(),
            population: population.unbind(),
            final_front: PyTuple::new(py, front)?.unbind(),
            infeasible: rows(&report.infeasible)?.unbind(),
        },
    )?;
    token.deliver(result)
}
