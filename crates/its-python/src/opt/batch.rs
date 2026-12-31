//! 候选脱离 SDK 的行表后独立持有许可；保留一列或切片不应钉住整个会话。

use super::{Session, late::Slot};
use crate::{CancelToken, buffer::view, error};
use its_core::{Error, MemoryPermit, RunContext};
use its_opt::{Domain, Gene, Reply, Stage};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Weak};

#[pyclass(frozen, eq, hash, module = "industrytslib_rs.opt")]
pub(super) struct EventId {
    pub(super) raw: its_opt::EventId,
    pub(super) _slot: Option<Arc<Slot>>,
    pub(super) _permit: MemoryPermit,
}

impl PartialEq for EventId {
    fn eq(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
}
impl Eq for EventId {}
impl Hash for EventId {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.raw.hash(state)
    }
}

#[pymethods]
impl EventId {
    #[getter]
    fn run(&self) -> u64 {
        self.raw.run
    }
    #[getter]
    fn batch(&self) -> usize {
        self.raw.batch
    }
    #[getter]
    fn row(&self) -> usize {
        self.raw.row
    }
    #[getter]
    fn stage(&self) -> &'static str {
        stage_name(self.raw.stage)
    }
}

pub(super) fn stage_name(stage: Stage) -> &'static str {
    match stage {
        Stage::Initial => "initial",
        Stage::Offspring => "offspring",
    }
}

#[pyclass(frozen, get_all, module = "industrytslib_rs.opt")]
pub(super) struct CandidateBatch {
    ids: Py<PyTuple>,
    x: Py<PyAny>,
    dictionaries: Py<PyTuple>,
}

pub(super) struct Pending {
    pub(super) ids: Vec<its_opt::EventId>,
    pub(super) slot: Weak<Slot>,
    // SDK 已为每行的 F/G/H 预留载荷，绑定只保留应答表和失败时的实际发出身份。
    _workspace: MemoryPermit,
}

enum Data {
    Real(Vec<f64>),
    Integer(Vec<i64>),
    Binary(Vec<bool>),
    Choice(Vec<u64>),
}

impl Data {
    fn publish<'py>(
        self,
        py: Python<'py>,
        shape: &[usize],
        permit: MemoryPermit,
    ) -> PyResult<Bound<'py, PyAny>> {
        Ok(match self {
            Self::Real(values) => view(py, values, shape, permit)?.into_any(),
            Self::Integer(values) => view(py, values, shape, permit)?.into_any(),
            Self::Binary(values) => view(py, values, shape, permit)?.into_any(),
            Self::Choice(values) => view(py, values, shape, permit)?.into_any(),
        })
    }
}

struct Prepared {
    columns: Vec<(Data, MemoryPermit)>,
    dense: bool,
    dims: usize,
    id_permit: MemoryPermit,
    slot: Arc<Slot>,
    _temporary: MemoryPermit,
}

fn width(domain: &Domain) -> usize {
    match domain {
        Domain::Real { .. } => size_of::<f64>(),
        Domain::Integer { .. } => size_of::<i64>(),
        Domain::Binary => size_of::<bool>(),
        Domain::Choice(_) => size_of::<u64>(),
    }
}

fn prepare(
    session: &mut Session,
    count: usize,
    token: &CancelToken,
    ctx: &RunContext,
) -> Result<Option<(Prepared, Pending)>, Error> {
    let variables = &session.spec().variables;
    let dense = variables
        .iter()
        .all(|v| matches!(v.domain, Domain::Real { .. }));
    let dims = variables.len();
    let cols = if dense { 1 } else { dims };
    let row_bytes = variables.iter().map(|v| width(&v.domain)).sum::<usize>();
    let scratch = size_of::<its_opt::EventId>() + size_of::<Reply>();
    let metadata = cols.saturating_mul(size_of::<(Data, MemoryPermit)>() + size_of::<Py<PyAny>>());
    let bytes = count
        .saturating_mul(row_bytes + scratch + size_of::<EventId>())
        .saturating_add(metadata)
        .saturating_add(size_of::<Slot>());
    // 预算不足一代时由 SDK 判定停止，不为永远不会发出的候选申请空间。
    let issue = session.report().remaining() >= count && session.report().stop.is_none();
    let mut permit = ctx.reserve(if issue { bytes } else { 0 })?;
    let Some(rows) = session.ask()? else {
        return Ok(None);
    };
    let mut columns = Vec::with_capacity(cols);
    let mut copy = token.copying("opt_candidates");
    if dense {
        let mut matrix = Vec::with_capacity(count * dims);
        for (i, row) in rows.iter().enumerate() {
            if i.is_multiple_of(1024) {
                ctx.check()?;
            }
            for &gene in row.x() {
                let Gene::Real(value) = gene else {
                    unreachable!("SDK 已核对变量域")
                };
                copy.push(&mut matrix, value);
            }
        }
        columns.push((Data::Real(matrix), permit.split_off(count * row_bytes)?));
    } else {
        for (col, variable) in session.spec().variables.iter().enumerate() {
            ctx.check()?;
            macro_rules! column {
                ($kind:ident, $convert:expr) => {{
                    let mut values = Vec::with_capacity(count);
                    for row in &rows {
                        let Gene::$kind(x) = row.x()[col] else {
                            unreachable!("SDK 已核对变量域")
                        };
                        copy.push(&mut values, $convert(x));
                    }
                    Data::$kind(values)
                }};
            }
            let data = match variable.domain {
                Domain::Real { .. } => column!(Real, f64::from),
                Domain::Integer { .. } => column!(Integer, i64::from),
                Domain::Binary => column!(Binary, bool::from),
                Domain::Choice(_) => column!(Choice, |x| x as u64),
            };
            columns.push((data, permit.split_off(count * width(&variable.domain))?));
        }
    }
    drop(copy);
    let slot = Arc::new(Slot::new(permit.split_off(size_of::<Slot>())?));
    let pending = Pending {
        ids: rows.iter().map(|c| c.id).collect(),
        slot: Arc::downgrade(&slot),
        _workspace: permit.split_off(count * scratch)?,
    };
    let prepared = Prepared {
        columns,
        dense,
        dims,
        id_permit: permit.split_off(count * size_of::<EventId>())?,
        slot,
        _temporary: permit,
    };
    Ok(Some((prepared, pending)))
}

pub(super) fn ask<'py>(
    py: Python<'py>,
    token: &CancelToken,
    session: &mut Session,
    count: usize,
    dictionaries: &Py<PyTuple>,
    pending: &mut Option<Pending>,
) -> PyResult<Option<Bound<'py, CandidateBatch>>> {
    let prepared = crate::compute(py, token, |ctx| prepare(session, count, token, ctx))?;
    let Some((mut data, issued)) = prepared else {
        return Ok(None);
    };
    let issued = pending.insert(issued);
    let ids = PyTuple::new(
        py,
        issued.ids.iter().map(|&raw| EventId {
            raw,
            _slot: Some(data.slot.clone()),
            // ID 是独立 Python 对象。仅核账槽共享，释放一个 ID 就归还它自己的份额。
            _permit: data
                .id_permit
                .split_off(size_of::<EventId>())
                .expect("已按发出行数预留事件"),
        }),
    )?;
    let x = if data.dense {
        let (matrix, permit) = data.columns.into_iter().next().unwrap();
        matrix.publish(py, &[count, data.dims], permit)?
    } else {
        let mut columns = Vec::with_capacity(data.dims);
        for (col, permit) in data.columns {
            token.ctx.check().map_err(error)?;
            columns.push(col.publish(py, &[count], permit)?);
        }
        PyTuple::new(py, columns)?.into_any()
    };
    let batch = Bound::new(
        py,
        CandidateBatch {
            ids: ids.unbind(),
            x: x.unbind(),
            dictionaries: dictionaries.clone_ref(py),
        },
    )?;
    token.deliver(Some(batch))
}
