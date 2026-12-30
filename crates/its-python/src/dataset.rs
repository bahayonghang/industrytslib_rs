//! 统一绑定 SDK 的监督窗口。快照、来源引用数组和借用它们的索引按逆序析构。
mod arrow;
mod batch;
mod source;

use crate::{CancelToken, compute, error};
use arrow::Chunks;
use batch::{DatasetBatch, DatasetPartition};
use its_core::{Error, MemoryPermit};
use its_data::Snapshot;
use its_dataset::{Column, Dataset, Feature, Partition, Plan, Stats};
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict},
};
use self_cell::self_cell;
use std::{sync::Arc, time::Instant};

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDataset>()?;
    m.add_class::<DatasetPartition>()?;
    m.add_class::<DatasetBatch>()
}

const SOURCE: &str = "memory";

fn invalid(field: &'static str, reason: &'static str) -> Error {
    Error::new("invalid_config", field, "its-python.dataset", reason)
}

type Sources<'a> = [&'a Snapshot; 1];
self_cell!(
    struct Frozen {
        owner: Snapshot,
        #[covariant]
        dependent: Sources,
    }
);
self_cell!(
    struct Indexed {
        owner: Frozen,
        #[covariant]
        dependent: Dataset,
    }
);

struct Store {
    index: Indexed,
    token: CancelToken,
    _permit: MemoryPermit,
}

impl Store {
    fn data(&self) -> &Dataset<'_> {
        self.index.borrow_dependent()
    }
}

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct Settings {
    features: Vec<String>,
    targets: Vec<String>,
    history: usize,
    horizon: usize,
    train_end: i64,
    validation_end: i64,
}

enum Action {
    Fit(Plan, MemoryPermit),
    Restore(Vec<u8>, MemoryPermit),
}

struct Request {
    columns: Vec<String>,
    step_ms: i64,
    action: Action,
    token: CancelToken,
    _names: MemoryPermit,
}

// 先借用列名计量，再让 PyO3 构造自有字符串。配置转换期间还会同时存在 SDK 列描述符。
fn names_bytes(options: &Bound<'_, PyDict>, field: &'static str, extra: usize) -> PyResult<usize> {
    let bad = || error(invalid(field, "须给出列名序列"));
    let names = options.get_item(field)?.ok_or_else(bad)?;
    if !names.is_instance_of::<pyo3::types::PyList>()
        && !names.is_instance_of::<pyo3::types::PyTuple>()
    {
        return Err(bad());
    }
    let mut total = 0usize;
    for name in names.try_iter()? {
        let value = name?;
        let text = value.extract::<&str>().map_err(|_| bad())?;
        total = total.saturating_add(size_of::<String>() + text.len() + extra);
    }
    Ok(total)
}

fn check_names(names: &[String], field: &'static str) -> PyResult<()> {
    if names.is_empty()
        || names
            .iter()
            .enumerate()
            .any(|(i, n)| n.is_empty() || names[..i].contains(n))
    {
        return Err(error(invalid(field, "列名须非空且不能重复")));
    }
    Ok(())
}

impl Request {
    fn parse(
        options: Option<&Bound<'_, PyDict>>,
        copy: bool,
        token: Option<&CancelToken>,
    ) -> PyResult<Self> {
        let token = token.cloned().unwrap_or_default();
        token.ctx.check().map_err(error)?;
        if !copy {
            return Err(error(invalid("copy", "构建数据集必须取得独占快照")));
        }
        let config = || {
            error(invalid(
                "plan",
                "须声明列、步长、输入输出及分区边界；重载时只传列、步长和状态",
            ))
        };
        let options = options.ok_or_else(config)?;
        let names = token
            .ctx
            .reserve(names_bytes(options, "columns", 0)?)
            .map_err(error)?;
        let columns = options
            .get_item("columns")?
            .ok_or_else(config)?
            .extract::<Vec<String>>()
            .map_err(|_| config())?;
        check_names(&columns, "columns")?;
        let step_ms = options
            .get_item("step_ms")?
            .ok_or_else(config)?
            .extract::<i64>()
            .map_err(|_| config())?;
        if step_ms <= 0 {
            return Err(error(invalid("step_ms", "时间步长须为正")));
        }
        let action = if let Some(state) = options.get_item("state")? {
            if options.len() != 3 {
                return Err(config());
            }
            let bytes = state.cast::<PyBytes>().map_err(|_| config())?.as_bytes();
            let permit = token.ctx.reserve(bytes.len()).map_err(error)?;
            let start = Instant::now();
            let saved = bytes.to_vec();
            token.record_copy("dataset_state_input", bytes.len(), start.elapsed());
            Action::Restore(saved, permit)
        } else {
            let bytes = names_bytes(options, "features", size_of::<Feature>() + SOURCE.len())?
                .saturating_add(names_bytes(
                    options,
                    "targets",
                    size_of::<Column>() + SOURCE.len(),
                )?);
            let plan_permit = token.ctx.reserve(bytes).map_err(error)?;
            let settings: Settings = options.extract().map_err(|_| config())?;
            let strict = options.get_item("strict")?;
            let standardize = options.get_item("standardize")?;
            if options.len()
                != 8 + usize::from(strict.is_some()) + usize::from(standardize.is_some())
            {
                return Err(config());
            }
            check_names(&settings.features, "features")?;
            check_names(&settings.targets, "targets")?;
            let column = |signal| Column {
                source: SOURCE.into(),
                signal,
            };
            Action::Fit(
                Plan {
                    features: settings
                        .features
                        .into_iter()
                        .map(|name| Feature {
                            column: column(name),
                            transforms: vec![],
                        })
                        .collect(),
                    targets: settings.targets.into_iter().map(column).collect(),
                    history: settings.history,
                    horizon: settings.horizon,
                    train_end: settings.train_end,
                    validation_end: settings.validation_end,
                    step_ms,
                    strict: strict
                        .map(|v| v.extract())
                        .transpose()
                        .map_err(|_| config())?
                        .unwrap_or(false),
                    standardize: standardize
                        .map(|v| v.extract())
                        .transpose()
                        .map_err(|_| config())?
                        .unwrap_or(false),
                },
                plan_permit,
            )
        };
        Ok(Self {
            columns,
            step_ms,
            action,
            token,
            _names: names,
        })
    }

    fn build(self, py: Python<'_>, chunks: Chunks) -> PyResult<PyDataset> {
        let Self {
            columns,
            step_ms,
            action,
            token,
            _names,
        } = self;
        let (index, permit) = compute(py, &token, |ctx| {
            let snapshot = source::freeze(&chunks.items, &columns, step_ms, &token)?;
            drop(chunks);
            drop(columns);
            drop(_names);
            // 两个独立的借用层使 SDK 可以复用窗口索引，不在每批重复拟合或反序列化。
            let permit = ctx.reserve(
                size_of::<Snapshot>()
                    + size_of::<Sources>()
                    + size_of::<Dataset>()
                    + size_of::<Store>(),
            )?;
            let frozen = Frozen::new(snapshot, |snapshot| [snapshot]);
            let index = Indexed::try_new(frozen, |frozen| {
                let sources = frozen.borrow_dependent();
                match action {
                    Action::Fit(plan, permit) => {
                        // SDK 入口按最终容量重新登记，同一份列配置不重复计费。
                        drop(permit);
                        Dataset::plan(sources, plan, ctx)
                    }
                    Action::Restore(bytes, _permit) => Dataset::restore(sources, &bytes, ctx),
                }
            })?;
            Ok((index, permit))
        })?;
        Ok(PyDataset {
            store: Arc::new(Store {
                index,
                token,
                _permit: permit,
            }),
        })
    }
}

/// 单段监督数据集。时间与右开分区边界都按 UTC 毫秒解释。
#[pyclass(frozen, name = "Dataset", module = "industrytslib_rs.dataset")]
struct PyDataset {
    store: Arc<Store>,
}

#[pymethods]
impl PyDataset {
    /// 输入 float64[行, 列]、bool 同形掩码、int64 毫秒时间。缺省可用时刻等于采样时刻。
    #[staticmethod]
    #[pyo3(signature=(values, *, time, valid, available_at=None, copy=true, token=None, **options))]
    fn from_numpy(
        values: &Bound<'_, PyAny>,
        time: &Bound<'_, PyAny>,
        valid: &Bound<'_, PyAny>,
        available_at: Option<&Bound<'_, PyAny>>,
        copy: bool,
        token: Option<&CancelToken>,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let request = Request::parse(options, copy, token)?;
        let chunk = source::Chunk::numpy(
            values,
            valid,
            time,
            available_at,
            request.columns.len(),
            &request.token,
        )?;
        let mut chunks = Chunks::default();
        chunks.push(chunk, &request.token)?;
        request.build(values.py(), chunks)
    }

    /// 逐批消费一次 Arrow 流；时间列为 timestamp 或 int64 毫秒，数值空位来自 Arrow 位图。
    #[staticmethod]
    #[pyo3(signature=(table, *, time, available_at=None, copy=true, token=None, **options))]
    fn from_arrow(
        table: &Bound<'_, PyAny>,
        time: &str,
        available_at: Option<&str>,
        copy: bool,
        token: Option<&CancelToken>,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let request = Request::parse(options, copy, token)?;
        let chunks = arrow::read(table, &request.columns, time, available_at, &request.token)?;
        request.build(table.py(), chunks)
    }

    /// Polars DataFrame 直接导出 Arrow 流，不经过 Python 行对象或整表拼接。
    #[staticmethod]
    #[pyo3(signature=(frame, *, time, available_at=None, copy=true, token=None, **options))]
    fn from_polars(
        frame: &Bound<'_, PyAny>,
        time: &str,
        available_at: Option<&str>,
        copy: bool,
        token: Option<&CancelToken>,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if !frame.is_instance(&frame.py().import("polars")?.getattr("DataFrame")?)? {
            return Err(error(invalid("frame", "需要 Polars DataFrame")));
        }
        Self::from_arrow(frame, time, available_at, copy, token, options)
    }

    #[getter]
    fn features(&self) -> Vec<&str> {
        self.store
            .data()
            .config()
            .features
            .iter()
            .map(|f| f.column.signal.as_str())
            .collect()
    }

    #[getter]
    fn targets(&self) -> Vec<&str> {
        self.store
            .data()
            .config()
            .targets
            .iter()
            .map(|c| c.signal.as_str())
            .collect()
    }

    /// 按声明列序返回冻结训练统计量，不含验证或测试数据。
    #[getter]
    fn fit<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let fit = self.store.data().fit();
        let group = |names: Vec<&str>, stats: &[Stats]| -> PyResult<_> {
            let columns = PyDict::new(py);
            for (name, stat) in names.into_iter().zip(stats) {
                let values = PyDict::new(py);
                values.set_item("count", stat.count)?;
                values.set_item("mean", stat.mean)?;
                values.set_item("scale", stat.scale)?;
                columns.set_item(name, values)?;
            }
            Ok(columns)
        };
        let result = PyDict::new(py);
        result.set_item("features", group(self.features(), &fit.features)?)?;
        result.set_item("targets", group(self.targets(), &fit.targets)?)?;
        Ok(result)
    }

    /// 保存 SDK 状态。重载时在原入口传 columns、step_ms、state，SDK 核验冻结来源。
    fn save<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let token = &self.store.token;
        let state = compute(py, token, |_| self.store.data().save())?;
        let _scratch = token.ctx.reserve(state.len()).map_err(error)?;
        let start = Instant::now();
        let bytes = PyBytes::new(py, &state);
        token.record_copy("dataset_state_output", state.len(), start.elapsed());
        Ok(bytes)
    }

    #[getter]
    fn train(&self) -> DatasetPartition {
        DatasetPartition::new(&self.store, Partition::Train)
    }
    #[getter]
    fn validation(&self) -> DatasetPartition {
        DatasetPartition::new(&self.store, Partition::Validation)
    }
    #[getter]
    fn test(&self) -> DatasetPartition {
        DatasetPartition::new(&self.store, Partition::Test)
    }
}
