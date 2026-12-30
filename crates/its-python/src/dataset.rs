//! 统一绑定 SDK 的监督窗口。快照、来源引用数组和借用它们的索引按逆序析构。
mod arrow;
mod batch;
mod source;

use crate::{CancelToken, buffer, compute, error, text::Text};
use batch::{DatasetBatch, DatasetPartition};
use its_core::{Error, MemoryPermit, RunContext};
use its_data::Snapshot;
use its_dataset::{Column, Dataset, Feature, Partition, Plan, PreparedDataset, Stats};
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict, PyList, PyTuple},
};
use self_cell::self_cell;
use source::Chunks;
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

    fn names<'py, 'a>(
        &self,
        py: Python<'py>,
        names: impl Iterator<Item = &'a str>,
    ) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for name in names {
            self.token.ctx.check().map_err(error)?;
            list.append(name)?;
        }
        self.token.deliver(list)
    }

    fn features(&self) -> impl ExactSizeIterator<Item = &str> {
        self.data()
            .config()
            .features
            .iter()
            .map(|f| f.column.signal.as_str())
    }

    fn targets(&self) -> impl ExactSizeIterator<Item = &str> {
        self.data()
            .config()
            .targets
            .iter()
            .map(|c| c.signal.as_str())
    }
}

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct Settings {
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
    prepared: PreparedDataset,
    token: CancelToken,
    _names: MemoryPermit,
}

// 直接从借用名称构造 SDK 描述符，避免临时的字符串向量。
fn plan_bytes<T>(names: &Bound<'_, PyAny>, field: &'static str) -> PyResult<usize> {
    buffer::names_bytes(names, field, size_of::<T>() + SOURCE.len())
}

fn plan_columns<T>(names: &Bound<'_, PyAny>, make: impl Fn(Column) -> T) -> PyResult<Vec<T>> {
    let mut columns = Vec::with_capacity(names.len()?);
    for name in names.try_iter()? {
        columns.push(make(Column {
            source: SOURCE.into(),
            signal: Text::new(&name?)?.owned(),
        }));
    }
    Ok(columns)
}

fn index<T>(
    ctx: &RunContext,
    items: &[T],
    field: &'static str,
    name: impl Fn(&T) -> &str,
) -> Result<buffer::NameIndex, Error> {
    buffer::NameIndex::new(ctx, items, name, || invalid(field, "列名须非空且不能重复"))
}

impl Action {
    fn prepare(
        self,
        ctx: &RunContext,
        columns: &[String],
        step_ms: i64,
    ) -> Result<PreparedDataset, Error> {
        let projection = index(ctx, columns, "columns", String::as_str)?;
        let prepared = match self {
            Self::Fit(plan, permit) => PreparedDataset::prepare(plan, Some(permit), ctx)?,
            Self::Restore(bytes, _permit) => PreparedDataset::decode(&bytes, ctx)?,
        };
        let plan = prepared.config();
        if plan.step_ms != step_ms {
            return Err(Error::new(
                "invalid_dataset",
                "step_ms",
                "dataset",
                "时间步长与保存状态不符",
            ));
        }
        index(ctx, &plan.features, "features", |f| &f.column.signal)?;
        index(ctx, &plan.targets, "targets", |c| &c.signal)?;
        for column in plan.features.iter().map(|f| &f.column).chain(&plan.targets) {
            ctx.check()?;
            if column.source != SOURCE || !projection.contains(columns, &column.signal) {
                return Err(Error::new(
                    "invalid_dataset",
                    "signal",
                    "dataset",
                    "测点不在读取投影内",
                ));
            }
        }
        Ok(prepared)
    }
}

// PyO3 绑定显式关键字后，余下的 **options 已经不包含 time、token 等原始键。
// 三个工厂共用一次入口检查，取出数据源参数后再按计划字段校验。
struct Source<'py> {
    data: Bound<'py, PyAny>,
    time: Bound<'py, PyAny>,
    available: Option<Bound<'py, PyAny>>,
    plan: Bound<'py, PyDict>,
}

fn take<'py>(options: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    let value = options.get_item(key)?;
    if value.is_some() {
        options.del_item(key)?;
    }
    Ok(value)
}

impl<'py> Source<'py> {
    fn read(
        name: &str,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Self> {
        let bad = || {
            error(invalid(
                "plan",
                "参数名须为内建字符串，且只允许传入一个数据源",
            ))
        };
        let kwargs = kwargs.ok_or_else(bad)?;
        buffer::check_keywords(kwargs, bad)?;
        // 最多十个计划字段和六个数据源字段。只操作自己的参数表。
        if kwargs.len() > 16 {
            return Err(bad());
        }
        let plan = kwargs.copy()?;
        let data = match (args.len(), take(&plan, name)?) {
            (0, Some(data)) => data,
            (1, None) => args.get_item(0)?,
            _ => return Err(bad()),
        };
        let time = take(&plan, "time")?.ok_or_else(|| error(invalid("time", "缺少时间轴")))?;
        let available = take(&plan, "available_at")?.filter(|v| !v.is_none());
        Ok(Self {
            data,
            time,
            available,
            plan,
        })
    }

    fn arrow(self) -> PyResult<PyDataset> {
        let time = Text::new(&self.time)?;
        let available = self.available.as_ref().map(Text::new).transpose()?;
        let request = Request::parse(&self.plan)?;
        let chunks = {
            let bytes = time.len().saturating_add(available.map_or(0, Text::len));
            let _fields = request.token.ctx.reserve(bytes).map_err(error)?;
            let start = Instant::now();
            let time = time.owned();
            let available = available.map(Text::owned);
            request
                .token
                .record_copy("config_names", bytes, start.elapsed());
            arrow::read(
                &self.data,
                &request.columns,
                &time,
                available.as_deref(),
                &request.token,
            )?
        };
        request.build(self.data.py(), chunks)
    }
}

impl Request {
    fn parse(options: &Bound<'_, PyDict>) -> PyResult<Self> {
        let token = match take(options, "token")? {
            Some(value) if !value.is_none() => value.extract::<PyRef<'_, CancelToken>>()?.clone(),
            _ => CancelToken::default(),
        };
        let copy = take(options, "copy")?
            .map(|v| v.extract::<bool>())
            .transpose()?
            .unwrap_or(true);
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
        let (columns, names) = buffer::names(
            &options.get_item("columns")?.ok_or_else(config)?,
            "columns",
            &token,
        )?;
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
            let settings: Settings = options.extract().map_err(|_| config())?;
            let strict = options.get_item("strict")?;
            let standardize = options.get_item("standardize")?;
            if options.len()
                != 8 + usize::from(strict.is_some()) + usize::from(standardize.is_some())
            {
                return Err(config());
            }
            let features = options.get_item("features")?.ok_or_else(config)?;
            let targets = options.get_item("targets")?.ok_or_else(config)?;
            let bytes =
                plan_bytes::<Feature>(&features, "features")?
                    .saturating_add(plan_bytes::<Column>(&targets, "targets")?);
            let plan_permit = token.ctx.reserve(bytes).map_err(error)?;
            let start = Instant::now();
            let features = plan_columns(&features, |column| Feature {
                column,
                transforms: vec![],
            })?;
            let targets = plan_columns(&targets, std::convert::identity)?;
            token.record_copy("config_names", bytes, start.elapsed());
            Action::Fit(
                Plan {
                    features,
                    targets,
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
        let prepared = compute(options.py(), &token, |ctx| {
            action.prepare(ctx, &columns, step_ms)
        })?;
        Ok(Self {
            columns,
            step_ms,
            prepared,
            token,
            _names: names,
        })
    }

    fn build(self, py: Python<'_>, chunks: Chunks) -> PyResult<PyDataset> {
        let Self {
            columns,
            step_ms,
            prepared,
            token,
            _names,
        } = self;
        let (index, permit) = compute(py, &token, |ctx| {
            let snapshot = source::freeze(chunks, &columns, step_ms, &token)?;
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
                prepared.bind(sources)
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
    #[pyo3(signature=(*args, **kwargs), text_signature="(values, *, time, valid, available_at=None, copy=True, token=None, **options)")]
    fn from_numpy<'py>(
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Self> {
        let source = Source::read("values", args, kwargs)?;
        let valid =
            take(&source.plan, "valid")?.ok_or_else(|| error(invalid("valid", "缺少有效掩码")))?;
        let request = Request::parse(&source.plan)?;
        let chunks = Chunks::numpy(
            &source.data,
            &valid,
            &source.time,
            source.available.as_ref(),
            &request.columns,
            &request.token,
        )?;
        request.build(source.data.py(), chunks)
    }

    /// 逐批消费一次 Arrow 流；时间列为 timestamp 或 int64 毫秒，数值空位来自 Arrow 位图。
    #[staticmethod]
    #[pyo3(signature=(*args, **kwargs), text_signature="(table, *, time, available_at=None, copy=True, token=None, **options)")]
    fn from_arrow<'py>(
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Self> {
        Source::read("table", args, kwargs)?.arrow()
    }

    /// Polars DataFrame 直接导出 Arrow 流，不经过 Python 行对象或整表拼接。
    #[staticmethod]
    #[pyo3(signature=(*args, **kwargs), text_signature="(frame, *, time, available_at=None, copy=True, token=None, **options)")]
    fn from_polars<'py>(
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Self> {
        let source = Source::read("frame", args, kwargs)?;
        if !source
            .data
            .is_instance(&args.py().import("polars")?.getattr("DataFrame")?)?
        {
            return Err(error(invalid("frame", "需要 Polars DataFrame")));
        }
        source.arrow()
    }

    #[getter]
    fn features<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        self.store.names(py, self.store.features())
    }

    #[getter]
    fn targets<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        self.store.names(py, self.store.targets())
    }

    /// 按声明列序返回冻结训练统计量，不含验证或测试数据。
    #[getter]
    fn fit<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let token = &self.store.token;
        token.ctx.check().map_err(error)?;
        let fit = self.store.data().fit();
        fn group<'py, 'a>(
            py: Python<'py>,
            names: impl Iterator<Item = &'a str>,
            stats: &[Stats],
            token: &CancelToken,
        ) -> PyResult<Bound<'py, PyDict>> {
            let columns = PyDict::new(py);
            for (name, stat) in names.zip(stats) {
                token.ctx.check().map_err(error)?;
                let values = PyDict::new(py);
                values.set_item("count", stat.count)?;
                values.set_item("mean", stat.mean)?;
                values.set_item("scale", stat.scale)?;
                columns.set_item(name, values)?;
            }
            Ok(columns)
        }
        let result = PyDict::new(py);
        result.set_item(
            "features",
            group(py, self.store.features(), &fit.features, token)?,
        )?;
        result.set_item(
            "targets",
            group(py, self.store.targets(), &fit.targets, token)?,
        )?;
        token.deliver(result)
    }

    /// 保存 SDK 状态。重载时在原入口传 columns、step_ms、state，SDK 核验冻结来源。
    fn save<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let token = &self.store.token;
        let state = compute(py, token, |_| self.store.data().save_for_copy())?;
        token.state_bytes(py, "dataset_state_output", &state)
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
