//! 列式预处理。输入在持有解释器时快照，数值运算和跨块状态全部交给 Rust。

mod config;
mod frame;
mod state;

use crate::{CancelToken, buffer::NameIndex, compute, error};
use config::{Config, Settings};
use frame::{Batch, Output};
use its_core::{Error, MemoryPermit, RunContext};
use its_preprocess::{CleanPlan, CleanStep, Mode, Point, Transform};
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict, PyList},
};
use state::{History, Progress};
use std::time::Instant;

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Preprocessor>()
}

fn invalid(field: &'static str, reason: &'static str) -> Error {
    Error::new("invalid_config", field, "its-python.preprocess", reason)
}

#[pyclass(module = "industrytslib_rs._native")]
struct Preprocessor {
    token: CancelToken,
    columns: Vec<String>,
    index: NameIndex,
    mode: Mode,
    plan: CleanPlan,
    progress: Progress,
    _settings: MemoryPermit,
    history: MemoryPermit,
}

struct Computed {
    next: Progress,
    history: MemoryPermit,
    outputs: Vec<Output>,
    _work: MemoryPermit,
}

impl Preprocessor {
    fn build(
        token: CancelToken,
        settings: Settings,
        progress: Progress,
        history: MemoryPermit,
    ) -> Result<Self, Error> {
        let Settings {
            mode,
            columns,
            step,
            permit,
        } = settings;
        let index = NameIndex::new(&token.ctx, &columns, String::as_str, || {
            invalid("columns", "所选列必须非空且不重复")
        })?;
        let plan = CleanPlan::new(mode, vec![step])?;
        Ok(Self {
            token,
            columns,
            index,
            mode,
            plan,
            progress,
            _settings: permit,
            history,
        })
    }

    fn run(&self, ctx: &RunContext, mut batch: Batch) -> Result<Computed, Error> {
        let step = &self.plan.steps()[0];
        let count = self.columns.len();
        let online = self.mode == Mode::Online;
        let rows = self
            .progress
            .rows
            .checked_add(batch.rows)
            .ok_or_else(|| invalid("rows", "累计行数溢出"))?;
        let history = ctx.reserve(if online {
            self.progress.next_bytes(ctx, step, count, batch.rows)?
        } else {
            0
        })?;
        let mut work = count.saturating_mul(size_of::<Output>());
        if let CleanStep::Causal(transform) = step {
            work = work.saturating_add(
                count
                    .saturating_mul(batch.rows)
                    .saturating_mul(size_of::<Point>()),
            );
            if !online {
                work = work.saturating_add(transform.requirements(rows)?.1);
            }
        }
        let mut permit = ctx.reserve(work)?;
        let mut outputs = Vec::with_capacity(count);
        let mut next = if online {
            Progress {
                rows,
                columns: Vec::with_capacity(count),
            }
        } else {
            Progress::default()
        };
        for (index, input) in batch.inputs.into_iter().enumerate() {
            ctx.check()?;
            let output = if let CleanStep::Causal(transform) = step {
                let mut state = self.progress.state(index, transform)?;
                let mut points = Vec::with_capacity(input.len());
                for chunk in input.chunks(1024) {
                    ctx.check()?;
                    for &value in chunk {
                        points.push(state.update(value)?);
                    }
                }
                let info = if matches!(transform, Transform::Difference { .. }) {
                    // SDK 同时持有原名和差分名。先覆盖阶数、季节周期及字符串扩容，
                    // 生成后只随输出保留两个字符串的实际容量。
                    let name = &self.columns[index];
                    let suffix = "_diff__seasonal_".len() + 2 * (usize::MAX.ilog10() as usize + 1);
                    let mut names = ctx.reserve(name.len() + 2 * (name.len() + suffix))?;
                    let info = state.difference_info(name).expect("差分步骤已校验");
                    let bytes =
                        info.original_column.capacity() + info.differenced_column.capacity();
                    permit.merge(names.split_off(bytes)?)?;
                    Some(info)
                } else {
                    None
                };
                if online {
                    next.columns.push(History::Native(Box::new(state)));
                }
                Output::Causal(points, info)
            } else {
                if online {
                    next.columns.push(state::prefix(step, &input));
                }
                let skip = self.progress.prefix(index).len();
                let column = batch
                    .permit
                    .split_off(input.capacity() * size_of::<Option<f64>>())?;
                let times = if matches!(
                    step,
                    CleanStep::Linear {
                        consider_trend: true,
                        ..
                    } | CleanStep::ImputeSpline {
                        consider_trend: true,
                        ..
                    }
                ) {
                    batch.times.as_deref().map(|axis| (axis, &batch.permit))
                } else {
                    None
                };
                Output::Clean(self.plan.run_reserved(ctx, times, input, column)?, skip)
            };
            outputs.push(output);
        }
        let history = ctx.resize(history, next.resident_bytes(ctx)?)?;
        Ok(Computed {
            next,
            history,
            outputs,
            _work: permit,
        })
    }
}

#[pymethods]
impl Preprocessor {
    #[new]
    #[pyo3(signature = (config, token=None))]
    fn new(
        py: Python<'_>,
        config: &Bound<'_, PyDict>,
        token: Option<&CancelToken>,
    ) -> PyResult<Self> {
        let token = token.cloned().unwrap_or_default();
        token.ctx.check().map_err(error)?;
        let encoded = config::encode(config, &token.ctx)?;
        let config = encoded.extract::<&str>()?;
        let _input = token.ctx.reserve(config.len()).map_err(error)?;
        let start = Instant::now();
        let config = config.to_owned();
        token.record_copy("preprocess_config", config.len(), start.elapsed());
        compute(py, &token, |ctx| {
            Self::build(
                token.clone(),
                Config::parse(ctx, &config)?,
                Progress::default(),
                ctx.reserve(0)?,
            )
        })
    }

    #[pyo3(signature = (data, times=None))]
    fn transform<'py>(
        &mut self,
        py: Python<'py>,
        data: &Bound<'py, PyDict>,
        times: Option<&Bound<'py, PyList>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (frame, input) = self.snapshot(py, data, times)?;
        let computed = compute(py, &self.token, |ctx| self.run(ctx, input))?;
        let result = frame.finish(py, self, &computed.outputs)?;
        // 包括最后一列计算、输出重名检查和 Python 对象构造；任何失败都不能消耗本批。
        self.token.ctx.check().map_err(error)?;
        self.progress = computed.next;
        self.history = computed.history;
        Ok(result)
    }

    fn dumps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let (bytes, _permit) = compute(py, &self.token, |ctx| self.save(ctx))?;
        let start = Instant::now();
        let state = PyBytes::new(py, &bytes);
        self.token
            .record_copy("preprocess_state_output", bytes.len(), start.elapsed());
        Ok(state)
    }

    #[staticmethod]
    #[pyo3(signature = (state, token=None))]
    fn loads(
        py: Python<'_>,
        state: &Bound<'_, PyBytes>,
        token: Option<&CancelToken>,
    ) -> PyResult<Self> {
        let token = token.cloned().unwrap_or_default();
        let bytes = state.as_bytes();
        let _input = token.ctx.reserve(bytes.len()).map_err(error)?;
        let start = Instant::now();
        let saved = bytes.to_vec();
        token.record_copy("preprocess_state_input", bytes.len(), start.elapsed());
        compute(py, &token, |ctx| {
            let (settings, progress, history) = Self::restore(ctx, &saved)?;
            Self::build(token.clone(), settings, progress, history)
        })
    }
}
