//! 列式预处理。输入在持有解释器时快照，数值运算和跨块状态全部交给 Rust。

mod config;
mod frame;
mod state;

use crate::{CancelToken, buffer::NameIndex, compute, error};
use config::{Config, Settings};
use frame::Output;
use its_core::{Error, MemoryPermit, RunContext};
use its_preprocess::{CleanPlan, CleanStep, Cleaned, ColumnState, Mode, Point, Transform};
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict, PyList},
};
use state::{History, Progress};
use std::time::Instant;

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(config::check_preprocess_keywords, m)?)?;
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

    // 时间轴已有独立许可。复制统计只含输入，整批许可还要覆盖结果和执行峰值。
    fn reserve_batch(
        &self,
        rows: usize,
        diff_suffix: usize,
    ) -> Result<(MemoryPermit, usize), Error> {
        let ctx = &self.token.ctx;
        let step = &self.plan.steps()[0];
        let count = self.columns.len();
        let online = self.mode == Mode::Online;
        let headers = count.saturating_mul(size_of::<Vec<Option<f64>>>());
        let mut input = headers;
        let mut work = headers.saturating_add(count.saturating_mul(size_of::<Output>()));
        if online {
            work = work.saturating_add(self.progress.next_bytes(ctx, step, count, rows)?);
        }
        if let CleanStep::Causal(transform) = step {
            let column = rows.saturating_mul(size_of::<Option<f64>>());
            input = input.saturating_add(column.saturating_mul(count));
            // 每列生成的 Point 不小于原观测。最后一列计算时仍持有该列输入，
            // 写差分信息前已释放它；此前各列只保留 Point 和差分名。
            let points = rows.saturating_mul(size_of::<Point>());
            work = work.saturating_add(count.saturating_mul(points));
            if !online {
                let state = transform.requirements(rows)?.1 - size_of::<ColumnState>();
                work = work.saturating_add(state);
            }
            let mut last = 0;
            if diff_suffix != 0 {
                for name in &self.columns {
                    ctx.check()?;
                    work = work.saturating_add(last);
                    // 原名精确复制，生成列名按字符串倍增后的容量预留。
                    let generated = name.len().saturating_add(diff_suffix).saturating_mul(2);
                    last = name.len().saturating_add(generated);
                }
            }
            work = work.saturating_add(column.max(last));
        } else {
            let mut scratch = 0;
            for index in 0..count {
                let len = rows.saturating_add(self.progress.prefix(index).len());
                let (result, temporary) = self.plan.batch_bytes(ctx, len)?;
                // 结果直接接管含历史前缀的输入，不再给同一块分配计费。
                input = input.saturating_add(len.saturating_mul(size_of::<Option<f64>>()));
                work = work.saturating_add(result);
                scratch = scratch.max(temporary);
            }
            work = work.saturating_add(scratch);
        }
        Ok((ctx.reserve(work)?, input))
    }

    fn run(
        &self,
        ctx: &RunContext,
        inputs: Vec<Vec<Option<f64>>>,
        rows: usize,
        mut permit: MemoryPermit,
        clean: impl Fn(Vec<Option<f64>>, &mut MemoryPermit) -> Result<Cleaned, Error>,
    ) -> Result<Computed, Error> {
        let step = &self.plan.steps()[0];
        let count = self.columns.len();
        let online = self.mode == Mode::Online;
        let mut outputs = Vec::with_capacity(count);
        let mut held = outputs.capacity() * size_of::<Output>();
        let mut next = if online {
            Progress {
                rows,
                columns: Vec::with_capacity(count),
            }
        } else {
            Progress::default()
        };
        for (index, input) in inputs.into_iter().enumerate() {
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
                drop(input);
                held += points.capacity() * size_of::<Point>();
                let info = if matches!(transform, Transform::Difference { .. }) {
                    let name = &self.columns[index];
                    let info = state.difference_info(name).expect("差分步骤已校验");
                    held += info.original_column.capacity() + info.differenced_column.capacity();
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
                Output::Clean(clean(input, &mut permit)?, skip)
            };
            outputs.push(output);
        }
        let history = permit.split_off(next.resident_bytes(ctx)?)?;
        Ok(Computed {
            next,
            history,
            outputs,
            _work: permit.split_off(held)?,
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
        let config = Config::read(config, &token)?;
        compute(py, &token, |ctx| {
            Self::build(
                token.clone(),
                config.parse(ctx)?,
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
        let (frame, computed) = self.process(py, data, times)?;
        let result = frame.finish(py, self, &computed.outputs)?;
        // 包括最后一列计算和 Python 对象构造；任何失败都不能消耗本批。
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
