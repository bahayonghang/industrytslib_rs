//! 直接回调和外部评价共用 SDK 会话。只有持有解释器的调用线程接触 Python 对象。

mod batch;
mod reply;
mod result;
mod spec;

use crate::{CancelToken, buffer::require_copy, compute, error};
use batch::{CandidateBatch, Pending};
use its_core::Error;
use its_opt::{AskTell, Nsga2};
use pyo3::{exceptions::PyKeyboardInterrupt, prelude::*, types::PyTuple};
use result::{SolveResult, Stats};

type Session = AskTell<Nsga2>;

fn invalid(code: &'static str, field: &str, reason: &str) -> PyErr {
    error(Error::new(code, field, "its-opt", reason))
}

#[pyclass(name = "_OptSession", module = "industrytslib_rs._native")]
struct OptSession {
    inner: Option<Session>,
    token: CancelToken,
    population: usize,
    dictionaries: Py<PyTuple>,
    pending: Option<Pending>,
    closed_stats: its_opt::Stats,
}

impl OptSession {
    fn current(&self) -> PyResult<&Session> {
        self.inner.as_ref().ok_or_else(|| {
            self.token
                .ctx
                .check()
                .err()
                .map(error)
                .unwrap_or_else(|| invalid("closed", "session", "会话已关闭"))
        })
    }

    fn submit(&mut self, py: Python<'_>, scores: &Bound<'_, PyAny>) -> PyResult<()> {
        let session = self.current()?;
        let pending = self
            .pending
            .as_ref()
            .ok_or_else(|| invalid("closed", "batch", "没有待提交的批次"))?;
        let replies = reply::snapshot(scores, session, pending, &self.token)?;
        let session = self.inner.as_mut().unwrap();
        let before = session.report().stats.actual_rows;
        // 迟到回传不再申请资源，也不能被 compute 的入口检查提前丢弃：SDK 需要按
        // 原始事件去重和核账。正常提交仍由可中断的计算工作线程完成。
        let result = if let Err(stop) = self.token.ctx.check() {
            let late = py.detach(|| session.tell(replies));
            match late {
                Err(e) if matches!(e.code, "duplicate" | "unknown" | "closed") => Err(error(e)),
                _ => Err(error(stop)),
            }
        } else {
            compute(py, &self.token, |_| session.tell(replies))
        };
        if session.report().stats.actual_rows != before {
            self.pending = None;
        }
        result?;
        self.token.deliver(())
    }

    fn diagnostic(&self, py: Python<'_>, exception: PyErr) -> PyResult<PyErr> {
        if exception.is_instance_of::<PyKeyboardInterrupt>(py) {
            self.token.ctx.cancel();
            return Ok(exception);
        }
        let value = exception.value(py);
        value.setattr("stats", self.stats())?;
        if let Some(id) = self
            .inner
            .as_ref()
            .and_then(|s| s.report().events.last())
            .map(|e| e.candidate.id)
        {
            value.setattr("run_id", id.run)?;
            value.setattr("batch_id", id.batch)?;
        }
        Ok(exception)
    }

    // 直接评价已经实际启动了整批。异常或错误响应只能按发出的事件计费，不能
    // 信任回传行数；外部 tell 的非法尝试则仍允许按正确身份重新提交。
    fn fail_callback(&mut self, py: Python<'_>, exception: PyErr) -> PyResult<PyErr> {
        if let (Some(session), Some(pending)) = (&mut self.inner, self.pending.take()) {
            let cause = Error::new(
                "callback_failed",
                "evaluate_batch",
                "its-opt",
                "批量评价失败",
            );
            if let Err(e) = session.fail(&pending.ids, cause)
                && e.code != "callback_failed"
            {
                return Err(error(e));
            }
        }
        self.diagnostic(py, exception)
    }
}

#[pymethods]
impl OptSession {
    #[new]
    fn new(
        variables: spec::Variables<'_>,
        directions: &Bound<'_, PyAny>,
        g: spec::Group<'_>,
        h: spec::Group<'_>,
        settings: &Bound<'_, PyTuple>,
        token: &CancelToken,
        copy: bool,
    ) -> PyResult<Self> {
        require_copy(copy)?;
        let (session, population, dictionaries) =
            spec::start(variables, directions, g, h, settings, token)?;
        token.deliver(Self {
            inner: Some(session),
            token: token.clone(),
            population,
            dictionaries,
            pending: None,
            closed_stats: its_opt::Stats::default(),
        })
    }

    #[getter]
    fn stats(&self) -> Stats {
        self.inner
            .as_ref()
            .map_or(self.closed_stats, |s| s.report().stats)
            .into()
    }

    fn ask<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, CandidateBatch>>> {
        self.current()?;
        if let Err(stop) = self.token.ctx.check() {
            return Err(self.diagnostic(py, error(stop))?);
        }
        if self.pending.is_some() {
            return Err(invalid("in_flight", "batch", "上一批尚未收齐"));
        }
        let session = self.inner.as_mut().unwrap();
        if session.report().stop == Some(its_opt::Stop::Failed) {
            return Err(invalid("closed", "session", "求解失败，不能继续发出候选"));
        }
        match batch::ask(
            py,
            &self.token,
            session,
            self.population,
            &self.dictionaries,
            &mut self.pending,
        ) {
            Err(e) => Err(self.diagnostic(py, e)?),
            Ok(batch) => Ok(batch),
        }
    }

    fn tell(&mut self, py: Python<'_>, scores: &Bound<'_, PyAny>) -> PyResult<()> {
        match self.submit(py, scores) {
            Err(e) => Err(self.diagnostic(py, e)?),
            Ok(()) => Ok(()),
        }
    }

    fn result<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, SolveResult>> {
        match result::publish(py, &self.token, self.current()?.report()) {
            Err(e) => Err(self.diagnostic(py, e)?),
            Ok(result) => Ok(result),
        }
    }

    fn close(&mut self) {
        if let Some(mut session) = self.inner.take() {
            if session.report().stop.is_none() {
                self.token.ctx.cancel();
                // 触发 SDK 的停止检查，结清在途计时，不把未回传行记为已完成。
                let _ = session.ask();
            }
            self.closed_stats = session.report().stats;
            self.pending = None;
        }
    }

    fn solve<'py>(
        &mut self,
        py: Python<'py>,
        callback: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, SolveResult>> {
        if !callback.is_callable() {
            return Err(invalid(
                "invalid_config",
                "evaluate_batch",
                "批量评价必须可调用",
            ));
        }
        while let Some(batch) = self.ask(py)? {
            let scores = match callback.call1((batch,)) {
                Ok(value) => value,
                Err(cause) => {
                    let exception = if cause.is_instance_of::<PyKeyboardInterrupt>(py) {
                        cause
                    } else {
                        let e = invalid(
                            "callback_failed",
                            "evaluate_batch",
                            "Python 批量评价抛出异常",
                        );
                        e.set_cause(py, Some(cause));
                        e
                    };
                    return Err(self.fail_callback(py, exception)?);
                }
            };
            if let Err(e) = self.submit(py, &scores) {
                return Err(self.fail_callback(py, e)?);
            }
        }
        self.result(py)
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<OptSession>()?;
    m.add_class::<CandidateBatch>()?;
    m.add_class::<batch::EventId>()?;
    m.add_class::<Stats>()?;
    m.add_class::<result::Individual>()?;
    m.add_class::<SolveResult>()
}
