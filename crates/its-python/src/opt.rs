//! 直接回调和外部评价共用 SDK 会话。只有持有解释器的调用线程接触 Python 对象。

mod batch;
mod late;
mod reply;
mod result;
mod spec;

use crate::{CancelToken, buffer::require_copy, context::worker, error};
use batch::{CandidateBatch, Pending};
use its_core::Error;
use its_opt::{AskTell, Nsga2, Stop};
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
    dictionaries: Option<Py<PyTuple>>,
    pending: Option<Pending>,
    late: Option<late::Ticket>,
    closed_stop: Option<Stop>,
    closed_run: Option<u64>,
    closed_stats: its_opt::Stats,
}

impl OptSession {
    fn closed_error(&self) -> PyErr {
        if matches!(self.closed_stop, Some(Stop::Cancelled | Stop::Timeout)) {
            error(self.token.ctx.check().expect_err("已停止请求的原因不可变"))
        } else {
            invalid("closed", "session", "会话已关闭")
        }
    }

    // ask 和 result 都在发出或交付前检查同一个请求。关闭后仍从保留的统计和在途身份补全异常。
    fn current(&self, py: Python<'_>) -> PyResult<&Session> {
        let cause = match &self.inner {
            Some(session) => match self.token.ctx.check() {
                Ok(()) => return Ok(session),
                Err(e) => error(e),
            },
            None => self.closed_error(),
        };
        Err(self.diagnostic(py, cause, self.pending_id())?)
    }

    fn submit(&mut self, py: Python<'_>, scores: &Bound<'_, PyAny>) -> PyResult<()> {
        let Some(session) = &self.inner else {
            let ticket = self
                .late
                .as_ref()
                .ok_or_else(|| invalid("closed", "batch", "没有待提交的批次"))?;
            let before = self.closed_stats.actual_rows;
            let result = ticket.submit(py, scores, &self.token, &mut self.closed_stats);
            if self.closed_stats.actual_rows != before {
                self.late = None;
            }
            result?;
            return Err(self.closed_error());
        };
        let pending = self
            .pending
            .as_ref()
            .ok_or_else(|| invalid("closed", "batch", "没有待提交的批次"))?;
        let candidate = &session.report().events.last().unwrap().candidate;
        let replies = reply::snapshot(scores, candidate, pending, &self.token)?;
        let session = self.inner.as_mut().unwrap();
        let before = session.report().stats.actual_rows;
        // 完整快照必须交给 SDK 校验并核账。即使已经收到中断，也要先通知会话
        // 禁止更新种群，等计量完成后再向调用者重抛原信号。
        let signal = py.check_signals().inspect_err(|_| self.token.ctx.cancel());
        let result = worker(py, &self.token, |ctx| {
            if let Err(e) = session.tell(replies) {
                // 前一次非法回传可能已使 SDK 关闭批次。只有首次合法迟到核账才优先报告停止原因。
                if e.code == "closed" && session.report().stats.actual_rows != before {
                    ctx.check()?;
                }
                return Err(e);
            }
            Ok(())
        });
        if session.report().stats.actual_rows != before {
            self.pending = None;
        }
        signal?;
        result?;
        self.token.deliver(())
    }

    // 提交和失败结算都可能释放在途表，先保留发出时的身份，不能信任回复里的 ID。
    fn pending_id(&self) -> Option<its_opt::EventId> {
        self.pending
            .as_ref()
            .map(|batch| batch.ids[0])
            .or_else(|| self.late.as_ref().and_then(late::Ticket::id))
    }

    fn diagnostic(
        &self,
        py: Python<'_>,
        exception: PyErr,
        event: Option<its_opt::EventId>,
    ) -> PyResult<PyErr> {
        if exception.is_instance_of::<PyKeyboardInterrupt>(py) {
            self.token.ctx.cancel();
            return Ok(exception);
        }
        let value = exception.value(py);
        value.setattr("stats", self.stats())?;
        if let Some(id) = event {
            value.setattr("run_id", id.run)?;
            value.setattr("batch_id", id.batch)?;
            value.setattr("stage", batch::stage_name(id.stage))?;
        } else if let Some(run) = self
            .inner
            .as_ref()
            .and_then(|s| s.report().events.last())
            .map(|last| last.candidate.id.run)
            .or(self.closed_run)
        {
            // 批次失效后只有运行标识仍然有效。
            value.setattr("run_id", run)?;
        }
        Ok(exception)
    }

    // 直接评价已经实际启动了整批。异常或错误响应只能按发出的事件计费，不能
    // 信任回传行数；外部 tell 的非法尝试则仍允许按正确身份重新提交。
    fn fail_callback(
        &mut self,
        py: Python<'_>,
        exception: PyErr,
        event: Option<its_opt::EventId>,
    ) -> PyResult<PyErr> {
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
        self.diagnostic(py, exception, event)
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
            dictionaries: Some(dictionaries),
            pending: None,
            late: None,
            closed_stop: None,
            closed_run: None,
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
        self.current(py)?;
        if let Some(event) = self.pending_id() {
            let reason = invalid("in_flight", "batch", "上一批尚未收齐");
            return Err(self.diagnostic(py, reason, Some(event))?);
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
            self.dictionaries.as_ref().unwrap(),
            &mut self.pending,
        ) {
            Err(e) => Err(self.diagnostic(py, e, self.pending_id())?),
            Ok(batch) => Ok(batch),
        }
    }

    fn tell(&mut self, py: Python<'_>, scores: &Bound<'_, PyAny>) -> PyResult<()> {
        let event = self.pending_id();
        if event.is_none() {
            self.late = None;
        }
        match self.submit(py, scores) {
            Err(e) => Err(self.diagnostic(py, e, event)?),
            Ok(()) => Ok(()),
        }
    }

    fn result<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, SolveResult>> {
        let report = self.current(py)?.report();
        match result::publish(py, &self.token, report) {
            Err(e) => Err(self.diagnostic(py, e, self.pending_id())?),
            Ok(result) => Ok(result),
        }
    }

    fn close(&mut self) {
        if let Some(mut session) = self.inner.take() {
            self.dictionaries = None;
            if session.report().stop.is_none() {
                if self.token.ctx.check().is_ok() {
                    self.token.ctx.cancel();
                }
                // 触发 SDK 的停止检查，结清在途计时，不把未回传行记为已完成。
                let _ = session.ask();
            }
            self.closed_stop = session.report().stop;
            self.closed_run = session
                .report()
                .events
                .last()
                .map(|event| event.candidate.id.run);
            self.closed_stats = session.report().stats;
            if let (Some(pending), Some(stopped)) = (self.pending.take(), session.late_since()) {
                let candidate = &session.report().events.last().unwrap().candidate;
                self.late = late::Ticket::issue(pending, candidate, stopped);
            }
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
            let event = self.pending_id();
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
                    return Err(self.fail_callback(py, exception, event)?);
                }
            };
            if let Err(e) = self.submit(py, &scores) {
                return Err(self.fail_callback(py, e, event)?);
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
