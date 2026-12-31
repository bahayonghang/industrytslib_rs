use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use its_core::{Error, RunContext};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::error;

#[derive(Default, Clone, Copy)]
struct CopyCost {
    count: usize,
    bytes: usize,
    elapsed: Duration,
}

/// 可中断的转换只记实际写入量。出错或取消也结算已写前缀，不把预留量当成复制量。
pub(crate) struct CopyProgress<'a> {
    token: &'a CancelToken,
    reason: &'static str,
    start: Instant,
    bytes: usize,
}

impl CopyProgress<'_> {
    pub(crate) fn add(&mut self, bytes: usize) {
        self.bytes += bytes;
    }

    pub(crate) fn push<T>(&mut self, output: &mut Vec<T>, value: T) {
        output.push(value);
        self.add(size_of::<T>());
    }
}

impl Drop for CopyProgress<'_> {
    fn drop(&mut self) {
        if self.bytes != 0 {
            self.token
                .record_copy(self.reason, self.bytes, self.start.elapsed());
        }
    }
}

#[derive(Default)]
struct Counters {
    copies: BTreeMap<&'static str, CopyCost>,
    compute: Duration,
}

// 只有在 Rust 工作线程内发生的布局转换才从该次计算扣除；共享令牌的其它线程不参与。
thread_local! { static COPYING: Cell<Duration> = const { Cell::new(Duration::ZERO) }; }

#[pyclass(frozen, module = "industrytslib_rs")]
#[derive(Clone)]
pub(crate) struct CancelToken {
    pub(crate) ctx: RunContext,
    counters: Arc<Mutex<Counters>>,
    active: Arc<AtomicUsize>,
}

const DEFAULT_BYTES: usize = 256 << 20;

impl Default for CancelToken {
    fn default() -> Self {
        Self::from_context(RunContext::new(DEFAULT_BYTES, None))
    }
}

impl CancelToken {
    fn from_context(ctx: RunContext) -> Self {
        Self {
            ctx,
            counters: Arc::default(),
            active: Arc::default(),
        }
    }

    /// 原生计算结束后构造 Python 结果仍会消耗时间，交付前再检查本次请求。
    pub(crate) fn deliver<T>(&self, value: T) -> PyResult<T> {
        self.ctx.check().map_err(error)?;
        Ok(value)
    }

    pub(crate) fn state_bytes<'py>(
        &self,
        py: Python<'py>,
        reason: &'static str,
        bytes: &[u8],
    ) -> PyResult<Bound<'py, PyBytes>> {
        let start = Instant::now();
        let state = PyBytes::new(py, bytes);
        self.record_copy(reason, bytes.len(), start.elapsed());
        self.deliver(state)
    }

    pub(crate) fn copying(&self, reason: &'static str) -> CopyProgress<'_> {
        CopyProgress {
            token: self,
            reason,
            start: Instant::now(),
            bytes: 0,
        }
    }

    pub(crate) fn record_copy(&self, reason: &'static str, bytes: usize, elapsed: Duration) {
        COPYING.set(COPYING.get() + elapsed);
        let mut counters = self.counters.lock().unwrap();
        let cost = counters.copies.entry(reason).or_default();
        cost.count += 1;
        cost.bytes = cost.bytes.saturating_add(bytes);
        cost.elapsed += elapsed;
    }
}

#[pymethods]
impl CancelToken {
    #[new]
    #[pyo3(signature = (*, memory_bytes=DEFAULT_BYTES, timeout_ms=None, device="cpu"))]
    fn new(memory_bytes: usize, timeout_ms: Option<u64>, device: &str) -> PyResult<Self> {
        if device != "cpu" {
            return Err(error(Error::new(
                "unsupported_device",
                "device",
                "context",
                "此构建仅支持 CPU",
            )));
        }
        let deadline = timeout_ms
            .map(|ms| {
                Instant::now()
                    .checked_add(Duration::from_millis(ms))
                    .ok_or_else(|| {
                        error(Error::new(
                            "invalid_config",
                            "timeout_ms",
                            "context",
                            "截止时间超出范围",
                        ))
                    })
            })
            .transpose()?;
        Ok(Self::from_context(RunContext::new(memory_bytes, deadline)))
    }

    fn cancel(&self) {
        self.ctx.cancel();
    }

    #[getter]
    fn used_bytes(&self) -> usize {
        self.ctx.used_bytes()
    }

    #[getter]
    fn peak_bytes(&self) -> usize {
        self.ctx.peak_bytes()
    }

    #[getter]
    fn active_calls(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }

    #[getter]
    fn compute_ns(&self) -> u128 {
        self.counters.lock().unwrap().compute.as_nanos()
    }

    #[getter]
    fn copies<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        // 先释放计量锁再分配 Python 对象，以免 GC 期间重入同一请求。
        let costs = self.counters.lock().unwrap().copies.clone();
        let result = PyDict::new(py);
        for (reason, cost) in costs {
            let entry = PyDict::new(py);
            entry.set_item("count", cost.count)?;
            entry.set_item("bytes", cost.bytes)?;
            entry.set_item("ns", cost.elapsed.as_nanos())?;
            result.set_item(reason, entry)?;
        }
        Ok(result)
    }
}

/// 等待时释放 GIL，定期回到调用线程检查信号。中断先通知计算，再等待工作区析构。
pub(crate) fn compute<T: Send>(
    py: Python<'_>,
    token: &CancelToken,
    f: impl FnOnce(&RunContext) -> Result<T, Error> + Send,
) -> PyResult<T> {
    token.ctx.check().map_err(error)?;
    py.check_signals()?;
    token.deliver(worker(py, token, f)?)
}

/// 只负责执行、计量和等待期间的信号处理。调用方决定准入和交付检查的位置，
/// 避免在 SDK 核算已返回的评价或项目层取得运行标识之前丢弃数据。
pub(super) fn worker<T: Send>(
    py: Python<'_>,
    token: &CancelToken,
    f: impl FnOnce(&RunContext) -> Result<T, Error> + Send,
) -> PyResult<T> {
    std::thread::scope(|scope| {
        let (done, mut wait) = mpsc::channel::<()>();
        let worker = std::thread::Builder::new()
            .spawn_scoped(scope, move || {
                token.active.fetch_add(1, Ordering::Release);
                let start = Instant::now();
                let result = f(&token.ctx);
                let elapsed = start.elapsed().saturating_sub(COPYING.get());
                token.active.fetch_sub(1, Ordering::Release);
                token.counters.lock().unwrap().compute += elapsed;
                drop(done);
                result
            })
            .map_err(|_| {
                error(Error::new(
                    "resource_exhausted",
                    "worker",
                    "context",
                    "不能启动计算线程",
                ))
            })?;
        let signal = loop {
            let receiver = &mut wait;
            let ready = py.detach(move || receiver.recv_timeout(Duration::from_millis(20)));
            if let Err(interrupted) = py.check_signals() {
                token.ctx.cancel();
                break Some(interrupted);
            }
            if !matches!(ready, Err(mpsc::RecvTimeoutError::Timeout)) {
                break None;
            }
        };
        let result = py
            .detach(move || worker.join())
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        if let Some(signal) = signal {
            return Err(signal);
        }
        result.map_err(error)
    })
}
