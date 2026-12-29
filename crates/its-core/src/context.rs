use crate::Error;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Debug)]
struct Limits {
    deadline: Option<Instant>,
    cancelled: AtomicBool,
    limit: usize,
    used: AtomicUsize,
    peak: AtomicUsize,
}

/// 各阶段共享同一次执行的停止信号与主机字节预算。
#[derive(Debug, Clone)]
pub struct RunContext(Arc<Limits>);

/// 许可跟随底层分配而非视图；共享缓冲区应与许可一同放入同一 Arc。
#[must_use]
#[derive(Debug)]
pub struct MemoryPermit {
    limits: Arc<Limits>,
    bytes: usize,
}

impl MemoryPermit {
    /// 把工作区中随结果保留的部分转交给结果，不释放再抢占同一份配额。
    pub fn split_off(&mut self, bytes: usize) -> Result<Self, Error> {
        self.bytes = self.bytes.checked_sub(bytes).ok_or_else(|| {
            Error::new(
                "resource_exhausted",
                "memory_bytes",
                "context",
                "结果超过预留空间",
            )
        })?;
        Ok(Self {
            limits: Arc::clone(&self.limits),
            bytes,
        })
    }
}

impl Drop for MemoryPermit {
    fn drop(&mut self) {
        self.limits.used.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

impl RunContext {
    pub fn new(limit: usize, deadline: Option<Instant>) -> Self {
        Self(Arc::new(Limits {
            deadline,
            cancelled: AtomicBool::new(false),
            limit,
            used: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        }))
    }

    pub fn cancel(&self) {
        self.0.cancelled.store(true, Ordering::Release);
    }

    /// 启动下一块及提交结果前都应检查，避免迟到结果进入已发布状态。
    pub fn check(&self) -> Result<(), Error> {
        if self.0.cancelled.load(Ordering::Acquire) {
            return Err(Error::new("cancelled", "run", "context", "任务已取消"));
        }
        if self.0.deadline.is_some_and(|due| Instant::now() >= due) {
            return Err(Error::new(
                "deadline_exceeded",
                "deadline",
                "context",
                "任务已超时",
            ));
        }
        Ok(())
    }

    pub fn reserve(&self, bytes: usize) -> Result<MemoryPermit, Error> {
        self.check()?;
        // 只统计字节，不通过计数器发布缓冲区内容。
        let mut used = self.used_bytes();
        loop {
            if bytes > self.0.limit - used {
                return Err(Error::new(
                    "resource_exhausted",
                    "memory_bytes",
                    "context",
                    "超出主机内存配额",
                ));
            }
            match self.0.used.compare_exchange_weak(
                used,
                used + bytes,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(current) => used = current,
            }
        }
        self.0.peak.fetch_max(used + bytes, Ordering::Relaxed);
        Ok(MemoryPermit {
            limits: Arc::clone(&self.0),
            bytes,
        })
    }

    pub fn used_bytes(&self) -> usize {
        self.0.used.load(Ordering::Relaxed)
    }

    pub fn peak_bytes(&self) -> usize {
        self.0.peak.load(Ordering::Relaxed)
    }
}
