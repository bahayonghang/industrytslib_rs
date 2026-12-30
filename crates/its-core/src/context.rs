use crate::Error;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

#[derive(Debug)]
enum Interruption {
    Cancelled,
    Timeout,
}

#[derive(Debug)]
struct Limits {
    deadline: Option<Instant>,
    stop: OnceLock<Interruption>,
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
    /// 此许可单独持有的字节数，不含同一请求的其他分配。
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// 只在原请求中抵扣已持有的空间。其它请求必须独立核算同一缓冲区。
    pub fn bytes_in(&self, ctx: &RunContext) -> usize {
        if Arc::ptr_eq(&self.limits, &ctx.0) {
            self.bytes
        } else {
            0
        }
    }

    fn check_owner(&self, owner: &Arc<Limits>) -> Result<(), Error> {
        if !Arc::ptr_eq(&self.limits, owner) {
            return Err(Error::new(
                "invalid_config",
                "memory_bytes",
                "context",
                "内存许可不属于当前请求",
            ));
        }
        Ok(())
    }

    /// 将同一请求的多笔分配交给单一所有者，不改变在用额度或峰值。
    pub fn merge(&mut self, mut other: Self) -> Result<(), Error> {
        other.check_owner(&self.limits)?;
        // 两张许可均由同一计数器签发，合计不会超过请求上限。
        self.bytes += other.bytes;
        other.bytes = 0;
        Ok(())
    }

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
        if self.bytes != 0 {
            self.limits.used.fetch_sub(self.bytes, Ordering::Relaxed);
        }
    }
}

impl RunContext {
    pub fn new(limit: usize, deadline: Option<Instant>) -> Self {
        Self(Arc::new(Limits {
            deadline,
            stop: OnceLock::new(),
            limit,
            used: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        }))
    }

    pub fn cancel(&self) {
        let _ = self.0.stop.set(Interruption::Cancelled);
    }

    /// 所有调用端共享第一次观察到的停止原因，迟到核账不受后续取消影响。
    pub fn check(&self) -> Result<(), Error> {
        let reason = match self.0.stop.get() {
            Some(reason) => reason,
            None if self.0.deadline.is_some_and(|due| Instant::now() >= due) => {
                self.0.stop.get_or_init(|| Interruption::Timeout)
            }
            None => return Ok(()),
        };
        Err(match reason {
            Interruption::Cancelled => Error::new("cancelled", "run", "context", "任务已取消"),
            Interruption::Timeout => {
                Error::new("deadline_exceeded", "deadline", "context", "任务已超时")
            }
        })
    }

    pub fn reserve(&self, bytes: usize) -> Result<MemoryPermit, Error> {
        self.check()?;
        self.charge(bytes)?;
        Ok(MemoryPermit {
            limits: Arc::clone(&self.0),
            bytes,
        })
    }

    /// 已登记的分配转给下一阶段时只申请差额。失败时随被放弃的输入一起释放。
    pub fn resize(&self, mut permit: MemoryPermit, bytes: usize) -> Result<MemoryPermit, Error> {
        self.check()?;
        permit.check_owner(&self.0)?;
        if bytes > permit.bytes {
            self.charge(bytes - permit.bytes)?;
        } else if bytes < permit.bytes {
            self.0
                .used
                .fetch_sub(permit.bytes - bytes, Ordering::Relaxed);
        }
        permit.bytes = bytes;
        Ok(permit)
    }

    fn charge(&self, bytes: usize) -> Result<(), Error> {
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
        Ok(())
    }

    /// 请求开始时冻结的配额，不随临时缓冲区的释放变化。
    pub fn memory_limit(&self) -> usize {
        self.0.limit
    }

    pub fn used_bytes(&self) -> usize {
        self.0.used.load(Ordering::Relaxed)
    }

    pub fn peak_bytes(&self) -> usize {
        self.0.peak.load(Ordering::Relaxed)
    }
}
