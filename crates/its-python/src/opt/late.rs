//! 提前退出时销毁求解器、种群和历史。只要外部还持有事件 ID，就能核算最后一批。

use super::{batch::Pending, invalid, reply};
use crate::{CancelToken, context::worker};
use its_opt::{Candidate, EventId, Outcome, Stats};
use pyo3::prelude::*;
use std::sync::{Mutex, Weak};
use std::time::Instant;

pub(super) struct Slot {
    receipt: Mutex<Option<Receipt>>,
    _permit: its_core::MemoryPermit,
}

impl Slot {
    pub fn new(permit: its_core::MemoryPermit) -> Self {
        Self {
            receipt: Mutex::new(None),
            _permit: permit,
        }
    }
}

struct Receipt {
    pending: Pending,
    // 一个候选共享冻结的列、约束和本批 F/G/H 许可，不必保留报告或重新申请取消后的额度。
    template: Candidate,
    stopped: Instant,
}

pub(super) struct Ticket {
    slot: Weak<Slot>,
}

impl Ticket {
    pub fn issue(pending: Pending, template: &Candidate, stopped: Instant) -> Option<Self> {
        let slot = pending.slot.upgrade()?;
        let ticket = Self {
            slot: pending.slot.clone(),
        };
        *slot.receipt.lock().unwrap() = Some(Receipt {
            pending,
            template: template.clone(),
            stopped,
        });
        Some(ticket)
    }

    pub fn id(&self) -> Option<EventId> {
        let slot = self.slot.upgrade()?;
        slot.receipt
            .lock()
            .unwrap()
            .as_ref()
            .map(|r| r.pending.ids[0])
    }

    pub fn submit(
        &self,
        py: Python<'_>,
        value: &Bound<'_, PyAny>,
        token: &CancelToken,
        stats: &mut Stats,
    ) -> PyResult<()> {
        let closed = || invalid("closed", "batch", "没有可提交的批次");
        let slot = self.slot.upgrade().ok_or_else(closed)?;
        // 只在移动核账单时加锁。快照、等待和信号处理期间不能持锁。
        let receipt = slot.receipt.lock().unwrap().take().ok_or_else(closed)?;
        let before = stats.actual_rows;
        let result = receipt.submit(py, value, token, stats);
        if stats.actual_rows == before {
            *slot.receipt.lock().unwrap() = Some(receipt);
        }
        result
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        // 会话先于调用方的 ID 释放时，也不再有可核账的入口。
        if let Some(slot) = self.slot.upgrade() {
            slot.receipt.lock().unwrap().take();
        }
    }
}

impl Receipt {
    fn submit(
        &self,
        py: Python<'_>,
        value: &Bound<'_, PyAny>,
        token: &CancelToken,
        stats: &mut Stats,
    ) -> PyResult<()> {
        let mut replies = reply::snapshot(value, &self.template, &self.pending, token)?;
        let signal = py.check_signals();
        let result = worker(py, token, |_| {
            // Python 接收整批。按发出顺序逐个核对完整身份，不按响应位置记账。
            replies.sort_unstable_by_key(|r| r.id.row);
            if replies.windows(2).any(|pair| pair[0].id == pair[1].id) {
                return Err(its_core::Error::new(
                    "duplicate",
                    "event",
                    "its-opt",
                    "重复回传评价事件",
                ));
            }
            for (r, id) in replies.iter().zip(&self.pending.ids) {
                if r.id != *id {
                    return Err(its_core::Error::new(
                        "unknown",
                        "event",
                        "its-opt",
                        "迟到事件不属于在途批次",
                    ));
                }
                let Outcome::Valid(values) = &r.outcome else {
                    unreachable!()
                };
                self.template.spec().violation(values)?;
            }
            stats.actual_rows += replies.len();
            stats.calls += 1;
            stats.evaluation_time += self.stopped.elapsed();
            Ok(())
        });
        signal?;
        result
    }
}
