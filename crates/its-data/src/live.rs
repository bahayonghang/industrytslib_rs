//! 可补读变更流的推送入口。每个分区独立确认；位点是从 1 开始的批次序号，不是采样时刻。
use crate::{Access, Capability, Observation, Scan, Signal, Snapshot, SnapshotBuilder, Source};
use its_core::{Error, MemoryPermit, RunContext};
use sha2::{Digest, Sha256};
use std::{collections::VecDeque, fs::File, path::Path};

mod checkpoint;

pub struct LiveSource<'a> {
    id: &'a str,
    version: [u8; 32],
}

impl Source for LiveSource<'_> {
    fn id(&self) -> &str {
        self.id
    }

    fn access(&self) -> Access {
        Access {
            read: false,
            subscribe: true,
            write: false,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Subscribe<'a> {
    /// 分区名也是窗口绑定的列组名。
    pub partition: &'a str,
    pub entity: &'a str,
    pub segment: &'a str,
    pub projection: &'a [Signal],
    pub start_ms: i64,
    /// 覆盖历史与预热的时长，另保留允许乱序的时长。
    pub retention_ms: i64,
    pub lateness_ms: i64,
    pub max_requests: usize,
    pub max_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Position {
    pub offset: u64,
    /// 该分区已完整交付的可用时刻（含端点），不是最新采样时刻。
    pub watermark: i64,
}

struct Pending {
    position: Position,
    rows: Box<[Observation]>,
    bytes: usize,
    _permit: MemoryPermit,
}

pub struct Subscription<'a> {
    request: Subscribe<'a>,
    identity: [u8; 32],
    path: &'a Path,
    ctx: &'a RunContext,
    pending: VecDeque<Pending>,
    queued: usize,
    confirmed: Option<Position>,
    retained: Option<Snapshot>,
    cursor: Option<(File, MemoryPermit)>,
}

impl<'s> LiveSource<'s> {
    pub fn new(id: &'s str, version: [u8; 32]) -> Self {
        Self { id, version }
    }

    /// 驱动从 `committed()` 的下一批开始推送；首次订阅须从段首开始。
    pub fn subscribe<'a>(
        &self,
        request: Subscribe<'a>,
        path: &'a Path,
        ctx: &'a RunContext,
    ) -> Result<Subscription<'a>, Error> {
        self.require(Capability::Subscribe, ctx)?;
        // 位点可原子替换，锁却必须始终指向同一个文件，不能让另一分区把它当位点。
        if path
            .extension()
            .is_some_and(|ext| ext.as_encoded_bytes().eq_ignore_ascii_case(b"lock"))
        {
            return Err(Error::new(
                "invalid_checkpoint",
                "checkpoint",
                self.id,
                "位点文件不能使用保留的 .lock 后缀",
            ));
        }
        if self.id.is_empty()
            || request.partition.is_empty()
            || request.start_ms == i64::MAX
            || request.retention_ms < 0
            || request.lateness_ms < 0
            || request.max_requests == 0
            || request.max_bytes == 0
        {
            return Err(Error::new(
                "invalid_subscription",
                "request",
                self.id,
                "订阅参数无效",
            ));
        }
        let mut hash = Sha256::new();
        hash.update(b"its-live-1");
        hash.update(self.version);
        for name in [self.id, request.partition, request.entity, request.segment]
            .into_iter()
            .chain(
                request
                    .projection
                    .iter()
                    .flat_map(|s| [s.name.as_str(), s.unit.as_str()]),
            )
        {
            hash.update((name.len() as u64).to_le_bytes());
            hash.update(name.as_bytes());
        }
        for n in [request.start_ms, request.retention_ms, request.lateness_ms] {
            hash.update(n.to_le_bytes());
        }
        let queue = ctx.reserve(request.max_requests.saturating_mul(size_of::<Pending>()))?;
        let mut pending = VecDeque::new();
        pending
            .try_reserve_exact(request.max_requests)
            .map_err(|_| {
                Error::new(
                    "resource_exhausted",
                    "max_requests",
                    request.partition,
                    "请求队列过大",
                )
            })?;
        let mut stream = Subscription {
            request,
            identity: hash.finalize().into(),
            path,
            ctx,
            pending,
            queued: 0,
            confirmed: None,
            retained: None,
            cursor: None,
        };
        let lock = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path.with_added_extension("lock"))
            .map_err(|e| stream.io(e))?;
        lock.try_lock().map_err(|error| match error {
            std::fs::TryLockError::WouldBlock => {
                stream.error("cursor_busy", "checkpoint", "分区已有活动订阅")
            }
            std::fs::TryLockError::Error(e) => stream.io(e),
        })?;
        stream.cursor = Some((lock, queue));
        if let Some((pos, snap)) = stream.restore()? {
            stream.confirmed = Some(pos);
            stream.retained = Some(snap);
        }
        Ok(stream)
    }
}

impl Subscription<'_> {
    fn error(&self, code: &'static str, field: &str, reason: &str) -> Error {
        Error::new(code, field, self.request.partition, reason)
    }

    pub fn start_ms(&self) -> i64 {
        self.request.start_ms
    }

    pub fn committed(&self) -> Option<Position> {
        self.confirmed
    }

    /// 断流后只保留最后确认的位点，必须重新订阅才能继续投递。
    pub fn disconnect(&mut self) {
        self.pending = VecDeque::new();
        self.queued = 0;
        self.retained = None;
        self.cursor = None;
    }

    fn check(&self) -> Result<(), Error> {
        self.ctx.check()?;
        if self.cursor.is_none() {
            return Err(self.error("disconnected", "partition", "分区断流，须从确认位点恢复"));
        }
        Ok(())
    }

    fn floor(&self, watermark: i64) -> i64 {
        watermark
            .saturating_sub(self.request.retention_ms)
            .saturating_sub(self.request.lateness_ms)
            .max(self.request.start_ms)
    }

    fn builder(&self, pos: Position) -> Result<SnapshotBuilder<'_>, Error> {
        let mut version = Sha256::new();
        version.update(self.identity);
        version.update(pos.offset.to_le_bytes());
        version.update(pos.watermark.to_le_bytes());
        SnapshotBuilder::new(
            self.request.partition,
            &Scan {
                entity: self.request.entity,
                segment: self.request.segment,
                projection: self.request.projection,
                utc_offset_minutes: 0,
                samples: self.floor(pos.watermark)..pos.watermark + 1,
                visible_at: pos.watermark,
                version: None,
                page_bytes: self.request.max_bytes,
            },
            version.finalize().into(),
            self.ctx,
        )
    }

    /// 只接收完整批次。空批次是显式水位事件；拒绝时所有权仍归驱动，不确认位点。
    pub fn stage(
        &mut self,
        offset: u64,
        watermark: i64,
        rows: &[Observation],
    ) -> Result<(), Error> {
        self.enqueue(offset, watermark, rows).inspect_err(|e| {
            if !matches!(e.code, "backpressure" | "resource_exhausted") {
                self.disconnect();
            }
        })
    }

    fn enqueue(&mut self, offset: u64, watermark: i64, rows: &[Observation]) -> Result<(), Error> {
        self.check()?;
        let prev = self.pending.back().map(|b| b.position).or(self.confirmed);
        if prev.map_or(0, |p| p.offset).checked_add(1) != Some(offset)
            || watermark < prev.map_or(self.request.start_ms, |p| p.watermark)
            || watermark == i64::MAX
        {
            return Err(self.error("stream_gap", "position", "变更位点不连续或水位倒退"));
        }
        let floor = self.floor(watermark);
        let mut bytes = size_of_val(rows);
        for row in rows {
            if row.values.len() != self.request.projection.len() {
                return Err(self.error("invalid_observation", "row", "投影宽度不符"));
            }
            if row.sample_at < floor {
                return Err(self.error(
                    "history_expired",
                    "sample_at",
                    "变更超出保留范围，须从可验证历史重建",
                ));
            }
            if row.sample_at > watermark || row.known_at() > watermark {
                return Err(self.error(
                    "invalid_observation",
                    "watermark",
                    "批次包含水位以后的观测",
                ));
            }
            bytes = bytes.saturating_add(size_of_val(row.values.as_ref()));
        }
        if bytes > self.request.max_bytes {
            return Err(self.error("resource_exhausted", "max_bytes", "单批超过订阅字节上限"));
        }
        if self.pending.len() == self.request.max_requests
            || bytes > self.request.max_bytes - self.queued
        {
            return Err(self.error("backpressure", "pending", "须先确认在途批次"));
        }
        let permit = self.ctx.reserve(bytes)?;
        self.pending.push_back(Pending {
            position: Position { offset, watermark },
            rows: rows.into(),
            bytes,
            _permit: permit,
        });
        self.queued += bytes;
        Ok(())
    }

    /// 只确认队首。验证、写盘或原子发布失败均不跨过该批次。
    pub fn commit(&mut self) -> Result<Position, Error> {
        self.commit_front().inspect_err(|e| {
            if !matches!(e.code, "not_ready" | "resource_exhausted") {
                self.disconnect();
            }
        })
    }

    fn commit_front(&mut self) -> Result<Position, Error> {
        self.check()?;
        let batch = self
            .pending
            .front()
            .ok_or_else(|| self.error("not_ready", "pending", "没有待确认批次"))?;
        let pos = batch.position;
        let mut builder = self.builder(pos)?;
        if let Some(snap) = &self.retained {
            let floor = self.floor(pos.watermark);
            let start = snap.rows().partition_point(|row| row.sample_at < floor);
            for row in &snap.rows()[start..] {
                builder.push_with(|| row.clone())?;
            }
        }
        for row in &batch.rows {
            builder.push_with(|| row.clone())?;
        }
        let next = builder.finish()?;
        if let Some(previous) = &self.retained {
            // 水位以内只接受重投，不能把刚收到的化验倒签到过去。异值由快照构建器判冲突。
            for row in &batch.rows {
                if row.known_at() <= previous.visible_at()
                    && previous
                        .visible(row.sample_at, row.known_at())
                        .is_none_or(|old| old.revision_id != row.revision_id)
                {
                    return Err(self.error(
                        "watermark_conflict",
                        "available_at",
                        "新版本可用时刻不得早于或等于已确认水位",
                    ));
                }
            }
        }
        self.persist(pos, &next)?;
        self.confirmed = Some(pos);
        self.retained = Some(next);
        self.queued -= self.pending.pop_front().unwrap().bytes;
        Ok(pos)
    }

    /// 只借用已确认版本；调用方须按决策时刻读取可见修订。
    pub fn snapshot(&mut self, anchor: i64) -> Result<&Snapshot, Error> {
        self.check().inspect_err(|_| self.disconnect())?;
        match &self.retained {
            Some(snap) if anchor < snap.samples().start => {
                Err(self.error("history_expired", "anchor", "决策时刻早于保留范围"))
            }
            Some(snap) if snap.visible_at() >= anchor => Ok(snap),
            _ => Err(self.error("not_ready", "watermark", "分区水位尚未到达决策时刻")),
        }
    }
}
