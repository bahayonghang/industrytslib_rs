use its_core::{Error, MemoryPermit, RunContext};
use std::ops::Range;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Signal {
    pub name: String,
    pub unit: String,
}

impl Signal {
    pub fn new(name: &str, unit: &str) -> Self {
        Self {
            name: name.into(),
            unit: unit.into(),
        }
    }
}

/// 一次读取限定在一个实体的一个连续工况段。所有时间键均为 UTC 毫秒。
pub struct Scan<'a> {
    pub entity: &'a str,
    pub segment: &'a str,
    pub projection: &'a [Signal],
    pub utc_offset_minutes: i32,
    pub samples: Range<i64>,
    pub visible_at: i64,
    pub version: Option<[u8; 32]>,
    /// 单页数据上限。CSV 原始记录（含未投影列）也必须能放入一页。
    pub page_bytes: usize,
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum Reading {
    Missing,
    NonFinite,
    BadQuality,
    Valid(f64),
}

/// 一个版本是一组同时发布的测点。不同发布时间的化验用独立源。
#[derive(Clone, Debug)]
pub struct Observation {
    pub sample_id: u64,
    pub revision_id: u64,
    pub sample_at: i64,
    pub available_at: i64,
    pub revised_at: Option<i64>,
    pub quality: bool,
    pub values: Box<[Option<f64>]>,
    pub source_row: u64,
}

impl Observation {
    pub fn reading(&self, column: usize) -> Reading {
        if !self.quality {
            return Reading::BadQuality;
        }
        match self.values[column] {
            Some(value) if value.is_finite() => Reading::Valid(value),
            Some(_) => Reading::NonFinite,
            None => Reading::Missing,
        }
    }

    pub fn known_at(&self) -> i64 {
        self.revised_at
            .map_or(self.available_at, |r| r.max(self.available_at))
    }

    fn same_payload(&self, other: &Self) -> bool {
        self.quality == other.quality
            && self.available_at == other.available_at
            && self.revised_at == other.revised_at
            && self
                .values
                .iter()
                .zip(&other.values)
                .all(|(a, b)| a.map(f64::to_bits) == b.map(f64::to_bits))
    }
}

#[derive(Debug)]
pub struct Snapshot {
    source: String,
    entity: String,
    segment: String,
    signals: Vec<Signal>,
    utc_offset_minutes: i32,
    samples: Range<i64>,
    visible_at: i64,
    version: [u8; 32],
    rows: Vec<Observation>,
    permit: MemoryPermit,
}

impl Snapshot {
    pub fn source(&self) -> &str {
        &self.source
    }
    pub fn entity(&self) -> &str {
        &self.entity
    }
    pub fn segment(&self) -> &str {
        &self.segment
    }
    pub fn signals(&self) -> &[Signal] {
        &self.signals
    }
    pub fn utc_offset_minutes(&self) -> i32 {
        self.utc_offset_minutes
    }
    pub fn samples(&self) -> Range<i64> {
        self.samples.clone()
    }
    pub fn visible_at(&self) -> i64 {
        self.visible_at
    }
    pub fn version(&self) -> [u8; 32] {
        self.version
    }
    pub fn rows(&self) -> &[Observation] {
        &self.rows
    }

    /// 精确网格不做隐式延用。先按版本选取，再由消费方判断质量。
    pub fn visible(&self, grid: i64, anchor: i64) -> Option<&Observation> {
        if grid > anchor {
            return None;
        }
        let end = self.rows.partition_point(|r| r.sample_at <= grid);
        self.rows[..end]
            .iter()
            .rev()
            .take_while(|r| r.sample_at == grid)
            .find(|r| r.known_at() <= anchor)
    }
}

/// 文件和内存适配器共用同一套冻结、投影校验和冲突规则。
pub struct SnapshotBuilder<'a> {
    snapshot: Snapshot,
    context: &'a RunContext,
}

impl<'a> SnapshotBuilder<'a> {
    /// 一行同时持有观测元数据和所有投影值。
    pub fn row_bytes(width: usize) -> usize {
        size_of::<Observation>().saturating_add(width.saturating_mul(size_of::<Option<f64>>()))
    }

    pub fn new(
        source: &str,
        req: &Scan<'_>,
        version: [u8; 32],
        context: &'a RunContext,
    ) -> Result<Self, Error> {
        Self::new_reserved(source, req, version, context, 0, context.reserve(0)?)
    }

    /// 已知行数的适配器在复制输入前一并计费，建表时按实际投影和行数复核、移交。
    pub fn new_reserved(
        source: &str,
        req: &Scan<'_>,
        version: [u8; 32],
        context: &'a RunContext,
        count: usize,
        permit: MemoryPermit,
    ) -> Result<Self, Error> {
        context.check()?;
        if req.version.is_some_and(|v| v != version) {
            return Err(Error::new(
                "version_changed",
                "version",
                source,
                "数据版本与指定版本不同",
            ));
        }
        if req.entity.is_empty()
            || req.segment.is_empty()
            || req.samples.is_empty()
            || req.projection.is_empty()
            || !(-1439..=1439).contains(&req.utc_offset_minutes)
            || req.projection.iter().enumerate().any(|(i, x)| {
                x.name.is_empty()
                    || x.unit.is_empty()
                    || req.projection[..i].iter().any(|y| x.name == y.name)
            })
        {
            return Err(Error::new(
                "invalid_scan",
                "scan",
                source,
                "实体、段、时间、投影或单位无效",
            ));
        }
        let bytes = source.len()
            + req.entity.len()
            + req.segment.len()
            + req
                .projection
                .iter()
                .map(|s| size_of::<Signal>() + s.name.len() + s.unit.len())
                .sum::<usize>();
        let total =
            bytes.saturating_add(count.saturating_mul(Self::row_bytes(req.projection.len())));
        let permit = context.resize(permit, total)?;
        let mut rows = Vec::new();
        rows.try_reserve_exact(count).map_err(|_| {
            Error::new("resource_exhausted", "memory_bytes", source, "快照内存不足")
        })?;
        Ok(Self {
            snapshot: Snapshot {
                source: source.into(),
                entity: req.entity.into(),
                segment: req.segment.into(),
                signals: req.projection.to_vec(),
                utc_offset_minutes: req.utc_offset_minutes,
                samples: req.samples.clone(),
                visible_at: req.visible_at,
                version,
                rows,
                permit,
            },
            context,
        })
    }

    pub fn push(&mut self, row: Observation) -> Result<(), Error> {
        self.context.check()?;
        if !self.accepts(&row)? {
            return Ok(());
        }
        self.reserve_row()?;
        self.snapshot.rows.push(row);
        Ok(())
    }

    fn accepts(&self, row: &Observation) -> Result<bool, Error> {
        let snap = &self.snapshot;
        if !snap.samples.contains(&row.sample_at) || row.known_at() > snap.visible_at {
            return Ok(false);
        }
        if row.values.len() != snap.signals.len() || row.available_at < row.sample_at {
            return Err(Error::new(
                "invalid_observation",
                "row",
                &snap.source,
                "投影宽度不符或可用时刻早于采样",
            ));
        }
        Ok(true)
    }

    // 驱动必须在复制或解码数值列之前持有整行容量。外部已构造的行仍由 push 接收。
    pub(crate) fn push_with(&mut self, make: impl FnOnce() -> Observation) -> Result<(), Error> {
        self.context.check()?;
        self.reserve_row()?;
        let row = make();
        if self.accepts(&row)? {
            self.snapshot.rows.push(row);
        }
        Ok(())
    }

    fn reserve_row(&mut self) -> Result<(), Error> {
        let snap = &mut self.snapshot;
        if snap.rows.len() == snap.rows.capacity() {
            let additional = snap.rows.len().max(1);
            let bytes = additional
                .checked_mul(Self::row_bytes(snap.signals.len()))
                .ok_or_else(|| {
                    Error::new(
                        "resource_exhausted",
                        "memory_bytes",
                        &snap.source,
                        "快照容量溢出",
                    )
                })?;
            let permit = self.context.reserve(bytes)?;
            snap.rows.try_reserve_exact(additional).map_err(|_| {
                Error::new(
                    "resource_exhausted",
                    "memory_bytes",
                    &snap.source,
                    "快照内存不足",
                )
            })?;
            snap.permit.merge(permit)?;
        }
        Ok(())
    }

    pub fn finish(self) -> Result<Snapshot, Error> {
        self.context.check()?;
        let mut snap = self.snapshot;
        // 单一来源在一个网格上只能对应一个样本。另一个身份不能冒充修订。
        snap.rows
            .sort_unstable_by_key(|r| (r.sample_id, r.sample_at));
        if snap
            .rows
            .windows(2)
            .any(|p| p[0].sample_id == p[1].sample_id && p[0].sample_at != p[1].sample_at)
        {
            return Err(Error::new(
                "sample_conflict",
                "sample_id",
                &snap.source,
                "同一样本对应多个采样时刻",
            ));
        }
        self.context.check()?;
        snap.rows
            .sort_unstable_by_key(|r| (r.sample_at, r.revision_id, r.source_row));
        for pair in snap.rows.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            if a.sample_at != b.sample_at {
                continue;
            }
            // 版本号排序后，首次可知时间必须严格递增；同版重放则必须完全一致。
            let conflict = if a.revision_id == b.revision_id {
                !a.same_payload(b)
            } else {
                b.known_at() <= a.known_at()
            };
            if a.sample_id != b.sample_id || conflict {
                return Err(Error::new(
                    "revision_conflict",
                    "revision_id",
                    &snap.source,
                    "网格身份冲突、同版异值或修订发布时间未递增",
                ));
            }
        }
        snap.rows.dedup_by_key(|r| (r.sample_at, r.revision_id));
        self.context.check()?;
        Ok(snap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_projection_rejects_before_materializing_and_can_be_retried() {
        let signals: Vec<_> = (0..1024)
            .map(|i| Signal::new(&i.to_string(), "kg"))
            .collect();
        let req = Scan {
            entity: "kiln",
            segment: "run",
            projection: &signals,
            utc_offset_minutes: 0,
            samples: 0..1,
            visible_at: 0,
            version: None,
            page_bytes: 65536,
        };
        let ctx = RunContext::new(1 << 20, None);
        let mut builder = SnapshotBuilder::new("lab", &req, [0; 32], &ctx).unwrap();
        let held = ctx.reserve((1 << 20) - ctx.used_bytes() - 1024).unwrap();
        let mut calls = 0;
        let mut decode = || {
            calls += 1;
            Observation {
                sample_id: 1,
                revision_id: 0,
                sample_at: 0,
                available_at: 0,
                revised_at: None,
                quality: true,
                values: vec![Some(42.); signals.len()].into(),
                source_row: 1,
            }
        };
        let err = builder.push_with(&mut decode).unwrap_err();
        assert_eq!(err.code, "resource_exhausted");
        drop(held);
        builder.push_with(decode).unwrap();
        assert_eq!(calls, 1);
        let snap = builder.finish().unwrap();
        assert_eq!(snap.rows()[0].reading(1023), Reading::Valid(42.));
        drop(snap);
        assert_eq!(ctx.used_bytes(), 0);
    }
}
