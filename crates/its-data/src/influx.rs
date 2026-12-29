//! InfluxDB 历史导出先按区间内的不同修订核对清单，再按可见时刻冻结。
use super::{Observation, Scan, Snapshot, SnapshotBuilder};
use chrono::{DateTime, NaiveDateTime};
use its_core::{Error, Object, RunContext};
use serde::Deserialize;
use sha2::{Digest, Sha256};

mod client;
pub use client::{Deployment, History, Influx};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Protocol {
    Flux,
    Sql,
}

#[derive(Deserialize)]
struct Point<'a> {
    entity: &'a str,
    segment: &'a str,
    signal: &'a str,
    unit: &'a str,
    sample_id: &'a str,
    revision_id: &'a str,
    #[serde(alias = "_time")]
    time: &'a str,
    available_at: i64,
    revised_at: Option<i64>,
    quality: bool,
    value: Option<f64>,
    source_row: u64,
}

fn invalid(id: &str) -> Error {
    Error::new(
        "invalid_response",
        "history",
        id,
        "历史标签、字段或类型不符",
    )
}

fn truncated(id: &str) -> Error {
    Error::new("truncated", "history", id, "历史响应未完整交付")
}

// 批内校验不能按历史读取的可见截止丢掉尚不可见的修订。
fn all_revisions<'a>(req: &Scan<'a>) -> Scan<'a> {
    Scan {
        samples: req.samples.clone(),
        visible_at: i64::MAX,
        ..*req
    }
}

struct Export<'a> {
    id: &'a str,
    req: &'a Scan<'a>,
    builder: SnapshotBuilder<'a>,
}

impl Export<'_> {
    fn push(&mut self, protocol: Protocol, point: Point<'_>) -> Result<(), Error> {
        let signal = &self.req.projection[0];
        if point.entity != self.req.entity
            || point.segment != self.req.segment
            || point.signal != signal.name
            || point.unit != signal.unit
            || point.value.is_some_and(|v| !v.is_finite())
        {
            return Err(invalid(self.id));
        }
        // Core 的无时区 Arrow 时间列以 UTC 表示，不能套用调用方的展示偏移。
        let time = DateTime::parse_from_rfc3339(point.time)
            .map(|t| t.to_utc())
            .or_else(|err| match protocol {
                Protocol::Flux => Err(err),
                Protocol::Sql => NaiveDateTime::parse_from_str(point.time, "%Y-%m-%dT%H:%M:%S%.f")
                    .map(|t| t.and_utc()),
            })
            .map_err(|_| invalid(self.id))?;
        if !time.timestamp_subsec_nanos().is_multiple_of(1_000_000)
            || !self.req.samples.contains(&time.timestamp_millis())
        {
            return Err(invalid(self.id));
        }
        self.builder.push(Observation {
            sample_id: point.sample_id.parse().map_err(|_| invalid(self.id))?,
            revision_id: point.revision_id.parse().map_err(|_| invalid(self.id))?,
            sample_at: time.timestamp_millis(),
            available_at: point.available_at,
            revised_at: point.revised_at,
            quality: point.quality,
            values: Box::new([point.value]),
            source_row: point.source_row,
        })
    }

    fn flux(&mut self, bytes: &[u8]) -> Result<(), Error> {
        if !bytes.is_empty() && !bytes.ends_with(b"\n") {
            return Err(truncated(self.id));
        }
        let mut csv = csv::ReaderBuilder::new()
            .has_headers(false)
            .flexible(true)
            .from_reader(bytes);
        let mut row = csv::StringRecord::new();
        let mut types = csv::StringRecord::new();
        let mut header = csv::StringRecord::new();
        let mut annotations = false;
        while csv.read_record(&mut row).map_err(|_| invalid(self.id))? {
            match row.get(0) {
                Some("#group" | "#default" | "#datatype") => {
                    if !annotations {
                        header.clear();
                        types.clear();
                        annotations = true;
                    }
                    if row.get(0) == Some("#datatype") {
                        std::mem::swap(&mut types, &mut row);
                    }
                }
                Some("") if annotations => {
                    if row.len() != types.len() || row.get(1) != Some("result") {
                        return Err(invalid(self.id));
                    }
                    for (name, ty) in row.iter().zip(&types) {
                        let expected = match name {
                            "_time" => "dateTime:RFC3339",
                            "entity" | "segment" | "signal" | "unit" | "sample_id"
                            | "revision_id" => "string",
                            "available_at" | "revised_at" | "source_row" => "long",
                            "quality" => "boolean",
                            "value" => "double",
                            _ => continue,
                        };
                        if ty != expected {
                            return Err(invalid(self.id));
                        }
                    }
                    std::mem::swap(&mut header, &mut row);
                    annotations = false;
                }
                Some("") if !header.is_empty() && row.len() == header.len() => {
                    let point = row
                        .deserialize(Some(&header))
                        .map_err(|_| invalid(self.id))?;
                    self.push(Protocol::Flux, point)?;
                }
                _ => return Err(invalid(self.id)),
            }
        }
        if annotations {
            return Err(truncated(self.id));
        }
        Ok(())
    }

    fn sql(&mut self, bytes: &[u8]) -> Result<(), Error> {
        for line in bytes.split(|b| *b == b'\n') {
            if line.is_empty() {
                continue;
            }
            let Object(point) = serde_json::from_slice::<Object<Point<'_>>>(line).map_err(|e| {
                if e.is_eof() {
                    truncated(self.id)
                } else {
                    invalid(self.id)
                }
            })?;
            self.push(Protocol::Sql, point)?;
        }
        Ok(())
    }
}

impl Protocol {
    /// 错误体可能回显整条 LP，只转交协议声明的行号或丢弃数。
    pub fn write_error(self, id: &str, status: u16, body: &[u8]) -> Error {
        let code = match status {
            401 | 403 => "authentication",
            404 | 405 | 501 => "unsupported_capability",
            400 | 422 => {
                if let Ok(json) = serde_json::from_slice::<serde_json::Value>(body) {
                    let mut reason = format!("HTTP {status}，部分写入，禁止整批重试");
                    match self {
                        Self::Flux => {
                            if let Some(message) = json["message"].as_str()
                                && message.contains("partial write")
                            {
                                if let Some((_, n)) = message.rsplit_once("dropped=")
                                    && let Ok(count) = n.parse::<usize>()
                                {
                                    reason.push_str(&format!("，dropped={count}"));
                                }
                                return Error::new("partial_write", "write", id, reason);
                            }
                        }
                        Self::Sql => {
                            if let Some(lines) = json["data"].as_array()
                                && !lines.is_empty()
                            {
                                for line in lines {
                                    if let Some(n) = line["line_number"].as_u64() {
                                        reason.push_str(&format!("，line_number={n}"));
                                    }
                                }
                                return Error::new("partial_write", "write", id, reason);
                            }
                        }
                    }
                }
                "write_failed"
            }
            _ => "write_unknown",
        };
        Error::new(
            code,
            "write",
            id,
            format!("HTTP {status}，写入未确认，未重试"),
        )
    }

    /// `expected_rows` 是独立清单中区间内的不同修订数，含尚不可见的修订。
    pub fn decode(
        self,
        id: &str,
        req: &Scan<'_>,
        expected_rows: usize,
        bytes: &[u8],
        ctx: &RunContext,
    ) -> Result<Snapshot, Error> {
        ctx.check()?;
        if bytes.len() > req.page_bytes {
            return Err(Error::new(
                "resource_exhausted",
                "page_bytes",
                id,
                "响应超出页上限",
            ));
        }
        if req.projection.len() != 1 {
            return Err(Error::new(
                "unsupported_capability",
                "projection",
                id,
                "仅支持单测点历史",
            ));
        }
        let version = Sha256::digest(bytes).into();
        // 由快照的统一身份规则先检查冲突、合并重投，不能用物理行数抵消缺失。
        let full = all_revisions(req);
        let mut export = Export {
            id,
            req,
            builder: SnapshotBuilder::new(id, &full, version, ctx)?,
        };
        match self {
            Self::Flux => export.flux(bytes)?,
            Self::Sql => export.sql(bytes)?,
        }
        let history = export.builder.finish()?;
        if history.rows().len() < expected_rows {
            return Err(truncated(id));
        }
        if history.rows().len() > expected_rows {
            return Err(Error::new(
                "version_changed",
                "rows",
                id,
                "区间记录数超过导出清单",
            ));
        }
        if req.visible_at == full.visible_at {
            return Ok(history);
        }
        let mut visible = SnapshotBuilder::new(id, req, version, ctx)?;
        for row in history.rows() {
            ctx.check()?;
            if row.known_at() <= req.visible_at {
                visible.push(row.clone())?;
            }
        }
        visible.finish()
    }
}
