//! InfluxDB 历史导出先按区间内的不同修订核对清单，再按可见时刻冻结。
use super::{Observation, Scan, Snapshot, SnapshotBuilder};
use chrono::{DateTime, NaiveDateTime};
use its_core::{Error, Object, RunContext};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::borrow::Cow;

mod client;
pub use client::{Deployment, History, Influx};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Protocol {
    Flux,
    Sql,
}

#[derive(Deserialize)]
struct Point<'a> {
    #[serde(borrow)]
    entity: Cow<'a, str>,
    #[serde(borrow)]
    segment: Cow<'a, str>,
    #[serde(borrow)]
    signal: Cow<'a, str>,
    #[serde(borrow)]
    unit: Cow<'a, str>,
    #[serde(borrow)]
    sample_id: Cow<'a, str>,
    #[serde(borrow)]
    revision_id: Cow<'a, str>,
    #[serde(borrow, alias = "_time")]
    time: Cow<'a, str>,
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

// 与 csv 的默认方言一致：引号只在字段开头生效，连续双引号表示转义。
// 按逻辑记录（含注释和未投影列）求上界，不把引号中的换行当作记录结束。
fn flux_capacity(id: &str, bytes: &[u8]) -> Result<(usize, usize), Error> {
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    let (mut max_bytes, mut max_fields) = (0, 0);
    let (mut start, mut fields) = (0, 1);
    let (mut quoted, mut field_start) = (false, true);
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' && (field_start || quoted) {
            quoted = !quoted;
            // 闭引号紧跟的另一个引号会重新进入引号内。
            field_start = !quoted;
        } else if !quoted {
            field_start = matches!(b, b',' | b'\r' | b'\n');
            match b {
                b',' => fields += 1,
                b'\r' | b'\n' => {
                    // 含终止符，保证最后一个字段写满时仍可读到记录结束。
                    max_bytes = max_bytes.max(i + 1 - start);
                    max_fields = max_fields.max(fields);
                    start = i + 1;
                    fields = 1;
                }
                _ => {}
            }
        }
    }
    if start != bytes.len() {
        return Err(truncated(id));
    }
    Ok((max_bytes, max_fields))
}

fn sql_workspace(line: &[u8]) -> usize {
    // 转义解码、长十进制和跳过嵌套列共用一个倍增的字节缓冲，初始容量至少 8。
    let scratch = line.len().saturating_mul(2).max(8);
    // 类型错误时 serde 还会把字符串写入临时诊断。只在确定不是转义的引号处分段，
    // 求最长字符串上界；不可见字符的 Debug 转义至多膨胀四倍，再留倍增空间和固定前缀。
    let (mut longest, mut span) = (0, 0);
    for part in line.split_inclusive(|&b| b == b'"') {
        span += part.len();
        longest = longest.max(span);
        if !part.ends_with(b"\\\"") {
            span = 0;
        }
    }
    scratch.saturating_add(longest.saturating_mul(8).saturating_add(128))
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
        let time = DateTime::parse_from_rfc3339(&point.time)
            .map(|t| t.to_utc())
            .or_else(|err| match protocol {
                Protocol::Flux => Err(err),
                Protocol::Sql => NaiveDateTime::parse_from_str(&point.time, "%Y-%m-%dT%H:%M:%S%.f")
                    .map(|t| t.and_utc()),
            })
            .map_err(|_| invalid(self.id))?;
        if !time.timestamp_subsec_nanos().is_multiple_of(1_000_000)
            || !self.req.samples.contains(&time.timestamp_millis())
        {
            return Err(invalid(self.id));
        }
        let sample_id = point.sample_id.parse().map_err(|_| invalid(self.id))?;
        let revision_id = point.revision_id.parse().map_err(|_| invalid(self.id))?;
        self.builder.push_with(|| Observation {
            sample_id,
            revision_id,
            sample_at: time.timestamp_millis(),
            available_at: point.available_at,
            revised_at: point.revised_at,
            quality: point.quality,
            values: Box::new([point.value]),
            source_row: point.source_row,
        })
    }

    fn flux(&mut self, bytes: &[u8], ctx: &RunContext) -> Result<(), Error> {
        if bytes.is_empty() {
            return Ok(());
        }
        if !bytes.ends_with(b"\n") {
            return Err(truncated(self.id));
        }
        let (width, fields) = flux_capacity(self.id, bytes)?;
        let buffer = bytes.len().min(512);
        // csv 1.4 的解析状态和记录元数据另留 1 KiB；三个记录轮换，均须容纳最大行和索引。
        let record = width.saturating_add(fields.saturating_mul(size_of::<usize>()));
        let _workspace = ctx.reserve(record.saturating_mul(3).saturating_add(buffer + 1024))?;
        let mut csv = csv::ReaderBuilder::new()
            .buffer_capacity(buffer)
            .flexible(true)
            .from_reader(bytes);
        // Flux 表头随表切换，禁止解析器再将首条注释缓存成两份全局表头。
        csv.set_headers(csv::StringRecord::new());
        let mut row = csv::StringRecord::with_capacity(width, fields);
        let mut types = csv::StringRecord::with_capacity(width, fields);
        let mut header = csv::StringRecord::with_capacity(width, fields);
        let mut annotations = false;
        while csv.read_record(&mut row).map_err(|_| invalid(self.id))? {
            ctx.check()?;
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

    fn sql(&mut self, bytes: &[u8], ctx: &RunContext) -> Result<(), Error> {
        for line in bytes.split(|b| *b == b'\n') {
            if line.is_empty() {
                continue;
            }
            // 无转义时直接借用响应页。解码后的各字段合计不会长于原始行，
            // 但它们会和解析器的暂存同时存活，直到标签比对和时间解析完成。
            let owned = if line.contains(&b'\\') { line.len() } else { 0 };
            let _scratch = ctx.reserve(sql_workspace(line).saturating_add(owned))?;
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
    pub fn write_error(self, id: &str, status: u16, body: &[u8], ctx: &RunContext) -> Error {
        let code = match status {
            401 | 403 => "authentication",
            404 | 405 | 501 => "unsupported_capability",
            400 | 422 => {
                #[derive(Deserialize)]
                struct FluxFailure {
                    message: String,
                }
                #[derive(Deserialize)]
                struct Line {
                    line_number: u64,
                }
                #[derive(Deserialize)]
                struct SqlFailure {
                    data: Vec<Object<Line>>,
                }

                // 只解析诊断所需字段。每个有效行号在原文中至少占 17 字节，
                // 四倍原文覆盖行号数组、扩容和格式化；JSON 字符串暂存另计。
                let bytes = sql_workspace(body).saturating_add(body.len().saturating_mul(4));
                let Ok(_workspace) = ctx.reserve(bytes) else {
                    return Error::new("write_unknown", "write", id, "写入未确认，attempts=1");
                };
                let mut reason = format!("HTTP {status}，部分写入，禁止整批重试");
                match self {
                    Self::Flux => {
                        if let Ok(Object(failure)) =
                            serde_json::from_slice::<Object<FluxFailure>>(body)
                            && failure.message.contains("partial write")
                        {
                            if let Some((_, n)) = failure.message.rsplit_once("dropped=")
                                && let Ok(count) = n.parse::<usize>()
                            {
                                reason.push_str(&format!("，dropped={count}"));
                            }
                            return Error::new("partial_write", "write", id, reason);
                        }
                    }
                    Self::Sql => {
                        if let Ok(Object(failure)) =
                            serde_json::from_slice::<Object<SqlFailure>>(body)
                            && !failure.data.is_empty()
                        {
                            use std::fmt::Write as _;
                            for Object(line) in failure.data {
                                write!(reason, "，line_number={}", line.line_number).unwrap();
                            }
                            return Error::new("partial_write", "write", id, reason);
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
        // 独立调用只持有传入切片；网络路径已在接收前按整页容量预留。
        let _page = ctx.reserve(bytes.len())?;
        self.decode_page(id, req, expected_rows, bytes, ctx)
    }

    fn decode_page(
        self,
        id: &str,
        req: &Scan<'_>,
        expected_rows: usize,
        bytes: &[u8],
        ctx: &RunContext,
    ) -> Result<Snapshot, Error> {
        ctx.check()?;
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
            Self::Flux => export.flux(bytes, ctx)?,
            Self::Sql => export.sql(bytes, ctx)?,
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
                visible.push_with(|| row.clone())?;
            }
        }
        visible.finish()
    }
}
