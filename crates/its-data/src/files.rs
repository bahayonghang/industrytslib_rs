//! 文件清单每项声明单个实体、工况段及固定偏移。时间精度为毫秒，拒绝截断。
use super::{
    Access, Capability, HistorySource, Observation, Scan, Snapshot, SnapshotBuilder, Source,
};
use arrow_array::{
    Array, BooleanArray, Float64Array, StringArray, TimestampMillisecondArray, UInt64Array,
};
use chrono::{DateTime, FixedOffset, NaiveDate, TimeZone};
use its_core::{Error, RunContext};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Seek},
    path::PathBuf,
};

mod reader;

const READ_BUFFER: usize = 8192;

const KEYS: [&str; 6] = [
    "sample_id",
    "revision_id",
    "sample_at",
    "available_at",
    "revised_at",
    "quality",
];

#[derive(Clone, Copy, Debug)]
pub enum Format {
    Csv,
    Parquet,
}

pub struct FileSource {
    id: String,
    path: PathBuf,
    format: Format,
}

impl FileSource {
    pub fn new(id: &str, path: impl Into<PathBuf>, format: Format) -> Result<Self, Error> {
        if id.is_empty() || !id.chars().all(|c| c.is_alphanumeric() || "_.-".contains(c)) {
            return Err(Error::new(
                "invalid_source",
                "source_id",
                "files",
                "数据源须使用公开注册名",
            ));
        }
        Ok(Self {
            id: id.into(),
            path: path.into(),
            format,
        })
    }
}

impl Source for FileSource {
    fn id(&self) -> &str {
        &self.id
    }
    fn access(&self) -> Access {
        Access::READ_ONLY
    }
}

impl HistorySource for FileSource {
    fn scan(&self, req: &Scan<'_>, ctx: &RunContext) -> Result<Snapshot, Error> {
        self.require(Capability::Read, ctx)?;
        // 为每行的三个时间键、偏移表、状态及有效位留出空间。
        let row_bytes = 160 + 16 * req.projection.len();
        if req.page_bytes < row_bytes || req.page_bytes > i32::MAX as usize {
            return Err(Error::new(
                "invalid_page",
                "page_bytes",
                self.id(),
                "页预算不足一行或超出地址空间",
            ));
        }
        let _page = ctx.reserve(req.page_bytes)?;
        let mut file = File::open(&self.path).map_err(|e| self.io(e))?;
        let mut widths = CsvWidths::default();
        let measure = matches!(self.format, Format::Csv).then_some(&mut widths);
        let version = self.digest(&mut file, ctx, measure, req.page_bytes)?;
        // Arrow CSV 在列投影之前必须解析整条记录；超页字符串不能借未选列绕过预算。
        let page_rows = req.page_bytes / row_bytes.max(widths.max);
        let mut builder = SnapshotBuilder::new(self.id(), req, version, ctx)?;
        let offset = FixedOffset::east_opt(req.utc_offset_minutes * 60)
            .ok_or_else(|| self.schema_error())?;
        let count = KEYS.len() + req.projection.len();
        let _projection = ctx.reserve(count * (size_of::<&str>() + 2 * size_of::<usize>()))?;
        let mut names = Vec::with_capacity(count);
        names.extend(KEYS);
        for signal in req.projection {
            if KEYS.contains(&signal.name.as_str()) {
                return Err(self.schema_error());
            }
            names.push(&signal.name);
        }
        ctx.check()?;
        let input = file.try_clone().map_err(|e| self.io(e))?;
        let mut reader = match self.format {
            Format::Csv => self.csv(input, &names, page_rows, widths, ctx)?,
            Format::Parquet => self.parquet(input, &names, page_rows, offset, ctx)?,
        };
        let mut source_row = 0;
        let mut batch_number = 0;
        loop {
            ctx.check()?;
            let Some(batch) = reader.batches.next() else {
                break;
            };
            ctx.check()?;
            batch_number += 1;
            // 批次解码失败时，首条未提交的逻辑记录是可重读位置，不是物理文本行号。
            let batch = batch.map_err(|error| {
                self.driver_error("decode_failed", &error, batch_number, source_row + 1)
            })?;
            let array = |name: &str| {
                batch
                    .column_by_name(name)
                    .ok_or_else(|| self.schema_error())
            };
            let required = |name: &str| {
                array(name)?
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .ok_or_else(|| self.schema_error())
            };
            let sample = required(KEYS[0])?;
            let revision = required(KEYS[1])?;
            let time = |name: &str| -> Result<_, Error> {
                let a = array(name)?;
                match self.format {
                    Format::Csv => a
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .map(|v| Times::Text(v, offset)),
                    Format::Parquet => a
                        .as_any()
                        .downcast_ref::<TimestampMillisecondArray>()
                        .map(Times::Millis),
                }
                .ok_or_else(|| self.schema_error())
            };
            let samples = time(KEYS[2])?;
            let available = time(KEYS[3])?;
            let revised = time(KEYS[4])?;
            let quality = array(KEYS[5])?
                .as_any()
                .downcast_ref::<BooleanArray>()
                .ok_or_else(|| self.schema_error())?;
            let values = names[6..]
                .iter()
                .map(|name| {
                    array(name)?
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .ok_or_else(|| self.schema_error())
                })
                .collect::<Result<Vec<_>, _>>()?;
            for i in 0..batch.num_rows() {
                source_row += 1;
                let invalid_time = || {
                    Error::new(
                        "invalid_time",
                        "read",
                        self.id(),
                        format!(
                            "时间、精度或时区无效，batch={batch_number}, source_row={source_row}"
                        ),
                    )
                };
                let sample_at = samples.get(i).ok_or_else(invalid_time)?;
                if !req.samples.contains(&sample_at) {
                    continue;
                }
                let available_at = available.get(i).ok_or_else(invalid_time)?;
                let revised_at = if revised.missing(i) {
                    None
                } else {
                    Some(revised.get(i).ok_or_else(invalid_time)?)
                };
                if available_at > req.visible_at || revised_at.is_some_and(|t| t > req.visible_at) {
                    continue;
                }
                if sample.is_null(i) || revision.is_null(i) || quality.is_null(i) {
                    return Err(self.schema_error());
                }
                builder.push_with(|| Observation {
                    sample_id: sample.value(i),
                    revision_id: revision.value(i),
                    sample_at,
                    available_at,
                    revised_at,
                    quality: quality.value(i),
                    source_row,
                    values: values
                        .iter()
                        .map(|a| a.is_valid(i).then(|| a.value(i)))
                        .collect(),
                })?;
            }
        }
        drop(reader);
        if self.digest(&mut file, ctx, None, req.page_bytes)? != version {
            return Err(Error::new(
                "version_changed",
                "version",
                self.id(),
                "文件在读取期间发生变化",
            ));
        }
        builder.finish()
    }
}

impl FileSource {
    fn io(&self, error: std::io::Error) -> Error {
        Error::new(
            "file_io",
            "read",
            self.id(),
            format!("文件读取失败：{:?}", error.kind()),
        )
    }

    fn schema_error(&self) -> Error {
        Error::new(
            "invalid_schema",
            "read",
            self.id(),
            "列名、类型、空值或时区不符合声明",
        )
    }

    fn digest(
        &self,
        file: &mut File,
        ctx: &RunContext,
        mut widths: Option<&mut CsvWidths>,
        page_bytes: usize,
    ) -> Result<[u8; 32], Error> {
        file.rewind().map_err(|e| self.io(e))?;
        let mut hash = Sha256::new();
        // 摘要与解码按阶段复用已预留的页预算；小页不额外分配默认 8 KiB。
        let mut buffer = vec![0; page_bytes.min(READ_BUFFER)];
        loop {
            ctx.check()?;
            let n = file.read(&mut buffer).map_err(|e| self.io(e))?;
            if n == 0 {
                break;
            }
            hash.update(&buffer[..n]);
            if let Some(w) = widths.as_deref_mut() {
                w.feed(&buffer[..n], page_bytes, self.id())?;
            }
        }
        if widths.is_some_and(|w| matches!(w.field, CsvField::Quoted)) {
            return Err(self.schema_error());
        }
        file.rewind().map_err(|e| self.io(e))?;
        Ok(hash.finalize().into())
    }
}

#[derive(Default, Clone, Copy)]
enum CsvField {
    #[default]
    Start,
    Plain,
    Quoted,
    Closed,
}

/// 与文件摘要同一遍扫描，跨缓冲保留引号状态，原始记录（含表头）只计字节、不分配。
#[derive(Default)]
struct CsvWidths {
    field: CsvField,
    current: usize,
    max: usize,
    commas: usize,
    max_columns: usize,
}

impl CsvWidths {
    fn feed(&mut self, bytes: &[u8], limit: usize, source: &str) -> Result<(), Error> {
        use CsvField::*;
        for &byte in bytes {
            self.current += 1;
            if self.current > limit {
                return Err(Error::new(
                    "page_too_large",
                    "page_bytes",
                    source,
                    "单条 CSV 记录超出页预算",
                ));
            }
            self.max = self.max.max(self.current);
            if !matches!(self.field, Quoted) && byte == b',' {
                self.commas += 1;
            }
            self.max_columns = self.max_columns.max(self.commas + 1);
            self.field = match (self.field, byte) {
                (Quoted, b'"') => Closed,
                (Quoted, _) => Quoted,
                (Start | Closed, b'"') => Quoted,
                (_, b'\r' | b'\n') => {
                    self.current = 0;
                    self.commas = 0;
                    Start
                }
                (_, b',') => Start,
                (Closed, _) | (Plain, b'"') => {
                    return Err(Error::new(
                        "invalid_schema",
                        "read",
                        source,
                        "CSV 引号不完整",
                    ));
                }
                _ => Plain,
            };
        }
        Ok(())
    }
}

enum Times<'a> {
    Text(&'a StringArray, FixedOffset),
    Millis(&'a TimestampMillisecondArray),
}

impl Times<'_> {
    fn missing(&self, i: usize) -> bool {
        match self {
            Self::Text(a, _) => a.is_null(i) || a.value(i).is_empty(),
            Self::Millis(a) => a.is_null(i),
        }
    }

    fn get(&self, i: usize) -> Option<i64> {
        if self.missing(i) {
            return None;
        }
        let (text, zone) = match self {
            Self::Text(a, zone) => (a.value(i), zone),
            Self::Millis(a) => return Some(a.value(i)),
        };
        if text.len() == 10 && text.bytes().all(|b| b.is_ascii_digit()) {
            let date = NaiveDate::parse_from_str(&text[..8], "%Y%m%d").ok()?;
            let hour = text[8..].parse::<u32>().ok()?;
            let local = match hour {
                1..=23 => date.and_hms_opt(hour, 0, 0)?,
                24 => date.succ_opt()?.and_hms_opt(0, 0, 0)?,
                _ => return None,
            };
            return Some(
                zone.from_local_datetime(&local)
                    .single()?
                    .timestamp_millis(),
            );
        }
        // chrono 会截断第十位以后的亚秒数字，先拒绝无法按毫秒精确表示的部分。
        if let Some((_, fraction)) = text.split_once('.') {
            if fraction
                .bytes()
                .take_while(u8::is_ascii_digit)
                .skip(3)
                .any(|b| b != b'0')
            {
                return None;
            }
        }
        let time = DateTime::parse_from_rfc3339(text).ok()?;
        (time.offset() == zone
            && time.timestamp_subsec_nanos() < 1_000_000_000
            && time.timestamp_subsec_nanos().is_multiple_of(1_000_000))
        .then(|| time.timestamp_millis())
    }
}
