//! 输入先按逻辑顺序取得独占快照。进入 SDK 后不再访问 Python 所有者。
use super::{SOURCE, invalid};
use crate::{CancelToken, buffer, error};
use buffer::Snapshot as Array;
use its_core::{Error, MemoryPermit};
use its_data::{Observation, Scan, Signal, Snapshot, SnapshotBuilder};
use numpy::{Element, PyUntypedArrayMethods};
use pyo3::prelude::*;
use sha2::{Digest, Sha256};
use std::time::Instant;

pub(super) fn array<T: Element + Copy + 'static>(
    obj: &Bound<'_, PyAny>,
    field: &'static str,
    token: &CancelToken,
) -> PyResult<Array<T>> {
    buffer::snapshot(buffer::input(obj, field, "dataset")?, true, token)
}

fn shape(field: &'static str, reason: &'static str) -> PyErr {
    error(Error::new("invalid_shape", field, "dataset", reason))
}

#[derive(Clone, Copy)]
pub(super) enum Unit {
    Seconds,
    Millis,
    Micros,
    Nanos,
}

pub(super) struct Times {
    pub values: Array<i64>,
    pub unit: Unit,
}

impl Times {
    fn millis(&self, row: usize, field: &'static str) -> Result<i64, Error> {
        let x = self.values.values[row];
        match self.unit {
            Unit::Seconds => x.checked_mul(1000),
            Unit::Millis => Some(x),
            Unit::Micros => (x % 1000 == 0).then_some(x / 1000),
            Unit::Nanos => (x % 1_000_000 == 0).then_some(x / 1_000_000),
        }
        .ok_or_else(|| invalid(field, "时间无法无损转换为 UTC 毫秒"))
    }
}

pub(super) struct ArrowColumn {
    pub values: Array<f64>,
    pub valid: Option<Array<bool>>,
}

pub(super) enum Values {
    Matrix(Array<f64>, Array<bool>),
    Columns(Vec<ArrowColumn>, MemoryPermit),
}

impl Values {
    fn get(&self, row: usize, col: usize) -> Option<f64> {
        match self {
            Self::Matrix(values, valid) => {
                let index = row * values.shape[1] + col;
                valid.values[index].then(|| values.values[index])
            }
            Self::Columns(columns, _permit) => {
                let column = &columns[col];
                column
                    .valid
                    .as_ref()
                    .is_none_or(|v| v.values[row])
                    .then(|| column.values.values[row])
            }
        }
    }
}

pub(super) struct Chunk {
    pub time: Times,
    pub available: Option<Times>,
    pub values: Values,
}

impl Chunk {
    pub fn numpy(
        values: &Bound<'_, PyAny>,
        valid: &Bound<'_, PyAny>,
        time: &Bound<'_, PyAny>,
        available: Option<&Bound<'_, PyAny>>,
        width: usize,
        token: &CancelToken,
    ) -> PyResult<Self> {
        let values = buffer::input::<f64>(values, "values", "dataset")?;
        let valid = buffer::input::<bool>(valid, "valid", "dataset")?;
        let time = buffer::input::<i64>(time, "time", "dataset")?;
        let available = available
            .map(|v| buffer::input::<i64>(v, "available_at", "dataset"))
            .transpose()?;
        if values.ndim() != 2 || values.shape()[1] != width {
            return Err(shape("values", "需要 [行, 列] 数组，列数须与声明相同"));
        }
        if valid.shape() != values.shape() {
            return Err(shape("valid", "掩码须与数值逐轴一致"));
        }
        for (field, axis) in [("time", Some(time)), ("available_at", available)] {
            if axis.is_some_and(|a| a.shape() != [values.shape()[0]]) {
                return Err(shape(field, "每行须有一个 UTC 毫秒时间戳"));
            }
        }
        let times = |axis| -> PyResult<Times> {
            Ok(Times {
                values: buffer::snapshot(axis, true, token)?,
                unit: Unit::Millis,
            })
        };
        Ok(Self {
            time: times(time)?,
            available: available.map(times).transpose()?,
            values: Values::Matrix(
                buffer::snapshot(values, true, token)?,
                buffer::snapshot(valid, true, token)?,
            ),
        })
    }

    fn timestamps(&self, row: usize) -> Result<(i64, i64), Error> {
        let sample = self.time.millis(row, "time")?;
        let available = match &self.available {
            Some(values) => values.millis(row, "available_at")?,
            None => sample,
        };
        Ok((sample, available))
    }
}

/// 分块边界不参与摘要，缺失格也不读取其底层无效载荷。不同入口可互读冻结参数。
pub(super) fn freeze(
    chunks: &[Chunk],
    columns: &[String],
    step_ms: i64,
    token: &CancelToken,
) -> Result<Snapshot, Error> {
    let ctx = &token.ctx;
    let mut digest = Sha256::new();
    let mut first = None;
    let mut last = None;
    for chunk in chunks {
        for row in 0..chunk.time.values.values.len() {
            ctx.check()?;
            let (sample, available) = chunk.timestamps(row)?;
            if last.is_some_and(|t| t >= sample) {
                return Err(invalid("time", "采样时刻须严格递增"));
            }
            first.get_or_insert(sample);
            last = Some(sample);
            digest.update(sample.to_le_bytes());
            digest.update(available.to_le_bytes());
            for col in 0..columns.len() {
                match chunk.values.get(row, col) {
                    Some(value) if value.is_finite() => {
                        digest.update([1]);
                        digest.update(value.to_le_bytes());
                    }
                    Some(_) => return Err(invalid("values", "有效格须为有限值，请显式标记缺失")),
                    None => digest.update([0]),
                }
            }
        }
    }
    let start = first.ok_or_else(|| invalid("time", "数据集为空"))?;
    let end = last
        .and_then(|t| t.checked_add(step_ms))
        .ok_or_else(|| invalid("time", "时间范围溢出"))?;
    let _projection = ctx.reserve(
        columns
            .iter()
            .map(|c| size_of::<Signal>() + c.len() + 1)
            .sum(),
    )?;
    let signals: Vec<_> = columns.iter().map(|name| Signal::new(name, "1")).collect();
    let scan = Scan {
        entity: SOURCE,
        segment: SOURCE,
        projection: &signals,
        utc_offset_minutes: 0,
        samples: start..end,
        visible_at: i64::MAX,
        version: None,
        page_bytes: 0,
    };
    let mut builder = SnapshotBuilder::new(SOURCE, &scan, digest.finalize().into(), ctx)?;
    // push 成功后由 Snapshot 持有整行许可；构造下一行前也必须留有一行余量。
    let bytes = columns.len() * size_of::<Option<f64>>();
    let _row = ctx.reserve(bytes)?;
    let mut index = 0;
    for chunk in chunks {
        let begin = Instant::now();
        let rows = chunk.time.values.values.len();
        for row in 0..rows {
            let (sample_at, available_at) = chunk.timestamps(row)?;
            let values = (0..columns.len())
                .map(|col| chunk.values.get(row, col))
                .collect();
            builder.push(Observation {
                sample_id: index,
                revision_id: 0,
                sample_at,
                available_at,
                revised_at: None,
                quality: true,
                values,
                source_row: index,
            })?;
            index += 1;
        }
        let reason = match chunk.values {
            Values::Matrix(..) => "dataset_matrix_to_rows",
            Values::Columns(..) => "arrow_columns_to_rows",
        };
        token.record_copy(reason, rows * bytes, begin.elapsed());
    }
    builder.finish()
}
