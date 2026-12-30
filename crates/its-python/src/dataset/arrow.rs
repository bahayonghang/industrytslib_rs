//! 仅在附着解释器时接收流。Arrow 处理切片偏移和位图；脱离解释器前逐列快照。
use super::invalid;
use super::source::{ArrowColumn, Chunk, Chunks, Times, Unit, Values, array};
use crate::{CancelToken, error, text::Text};
use its_core::MemoryPermit;
use pyo3::{prelude::*, types::IntoPyDict};
use std::time::Instant;

fn schema_error() -> PyErr {
    error(invalid(
        "columns",
        "Arrow 字段须与时间列和声明的数值列顺序一致，数值只接受 float64",
    ))
}

/// 在取批前绑定时间列。每批均核对原模式，采样和发布可使用不同的时间单位。
struct TimeField {
    index: usize,
    role: &'static str,
    unit: Unit,
}

impl TimeField {
    fn bind(
        schema: &Bound<'_, PyAny>,
        pa: &Bound<'_, PyModule>,
        int64: &Bound<'_, PyAny>,
        name: &str,
        role: &'static str,
    ) -> PyResult<Self> {
        let index = schema
            .call_method1("get_field_index", (name,))?
            .extract::<isize>()?;
        let index =
            usize::try_from(index).map_err(|_| error(invalid(role, "时间列不存在或重名")))?;
        let ty = schema.call_method1("field", (index,))?.getattr("type")?;
        let unit = if ty.eq(int64)? {
            Unit::Millis
        } else if pa
            .getattr("types")?
            .call_method1("is_timestamp", (&ty,))?
            .is_truthy()?
        {
            match ty.getattr("unit")?.extract::<&str>()? {
                "s" => Unit::Seconds,
                "ms" => Unit::Millis,
                "us" => Unit::Micros,
                "ns" => Unit::Nanos,
                _ => return Err(error(invalid(role, "不支持的时间单位"))),
            }
        } else {
            return Err(error(invalid(role, "时间列须为 timestamp 或 int64 毫秒")));
        };
        Ok(Self { index, role, unit })
    }

    fn view<'py>(
        &self,
        batch: &Bound<'py, PyAny>,
        int64: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let column = batch.call_method1("column", (self.index,))?;
        if column.getattr("null_count")?.extract::<usize>()? != 0 {
            return Err(error(invalid(self.role, "时间列不允许空值")));
        }
        // 直接读取物理整数；经 Python datetime 会截去纳秒并引入本地时区。
        column
            .call_method1("view", (int64,))?
            .call_method0("to_numpy")
    }

    fn snapshot(
        &self,
        view: &Bound<'_, PyAny>,
        token: &CancelToken,
        work: &mut MemoryPermit,
    ) -> PyResult<Times> {
        Ok(Times {
            values: array(view, self.role, token, work)?,
            unit: self.unit,
        })
    }
}

fn numeric(
    column: &Bound<'_, PyAny>,
    token: &CancelToken,
    work: &mut MemoryPermit,
) -> PyResult<ArrowColumn> {
    let nullable = column.getattr("null_count")?.extract::<usize>()? != 0;
    if !nullable {
        let view = column.call_method0("to_numpy")?;
        return Ok(ArrowColumn {
            values: array(&view, "values", token, work)?,
            valid: None,
        });
    }
    // 有空值时不能直接读未初始化的载荷。先把位图展开，再单独物化浮点列，空值由位图解释。
    let rows = column.len()?;
    let kwargs = [("zero_copy_only", false)].into_py_dict(column.py())?;
    let valid = {
        let bytes = rows + rows.div_ceil(8);
        let start = Instant::now();
        let mask = column
            .call_method0("is_valid")?
            .call_method("to_numpy", (), Some(&kwargs))?;
        token.record_copy("arrow_validity_unpack", bytes, start.elapsed());
        array(&mask, "valid", token, work)?
    };
    let bytes = rows * size_of::<f64>();
    let start = Instant::now();
    let dense = column.call_method("to_numpy", (), Some(&kwargs))?;
    token.record_copy("arrow_nullable_values", bytes, start.elapsed());
    Ok(ArrowColumn {
        values: array(&dense, "values", token, work)?,
        valid: Some(valid),
    })
}

pub(super) fn read(
    table: &Bound<'_, PyAny>,
    columns: &[String],
    time: &str,
    available: Option<&str>,
    token: &CancelToken,
) -> PyResult<Chunks> {
    if time.is_empty()
        || available == Some(time)
        || available == Some("")
        || columns
            .iter()
            .any(|s| s == time || Some(s.as_str()) == available)
    {
        return Err(schema_error());
    }
    let py = table.py();
    let pa = py.import("pyarrow")?;
    if !table.hasattr("__arrow_c_stream__")? {
        return Err(error(invalid("table", "需要 Arrow PyCapsule 流")));
    }
    let check = || {
        py.check_signals()?;
        token.ctx.check().map_err(error)
    };
    check()?;
    let mut chunks = Chunks::new(columns, token)?;
    let reader = pa
        .getattr("RecordBatchReader")?
        .call_method1("from_stream", (table,))?;
    check()?;
    let schema = reader.getattr("schema")?;
    let width = schema.len()?;
    let int64 = pa.call_method0("int64")?;
    let sample = TimeField::bind(&schema, &pa, &int64, time, "time")?;
    let published = available
        .map(|name| TimeField::bind(&schema, &pa, &int64, name, "available_at"))
        .transpose()?;
    let indices = || {
        (0..width).filter(|&i| i != sample.index && published.as_ref().is_none_or(|p| i != p.index))
    };
    if width != columns.len() + 1 + usize::from(published.is_some()) {
        return Err(schema_error());
    }
    let double = pa.call_method0("float64")?;
    for (i, name) in indices().zip(columns) {
        let field = schema.call_method1("field", (i,))?;
        let field_name = field.getattr("name")?;
        if !Text::new(&field_name)?.equals(name) || !field.getattr("type")?.eq(&double)? {
            return Err(schema_error());
        }
    }
    let mut batches = reader.try_iter()?;
    loop {
        // next 可能推进不可回退的流；取批期间取消时也不能复制迟到的批次。
        check()?;
        let next = batches.next();
        check()?;
        let Some(batch) = next.transpose()? else {
            break;
        };
        if !batch.getattr("schema")?.eq(&schema)? {
            return Err(schema_error());
        }
        let rows = batch.len()?;
        if rows == 0 {
            continue;
        }
        let column = |index: usize| batch.call_method1("column", (index,));
        let ticks = sample.view(&batch, &int64)?;
        let publication = published
            .as_ref()
            .map(|field| field.view(&batch, &int64).map(|view| (field, view)))
            .transpose()?;
        // 每个数组另存一维形状。含空值列的稠密副本与本列快照并存，交给下一列前已释放。
        let dense = rows.saturating_mul(size_of::<f64>());
        let axis = dense.saturating_add(size_of::<usize>());
        let headers = columns.len().saturating_mul(size_of::<ArrowColumn>());
        let mut kept =
            headers.saturating_add(axis.saturating_mul(1 + usize::from(publication.is_some())));
        let mut peak = kept;
        for index in indices() {
            check()?;
            kept = kept.saturating_add(axis);
            let nullable = column(index)?.getattr("null_count")?.extract::<usize>()? != 0;
            if nullable {
                kept = kept.saturating_add(rows).saturating_add(size_of::<usize>());
            }
            peak = peak.max(kept.saturating_add(if nullable { dense } else { 0 }));
        }
        let mut work = chunks.admit(rows, peak, token)?;
        let permit = work.split_off(headers).map_err(error)?;
        let time = sample.snapshot(&ticks, token, &mut work)?;
        let available = publication
            .map(|(field, view)| field.snapshot(&view, token, &mut work))
            .transpose()?;
        let mut values = Vec::with_capacity(columns.len());
        for index in indices() {
            values.push(numeric(&column(index)?, token, &mut work)?);
        }
        chunks.items.push(Chunk {
            time,
            available,
            values: Values::Columns(values, permit),
        });
    }
    Ok(chunks)
}
