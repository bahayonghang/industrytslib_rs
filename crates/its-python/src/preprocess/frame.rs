//! 选列顺序决定差分列次序；检测结果则按输入列次序追加。未选列保留原位。

use super::{Preprocessor, invalid};
use crate::error;
use its_core::{Error, MemoryPermit};
use its_preprocess::{CleanStep, Cleaned, DifferenceInfo, Point, Transform};
use pyo3::{
    prelude::*,
    types::{PyDict, PyFloat, PyInt, PyList, PyString},
};
use std::time::Instant;

pub(super) struct Batch {
    pub inputs: Vec<Vec<Option<f64>>>,
    pub times: Option<Vec<i64>>,
    pub rows: usize,
    pub permit: MemoryPermit,
}

pub(super) enum Output {
    Causal(Vec<Point>, Option<DifferenceInfo>),
    Clean(Cleaned, usize),
}

pub(super) struct Frame<'py> {
    values: Bound<'py, PyDict>,
    missing: Bound<'py, PyDict>,
}

fn shape() -> PyErr {
    error(Error::new(
        "invalid_shape",
        "data",
        "its-python.preprocess",
        "需要已选列和等长、非空的数值列表，时间长度须与行数相同",
    ))
}

fn number(value: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    if value.is_none() {
        return Ok(None);
    }
    if value.is_exact_instance_of::<PyFloat>() {
        return value.extract().map(Some).map_err(|_| shape());
    }
    if !value.is_exact_instance_of::<PyInt>() {
        return Err(shape());
    }
    let inexact = || {
        error(Error::new(
            "invalid_data",
            "data",
            "its-python.preprocess",
            "整数不能无损表示为 float64",
        ))
    };
    crate::scalar::float64(value, inexact).map(Some)
}

fn missing(value: Option<f64>) -> bool {
    value.is_none_or(f64::is_nan)
}

const FLAG: &str = "_outlier_flag";
const SCORE: &str = "_outlier_score";

impl Preprocessor {
    /// 只读列元数据。按输入列反查生成列的来源，避免为每列拼接或复制长名称。
    fn check_columns(&self, data: &Bound<'_, PyDict>, rows: usize) -> PyResult<()> {
        let difference;
        let suffixes: &[&str] = match &self.plan.steps()[0] {
            CleanStep::Causal(Transform::Difference {
                order,
                seasonal_periods,
            }) => {
                difference = DifferenceInfo::column_name("", *order, *seasonal_periods);
                &[&difference]
            }
            CleanStep::Iqr { .. } | CleanStep::ZScore { .. } => &[FLAG, SCORE],
            _ => &[],
        };
        let selected = |name: &str| self.index.position(&self.columns, name).is_some();
        let mut found = 0;
        for (key, column) in data.iter() {
            self.token.ctx.check().map_err(error)?;
            let name = key.extract::<&str>().map_err(|_| shape())?;
            if name.is_empty() || column.cast::<PyList>().map_err(|_| shape())?.len() != rows {
                return Err(shape());
            }
            found += usize::from(selected(name));
            if suffixes
                .iter()
                .any(|suffix| name.strip_suffix(*suffix).is_some_and(selected))
            {
                return Err(error(invalid("columns", "结果列与已有列重名")));
            }
        }
        if found != self.columns.len() {
            return Err(shape());
        }
        Ok(())
    }

    pub(super) fn snapshot<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyDict>,
        times: Option<&Bound<'py, PyList>>,
    ) -> PyResult<(Frame<'py>, Batch)> {
        let start = Instant::now();
        let ctx = &self.token.ctx;
        ctx.check().map_err(error)?;
        let first = data.get_item(&self.columns[0])?.ok_or_else(shape)?;
        let rows = first.cast::<PyList>().map_err(|_| shape())?.len();
        if rows == 0 || times.is_some_and(|t| t.len() != rows) {
            return Err(shape());
        }
        self.check_columns(data, rows)?;
        let count = self.columns.len();
        let mut slots = count.saturating_mul(rows);
        for i in 0..count {
            if i.is_multiple_of(1024) {
                ctx.check().map_err(error)?;
            }
            slots = slots.saturating_add(self.progress.prefix(i).len());
        }
        let bytes = slots
            .saturating_mul(size_of::<Option<f64>>())
            .saturating_add(count.saturating_mul(size_of::<Vec<Option<f64>>>()))
            .saturating_add(times.map_or(0, |t| t.len().saturating_mul(size_of::<i64>())));
        let permit = ctx.reserve(bytes).map_err(error)?;
        let times = if let Some(axis) = times {
            // __index__ 可重入并改变列表或输入表。始终只读已准入的行数，
            // 非内建整数转换后重新核对模式；普通整数轴无需再次扫描列头。
            let mut ticks = Vec::with_capacity(rows);
            let mut recheck = false;
            for row in 0..rows {
                if row.is_multiple_of(1024) {
                    ctx.check().map_err(error)?;
                }
                let tick = axis.get_item(row).map_err(|_| shape())?;
                recheck |= !tick.is_exact_instance_of::<PyInt>();
                ticks.push(tick.extract::<i64>().map_err(|_| shape())?);
            }
            if recheck {
                if axis.len() != rows {
                    return Err(shape());
                }
                self.check_columns(data, rows)?;
            }
            Some(ticks)
        } else {
            None
        };
        let frame = Frame {
            values: data.copy()?,
            missing: PyDict::new(py),
        };
        let difference = matches!(
            self.plan.steps()[0],
            CleanStep::Causal(Transform::Difference { .. })
        );
        for (key, column) in data.iter() {
            ctx.check().map_err(error)?;
            let name = key.extract::<&str>().map_err(|_| shape())?;
            let list = column.cast::<PyList>().map_err(|_| shape())?;
            let selected = self.index.position(&self.columns, name).is_some();
            if !selected || difference {
                frame.values.set_item(&key, list.get_slice(0, rows))?;
            }
            if !selected {
                let mask = PyList::empty(py);
                for (row, value) in list.iter().enumerate() {
                    if row.is_multiple_of(1024) {
                        ctx.check().map_err(error)?;
                    }
                    // 未选列沿用原始 Python 对象，判断整数是否缺失无需转换精度。
                    mask.append(
                        !value.is_exact_instance_of::<PyInt>() && missing(number(&value)?),
                    )?;
                }
                frame.missing.set_item(key, mask)?;
            } else {
                // 预占原列顺序，结果写回时不因选择顺序重排。
                frame.missing.set_item(key, py.None())?;
            }
        }
        let mut inputs = Vec::with_capacity(count);
        for (i, name) in self.columns.iter().enumerate() {
            ctx.check().map_err(error)?;
            let column = frame.values.get_item(name)?.ok_or_else(shape)?;
            let list = column.cast::<PyList>().map_err(|_| shape())?;
            if list.len() != rows {
                return Err(shape());
            }
            let prefix = self.progress.prefix(i);
            let mut input = Vec::with_capacity(prefix.len() + rows);
            input.extend(prefix.iter().map(|x| x.map(f64::from_bits)));
            for (row, value) in list.iter().enumerate() {
                if row.is_multiple_of(1024) {
                    ctx.check().map_err(error)?;
                }
                input.push(number(&value)?);
            }
            inputs.push(input);
        }
        self.token
            .record_copy("preprocess_columns", bytes, start.elapsed());
        Ok((
            frame,
            Batch {
                inputs,
                times,
                rows,
                permit,
            },
        ))
    }
}

impl<'py> Frame<'py> {
    pub(super) fn finish(
        self,
        py: Python<'py>,
        processor: &Preprocessor,
        outputs: &[Output],
    ) -> PyResult<Bound<'py, PyDict>> {
        let ctx = &processor.token.ctx;
        let columns = &processor.columns;
        let result = PyDict::new(py);
        let original = PyDict::new(py);
        let filled = PyDict::new(py);
        let details = PyDict::new(py);
        for (name, output) in columns.iter().zip(outputs) {
            ctx.check().map_err(error)?;
            let name = PyString::new(py, name);
            match output {
                Output::Causal(points, difference) => {
                    let before = PyList::new(py, points.iter().map(|p| p.original_missing))?;
                    original.set_item(&name, &before)?;
                    filled.set_item(&name, PyList::new(py, points.iter().map(|p| p.filled))?)?;
                    let target = if let Some(info) = difference {
                        let target = PyString::new(py, &info.differenced_column);
                        self.missing
                            .set_item(&name, before.get_slice(0, points.len()))?;
                        details.set_item(&name, difference_info(py, info, &name, &target)?)?;
                        target
                    } else {
                        name
                    };
                    self.values
                        .set_item(&target, PyList::new(py, points.iter().map(|p| p.value))?)?;
                    self.missing.set_item(
                        target,
                        PyList::new(py, points.iter().map(|p| missing(p.value)))?,
                    )?;
                }
                Output::Clean(clean, skip) => {
                    let values = &clean.values()[*skip..];
                    self.values
                        .set_item(&name, PyList::new(py, values.iter().copied())?)?;
                    self.missing
                        .set_item(&name, PyList::new(py, values.iter().copied().map(missing))?)?;
                    original.set_item(
                        &name,
                        PyList::new(py, clean.original_missing()[*skip..].iter().copied())?,
                    )?;
                    filled.set_item(
                        name,
                        PyList::new(py, clean.filled()[*skip..].iter().copied())?,
                    )?;
                }
            }
        }
        match &outputs[0] {
            Output::Causal(_, Some(info)) => {
                let summary = PyDict::new(py);
                summary.set_item("difference_order", info.difference_order)?;
                summary.set_item("seasonal_difference", info.seasonal_difference)?;
                summary.set_item("seasonal_periods", info.seasonal_periods)?;
                summary.set_item("total_columns", columns.len())?;
                summary.set_item("successful_difference", details.len())?;
                let info = PyDict::new(py);
                info.set_item("columns", details)?;
                info.set_item("summary", summary)?;
                result.set_item("info", info)?;
            }
            Output::Clean(clean, _) if !clean.detections().is_empty() => {
                for key in self.values.keys().iter() {
                    ctx.check().map_err(error)?;
                    let name = key.extract::<&str>()?;
                    let Some(i) = processor.index.position(columns, name) else {
                        continue;
                    };
                    let Output::Clean(clean, _) = &outputs[i] else {
                        unreachable!()
                    };
                    let detection = &clean.detections()[0];
                    // 直接构造 Python 结果键，values 和 missing 复用同一个对象。
                    let base = PyString::new(py, name);
                    let flag = base.add(FLAG)?;
                    let score = base.add(SCORE)?;
                    self.values
                        .set_item(&flag, PyList::new(py, detection.flags.iter().copied())?)?;
                    self.values
                        .set_item(&score, PyList::new(py, detection.scores.iter().copied())?)?;
                    self.missing.set_item(
                        flag,
                        PyList::new(py, std::iter::repeat_n(false, detection.flags.len()))?,
                    )?;
                    self.missing.set_item(
                        score,
                        PyList::new(py, detection.scores.iter().map(|x| x.is_nan()))?,
                    )?;
                }
            }
            _ => {}
        }
        result.set_item("values", self.values)?;
        result.set_item("missing", self.missing)?;
        result.set_item("original_missing", original)?;
        result.set_item("filled", filled)?;
        Ok(result)
    }
}

fn difference_info<'py>(
    py: Python<'py>,
    info: &DifferenceInfo,
    original: &Bound<'py, PyString>,
    target: &Bound<'py, PyString>,
) -> PyResult<Bound<'py, PyDict>> {
    let details = PyDict::new(py);
    details.set_item("original_column", original)?;
    details.set_item("differenced_column", target)?;
    details.set_item("difference_order", info.difference_order)?;
    details.set_item("seasonal_difference", info.seasonal_difference)?;
    details.set_item("seasonal_periods", info.seasonal_periods)?;
    details.set_item("original_length", info.original_length)?;
    details.set_item("differenced_length", info.differenced_length)?;
    details.set_item("lost_observations", info.lost_observations)?;
    Ok(details)
}
