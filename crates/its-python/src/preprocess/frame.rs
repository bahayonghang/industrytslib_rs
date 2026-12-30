//! 选列顺序决定差分列次序；检测结果则按输入列次序追加。未选列保留原位。

use super::{Computed, Preprocessor, invalid};
use crate::{compute, error, text::Text};
use its_core::{Error, MemoryPermit};
use its_preprocess::{CleanStep, Cleaned, DifferenceInfo, Point, Transform};
use pyo3::{
    prelude::*,
    types::{PyDict, PyFloat, PyInt, PyList, PyString},
};
use std::time::Instant;

pub(super) enum Output {
    Causal(Vec<Point>, Option<DifferenceInfo>),
    Clean(Cleaned, usize),
}

pub(super) struct Frame<'py> {
    values: Bound<'py, PyDict>,
    missing: Bound<'py, PyDict>,
    // 输入顺序决定追加列顺序，所选列顺序决定结果下标。只借用参与检测的键。
    detections: Vec<(Bound<'py, PyAny>, usize)>,
    _order: MemoryPermit,
}

fn shape() -> PyErr {
    error(Error::new(
        "invalid_shape",
        "data",
        "its-python.preprocess",
        "列名须为内建字符串，所选列须齐全，数值列表须等长、非空，时间长度须与行数相同",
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
    fn check_columns(&self, data: &Bound<'_, PyDict>) -> PyResult<(usize, usize)> {
        let mut difference = String::new();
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
        let selected = |name: Text<'_>| self.index.position(&self.columns, name).is_some();
        let mut found = 0;
        let mut rows = None;
        for (key, column) in data.iter() {
            self.token.ctx.check().map_err(error)?;
            // 必须先遍历字典槽位，不能用列名查表。子类的哈希和比较都能回调并修改列。
            if !key.is_exact_instance_of::<PyString>() {
                return Err(shape());
            }
            let name = Text::new(&key).map_err(|_| shape())?;
            let len = column.cast::<PyList>().map_err(|_| shape())?.len();
            if name.is_empty() || len == 0 || *rows.get_or_insert(len) != len {
                return Err(shape());
            }
            found += usize::from(selected(name));
            if suffixes
                .iter()
                .any(|suffix| name.strip_suffix(suffix).is_some_and(selected))
            {
                return Err(error(invalid("columns", "结果列与已有列重名")));
            }
        }
        if found != self.columns.len() {
            return Err(shape());
        }
        Ok((rows.ok_or_else(shape)?, difference.len()))
    }

    pub(super) fn process<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyDict>,
        times: Option<&Bound<'py, PyList>>,
    ) -> PyResult<(Frame<'py>, Computed)> {
        let ctx = &self.token.ctx;
        ctx.check().map_err(error)?;
        let (rows, diff_suffix) = self.check_columns(data)?;
        if times.is_some_and(|axis| axis.len() != rows) {
            return Err(shape());
        }
        // 时间轴先单独准入。必需坐标缺失或不递增时，不申请任何观测列的空间。
        let axis_bytes = times.map_or(0, |_| rows.saturating_mul(size_of::<i64>()));
        let axis_permit = ctx.reserve(axis_bytes).map_err(error)?;
        let times = if let Some(axis) = times {
            // __index__ 可重入并改变列表或输入表。始终只读已准入的行数，
            // 非内建整数转换后重新核对模式；普通整数轴无需再次扫描列头。
            let start = Instant::now();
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
            // 即使随后的轴校验或观测准入失败，已取得的快照也应可见。
            self.token
                .record_copy("preprocess_times", axis_bytes, start.elapsed());
            if recheck && (axis.len() != rows || self.check_columns(data)?.0 != rows) {
                return Err(shape());
            }
            Some(ticks)
        } else {
            None
        };
        let axis = times
            .as_deref()
            .filter(|_| self.plan.steps()[0].requires_time())
            .map(|axis| (axis, &axis_permit));
        let clean = self.plan.prepare_columns(ctx, axis).map_err(error)?;
        let total = self
            .progress
            .rows
            .checked_add(rows)
            .ok_or_else(|| error(invalid("rows", "累计行数溢出")))?;
        let (permit, bytes) = self.reserve_batch(rows, diff_suffix).map_err(error)?;
        let detect = matches!(
            self.plan.steps()[0],
            CleanStep::Iqr { .. } | CleanStep::ZScore { .. }
        );
        let count = if detect { self.columns.len() } else { 0 };
        let order = ctx
            .reserve(count.saturating_mul(size_of::<(Bound<'_, PyAny>, usize)>()))
            .map_err(error)?;
        let start = Instant::now();
        let mut frame = Frame {
            values: data.copy()?,
            missing: PyDict::new(py),
            detections: Vec::with_capacity(count),
            _order: order,
        };
        let difference = diff_suffix != 0;
        for (key, column) in data.iter() {
            ctx.check().map_err(error)?;
            let name = Text::new(&key).map_err(|_| shape())?;
            let list = column.cast::<PyList>().map_err(|_| shape())?;
            if let Some(index) = self.index.position(&self.columns, name) {
                if difference {
                    frame.values.set_item(&key, list.get_slice(0, rows))?;
                }
                // 预占原列顺序，结果写回时不因选择顺序重排。
                frame.missing.set_item(&key, py.None())?;
                if detect {
                    frame.detections.push((key, index));
                }
            } else {
                let frozen = list.get_slice(0, rows);
                let mask = PyList::empty(py);
                for (row, value) in frozen.iter().enumerate() {
                    if row.is_multiple_of(1024) {
                        ctx.check().map_err(error)?;
                    }
                    // 未选列沿用原始 Python 对象，判断整数是否缺失无需转换精度。
                    mask.append(
                        !value.is_exact_instance_of::<PyInt>() && missing(number(&value)?),
                    )?;
                }
                frame.values.set_item(&key, frozen)?;
                frame.missing.set_item(key, mask)?;
            }
        }
        let mut inputs = Vec::with_capacity(self.columns.len());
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
        let computed = compute(py, &self.token, |ctx| {
            self.run(ctx, inputs, total, permit, clean)
        })?;
        Ok((frame, computed))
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
            Output::Clean(_, _) => {
                for (key, i) in self.detections {
                    ctx.check().map_err(error)?;
                    let Output::Clean(clean, _) = &outputs[i] else {
                        unreachable!()
                    };
                    let detection = &clean.detections()[0];
                    // 直接构造 Python 结果键，values 和 missing 复用同一个对象。
                    let flag = key.add(FLAG)?;
                    let score = key.add(SCORE)?;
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
