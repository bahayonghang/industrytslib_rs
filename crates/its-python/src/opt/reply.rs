//! Python 只允许整批提交。直接写入 SDK 将要接管的独占行，避免再复制整张矩阵。

use super::{
    Session,
    batch::{EventId, Pending},
    invalid,
};
use crate::{CancelToken, buffer::input};
use its_opt::{Outcome, Reply, Values};
use ndarray::Ix2;
use numpy::{PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use std::sync::Arc;

type Matrix<'py> = Bound<'py, PyArrayDyn<f64>>;

fn matrix<'a, 'py>(
    value: &'a Bound<'py, PyAny>,
    field: &str,
    rows: usize,
    cols: usize,
) -> PyResult<Option<&'a Matrix<'py>>> {
    if value.is_none() && cols == 0 {
        return Ok(None);
    }
    let array = input::<f64>(value, field, "its-opt")?;
    if array.shape() != [rows, cols] {
        return Err(invalid(
            "shape",
            field,
            "必须按事件逐行返回指定列数的二维数组",
        ));
    }
    // 空的约束矩阵没有元素；非空轴复用同一个地址则不是逐事件评价。
    if cols != 0
        && array
            .shape()
            .iter()
            .zip(array.strides())
            .any(|(&len, &stride)| len > 1 && stride == 0)
    {
        return Err(invalid("shape", field, "评价矩阵不能沿候选或结果列广播"));
    }
    Ok(Some(array))
}

fn fill(
    token: &CancelToken,
    replies: &mut [Reply],
    array: Option<&Matrix<'_>>,
    column: fn(&mut Values) -> &mut Vec<f64>,
) -> PyResult<()> {
    let Some(array) = array else { return Ok(()) };
    // 安全性：与通用 NumPy 快照相同，仅在持有 GIL 和类型化引用时读原生标志，
    // 不调用可被数组子类覆盖的 flags 属性。只读数组的可写别名仍要求独占快照。
    let flags = unsafe { (*numpy::npyffi::_PyArray_GET_ITEM_DATA(array.as_array_ptr())).flags };
    let reason = if !array.is_c_contiguous() {
        "numpy_strided"
    } else if flags & numpy::npyffi::NPY_ARRAY_WRITEABLE != 0 {
        "numpy_writable"
    } else {
        "numpy_readonly_alias"
    };
    let source = array
        .try_readonly()
        .map_err(|_| invalid("shape", "F/G/H", "数组正在写入"))?;
    let view = source
        .as_array()
        .into_dimensionality::<Ix2>()
        .map_err(|_| invalid("shape", "F/G/H", "必须返回二维数组"))?;
    let mut copy = token.copying(reason);
    for (reply, row) in replies.iter_mut().zip(view.rows()) {
        let Outcome::Valid(values) = &mut reply.outcome else {
            unreachable!()
        };
        let target = column(Arc::get_mut(values).expect("交给 SDK 前仅本行持有"));
        target.reserve_exact(row.len());
        target.extend(row.iter().copied());
        copy.add(row.len() * size_of::<f64>());
    }
    Ok(())
}

pub(super) fn snapshot(
    value: &Bound<'_, PyAny>,
    session: &Session,
    pending: &Pending,
    token: &CancelToken,
) -> PyResult<Vec<Reply>> {
    let batch = value
        .cast::<PyTuple>()
        .map_err(|_| invalid("shape", "batch", "需要 EvaluationBatch"))?;
    if batch.len() != 4 {
        return Err(invalid("shape", "batch", "需要事件 ID 和 F/G/H"));
    }
    let ids = batch.get_item(0)?;
    let count = pending.ids.len();
    if !(ids.is_exact_instance_of::<PyTuple>() || ids.is_exact_instance_of::<PyList>())
        || ids.len()? != count
    {
        return Err(invalid("shape", "batch", "必须返回整批事件 ID"));
    }
    let spec = session.spec();
    let (f, g, h) = (batch.get_item(1)?, batch.get_item(2)?, batch.get_item(3)?);
    let f = matrix(&f, "F", count, spec.objectives.len())?;
    let g = matrix(&g, "G", count, spec.g.len())?;
    let h = matrix(&h, "H", count, spec.h.len())?;
    let mut replies = Vec::with_capacity(count);
    // 所有行共用冻结列契约。保留回传的 ID 而不是用位置配对，由 SDK 检查归属、
    // 重复、有限性和约束；取消后的合法迟到回传也要由同一入口核算一次实际工作。
    let candidate = &session.report().events.last().unwrap().candidate;
    for item in ids.try_iter()? {
        let item = item?;
        let id = item
            .cast::<EventId>()
            .map_err(|_| invalid("unknown", "event", "无效评价事件"))?;
        let mut reply = candidate.reply(Values::objectives(Vec::new()));
        reply.id = id.get().raw;
        replies.push(reply);
    }
    fill(token, &mut replies, f, |v| &mut v.f)?;
    fill(token, &mut replies, g, |v| &mut v.g)?;
    fill(token, &mut replies, h, |v| &mut v.h)?;
    Ok(replies)
}
