//! 允许浮点协议。整数输入须按原整数比较，不能先由 NumPy 将比较双方提升为浮点数。
use pyo3::{
    prelude::*,
    sync::PyOnceLock,
    types::{PyFloat, PyInt, PyType},
};

/// 子类可同时改写 __float__、__index__、item 和相等比较。用基类描述符读取
/// 实际存储的整数，再从同一个普通整数转换和比较。常用的内建类型无需额外引用。
fn integer_value<'py>(value: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    if value.is_exact_instance_of::<PyInt>() || value.is_exact_instance_of::<PyFloat>() {
        return Ok(None);
    }
    let py = value.py();
    if value.is_instance_of::<PyInt>() {
        return py
            .get_type::<PyInt>()
            .call_method1("__index__", (value,))
            .map(Some);
    }
    static INTEGER: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    static GENERIC: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    if value
        .get_type()
        .is_subclass(INTEGER.import(py, "numpy", "integer")?)?
    {
        return GENERIC
            .import(py, "numpy", "generic")?
            .call_method1("item", (value,))
            .map(Some);
    }
    Ok(None)
}

fn checked(value: &Bound<'_, PyAny>, digits: u32, invalid: impl Fn() -> PyErr) -> PyResult<f64> {
    let original = integer_value(value).map_err(|_| invalid())?;
    let value = original.as_ref().unwrap_or(value);
    let number = value.extract::<f64>().map_err(|_| invalid())?;
    let rounded = if digits == f32::MANTISSA_DIGITS {
        f64::from(number as f32)
    } else {
        number
    };
    if rounded.abs() >= (1_u64 << digits) as f64 {
        let exact = if value.is_exact_instance_of::<PyInt>() {
            value.eq(rounded)
        } else if value.hasattr("__index__")? {
            value.call_method0("__index__")?.eq(rounded)
        } else {
            return Ok(rounded);
        };
        if !exact.map_err(|_| invalid())? {
            return Err(invalid());
        }
    }
    Ok(rounded)
}

pub(crate) fn float64(value: &Bound<'_, PyAny>, invalid: impl Fn() -> PyErr) -> PyResult<f64> {
    checked(value, f64::MANTISSA_DIGITS, invalid)
}

pub(crate) fn float32(value: &Bound<'_, PyAny>, invalid: impl Fn() -> PyErr) -> PyResult<f32> {
    Ok(checked(value, f32::MANTISSA_DIGITS, invalid)? as f32)
}
