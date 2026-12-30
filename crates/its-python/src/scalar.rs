//! 允许浮点协议。整数输入须按原整数比较，不能先由 NumPy 将比较双方提升为浮点数。
use pyo3::{prelude::*, types::PyInt};

/// int 子类可以同时改写 __float__、__index__ 和相等比较。由内建 int 读取原值，
/// 再用同一个普通整数转换并核对。NumPy 整数仍按整数协议比较，不能让 NumPy 提升比较精度。
fn checked(value: &Bound<'_, PyAny>, digits: u32, invalid: impl Fn() -> PyErr) -> PyResult<f64> {
    let original;
    let value = if value.is_instance_of::<PyInt>() && !value.is_exact_instance_of::<PyInt>() {
        original = value
            .py()
            .get_type::<PyInt>()
            .call_method1("__index__", (value,))?;
        &original
    } else {
        value
    };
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
