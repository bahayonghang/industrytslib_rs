//! 允许浮点协议。整数输入须按原整数比较，不能先由 NumPy 将比较双方提升为浮点数。
use pyo3::{prelude::*, types::PyInt};

fn matches_integer(value: &Bound<'_, PyAny>, number: f64, digits: u32) -> PyResult<bool> {
    if number.abs() < (1_u64 << digits) as f64 {
        return Ok(true);
    }
    if value.is_exact_instance_of::<PyInt>() {
        return value.eq(number);
    }
    if value.hasattr("__index__")? {
        return value.call_method0("__index__")?.eq(number);
    }
    Ok(true)
}

pub(crate) fn float64(value: &Bound<'_, PyAny>, invalid: impl Fn() -> PyErr) -> PyResult<f64> {
    let number = value.extract::<f64>().map_err(|_| invalid())?;
    if !matches_integer(value, number, f64::MANTISSA_DIGITS).map_err(|_| invalid())? {
        return Err(invalid());
    }
    Ok(number)
}

pub(crate) fn float32(value: &Bound<'_, PyAny>, invalid: impl Fn() -> PyErr) -> PyResult<f32> {
    let number = value.extract::<f32>().map_err(|_| invalid())?;
    if !matches_integer(value, number.into(), f32::MANTISSA_DIGITS).map_err(|_| invalid())? {
        return Err(invalid());
    }
    Ok(number)
}
