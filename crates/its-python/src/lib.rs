//! 只有显式启用 CPU 绑定时才链接解释器。原生工作区不需要 Python。
#![cfg(feature = "cpu")]

mod buffer;
mod context;
mod cpu2;
mod cpu3;
mod cpu4;
mod cpu5;
mod cpu6;
mod cpu7;
mod cpu8;
mod cpu9;
mod dataset;
mod dlinear;
mod errors;
mod opt;
mod package;
mod preprocess;
mod project;
mod ridge;
mod scalar;
mod text;

use context::{CancelToken, compute};
use errors::error;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyfunction]
fn capabilities(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("version", env!("CARGO_PKG_VERSION"))?;
    result.set_item("devices", ["cpu"])?;
    result.set_item("features", ["cpu"])?;
    Ok(result)
}

#[pymodule(gil_used = true)]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(capabilities, m)?)?;
    m.add_class::<CancelToken>()?;
    errors::register(m)?;
    opt::register(m)?;
    m.add_function(wrap_pyfunction!(project::run, m)?)?;
    dataset::register(m)?;
    preprocess::register(m)?;
    ridge::register(m)?;
    dlinear::register(m)?;
    cpu2::register(m)?;
    cpu3::register(m)?;
    cpu4::register(m)?;
    cpu5::register(m)?;
    cpu6::register(m)?;
    cpu7::register(m)?;
    cpu8::register(m)?;
    cpu9::register(m)
}
