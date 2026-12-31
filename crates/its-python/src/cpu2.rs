//! 六票 CPU 离线参考分派绑定：统一在工作线程中释放 GIL、计费请求与响应复制，并返回解码后的 Python 字典。

use std::time::Instant;

use its_core::{Error, RunContext};
use pyo3::prelude::*;

use crate::{CancelToken, context::worker, error};

fn dispatch<'py>(
    py: Python<'py>,
    request: &str,
    token: Option<&CancelToken>,
    f: fn(&str, &RunContext) -> Result<serde_json::Value, Error>,
) -> PyResult<Bound<'py, PyAny>> {
    let owned_token;
    let token = match token {
        Some(token) => token,
        None => {
            owned_token = CancelToken::default();
            &owned_token
        }
    };
    token.ctx.check().map_err(error)?;
    py.check_signals()?;
    let start = Instant::now();
    let req_permit = token.ctx.reserve(request.len()).map_err(error)?;
    let owned = request.to_owned();
    token.record_copy("cpu2_request_json", owned.len(), start.elapsed());
    let value = worker(py, token, move |ctx| f(&owned, ctx))?;
    drop(req_permit);
    // 仅返回静态脱敏错误，不将可能含受控字段或数值的底层序列化错误透传给 Python。
    let bytes = serde_json::to_vec(&value).map_err(|_| {
        error(Error::new(
            "encode",
            "output",
            "cpu2",
            "输出 JSON 序列化失败",
        ))
    })?;
    let _resp_permit = token.ctx.reserve(bytes.len()).map_err(error)?;
    let py_bytes = token.state_bytes(py, "cpu2_response_json", &bytes)?;
    let decoded = py.import("json")?.call_method1("loads", (py_bytes,))?;
    token.deliver(decoded)
}

#[pyfunction]
#[pyo3(signature = (request, *, token=None))]
fn run_recurrent<'py>(
    py: Python<'py>,
    request: &str,
    token: Option<&CancelToken>,
) -> PyResult<Bound<'py, PyAny>> {
    dispatch(
        py,
        request,
        token,
        its_train::recurrent::reference::run_reference_json,
    )
}

#[pyfunction]
#[pyo3(signature = (request, *, token=None))]
fn run_attention<'py>(
    py: Python<'py>,
    request: &str,
    token: Option<&CancelToken>,
) -> PyResult<Bound<'py, PyAny>> {
    dispatch(py, request, token, its_train::attention::run_reference_json)
}

#[pyfunction]
#[pyo3(signature = (request, *, token=None))]
fn run_trajectory<'py>(
    py: Python<'py>,
    request: &str,
    token: Option<&CancelToken>,
) -> PyResult<Bound<'py, PyAny>> {
    dispatch(
        py,
        request,
        token,
        its_decision::reference::run_reference_json,
    )
}

#[pyfunction]
#[pyo3(signature = (request, *, token=None))]
fn run_regression<'py>(
    py: Python<'py>,
    request: &str,
    token: Option<&CancelToken>,
) -> PyResult<Bound<'py, PyAny>> {
    dispatch(
        py,
        request,
        token,
        its_models::regression::reference::run_reference_json,
    )
}

#[pyfunction]
#[pyo3(signature = (request, *, token=None))]
fn run_ensemble<'py>(
    py: Python<'py>,
    request: &str,
    token: Option<&CancelToken>,
) -> PyResult<Bound<'py, PyAny>> {
    dispatch(
        py,
        request,
        token,
        its_models::ensemble::reference::run_reference_json,
    )
}

#[pyfunction]
#[pyo3(signature = (request, *, token=None))]
fn run_monitoring<'py>(
    py: Python<'py>,
    request: &str,
    token: Option<&CancelToken>,
) -> PyResult<Bound<'py, PyAny>> {
    dispatch(
        py,
        request,
        token,
        its_runtime::monitoring::run_reference_json,
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_recurrent, m)?)?;
    m.add_function(wrap_pyfunction!(run_attention, m)?)?;
    m.add_function(wrap_pyfunction!(run_trajectory, m)?)?;
    m.add_function(wrap_pyfunction!(run_regression, m)?)?;
    m.add_function(wrap_pyfunction!(run_ensemble, m)?)?;
    m.add_function(wrap_pyfunction!(run_monitoring, m)?)
}
