//! 三票 CPU-3（#17 #20 #30）离线参考分派绑定：释放 GIL、计费请求/响应复制并返回解码后的 Python 字典。

use std::time::Instant;

use its_core::{Error, RunContext};
use its_models::future_cv::{FutureCvError, FutureCvErrorKind};
use pyo3::prelude::*;

use crate::{CancelToken, context::worker, error};

fn future_cv_err(e: FutureCvError) -> Error {
    let code = match e.kind {
        FutureCvErrorKind::InvalidConfig => "invalid_config",
        FutureCvErrorKind::InvalidInput => "invalid_inputs",
        FutureCvErrorKind::IncompatibleCheckpoint => "invalid_checkpoint",
        FutureCvErrorKind::UnsupportedCapability => "unsupported_capability",
        FutureCvErrorKind::Tensor => "tensor_error",
        FutureCvErrorKind::Io => "io",
        FutureCvErrorKind::Core => {
            if e.reason.contains("cancelled") || e.reason.contains("取消") {
                "cancelled"
            } else if e.reason.contains("deadline") || e.reason.contains("超时") {
                "deadline_exceeded"
            } else {
                "invalid_model"
            }
        }
    };
    Error::new(code, e.field, e.origin, e.reason)
}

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
    token.record_copy("cpu3_request_json", owned.len(), start.elapsed());
    let value = worker(py, token, move |ctx| f(&owned, ctx))?;
    drop(req_permit);
    // 仅返回静态脱敏错误，不将可能含受控字段或数值的底层序列化错误透传给 Python。
    let bytes = serde_json::to_vec(&value).map_err(|_| {
        error(Error::new(
            "encode",
            "output",
            "cpu3",
            "输出 JSON 序列化失败",
        ))
    })?;
    let _resp_permit = token.ctx.reserve(bytes.len()).map_err(error)?;
    let py_bytes = token.state_bytes(py, "cpu3_response_json", &bytes)?;
    let decoded = py.import("json")?.call_method1("loads", (py_bytes,))?;
    token.deliver(decoded)
}

#[pyfunction]
#[pyo3(signature = (request, *, token=None))]
fn run_conv<'py>(
    py: Python<'py>,
    request: &str,
    token: Option<&CancelToken>,
) -> PyResult<Bound<'py, PyAny>> {
    dispatch(
        py,
        request,
        token,
        its_train::conv::reference::run_reference_json,
    )
}

#[pyfunction]
#[pyo3(signature = (request, *, token=None))]
fn run_future_cv<'py>(
    py: Python<'py>,
    request: &str,
    token: Option<&CancelToken>,
) -> PyResult<Bound<'py, PyAny>> {
    dispatch(py, request, token, |req, ctx| {
        its_train::future_cv::reference::run_reference_json(req, ctx).map_err(future_cv_err)
    })
}

#[pyfunction]
#[pyo3(signature = (request, *, token=None))]
fn run_pg_moead<'py>(
    py: Python<'py>,
    request: &str,
    token: Option<&CancelToken>,
) -> PyResult<Bound<'py, PyAny>> {
    dispatch(
        py,
        request,
        token,
        its_decision::pg_moead::reference::run_reference_json,
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_conv, m)?)?;
    m.add_function(wrap_pyfunction!(run_future_cv, m)?)?;
    m.add_function(wrap_pyfunction!(run_pg_moead, m)?)
}
