use crate::{CancelToken, context::worker, error};
use pyo3::prelude::*;
use std::path::PathBuf;

/// 在 Rust 中读取项目、训练、重载、预测和求解。返回清单与原生计算结果。
#[pyfunction]
#[pyo3(signature = (project, *, token=None))]
pub(crate) fn run<'py>(
    py: Python<'py>,
    project: PathBuf,
    token: Option<&CancelToken>,
) -> PyResult<Bound<'py, PyAny>> {
    let owned;
    let token = match token {
        Some(token) => token,
        None => {
            owned = CancelToken::default();
            &owned
        }
    };
    token.ctx.check().map_err(|mut stop| {
        stop.stage = Some("project");
        error(stop)
    })?;
    py.check_signals()?;
    // 原生成功后由交付层检查停止信号，保留已经解析出的运行标识。
    let result = worker(py, token, |ctx| its_runtime::project::run(&project, ctx))?;
    // Rust 结果和解释器接收的字节串会短暂共存。解码后的普通 Python 容器由调用者持有。
    let deliver = || {
        let _handoff = token.ctx.reserve(result.as_bytes().len()).map_err(error)?;
        let bytes = token.state_bytes(py, "project_json", result.as_bytes())?;
        let value = py.import("json")?.call_method1("loads", (bytes,))?;
        token.deliver(value)
    };
    deliver().or_else(|failure| {
        let diagnostic = failure.value(py);
        diagnostic.setattr("run_id", result.run_id())?;
        diagnostic.setattr("stage", "delivery")?;
        Err(failure)
    })
}
