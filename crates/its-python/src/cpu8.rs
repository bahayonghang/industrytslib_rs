//! CPU-8（#25）图预测、TimeMixer、低频条件世界模型与 FutureCV 适配器离线参考分派绑定：释放 GIL、计费请求/响应复制并返回解码后的 Python 字典。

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
    token.record_copy("cpu8_request_json", owned.len(), start.elapsed());
    let value = worker(py, token, move |ctx| f(&owned, ctx))?;
    drop(req_permit);
    // 先用零分配 ByteCounter 估算序列化长度并预留配额，再分配输出 JSON 缓冲区。
    struct ByteCounter(usize);
    impl std::io::Write for ByteCounter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0 = self.0.saturating_add(buf.len());
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut counter = ByteCounter(0);
    serde_json::to_writer(&mut counter, &value).map_err(|_| {
        error(Error::new(
            "encode",
            "output",
            "cpu8",
            "输出 JSON 序列化失败",
        ))
    })?;
    let _resp_permit = token.ctx.reserve(counter.0).map_err(error)?;
    // 仅返回静态脱敏错误，不将可能含受控字段或数值的底层序列化错误透传给 Python。
    let bytes = serde_json::to_vec(&value).map_err(|_| {
        error(Error::new(
            "encode",
            "output",
            "cpu8",
            "输出 JSON 序列化失败",
        ))
    })?;
    let py_bytes = token.state_bytes(py, "cpu8_response_json", &bytes)?;
    let decoded = py.import("json")?.call_method1("loads", (py_bytes,))?;
    token.deliver(decoded)
}

#[pyfunction]
#[pyo3(signature = (request, *, token=None))]
fn run_graph_lf_world<'py>(
    py: Python<'py>,
    request: &str,
    token: Option<&CancelToken>,
) -> PyResult<Bound<'py, PyAny>> {
    dispatch(
        py,
        request,
        token,
        its_train::graph_lf_world::reference::run_reference_json,
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_graph_lf_world, m)?)
}
