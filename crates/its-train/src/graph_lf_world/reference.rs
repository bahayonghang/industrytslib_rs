//! `4.0.1-cpu-8`（#25）离线参考 JSON 分派入口占位（Wave C 汇总）。

use its_core::{Error, RunContext};
use serde_json::Value;

pub fn run_reference_json(raw: &str, ctx: &RunContext) -> Result<Value, Error> {
    ctx.check()?;
    let _ = raw;
    Err(Error::new(
        "invalid_model",
        "id",
        "graph_lf_world",
        "模型分派尚未接入",
    ))
}
