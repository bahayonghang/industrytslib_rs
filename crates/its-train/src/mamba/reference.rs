//! Mamba-1（#22）离线参考 JSON 分派占位。

use its_core::{Error, RunContext};
use serde_json::Value;

pub fn run_reference_json(_request: &str, ctx: &RunContext) -> Result<Value, Error> {
    ctx.check()?;
    Err(Error::new(
        "not_implemented",
        "branch",
        "mamba_reference",
        "Mamba-1 原生实现尚未接入",
    ))
}
