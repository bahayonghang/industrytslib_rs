//! `#23` 离线参考 JSON 分派占位入口。

use its_core::{Error, RunContext};
use serde_json::Value;

pub fn run_reference_json(_request: &str, ctx: &RunContext) -> Result<Value, Error> {
    ctx.check()?;
    Err(Error::new(
        "not_implemented",
        "frequency",
        "frequency_reference",
        "尚未实现 #23 参考分派",
    ))
}
