//! 4.0.1-cpu-9（#26）统一离线参考分派占位（Wave B/C 写入）。

use its_core::RunContext;
use its_models::future_cv_world::{FutureCvWorldError, FutureCvWorldErrorKind};
use serde_json::Value;

pub fn run_reference_json(
    _input_json: &str,
    ctx: &RunContext,
) -> Result<Value, FutureCvWorldError> {
    ctx.check().map_err(FutureCvWorldError::from)?;
    Err(FutureCvWorldError::new(
        FutureCvWorldErrorKind::InvalidInput,
        "id",
        "future_cv_world_reference",
        "参考分派尚未接入模型实现",
    ))
}
