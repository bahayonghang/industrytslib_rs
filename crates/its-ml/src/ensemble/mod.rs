//! 纯 Rust 集成树内核（不依赖 faer / candle-core / its-nn）。

use its_core::{Error, RunContext};

pub mod boosting;
pub mod classic;
pub mod forest;
pub mod hist;
pub mod rng;

#[cfg(test)]
mod tests;

pub use boosting::{BoostingTrace, GradientBoosting, GradientBoostingParams};
pub use classic::{
    ClassicNode, ClassicTrace, ClassicTree, ClassicTreeTrace, SplitterMode, TREE_LEAF,
    TREE_UNDEFINED,
};
pub use forest::{Forest, ForestKind, ForestParams, ForestTrace};
pub use hist::{
    BinMapper, HistGradientBoosting, HistNode, HistParams, HistTrace, HistTree, HistTreeTrace,
};
pub use rng::{Mt19937, Xorshift32};

pub(crate) const RAND_R_MAX: i32 = i32::MAX;
pub(crate) const FEATURE_THRESHOLD_F32: f32 = 1e-7;

pub(crate) fn checkpoint(index: usize, ctx: &RunContext) -> Result<(), Error> {
    if index.is_multiple_of(4096) {
        ctx.check()?;
    }
    Ok(())
}

pub(crate) fn invalid(field: &str, reason: impl Into<String>) -> Error {
    Error::new("invalid_ensemble", field, "ensemble", reason)
}

pub(crate) fn value_error(field: &str, reason: impl Into<String>) -> Error {
    Error::new("value_error", field, "ensemble", reason)
}

pub(crate) fn overflow() -> Error {
    invalid("shape", "工作区字节数溢出")
}

pub(crate) fn validate_weights(
    weights: Option<&[f64]>,
    rows: usize,
    ctx: &RunContext,
) -> Result<Vec<f64>, Error> {
    match weights {
        None => Ok(vec![1.0; rows]),
        Some(slice) => {
            if slice.len() != rows {
                return Err(invalid("sample_weight", "样本权重数量与样本数不匹配"));
            }
            for (i, &w) in slice.iter().enumerate() {
                checkpoint(i, ctx)?;
                if !w.is_finite() || w < 0.0 {
                    return Err(invalid("sample_weight", "样本权重必须为非负有限数"));
                }
            }
            Ok(slice.to_vec())
        }
    }
}

pub(crate) fn weighted_mean(y: &[f64], weights: &[f64]) -> Result<f64, Error> {
    let mut w_sum = 0.0;
    let mut y_sum = 0.0;
    for (&yi, &wi) in y.iter().zip(weights) {
        w_sum += wi;
        y_sum += wi * yi;
    }
    if !w_sum.is_finite() || w_sum <= 0.0 {
        return Err(invalid("sample_weight", "样本权重总和必须为正有限数"));
    }
    let mean = y_sum / w_sum;
    if !mean.is_finite() {
        return Err(invalid("labels", "目标均值不是有限数"));
    }
    Ok(mean)
}

pub(crate) fn multioutput_error(rows: usize, outputs: usize) -> String {
    format!(
        "ValueError: y should be a 1d array, got an array of shape ({rows}, {outputs}) instead."
    )
}

pub(crate) const MISSING_X_ERROR: &str = "ValueError: Input X contains NaN.";
