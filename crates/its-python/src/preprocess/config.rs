//! 只翻译公开参数名。步骤的数值约束和是否允许在线执行由 SDK 判定。

use super::invalid;
use its_core::{Error, MemoryPermit, RunContext};
use its_preprocess::{CleanStep, Mode, Transform};
use serde::Deserialize;
use serde_json::{Map, Value};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Config {
    pub columns: Vec<String>,
    pub online: bool,
    name: String,
    options: Map<String, Value>,
}

#[derive(Deserialize)]
#[serde(tag = "method", rename_all = "lowercase", deny_unknown_fields)]
enum Average {
    Simple {
        window_size: usize,
    },
    Weighted {
        window_size: usize,
        weights: Option<Vec<f64>>,
    },
    Exponential {
        alpha: f64,
        adjust: bool,
    },
}

pub(super) struct Settings {
    pub mode: Mode,
    pub columns: Vec<String>,
    pub step: CleanStep,
    pub permit: MemoryPermit,
}

fn options_error(_: serde_json::Error) -> Error {
    invalid("options", "参数缺失、类型错误或含有未知参数")
}

impl Config {
    pub fn parse(ctx: &RunContext, config: &str) -> Result<Settings, Error> {
        // JSON 仅传递列名和配置，不经此处传输观测或缺失标记。
        let _decode = ctx.reserve(config.len().saturating_mul(32))?;
        let Self {
            columns,
            online,
            name,
            options,
        } = serde_json::from_str(config).map_err(options_error)?;
        let mode = if online { Mode::Online } else { Mode::Offline };
        let names = columns.iter().fold(0usize, |bytes, s| {
            bytes.saturating_add(s.len() + size_of::<String>())
        });
        let weight_count = if name == "smooth_moving_average"
            && options.get("method").and_then(Value::as_str) == Some("weighted")
        {
            options
                .get("window_size")
                .and_then(Value::as_u64)
                .unwrap_or_default() as usize
        } else {
            0
        };
        let permit = ctx.reserve(
            names
                .saturating_add(size_of::<CleanStep>())
                .saturating_add(weight_count.saturating_mul(size_of::<f64>())),
        )?;
        let step = match name.as_str() {
            "smooth_moving_average" => {
                let avg = serde_json::from_value(Value::Object(options)).map_err(options_error)?;
                CleanStep::Causal(match avg {
                    Average::Simple { window_size } => Transform::Simple {
                        window: window_size,
                    },
                    Average::Weighted {
                        window_size,
                        weights,
                    } => Transform::weighted(window_size, weights)?,
                    Average::Exponential { alpha, adjust } => {
                        Transform::Exponential { alpha, adjust }
                    }
                })
            }
            "series_difference" if options.get("order").and_then(Value::as_str) == Some("auto") => {
                CleanStep::Causal(Transform::AutoDifference)
            }
            id => {
                let variant = match id {
                    "impute_forward_fill" => "ForwardFill",
                    "series_difference" => "Difference",
                    "impute_linear" => "Linear",
                    "impute_spline" => "ImputeSpline",
                    "outlier_iqr" => "Iqr",
                    "outlier_zscore" => "ZScore",
                    "smooth_median" => "Median",
                    "smooth_quantile" => "Quantile",
                    "smooth_gaussian_kernel" => "GaussianKernel",
                    "smooth_loess" => "Loess",
                    "smooth_savgol" => "SavitzkyGolay",
                    "smooth_spline" => "SmoothSpline",
                    _ => return Err(invalid("name", "未知预处理名称")),
                };
                let tagged = Value::Object(Map::from_iter([(
                    variant.to_owned(),
                    Value::Object(options),
                )]));
                if matches!(id, "impute_forward_fill" | "series_difference") {
                    CleanStep::Causal(serde_json::from_value(tagged).map_err(options_error)?)
                } else {
                    serde_json::from_value(tagged).map_err(options_error)?
                }
            }
        };
        Ok(Settings {
            mode,
            columns,
            step,
            permit,
        })
    }
}
