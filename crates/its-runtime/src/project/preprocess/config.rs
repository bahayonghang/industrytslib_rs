//! 只翻译项目入口和参数名。清洗参数、因果性和窗口约束交给 SDK。

use super::{Frame, exact_number, invalid};
use its_core::{Error, MemoryPermit, RunContext};
use its_preprocess::{CleanStep, Mode, Transform};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Map, Number, Value};
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Constructor {
    pub time_column: String,
    missing_threshold: Option<Number>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Difference {
    order: usize,
    seasonal: bool,
    seasonal_periods: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Window {
    window_size: usize,
    center: bool,
    weights: Option<Vec<Number>>,
    min_periods: Option<usize>,
}

fn parameters<T: DeserializeOwned>(value: Value) -> Result<T, Error> {
    serde_json::from_value(value)
        .map_err(|_| invalid("parameters", "参数缺失、类型错误或含有未知参数"))
}

fn tagged(variant: &str, options: BTreeMap<String, Value>) -> Value {
    let fields = Value::Object(Map::from_iter(options));
    Value::Object(Map::from_iter([(variant.into(), fields)]))
}

fn moving_average(
    mut options: BTreeMap<String, Value>,
    ctx: &RunContext,
    permit: &mut MemoryPermit,
) -> Result<Transform, Error> {
    let method = options.remove("method");
    let method = method.as_ref().and_then(Value::as_str);
    if method == Some("exponential") {
        return parameters(tagged("Exponential", options));
    }
    let window: Window = parameters(Value::Object(Map::from_iter(options)))?;
    if window.center || window.min_periods.is_some() {
        return Err(invalid("window_size", "移动平均只支持非居中完整窗口"));
    }
    match method {
        Some("simple") if window.weights.is_none() => Ok(Transform::Simple {
            window: window.window_size,
        }),
        Some("weighted") => {
            if window
                .weights
                .as_ref()
                .is_some_and(|w| w.len() != window.window_size)
            {
                return Err(invalid("weights", "权重个数与窗口长度不匹配"));
            }
            // 省略显式权重时 SDK 按窗宽创建默认向量，不能只按输入文件大小计费。
            permit.merge(ctx.reserve(window.window_size.saturating_mul(size_of::<f64>()))?)?;
            let weights = if let Some(values) = window.weights {
                let mut weights = Vec::with_capacity(values.len());
                for chunk in values.chunks(1024) {
                    ctx.check()?;
                    for value in chunk {
                        weights.push(exact_number(value)?);
                    }
                }
                Some(weights)
            } else {
                None
            };
            Transform::weighted(window.window_size, weights)
        }
        _ => Err(invalid("method", "移动平均方法与参数不匹配")),
    }
}

/// 项目校验和输入解析共享同一张规范 ID、完整入口及 SDK 步骤对照表。
pub(super) fn entry(id: &str) -> Option<(&'static str, &'static str)> {
    Some(match id.strip_prefix("direct:preprocess:")? {
        "impute_forward_fill" => (
            "missing_values.ForwardFillHandler.handle_missing_values",
            "ForwardFill",
        ),
        "series_difference" => ("stationarity.DifferenceProcessor.difference", "Difference"),
        "smooth_moving_average" => ("smoothing.MovingAverageSmoothing.smooth", "Average"),
        "impute_linear" => (
            "missing_values.LinearInterpolationHandler.handle_missing_values",
            "Linear",
        ),
        "impute_spline" => (
            "missing_values.SplineInterpolationHandler.handle_missing_values",
            "ImputeSpline",
        ),
        "outlier_iqr" => ("outliers.IQROutlierDetector.detect", "Iqr"),
        "outlier_zscore" => ("outliers.ZScoreOutlierDetector.detect", "ZScore"),
        "smooth_median" => ("smoothing.MedianSmoothing.smooth", "Median"),
        "smooth_quantile" => ("smoothing.QuantileSmoothing.smooth", "Quantile"),
        "smooth_gaussian_kernel" => ("smoothing.GaussianKernelSmoothing.smooth", "GaussianKernel"),
        "smooth_loess" => ("smoothing.LOESSSmoothing.smooth", "Loess"),
        "smooth_savgol" => ("smoothing.SavitzkyGolaySmoothing.smooth", "SavitzkyGolay"),
        "smooth_spline" => ("smoothing.SplineSmoothing.smooth", "SmoothSpline"),
        _ => return None,
    })
}

pub(super) fn parse(
    id: &str,
    frame: &mut Frame,
    ctx: &RunContext,
    permit: &mut MemoryPermit,
) -> Result<(Vec<String>, CleanStep), Error> {
    let mut options = std::mem::take(&mut frame.parameters);
    let selected = parameters(
        options
            .remove("columns")
            .ok_or_else(|| invalid("columns", "缺少所选列"))?,
    )?;
    let (expected, variant) = entry(id).ok_or_else(|| invalid("id", "不支持的预处理规范 ID"))?;
    let actual = frame
        .entrypoint
        .strip_prefix("industrytslib.utils.ts_process.");
    let auto = variant == "Difference"
        && actual == Some("stationarity.DifferenceProcessor.auto_difference");
    if actual != Some(expected) && !auto {
        return Err(invalid("entrypoint", "预处理规范 ID 与入口不匹配"));
    }
    if matches!(variant, "ForwardFill" | "Difference" | "Average") && frame.mode != Mode::Online {
        return Err(invalid("mode", "增量变换要求在线模式"));
    }
    let threshold = frame
        .constructor
        .0
        .missing_threshold
        .as_ref()
        .map(exact_number)
        .transpose()?;
    if options.contains_key("missing_threshold")
        || threshold.is_some() != matches!(variant, "ForwardFill" | "Linear" | "ImputeSpline")
    {
        return Err(invalid(
            "missing_threshold",
            "仅填补和插值构造参数须指定缺失比例",
        ));
    }
    for (name, value) in &options {
        if matches!(
            name.as_str(),
            "alpha"
                | "smoothing_factor"
                | "threshold"
                | "iqr_factor"
                | "frac"
                | "delta"
                | "quantile"
                | "bandwidth"
        ) && let Value::Number(number) = value
        {
            exact_number(number)?;
        }
    }
    let step = match variant {
        "ForwardFill" => {
            if threshold != Some(1.) {
                return Err(invalid("missing_threshold", "在线前填不能依赖整列缺失率"));
            }
            CleanStep::Causal(parameters(tagged(variant, options))?)
        }
        "Difference" => {
            if auto || options.get("order").and_then(Value::as_str) == Some("auto") {
                CleanStep::Causal(Transform::AutoDifference)
            } else {
                let diff: Difference = parameters(Value::Object(Map::from_iter(options)))?;
                CleanStep::Causal(Transform::Difference {
                    order: diff.order,
                    seasonal_periods: diff.seasonal.then_some(diff.seasonal_periods),
                })
            }
        }
        "Average" => CleanStep::Causal(moving_average(options, ctx, permit)?),
        _ => {
            if let Some(value) = threshold {
                options.insert("missing_threshold".into(), Value::from(value));
            }
            parameters(tagged(variant, options))?
        }
    };
    Ok((selected, step))
}
