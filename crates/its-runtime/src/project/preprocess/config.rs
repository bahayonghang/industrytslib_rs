//! 只翻译项目入口和参数名。清洗参数、因果性和窗口约束交给 SDK。

use super::{Frame, exact_number, invalid};
use its_core::{Error, MemoryPermit, RunContext};
use its_preprocess::{CleanStep, Mode, Transform};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Map, Value, value::RawValue};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Constructor<'a> {
    pub time_column: String,
    #[serde(borrow)]
    missing_threshold: Option<&'a RawValue>,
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
    min_periods: Option<usize>,
}

fn parameters<T: DeserializeOwned>(
    options: Map<String, Value>,
    variant: Option<&str>,
) -> Result<T, Error> {
    let mut value = Value::Object(options);
    if let Some(tag) = variant {
        value = Value::Object(Map::from_iter([(tag.into(), value)]));
    }
    serde_path_to_error::deserialize(value).map_err(|e| {
        // SDK 的枚举标签由适配器添加，不是项目文件中的一级字段。
        let path = e.path().to_string();
        let field = match variant.and_then(|tag| path.strip_prefix(tag)) {
            Some("") => ".",
            Some(suffix) if suffix.starts_with('.') => &suffix[1..],
            _ => path.as_str(),
        };
        let key = crate::config::field_path(field.into(), &e.inner().to_string());
        invalid(
            format!("parameters.{key}"),
            "参数缺失、类型错误或含有未知参数",
        )
    })
}

fn from_raw<'a, T: Deserialize<'a>>(name: &str, raw: &'a RawValue) -> Result<T, Error> {
    serde_json::from_str(raw.get())
        .map_err(|_| invalid(format!("parameters.{name}"), "参数类型错误"))
}

pub(super) fn parameter_path(mut e: Error) -> Error {
    match e.field.as_str() {
        "mode" | "memory_bytes" => {}
        "missing_threshold" => e.field = "constructor.missing_threshold".into(),
        "window" => e.field = "parameters.window_size".into(),
        _ => e.field.insert_str(0, "parameters."),
    }
    e
}

fn moving_average(
    mut options: Map<String, Value>,
    raw_weights: Option<&RawValue>,
    ctx: &RunContext,
    permit: &mut MemoryPermit,
) -> Result<Transform, Error> {
    let method = options.remove("method");
    let method = method.as_ref().and_then(Value::as_str);
    if method == Some("exponential") {
        if raw_weights.is_some() {
            return Err(invalid("parameters.weights", "指数平均不接收窗口权重"));
        }
        return parameters(options, Some("Exponential"));
    }
    if !matches!(method, Some("simple" | "weighted")) {
        return Err(invalid("parameters.method", "不支持的移动平均方法"));
    }
    let window: Window = parameters(options, None)?;
    let weights: Option<Vec<&RawValue>> = raw_weights
        .map(|v| from_raw("weights", v))
        .transpose()?
        .flatten();
    if window.center {
        return Err(invalid("parameters.center", "移动平均不支持居中窗口"));
    }
    if window.min_periods.is_some() {
        return Err(invalid("parameters.min_periods", "移动平均只支持完整窗口"));
    }
    if window.window_size == 0 {
        return Err(invalid("parameters.window_size", "窗口长度必须大于零"));
    }
    match method {
        Some("simple") if weights.is_none() => Ok(Transform::Simple {
            window: window.window_size,
        }),
        Some("weighted") => {
            if weights
                .as_ref()
                .is_some_and(|w| w.len() != window.window_size)
            {
                return Err(invalid("parameters.weights", "权重个数与窗口长度不匹配"));
            }
            // 省略显式权重时 SDK 按窗宽创建默认向量，不能只按输入文件大小计费。
            permit.merge(ctx.reserve(window.window_size.saturating_mul(size_of::<f64>()))?)?;
            let weights = if let Some(values) = weights {
                let mut weights = Vec::with_capacity(values.len());
                for chunk in values.chunks(1024) {
                    ctx.check()?;
                    for value in chunk {
                        weights.push(exact_number(
                            || format!("parameters.weights[{}]", weights.len()),
                            value,
                        )?);
                    }
                }
                Some(weights)
            } else {
                None
            };
            Transform::weighted(window.window_size, weights).map_err(parameter_path)
        }
        _ => Err(invalid("parameters.weights", "简单移动平均不接收权重")),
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
    frame: &mut Frame<'_>,
    ctx: &RunContext,
    permit: &mut MemoryPermit,
) -> Result<(Vec<String>, CleanStep), Error> {
    let (expected, variant) = entry(id).ok_or_else(|| invalid("id", "不支持的预处理规范 ID"))?;
    let actual = frame
        .entrypoint
        .strip_prefix("industrytslib.utils.ts_process.");
    if variant == "Difference" && actual == Some("stationarity.DifferenceProcessor.auto_difference")
    {
        return Err(Error::new(
            "unsupported_preprocess",
            "entrypoint",
            "its-runtime.preprocess",
            "不支持自动定阶入口",
        ));
    }
    if actual != Some(expected) {
        return Err(invalid("entrypoint", "预处理规范 ID 与入口不匹配"));
    }
    let mut raw = std::mem::take(&mut frame.parameters);
    let selected = from_raw(
        "columns",
        raw.remove("columns")
            .ok_or_else(|| invalid("parameters.columns", "缺少所选列"))?,
    )?;
    if matches!(variant, "ForwardFill" | "Difference" | "Average") && frame.mode != Mode::Online {
        return Err(invalid("mode", "增量变换要求在线模式"));
    }
    let threshold = frame
        .constructor
        .0
        .missing_threshold
        .map(|value| exact_number(|| "constructor.missing_threshold".into(), value))
        .transpose()?;
    if raw.contains_key("missing_threshold") {
        return Err(invalid(
            "parameters.missing_threshold",
            "缺失比例须在构造参数中指定",
        ));
    }
    if threshold.is_some() != matches!(variant, "ForwardFill" | "Linear" | "ImputeSpline") {
        return Err(invalid(
            "constructor.missing_threshold",
            "仅填补和插值构造参数须指定缺失比例",
        ));
    }
    let weights = if variant == "Average" {
        raw.remove("weights")
    } else {
        None
    };
    // 列名和权重是仅有的数组。其余参数只接受标量，不能让对象伪装成数字。
    let mut options = Map::new();
    for (name, value) in raw {
        let parsed = match name.as_str() {
            "smoothing_factor" if value.get() == "null" => Value::Null,
            "alpha" | "smoothing_factor" | "threshold" | "iqr_factor" | "frac" | "delta"
            | "quantile" | "bandwidth" => {
                Value::from(exact_number(|| format!("parameters.{name}"), value)?)
            }
            _ if value.get().starts_with(['{', '[']) => {
                return Err(invalid(format!("parameters.{name}"), "需要标量参数"));
            }
            _ => from_raw(&name, value)?,
        };
        options.insert(name, parsed);
    }
    let step = match variant {
        "ForwardFill" => {
            if threshold != Some(1.) {
                return Err(invalid(
                    "constructor.missing_threshold",
                    "在线前填不能依赖整列缺失率",
                ));
            }
            CleanStep::Causal(parameters(options, Some(variant))?)
        }
        "Difference" => {
            if options.get("order").and_then(Value::as_str) == Some("auto") {
                CleanStep::Causal(Transform::AutoDifference)
            } else {
                let diff: Difference = parameters(options, None)?;
                CleanStep::Causal(Transform::Difference {
                    order: diff.order,
                    seasonal_periods: diff.seasonal.then_some(diff.seasonal_periods),
                })
            }
        }
        "Average" => CleanStep::Causal(moving_average(options, weights, ctx, permit)?),
        _ => {
            if let Some(value) = threshold {
                options.insert("missing_threshold".into(), Value::from(value));
            }
            parameters(options, Some(variant))?
        }
    };
    Ok((selected, step))
}
