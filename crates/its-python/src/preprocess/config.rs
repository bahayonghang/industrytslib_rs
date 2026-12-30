//! 只翻译公开参数名。步骤的数值约束和是否允许在线执行由 SDK 判定。

use super::invalid;
use crate::{error, scalar};
use its_core::{Error, MemoryPermit, RunContext};
use its_preprocess::{CleanStep, Mode, Transform};
use pyo3::{
    prelude::*,
    types::{PyDict, PyInt, PyList, PyTuple},
};
use serde::Deserialize;
use serde_json::{Map, Value};

/// 列表和元组子类的迭代器可在第一次校验后改写内容。按内建布局冻结引用，
/// JSON 编码和精度校验只遍历同一个普通元组，原本不可变的普通元组无需复制。
fn freeze_weights<'py>(
    options: &Bound<'py, PyDict>,
    ctx: &RunContext,
) -> PyResult<Option<(Bound<'py, PyTuple>, MemoryPermit)>> {
    let Some(value) = options.get_item("weights")? else {
        return Ok(None);
    };
    let reserve = |len: usize| {
        ctx.reserve(len.saturating_mul(size_of::<usize>()))
            .map_err(error)
    };
    if let Ok(list) = value.cast::<PyList>() {
        let permit = reserve(list.len())?;
        return Ok(Some((list.to_tuple(), permit)));
    }
    if !value.is_exact_instance_of::<PyTuple>()
        && let Ok(tuple) = value.cast::<PyTuple>()
    {
        let permit = reserve(tuple.len())?;
        return Ok(Some((tuple.get_slice(0, tuple.len()), permit)));
    }
    Ok(None)
}

/// 在 JSON 解码器可能把任意精度整数舍入之前检查原始实参。窗口和阶数等整数参数不转浮点。
pub(super) fn encode<'py>(
    config: &Bound<'py, PyDict>,
    ctx: &RunContext,
) -> PyResult<Bound<'py, PyAny>> {
    let options = config
        .get_item("options")?
        .ok_or_else(|| error(invalid("options", "缺少步骤参数")))?
        .cast_into::<PyDict>()?;
    let weights = freeze_weights(&options, ctx)?;
    let (updated, params);
    let (config, options) = if let Some((snapshot, _)) = &weights {
        params = options.copy()?;
        params.set_item("weights", snapshot)?;
        updated = config.copy()?;
        updated.set_item("options", &params)?;
        (&updated, &params)
    } else {
        (config, &options)
    };
    for (key, value) in options.iter() {
        let field = key.extract::<&str>()?;
        let check = |item: &Bound<'_, PyAny>| -> PyResult<()> {
            if item.is_instance_of::<PyInt>() {
                // JSON 写入 int 子类的内建整数值，不调用它自定义的 __float__。
                let integer;
                let item = if item.is_exact_instance_of::<PyInt>() {
                    item
                } else {
                    integer = item
                        .py()
                        .get_type::<PyInt>()
                        .call_method1("__index__", (item,))?;
                    &integer
                };
                scalar::float64(item, || {
                    error(Error::new(
                        "invalid_config",
                        field,
                        "its-python.preprocess",
                        "整数不能无损表示为 float64",
                    ))
                })?;
            }
            Ok(())
        };
        match field {
            "weights" if value.is_instance_of::<PyTuple>() => {
                for (i, item) in value.cast::<PyTuple>()?.iter().enumerate() {
                    if i.is_multiple_of(4096) {
                        ctx.check().map_err(error)?;
                    }
                    check(&item)?;
                }
            }
            "alpha" | "missing_threshold" | "smoothing_factor" | "iqr_factor" | "threshold"
            | "quantile" | "bandwidth" | "frac" | "delta" => check(&value)?,
            _ => {}
        }
    }
    let py = config.py();
    let kwargs = PyDict::new(py);
    kwargs.set_item("ensure_ascii", false)?;
    kwargs.set_item("separators", (",", ":"))?;
    py.import("json")?
        .call_method("dumps", (config,), Some(&kwargs))
}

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

// 计划只持有一步。列头、列名缓冲区和权重均按分配容量计费，而不是按已写入长度。
pub(super) fn plan_bytes(ctx: &RunContext, columns: &Vec<String>) -> Result<usize, Error> {
    let mut bytes = size_of::<CleanStep>() + columns.capacity() * size_of::<String>();
    for chunk in columns.chunks(1024) {
        ctx.check()?;
        bytes += chunk.iter().map(String::capacity).sum::<usize>();
    }
    Ok(bytes)
}

pub(super) fn weight_bytes(step: &CleanStep) -> usize {
    match step {
        CleanStep::Causal(Transform::Weighted { weights }) => weights.capacity() * size_of::<f64>(),
        _ => 0,
    }
}

impl Config {
    pub fn parse(ctx: &RunContext, config: &str) -> Result<Settings, Error> {
        // JSON 仅传递列名和配置，不经此处传输观测或缺失标记。
        let mut decode = ctx.reserve(config.len().saturating_mul(32))?;
        let Self {
            columns,
            online,
            name,
            options,
        } = serde_json::from_str(config).map_err(options_error)?;
        let mode = if online { Mode::Online } else { Mode::Offline };
        let base = plan_bytes(ctx, &columns)?;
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
                    } => {
                        if weights.is_none() {
                            // 隐式权重没有出现在 JSON 中，须在 SDK 展开窗口前取得额度。
                            let bytes = window_size.saturating_mul(size_of::<f64>());
                            decode = ctx.resize(decode, base.saturating_add(bytes))?;
                        }
                        Transform::weighted(window_size, weights)?
                    }
                    Average::Exponential { alpha, adjust } => {
                        Transform::Exponential { alpha, adjust }
                    }
                })
            }
            "series_difference" if options.get("order").and_then(Value::as_str) == Some("auto") => {
                drop(options);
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
        drop(name);
        let permit = ctx.resize(decode, base + weight_bytes(&step))?;
        Ok(Settings {
            mode,
            columns,
            step,
            permit,
        })
    }
}
