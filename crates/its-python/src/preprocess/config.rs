//! 只翻译公开参数名。步骤的数值约束和是否允许在线执行由 SDK 判定。

use super::invalid;
use crate::{CancelToken, buffer, context::CopyProgress, error, scalar, text::Text};
use its_core::{Error, MemoryPermit, RunContext};
use its_preprocess::{CleanStep, Mode, Transform};
use pyo3::{
    prelude::*,
    types::{PyBool, PyDict, PyInt, PyList, PyString, PyTuple},
};
use serde::Deserialize;
use serde_json::{Map, Value};

#[pyfunction]
pub(super) fn check_preprocess_keywords(options: &Bound<'_, PyDict>) -> PyResult<()> {
    buffer::check_keywords(options, || {
        error(invalid("options", "参数名须为内建字符串"))
    })
}

fn bad_option() -> PyErr {
    error(invalid("options", "参数缺失、类型错误或含有未知参数"))
}

fn number(item: &Bound<'_, PyAny>, field: &str) -> PyResult<f64> {
    let bad = || {
        error(Error::new(
            "invalid_config",
            field,
            "its-python.preprocess",
            "参数必须为有限的 float64 数值，整数须能精确表示",
        ))
    };
    if item.is_instance_of::<PyBool>() {
        return Err(bad());
    }
    let value = scalar::float64(item, bad)?;
    if !value.is_finite() {
        return Err(bad());
    }
    Ok(value)
}

// 按内建布局冻结引用，不调用列表或元组子类的迭代器。数值只转换一次。
fn weights(
    value: &Bound<'_, PyAny>,
    ctx: &RunContext,
    copy: &mut CopyProgress<'_>,
) -> PyResult<(Vec<f64>, MemoryPermit)> {
    let list = value.cast::<PyList>().ok();
    let len = match list {
        Some(list) => list.len(),
        None => value.cast::<PyTuple>().map_err(|_| bad_option())?.len(),
    };
    // 权重直接移交 SDK，不让带标签的枚举解码再缓存一份序列。
    let refs = if list.is_some() {
        len.saturating_mul(size_of::<usize>())
    } else {
        0
    };
    let mut storage = ctx
        .reserve(len.saturating_mul(size_of::<f64>()).saturating_add(refs))
        .map_err(error)?;
    let _refs = storage.split_off(refs).map_err(error)?;
    let frozen;
    let items = if let Some(list) = list {
        frozen = list.to_tuple();
        copy.add(refs);
        &frozen
    } else {
        value.cast::<PyTuple>()?
    };
    let mut values = Vec::with_capacity(len);
    for (i, item) in items.iter().enumerate() {
        if i.is_multiple_of(4096) {
            ctx.check().map_err(error)?;
        }
        copy.push(&mut values, number(&item, "weights")?);
    }
    Ok((values, storage))
}

fn scalar_option(field: &str, value: &Bound<'_, PyAny>) -> PyResult<Value> {
    if value.is_none() {
        return Ok(Value::Null);
    }
    match field {
        "alpha" | "missing_threshold" | "smoothing_factor" | "iqr_factor" | "threshold"
        | "quantile" | "bandwidth" | "frac" | "delta" => number(value, field).map(Value::from),
        _ if value.is_instance_of::<PyBool>() => Ok(Value::Bool(value.extract()?)),
        _ if value.is_instance_of::<PyInt>() => value
            .extract::<u64>()
            .map(Value::from)
            .map_err(|_| bad_option()),
        _ if value.is_instance_of::<PyString>() => Ok(Value::String(Text::new(value)?.owned())),
        _ => Err(bad_option()),
    }
}

// 一次性调用省略 columns 时按字典槽位顺序取名；不构造 Python 列表，也不调用 __iter__。
fn inferred_columns(
    data: &Bound<'_, PyDict>,
    token: &CancelToken,
) -> PyResult<(Vec<String>, MemoryPermit)> {
    let ctx = &token.ctx;
    let mut bytes = data.len().saturating_mul(size_of::<String>());
    let permit = ctx.reserve(bytes).map_err(error)?;
    for (key, _) in data.iter() {
        ctx.check().map_err(error)?;
        if !key.is_exact_instance_of::<PyString>() {
            return Err(error(Error::new(
                "invalid_shape",
                "data",
                "its-python.preprocess",
                "列名须为内建字符串",
            )));
        }
        bytes = bytes.saturating_add(Text::new(&key)?.len());
    }
    let permit = ctx.resize(permit, bytes).map_err(error)?;
    let mut copy = token.copying("config_names");
    let mut columns = Vec::with_capacity(data.len());
    for (key, _) in data.iter() {
        ctx.check().map_err(error)?;
        let name = Text::new(&key)?.owned();
        copy.add(name.len());
        copy.push(&mut columns, name);
    }
    Ok((columns, permit))
}

pub(super) struct Config {
    columns: Vec<String>,
    online: bool,
    name: String,
    options: Map<String, Value>,
    weights: Option<Vec<f64>>,
    permit: MemoryPermit,
}

#[derive(Deserialize)]
#[serde(tag = "method", rename_all = "lowercase", deny_unknown_fields)]
enum Average {
    Simple { window_size: usize },
    Weighted { window_size: usize },
    Exponential { alpha: f64, adjust: bool },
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
    /// 直接接收列名和标量，不在 Python 构造一份无配额约束的完整配置文本。
    pub fn read(config: &Bound<'_, PyDict>, token: &CancelToken) -> PyResult<Self> {
        check_preprocess_keywords(config)?;
        let get = |name| config.get_item(name)?.ok_or_else(bad_option);
        if config.len() != 4 {
            return Err(bad_option());
        }
        let options = get("options")?
            .cast_into::<PyDict>()
            .map_err(|_| bad_option())?;
        check_preprocess_keywords(&options)?;
        let online = get("online")?.extract::<bool>().map_err(|_| bad_option())?;
        let name = get("name")?;
        let name = Text::new(&name).map_err(|_| bad_option())?;
        let (columns, mut permit) = if let Some(data) = config.get_item("data")? {
            inferred_columns(data.cast::<PyDict>()?, token)?
        } else {
            buffer::names(&get("columns")?, "columns", token)?
        };
        // 两张小映射（参数和带标签的步骤）按 B 树节点上界计费，字符串另算。
        let node = 11 * size_of::<(String, Value)>() + 14 * size_of::<usize>();
        let mut bytes = (2 + options.len() / 5)
            .saturating_mul(node)
            .saturating_add(name.len());
        for (key, value) in options.iter() {
            bytes = bytes.saturating_add(Text::new(&key)?.len());
            if value.is_instance_of::<PyString>() {
                bytes = bytes.saturating_add(Text::new(&value)?.len());
            }
        }
        let ctx = &token.ctx;
        permit
            .merge(ctx.reserve(bytes).map_err(error)?)
            .map_err(error)?;
        let mut copy = token.copying("preprocess_config");
        let name = name.owned();
        let mut params = Map::new();
        let mut supplied = None;
        copy.add(name.len());
        for (key, value) in options.iter() {
            let field = Text::new(&key)?.owned();
            copy.add(field.len());
            if field == "weights" {
                supplied = Some(value);
                continue;
            }
            let item = scalar_option(&field, &value)?;
            copy.add(match &item {
                Value::String(text) => text.len(),
                _ => size_of::<Value>(),
            });
            params.insert(field, item);
        }
        // 即使显式传 None，也只能由加权移动平均接收此字段。
        if supplied.is_some()
            && (name != "smooth_moving_average"
                || params.get("method").and_then(Value::as_str) != Some("weighted"))
        {
            return Err(bad_option());
        }
        let weights = if let Some(value) = supplied.filter(|value| !value.is_none()) {
            let (values, storage) = weights(&value, ctx, &mut copy)?;
            permit.merge(storage).map_err(error)?;
            Some(values)
        } else {
            None
        };
        Ok(Self {
            columns,
            online,
            name,
            options: params,
            weights,
            permit,
        })
    }

    pub fn parse(self, ctx: &RunContext) -> Result<Settings, Error> {
        let Self {
            columns,
            online,
            name,
            options,
            weights,
            permit: mut decode,
        } = self;
        let mode = if online { Mode::Online } else { Mode::Offline };
        let base = plan_bytes(ctx, &columns)?;
        let step = match name.as_str() {
            "smooth_moving_average" => {
                let avg = serde_json::from_value(Value::Object(options)).map_err(options_error)?;
                CleanStep::Causal(match avg {
                    Average::Simple { window_size } => Transform::Simple {
                        window: window_size,
                    },
                    Average::Weighted { window_size } => {
                        if weights.is_none() {
                            // 隐式权重在 SDK 展开窗口前取得额度。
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
