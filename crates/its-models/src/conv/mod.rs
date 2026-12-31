//! 卷积、时序分类与多输出卷积预测模型族（Issue #17）。
//!
//! 规范 ID 与别名边界：
//! - `time_series:soft_sensor:CNN`：Conv1d(k=3, p=0) -> ReLU -> LSTM(随机/显式 h0,c0) -> FC -> Dropout -> 末步；保留未用 `dense`；
//! - `time_series:classification:CNN1D`：堆叠 Conv1d -> ReLU -> BatchNorm1d -> AdaptiveAvgPool1d(1) -> Flatten -> Dropout -> Linear；
//! - `time_series:forecasting:Forecasting_TCN`：不转置直接将 `[B, seq_len, enc_in]` 输入因果膨胀 `TemporalBlock`（首层通道为 `seq_len`），按五任务分发；
//! - `time_series:soft_sensor:TCN`：裸别名 `"TCN"` 唯一归属此处，转置为 `[B, F, L]`，核宽 2，支持单/多输出。

use std::collections::BTreeMap;
use std::fmt;

use candle_core::{Device, Tensor};
use its_core::Error;
use its_nn::batch_norm::{BatchNorm1d, BatchNormState};
use its_nn::conv::{TemporalBlock, adaptive_avg_pool1d_1, conv1d_f32};
pub use its_nn::conv::{cross_entropy_mean, mask_from_bool_2d};
use its_nn::recurrent::{
    LstmConfig, LstmLayer, apply_dropout, check_finite, into_leaf_map, linear_forward,
};
pub use its_nn::recurrent::{LstmState, NamedTensors, mask_from_bool_3d};
use serde::{Deserialize, Serialize};

pub mod classification;
pub mod package;

pub const CNN_ID: &str = "time_series:soft_sensor:CNN";
pub const CNN1D_ID: &str = "time_series:classification:CNN1D";
pub const FORECASTING_TCN_ID: &str = "time_series:forecasting:Forecasting_TCN";
pub const SOFT_SENSOR_TCN_ID: &str = "time_series:soft_sensor:TCN";

const FORECASTING_TASKS: &[&str] = &[
    "short_term_forecast",
    "long_term_forecast",
    "classification",
    "imputation",
    "anomaly_detection",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConvModelKind {
    Cnn,
    Cnn1d,
    ForecastingTcn,
    SoftSensorTcn,
}

impl ConvModelKind {
    pub fn id(self) -> &'static str {
        match self {
            Self::Cnn => CNN_ID,
            Self::Cnn1d => CNN1D_ID,
            Self::ForecastingTcn => FORECASTING_TCN_ID,
            Self::SoftSensorTcn => SOFT_SENSOR_TCN_ID,
        }
    }

    pub fn category(self) -> &'static str {
        match self {
            Self::Cnn | Self::SoftSensorTcn => "soft_sensor",
            Self::Cnn1d => "classification",
            Self::ForecastingTcn => "forecasting",
        }
    }

    pub fn canonical_name(self) -> &'static str {
        match self {
            Self::Cnn => "CNN",
            Self::Cnn1d => "CNN1D",
            Self::ForecastingTcn => "Forecasting_TCN",
            Self::SoftSensorTcn => "TCN",
        }
    }

    pub fn implementation(self) -> &'static str {
        match self {
            Self::Cnn => "CNN",
            Self::Cnn1d => "CNN1D",
            Self::ForecastingTcn | Self::SoftSensorTcn => "TCN",
        }
    }
}

pub fn resolve_conv_model(name: &str) -> Result<ConvModelKind, ConvError> {
    match name {
        "CNN" | CNN_ID => Ok(ConvModelKind::Cnn),
        "CNN1D" | CNN1D_ID => Ok(ConvModelKind::Cnn1d),
        "Forecasting_TCN" | FORECASTING_TCN_ID => Ok(ConvModelKind::ForecastingTcn),
        "TCN" | SOFT_SENSOR_TCN_ID => Ok(ConvModelKind::SoftSensorTcn),
        _ => Err(ConvError::new(
            ConvErrorKind::InvalidConfig,
            "name",
            name,
            format!("未知卷积模型名：{name}"),
        )),
    }
}

pub fn resolve_conv_model_for_category(
    name: &str,
    category: &str,
) -> Result<ConvModelKind, ConvError> {
    let kind = resolve_conv_model(name)?;
    if kind.category() != category {
        return Err(ConvError::new(
            ConvErrorKind::WrongCategory,
            "category",
            kind.id(),
            format!(
                "模型 {name} 归属 {}，不能用于类别 {category}",
                kind.category()
            ),
        ));
    }
    Ok(kind)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvErrorKind {
    WrongTaskValue,
    WrongCategory,
    Width,
    IncompatibleCheckpoint,
    InvalidConfig,
    Tensor,
    Io,
}

#[derive(Debug, Clone)]
pub struct ConvError {
    pub kind: ConvErrorKind,
    pub field: String,
    pub origin: String,
    pub message: String,
    pub core_code: Option<&'static str>,
}

impl ConvError {
    pub fn new(
        kind: ConvErrorKind,
        field: impl Into<String>,
        origin: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            field: field.into(),
            origin: origin.into(),
            message: message.into(),
            core_code: None,
        }
    }

    pub fn python_error_name(&self) -> &'static str {
        match self.kind {
            ConvErrorKind::WrongTaskValue | ConvErrorKind::InvalidConfig => "ValueError",
            ConvErrorKind::WrongCategory => "TypeError",
            ConvErrorKind::Width
            | ConvErrorKind::IncompatibleCheckpoint
            | ConvErrorKind::Tensor => "RuntimeError",
            ConvErrorKind::Io => "OSError",
        }
    }

    pub fn to_its_error(&self) -> Error {
        let code = self.core_code.unwrap_or(match self.kind {
            ConvErrorKind::WrongTaskValue | ConvErrorKind::WrongCategory => "invalid_task",
            ConvErrorKind::Width => "invalid_input",
            ConvErrorKind::IncompatibleCheckpoint => "invalid_package",
            ConvErrorKind::InvalidConfig => "invalid_config",
            ConvErrorKind::Tensor => "tensor_error",
            ConvErrorKind::Io => "io_error",
        });
        Error::new(code, &self.field, &self.origin, &self.message)
    }
}

impl fmt::Display for ConvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({}): {}",
            self.python_error_name(),
            self.field,
            self.message
        )
    }
}

impl std::error::Error for ConvError {}

impl From<Error> for ConvError {
    fn from(err: Error) -> Self {
        let kind = match err.code {
            "invalid_package" => ConvErrorKind::IncompatibleCheckpoint,
            "invalid_input" => ConvErrorKind::Width,
            "invalid_config" => ConvErrorKind::InvalidConfig,
            _ => ConvErrorKind::Tensor,
        };
        let mut out = Self::new(kind, err.field, err.origin, err.reason);
        out.core_code = Some(err.code);
        out
    }
}

fn c_err(origin: &str, err: candle_core::Error) -> ConvError {
    ConvError::new(ConvErrorKind::Tensor, "tensor", origin, err.to_string())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CnnConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub output_size: usize,
    #[serde(default)]
    pub dropout_rate: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cnn1dConfig {
    pub enc_in: usize,
    pub channels: Vec<usize>,
    pub kernel_size: usize,
    pub num_class: usize,
    #[serde(default)]
    pub dropout: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForecastingTcnConfig {
    pub task_name: String,
    pub seq_len: usize,
    pub pred_len: usize,
    pub enc_in: usize,
    pub e_layers: usize,
    pub moving_avg: usize,
    #[serde(default)]
    pub dropout: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_class: Option<usize>,
}

impl ForecastingTcnConfig {
    pub fn effective_pred_len(&self) -> usize {
        if matches!(
            self.task_name.as_str(),
            "classification" | "imputation" | "anomaly_detection"
        ) {
            self.seq_len
        } else {
            self.pred_len
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SoftSensorTcnConfig {
    pub in_channels: usize,
    pub num_channels: Vec<usize>,
    pub out_size: usize,
    #[serde(default)]
    pub dropout_rate: f32,
    #[serde(default)]
    pub importance: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ConvConfig {
    Cnn(CnnConfig),
    Cnn1d(Cnn1dConfig),
    ForecastingTcn(ForecastingTcnConfig),
    SoftSensorTcn(SoftSensorTcnConfig),
}

impl ConvConfig {
    pub fn channel_count(&self) -> usize {
        match self {
            Self::Cnn(c) => c.in_channels,
            Self::Cnn1d(c) => c.enc_in,
            Self::ForecastingTcn(c) => c.enc_in,
            Self::SoftSensorTcn(c) => c.in_channels,
        }
    }
}

fn require_tensor(
    map: &NamedTensors,
    key: &str,
    expected: &[usize],
    origin: &str,
) -> Result<Tensor, ConvError> {
    let Some(t) = map.get(key) else {
        return Err(ConvError::new(
            ConvErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            format!("缺少参数或缓冲区：{key}"),
        ));
    };
    if t.dims() != expected {
        return Err(ConvError::new(
            ConvErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            format!("形状不符：期望 {expected:?}，收到 {:?}", t.dims()),
        ));
    }
    check_finite(t, key).map_err(|e| c_err(origin, e))?;
    Ok(t.clone())
}

fn verify_exact_keys(
    actual: &NamedTensors,
    expected: &[String],
    origin: &str,
) -> Result<(), ConvError> {
    for k in expected {
        if !actual.contains_key(k) {
            return Err(ConvError::new(
                ConvErrorKind::IncompatibleCheckpoint,
                k,
                origin,
                format!("缺少参数或缓冲区：{k}"),
            ));
        }
    }
    for k in actual.keys() {
        if !expected.iter().any(|e| e == k) {
            return Err(ConvError::new(
                ConvErrorKind::IncompatibleCheckpoint,
                k,
                origin,
                format!("存在未预期参数或缓冲区：{k}"),
            ));
        }
    }
    Ok(())
}

/// 校验并剔除 PyTorch `TemporalBlock` 因 `self.conv1`/`self.net[0]` 双重注册产生的 `.net.{0,4}.*` 别名键。
fn deduplicate_tcn_aliases(
    raw: NamedTensors,
    prefix: &str,
    num_levels: usize,
    origin: &str,
) -> Result<NamedTensors, ConvError> {
    let mut out = raw;
    for i in 0..num_levels {
        for (conv_name, net_idx) in [("conv1", 0usize), ("conv2", 4usize)] {
            for suffix in [
                "bias",
                "parametrizations.weight.original0",
                "parametrizations.weight.original1",
            ] {
                let alias_key = format!("{prefix}.{i}.net.{net_idx}.{suffix}");
                let canon_key = format!("{prefix}.{i}.{conv_name}.{suffix}");
                if let Some(alias_t) = out.remove(&alias_key) {
                    let Some(canon_t) = out.get(&canon_key) else {
                        return Err(ConvError::new(
                            ConvErrorKind::IncompatibleCheckpoint,
                            canon_key,
                            origin,
                            format!("存在别名键 {alias_key} 但缺少规范键"),
                        ));
                    };
                    if alias_t.dims() != canon_t.dims() {
                        return Err(ConvError::new(
                            ConvErrorKind::IncompatibleCheckpoint,
                            alias_key,
                            origin,
                            "别名键与规范键形状不一致",
                        ));
                    }
                    let a_vals = alias_t
                        .flatten_all()
                        .and_then(|t| t.to_vec1::<f32>())
                        .map_err(|e| c_err(origin, e))?;
                    let c_vals = canon_t
                        .flatten_all()
                        .and_then(|t| t.to_vec1::<f32>())
                        .map_err(|e| c_err(origin, e))?;
                    if a_vals != c_vals {
                        return Err(ConvError::new(
                            ConvErrorKind::IncompatibleCheckpoint,
                            alias_key,
                            origin,
                            "别名键与规范键数值不一致",
                        ));
                    }
                }
            }
        }
    }
    Ok(out)
}

fn load_temporal_blocks(
    leaves: &NamedTensors,
    prefix: &str,
    in_first: usize,
    channels: &[usize],
    kernel_size: usize,
    dropout: f32,
    origin: &str,
) -> Result<(Vec<TemporalBlock>, Vec<String>), ConvError> {
    let mut blocks = Vec::with_capacity(channels.len());
    let mut expected_keys = Vec::new();
    for (i, &out_c) in channels.iter().enumerate() {
        let in_c = if i == 0 { in_first } else { channels[i - 1] };
        let dilation = 1usize << i;
        let padding = (kernel_size - 1) * dilation;
        let load_wn = |conv_name: &str, ic: usize, oc: usize, keys: &mut Vec<String>| {
            let k_b = format!("{prefix}.{i}.{conv_name}.bias");
            let k_g = format!("{prefix}.{i}.{conv_name}.parametrizations.weight.original0");
            let k_v = format!("{prefix}.{i}.{conv_name}.parametrizations.weight.original1");
            keys.push(k_b.clone());
            keys.push(k_g.clone());
            keys.push(k_v.clone());
            Ok::<_, ConvError>((
                require_tensor(leaves, &k_g, &[oc, 1, 1], origin)?,
                require_tensor(leaves, &k_v, &[oc, ic, kernel_size], origin)?,
                require_tensor(leaves, &k_b, &[oc], origin)?,
            ))
        };
        let (c1g, c1v, c1b) = load_wn("conv1", in_c, out_c, &mut expected_keys)?;
        let (c2g, c2v, c2b) = load_wn("conv2", out_c, out_c, &mut expected_keys)?;
        let downsample = if in_c != out_c {
            let kw = format!("{prefix}.{i}.downsample.weight");
            let kb = format!("{prefix}.{i}.downsample.bias");
            expected_keys.push(kw.clone());
            expected_keys.push(kb.clone());
            Some((
                require_tensor(leaves, &kw, &[out_c, in_c, 1], origin)?,
                require_tensor(leaves, &kb, &[out_c], origin)?,
            ))
        } else {
            None
        };
        blocks.push(TemporalBlock {
            conv1_g: c1g,
            conv1_v: c1v,
            conv1_bias: c1b,
            conv2_g: c2g,
            conv2_v: c2v,
            conv2_bias: c2b,
            downsample,
            padding,
            dilation,
            dropout,
        });
    }
    Ok((blocks, expected_keys))
}

fn collect_temporal_block_params(blocks: &[TemporalBlock], prefix: &str, out: &mut NamedTensors) {
    for (i, b) in blocks.iter().enumerate() {
        out.insert(
            format!("{prefix}.{i}.conv1.parametrizations.weight.original0"),
            b.conv1_g.clone(),
        );
        out.insert(
            format!("{prefix}.{i}.conv1.parametrizations.weight.original1"),
            b.conv1_v.clone(),
        );
        out.insert(format!("{prefix}.{i}.conv1.bias"), b.conv1_bias.clone());
        out.insert(
            format!("{prefix}.{i}.conv2.parametrizations.weight.original0"),
            b.conv2_g.clone(),
        );
        out.insert(
            format!("{prefix}.{i}.conv2.parametrizations.weight.original1"),
            b.conv2_v.clone(),
        );
        out.insert(format!("{prefix}.{i}.conv2.bias"), b.conv2_bias.clone());
        if let Some((dw, db)) = &b.downsample {
            out.insert(format!("{prefix}.{i}.downsample.weight"), dw.clone());
            out.insert(format!("{prefix}.{i}.downsample.bias"), db.clone());
        }
    }
}

/// 软测量 `CNN` 前向明细输出（供参考对照验证卷积输出与 LSTM 状态）。
pub struct CnnDetail {
    pub pred: Tensor,
    pub conv_output: Tensor,
    pub lstm_sequence: Tensor,
    pub lstm_hidden: Tensor,
    pub lstm_cell: Tensor,
}

#[derive(Clone)]
pub struct CnnModel {
    config: CnnConfig,
    conv_weight: Tensor,
    conv_bias: Tensor,
    lstm: LstmLayer,
    fc_weight: Tensor,
    fc_bias: Tensor,
    parameters: NamedTensors,
}

#[derive(Clone)]
struct Cnn1dBlock {
    conv_weight: Tensor,
    conv_bias: Tensor,
    bn: BatchNorm1d,
}

#[derive(Clone)]
pub struct Cnn1dModel {
    config: Cnn1dConfig,
    blocks: Vec<Cnn1dBlock>,
    classifier_weight: Tensor,
    classifier_bias: Tensor,
    parameters: NamedTensors,
}

#[derive(Clone)]
pub struct ForecastingTcnModel {
    config: ForecastingTcnConfig,
    blocks: Vec<TemporalBlock>,
    projection: Option<(Tensor, Tensor)>,
    parameters: NamedTensors,
}

#[derive(Clone)]
pub struct SoftSensorTcnModel {
    config: SoftSensorTcnConfig,
    blocks: Vec<TemporalBlock>,
    out_proj_weight: Tensor,
    out_proj_bias: Tensor,
    parameters: NamedTensors,
}

#[derive(Clone)]
pub enum ConvModel {
    Cnn(CnnModel),
    Cnn1d(Cnn1dModel),
    ForecastingTcn(ForecastingTcnModel),
    SoftSensorTcn(SoftSensorTcnModel),
}

impl ConvModel {
    pub fn kind(&self) -> ConvModelKind {
        match self {
            Self::Cnn(_) => ConvModelKind::Cnn,
            Self::Cnn1d(_) => ConvModelKind::Cnn1d,
            Self::ForecastingTcn(_) => ConvModelKind::ForecastingTcn,
            Self::SoftSensorTcn(_) => ConvModelKind::SoftSensorTcn,
        }
    }

    pub fn config(&self) -> ConvConfig {
        match self {
            Self::Cnn(m) => ConvConfig::Cnn(m.config.clone()),
            Self::Cnn1d(m) => ConvConfig::Cnn1d(m.config.clone()),
            Self::ForecastingTcn(m) => ConvConfig::ForecastingTcn(m.config.clone()),
            Self::SoftSensorTcn(m) => ConvConfig::SoftSensorTcn(m.config.clone()),
        }
    }

    pub fn named_parameters(&self) -> NamedTensors {
        match self {
            Self::Cnn(m) => m.parameters.clone(),
            Self::Cnn1d(m) => m.parameters.clone(),
            Self::ForecastingTcn(m) => m.parameters.clone(),
            Self::SoftSensorTcn(m) => m.parameters.clone(),
        }
    }

    pub fn f32_buffers(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        if let Self::Cnn1d(m) = self {
            for (i, blk) in m.blocks.iter().enumerate() {
                let idx = 3 * i + 2;
                out.insert(
                    format!("features.{idx}.running_mean"),
                    blk.bn.state.running_mean.clone(),
                );
                out.insert(
                    format!("features.{idx}.running_var"),
                    blk.bn.state.running_var.clone(),
                );
            }
        }
        out
    }

    pub fn i64_buffers(&self) -> BTreeMap<String, i64> {
        let mut out = BTreeMap::new();
        if let Self::Cnn1d(m) = self {
            for (i, blk) in m.blocks.iter().enumerate() {
                let idx = 3 * i + 2;
                out.insert(
                    format!("features.{idx}.num_batches_tracked"),
                    blk.bn.state.num_batches_tracked,
                );
            }
        }
        out
    }

    pub fn from_config_and_state(
        kind: ConvModelKind,
        config: ConvConfig,
        f32_map: NamedTensors,
        i64_map: BTreeMap<String, i64>,
    ) -> Result<Self, ConvError> {
        match (kind, config) {
            (ConvModelKind::Cnn, ConvConfig::Cnn(c)) => {
                if !i64_map.is_empty() {
                    return Err(ConvError::new(
                        ConvErrorKind::IncompatibleCheckpoint,
                        "buffers",
                        CNN_ID,
                        "CNN 不接受整型缓冲区",
                    ));
                }
                Self::from_cnn(c, f32_map)
            }
            (ConvModelKind::Cnn1d, ConvConfig::Cnn1d(c)) => {
                let mut params = NamedTensors::new();
                let mut f32_bufs = NamedTensors::new();
                for (k, v) in f32_map {
                    if k.ends_with(".running_mean") || k.ends_with(".running_var") {
                        f32_bufs.insert(k, v);
                    } else {
                        params.insert(k, v);
                    }
                }
                Self::from_cnn1d_split(c, params, f32_bufs, i64_map)
            }
            (ConvModelKind::ForecastingTcn, ConvConfig::ForecastingTcn(c)) => {
                if !i64_map.is_empty() {
                    return Err(ConvError::new(
                        ConvErrorKind::IncompatibleCheckpoint,
                        "buffers",
                        FORECASTING_TCN_ID,
                        "Forecasting_TCN 不接受整型缓冲区",
                    ));
                }
                Self::from_forecasting_tcn(c, f32_map)
            }
            (ConvModelKind::SoftSensorTcn, ConvConfig::SoftSensorTcn(c)) => {
                if !i64_map.is_empty() {
                    return Err(ConvError::new(
                        ConvErrorKind::IncompatibleCheckpoint,
                        "buffers",
                        SOFT_SENSOR_TCN_ID,
                        "TCN 不接受整型缓冲区",
                    ));
                }
                Self::from_soft_sensor_tcn(c, f32_map)
            }
            _ => Err(ConvError::new(
                ConvErrorKind::IncompatibleCheckpoint,
                "kind",
                kind.id(),
                "模型类型与结构配置不匹配",
            )),
        }
    }

    pub fn from_cnn(config: CnnConfig, raw_params: NamedTensors) -> Result<Self, ConvError> {
        if config.in_channels == 0
            || config.out_channels == 0
            || config.hidden_size == 0
            || config.num_layers == 0
            || config.output_size == 0
            || !config.dropout_rate.is_finite()
            || !(0.0..1.0).contains(&config.dropout_rate)
        {
            return Err(ConvError::new(
                ConvErrorKind::InvalidConfig,
                "config",
                CNN_ID,
                "CNN 配置参数非法",
            ));
        }
        let leaves = into_leaf_map(raw_params).map_err(|e| c_err(CNN_ID, e))?;
        let mut expected = vec![
            "conv.0.weight".to_owned(),
            "conv.0.bias".to_owned(),
            "dense.weight".to_owned(),
            "dense.bias".to_owned(),
            "fc.weight".to_owned(),
            "fc.bias".to_owned(),
        ];
        let mut lstm_params = NamedTensors::new();
        for layer in 0..config.num_layers {
            for suffix in ["weight_ih", "weight_hh", "bias_ih", "bias_hh"] {
                let short = format!("{suffix}_l{layer}");
                let full = format!("lstm.{short}");
                expected.push(full.clone());
                if let Some(t) = leaves.get(&full) {
                    lstm_params.insert(short, t.clone());
                }
            }
        }
        verify_exact_keys(&leaves, &expected, CNN_ID)?;
        let conv_weight = require_tensor(
            &leaves,
            "conv.0.weight",
            &[config.out_channels, config.in_channels, 3],
            CNN_ID,
        )?;
        let conv_bias = require_tensor(&leaves, "conv.0.bias", &[config.out_channels], CNN_ID)?;
        let dense_weight = require_tensor(
            &leaves,
            "dense.weight",
            &[config.out_channels, config.in_channels],
            CNN_ID,
        )?;
        let dense_bias = require_tensor(&leaves, "dense.bias", &[config.out_channels], CNN_ID)?;
        let fc_weight = require_tensor(
            &leaves,
            "fc.weight",
            &[config.output_size, config.hidden_size],
            CNN_ID,
        )?;
        let fc_bias = require_tensor(&leaves, "fc.bias", &[config.output_size], CNN_ID)?;
        let lstm = LstmLayer::from_named(
            LstmConfig {
                input_size: config.out_channels,
                hidden_size: config.hidden_size,
                num_layers: config.num_layers,
                dropout: 0.0,
            },
            lstm_params,
        )
        .map_err(|e| c_err(CNN_ID, e))?;
        let mut params = NamedTensors::new();
        params.insert("conv.0.weight".to_owned(), conv_weight.clone());
        params.insert("conv.0.bias".to_owned(), conv_bias.clone());
        params.insert("dense.weight".to_owned(), dense_weight.clone());
        params.insert("dense.bias".to_owned(), dense_bias.clone());
        params.insert("fc.weight".to_owned(), fc_weight.clone());
        params.insert("fc.bias".to_owned(), fc_bias.clone());
        for (k, v) in lstm.parameters() {
            params.insert(format!("lstm.{k}"), v.clone());
        }
        Ok(Self::Cnn(CnnModel {
            config,
            conv_weight,
            conv_bias,
            lstm,
            fc_weight,
            fc_bias,
            parameters: params,
        }))
    }

    pub fn from_cnn1d(
        config: Cnn1dConfig,
        raw_params: NamedTensors,
        raw_f32_buffers: NamedTensors,
    ) -> Result<Self, ConvError> {
        let mut i64_buffers = BTreeMap::new();
        for i in 0..config.channels.len() {
            i64_buffers.insert(format!("features.{}.num_batches_tracked", 3 * i + 2), 0);
        }
        Self::from_cnn1d_split(config, raw_params, raw_f32_buffers, i64_buffers)
    }

    pub fn from_cnn1d_split(
        config: Cnn1dConfig,
        raw_params: NamedTensors,
        raw_f32_buffers: NamedTensors,
        raw_i64_buffers: BTreeMap<String, i64>,
    ) -> Result<Self, ConvError> {
        if config.enc_in == 0
            || config.channels.is_empty()
            || config.channels.iter().any(|&c| c == 0)
            || config.kernel_size == 0
            || config.num_class == 0
            || !config.dropout.is_finite()
            || !(0.0..1.0).contains(&config.dropout)
        {
            return Err(ConvError::new(
                ConvErrorKind::InvalidConfig,
                "config",
                CNN1D_ID,
                "CNN1D 配置参数非法",
            ));
        }
        let leaves = into_leaf_map(raw_params).map_err(|e| c_err(CNN1D_ID, e))?;
        let mut expected_params = vec![
            "classifier.2.weight".to_owned(),
            "classifier.2.bias".to_owned(),
        ];
        let mut expected_f32_bufs = Vec::new();
        let mut expected_i64_bufs = Vec::new();
        for i in 0..config.channels.len() {
            expected_params.push(format!("features.{}.weight", 3 * i));
            expected_params.push(format!("features.{}.bias", 3 * i));
            expected_params.push(format!("features.{}.weight", 3 * i + 2));
            expected_params.push(format!("features.{}.bias", 3 * i + 2));
            expected_f32_bufs.push(format!("features.{}.running_mean", 3 * i + 2));
            expected_f32_bufs.push(format!("features.{}.running_var", 3 * i + 2));
            expected_i64_bufs.push(format!("features.{}.num_batches_tracked", 3 * i + 2));
        }
        verify_exact_keys(&leaves, &expected_params, CNN1D_ID)?;
        verify_exact_keys(&raw_f32_buffers, &expected_f32_bufs, CNN1D_ID)?;
        for k in &expected_i64_bufs {
            if !raw_i64_buffers.contains_key(k) {
                return Err(ConvError::new(
                    ConvErrorKind::IncompatibleCheckpoint,
                    k,
                    CNN1D_ID,
                    format!("缺少缓冲区：{k}"),
                ));
            }
        }
        for k in raw_i64_buffers.keys() {
            if !expected_i64_bufs.iter().any(|e| e == k) {
                return Err(ConvError::new(
                    ConvErrorKind::IncompatibleCheckpoint,
                    k,
                    CNN1D_ID,
                    format!("存在未预期缓冲区：{k}"),
                ));
            }
        }

        let mut blocks = Vec::with_capacity(config.channels.len());
        let mut params = NamedTensors::new();
        let mut in_c = config.enc_in;
        for (i, &out_c) in config.channels.iter().enumerate() {
            let ci = 3 * i;
            let bi = 3 * i + 2;
            let cw = require_tensor(
                &leaves,
                &format!("features.{ci}.weight"),
                &[out_c, in_c, config.kernel_size],
                CNN1D_ID,
            )?;
            let cb = require_tensor(&leaves, &format!("features.{ci}.bias"), &[out_c], CNN1D_ID)?;
            let bw = require_tensor(
                &leaves,
                &format!("features.{bi}.weight"),
                &[out_c],
                CNN1D_ID,
            )?;
            let bb = require_tensor(&leaves, &format!("features.{bi}.bias"), &[out_c], CNN1D_ID)?;
            let rm = require_tensor(
                &raw_f32_buffers,
                &format!("features.{bi}.running_mean"),
                &[out_c],
                CNN1D_ID,
            )?;
            let rv = require_tensor(
                &raw_f32_buffers,
                &format!("features.{bi}.running_var"),
                &[out_c],
                CNN1D_ID,
            )?;
            let nbt = raw_i64_buffers[&format!("features.{bi}.num_batches_tracked")];
            params.insert(format!("features.{ci}.weight"), cw.clone());
            params.insert(format!("features.{ci}.bias"), cb.clone());
            params.insert(format!("features.{bi}.weight"), bw.clone());
            params.insert(format!("features.{bi}.bias"), bb.clone());
            blocks.push(Cnn1dBlock {
                conv_weight: cw,
                conv_bias: cb,
                bn: BatchNorm1d {
                    weight: bw,
                    bias: bb,
                    state: BatchNormState {
                        running_mean: rm.detach(),
                        running_var: rv.detach(),
                        num_batches_tracked: nbt,
                    },
                    eps: 1e-5,
                    momentum: 0.1,
                },
            });
            in_c = out_c;
        }
        let cls_w = require_tensor(
            &leaves,
            "classifier.2.weight",
            &[config.num_class, in_c],
            CNN1D_ID,
        )?;
        let cls_b = require_tensor(&leaves, "classifier.2.bias", &[config.num_class], CNN1D_ID)?;
        params.insert("classifier.2.weight".to_owned(), cls_w.clone());
        params.insert("classifier.2.bias".to_owned(), cls_b.clone());
        Ok(Self::Cnn1d(Cnn1dModel {
            config,
            blocks,
            classifier_weight: cls_w,
            classifier_bias: cls_b,
            parameters: params,
        }))
    }

    pub fn from_forecasting_tcn(
        config: ForecastingTcnConfig,
        raw_params: NamedTensors,
    ) -> Result<Self, ConvError> {
        if !FORECASTING_TASKS.contains(&config.task_name.as_str()) {
            return Err(ConvError::new(
                ConvErrorKind::WrongTaskValue,
                "task_name",
                FORECASTING_TCN_ID,
                format!("Unsupported task: {}", config.task_name),
            ));
        }
        if config.seq_len == 0
            || config.pred_len == 0
            || config.enc_in == 0
            || config.e_layers == 0
            || config.moving_avg == 0
            || !config.dropout.is_finite()
            || !(0.0..1.0).contains(&config.dropout)
        {
            return Err(ConvError::new(
                ConvErrorKind::InvalidConfig,
                "config",
                FORECASTING_TCN_ID,
                "Forecasting_TCN 配置参数非法",
            ));
        }
        let out_len = config.effective_pred_len();
        let channels = vec![out_len; config.e_layers];
        let dedup =
            deduplicate_tcn_aliases(raw_params, "tcn", config.e_layers, FORECASTING_TCN_ID)?;
        let leaves = into_leaf_map(dedup).map_err(|e| c_err(FORECASTING_TCN_ID, e))?;
        let (blocks, mut expected) = load_temporal_blocks(
            &leaves,
            "tcn",
            config.seq_len,
            &channels,
            config.moving_avg,
            config.dropout,
            FORECASTING_TCN_ID,
        )?;
        let projection = if config.task_name == "classification" {
            let num_class = config.num_class.ok_or_else(|| {
                ConvError::new(
                    ConvErrorKind::InvalidConfig,
                    "num_class",
                    FORECASTING_TCN_ID,
                    "classification 任务需要 num_class",
                )
            })?;
            expected.push("projection.weight".to_owned());
            expected.push("projection.bias".to_owned());
            Some((
                require_tensor(
                    &leaves,
                    "projection.weight",
                    &[num_class, config.enc_in * config.seq_len],
                    FORECASTING_TCN_ID,
                )?,
                require_tensor(&leaves, "projection.bias", &[num_class], FORECASTING_TCN_ID)?,
            ))
        } else {
            None
        };
        verify_exact_keys(&leaves, &expected, FORECASTING_TCN_ID)?;
        let mut params = NamedTensors::new();
        collect_temporal_block_params(&blocks, "tcn", &mut params);
        if let Some((pw, pb)) = &projection {
            params.insert("projection.weight".to_owned(), pw.clone());
            params.insert("projection.bias".to_owned(), pb.clone());
        }
        Ok(Self::ForecastingTcn(ForecastingTcnModel {
            config,
            blocks,
            projection,
            parameters: params,
        }))
    }

    pub fn first_forecasting_tcn_geometry(&self) -> Option<(usize, usize, bool)> {
        if let Self::ForecastingTcn(m) = self {
            let blk = m.blocks.first()?;
            let (out_ch, in_ch, _) = blk.conv1_weight().dims3().ok()?;
            Some((in_ch, out_ch, blk.has_downsample()))
        } else {
            None
        }
    }

    pub fn from_soft_sensor_tcn(
        config: SoftSensorTcnConfig,
        raw_params: NamedTensors,
    ) -> Result<Self, ConvError> {
        if config.importance {
            return Err(ConvError::new(
                ConvErrorKind::InvalidConfig,
                "importance",
                SOFT_SENSOR_TCN_ID,
                "TCN importance=true 尚未迁移，禁止静默忽略",
            ));
        }
        if config.in_channels == 0
            || config.num_channels.is_empty()
            || config.num_channels.iter().any(|&c| c == 0)
            || config.out_size == 0
            || !config.dropout_rate.is_finite()
            || !(0.0..1.0).contains(&config.dropout_rate)
        {
            return Err(ConvError::new(
                ConvErrorKind::InvalidConfig,
                "config",
                SOFT_SENSOR_TCN_ID,
                "TCN 配置参数非法",
            ));
        }
        let dedup = deduplicate_tcn_aliases(
            raw_params,
            "network",
            config.num_channels.len(),
            SOFT_SENSOR_TCN_ID,
        )?;
        let leaves = into_leaf_map(dedup).map_err(|e| c_err(SOFT_SENSOR_TCN_ID, e))?;
        let (blocks, mut expected) = load_temporal_blocks(
            &leaves,
            "network",
            config.in_channels,
            &config.num_channels,
            2,
            config.dropout_rate,
            SOFT_SENSOR_TCN_ID,
        )?;
        let last_c = *config.num_channels.last().expect("non-empty");
        expected.push("out_proj.weight".to_owned());
        expected.push("out_proj.bias".to_owned());
        verify_exact_keys(&leaves, &expected, SOFT_SENSOR_TCN_ID)?;
        let out_proj_weight = require_tensor(
            &leaves,
            "out_proj.weight",
            &[config.out_size, last_c],
            SOFT_SENSOR_TCN_ID,
        )?;
        let out_proj_bias = require_tensor(
            &leaves,
            "out_proj.bias",
            &[config.out_size],
            SOFT_SENSOR_TCN_ID,
        )?;
        let mut params = NamedTensors::new();
        collect_temporal_block_params(&blocks, "network", &mut params);
        params.insert("out_proj.weight".to_owned(), out_proj_weight.clone());
        params.insert("out_proj.bias".to_owned(), out_proj_bias.clone());
        Ok(Self::SoftSensorTcn(SoftSensorTcnModel {
            config,
            blocks,
            out_proj_weight,
            out_proj_bias,
            parameters: params,
        }))
    }

    pub fn forward_cnn_detail(
        &self,
        x: &Tensor,
        initial: &LstmState,
        train: bool,
        dropout_mask: Option<&Tensor>,
    ) -> Result<CnnDetail, ConvError> {
        let Self::Cnn(m) = self else {
            return Err(ConvError::new(
                ConvErrorKind::WrongCategory,
                "model",
                self.kind().id(),
                "仅 CNN 支持 forward_cnn_detail",
            ));
        };
        let (batch, seq_len, feat) = x.dims3().map_err(|e| c_err(CNN_ID, e))?;
        if batch == 0 || seq_len < 3 || feat != m.config.in_channels {
            return Err(ConvError::new(
                ConvErrorKind::Width,
                "x",
                CNN_ID,
                format!(
                    "CNN 输入形状非法：{:?}，期望宽度 {}",
                    x.dims(),
                    m.config.in_channels
                ),
            ));
        }
        let xt = x.transpose(1, 2).map_err(|e| c_err(CNN_ID, e))?;
        let cw = if train {
            m.conv_weight.clone()
        } else {
            m.conv_weight.detach()
        };
        let cb = if train {
            m.conv_bias.clone()
        } else {
            m.conv_bias.detach()
        };
        let conv_out = conv1d_f32(&xt, &cw, Some(&cb), 0, 1)
            .and_then(|t| t.relu())
            .and_then(|t| t.transpose(1, 2))
            .map_err(|e| c_err(CNN_ID, e))?;
        let lstm_out = m
            .lstm
            .forward(&conv_out, Some(initial), train, &[])
            .map_err(|e| c_err(CNN_ID, e))?;
        let fc = linear_forward(&lstm_out.sequence, &m.fc_weight, Some(&m.fc_bias), train)
            .map_err(|e| c_err(CNN_ID, e))?;
        let dropped = if train && m.config.dropout_rate > 0.0 {
            let mask = dropout_mask.ok_or_else(|| {
                ConvError::new(
                    ConvErrorKind::InvalidConfig,
                    "dropout_mask",
                    CNN_ID,
                    "缺少 CNN dropout 掩码",
                )
            })?;
            apply_dropout(&fc, mask, m.config.dropout_rate).map_err(|e| c_err(CNN_ID, e))?
        } else {
            fc
        };
        let l_out = dropped.dims3().map_err(|e| c_err(CNN_ID, e))?.1;
        let pred = dropped
            .narrow(1, l_out - 1, 1)
            .and_then(|t| t.squeeze(1))
            .map_err(|e| c_err(CNN_ID, e))?;
        Ok(CnnDetail {
            pred,
            conv_output: conv_out,
            lstm_sequence: lstm_out.sequence,
            lstm_hidden: lstm_out.hidden,
            lstm_cell: lstm_out.cell,
        })
    }

    pub fn forward_eval(
        &self,
        x: &Tensor,
        cnn_initial: Option<&LstmState>,
    ) -> Result<Tensor, ConvError> {
        match self {
            Self::Cnn(_) => {
                let init = cnn_initial.ok_or_else(|| {
                    ConvError::new(
                        ConvErrorKind::InvalidConfig,
                        "initial_state",
                        CNN_ID,
                        "CNN 需要显式初态",
                    )
                })?;
                Ok(self.forward_cnn_detail(x, init, false, None)?.pred)
            }
            Self::Cnn1d(m) => {
                let (batch, seq_len, feat) = x.dims3().map_err(|e| c_err(CNN1D_ID, e))?;
                if batch == 0 || seq_len == 0 || feat != m.config.enc_in {
                    return Err(ConvError::new(
                        ConvErrorKind::Width,
                        "x",
                        CNN1D_ID,
                        format!(
                            "CNN1D 输入形状非法：{:?}，期望宽度 {}",
                            x.dims(),
                            m.config.enc_in
                        ),
                    ));
                }
                let mut h = x.transpose(1, 2).map_err(|e| c_err(CNN1D_ID, e))?;
                for blk in &m.blocks {
                    let pad = m.config.kernel_size / 2;
                    h = conv1d_f32(
                        &h,
                        &blk.conv_weight.detach(),
                        Some(&blk.conv_bias.detach()),
                        pad,
                        1,
                    )
                    .and_then(|t| t.relu())
                    .and_then(|t| blk.bn.forward_eval(&t))
                    .map_err(|e| c_err(CNN1D_ID, e))?;
                }
                let last_c = *m.config.channels.last().expect("non-empty");
                let pooled = adaptive_avg_pool1d_1(&h)
                    .and_then(|t| t.reshape((batch, last_c)))
                    .map_err(|e| c_err(CNN1D_ID, e))?;
                linear_forward(
                    &pooled,
                    &m.classifier_weight,
                    Some(&m.classifier_bias),
                    false,
                )
                .map_err(|e| c_err(CNN1D_ID, e))
            }
            Self::ForecastingTcn(_) | Self::SoftSensorTcn(_) => self.forward_tcn(x, false, &[]),
        }
    }

    pub fn forward_train(
        &mut self,
        x: &Tensor,
        cnn_initial: Option<&LstmState>,
        dropout_masks: &[Tensor],
    ) -> Result<Tensor, ConvError> {
        match self {
            Self::Cnn(_) => {
                let init = cnn_initial.ok_or_else(|| {
                    ConvError::new(
                        ConvErrorKind::InvalidConfig,
                        "initial_state",
                        CNN_ID,
                        "CNN 需要显式初态",
                    )
                })?;
                Ok(self
                    .forward_cnn_detail(x, init, true, dropout_masks.first())?
                    .pred)
            }
            Self::Cnn1d(m) => {
                let (batch, seq_len, feat) = x.dims3().map_err(|e| c_err(CNN1D_ID, e))?;
                if batch == 0 || seq_len == 0 || feat != m.config.enc_in {
                    return Err(ConvError::new(
                        ConvErrorKind::Width,
                        "x",
                        CNN1D_ID,
                        format!(
                            "CNN1D 输入形状非法：{:?}，期望宽度 {}",
                            x.dims(),
                            m.config.enc_in
                        ),
                    ));
                }
                let mut h = x.transpose(1, 2).map_err(|e| c_err(CNN1D_ID, e))?;
                let pad = m.config.kernel_size / 2;
                for blk in &mut m.blocks {
                    h = conv1d_f32(&h, &blk.conv_weight, Some(&blk.conv_bias), pad, 1)
                        .and_then(|t| t.relu())
                        .and_then(|t| blk.bn.forward(&t, true))
                        .map_err(|e| c_err(CNN1D_ID, e))?;
                }
                let last_c = *m.config.channels.last().expect("non-empty");
                let pooled = adaptive_avg_pool1d_1(&h)
                    .and_then(|t| t.reshape((batch, last_c)))
                    .map_err(|e| c_err(CNN1D_ID, e))?;
                let dropped = if m.config.dropout > 0.0 {
                    let mask = dropout_masks.first().ok_or_else(|| {
                        ConvError::new(
                            ConvErrorKind::InvalidConfig,
                            "dropout_mask",
                            CNN1D_ID,
                            "缺少 CNN1D dropout 掩码",
                        )
                    })?;
                    apply_dropout(&pooled, mask, m.config.dropout)
                        .map_err(|e| c_err(CNN1D_ID, e))?
                } else {
                    pooled
                };
                linear_forward(
                    &dropped,
                    &m.classifier_weight,
                    Some(&m.classifier_bias),
                    true,
                )
                .map_err(|e| c_err(CNN1D_ID, e))
            }
            Self::ForecastingTcn(_) | Self::SoftSensorTcn(_) => {
                self.forward_tcn(x, true, dropout_masks)
            }
        }
    }

    fn forward_tcn(
        &self,
        x: &Tensor,
        train: bool,
        dropout_masks: &[Tensor],
    ) -> Result<Tensor, ConvError> {
        match self {
            Self::ForecastingTcn(m) => {
                let (batch, seq_len, feat) = x.dims3().map_err(|e| c_err(FORECASTING_TCN_ID, e))?;
                if batch == 0 || seq_len != m.config.seq_len || feat == 0 {
                    return Err(ConvError::new(
                        ConvErrorKind::Width,
                        "x",
                        FORECASTING_TCN_ID,
                        format!(
                            "Forecasting_TCN 输入形状非法：{:?}，期望 seq_len={}",
                            x.dims(),
                            m.config.seq_len
                        ),
                    ));
                }
                if m.config.task_name == "classification" && feat != m.config.enc_in {
                    return Err(ConvError::new(
                        ConvErrorKind::Width,
                        "x",
                        FORECASTING_TCN_ID,
                        format!("分类输入特征宽度 {feat} 与 enc_in={} 不符", m.config.enc_in),
                    ));
                }
                let mut h = if train { x.clone() } else { x.detach() };
                let mut cursor = 0usize;
                for blk in &m.blocks {
                    let (m1, m2) = if train && blk.dropout > 0.0 {
                        let a = dropout_masks.get(cursor).ok_or_else(|| {
                            ConvError::new(
                                ConvErrorKind::InvalidConfig,
                                "dropout_masks",
                                FORECASTING_TCN_ID,
                                "dropout 掩码不足",
                            )
                        })?;
                        let b = dropout_masks.get(cursor + 1).ok_or_else(|| {
                            ConvError::new(
                                ConvErrorKind::InvalidConfig,
                                "dropout_masks",
                                FORECASTING_TCN_ID,
                                "dropout 掩码不足",
                            )
                        })?;
                        cursor += 2;
                        (Some(a), Some(b))
                    } else {
                        (None, None)
                    };
                    h = blk
                        .forward(&h, train, m1, m2)
                        .map_err(|e| c_err(FORECASTING_TCN_ID, e))?;
                }
                match m.config.task_name.as_str() {
                    "long_term_forecast" | "short_term_forecast" => {
                        let out_len = h.dims3().map_err(|e| c_err(FORECASTING_TCN_ID, e))?.1;
                        if m.config.pred_len > out_len {
                            return Err(ConvError::new(
                                ConvErrorKind::InvalidConfig,
                                "pred_len",
                                FORECASTING_TCN_ID,
                                "pred_len 大于 TCN 输出长度",
                            ));
                        }
                        h.narrow(1, out_len - m.config.pred_len, m.config.pred_len)
                            .and_then(|t| t.contiguous())
                            .map_err(|e| c_err(FORECASTING_TCN_ID, e))
                    }
                    "imputation" | "anomaly_detection" => Ok(h),
                    "classification" => {
                        let (pw, pb) = m.projection.as_ref().expect("classification projection");
                        let flat = h
                            .reshape((batch, m.config.enc_in * m.config.seq_len))
                            .map_err(|e| c_err(FORECASTING_TCN_ID, e))?;
                        linear_forward(&flat, pw, Some(pb), train)
                            .map_err(|e| c_err(FORECASTING_TCN_ID, e))
                    }
                    other => Err(ConvError::new(
                        ConvErrorKind::WrongTaskValue,
                        "task_name",
                        FORECASTING_TCN_ID,
                        format!("Unsupported task: {other}"),
                    )),
                }
            }
            Self::SoftSensorTcn(m) => {
                let (batch, seq_len, feat) = x.dims3().map_err(|e| c_err(SOFT_SENSOR_TCN_ID, e))?;
                if batch == 0 || seq_len == 0 || feat != m.config.in_channels {
                    return Err(ConvError::new(
                        ConvErrorKind::Width,
                        "x",
                        SOFT_SENSOR_TCN_ID,
                        format!(
                            "TCN 输入形状非法：{:?}，期望宽度 {}",
                            x.dims(),
                            m.config.in_channels
                        ),
                    ));
                }
                let mut h = x
                    .transpose(1, 2)
                    .map_err(|e| c_err(SOFT_SENSOR_TCN_ID, e))?;
                if !train {
                    h = h.detach();
                }
                let mut cursor = 0usize;
                for blk in &m.blocks {
                    let (m1, m2) = if train && blk.dropout > 0.0 {
                        let a = dropout_masks.get(cursor).ok_or_else(|| {
                            ConvError::new(
                                ConvErrorKind::InvalidConfig,
                                "dropout_masks",
                                SOFT_SENSOR_TCN_ID,
                                "dropout 掩码不足",
                            )
                        })?;
                        let b = dropout_masks.get(cursor + 1).ok_or_else(|| {
                            ConvError::new(
                                ConvErrorKind::InvalidConfig,
                                "dropout_masks",
                                SOFT_SENSOR_TCN_ID,
                                "dropout 掩码不足",
                            )
                        })?;
                        cursor += 2;
                        (Some(a), Some(b))
                    } else {
                        (None, None)
                    };
                    h = blk
                        .forward(&h, train, m1, m2)
                        .map_err(|e| c_err(SOFT_SENSOR_TCN_ID, e))?;
                }
                let out_len = h.dims3().map_err(|e| c_err(SOFT_SENSOR_TCN_ID, e))?.2;
                let last = h
                    .narrow(2, out_len - 1, 1)
                    .and_then(|t| t.transpose(1, 2))
                    .map_err(|e| c_err(SOFT_SENSOR_TCN_ID, e))?;
                linear_forward(&last, &m.out_proj_weight, Some(&m.out_proj_bias), train)
                    .and_then(|t| t.squeeze(1))
                    .map_err(|e| c_err(SOFT_SENSOR_TCN_ID, e))
            }
            _ => unreachable!(),
        }
    }

    /// 供 `CNN` 独立推理使用的确定性正态初态采样（Box-Muller）。
    pub fn sample_cnn_initial_state(
        &self,
        batch: usize,
        seed: u64,
    ) -> Result<LstmState, ConvError> {
        let Self::Cnn(m) = self else {
            return Err(ConvError::new(
                ConvErrorKind::WrongCategory,
                "model",
                self.kind().id(),
                "仅 CNN 需要 LSTM 初态采样",
            ));
        };
        let n = m.config.num_layers * batch * m.config.hidden_size;
        let mut s = seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut next_u = || -> f64 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (s >> 11) as f64 / ((1u64 << 53) as f64);
            bits.max(1e-12)
        };
        let mut fill = || -> Vec<f32> {
            let mut out = Vec::with_capacity(n);
            while out.len() < n {
                let u1 = next_u();
                let u2 = next_u();
                let r = (-2.0 * u1.ln()).sqrt();
                let th = 2.0 * std::f64::consts::PI * u2;
                out.push((r * th.cos()) as f32);
                if out.len() < n {
                    out.push((r * th.sin()) as f32);
                }
            }
            out
        };
        let shape = (m.config.num_layers, batch, m.config.hidden_size);
        let hidden = Tensor::from_vec(fill(), shape, &Device::Cpu).map_err(|e| c_err(CNN_ID, e))?;
        let cell = Tensor::from_vec(fill(), shape, &Device::Cpu).map_err(|e| c_err(CNN_ID, e))?;
        Ok(LstmState { hidden, cell })
    }
}
