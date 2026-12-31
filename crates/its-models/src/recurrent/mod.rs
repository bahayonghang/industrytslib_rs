//! 循环与线性基线模型族（Issue #18）。
//!
//! 规范 ID 与别名边界：
//! - `time_series:forecasting:Forecasting_LSTM`：沿变量轴递推（`[B, L, D] -> [B, D, L]`），支持五任务；
//! - `time_series:forecasting:Linear`：跨通道共享 `[H, L]` 权重与偏置，支持五任务；
//! - `time_series:soft_sensor:VanillaLSTM`：沿时间轴递推，裸别名 `"LSTM"` 唯一归属此处，仅软测量；
//! - `time_series:soft_sensor:GRU`：沿时间轴递推（含双向与读出 dropout），仅软测量。

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use candle_core::{Device, Tensor};
use its_core::{Error, RunContext};
use its_nn::recurrent::{
    GruConfig, GruLayer, LstmConfig, LstmLayer, LstmState, apply_dropout, check_finite,
    linear_forward,
};
pub use its_nn::recurrent::{NamedTensors, mask_from_bool_3d};
use serde::{Deserialize, Serialize};
use serde_json::Value;

mod package;

pub const FORECASTING_LSTM_ID: &str = "time_series:forecasting:Forecasting_LSTM";
pub const LINEAR_ID: &str = "time_series:forecasting:Linear";
pub const VANILLA_LSTM_ID: &str = "time_series:soft_sensor:VanillaLSTM";
pub const GRU_ID: &str = "time_series:soft_sensor:GRU";

const FORECASTING_TASKS: &[&str] = &[
    "short_term_forecast",
    "long_term_forecast",
    "classification",
    "imputation",
    "anomaly_detection",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelKind {
    ForecastingLstm,
    Linear,
    VanillaLstm,
    Gru,
}

impl ModelKind {
    pub fn id(self) -> &'static str {
        match self {
            Self::ForecastingLstm => FORECASTING_LSTM_ID,
            Self::Linear => LINEAR_ID,
            Self::VanillaLstm => VANILLA_LSTM_ID,
            Self::Gru => GRU_ID,
        }
    }

    pub fn category(self) -> &'static str {
        match self {
            Self::ForecastingLstm | Self::Linear => "forecasting",
            Self::VanillaLstm | Self::Gru => "soft_sensor",
        }
    }

    pub fn canonical_name(self) -> &'static str {
        match self {
            Self::ForecastingLstm => "Forecasting_LSTM",
            Self::Linear => "Linear",
            Self::VanillaLstm => "VanillaLSTM",
            Self::Gru => "GRU",
        }
    }

    /// 对应 4.0.1 Python 实现类名。
    pub fn implementation(self) -> &'static str {
        match self {
            Self::ForecastingLstm => "LSTM",
            Self::Linear => "Linear",
            Self::VanillaLstm => "VanillaLSTM",
            Self::Gru => "GRU",
        }
    }

    pub fn is_forecasting(self) -> bool {
        matches!(self, Self::ForecastingLstm | Self::Linear)
    }
}

/// 按名称或规范 ID 解析模型；裸 `"LSTM"` 唯一映射到软测量 `VanillaLSTM`。
pub fn resolve_model(name: &str) -> Result<ModelKind, RecurrentError> {
    match name {
        "Forecasting_LSTM" | FORECASTING_LSTM_ID => Ok(ModelKind::ForecastingLstm),
        "Linear" | LINEAR_ID => Ok(ModelKind::Linear),
        "VanillaLSTM" | "LSTM" | VANILLA_LSTM_ID => Ok(ModelKind::VanillaLstm),
        "GRU" | GRU_ID => Ok(ModelKind::Gru),
        _ => Err(RecurrentError::new(
            ErrorKind::InvalidConfig,
            "name",
            name,
            format!("未知模型名：{name}"),
        )),
    }
}

/// 按任务类别严格解析模型，构造前拦截裸 `"LSTM"` 或跨类别误调。
pub fn resolve_model_for_category(name: &str, category: &str) -> Result<ModelKind, RecurrentError> {
    let kind = resolve_model(name)?;
    if kind.category() != category {
        let error_kind = if category == "forecasting" {
            ErrorKind::WrongCallType
        } else {
            ErrorKind::WrongTaskValue
        };
        return Err(RecurrentError::new(
            error_kind,
            "task",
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
pub enum ErrorKind {
    WrongTaskValue,
    WrongCallType,
    Width,
    IncompatibleCheckpoint,
    InvalidConfig,
    Tensor,
    Io,
}

#[derive(Debug, Clone)]
pub struct RecurrentError {
    pub kind: ErrorKind,
    pub field: String,
    pub origin: String,
    pub message: String,
}

impl RecurrentError {
    pub fn new(
        kind: ErrorKind,
        field: impl Into<String>,
        origin: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            field: field.into(),
            origin: origin.into(),
            message: message.into(),
        }
    }

    pub fn python_error_name(&self) -> &'static str {
        match self.kind {
            ErrorKind::WrongTaskValue | ErrorKind::InvalidConfig => "ValueError",
            ErrorKind::WrongCallType => "TypeError",
            ErrorKind::Width | ErrorKind::IncompatibleCheckpoint | ErrorKind::Tensor => {
                "RuntimeError"
            }
            ErrorKind::Io => "OSError",
        }
    }

    pub fn to_its_error(&self) -> Error {
        let code = match self.kind {
            ErrorKind::WrongTaskValue | ErrorKind::WrongCallType => "invalid_task",
            ErrorKind::Width => "invalid_input",
            ErrorKind::IncompatibleCheckpoint => "invalid_package",
            ErrorKind::InvalidConfig => "invalid_config",
            ErrorKind::Tensor => "tensor_error",
            ErrorKind::Io => "io_error",
        };
        Error::new(code, &self.field, &self.origin, &self.message)
    }
}

impl fmt::Display for RecurrentError {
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

impl std::error::Error for RecurrentError {}

impl From<Error> for RecurrentError {
    fn from(err: Error) -> Self {
        let kind = match err.code {
            "invalid_package" => ErrorKind::IncompatibleCheckpoint,
            "invalid_input" => ErrorKind::Width,
            "invalid_config" => ErrorKind::InvalidConfig,
            _ => ErrorKind::Tensor,
        };
        Self::new(kind, err.field, err.origin, err.reason)
    }
}

fn tensor_err(origin: &str, err: candle_core::Error) -> RecurrentError {
    RecurrentError::new(ErrorKind::Tensor, "tensor", origin, err.to_string())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForecastingConfig {
    pub task_name: String,
    pub seq_len: usize,
    pub pred_len: usize,
    pub enc_in: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub e_layers: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dropout: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_class: Option<usize>,
}

impl ForecastingConfig {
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

    pub fn validate(&self, kind: ModelKind) -> Result<(), RecurrentError> {
        if !kind.is_forecasting() {
            return Err(RecurrentError::new(
                ErrorKind::WrongCallType,
                "task_name",
                kind.id(),
                format!("软测量模型 {} 不接受预测配置", kind.canonical_name()),
            ));
        }
        if !FORECASTING_TASKS.contains(&self.task_name.as_str()) {
            return Err(RecurrentError::new(
                ErrorKind::WrongTaskValue,
                "task_name",
                kind.id(),
                format!("不支持的预测任务：{}", self.task_name),
            ));
        }
        if self.seq_len == 0 || self.pred_len == 0 || self.enc_in == 0 {
            return Err(RecurrentError::new(
                ErrorKind::InvalidConfig,
                "config",
                kind.id(),
                "seq_len、pred_len 与 enc_in 必须为正",
            ));
        }
        if self.task_name == "classification" && self.num_class.unwrap_or(0) == 0 {
            return Err(RecurrentError::new(
                ErrorKind::InvalidConfig,
                "num_class",
                kind.id(),
                "classification 任务必须指定正整数 num_class",
            ));
        }
        match kind {
            ModelKind::ForecastingLstm => {
                if self.e_layers.unwrap_or(0) == 0 {
                    return Err(RecurrentError::new(
                        ErrorKind::InvalidConfig,
                        "e_layers",
                        kind.id(),
                        "Forecasting_LSTM 必须指定正整数 e_layers",
                    ));
                }
                let dropout = self.dropout.unwrap_or(0.0);
                if !dropout.is_finite() || !(0.0..1.0).contains(&dropout) {
                    return Err(RecurrentError::new(
                        ErrorKind::InvalidConfig,
                        "dropout",
                        kind.id(),
                        "dropout 比率必须位于 [0, 1)",
                    ));
                }
            }
            ModelKind::Linear => {
                if self.e_layers.is_some() || self.dropout.is_some() {
                    return Err(RecurrentError::new(
                        ErrorKind::InvalidConfig,
                        "config",
                        kind.id(),
                        "Linear 不接受 e_layers 或 dropout 配置",
                    ));
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SoftSensorConfig {
    pub in_channels: usize,
    pub hidden_size: usize,
    pub output_size: usize,
    pub num_layers: usize,
    #[serde(default)]
    pub dropout_rate: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bidirectional: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_name: Option<String>,
}

impl SoftSensorConfig {
    pub fn validate(&self, kind: ModelKind) -> Result<(), RecurrentError> {
        if kind.is_forecasting() {
            return Err(RecurrentError::new(
                ErrorKind::WrongTaskValue,
                "config",
                kind.id(),
                format!("预测模型 {} 不接受软测量配置", kind.canonical_name()),
            ));
        }
        if let Some(task) = &self.task_name {
            return Err(RecurrentError::new(
                ErrorKind::WrongCallType,
                "task_name",
                kind.id(),
                format!(
                    "软测量模型 {} 不接受任务字段 task_name={task}",
                    kind.canonical_name()
                ),
            ));
        }
        if self.in_channels == 0
            || self.hidden_size == 0
            || self.output_size == 0
            || self.num_layers == 0
        {
            return Err(RecurrentError::new(
                ErrorKind::InvalidConfig,
                "config",
                kind.id(),
                "in_channels、hidden_size、output_size 与 num_layers 必须为正",
            ));
        }
        if !self.dropout_rate.is_finite() || !(0.0..1.0).contains(&self.dropout_rate) {
            return Err(RecurrentError::new(
                ErrorKind::InvalidConfig,
                "dropout_rate",
                kind.id(),
                "dropout_rate 必须位于 [0, 1)",
            ));
        }
        if kind == ModelKind::VanillaLstm && self.bidirectional == Some(true) {
            return Err(RecurrentError::new(
                ErrorKind::InvalidConfig,
                "bidirectional",
                kind.id(),
                "VanillaLSTM 不支持 bidirectional=true",
            ));
        }
        Ok(())
    }

    pub fn is_bidirectional(&self) -> bool {
        self.bidirectional.unwrap_or(false)
    }

    pub fn num_directions(&self) -> usize {
        if self.is_bidirectional() { 2 } else { 1 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "config", rename_all = "snake_case")]
pub enum ModelConfig {
    Forecasting(ForecastingConfig),
    SoftSensor(SoftSensorConfig),
}

impl ModelConfig {
    pub fn validate(&self, kind: ModelKind) -> Result<(), RecurrentError> {
        match self {
            Self::Forecasting(cfg) => cfg.validate(kind),
            Self::SoftSensor(cfg) => cfg.validate(kind),
        }
    }

    pub fn from_json(kind: ModelKind, value: &Value) -> Result<Self, RecurrentError> {
        if kind.is_forecasting() {
            let cfg: ForecastingConfig = serde_json::from_value(value.clone()).map_err(|e| {
                RecurrentError::new(ErrorKind::InvalidConfig, "config", kind.id(), e.to_string())
            })?;
            cfg.validate(kind)?;
            Ok(Self::Forecasting(cfg))
        } else {
            let cfg: SoftSensorConfig = serde_json::from_value(value.clone()).map_err(|e| {
                RecurrentError::new(ErrorKind::InvalidConfig, "config", kind.id(), e.to_string())
            })?;
            cfg.validate(kind)?;
            Ok(Self::SoftSensor(cfg))
        }
    }

    pub fn channel_count(&self) -> usize {
        match self {
            Self::Forecasting(cfg) => cfg.enc_in,
            Self::SoftSensor(cfg) => cfg.in_channels,
        }
    }
}

/// 显式训练态 dropout 掩码。
#[derive(Clone, Default)]
pub struct DropoutMasks {
    pub interlayer: Vec<Tensor>,
    pub readout: Option<Tensor>,
}

/// 底层循环模块初态。
#[derive(Clone)]
pub struct CoreState {
    pub hidden: Tensor,
    pub cell: Option<Tensor>,
}

/// 底层循环模块追踪输出。
#[derive(Clone)]
pub struct CoreTrace {
    pub sequence: Tensor,
    pub hidden: Tensor,
    pub cell: Option<Tensor>,
}

#[derive(Clone)]
enum Inner {
    ForecastingLstm {
        lstm: LstmLayer,
        projection: Option<(Tensor, Tensor)>,
    },
    Linear {
        weight: Tensor,
        bias: Tensor,
        projection: Option<(Tensor, Tensor)>,
    },
    VanillaLstm {
        lstm: LstmLayer,
        head: (Tensor, Tensor),
    },
    Gru {
        gru: GruLayer,
        fc: (Tensor, Tensor),
    },
}

#[derive(Clone)]
pub struct RecurrentModel {
    kind: ModelKind,
    config: Arc<ModelConfig>,
    parameters: Arc<NamedTensors>,
    inner: Arc<Inner>,
}

impl fmt::Debug for RecurrentModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RecurrentModel")
            .field("kind", &self.kind)
            .field("config", &self.config)
            .field("parameter_count", &self.parameters.len())
            .finish()
    }
}

impl RecurrentModel {
    pub fn from_named(
        kind: ModelKind,
        config: ModelConfig,
        parameters: NamedTensors,
    ) -> Result<Self, RecurrentError> {
        config.validate(kind)?;
        Self::build(kind, Arc::new(config), parameters)
    }

    pub fn with_parameters(&self, parameters: NamedTensors) -> Result<Self, RecurrentError> {
        Self::build(self.kind, Arc::clone(&self.config), parameters)
    }

    fn build(
        kind: ModelKind,
        config: Arc<ModelConfig>,
        parameters: NamedTensors,
    ) -> Result<Self, RecurrentError> {
        let origin = kind.id();
        let expected_keys = expected_param_shapes(kind, &config);
        for key in expected_keys.keys() {
            if !parameters.contains_key(key) {
                return Err(RecurrentError::new(
                    ErrorKind::IncompatibleCheckpoint,
                    key,
                    origin,
                    format!("检查点缺少必需参数：{key}"),
                ));
            }
        }
        for key in parameters.keys() {
            if !expected_keys.contains_key(key) {
                return Err(RecurrentError::new(
                    ErrorKind::IncompatibleCheckpoint,
                    key,
                    origin,
                    format!("检查点包含未知参数：{key}"),
                ));
            }
        }
        for (key, shape) in &expected_keys {
            let tensor = &parameters[key];
            if tensor.dims() != shape.as_slice() {
                return Err(RecurrentError::new(
                    ErrorKind::IncompatibleCheckpoint,
                    key,
                    origin,
                    format!("参数 {key} 形状 {:?} 与期望 {shape:?} 不符", tensor.dims()),
                ));
            }
            check_finite(tensor, key).map_err(|e| tensor_err(origin, e))?;
        }
        let strip_prefix = |prefix: &str| -> NamedTensors {
            parameters
                .iter()
                .filter_map(|(k, v)| {
                    k.strip_prefix(prefix)
                        .map(|rest| (rest.to_owned(), v.clone()))
                })
                .collect()
        };
        let mut leaves = NamedTensors::new();
        let make_leaf = |key: &str, src: &NamedTensors| -> Result<Tensor, RecurrentError> {
            let t = src[key]
                .detach()
                .force_contiguous()
                .map_err(|e| tensor_err(origin, e))?;
            candle_core::Var::from_tensor(&t)
                .map(|v| v.into_inner())
                .map_err(|e| tensor_err(origin, e))
        };
        let inner = match (kind, config.as_ref()) {
            (ModelKind::ForecastingLstm, ModelConfig::Forecasting(cfg)) => {
                let lstm_cfg = LstmConfig {
                    input_size: cfg.seq_len,
                    hidden_size: cfg.effective_pred_len(),
                    num_layers: cfg.e_layers.unwrap(),
                    dropout: cfg.dropout.unwrap_or(0.0),
                };
                let lstm = LstmLayer::from_named(lstm_cfg, strip_prefix("lstm."))
                    .map_err(|e| tensor_err(origin, e))?;
                for (k, v) in lstm.parameters() {
                    leaves.insert(format!("lstm.{k}"), v.clone());
                }
                let projection = if cfg.task_name == "classification" {
                    let pw = make_leaf("projection.weight", &parameters)?;
                    let pb = make_leaf("projection.bias", &parameters)?;
                    leaves.insert("projection.weight".into(), pw.clone());
                    leaves.insert("projection.bias".into(), pb.clone());
                    Some((pw, pb))
                } else {
                    None
                };
                Inner::ForecastingLstm { lstm, projection }
            }
            (ModelKind::Linear, ModelConfig::Forecasting(cfg)) => {
                let w = make_leaf("Linear.weight", &parameters)?;
                let b = make_leaf("Linear.bias", &parameters)?;
                leaves.insert("Linear.weight".into(), w.clone());
                leaves.insert("Linear.bias".into(), b.clone());
                let projection = if cfg.task_name == "classification" {
                    let pw = make_leaf("projection.weight", &parameters)?;
                    let pb = make_leaf("projection.bias", &parameters)?;
                    leaves.insert("projection.weight".into(), pw.clone());
                    leaves.insert("projection.bias".into(), pb.clone());
                    Some((pw, pb))
                } else {
                    None
                };
                Inner::Linear {
                    weight: w,
                    bias: b,
                    projection,
                }
            }
            (ModelKind::VanillaLstm, ModelConfig::SoftSensor(cfg)) => {
                let lstm_cfg = LstmConfig {
                    input_size: cfg.in_channels,
                    hidden_size: cfg.hidden_size,
                    num_layers: cfg.num_layers,
                    dropout: cfg.dropout_rate,
                };
                let lstm = LstmLayer::from_named(lstm_cfg, strip_prefix("lstm."))
                    .map_err(|e| tensor_err(origin, e))?;
                for (k, v) in lstm.parameters() {
                    leaves.insert(format!("lstm.{k}"), v.clone());
                }
                let hw = make_leaf("head.weight", &parameters)?;
                let hb = make_leaf("head.bias", &parameters)?;
                leaves.insert("head.weight".into(), hw.clone());
                leaves.insert("head.bias".into(), hb.clone());
                Inner::VanillaLstm {
                    lstm,
                    head: (hw, hb),
                }
            }
            (ModelKind::Gru, ModelConfig::SoftSensor(cfg)) => {
                let gru_cfg = GruConfig {
                    input_size: cfg.in_channels,
                    hidden_size: cfg.hidden_size,
                    num_layers: cfg.num_layers,
                    dropout: cfg.dropout_rate,
                    bidirectional: cfg.is_bidirectional(),
                };
                let gru = GruLayer::from_named(gru_cfg, strip_prefix("gru."))
                    .map_err(|e| tensor_err(origin, e))?;
                for (k, v) in gru.parameters() {
                    leaves.insert(format!("gru.{k}"), v.clone());
                }
                let fw = make_leaf("fc.weight", &parameters)?;
                let fb = make_leaf("fc.bias", &parameters)?;
                leaves.insert("fc.weight".into(), fw.clone());
                leaves.insert("fc.bias".into(), fb.clone());
                Inner::Gru { gru, fc: (fw, fb) }
            }
            _ => unreachable!("配置类别已在 validate 中检查"),
        };
        Ok(Self {
            kind,
            config,
            parameters: Arc::new(leaves),
            inner: Arc::new(inner),
        })
    }

    pub fn kind(&self) -> ModelKind {
        self.kind
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn parameters(&self) -> &NamedTensors {
        &self.parameters
    }

    pub fn encode_safetensors(&self) -> Result<Vec<u8>, RecurrentError> {
        safetensors::serialize(self.parameters.as_ref(), None).map_err(|e| {
            RecurrentError::new(
                ErrorKind::IncompatibleCheckpoint,
                "weights",
                self.kind.id(),
                format!("无法编码 safetensors：{e}"),
            )
        })
    }

    pub fn decode_safetensors_strict(
        kind: ModelKind,
        config: ModelConfig,
        bytes: &[u8],
    ) -> Result<Self, RecurrentError> {
        let map = candle_core::safetensors::load_buffer(bytes, &Device::Cpu).map_err(|e| {
            RecurrentError::new(
                ErrorKind::IncompatibleCheckpoint,
                "weights",
                kind.id(),
                format!("无法解码 safetensors：{e}"),
            )
        })?;
        Self::from_named(kind, config, map.into_iter().collect())
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), RecurrentError> {
        let parent = path.parent().ok_or_else(|| {
            RecurrentError::new(
                ErrorKind::Io,
                "path",
                self.kind.id(),
                "检查点路径缺少父目录",
            )
        })?;
        let bytes = self.encode_safetensors()?;
        let mut tmp = tempfile::NamedTempFile::new_in(parent).map_err(|e| {
            RecurrentError::new(ErrorKind::Io, "path", self.kind.id(), e.to_string())
        })?;
        std::io::Write::write_all(&mut tmp, &bytes).map_err(|e| {
            RecurrentError::new(ErrorKind::Io, "path", self.kind.id(), e.to_string())
        })?;
        tmp.as_file().sync_all().map_err(|e| {
            RecurrentError::new(ErrorKind::Io, "path", self.kind.id(), e.to_string())
        })?;
        tmp.persist(path).map_err(|e| {
            RecurrentError::new(ErrorKind::Io, "path", self.kind.id(), e.error.to_string())
        })?;
        Ok(())
    }

    pub fn load_checkpoint_strict(
        path: &Path,
        kind: ModelKind,
        config: ModelConfig,
    ) -> Result<Self, RecurrentError> {
        let bytes = std::fs::read(path)
            .map_err(|e| RecurrentError::new(ErrorKind::Io, "path", kind.id(), e.to_string()))?;
        Self::decode_safetensors_strict(kind, config, &bytes)
    }

    pub fn forward_eval(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        ctx: &RunContext,
    ) -> Result<Tensor, RecurrentError> {
        self.forward_impl(x, mask, false, &DropoutMasks::default(), ctx)
    }

    pub fn forward_train(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        dropout_masks: &DropoutMasks,
        ctx: &RunContext,
    ) -> Result<Tensor, RecurrentError> {
        self.forward_impl(x, mask, true, dropout_masks, ctx)
    }

    fn forward_impl(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        train: bool,
        dropout_masks: &DropoutMasks,
        ctx: &RunContext,
    ) -> Result<Tensor, RecurrentError> {
        let origin = self.kind.id();
        ctx.check()?;
        let (batch, length, channels) = x.dims3().map_err(|_| {
            RecurrentError::new(ErrorKind::Width, "x", origin, "输入必须为三维 [B, L, D]")
        })?;
        if batch == 0 || length == 0 || channels == 0 {
            return Err(RecurrentError::new(
                ErrorKind::Width,
                "x",
                origin,
                "输入各维必须为正",
            ));
        }
        check_finite(x, "x").map_err(|e| tensor_err(origin, e))?;
        if let Some(m) = mask
            && m.dims() != x.dims()
        {
            return Err(RecurrentError::new(
                ErrorKind::Width,
                "mask",
                origin,
                format!("mask 形状 {:?} 与输入 {:?} 不符", m.dims(), x.dims()),
            ));
        }
        let result = match (self.inner.as_ref(), self.config.as_ref()) {
            (Inner::ForecastingLstm { lstm, projection }, ModelConfig::Forecasting(cfg)) => {
                if length != cfg.seq_len || channels != cfg.enc_in {
                    return Err(RecurrentError::new(
                        ErrorKind::Width,
                        "x",
                        origin,
                        format!(
                            "输入形状 [{batch}, {length}, {channels}] 与期望 [*, {}, {}] 不符",
                            cfg.seq_len, cfg.enc_in
                        ),
                    ));
                }
                // 预测 LSTM 沿变量轴 D 递推：先 [B, L, D] -> [B, D, L]，再恢复为 [B, H, D]。
                let seq = x
                    .transpose(1, 2)
                    .and_then(|t| t.contiguous())
                    .map_err(|e| tensor_err(origin, e))?;
                let trace = lstm
                    .forward(&seq, None, train, &dropout_masks.interlayer)
                    .map_err(|e| tensor_err(origin, e))?;
                let encoded = trace
                    .sequence
                    .transpose(1, 2)
                    .and_then(|t| t.contiguous())
                    .map_err(|e| tensor_err(origin, e))?;
                apply_forecast_head(&encoded, projection.as_ref(), batch, cfg, train, origin)?
            }
            (
                Inner::Linear {
                    weight,
                    bias,
                    projection,
                },
                ModelConfig::Forecasting(cfg),
            ) => {
                if length != cfg.seq_len || channels != cfg.enc_in {
                    return Err(RecurrentError::new(
                        ErrorKind::Width,
                        "x",
                        origin,
                        format!(
                            "输入形状 [{batch}, {length}, {channels}] 与期望 [*, {}, {}] 不符",
                            cfg.seq_len, cfg.enc_in
                        ),
                    ));
                }
                let seq = x
                    .transpose(1, 2)
                    .and_then(|t| t.contiguous())
                    .map_err(|e| tensor_err(origin, e))?;
                let proj = linear_forward(&seq, weight, Some(bias), train)
                    .map_err(|e| tensor_err(origin, e))?;
                let encoded = proj
                    .transpose(1, 2)
                    .and_then(|t| t.contiguous())
                    .map_err(|e| tensor_err(origin, e))?;
                apply_forecast_head(&encoded, projection.as_ref(), batch, cfg, train, origin)?
            }
            (Inner::VanillaLstm { lstm, head }, ModelConfig::SoftSensor(cfg)) => {
                if channels != cfg.in_channels {
                    return Err(RecurrentError::new(
                        ErrorKind::Width,
                        "x",
                        origin,
                        format!("输入通道数 {channels} 与期望 {} 不符", cfg.in_channels),
                    ));
                }
                let trace = lstm
                    .forward(x, None, train, &dropout_masks.interlayer)
                    .map_err(|e| tensor_err(origin, e))?;
                let last = trace
                    .sequence
                    .narrow(1, length - 1, 1)
                    .and_then(|t| t.squeeze(1))
                    .map_err(|e| tensor_err(origin, e))?;
                linear_forward(&last, &head.0, Some(&head.1), train)
                    .map_err(|e| tensor_err(origin, e))?
            }
            (Inner::Gru { gru, fc }, ModelConfig::SoftSensor(cfg)) => {
                if channels != cfg.in_channels {
                    return Err(RecurrentError::new(
                        ErrorKind::Width,
                        "x",
                        origin,
                        format!("输入通道数 {channels} 与期望 {} 不符", cfg.in_channels),
                    ));
                }
                let trace = gru
                    .forward(x, None, train, &dropout_masks.interlayer)
                    .map_err(|e| tensor_err(origin, e))?;
                let seq = if train && cfg.dropout_rate > 0.0 {
                    let Some(readout_mask) = dropout_masks.readout.as_ref() else {
                        return Err(RecurrentError::new(
                            ErrorKind::InvalidConfig,
                            "dropout_masks.readout",
                            origin,
                            "GRU 训练态缺少 readout dropout 掩码",
                        ));
                    };
                    apply_dropout(&trace.sequence, readout_mask, cfg.dropout_rate)
                        .map_err(|e| tensor_err(origin, e))?
                } else {
                    trace.sequence
                };
                let last = seq
                    .narrow(1, length - 1, 1)
                    .and_then(|t| t.squeeze(1))
                    .map_err(|e| tensor_err(origin, e))?;
                linear_forward(&last, &fc.0, Some(&fc.1), train)
                    .map_err(|e| tensor_err(origin, e))?
            }
            _ => unreachable!(),
        };
        check_finite(&result, "prediction").map_err(|e| tensor_err(origin, e))?;
        ctx.check()?;
        Ok(result)
    }

    /// 直接调用底层循环模块，用于核对零初态/非零初态及逐层状态轨迹。
    pub fn forward_core(
        &self,
        sequence: &Tensor,
        initial: Option<&CoreState>,
        train: bool,
        interlayer_masks: &[Tensor],
        ctx: &RunContext,
    ) -> Result<CoreTrace, RecurrentError> {
        let origin = self.kind.id();
        ctx.check()?;
        let out = match self.inner.as_ref() {
            Inner::ForecastingLstm { lstm, .. } | Inner::VanillaLstm { lstm, .. } => {
                let state = match initial {
                    Some(s) => {
                        let Some(cell) = &s.cell else {
                            return Err(RecurrentError::new(
                                ErrorKind::InvalidConfig,
                                "initial_state.cell",
                                origin,
                                "LSTM 非零初态必须同时提供 hidden 与 cell",
                            ));
                        };
                        Some(LstmState {
                            hidden: s.hidden.clone(),
                            cell: cell.clone(),
                        })
                    }
                    None => None,
                };
                let trace = lstm
                    .forward(sequence, state.as_ref(), train, interlayer_masks)
                    .map_err(|e| tensor_err(origin, e))?;
                CoreTrace {
                    sequence: trace.sequence,
                    hidden: trace.hidden,
                    cell: Some(trace.cell),
                }
            }
            Inner::Gru { gru, .. } => {
                let h0 = initial.map(|s| &s.hidden);
                let trace = gru
                    .forward(sequence, h0, train, interlayer_masks)
                    .map_err(|e| tensor_err(origin, e))?;
                CoreTrace {
                    sequence: trace.sequence,
                    hidden: trace.hidden,
                    cell: None,
                }
            }
            Inner::Linear { .. } => {
                return Err(RecurrentError::new(
                    ErrorKind::InvalidConfig,
                    "core",
                    origin,
                    "Linear 模型没有底层循环核心",
                ));
            }
        };
        ctx.check()?;
        Ok(out)
    }
}

fn apply_forecast_head(
    encoded: &Tensor,
    projection: Option<&(Tensor, Tensor)>,
    batch: usize,
    cfg: &ForecastingConfig,
    train: bool,
    origin: &str,
) -> Result<Tensor, RecurrentError> {
    if let Some((pw, pb)) = projection {
        let flat = encoded
            .reshape((batch, cfg.seq_len * cfg.enc_in))
            .map_err(|e| tensor_err(origin, e))?;
        linear_forward(&flat, pw, Some(pb), train).map_err(|e| tensor_err(origin, e))
    } else {
        Ok(encoded.clone())
    }
}

fn expected_param_shapes(kind: ModelKind, config: &ModelConfig) -> BTreeMap<String, Vec<usize>> {
    let mut map = BTreeMap::new();
    match (kind, config) {
        (ModelKind::ForecastingLstm, ModelConfig::Forecasting(cfg)) => {
            let h = cfg.effective_pred_len();
            let layers = cfg.e_layers.unwrap();
            insert_lstm_shapes(&mut map, "lstm.", cfg.seq_len, h, layers);
            if cfg.task_name == "classification" {
                let nc = cfg.num_class.unwrap();
                map.insert(
                    "projection.weight".into(),
                    vec![nc, cfg.enc_in * cfg.seq_len],
                );
                map.insert("projection.bias".into(), vec![nc]);
            }
        }
        (ModelKind::Linear, ModelConfig::Forecasting(cfg)) => {
            let h = cfg.effective_pred_len();
            map.insert("Linear.weight".into(), vec![h, cfg.seq_len]);
            map.insert("Linear.bias".into(), vec![h]);
            if cfg.task_name == "classification" {
                let nc = cfg.num_class.unwrap();
                map.insert(
                    "projection.weight".into(),
                    vec![nc, cfg.enc_in * cfg.seq_len],
                );
                map.insert("projection.bias".into(), vec![nc]);
            }
        }
        (ModelKind::VanillaLstm, ModelConfig::SoftSensor(cfg)) => {
            insert_lstm_shapes(
                &mut map,
                "lstm.",
                cfg.in_channels,
                cfg.hidden_size,
                cfg.num_layers,
            );
            map.insert("head.weight".into(), vec![cfg.output_size, cfg.hidden_size]);
            map.insert("head.bias".into(), vec![cfg.output_size]);
        }
        (ModelKind::Gru, ModelConfig::SoftSensor(cfg)) => {
            let dirs = cfg.num_directions();
            for l in 0..cfg.num_layers {
                let in_dim = if l == 0 {
                    cfg.in_channels
                } else {
                    cfg.hidden_size * dirs
                };
                for d in 0..dirs {
                    let suffix = if d == 1 { "_reverse" } else { "" };
                    map.insert(
                        format!("gru.weight_ih_l{l}{suffix}"),
                        vec![3 * cfg.hidden_size, in_dim],
                    );
                    map.insert(
                        format!("gru.weight_hh_l{l}{suffix}"),
                        vec![3 * cfg.hidden_size, cfg.hidden_size],
                    );
                    map.insert(
                        format!("gru.bias_ih_l{l}{suffix}"),
                        vec![3 * cfg.hidden_size],
                    );
                    map.insert(
                        format!("gru.bias_hh_l{l}{suffix}"),
                        vec![3 * cfg.hidden_size],
                    );
                }
            }
            map.insert(
                "fc.weight".into(),
                vec![cfg.output_size, cfg.hidden_size * dirs],
            );
            map.insert("fc.bias".into(), vec![cfg.output_size]);
        }
        _ => {}
    }
    map
}

/// 将具名张量映射编码为裸 `safetensors` 字节流（用于检查点与缺键兼容性校验）。
pub fn encode_named_safetensors(
    map: &NamedTensors,
    origin: &str,
) -> Result<Vec<u8>, RecurrentError> {
    safetensors::serialize(map, None).map_err(|e| {
        RecurrentError::new(
            ErrorKind::IncompatibleCheckpoint,
            "weights",
            origin,
            format!("无法编码 safetensors：{e}"),
        )
    })
}

/// 解码裸 `safetensors` 字节流为具名张量映射。
pub fn decode_named_safetensors(
    bytes: &[u8],
    origin: &str,
) -> Result<NamedTensors, RecurrentError> {
    let map = candle_core::safetensors::load_buffer(bytes, &Device::Cpu).map_err(|e| {
        RecurrentError::new(
            ErrorKind::IncompatibleCheckpoint,
            "weights",
            origin,
            format!("无法解码 safetensors：{e}"),
        )
    })?;
    Ok(map.into_iter().collect())
}

fn insert_lstm_shapes(
    map: &mut BTreeMap<String, Vec<usize>>,
    prefix: &str,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
) {
    for l in 0..num_layers {
        let in_dim = if l == 0 { input_size } else { hidden_size };
        map.insert(
            format!("{prefix}weight_ih_l{l}"),
            vec![4 * hidden_size, in_dim],
        );
        map.insert(
            format!("{prefix}weight_hh_l{l}"),
            vec![4 * hidden_size, hidden_size],
        );
        map.insert(format!("{prefix}bias_ih_l{l}"), vec![4 * hidden_size]);
        map.insert(format!("{prefix}bias_hh_l{l}"), vec![4 * hidden_size]);
    }
}
