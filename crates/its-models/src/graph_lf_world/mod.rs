//! 图预测、TimeMixer、低频条件世界模型与 FutureCV 适配器模型族（#25，4.0.1-cpu-8）。

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use candle_core::{DType, Tensor};
use its_core::Error;

pub use crate::multiscale_mamba::{InitSpec, NamedTensors, weights_sha256};

pub mod dag;
pub mod fcv_timemixer;
pub mod gcgnet;
pub mod gtfts;
pub mod lfcond_mamba;
pub mod lfcond_patchtst;
pub mod lfcond_shared;
pub mod lfcond_timemixer;
pub mod package;
pub mod timemixer;

pub const TIMEMIXER_ID: &str = "time_series:forecasting:TimeMixer";
pub const GCGNET_ID: &str = "time_series:forecasting:GCGNet";
pub const GTFTS_ID: &str = "time_series:forecasting:GTFTS";
pub const DAG_ID: &str = "time_series:forecasting:DAG";
pub const LFCOND_MAMBA_MOE_WORLD_ID: &str = "time_series:forecasting:LFCondMambaMoEWorld";
pub const LFCOND_PATCHTST_WORLD_ID: &str = "time_series:forecasting:LFCondPatchTSTWorld";
pub const LFCOND_TIMEMIXER_WORLD_ID: &str = "time_series:forecasting:LFCondTimeMixerWorld";
pub const FUTURE_CV_ADAPTER_TIMEMIXER_ID: &str = "time_series:forecasting:FutureCVAdapterTimeMixer";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GraphLfWorldErrorKind {
    InvalidConfig,
    InvalidInput,
    UnsupportedTask,
    IncompatibleCheckpoint,
    Tensor,
    Io,
    Core,
}

#[derive(Clone, Debug)]
pub struct GraphLfWorldError {
    pub kind: GraphLfWorldErrorKind,
    pub core_code: Option<&'static str>,
    pub field: String,
    pub origin: String,
    pub reason: String,
}

impl GraphLfWorldError {
    pub fn new(
        kind: GraphLfWorldErrorKind,
        field: impl Into<String>,
        origin: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            core_code: None,
            field: field.into(),
            origin: origin.into(),
            reason: reason.into(),
        }
    }

    pub fn to_core_error(&self) -> Error {
        let code = self.core_code.unwrap_or(match self.kind {
            GraphLfWorldErrorKind::InvalidConfig => "invalid_config",
            GraphLfWorldErrorKind::InvalidInput | GraphLfWorldErrorKind::UnsupportedTask => {
                "invalid_inputs"
            }
            GraphLfWorldErrorKind::IncompatibleCheckpoint => "invalid_checkpoint",
            GraphLfWorldErrorKind::Tensor => "tensor_error",
            GraphLfWorldErrorKind::Io => "io",
            GraphLfWorldErrorKind::Core => "invalid_model",
        });
        Error::new(
            code,
            self.field.clone(),
            self.origin.clone(),
            self.reason.clone(),
        )
    }
}

impl fmt::Display for GraphLfWorldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}/{}] {}", self.origin, self.field, self.reason)
    }
}

impl std::error::Error for GraphLfWorldError {}

impl From<Error> for GraphLfWorldError {
    fn from(err: Error) -> Self {
        let code = match err.code {
            "cancelled" => Some("cancelled"),
            "timeout" => Some("timeout"),
            "deadline_exceeded" => Some("deadline_exceeded"),
            "out_of_memory" | "resource_limit" => Some("out_of_memory"),
            "resource_exhausted" => Some("resource_exhausted"),
            "invalid_package" => Some("invalid_package"),
            "invalid_config" => Some("invalid_config"),
            "invalid_inputs" => Some("invalid_inputs"),
            "invalid_checkpoint" => Some("invalid_checkpoint"),
            _ => None,
        };
        let kind = match code {
            Some("invalid_config") => GraphLfWorldErrorKind::InvalidConfig,
            Some("invalid_inputs") => GraphLfWorldErrorKind::InvalidInput,
            Some("invalid_checkpoint") | Some("invalid_package") => {
                GraphLfWorldErrorKind::IncompatibleCheckpoint
            }
            _ => GraphLfWorldErrorKind::Core,
        };
        Self {
            kind,
            core_code: code,
            field: err.field,
            origin: err.origin,
            reason: err.reason,
        }
    }
}

impl From<GraphLfWorldError> for Error {
    fn from(err: GraphLfWorldError) -> Self {
        err.to_core_error()
    }
}

impl From<crate::multiscale_mamba::MultiscaleMambaError> for GraphLfWorldError {
    fn from(err: crate::multiscale_mamba::MultiscaleMambaError) -> Self {
        let kind = match err.kind {
            crate::multiscale_mamba::MultiscaleMambaErrorKind::InvalidConfig => {
                GraphLfWorldErrorKind::InvalidConfig
            }
            crate::multiscale_mamba::MultiscaleMambaErrorKind::InvalidInput => {
                GraphLfWorldErrorKind::InvalidInput
            }
            crate::multiscale_mamba::MultiscaleMambaErrorKind::IncompatibleCheckpoint => {
                GraphLfWorldErrorKind::IncompatibleCheckpoint
            }
            crate::multiscale_mamba::MultiscaleMambaErrorKind::Tensor => {
                GraphLfWorldErrorKind::Tensor
            }
            crate::multiscale_mamba::MultiscaleMambaErrorKind::Io => GraphLfWorldErrorKind::Io,
            crate::multiscale_mamba::MultiscaleMambaErrorKind::Core => GraphLfWorldErrorKind::Core,
        };
        Self {
            kind,
            core_code: err.core_code,
            field: err.field,
            origin: err.origin,
            reason: err.reason,
        }
    }
}

impl From<crate::mamba::MambaError> for GraphLfWorldError {
    fn from(err: crate::mamba::MambaError) -> Self {
        let kind = match err.kind {
            crate::mamba::MambaErrorKind::InvalidConfig => GraphLfWorldErrorKind::InvalidConfig,
            crate::mamba::MambaErrorKind::InvalidInput => GraphLfWorldErrorKind::InvalidInput,
            crate::mamba::MambaErrorKind::UnsupportedTask => GraphLfWorldErrorKind::UnsupportedTask,
            crate::mamba::MambaErrorKind::IncompatibleCheckpoint => {
                GraphLfWorldErrorKind::IncompatibleCheckpoint
            }
            crate::mamba::MambaErrorKind::Tensor => GraphLfWorldErrorKind::Tensor,
            crate::mamba::MambaErrorKind::Io => GraphLfWorldErrorKind::Io,
            crate::mamba::MambaErrorKind::Core => GraphLfWorldErrorKind::Core,
        };
        Self {
            kind,
            core_code: err.core_code,
            field: err.field,
            origin: err.origin,
            reason: err.reason,
        }
    }
}

impl From<crate::frequency::FrequencyError> for GraphLfWorldError {
    fn from(err: crate::frequency::FrequencyError) -> Self {
        let kind = match err.kind {
            crate::frequency::FrequencyErrorKind::InvalidConfig
            | crate::frequency::FrequencyErrorKind::UnknownTask => {
                GraphLfWorldErrorKind::InvalidConfig
            }
            crate::frequency::FrequencyErrorKind::UnsupportedTask => {
                GraphLfWorldErrorKind::UnsupportedTask
            }
            crate::frequency::FrequencyErrorKind::InvalidInput
            | crate::frequency::FrequencyErrorKind::OddSumLength
            | crate::frequency::FrequencyErrorKind::ExtraColumn => {
                GraphLfWorldErrorKind::InvalidInput
            }
            crate::frequency::FrequencyErrorKind::IncompatibleCheckpoint => {
                GraphLfWorldErrorKind::IncompatibleCheckpoint
            }
            crate::frequency::FrequencyErrorKind::Tensor => GraphLfWorldErrorKind::Tensor,
            crate::frequency::FrequencyErrorKind::Io => GraphLfWorldErrorKind::Io,
            crate::frequency::FrequencyErrorKind::Core => GraphLfWorldErrorKind::Core,
        };
        Self {
            kind,
            core_code: err.core_code,
            field: err.field,
            origin: err.origin,
            reason: err.reason,
        }
    }
}

impl From<crate::future_cv::FutureCvError> for GraphLfWorldError {
    fn from(err: crate::future_cv::FutureCvError) -> Self {
        let kind = match err.kind {
            crate::future_cv::FutureCvErrorKind::InvalidConfig => {
                GraphLfWorldErrorKind::InvalidConfig
            }
            crate::future_cv::FutureCvErrorKind::InvalidInput
            | crate::future_cv::FutureCvErrorKind::UnsupportedCapability => {
                GraphLfWorldErrorKind::InvalidInput
            }
            crate::future_cv::FutureCvErrorKind::IncompatibleCheckpoint => {
                GraphLfWorldErrorKind::IncompatibleCheckpoint
            }
            crate::future_cv::FutureCvErrorKind::Tensor => GraphLfWorldErrorKind::Tensor,
            crate::future_cv::FutureCvErrorKind::Io => GraphLfWorldErrorKind::Io,
            crate::future_cv::FutureCvErrorKind::Core => GraphLfWorldErrorKind::Core,
        };
        Self {
            kind,
            core_code: err.core_code,
            field: err.field,
            origin: err.origin,
            reason: err.reason,
        }
    }
}

pub fn tensor_err(origin: &str, field: &str, err: candle_core::Error) -> GraphLfWorldError {
    let _ = err;
    GraphLfWorldError::new(GraphLfWorldErrorKind::Tensor, field, origin, "张量计算失败")
}

pub fn check_exact_keys(
    map: &NamedTensors,
    expected: &BTreeSet<String>,
    origin: &str,
    label: &str,
) -> Result<(), GraphLfWorldError> {
    if let Some(missing) = expected.iter().find(|k| !map.contains_key(*k)) {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::IncompatibleCheckpoint,
            missing.clone(),
            origin,
            format!("缺少必需{label}键"),
        ));
    }
    if let Some(extra) = map.keys().find(|k| !expected.contains(*k)) {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::IncompatibleCheckpoint,
            extra.clone(),
            origin,
            format!("存在未登记的{label}键"),
        ));
    }
    Ok(())
}

pub fn require_f32(
    map: &NamedTensors,
    key: &str,
    expected_shape: &[usize],
    origin: &str,
) -> Result<Tensor, GraphLfWorldError> {
    let t = map.get(key).ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            "缺少必需张量键",
        )
    })?;
    if t.dtype() != DType::F32 {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            "张量类型须为 F32",
        ));
    }
    if t.dims() != expected_shape {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            "张量形状与模型配置不符",
        ));
    }
    Ok(t.clone())
}

pub fn check_dropout_zero(dropout: f64, origin: &str) -> Result<(), GraphLfWorldError> {
    if !dropout.is_finite() || dropout != 0.0 {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidConfig,
            "dropout",
            origin,
            "当前仅支持确定性 dropout=0.0",
        ));
    }
    Ok(())
}

pub fn check_finite_f32(t: &Tensor, origin: &str, field: &str) -> Result<(), GraphLfWorldError> {
    if t.dtype() != DType::F32 || !t.device().is_cpu() {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            field,
            origin,
            "输入张量须为 CPU F32",
        ));
    }
    let vals = t
        .detach()
        .contiguous()
        .and_then(|v| v.flatten_all())
        .and_then(|v| v.to_vec1::<f32>())
        .map_err(|e| tensor_err(origin, field, e))?;
    if !vals.iter().all(|x| x.is_finite()) {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            field,
            origin,
            "张量含非有限值",
        ));
    }
    Ok(())
}

pub trait GraphLfWorldModel {
    fn id(&self) -> &'static str;
    fn task(&self) -> &str;
    fn input_channels(&self) -> usize;
    fn named_parameters(&self) -> NamedTensors;
    fn f32_buffers(&self) -> Result<NamedTensors, GraphLfWorldError>;
    fn i64_buffers(&self) -> BTreeMap<String, i64> {
        BTreeMap::new()
    }
    fn config_json(&self) -> Result<serde_json::Value, GraphLfWorldError>;
    fn weights_sha256(&self) -> Result<String, GraphLfWorldError> {
        weights_sha256(&self.named_parameters(), self.id()).map_err(GraphLfWorldError::from)
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use its_core::{Error, RunContext};

    use super::{GraphLfWorldError, GraphLfWorldErrorKind};

    #[test]
    fn preserves_core_error_codes_including_resource_and_deadline() {
        for (input_code, expected_code, expected_kind) in [
            (
                "resource_exhausted",
                "resource_exhausted",
                GraphLfWorldErrorKind::Core,
            ),
            (
                "deadline_exceeded",
                "deadline_exceeded",
                GraphLfWorldErrorKind::Core,
            ),
            ("cancelled", "cancelled", GraphLfWorldErrorKind::Core),
            ("timeout", "timeout", GraphLfWorldErrorKind::Core),
            (
                "out_of_memory",
                "out_of_memory",
                GraphLfWorldErrorKind::Core,
            ),
            (
                "resource_limit",
                "out_of_memory",
                GraphLfWorldErrorKind::Core,
            ),
            (
                "invalid_package",
                "invalid_package",
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
            ),
            (
                "invalid_config",
                "invalid_config",
                GraphLfWorldErrorKind::InvalidConfig,
            ),
            (
                "invalid_inputs",
                "invalid_inputs",
                GraphLfWorldErrorKind::InvalidInput,
            ),
            (
                "invalid_checkpoint",
                "invalid_checkpoint",
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
            ),
        ] {
            let core_err = Error::new(input_code, "f", "origin", "msg");
            let glw_err = GraphLfWorldError::from(core_err);
            assert_eq!(glw_err.kind, expected_kind, "code={input_code}");
            let back = glw_err.to_core_error();
            assert_eq!(back.code, expected_code, "code={input_code}");
        }

        // 真实 RunContext 内存配额不足与超时经由 GraphLfWorldError 往返保持原错误码。
        let tiny_ctx = RunContext::new(8, None);
        let oom_core = tiny_ctx.reserve(1024).unwrap_err();
        assert_eq!(oom_core.code, "resource_exhausted");
        let oom_back = GraphLfWorldError::from(oom_core).to_core_error();
        assert_eq!(oom_back.code, "resource_exhausted");

        let expired_ctx = RunContext::new(1024, Some(Instant::now()));
        std::thread::sleep(Duration::from_millis(2));
        let deadline_core = expired_ctx.check().unwrap_err();
        assert_eq!(deadline_core.code, "deadline_exceeded");
        let deadline_back = GraphLfWorldError::from(deadline_core).to_core_error();
        assert_eq!(deadline_back.code, "deadline_exceeded");
    }
}
