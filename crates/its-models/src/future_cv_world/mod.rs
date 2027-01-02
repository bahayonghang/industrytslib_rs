//! FutureCV 条件世界模型族（#26，4.0.1-cpu-9，7 个规范 ID，方案 A）。

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use candle_core::{DType, Device, Tensor, Var};
use its_core::Error;
use serde::{Deserialize, Serialize};

pub use crate::multiscale_mamba::{NamedTensors, weights_sha256};

pub mod cond_mamba_moe;
pub mod direct_fusion;
pub mod inverted;
pub mod mamba_cross_attn;
pub mod package;
pub mod paper_aligned;
pub mod shared;

pub const FUTURE_CV_COND_MAMBA_MOE_WORLD_ID: &str =
    "time_series:forecasting:FutureCVCondMambaMoEWorld";
pub const FUTURE_CV_DIRECT_FUSION_WORLD_MODEL_ID: &str =
    "time_series:forecasting:FutureCVDirectFusionWorldModel";
pub const FUTURE_CV_INVERTED_WORLD_MODEL_ID: &str =
    "time_series:forecasting:FutureCVInvertedWorldModel";
pub const FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID: &str =
    "time_series:forecasting:FutureCVMambaCrossAttnOnly";
pub const FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID: &str =
    "time_series:forecasting:FutureCVPaperAlignedWorldModel";
pub const FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID: &str =
    "time_series:forecasting:FutureCVPaperAlignedWorldModelConcatFusion";
pub const FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID: &str =
    "time_series:forecasting:FutureCVPaperAlignedWorldModelOracleZeroed";

pub const PINNED_MAMBA_SSM_REV: &str = "9beb79e76dcb109d99e82ffe9a7e3d89af17740c";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FutureCvWorldErrorKind {
    InvalidConfig,
    InvalidInput,
    UnsupportedTask,
    IncompatibleCheckpoint,
    Tensor,
    Io,
    Core,
}

#[derive(Clone, Debug)]
pub struct FutureCvWorldError {
    pub kind: FutureCvWorldErrorKind,
    pub core_code: Option<&'static str>,
    pub field: String,
    pub origin: String,
    pub reason: String,
}

impl FutureCvWorldError {
    pub fn new(
        kind: FutureCvWorldErrorKind,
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
            FutureCvWorldErrorKind::InvalidConfig => "invalid_config",
            FutureCvWorldErrorKind::InvalidInput | FutureCvWorldErrorKind::UnsupportedTask => {
                "invalid_inputs"
            }
            FutureCvWorldErrorKind::IncompatibleCheckpoint => "invalid_checkpoint",
            FutureCvWorldErrorKind::Tensor => "tensor_error",
            FutureCvWorldErrorKind::Io => "io",
            FutureCvWorldErrorKind::Core => "invalid_model",
        });
        Error::new(
            code,
            self.field.clone(),
            self.origin.clone(),
            self.reason.clone(),
        )
    }
}

impl fmt::Display for FutureCvWorldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}/{}] {}", self.origin, self.field, self.reason)
    }
}

impl std::error::Error for FutureCvWorldError {}

impl From<Error> for FutureCvWorldError {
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
            Some("invalid_config") => FutureCvWorldErrorKind::InvalidConfig,
            Some("invalid_inputs") => FutureCvWorldErrorKind::InvalidInput,
            Some("invalid_checkpoint") | Some("invalid_package") => {
                FutureCvWorldErrorKind::IncompatibleCheckpoint
            }
            _ => FutureCvWorldErrorKind::Core,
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

impl From<FutureCvWorldError> for Error {
    fn from(err: FutureCvWorldError) -> Self {
        err.to_core_error()
    }
}

impl From<crate::graph_lf_world::GraphLfWorldError> for FutureCvWorldError {
    fn from(err: crate::graph_lf_world::GraphLfWorldError) -> Self {
        let kind = match err.kind {
            crate::graph_lf_world::GraphLfWorldErrorKind::InvalidConfig => {
                FutureCvWorldErrorKind::InvalidConfig
            }
            crate::graph_lf_world::GraphLfWorldErrorKind::InvalidInput => {
                FutureCvWorldErrorKind::InvalidInput
            }
            crate::graph_lf_world::GraphLfWorldErrorKind::UnsupportedTask => {
                FutureCvWorldErrorKind::UnsupportedTask
            }
            crate::graph_lf_world::GraphLfWorldErrorKind::IncompatibleCheckpoint => {
                FutureCvWorldErrorKind::IncompatibleCheckpoint
            }
            crate::graph_lf_world::GraphLfWorldErrorKind::Tensor => FutureCvWorldErrorKind::Tensor,
            crate::graph_lf_world::GraphLfWorldErrorKind::Io => FutureCvWorldErrorKind::Io,
            crate::graph_lf_world::GraphLfWorldErrorKind::Core => FutureCvWorldErrorKind::Core,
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

impl From<crate::multiscale_mamba::MultiscaleMambaError> for FutureCvWorldError {
    fn from(err: crate::multiscale_mamba::MultiscaleMambaError) -> Self {
        let kind = match err.kind {
            crate::multiscale_mamba::MultiscaleMambaErrorKind::InvalidConfig => {
                FutureCvWorldErrorKind::InvalidConfig
            }
            crate::multiscale_mamba::MultiscaleMambaErrorKind::InvalidInput => {
                FutureCvWorldErrorKind::InvalidInput
            }
            crate::multiscale_mamba::MultiscaleMambaErrorKind::IncompatibleCheckpoint => {
                FutureCvWorldErrorKind::IncompatibleCheckpoint
            }
            crate::multiscale_mamba::MultiscaleMambaErrorKind::Tensor => {
                FutureCvWorldErrorKind::Tensor
            }
            crate::multiscale_mamba::MultiscaleMambaErrorKind::Io => FutureCvWorldErrorKind::Io,
            crate::multiscale_mamba::MultiscaleMambaErrorKind::Core => FutureCvWorldErrorKind::Core,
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

impl From<crate::mamba::MambaError> for FutureCvWorldError {
    fn from(err: crate::mamba::MambaError) -> Self {
        let kind = match err.kind {
            crate::mamba::MambaErrorKind::InvalidConfig => FutureCvWorldErrorKind::InvalidConfig,
            crate::mamba::MambaErrorKind::InvalidInput => FutureCvWorldErrorKind::InvalidInput,
            crate::mamba::MambaErrorKind::UnsupportedTask => {
                FutureCvWorldErrorKind::UnsupportedTask
            }
            crate::mamba::MambaErrorKind::IncompatibleCheckpoint => {
                FutureCvWorldErrorKind::IncompatibleCheckpoint
            }
            crate::mamba::MambaErrorKind::Tensor => FutureCvWorldErrorKind::Tensor,
            crate::mamba::MambaErrorKind::Io => FutureCvWorldErrorKind::Io,
            crate::mamba::MambaErrorKind::Core => FutureCvWorldErrorKind::Core,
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

impl From<crate::future_cv::FutureCvError> for FutureCvWorldError {
    fn from(err: crate::future_cv::FutureCvError) -> Self {
        let kind = match err.kind {
            crate::future_cv::FutureCvErrorKind::InvalidConfig => {
                FutureCvWorldErrorKind::InvalidConfig
            }
            crate::future_cv::FutureCvErrorKind::InvalidInput
            | crate::future_cv::FutureCvErrorKind::UnsupportedCapability => {
                FutureCvWorldErrorKind::InvalidInput
            }
            crate::future_cv::FutureCvErrorKind::IncompatibleCheckpoint => {
                FutureCvWorldErrorKind::IncompatibleCheckpoint
            }
            crate::future_cv::FutureCvErrorKind::Tensor => FutureCvWorldErrorKind::Tensor,
            crate::future_cv::FutureCvErrorKind::Io => FutureCvWorldErrorKind::Io,
            crate::future_cv::FutureCvErrorKind::Core => FutureCvWorldErrorKind::Core,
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

impl From<FutureCvWorldError> for crate::future_cv::FutureCvError {
    fn from(err: FutureCvWorldError) -> Self {
        let kind = match err.kind {
            FutureCvWorldErrorKind::InvalidConfig => {
                crate::future_cv::FutureCvErrorKind::InvalidConfig
            }
            FutureCvWorldErrorKind::InvalidInput => {
                crate::future_cv::FutureCvErrorKind::InvalidInput
            }
            FutureCvWorldErrorKind::UnsupportedTask => {
                crate::future_cv::FutureCvErrorKind::UnsupportedCapability
            }
            FutureCvWorldErrorKind::IncompatibleCheckpoint => {
                crate::future_cv::FutureCvErrorKind::IncompatibleCheckpoint
            }
            FutureCvWorldErrorKind::Tensor => crate::future_cv::FutureCvErrorKind::Tensor,
            FutureCvWorldErrorKind::Io => crate::future_cv::FutureCvErrorKind::Io,
            FutureCvWorldErrorKind::Core => crate::future_cv::FutureCvErrorKind::Core,
        };
        let mut out = crate::future_cv::FutureCvError::new(kind, err.field, err.origin, err.reason);
        out.core_code = err.core_code;
        out
    }
}

fn default_norm_key_substrings() -> Vec<String> {
    vec!["norm".into(), "_ln.".into()]
}

/// 精确匹配 `tools/reference/future_cv_world.py::INIT_SPEC`（含 `norm_key_substrings: ["norm", "_ln."]`）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FutureCvInitSpec {
    pub scheme: String,
    pub fnv_offset: u64,
    pub fnv_prime: u64,
    #[serde(default = "default_norm_key_substrings")]
    pub norm_key_substrings: Vec<String>,
    pub norm_weight_center: f32,
    pub norm_weight_scale: f32,
    pub norm_bias_center: f32,
    pub norm_bias_scale: f32,
    pub a_log_center: f32,
    pub a_log_scale: f32,
    pub d_skip_center: f32,
    pub d_skip_scale: f32,
    pub dt_bias_center: f32,
    pub dt_bias_scale: f32,
    pub weight_center: f32,
    pub weight_scale: f32,
    pub bias_center: f32,
    pub bias_scale: f32,
}

impl Default for FutureCvInitSpec {
    fn default() -> Self {
        Self {
            scheme: "fnv1a64_splitmix64_f32_v1".into(),
            fnv_offset: 14_695_981_039_346_656_037,
            fnv_prime: 1_099_511_628_211,
            norm_key_substrings: default_norm_key_substrings(),
            norm_weight_center: 1.0,
            norm_weight_scale: 0.05,
            norm_bias_center: 0.0,
            norm_bias_scale: 0.02,
            a_log_center: 0.0,
            a_log_scale: 0.3,
            d_skip_center: 1.0,
            d_skip_scale: 0.1,
            dt_bias_center: -1.0,
            dt_bias_scale: 0.3,
            weight_center: 0.0,
            weight_scale: 0.12,
            bias_center: 0.0,
            bias_scale: 0.04,
        }
    }
}

impl FutureCvInitSpec {
    pub fn validate(&self, origin: &str) -> Result<(), FutureCvWorldError> {
        if self.scheme != "fnv1a64_splitmix64_f32_v1" {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "init_spec.scheme",
                origin,
                "不支持的确定性初始化方案",
            ));
        }
        if self.norm_key_substrings.iter().any(|s| s.is_empty()) {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "init_spec.norm_key_substrings",
                origin,
                "norm_key_substrings 不能包含空字符串",
            ));
        }
        for (name, val) in [
            ("norm_weight_center", self.norm_weight_center),
            ("norm_weight_scale", self.norm_weight_scale),
            ("norm_bias_center", self.norm_bias_center),
            ("norm_bias_scale", self.norm_bias_scale),
            ("a_log_center", self.a_log_center),
            ("a_log_scale", self.a_log_scale),
            ("d_skip_center", self.d_skip_center),
            ("d_skip_scale", self.d_skip_scale),
            ("dt_bias_center", self.dt_bias_center),
            ("dt_bias_scale", self.dt_bias_scale),
            ("weight_center", self.weight_center),
            ("weight_scale", self.weight_scale),
            ("bias_center", self.bias_center),
            ("bias_scale", self.bias_scale),
        ] {
            if !val.is_finite() {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    name,
                    origin,
                    "初始化参数含非有限值",
                ));
            }
        }
        Ok(())
    }

    pub fn param_center_scale(&self, key: &str, ndim: usize) -> (f32, f32) {
        if key.ends_with("A_log") || key.ends_with("a_log") {
            return (self.a_log_center, self.a_log_scale);
        }
        if key.ends_with(".D") || key == "D" || key.ends_with(".d_skip") {
            return (self.d_skip_center, self.d_skip_scale);
        }
        if key.ends_with("dt_proj.bias") {
            return (self.dt_bias_center, self.dt_bias_scale);
        }
        let is_norm = self
            .norm_key_substrings
            .iter()
            .any(|tok| key.contains(tok.as_str()));
        if key.ends_with("affine_weight")
            || key.ends_with(".gamma")
            || key.ends_with(".mult_bias")
            || (is_norm && (key.ends_with(".weight") || key.ends_with("._weight")))
        {
            return (self.norm_weight_center, self.norm_weight_scale);
        }
        if key.ends_with("affine_bias")
            || (is_norm && (key.ends_with(".bias") || key.ends_with("._bias")))
        {
            return (self.norm_bias_center, self.norm_bias_scale);
        }
        if ndim == 1 {
            return (self.bias_center, self.bias_scale);
        }
        (self.weight_center, self.weight_scale)
    }

    pub fn gen_tensor(
        &self,
        seed: u64,
        key: &str,
        shape: &[usize],
        origin: &str,
    ) -> Result<Tensor, FutureCvWorldError> {
        let mut h = self.fnv_offset;
        for b in seed.to_le_bytes().iter().chain(key.as_bytes()) {
            h = (h ^ (*b as u64)).wrapping_mul(self.fnv_prime);
        }
        let total = shape.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d).ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    key,
                    origin,
                    "张量元素数溢出",
                )
            })
        })?;
        let (center, scale) = self.param_center_scale(key, shape.len());
        let inv = 1.0_f32 / 8_388_608.0_f32;
        let mut data = Vec::with_capacity(total);
        let mut state = h;
        for _ in 0..total {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) * inv - 1.0_f32;
            data.push(scale * u + center);
        }
        Tensor::from_vec(data, shape, &Device::Cpu).map_err(|e| tensor_err(origin, key, e))
    }
}

pub fn tensor_err(origin: &str, field: &str, err: candle_core::Error) -> FutureCvWorldError {
    let _ = err;
    FutureCvWorldError::new(
        FutureCvWorldErrorKind::Tensor,
        field,
        origin,
        "张量计算失败",
    )
}

pub fn check_exact_keys(
    map: &NamedTensors,
    expected: &BTreeSet<String>,
    origin: &str,
    label: &str,
) -> Result<(), FutureCvWorldError> {
    if let Some(missing) = expected.iter().find(|k| !map.contains_key(*k)) {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::IncompatibleCheckpoint,
            missing.clone(),
            origin,
            format!("缺少必需{label}键"),
        ));
    }
    if let Some(extra) = map.keys().find(|k| !expected.contains(*k)) {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::IncompatibleCheckpoint,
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
) -> Result<Tensor, FutureCvWorldError> {
    let t = map.get(key).ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            "缺少必需张量键",
        )
    })?;
    if t.dtype() != DType::F32 {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            "张量类型须为 F32",
        ));
    }
    if t.dims() != expected_shape {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            "张量形状与模型配置不符",
        ));
    }
    Ok(t.clone())
}

pub fn check_dropout_zero(dropout: f64, origin: &str) -> Result<(), FutureCvWorldError> {
    if !dropout.is_finite() || dropout != 0.0 {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "dropout",
            origin,
            "当前仅支持确定性 dropout=0.0",
        ));
    }
    Ok(())
}

pub fn check_finite_f32(t: &Tensor, origin: &str, field: &str) -> Result<(), FutureCvWorldError> {
    if t.dtype() != DType::F32 || !t.device().is_cpu() {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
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
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            field,
            origin,
            "张量含非有限值",
        ));
    }
    Ok(())
}

pub(crate) fn tensor_has_nonzero_f32(t: &Tensor) -> bool {
    t.detach()
        .contiguous()
        .and_then(|v| v.flatten_all())
        .and_then(|v| v.to_vec1::<f32>())
        .map(|vals| vals.iter().any(|&x| x.is_finite() && x != 0.0_f32))
        .unwrap_or(false)
}

/// 将具名张量表包装为独立叶子 `Var`，便于精确反向传播与 NamedAdam 参数更新。
pub fn wrap_leaf_vars(
    params: &NamedTensors,
    origin: &str,
) -> Result<NamedTensors, FutureCvWorldError> {
    let mut out = NamedTensors::new();
    for (k, t) in params {
        let detached = t
            .detach()
            .contiguous()
            .map_err(|e| tensor_err(origin, k, e))?;
        let var = Var::from_tensor(&detached).map_err(|e| tensor_err(origin, k, e))?;
        out.insert(k.clone(), var.as_tensor().clone());
    }
    Ok(out)
}

/// 从主输出 `[B, H, C_out]` 提取末通道 `fcao` 别名 `[B, H, 1]`（对齐 `world_model_contract.fcao_alias_from_main`）。
pub fn fcao_alias_from_main(y_main: &Tensor, origin: &str) -> Result<Tensor, FutureCvWorldError> {
    let (_, _, c_out) = y_main
        .dims3()
        .map_err(|e| tensor_err(origin, "y_main", e))?;
    if c_out == 0 {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "y_main",
            origin,
            "主输出通道数不能为 0",
        ));
    }
    y_main
        .narrow(2, c_out - 1, 1)
        .and_then(|t| t.contiguous())
        .map_err(|e| tensor_err(origin, "y_fcao", e))
}

pub trait FutureCvWorldModel {
    fn id(&self) -> &'static str;
    fn task(&self) -> &str;
    fn named_parameters(&self) -> NamedTensors;
    fn f32_buffers(&self) -> Result<NamedTensors, FutureCvWorldError>;
    fn i64_buffers(&self) -> BTreeMap<String, i64> {
        BTreeMap::new()
    }
    fn config_json(&self) -> Result<serde_json::Value, FutureCvWorldError>;
    fn weights_sha256(&self) -> Result<String, FutureCvWorldError> {
        weights_sha256(&self.named_parameters(), self.id()).map_err(FutureCvWorldError::from)
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use its_core::{Error, RunContext};

    use super::{FutureCvInitSpec, FutureCvWorldError, FutureCvWorldErrorKind};

    #[test]
    fn preserves_core_error_codes_including_resource_and_deadline() {
        for (input_code, expected_code, expected_kind) in [
            (
                "resource_exhausted",
                "resource_exhausted",
                FutureCvWorldErrorKind::Core,
            ),
            (
                "deadline_exceeded",
                "deadline_exceeded",
                FutureCvWorldErrorKind::Core,
            ),
            ("cancelled", "cancelled", FutureCvWorldErrorKind::Core),
            ("timeout", "timeout", FutureCvWorldErrorKind::Core),
            (
                "out_of_memory",
                "out_of_memory",
                FutureCvWorldErrorKind::Core,
            ),
            (
                "resource_limit",
                "out_of_memory",
                FutureCvWorldErrorKind::Core,
            ),
            (
                "invalid_package",
                "invalid_package",
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
            ),
            (
                "invalid_config",
                "invalid_config",
                FutureCvWorldErrorKind::InvalidConfig,
            ),
            (
                "invalid_inputs",
                "invalid_inputs",
                FutureCvWorldErrorKind::InvalidInput,
            ),
            (
                "invalid_checkpoint",
                "invalid_checkpoint",
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
            ),
        ] {
            let core_err = Error::new(input_code, "f", "origin", "msg");
            let fcv_err = FutureCvWorldError::from(core_err);
            assert_eq!(fcv_err.kind, expected_kind, "code={input_code}");
            assert_eq!(fcv_err.to_core_error().code, expected_code);
        }

        let tiny_ctx = RunContext::new(8, None);
        let oom_core = tiny_ctx.reserve(1024).unwrap_err();
        assert_eq!(oom_core.code, "resource_exhausted");
        assert_eq!(
            FutureCvWorldError::from(oom_core).to_core_error().code,
            "resource_exhausted"
        );

        let expired_ctx = RunContext::new(1024, Some(Instant::now()));
        std::thread::sleep(Duration::from_millis(2));
        let deadline_core = expired_ctx.check().unwrap_err();
        assert_eq!(deadline_core.code, "deadline_exceeded");
        assert_eq!(
            FutureCvWorldError::from(deadline_core).to_core_error().code,
            "deadline_exceeded"
        );
    }

    #[test]
    fn init_spec_matches_ln_substrings() {
        let spec = FutureCvInitSpec::default();
        assert_eq!(spec.param_center_scale("hist_ln.weight", 1), (1.0, 0.05));
        assert_eq!(spec.param_center_scale("hist_ln.bias", 1), (0.0, 0.02));
        assert_eq!(
            spec.param_center_scale("blocks.0.norm.weight", 1),
            (1.0, 0.05)
        );
        assert_eq!(spec.param_center_scale("head.0.weight", 2), (0.0, 0.12));
        assert_eq!(spec.param_center_scale("head.0.bias", 1), (0.0, 0.04));
    }

    #[test]
    fn converts_world_error_to_future_cv_error_uniformly() {
        use crate::future_cv::{FutureCvError, FutureCvErrorKind};

        for (src_kind, dst_kind) in [
            (
                FutureCvWorldErrorKind::InvalidConfig,
                FutureCvErrorKind::InvalidConfig,
            ),
            (
                FutureCvWorldErrorKind::InvalidInput,
                FutureCvErrorKind::InvalidInput,
            ),
            (
                FutureCvWorldErrorKind::UnsupportedTask,
                FutureCvErrorKind::UnsupportedCapability,
            ),
            (
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                FutureCvErrorKind::IncompatibleCheckpoint,
            ),
            (FutureCvWorldErrorKind::Tensor, FutureCvErrorKind::Tensor),
            (FutureCvWorldErrorKind::Io, FutureCvErrorKind::Io),
            (FutureCvWorldErrorKind::Core, FutureCvErrorKind::Core),
        ] {
            let mut err = FutureCvWorldError::new(src_kind, "field", "origin", "reason");
            err.core_code = Some("deadline_exceeded");
            let converted: FutureCvError = err.into();
            assert_eq!(converted.kind, dst_kind);
            assert_eq!(converted.core_code, Some("deadline_exceeded"));
            assert_eq!(converted.field, "field");
            assert_eq!(converted.origin, "origin");
            assert_eq!(converted.reason, "reason");
        }
    }
}
