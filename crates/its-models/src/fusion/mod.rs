//! 分钟级质量融合模型族（#27：`OAMNet`、`WaFiNet`、`WaFiNetControlOnly`、`WaFiNetV2`）。

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};

use candle_core::{DType, Device, Tensor};
use its_core::Error;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub mod oamnet;
pub mod package;
pub mod trace;
pub mod wafinet;
pub mod wafinet_v2;

pub use oamnet::{OAMNet, OAMNetConfig, OAMNetOutput};
pub use trace::{AssayRecord, CausalQualityResolution, MinuteTraceRecord, resolve_causal_quality};
pub use wafinet::{WaFiNet, WaFiNetConfig, WaFiNetControlOnly, WaFiNetControlOnlyConfig};
pub use wafinet_v2::{WaFiNetV2, WaFiNetV2Config};

pub const OAMNET_ID: &str = "time_series:fusion:OAMNet";
pub const WAFINET_ID: &str = "time_series:fusion:WaFiNet";
pub const WAFINET_CTRL_ID: &str = "time_series:fusion:WaFiNetControlOnly";
pub const WAFINET_V2_ID: &str = "time_series:fusion:WaFiNetV2";

pub type NamedTensors = BTreeMap<String, Tensor>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FusionErrorKind {
    InvalidConfig,
    InvalidInput,
    IncompatibleCheckpoint,
    Tensor,
    Io,
    Core,
}

#[derive(Clone, Debug)]
pub struct FusionError {
    pub kind: FusionErrorKind,
    pub core_code: Option<&'static str>,
    pub field: String,
    pub origin: String,
    pub reason: String,
}

impl FusionError {
    pub fn new(
        kind: FusionErrorKind,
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

    pub fn python_error_name(&self) -> &'static str {
        match self.kind {
            FusionErrorKind::InvalidConfig | FusionErrorKind::InvalidInput => "ValueError",
            FusionErrorKind::IncompatibleCheckpoint => "missing_key",
            FusionErrorKind::Tensor | FusionErrorKind::Io | FusionErrorKind::Core => "RuntimeError",
        }
    }

    pub fn to_core_error(&self) -> Error {
        let code = self.core_code.unwrap_or(match self.kind {
            FusionErrorKind::InvalidConfig => "invalid_config",
            FusionErrorKind::InvalidInput => "invalid_inputs",
            FusionErrorKind::IncompatibleCheckpoint => "invalid_checkpoint",
            FusionErrorKind::Tensor => "tensor_error",
            FusionErrorKind::Io => "io",
            FusionErrorKind::Core => "invalid_model",
        });
        Error::new(
            code,
            self.field.clone(),
            self.origin.clone(),
            self.reason.clone(),
        )
    }
}

impl fmt::Display for FusionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}/{}] {}", self.origin, self.field, self.reason)
    }
}

impl std::error::Error for FusionError {}

impl From<Error> for FusionError {
    fn from(err: Error) -> Self {
        let code = match err.code {
            "cancelled" => Some("cancelled"),
            "deadline_exceeded" => Some("deadline_exceeded"),
            "resource_exhausted" => Some("resource_exhausted"),
            "invalid_package" => Some("invalid_package"),
            _ => None,
        };
        Self {
            kind: FusionErrorKind::Core,
            core_code: code,
            field: err.field,
            origin: err.origin,
            reason: err.reason,
        }
    }
}

pub(crate) fn tensor_err(origin: &str, field: &str, err: candle_core::Error) -> FusionError {
    FusionError::new(FusionErrorKind::Tensor, field, origin, err.to_string())
}

pub fn resolve_model_name(name: &str) -> Result<&'static str, FusionError> {
    match name {
        OAMNET_ID | "OAMNet" => Ok(OAMNET_ID),
        WAFINET_ID | "WaFiNet" => Ok(WAFINET_ID),
        WAFINET_CTRL_ID | "WaFiNetControlOnly" => Ok(WAFINET_CTRL_ID),
        WAFINET_V2_ID | "WaFiNetV2" => Ok(WAFINET_V2_ID),
        other => Err(FusionError::new(
            FusionErrorKind::InvalidConfig,
            "id",
            "fusion",
            format!("未知融合模型：{other}"),
        )),
    }
}

pub const FNV_OFFSET: u64 = 14695981039346656037;
pub const FNV_PRIME: u64 = 1099511628211;

pub fn fnv1a64(seed: u64, key: &str) -> u64 {
    let mut h = FNV_OFFSET;
    for &b in &seed.to_le_bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(FNV_PRIME);
    }
    for &b in key.as_bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(FNV_PRIME);
    }
    h
}

pub fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// 精确匹配 `fusion.py` 的 53-bit `f64` 确定性初始化公式。
pub fn gen_f32_vec(seed: u64, key: &str, count: usize, center: f64, scale: f64) -> Vec<f32> {
    let mut state = fnv1a64(seed, key);
    let inv = 1.0_f64 / ((1u64 << 53) as f64);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let raw = splitmix64_next(&mut state);
        let u = ((raw >> 11) as f64 * inv) * 2.0_f64 - 1.0_f64;
        out.push((center + scale * u) as f32);
    }
    out
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InitSpec {
    pub scheme: String,
    pub fnv_offset: u64,
    pub fnv_prime: u64,
    pub norm_weight_center: f64,
    pub norm_weight_scale: f64,
    pub weight_center: f64,
    pub weight_scale: f64,
    pub bias_center: f64,
    pub bias_scale: f64,
}

impl Default for InitSpec {
    fn default() -> Self {
        Self {
            scheme: "fnv1a64_splitmix64_f32_v1".into(),
            fnv_offset: FNV_OFFSET,
            fnv_prime: FNV_PRIME,
            norm_weight_center: 1.0,
            norm_weight_scale: 0.05,
            weight_center: 0.0,
            weight_scale: 0.12,
            bias_center: 0.0,
            bias_scale: 0.04,
        }
    }
}

impl InitSpec {
    pub fn validate(&self, origin: &str) -> Result<(), FusionError> {
        if self.scheme != "fnv1a64_splitmix64_f32_v1"
            || self.fnv_offset != FNV_OFFSET
            || self.fnv_prime != FNV_PRIME
        {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "init_spec",
                origin,
                "不支持的确定性初始化方案或哈希常量",
            ));
        }
        for (name, v) in [
            ("norm_weight_center", self.norm_weight_center),
            ("norm_weight_scale", self.norm_weight_scale),
            ("weight_center", self.weight_center),
            ("weight_scale", self.weight_scale),
            ("bias_center", self.bias_center),
            ("bias_scale", self.bias_scale),
        ] {
            if !v.is_finite() {
                return Err(FusionError::new(
                    FusionErrorKind::InvalidConfig,
                    name,
                    origin,
                    "初始化参数须为有限值",
                ));
            }
        }
        Ok(())
    }
}

/// 精确匹配 `fusion.py` 三规则 `INIT_SPEC`。
pub fn param_center_scale(spec: &InitSpec, key: &str, ndim: usize) -> (f64, f64) {
    if key.ends_with(".weight") && ndim == 1 {
        (spec.norm_weight_center, spec.norm_weight_scale)
    } else if key.ends_with(".bias") || key.ends_with("_bias") {
        (spec.bias_center, spec.bias_scale)
    } else {
        (spec.weight_center, spec.weight_scale)
    }
}

pub fn init_param_tensor(
    spec: &InitSpec,
    seed: u64,
    key: &str,
    shape: &[usize],
    origin: &str,
) -> Result<Tensor, FusionError> {
    spec.validate(origin)?;
    let (center, scale) = param_center_scale(spec, key, shape.len());
    let count: usize = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            FusionError::new(FusionErrorKind::InvalidConfig, key, origin, "形状乘积溢出")
        })?;
    let data = gen_f32_vec(seed, key, count, center, scale);
    Tensor::from_vec(data, shape, &Device::Cpu).map_err(|e| tensor_err(origin, key, e))
}

/// 按排序后的 `named_parameters()` 计算 `weights_sha256`（仅参数，不含 buffer）。
pub fn compute_weights_sha256(params: &NamedTensors, origin: &str) -> Result<String, FusionError> {
    let mut hasher = Sha256::new();
    for (key, tensor) in params {
        hasher.update(key.as_bytes());
        hasher.update([0u8]);
        let vals = tensor
            .detach()
            .contiguous()
            .and_then(|c| c.flatten_all())
            .and_then(|c| c.to_vec1::<f32>())
            .map_err(|e| tensor_err(origin, key, e))?;
        for v in vals {
            if !v.is_finite() {
                return Err(FusionError::new(
                    FusionErrorKind::Tensor,
                    key,
                    origin,
                    "权重包含非有限数值",
                ));
            }
            hasher.update(v.to_le_bytes());
        }
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        let _ = write!(hex, "{b:02x}");
    }
    Ok(hex)
}

pub(crate) fn require_f32(
    map: &NamedTensors,
    key: &str,
    expected_shape: &[usize],
    origin: &str,
) -> Result<Tensor, FusionError> {
    let t = map.get(key).ok_or_else(|| {
        FusionError::new(
            FusionErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            format!("缺少参数或缓冲区：{key}"),
        )
    })?;
    if t.dtype() != DType::F32 {
        return Err(FusionError::new(
            FusionErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            format!("期望 F32，实际 {:?}", t.dtype()),
        ));
    }
    if t.dims() != expected_shape {
        return Err(FusionError::new(
            FusionErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            format!("形状不符：期望 {expected_shape:?}，实际 {:?}", t.dims()),
        ));
    }
    Ok(t.clone())
}

pub(crate) fn require_i64(
    map: &BTreeMap<String, i64>,
    key: &str,
    origin: &str,
) -> Result<i64, FusionError> {
    map.get(key).copied().ok_or_else(|| {
        FusionError::new(
            FusionErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            format!("缺少 i64 缓冲区：{key}"),
        )
    })
}

pub(crate) fn check_exact_keys(
    actual: &NamedTensors,
    expected: &BTreeSet<String>,
    origin: &str,
) -> Result<(), FusionError> {
    for k in expected {
        if !actual.contains_key(k) {
            return Err(FusionError::new(
                FusionErrorKind::IncompatibleCheckpoint,
                k.clone(),
                origin,
                format!("缺少参数或缓冲区：{k}"),
            ));
        }
    }
    for k in actual.keys() {
        if !expected.contains(k) {
            return Err(FusionError::new(
                FusionErrorKind::IncompatibleCheckpoint,
                k.clone(),
                origin,
                format!("存在未声明的多余键：{k}"),
            ));
        }
    }
    Ok(())
}

pub(crate) fn check_exact_i64_keys(
    actual: &BTreeMap<String, i64>,
    expected: &BTreeSet<String>,
    origin: &str,
) -> Result<(), FusionError> {
    for k in expected {
        if !actual.contains_key(k) {
            return Err(FusionError::new(
                FusionErrorKind::IncompatibleCheckpoint,
                k.clone(),
                origin,
                format!("缺少 i64 缓冲区：{k}"),
            ));
        }
    }
    for k in actual.keys() {
        if !expected.contains(k) {
            return Err(FusionError::new(
                FusionErrorKind::IncompatibleCheckpoint,
                k.clone(),
                origin,
                format!("存在未声明的多余 i64 缓冲区：{k}"),
            ));
        }
    }
    Ok(())
}

/// 统一融合模型枚举，供推理包、离线转换与训练器复用。
#[derive(Clone, Debug)]
pub enum FusionModel {
    OAMNet(OAMNet),
    WaFiNet(WaFiNet),
    WaFiNetControlOnly(WaFiNetControlOnly),
    WaFiNetV2(WaFiNetV2),
}

impl FusionModel {
    pub fn id(&self) -> &'static str {
        match self {
            Self::OAMNet(_) => OAMNET_ID,
            Self::WaFiNet(_) => WAFINET_ID,
            Self::WaFiNetControlOnly(_) => WAFINET_CTRL_ID,
            Self::WaFiNetV2(_) => WAFINET_V2_ID,
        }
    }

    pub fn named_parameters(&self) -> NamedTensors {
        match self {
            Self::OAMNet(m) => m.named_parameters(),
            Self::WaFiNet(m) => m.named_parameters(),
            Self::WaFiNetControlOnly(m) => m.named_parameters(),
            Self::WaFiNetV2(m) => m.named_parameters(),
        }
    }

    pub fn f32_buffers(&self) -> NamedTensors {
        match self {
            Self::OAMNet(_) => NamedTensors::new(),
            Self::WaFiNet(m) => m.f32_buffers(),
            Self::WaFiNetControlOnly(m) => m.f32_buffers(),
            Self::WaFiNetV2(m) => m.f32_buffers(),
        }
    }

    pub fn i64_buffers(&self) -> BTreeMap<String, i64> {
        match self {
            Self::OAMNet(_) => BTreeMap::new(),
            Self::WaFiNet(m) => m.i64_buffers(),
            Self::WaFiNetControlOnly(m) => m.i64_buffers(),
            Self::WaFiNetV2(m) => m.i64_buffers(),
        }
    }

    pub fn config_json(&self) -> Result<serde_json::Value, FusionError> {
        let v = match self {
            Self::OAMNet(m) => serde_json::to_value(&m.config),
            Self::WaFiNet(m) => serde_json::to_value(&m.config),
            Self::WaFiNetControlOnly(m) => serde_json::to_value(&m.config),
            Self::WaFiNetV2(m) => serde_json::to_value(&m.config),
        };
        v.map_err(|e| FusionError::new(FusionErrorKind::Io, "config", self.id(), e.to_string()))
    }

    pub fn control_channel_count(&self) -> usize {
        match self {
            Self::OAMNet(m) => m.config.control_dim,
            Self::WaFiNet(m) => m.config.time_input_size,
            Self::WaFiNetControlOnly(m) => m.config.time_input_size,
            Self::WaFiNetV2(m) => m.config.time_input_size,
        }
    }

    pub fn weights_sha256(&self) -> Result<String, FusionError> {
        compute_weights_sha256(&self.named_parameters(), self.id())
    }
}
