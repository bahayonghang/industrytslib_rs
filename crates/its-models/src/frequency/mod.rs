//! 小波、频域与共享邻接预测模型族（#23）。

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use candle_core::{DType, Device, Tensor};
use its_core::Error;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub mod freq_moe;
pub mod package;
pub mod waveform;
pub mod wavemoe;
pub mod wpmixer;

pub use freq_moe::{FreqMoE, FreqMoEConfig};
pub use waveform::{WaveForM, WaveForMConfig};
pub use wavemoe::{WaveMoe, WaveMoeConfig, WaveMoeOutput};
pub use wpmixer::{WPMixer, WPMixerConfig};

pub const FREQMOE_ID: &str = "time_series:forecasting:FreqMoE";
pub const WAVEFORM_ID: &str = "time_series:forecasting:WaveForM";
pub const WAVEFORM_SHARED_ID: &str = "time_series:forecasting:WaveForMSharedAdjacency";
pub const WAVEMOE_ID: &str = "time_series:forecasting:WaveMOE";
pub const MTWAVEMOE_ID: &str = "time_series:forecasting:MTWaveMOE";
pub const WPMIXER_ID: &str = "time_series:forecasting:WPMixer";

pub const WAVEFORM_OPTIMIZED_ALIAS: &str = "WaveForMOptimized";

pub type NamedTensors = BTreeMap<String, Tensor>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FrequencyErrorKind {
    InvalidConfig,
    InvalidInput,
    OddSumLength,
    ExtraColumn,
    UnsupportedTask,
    UnknownTask,
    IncompatibleCheckpoint,
    Tensor,
    Io,
    Core,
}

#[derive(Clone, Debug)]
pub struct FrequencyError {
    pub kind: FrequencyErrorKind,
    pub core_code: Option<&'static str>,
    pub field: String,
    pub origin: String,
    pub reason: String,
}

impl FrequencyError {
    pub fn new(
        kind: FrequencyErrorKind,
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
            FrequencyErrorKind::OddSumLength | FrequencyErrorKind::ExtraColumn => "RuntimeError",
            FrequencyErrorKind::UnsupportedTask => "NotImplementedError",
            FrequencyErrorKind::UnknownTask => "ValueError",
            FrequencyErrorKind::IncompatibleCheckpoint => "missing_key",
            FrequencyErrorKind::InvalidConfig | FrequencyErrorKind::InvalidInput => "ValueError",
            FrequencyErrorKind::Tensor | FrequencyErrorKind::Io | FrequencyErrorKind::Core => {
                "RuntimeError"
            }
        }
    }

    pub fn to_core_error(&self) -> Error {
        let code = self.core_code.unwrap_or(match self.kind {
            FrequencyErrorKind::InvalidConfig | FrequencyErrorKind::UnknownTask => "invalid_config",
            FrequencyErrorKind::InvalidInput
            | FrequencyErrorKind::OddSumLength
            | FrequencyErrorKind::ExtraColumn => "invalid_inputs",
            FrequencyErrorKind::UnsupportedTask => "unsupported_task",
            FrequencyErrorKind::IncompatibleCheckpoint => "invalid_checkpoint",
            FrequencyErrorKind::Tensor => "tensor_error",
            FrequencyErrorKind::Io => "io",
            FrequencyErrorKind::Core => "invalid_model",
        });
        Error::new(
            code,
            self.field.clone(),
            self.origin.clone(),
            self.reason.clone(),
        )
    }
}

impl fmt::Display for FrequencyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}/{}] {}", self.origin, self.field, self.reason)
    }
}

impl std::error::Error for FrequencyError {}

impl From<Error> for FrequencyError {
    fn from(err: Error) -> Self {
        let code = match err.code {
            "cancelled" => Some("cancelled"),
            "timeout" => Some("timeout"),
            "out_of_memory" | "resource_limit" => Some("out_of_memory"),
            "invalid_package" => Some("invalid_package"),
            _ => None,
        };
        Self {
            kind: FrequencyErrorKind::Core,
            core_code: code,
            field: err.field,
            origin: err.origin,
            reason: err.reason,
        }
    }
}

pub(crate) fn tensor_err(origin: &str, field: &str, err: candle_core::Error) -> FrequencyError {
    FrequencyError::new(FrequencyErrorKind::Tensor, field, origin, err.to_string())
}

/// 解析规范 ID 或已登记别名（如 `WaveForMOptimized` -> `WaveForMSharedAdjacency`）。
pub fn resolve_model_name(name: &str) -> Result<&'static str, FrequencyError> {
    match name {
        FREQMOE_ID | "FreqMoE" => Ok(FREQMOE_ID),
        WAVEFORM_ID | "WaveForM" => Ok(WAVEFORM_ID),
        WAVEFORM_SHARED_ID | "WaveForMSharedAdjacency" | WAVEFORM_OPTIMIZED_ALIAS => {
            Ok(WAVEFORM_SHARED_ID)
        }
        WAVEMOE_ID | "WaveMOE" => Ok(WAVEMOE_ID),
        MTWAVEMOE_ID | "MTWaveMOE" => Ok(MTWAVEMOE_ID),
        WPMIXER_ID | "WPMixer" => Ok(WPMIXER_ID),
        other => Err(FrequencyError::new(
            FrequencyErrorKind::InvalidConfig,
            "id",
            "frequency",
            format!("未知频域或小波模型：{other}"),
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

pub fn gen_f32_vec(seed: u64, key: &str, count: usize, center: f32, scale: f32) -> Vec<f32> {
    let mut state = fnv1a64(seed, key);
    let inv = 1.0_f32 / 8_388_608.0_f32;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let z = splitmix64_next(&mut state);
        let u = ((z >> 40) as f32) * inv - 1.0_f32;
        out.push(scale * u + center);
    }
    out
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InitSpec {
    pub scheme: String,
    pub fnv_offset: u64,
    pub fnv_prime: u64,
    pub norm_weight_center: f32,
    pub norm_weight_scale: f32,
    pub norm_bias_center: f32,
    pub norm_bias_scale: f32,
    pub band_boundaries_center: f32,
    pub band_boundaries_scale: f32,
    pub weight_center: f32,
    pub weight_scale: f32,
    pub bias_center: f32,
    pub bias_scale: f32,
}

impl Default for InitSpec {
    fn default() -> Self {
        Self {
            scheme: "fnv1a64_splitmix64_f32_v1".into(),
            fnv_offset: FNV_OFFSET,
            fnv_prime: FNV_PRIME,
            norm_weight_center: 1.0,
            norm_weight_scale: 0.05,
            norm_bias_center: 0.0,
            norm_bias_scale: 0.02,
            band_boundaries_center: 0.0,
            band_boundaries_scale: 1.2,
            weight_center: 0.0,
            weight_scale: 0.12,
            bias_center: 0.0,
            bias_scale: 0.04,
        }
    }
}

impl InitSpec {
    pub fn validate(&self, origin: &str) -> Result<(), FrequencyError> {
        if self.scheme != "fnv1a64_splitmix64_f32_v1"
            || self.fnv_offset != FNV_OFFSET
            || self.fnv_prime != FNV_PRIME
        {
            return Err(FrequencyError::new(
                FrequencyErrorKind::InvalidConfig,
                "init_spec",
                origin,
                "不支持的确定性初始化方案或哈希常量",
            ));
        }
        Ok(())
    }
}

pub fn param_center_scale(spec: &InitSpec, key: &str, ndim: usize, is_complex: bool) -> (f32, f32) {
    if key == "moe.band_boundaries" {
        return (spec.band_boundaries_center, spec.band_boundaries_scale);
    }
    if key.ends_with("affine_weight")
        || key.ends_with(".gamma")
        || key.ends_with(".mult_bias")
        || key.ends_with("_normalization._weight")
        || (key.contains("norm") && key.ends_with(".weight"))
    {
        return (spec.norm_weight_center, spec.norm_weight_scale);
    }
    if key.ends_with("affine_bias")
        || key.ends_with("_normalization._bias")
        || (key.contains("norm") && key.ends_with(".bias"))
    {
        return (spec.norm_bias_center, spec.norm_bias_scale);
    }
    if is_complex {
        return if key.ends_with(".bias") {
            (spec.bias_center, spec.bias_scale)
        } else {
            (spec.weight_center, spec.weight_scale)
        };
    }
    if ndim == 1 {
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
    is_complex_part: bool,
    base_key_for_scale: &str,
    origin: &str,
) -> Result<Tensor, FrequencyError> {
    spec.validate(origin)?;
    let (center, scale) =
        param_center_scale(spec, base_key_for_scale, shape.len(), is_complex_part);
    let count: usize = shape.iter().product();
    let data = gen_f32_vec(seed, key, count, center, scale);
    Tensor::from_vec(data, shape, &Device::Cpu).map_err(|e| tensor_err(origin, key, e))
}

/// 按 Python `named_parameters()` 基础名排序计算 `initial_weights_sha256`。
/// 复数成对键 `"{base}.real"` / `"{base}.imag"` 必须在基础名 `base` 位置按 `.real` -> `.imag` 顺序哈希。
pub fn compute_weights_sha256(
    params: &NamedTensors,
    complex_bases: &BTreeSet<String>,
    origin: &str,
) -> Result<String, FrequencyError> {
    let mut base_keys: BTreeSet<String> = BTreeSet::new();
    for k in params.keys() {
        if let Some(base) = k.strip_suffix(".real") {
            if complex_bases.contains(base) {
                base_keys.insert(base.to_owned());
                continue;
            }
        }
        if let Some(base) = k.strip_suffix(".imag") {
            if complex_bases.contains(base) {
                base_keys.insert(base.to_owned());
                continue;
            }
        }
        base_keys.insert(k.clone());
    }
    let mut hasher = Sha256::new();
    for base in base_keys {
        if complex_bases.contains(&base) {
            for suffix in [".real", ".imag"] {
                let full = format!("{base}{suffix}");
                let t = params.get(&full).ok_or_else(|| {
                    FrequencyError::new(
                        FrequencyErrorKind::IncompatibleCheckpoint,
                        full.clone(),
                        origin,
                        "缺少复数参数分量",
                    )
                })?;
                hasher.update(full.as_bytes());
                hasher.update([0u8]);
                write_tensor_le_f32(&mut hasher, t, origin, &full)?;
            }
        } else {
            let t = params.get(&base).ok_or_else(|| {
                FrequencyError::new(
                    FrequencyErrorKind::IncompatibleCheckpoint,
                    base.clone(),
                    origin,
                    "缺少参数张量",
                )
            })?;
            hasher.update(base.as_bytes());
            hasher.update([0u8]);
            write_tensor_le_f32(&mut hasher, t, origin, &base)?;
        }
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    Ok(hex)
}

fn write_tensor_le_f32(
    hasher: &mut Sha256,
    t: &Tensor,
    origin: &str,
    key: &str,
) -> Result<(), FrequencyError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|c| c.flatten_all())
        .and_then(|c| c.to_vec1::<f32>())
        .map_err(|e| tensor_err(origin, key, e))?;
    for v in vals {
        if !v.is_finite() {
            return Err(FrequencyError::new(
                FrequencyErrorKind::Tensor,
                key,
                origin,
                "权重包含非有限数值",
            ));
        }
        hasher.update(v.to_le_bytes());
    }
    Ok(())
}

pub(crate) fn require_f32<'a>(
    map: &'a NamedTensors,
    key: &str,
    expected_shape: &[usize],
    origin: &str,
) -> Result<Tensor, FrequencyError> {
    let t = map.get(key).ok_or_else(|| {
        FrequencyError::new(
            FrequencyErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            format!("缺少参数或缓冲区：{key}"),
        )
    })?;
    if t.dtype() != DType::F32 {
        return Err(FrequencyError::new(
            FrequencyErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            format!("期望 F32，实际 {:?}", t.dtype()),
        ));
    }
    if t.dims() != expected_shape {
        return Err(FrequencyError::new(
            FrequencyErrorKind::IncompatibleCheckpoint,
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
) -> Result<i64, FrequencyError> {
    map.get(key).copied().ok_or_else(|| {
        FrequencyError::new(
            FrequencyErrorKind::IncompatibleCheckpoint,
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
) -> Result<(), FrequencyError> {
    for k in expected {
        if !actual.contains_key(k) {
            return Err(FrequencyError::new(
                FrequencyErrorKind::IncompatibleCheckpoint,
                k.clone(),
                origin,
                format!("缺少参数或缓冲区：{k}"),
            ));
        }
    }
    for k in actual.keys() {
        if !expected.contains(k) {
            return Err(FrequencyError::new(
                FrequencyErrorKind::IncompatibleCheckpoint,
                k.clone(),
                origin,
                format!("存在未声明的多余键：{k}"),
            ));
        }
    }
    Ok(())
}

/// 统一模型枚举，供推理包保存/加载与训练器复用。
#[derive(Clone, Debug)]
pub enum FrequencyModel {
    FreqMoE(FreqMoE),
    WaveForM(WaveForM),
    WaveMOE(WaveMoe),
    WPMixer(WPMixer),
}

impl FrequencyModel {
    pub fn id(&self) -> &'static str {
        match self {
            Self::FreqMoE(_) => FREQMOE_ID,
            Self::WaveForM(m) => {
                if m.config.shared_adjacency {
                    WAVEFORM_SHARED_ID
                } else {
                    WAVEFORM_ID
                }
            }
            Self::WaveMOE(m) => {
                if m.config.is_mt {
                    MTWAVEMOE_ID
                } else {
                    WAVEMOE_ID
                }
            }
            Self::WPMixer(_) => WPMIXER_ID,
        }
    }

    pub fn named_parameters(&self) -> NamedTensors {
        match self {
            Self::FreqMoE(m) => m.named_parameters(),
            Self::WaveForM(m) => m.named_parameters(),
            Self::WaveMOE(m) => m.named_parameters(),
            Self::WPMixer(m) => m.named_parameters(),
        }
    }

    pub fn f32_buffers(&self) -> NamedTensors {
        match self {
            Self::FreqMoE(_) => NamedTensors::new(),
            Self::WaveForM(m) => m.f32_buffers(),
            Self::WaveMOE(m) => m.f32_buffers(),
            Self::WPMixer(m) => m.f32_buffers(),
        }
    }

    pub fn i64_buffers(&self) -> BTreeMap<String, i64> {
        match self {
            Self::WPMixer(m) => m.i64_buffers(),
            _ => BTreeMap::new(),
        }
    }

    pub fn complex_bases(&self) -> BTreeSet<String> {
        match self {
            Self::FreqMoE(m) => m.complex_bases(),
            _ => BTreeSet::new(),
        }
    }

    pub fn config_json(&self) -> Result<serde_json::Value, FrequencyError> {
        let v = match self {
            Self::FreqMoE(m) => serde_json::to_value(&m.config),
            Self::WaveForM(m) => serde_json::to_value(&m.config),
            Self::WaveMOE(m) => serde_json::to_value(&m.config),
            Self::WPMixer(m) => serde_json::to_value(&m.config),
        };
        v.map_err(|e| {
            FrequencyError::new(FrequencyErrorKind::Io, "config", self.id(), e.to_string())
        })
    }

    pub fn channel_count(&self) -> usize {
        match self {
            Self::FreqMoE(m) => m.config.enc_in,
            Self::WaveForM(m) => m.config.n_points,
            Self::WaveMOE(m) => m.config.n_points,
            Self::WPMixer(m) => m.config.c_out,
        }
    }

    pub fn weights_sha256(&self) -> Result<String, FrequencyError> {
        compute_weights_sha256(&self.named_parameters(), &self.complex_bases(), self.id())
    }
}
