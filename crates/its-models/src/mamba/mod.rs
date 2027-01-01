//! Mamba-1 时序预测与软测量模型族（#22，方案 A 纯 CPU `f32` 实现）。

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use candle_core::{DType, Device, Tensor};
use its_core::Error;
pub use its_nn;
pub use its_nn::mamba::{LayerNorm, MambaBlock, MambaBlockConfig};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub mod itransformer_mamba_moe;
pub mod mamba;
pub mod mamba_simple;
pub mod mamba_soft_sensor;
pub mod package;
pub mod power_mamba;

pub use itransformer_mamba_moe::{ITransformerMambaMoe, ITransformerMambaMoeConfig};
pub use mamba::{Mamba, MambaConfig};
pub use mamba_simple::{MambaSimple, MambaSimpleConfig};
pub use mamba_soft_sensor::{MambaSoftSensor, MambaSoftSensorConfig};
pub use power_mamba::{PowerMamba, PowerMambaConfig};

pub const MAMBA_ID: &str = "time_series:forecasting:Mamba";
pub const MAMBA_SIMPLE_ID: &str = "time_series:forecasting:MambaSimple";
pub const MAMBA_SOFT_ID: &str = "time_series:soft_sensor:MambaSoftSensor";
pub const POWER_MAMBA_ID: &str = "time_series:forecasting:PowerMamba";
pub const ITRANSFORMER_MAMBA_MOE_ID: &str = "time_series:forecasting:iTransformer_Mamba_MOE";
pub const PINNED_MAMBA_SSM_REV: &str = "9beb79e76dcb109d99e82ffe9a7e3d89af17740c";

pub type NamedTensors = BTreeMap<String, Tensor>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MambaErrorKind {
    InvalidConfig,
    InvalidInput,
    UnsupportedTask,
    IncompatibleCheckpoint,
    Tensor,
    Io,
    Core,
}

#[derive(Clone, Debug)]
pub struct MambaError {
    pub kind: MambaErrorKind,
    pub core_code: Option<&'static str>,
    pub field: String,
    pub origin: String,
    pub reason: String,
}

impl MambaError {
    pub fn new(
        kind: MambaErrorKind,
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
            MambaErrorKind::InvalidConfig | MambaErrorKind::InvalidInput => "ValueError",
            MambaErrorKind::UnsupportedTask => "NotImplementedError",
            MambaErrorKind::IncompatibleCheckpoint => "missing_key",
            MambaErrorKind::Tensor | MambaErrorKind::Io | MambaErrorKind::Core => "RuntimeError",
        }
    }

    pub fn to_core_error(&self) -> Error {
        let code = self.core_code.unwrap_or(match self.kind {
            MambaErrorKind::InvalidConfig => "invalid_config",
            MambaErrorKind::InvalidInput => "invalid_inputs",
            MambaErrorKind::UnsupportedTask => "unsupported_task",
            MambaErrorKind::IncompatibleCheckpoint => "invalid_checkpoint",
            MambaErrorKind::Tensor => "tensor_error",
            MambaErrorKind::Io => "io",
            MambaErrorKind::Core => "invalid_model",
        });
        Error::new(
            code,
            self.field.clone(),
            self.origin.clone(),
            self.reason.clone(),
        )
    }
}

impl fmt::Display for MambaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}/{}] {}", self.origin, self.field, self.reason)
    }
}

impl std::error::Error for MambaError {}

impl From<Error> for MambaError {
    fn from(err: Error) -> Self {
        let code = match err.code {
            "cancelled" => Some("cancelled"),
            "timeout" => Some("timeout"),
            "deadline_exceeded" => Some("deadline_exceeded"),
            "out_of_memory" | "resource_limit" => Some("out_of_memory"),
            "resource_exhausted" => Some("resource_exhausted"),
            "invalid_package" => Some("invalid_package"),
            _ => None,
        };
        Self {
            kind: MambaErrorKind::Core,
            core_code: code,
            field: err.field,
            origin: err.origin,
            reason: err.reason,
        }
    }
}

impl From<MambaError> for Error {
    fn from(err: MambaError) -> Self {
        err.to_core_error()
    }
}

pub(crate) fn tensor_err(origin: &str, field: &str, err: candle_core::Error) -> MambaError {
    MambaError::new(MambaErrorKind::Tensor, field, origin, err.to_string())
}

pub(crate) fn check_exact_keys(
    params: &NamedTensors,
    expected: &BTreeSet<String>,
    origin: &str,
) -> Result<(), MambaError> {
    for key in expected {
        if !params.contains_key(key) {
            return Err(MambaError::new(
                MambaErrorKind::IncompatibleCheckpoint,
                key,
                origin,
                format!("缺少参数：{key}"),
            ));
        }
    }
    for key in params.keys() {
        if !expected.contains(key) {
            return Err(MambaError::new(
                MambaErrorKind::IncompatibleCheckpoint,
                key,
                origin,
                format!("存在未登记参数：{key}"),
            ));
        }
    }
    Ok(())
}

pub(crate) fn require_f32(
    map: &NamedTensors,
    key: &str,
    expected_shape: &[usize],
    origin: &str,
) -> Result<Tensor, MambaError> {
    let t = map.get(key).ok_or_else(|| {
        MambaError::new(
            MambaErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            format!("缺少张量：{key}"),
        )
    })?;
    if t.dtype() != DType::F32 {
        return Err(MambaError::new(
            MambaErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            format!("张量类型须为 F32，实际 {:?}", t.dtype()),
        ));
    }
    if t.dims() != expected_shape {
        return Err(MambaError::new(
            MambaErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            format!("张量形状不符：期望 {expected_shape:?}，实际 {:?}", t.dims()),
        ));
    }
    Ok(t.clone())
}

pub fn timef_width(freq: &str, origin: &str) -> Result<usize, MambaError> {
    match freq {
        "h" => Ok(4),
        "t" => Ok(5),
        "s" => Ok(6),
        "m" | "a" => Ok(1),
        "w" => Ok(2),
        "d" | "b" => Ok(3),
        other => Err(MambaError::new(
            MambaErrorKind::InvalidConfig,
            "freq",
            origin,
            format!("不支持的 timeF 频率：{other}"),
        )),
    }
}

pub fn auto_dt_rank(d_model: usize) -> usize {
    d_model.div_ceil(16)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitSpec {
    pub scheme: String,
    pub fnv_offset: u64,
    pub fnv_prime: u64,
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

impl Default for InitSpec {
    fn default() -> Self {
        Self {
            scheme: "fnv1a64_splitmix64_f32_v1".into(),
            fnv_offset: 14_695_981_039_346_656_037,
            fnv_prime: 1_099_511_628_211,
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

impl InitSpec {
    pub fn validate(&self, origin: &str) -> Result<(), MambaError> {
        if self.scheme != "fnv1a64_splitmix64_f32_v1" {
            return Err(MambaError::new(
                MambaErrorKind::InvalidConfig,
                "init_spec.scheme",
                origin,
                "不支持的确定性初始化方案",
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
                return Err(MambaError::new(
                    MambaErrorKind::InvalidConfig,
                    name,
                    origin,
                    "初始化参数含非有限值",
                ));
            }
        }
        Ok(())
    }

    pub fn param_center_scale(&self, key: &str, ndim: usize) -> (f32, f32) {
        if key.ends_with("A_log") {
            return (self.a_log_center, self.a_log_scale);
        }
        if key.ends_with(".D") || key == "D" {
            return (self.d_skip_center, self.d_skip_scale);
        }
        if key.ends_with("dt_proj.bias") {
            return (self.dt_bias_center, self.dt_bias_scale);
        }
        if key.ends_with("affine_weight")
            || key.ends_with(".gamma")
            || key.ends_with(".mult_bias")
            || (key.contains("norm") && key.ends_with(".weight"))
        {
            return (self.norm_weight_center, self.norm_weight_scale);
        }
        if key.ends_with("affine_bias") || (key.contains("norm") && key.ends_with(".bias")) {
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
    ) -> Result<Tensor, MambaError> {
        let total = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                MambaError::new(MambaErrorKind::InvalidConfig, key, origin, "张量元素数溢出")
            })?;
        let mut h = self.fnv_offset;
        for b in seed.to_le_bytes().iter().chain(key.as_bytes().iter()) {
            h = (h ^ (*b as u64)).wrapping_mul(self.fnv_prime);
        }
        let (center, scale) = self.param_center_scale(key, shape.len());
        let inv = 1.0_f32 / 8_388_608.0_f32;
        let mut vals = Vec::with_capacity(total);
        let mut state = h;
        for _ in 0..total {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) * inv - 1.0_f32;
            vals.push(scale * u + center);
        }
        Tensor::from_vec(vals, shape, &Device::Cpu).map_err(|e| tensor_err(origin, key, e))
    }
}

/// 按字典序对唯一可训练参数与静态缓冲区（含 `.pe`/`pe`）计算 SHA-256。
pub fn weights_sha256(
    params: &NamedTensors,
    pe_buffers: &NamedTensors,
    origin: &str,
) -> Result<String, MambaError> {
    let mut h = Sha256::new();
    for (k, t) in params {
        update_hash_tensor(&mut h, k, t, origin)?;
    }
    for (k, t) in pe_buffers {
        if k.ends_with(".pe") || k == "pe" {
            update_hash_tensor(&mut h, k, t, origin)?;
        }
    }
    let digest = h.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(hex)
}

fn update_hash_tensor(
    h: &mut Sha256,
    key: &str,
    tensor: &Tensor,
    origin: &str,
) -> Result<(), MambaError> {
    h.update(key.as_bytes());
    h.update([0u8]);
    let flat = tensor
        .detach()
        .contiguous()
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| tensor_err(origin, key, e))?;
    for v in flat {
        h.update(v.to_le_bytes());
    }
    Ok(())
}

pub(crate) fn insert_mamba_block_params(prefix: &str, block: &MambaBlock, out: &mut NamedTensors) {
    out.insert(
        format!("{prefix}.in_proj.weight"),
        block.in_proj_weight.clone(),
    );
    if let Some(b) = &block.in_proj_bias {
        out.insert(format!("{prefix}.in_proj.bias"), b.clone());
    }
    out.insert(
        format!("{prefix}.conv1d.weight"),
        block.conv1d_weight.clone(),
    );
    if let Some(b) = &block.conv1d_bias {
        out.insert(format!("{prefix}.conv1d.bias"), b.clone());
    }
    out.insert(
        format!("{prefix}.x_proj.weight"),
        block.x_proj_weight.clone(),
    );
    out.insert(
        format!("{prefix}.dt_proj.weight"),
        block.dt_proj_weight.clone(),
    );
    out.insert(format!("{prefix}.dt_proj.bias"), block.dt_proj_bias.clone());
    out.insert(format!("{prefix}.A_log"), block.a_log.clone());
    out.insert(format!("{prefix}.D"), block.d_skip.clone());
    out.insert(
        format!("{prefix}.out_proj.weight"),
        block.out_proj_weight.clone(),
    );
    if let Some(b) = &block.out_proj_bias {
        out.insert(format!("{prefix}.out_proj.bias"), b.clone());
    }
}

pub(crate) fn add_mamba_block_keys(
    prefix: &str,
    cfg: &MambaBlockConfig,
    expected: &mut BTreeSet<String>,
) {
    expected.insert(format!("{prefix}.in_proj.weight"));
    if cfg.bias {
        expected.insert(format!("{prefix}.in_proj.bias"));
    }
    expected.insert(format!("{prefix}.conv1d.weight"));
    if cfg.conv_bias {
        expected.insert(format!("{prefix}.conv1d.bias"));
    }
    expected.insert(format!("{prefix}.x_proj.weight"));
    expected.insert(format!("{prefix}.dt_proj.weight"));
    expected.insert(format!("{prefix}.dt_proj.bias"));
    expected.insert(format!("{prefix}.A_log"));
    expected.insert(format!("{prefix}.D"));
    expected.insert(format!("{prefix}.out_proj.weight"));
    if cfg.bias {
        expected.insert(format!("{prefix}.out_proj.bias"));
    }
}

pub(crate) fn init_mamba_block_params(
    spec: &InitSpec,
    seed: u64,
    prefix: &str,
    cfg: &MambaBlockConfig,
    out: &mut NamedTensors,
    origin: &str,
) -> Result<(), MambaError> {
    let di = cfg.d_inner().map_err(|e| tensor_err(origin, prefix, e))?;
    let mut put = |suffix: &str, shape: &[usize]| -> Result<(), MambaError> {
        let key = format!("{prefix}.{suffix}");
        out.insert(key.clone(), spec.gen_tensor(seed, &key, shape, origin)?);
        Ok(())
    };
    put("in_proj.weight", &[di * 2, cfg.d_model])?;
    if cfg.bias {
        put("in_proj.bias", &[di * 2])?;
    }
    put("conv1d.weight", &[di, 1, cfg.d_conv])?;
    if cfg.conv_bias {
        put("conv1d.bias", &[di])?;
    }
    put("x_proj.weight", &[cfg.dt_rank + cfg.d_state * 2, di])?;
    put("dt_proj.weight", &[di, cfg.dt_rank])?;
    put("dt_proj.bias", &[di])?;
    put("A_log", &[di, cfg.d_state])?;
    put("D", &[di])?;
    put("out_proj.weight", &[cfg.d_model, di])?;
    if cfg.bias {
        put("out_proj.bias", &[cfg.d_model])?;
    }
    Ok(())
}

pub(crate) fn load_mamba_block(
    prefix: &str,
    cfg: &MambaBlockConfig,
    params: &NamedTensors,
    origin: &str,
) -> Result<MambaBlock, MambaError> {
    cfg.validate().map_err(|e| tensor_err(origin, prefix, e))?;
    let di = cfg.d_inner().map_err(|e| tensor_err(origin, prefix, e))?;
    let in_proj_weight = require_f32(
        params,
        &format!("{prefix}.in_proj.weight"),
        &[di * 2, cfg.d_model],
        origin,
    )?;
    let in_proj_bias = if cfg.bias {
        Some(require_f32(
            params,
            &format!("{prefix}.in_proj.bias"),
            &[di * 2],
            origin,
        )?)
    } else {
        None
    };
    let conv1d_weight = require_f32(
        params,
        &format!("{prefix}.conv1d.weight"),
        &[di, 1, cfg.d_conv],
        origin,
    )?;
    let conv1d_bias = if cfg.conv_bias {
        Some(require_f32(
            params,
            &format!("{prefix}.conv1d.bias"),
            &[di],
            origin,
        )?)
    } else {
        None
    };
    let x_proj_weight = require_f32(
        params,
        &format!("{prefix}.x_proj.weight"),
        &[cfg.dt_rank + cfg.d_state * 2, di],
        origin,
    )?;
    let dt_proj_weight = require_f32(
        params,
        &format!("{prefix}.dt_proj.weight"),
        &[di, cfg.dt_rank],
        origin,
    )?;
    let dt_proj_bias = require_f32(params, &format!("{prefix}.dt_proj.bias"), &[di], origin)?;
    let a_log = require_f32(
        params,
        &format!("{prefix}.A_log"),
        &[di, cfg.d_state],
        origin,
    )?;
    let d_skip = require_f32(params, &format!("{prefix}.D"), &[di], origin)?;
    let out_proj_weight = require_f32(
        params,
        &format!("{prefix}.out_proj.weight"),
        &[cfg.d_model, di],
        origin,
    )?;
    let out_proj_bias = if cfg.bias {
        Some(require_f32(
            params,
            &format!("{prefix}.out_proj.bias"),
            &[cfg.d_model],
            origin,
        )?)
    } else {
        None
    };
    Ok(MambaBlock {
        cfg: cfg.clone(),
        in_proj_weight,
        in_proj_bias,
        conv1d_weight,
        conv1d_bias,
        x_proj_weight,
        dt_proj_weight,
        dt_proj_bias,
        a_log,
        d_skip,
        out_proj_weight,
        out_proj_bias,
    })
}

pub(crate) fn load_layernorm(
    prefix: &str,
    dim: usize,
    params: &NamedTensors,
    origin: &str,
) -> Result<LayerNorm, MambaError> {
    Ok(LayerNorm {
        weight: require_f32(params, &format!("{prefix}.weight"), &[dim], origin)?,
        bias: require_f32(params, &format!("{prefix}.bias"), &[dim], origin)?,
        eps: 1e-5,
    })
}

pub(crate) fn insert_layernorm_params(prefix: &str, norm: &LayerNorm, out: &mut NamedTensors) {
    out.insert(format!("{prefix}.weight"), norm.weight.clone());
    out.insert(format!("{prefix}.bias"), norm.bias.clone());
}

pub trait MambaModel {
    fn id(&self) -> &'static str;
    fn task(&self) -> &str;
    fn input_channels(&self) -> usize;
    fn named_parameters(&self) -> NamedTensors;
    fn f32_buffers(&self) -> NamedTensors;
    fn config_json(&self) -> Result<serde_json::Value, MambaError>;
    fn weights_sha256(&self) -> Result<String, MambaError> {
        weights_sha256(&self.named_parameters(), &self.f32_buffers(), self.id())
    }
    fn forward_default(&self, x: &Tensor, x_mark: Option<&Tensor>) -> Result<Tensor, MambaError>;
}
