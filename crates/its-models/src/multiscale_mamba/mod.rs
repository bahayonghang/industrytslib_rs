//! 多尺度 Mamba 与多任务质量输出模型族（#24，方案 A）。

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use candle_core::{DType, Device, Tensor};
use its_core::Error;
use its_nn::mamba::{LayerNorm, MambaBlockConfig};
use its_nn::multiscale_mamba::WaveMambaBlock;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub mod mt_mamba;
pub mod package;
pub mod qc_mtwave_sme;
pub mod wave_mamba;

pub use mt_mamba::{
    MtMambaBase, MtMambaBaseConfig, MtMambaDwt, MtMambaDwtConfig, MtMambaMoe, MtMambaMoeConfig,
    MtMambaRevin, MtMambaRevinConfig,
};
pub use qc_mtwave_sme::{QcMtWaveSme, QcMtWaveSmeConfig, QcMtWaveSmeOutput};
pub use wave_mamba::{
    MTWaveMamba, MTWaveMambaConfig, MTWaveMambaMoe, MTWaveMambaMoeConfig, WaveMamba,
    WaveMambaConfig, WaveMambaOutput,
};

pub const MTMAMBA_BASE_ID: &str = "time_series:forecasting:MTMambaBase";
pub const MTMAMBA_DWT_ID: &str = "time_series:forecasting:MTMambaDWT";
pub const MTMAMBA_MOE_ID: &str = "time_series:forecasting:MTMambaMoE";
pub const MTMAMBA_REVIN_ID: &str = "time_series:forecasting:MTMambaRevIN";
pub const MTWAVEMAMBA_ID: &str = "time_series:forecasting:MTWaveMamba";
pub const MTWAVEMAMBA_MOE_ID: &str = "time_series:forecasting:MTWaveMambaMOE";
pub const QC_MTWAVE_SME_ID: &str = "time_series:forecasting:QCMTWaveSME";
pub const WAVEMAMBA_ID: &str = "time_series:forecasting:WaveMamba";

pub type NamedTensors = BTreeMap<String, Tensor>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MultiscaleMambaErrorKind {
    InvalidConfig,
    InvalidInput,
    IncompatibleCheckpoint,
    Tensor,
    Io,
    Core,
}

#[derive(Clone, Debug)]
pub struct MultiscaleMambaError {
    pub kind: MultiscaleMambaErrorKind,
    pub core_code: Option<&'static str>,
    pub field: String,
    pub origin: String,
    pub reason: String,
}

impl MultiscaleMambaError {
    pub fn new(
        kind: MultiscaleMambaErrorKind,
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
            MultiscaleMambaErrorKind::InvalidConfig => "invalid_config",
            MultiscaleMambaErrorKind::InvalidInput => "invalid_inputs",
            MultiscaleMambaErrorKind::IncompatibleCheckpoint => "invalid_checkpoint",
            MultiscaleMambaErrorKind::Tensor => "tensor_error",
            MultiscaleMambaErrorKind::Io => "io",
            MultiscaleMambaErrorKind::Core => "invalid_model",
        });
        Error::new(
            code,
            self.field.clone(),
            self.origin.clone(),
            self.reason.clone(),
        )
    }
}

impl fmt::Display for MultiscaleMambaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}/{}] {}", self.origin, self.field, self.reason)
    }
}

impl std::error::Error for MultiscaleMambaError {}

impl From<Error> for MultiscaleMambaError {
    fn from(err: Error) -> Self {
        let code = match err.code {
            "cancelled" => Some("cancelled"),
            "timeout" => Some("timeout"),
            "out_of_memory" | "resource_limit" => Some("out_of_memory"),
            "invalid_package" => Some("invalid_package"),
            "invalid_config" => Some("invalid_config"),
            "invalid_inputs" => Some("invalid_inputs"),
            "invalid_checkpoint" => Some("invalid_checkpoint"),
            _ => None,
        };
        let kind = match code {
            Some("invalid_config") => MultiscaleMambaErrorKind::InvalidConfig,
            Some("invalid_inputs") => MultiscaleMambaErrorKind::InvalidInput,
            Some("invalid_checkpoint") | Some("invalid_package") => {
                MultiscaleMambaErrorKind::IncompatibleCheckpoint
            }
            _ => MultiscaleMambaErrorKind::Core,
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

impl From<MultiscaleMambaError> for Error {
    fn from(err: MultiscaleMambaError) -> Self {
        err.to_core_error()
    }
}

impl From<crate::mamba::MambaError> for MultiscaleMambaError {
    fn from(err: crate::mamba::MambaError) -> Self {
        let kind = match err.kind {
            crate::mamba::MambaErrorKind::InvalidConfig => MultiscaleMambaErrorKind::InvalidConfig,
            crate::mamba::MambaErrorKind::InvalidInput
            | crate::mamba::MambaErrorKind::UnsupportedTask => {
                MultiscaleMambaErrorKind::InvalidInput
            }
            crate::mamba::MambaErrorKind::IncompatibleCheckpoint => {
                MultiscaleMambaErrorKind::IncompatibleCheckpoint
            }
            crate::mamba::MambaErrorKind::Tensor => MultiscaleMambaErrorKind::Tensor,
            crate::mamba::MambaErrorKind::Io => MultiscaleMambaErrorKind::Io,
            crate::mamba::MambaErrorKind::Core => MultiscaleMambaErrorKind::Core,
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

impl From<crate::frequency::FrequencyError> for MultiscaleMambaError {
    fn from(err: crate::frequency::FrequencyError) -> Self {
        let kind = match err.kind {
            crate::frequency::FrequencyErrorKind::InvalidConfig
            | crate::frequency::FrequencyErrorKind::UnknownTask => {
                MultiscaleMambaErrorKind::InvalidConfig
            }
            crate::frequency::FrequencyErrorKind::InvalidInput
            | crate::frequency::FrequencyErrorKind::OddSumLength
            | crate::frequency::FrequencyErrorKind::ExtraColumn
            | crate::frequency::FrequencyErrorKind::UnsupportedTask => {
                MultiscaleMambaErrorKind::InvalidInput
            }
            crate::frequency::FrequencyErrorKind::IncompatibleCheckpoint => {
                MultiscaleMambaErrorKind::IncompatibleCheckpoint
            }
            crate::frequency::FrequencyErrorKind::Tensor => MultiscaleMambaErrorKind::Tensor,
            crate::frequency::FrequencyErrorKind::Io => MultiscaleMambaErrorKind::Io,
            crate::frequency::FrequencyErrorKind::Core => MultiscaleMambaErrorKind::Core,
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

pub(crate) fn tensor_err(
    origin: &str,
    field: &str,
    err: candle_core::Error,
) -> MultiscaleMambaError {
    let _ = err;
    MultiscaleMambaError::new(
        MultiscaleMambaErrorKind::Tensor,
        field,
        origin,
        "张量计算失败",
    )
}

pub(crate) fn check_exact_keys(
    map: &NamedTensors,
    expected: &BTreeSet<String>,
    origin: &str,
    label: &str,
) -> Result<(), MultiscaleMambaError> {
    if let Some(missing) = expected.iter().find(|k| !map.contains_key(*k)) {
        return Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::IncompatibleCheckpoint,
            missing.clone(),
            origin,
            format!("缺少必需{label}键"),
        ));
    }
    if let Some(extra) = map.keys().find(|k| !expected.contains(*k)) {
        return Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::IncompatibleCheckpoint,
            extra.clone(),
            origin,
            format!("存在未登记的{label}键"),
        ));
    }
    Ok(())
}

pub(crate) fn require_f32(
    map: &NamedTensors,
    key: &str,
    expected_shape: &[usize],
    origin: &str,
) -> Result<Tensor, MultiscaleMambaError> {
    let t = map.get(key).ok_or_else(|| {
        MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            "缺少必需张量键",
        )
    })?;
    if t.dtype() != DType::F32 {
        return Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            format!("张量类型不符：期望 F32，实际 {:?}", t.dtype()),
        ));
    }
    if t.dims() != expected_shape {
        return Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            format!("张量形状不符：期望 {expected_shape:?}，实际 {:?}", t.dims()),
        ));
    }
    Ok(t.clone())
}

pub(crate) fn check_dropout_zero(dropout: f64, origin: &str) -> Result<(), MultiscaleMambaError> {
    if !dropout.is_finite() || dropout != 0.0 {
        return Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidConfig,
            "dropout",
            origin,
            "当前仅支持确定性 dropout=0.0",
        ));
    }
    Ok(())
}

/// 精确匹配 `tools/reference/multiscale_mamba.py::_param_center_scale`（含 `a_log`、`d_skip`、`._weight`/`._bias`）。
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
    pub fn validate(&self, origin: &str) -> Result<(), MultiscaleMambaError> {
        if self.scheme != "fnv1a64_splitmix64_f32_v1" {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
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
                return Err(MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::InvalidConfig,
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
        if key.ends_with("affine_weight")
            || key.ends_with(".gamma")
            || key.ends_with(".mult_bias")
            || (key.contains("norm") && (key.ends_with(".weight") || key.ends_with("._weight")))
        {
            return (self.norm_weight_center, self.norm_weight_scale);
        }
        if key.ends_with("affine_bias")
            || (key.contains("norm") && (key.ends_with(".bias") || key.ends_with("._bias")))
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
    ) -> Result<Tensor, MultiscaleMambaError> {
        let mut h = self.fnv_offset;
        for b in seed.to_le_bytes().iter().chain(key.as_bytes()) {
            h = (h ^ (*b as u64)).wrapping_mul(self.fnv_prime);
        }
        let total = shape.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d).ok_or_else(|| {
                MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::InvalidConfig,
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

pub fn weights_sha256(params: &NamedTensors, origin: &str) -> Result<String, MultiscaleMambaError> {
    let mut h = Sha256::new();
    for (k, t) in params {
        h.update(k.as_bytes());
        h.update([0u8]);
        let flat = t
            .detach()
            .contiguous()
            .and_then(|v| v.flatten_all())
            .and_then(|v| v.to_vec1::<f32>())
            .map_err(|e| tensor_err(origin, k, e))?;
        for v in flat {
            h.update(v.to_le_bytes());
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

pub(crate) fn add_wave_mamba_block_keys(
    prefix: &str,
    mamba_cfg: &MambaBlockConfig,
    expected: &mut BTreeSet<String>,
) {
    expected.insert(format!("{prefix}.norm.weight"));
    expected.insert(format!("{prefix}.norm.bias"));
    expected.insert(format!("{prefix}.in_proj.weight"));
    expected.insert(format!("{prefix}.in_proj.bias"));
    crate::mamba::add_mamba_block_keys(&format!("{prefix}.mamba"), mamba_cfg, expected);
    expected.insert(format!("{prefix}.out_proj.weight"));
    expected.insert(format!("{prefix}.out_proj.bias"));
}

pub(crate) fn init_wave_mamba_block_params(
    spec: &InitSpec,
    seed: u64,
    prefix: &str,
    in_channels: usize,
    mamba_cfg: &MambaBlockConfig,
    out: &mut NamedTensors,
    origin: &str,
) -> Result<(), MultiscaleMambaError> {
    let d_model = mamba_cfg.d_model;
    let di = mamba_cfg
        .d_inner()
        .map_err(|e| tensor_err(origin, prefix, e))?;
    let di_2 = di.checked_mul(2).ok_or_else(|| {
        MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidConfig,
            prefix,
            origin,
            "Mamba in_proj 维度溢出",
        )
    })?;
    let x_proj_out = mamba_cfg
        .d_state
        .checked_mul(2)
        .and_then(|v| mamba_cfg.dt_rank.checked_add(v))
        .ok_or_else(|| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                prefix,
                origin,
                "Mamba x_proj 维度溢出",
            )
        })?;
    let mut put = |suffix: &str, shape: &[usize]| -> Result<(), MultiscaleMambaError> {
        let k = format!("{prefix}.{suffix}");
        out.insert(k.clone(), spec.gen_tensor(seed, &k, shape, origin)?);
        Ok(())
    };
    put("norm.weight", &[in_channels])?;
    put("norm.bias", &[in_channels])?;
    put("in_proj.weight", &[d_model, in_channels])?;
    put("in_proj.bias", &[d_model])?;
    put("mamba.in_proj.weight", &[di_2, d_model])?;
    put("mamba.conv1d.weight", &[di, 1, mamba_cfg.d_conv])?;
    put("mamba.conv1d.bias", &[di])?;
    put("mamba.x_proj.weight", &[x_proj_out, di])?;
    put("mamba.dt_proj.weight", &[di, mamba_cfg.dt_rank])?;
    put("mamba.dt_proj.bias", &[di])?;
    put("mamba.A_log", &[di, mamba_cfg.d_state])?;
    put("mamba.D", &[di])?;
    put("mamba.out_proj.weight", &[d_model, di])?;
    put("out_proj.weight", &[in_channels, d_model])?;
    put("out_proj.bias", &[in_channels])?;
    Ok(())
}

pub(crate) fn load_wave_mamba_block(
    prefix: &str,
    in_channels: usize,
    mamba_cfg: &MambaBlockConfig,
    params: &NamedTensors,
    origin: &str,
) -> Result<WaveMambaBlock, MultiscaleMambaError> {
    let d_model = mamba_cfg.d_model;
    let norm = LayerNorm {
        weight: require_f32(
            params,
            &format!("{prefix}.norm.weight"),
            &[in_channels],
            origin,
        )?,
        bias: require_f32(
            params,
            &format!("{prefix}.norm.bias"),
            &[in_channels],
            origin,
        )?,
        eps: 1e-5,
    };
    let mamba =
        crate::mamba::load_mamba_block(&format!("{prefix}.mamba"), mamba_cfg, params, origin)?;
    Ok(WaveMambaBlock {
        in_channels,
        d_model,
        norm,
        in_proj_w: require_f32(
            params,
            &format!("{prefix}.in_proj.weight"),
            &[d_model, in_channels],
            origin,
        )?,
        in_proj_b: require_f32(
            params,
            &format!("{prefix}.in_proj.bias"),
            &[d_model],
            origin,
        )?,
        mamba,
        out_proj_w: require_f32(
            params,
            &format!("{prefix}.out_proj.weight"),
            &[in_channels, d_model],
            origin,
        )?,
        out_proj_b: require_f32(
            params,
            &format!("{prefix}.out_proj.bias"),
            &[in_channels],
            origin,
        )?,
    })
}

pub(crate) fn insert_wave_mamba_block_params(
    prefix: &str,
    block: &WaveMambaBlock,
    out: &mut NamedTensors,
) {
    out.insert(format!("{prefix}.norm.weight"), block.norm.weight.clone());
    out.insert(format!("{prefix}.norm.bias"), block.norm.bias.clone());
    out.insert(format!("{prefix}.in_proj.weight"), block.in_proj_w.clone());
    out.insert(format!("{prefix}.in_proj.bias"), block.in_proj_b.clone());
    crate::mamba::insert_mamba_block_params(&format!("{prefix}.mamba"), &block.mamba, out);
    out.insert(
        format!("{prefix}.out_proj.weight"),
        block.out_proj_w.clone(),
    );
    out.insert(format!("{prefix}.out_proj.bias"), block.out_proj_b.clone());
}

pub(crate) fn init_gp_params_ms(
    spec: &InitSpec,
    seed: u64,
    gp_cfgs: &[its_nn::frequency::graph::GpModuleConfig],
    params: &mut NamedTensors,
    origin: &str,
) -> Result<(), MultiscaleMambaError> {
    for (i, gc) in gp_cfgs.iter().enumerate() {
        for (k, shape) in crate::frequency::waveform::gp_param_specs(i, gc) {
            params.insert(k.clone(), spec.gen_tensor(seed, &k, &shape, origin)?);
        }
    }
    Ok(())
}

pub(crate) fn init_graph_params_ms(
    spec: &InitSpec,
    seed: u64,
    n_points: usize,
    node_dim: usize,
    params: &mut NamedTensors,
    origin: &str,
) -> Result<(), MultiscaleMambaError> {
    for (k, shape) in [
        (
            "_graph_constructor._embedding1.weight",
            vec![n_points, node_dim],
        ),
        (
            "_graph_constructor._embedding2.weight",
            vec![n_points, node_dim],
        ),
        (
            "_graph_constructor._linear1.weight",
            vec![node_dim, node_dim],
        ),
        ("_graph_constructor._linear1.bias", vec![node_dim]),
        (
            "_graph_constructor._linear2.weight",
            vec![node_dim, node_dim],
        ),
        ("_graph_constructor._linear2.bias", vec![node_dim]),
    ] {
        params.insert(k.into(), spec.gen_tensor(seed, k, &shape, origin)?);
    }
    Ok(())
}

pub(crate) fn init_moe_block_params_ms(
    spec: &InitSpec,
    seed: u64,
    dim: usize,
    num_experts: usize,
    params: &mut NamedTensors,
    origin: &str,
) -> Result<(), MultiscaleMambaError> {
    params.insert(
        "moe.gate.to_gates.weight".into(),
        spec.gen_tensor(
            seed,
            "moe.gate.to_gates.weight",
            &[num_experts, dim],
            origin,
        )?,
    );
    for e in 0..num_experts {
        for (k, shape) in crate::frequency::wavemoe::expert_param_specs(
            &format!("moe.experts.experts.{e}"),
            dim,
            false,
        ) {
            params.insert(k.clone(), spec.gen_tensor(seed, &k, &shape, origin)?);
        }
    }
    params.insert(
        "moe_block.moe_prenorm.gamma".into(),
        spec.gen_tensor(seed, "moe_block.moe_prenorm.gamma", &[dim], origin)?,
    );
    for ff in ["moe_block.ff_before", "moe_block.ff_after"] {
        for (k, shape) in crate::frequency::wavemoe::expert_param_specs(ff, dim, true) {
            params.insert(k.clone(), spec.gen_tensor(seed, &k, &shape, origin)?);
        }
    }
    Ok(())
}

pub(crate) fn add_moe_block_keys(dim: usize, num_experts: usize, expected: &mut BTreeSet<String>) {
    expected.insert("moe.gate.to_gates.weight".into());
    for e in 0..num_experts {
        for (k, _) in crate::frequency::wavemoe::expert_param_specs(
            &format!("moe.experts.experts.{e}"),
            dim,
            false,
        ) {
            expected.insert(k);
        }
    }
    expected.insert("moe_block.moe_prenorm.gamma".into());
    for ff in ["moe_block.ff_before", "moe_block.ff_after"] {
        for (k, _) in crate::frequency::wavemoe::expert_param_specs(ff, dim, true) {
            expected.insert(k);
        }
    }
}

pub(crate) fn insert_moe_block_params(
    moe_block: &its_nn::st_moe::SparseMoEBlock,
    out: &mut NamedTensors,
) {
    out.insert(
        "moe.gate.to_gates.weight".into(),
        moe_block.moe.gate.to_gates_weight.clone(),
    );
    for (e, exp) in moe_block.moe.experts.iter().enumerate() {
        crate::frequency::wavemoe::insert_expert_params(
            &format!("moe.experts.experts.{e}"),
            exp,
            out,
        );
    }
    out.insert(
        "moe_block.moe_prenorm.gamma".into(),
        moe_block.moe_prenorm.gamma.clone(),
    );
    if let Some(ff) = &moe_block.ff_before {
        crate::frequency::wavemoe::insert_expert_params("moe_block.ff_before", ff, out);
    }
    if let Some(ff) = &moe_block.ff_after {
        crate::frequency::wavemoe::insert_expert_params("moe_block.ff_after", ff, out);
    }
}

pub(crate) fn load_dwt_idwt_pair(
    wavelet: &str,
    levels: usize,
    buffers: Option<&NamedTensors>,
    origin: &str,
) -> Result<
    (
        its_nn::frequency::wavelet::Dwt1dForward,
        its_nn::frequency::wavelet::Dwt1dInverse,
    ),
    MultiscaleMambaError,
> {
    use its_nn::frequency::wavelet::{Dwt1dForward, Dwt1dInverse, WaveletMode};
    match buffers {
        Some(buf) => {
            let load_vec = |key: &str| -> Result<Vec<f32>, MultiscaleMambaError> {
                let t = buf.get(key).ok_or_else(|| {
                    MultiscaleMambaError::new(
                        MultiscaleMambaErrorKind::IncompatibleCheckpoint,
                        key,
                        origin,
                        "缺少必需小波滤波器缓冲",
                    )
                })?;
                if t.dtype() != DType::F32 {
                    return Err(MultiscaleMambaError::new(
                        MultiscaleMambaErrorKind::IncompatibleCheckpoint,
                        key,
                        origin,
                        "小波滤波器缓冲须为 F32",
                    ));
                }
                let v = t
                    .flatten_all()
                    .and_then(|x| x.to_vec1::<f32>())
                    .map_err(|e| tensor_err(origin, key, e))?;
                if v.is_empty() || v.iter().any(|x| !x.is_finite()) {
                    return Err(MultiscaleMambaError::new(
                        MultiscaleMambaErrorKind::IncompatibleCheckpoint,
                        key,
                        origin,
                        "小波滤波器缓冲为空或含非有限值",
                    ));
                }
                Ok(v)
            };
            let h0 = load_vec("dwt.h0")?;
            let h1 = load_vec("dwt.h1")?;
            let g0 = load_vec("idwt.g0")?;
            let g1 = load_vec("idwt.g1")?;
            Ok((
                Dwt1dForward::from_buffers(h0, h1, levels, WaveletMode::Symmetric)
                    .map_err(|e| tensor_err(origin, "dwt", e))?,
                Dwt1dInverse::from_buffers(g0, g1, WaveletMode::Zero)
                    .map_err(|e| tensor_err(origin, "idwt", e))?,
            ))
        }
        None => Ok((
            Dwt1dForward::from_name(wavelet, levels, WaveletMode::Symmetric)
                .map_err(|e| tensor_err(origin, "dwt", e))?,
            Dwt1dInverse::from_name(wavelet, WaveletMode::Zero)
                .map_err(|e| tensor_err(origin, "idwt", e))?,
        )),
    }
}

pub(crate) fn insert_dwt_buffers(
    dwt: &its_nn::frequency::wavelet::Dwt1dForward,
    idwt: &its_nn::frequency::wavelet::Dwt1dInverse,
    out: &mut NamedTensors,
    origin: &str,
) -> Result<(), MultiscaleMambaError> {
    let dev = &Device::Cpu;
    for (k, v) in [
        ("dwt.h0", &dwt.h0),
        ("dwt.h1", &dwt.h1),
        ("idwt.g0", &idwt.g0),
        ("idwt.g1", &idwt.g1),
    ] {
        out.insert(
            k.into(),
            Tensor::from_vec(v.clone(), (1, 1, v.len()), dev)
                .map_err(|e| tensor_err(origin, k, e))?,
        );
    }
    Ok(())
}

pub(crate) fn insert_moe_threshold_buffers(
    moe_block: &its_nn::st_moe::SparseMoEBlock,
    out: &mut NamedTensors,
    origin: &str,
) -> Result<(), MultiscaleMambaError> {
    let dev = &Device::Cpu;
    out.insert(
        "moe.gate.threshold_train".into(),
        Tensor::from_vec(
            moe_block.moe.gate.threshold_train.clone(),
            moe_block.moe.gate.threshold_train.len(),
            dev,
        )
        .map_err(|e| tensor_err(origin, "moe.gate.threshold_train", e))?,
    );
    out.insert(
        "moe.gate.threshold_eval".into(),
        Tensor::from_vec(
            moe_block.moe.gate.threshold_eval.clone(),
            moe_block.moe.gate.threshold_eval.len(),
            dev,
        )
        .map_err(|e| tensor_err(origin, "moe.gate.threshold_eval", e))?,
    );
    Ok(())
}

pub(crate) fn dwt_buffer_keys(expected: &mut BTreeSet<String>) {
    for k in ["dwt.h0", "dwt.h1", "idwt.g0", "idwt.g1"] {
        expected.insert(k.into());
    }
}

pub(crate) fn moe_threshold_buffer_keys(expected: &mut BTreeSet<String>) {
    expected.insert("moe.gate.threshold_train".into());
    expected.insert("moe.gate.threshold_eval".into());
}

pub(crate) fn gp_wavelet_forward(
    x_in: &Tensor,
    dwt: &its_nn::frequency::wavelet::Dwt1dForward,
    idwt: &its_nn::frequency::wavelet::Dwt1dInverse,
    graph_constructor: &its_nn::frequency::graph::GraphConstructor,
    nets: &[its_nn::frequency::graph::GpModule],
    pred_len: usize,
    origin: &str,
) -> Result<(Tensor, Vec<Vec<usize>>), MultiscaleMambaError> {
    let in_dwt = x_in
        .permute((0, 2, 1))
        .and_then(|t| t.contiguous())
        .map_err(|e| tensor_err(origin, "in_dwt", e))?;
    let (yl, yhs) = dwt
        .forward(&in_dwt)
        .map_err(|e| tensor_err(origin, "dwt", e))?;
    let mut coefs = Vec::with_capacity(yhs.len() + 1);
    coefs.push(yl);
    coefs.extend(yhs);
    let shapes: Vec<Vec<usize>> = coefs.iter().map(|c| c.dims().to_vec()).collect();
    if coefs.len() != nets.len() {
        return Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidInput,
            "nets",
            origin,
            "小波子带数与图传播模块数不符",
        ));
    }
    let mut coefs_idwt = Vec::with_capacity(coefs.len());
    for (coef, net) in coefs.iter().zip(nets.iter()) {
        let gp_in = coef
            .permute((0, 2, 1))
            .and_then(|t| t.unsqueeze(3))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "gp_in", e))?;
        let new_coef = net
            .forward(&gp_in, None, None, graph_constructor)
            .and_then(|t| t.squeeze(3))
            .and_then(|t| t.permute((0, 2, 1)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "gp_out", e))?;
        let combined =
            Tensor::cat(&[coef, &new_coef], 2).map_err(|e| tensor_err(origin, "cat", e))?;
        coefs_idwt.push(combined);
    }
    let out = idwt
        .forward(&coefs_idwt[0], &coefs_idwt[1..])
        .map_err(|e| tensor_err(origin, "idwt", e))?;
    let out_t = out
        .permute((0, 2, 1))
        .and_then(|t| t.contiguous())
        .map_err(|e| tensor_err(origin, "idwt_t", e))?;
    let total_l = out_t.dim(1).map_err(|e| tensor_err(origin, "idwt_t", e))?;
    if total_l < pred_len {
        return Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidInput,
            "idwt",
            origin,
            "IDWT 重构长度小于 pred_len",
        ));
    }
    let pred_out = out_t
        .narrow(1, total_l - pred_len, pred_len)
        .and_then(|t| t.contiguous())
        .map_err(|e| tensor_err(origin, "pred_out", e))?;
    Ok((pred_out, shapes))
}

pub trait MultiscaleMambaModel {
    fn id(&self) -> &'static str;
    fn task(&self) -> &str;
    fn input_channels(&self) -> usize;
    fn named_parameters(&self) -> NamedTensors;
    fn f32_buffers(&self) -> Result<NamedTensors, MultiscaleMambaError>;
    fn config_json(&self) -> Result<serde_json::Value, MultiscaleMambaError>;
    fn weights_sha256(&self) -> Result<String, MultiscaleMambaError> {
        weights_sha256(&self.named_parameters(), self.id())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multiscale_mamba::package::{
        AnyMultiscaleMambaModel, encode_multiscale_mamba_safetensors,
    };

    #[test]
    fn wave_mamba_ignores_d_model_and_rejects_nonzero_dropout() {
        let cfg = WaveMambaConfig {
            seq_len: 12,
            pred_len: 4,
            n_points: 3,
            dropout: 0.0,
            c_out: Some(1),
            in_channels: Some(3),
            use_revin: true,
            wavelet_j: 1,
            wavelet: "db2".into(),
            subgraph_size: 2,
            node_dim: 4,
            n_gnn_layer: 1,
            d_model: 8,
            d_state: 4,
            d_conv: 2,
            expand: 2,
        };
        assert_eq!(cfg.mamba_cfg().d_model, 3);
        let mut bad = cfg.clone();
        bad.dropout = 0.1;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn base_rejects_extra_buffer_and_qc_validates_contracts() -> Result<(), MultiscaleMambaError> {
        let cfg = MtMambaBaseConfig {
            seq_len: 12,
            pred_len: 4,
            n_points: 3,
            dropout: 0.0,
            c_out: 1,
            d_model: 8,
            d_state: 4,
            d_conv: 2,
            expand: 2,
        };
        let model = MtMambaBase::init(cfg.clone(), &InitSpec::default(), 401)?;
        let mut extra = NamedTensors::new();
        extra.insert(
            "dwt.h0".into(),
            Tensor::zeros((1, 1, 2), DType::F32, &Device::Cpu)
                .map_err(|e| tensor_err(MTMAMBA_BASE_ID, "dwt.h0", e))?,
        );
        let bytes = encode_multiscale_mamba_safetensors(&model.named_parameters(), &extra)?;
        let val = serde_json::to_value(&cfg).map_err(|_| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                MTMAMBA_BASE_ID,
                "序列化失败",
            )
        })?;
        assert!(
            AnyMultiscaleMambaModel::decode_from_safetensors(MTMAMBA_BASE_ID, &val, &bytes)
                .is_err()
        );

        let qc_bad: QcMtWaveSmeConfig = serde_json::from_value(serde_json::json!({
            "seq_len": 12, "pred_len": 4, "label_len": 4, "enc_in": 3, "d_lf": 3,
            "use_graph_propagation": false, "graph_adjacency_mode": "static_identity"
        }))
        .map_err(|_| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                QC_MTWAVE_SME_ID,
                "解析失败",
            )
        })?;
        assert!(qc_bad.validate().is_err());

        let qc_bad2: QcMtWaveSmeConfig = serde_json::from_value(serde_json::json!({
            "seq_len": 12, "pred_len": 4, "label_len": 4, "enc_in": 3, "d_lf": 3,
            "world_model_stage": "process_pretrain", "quality_task_enabled": false
        }))
        .map_err(|_| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                QC_MTWAVE_SME_ID,
                "解析失败",
            )
        })?;
        assert!(qc_bad2.validate().is_err());

        let qc_zero_cfg: QcMtWaveSmeConfig = serde_json::from_value(serde_json::json!({
            "seq_len": 12, "pred_len": 4, "label_len": 4, "enc_in": 3, "d_lf": 3,
            "d_model": 8, "d_state": 4, "d_conv": 2, "expand": 2,
            "n_experts": 3, "top_k": 2, "wavelet": "db2", "wavelet_levels": 1,
            "graph_rank": 2, "dropout": 0.0,
            "main_output_mode": "residual", "main_residual_scale": 1.0,
            "residual_head_init": "zero"
        }))
        .map_err(|_| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                QC_MTWAVE_SME_ID,
                "解析失败",
            )
        })?;
        let qc_zero = QcMtWaveSme::init(qc_zero_cfg, &InitSpec::default(), 401)?;
        let x_in = Tensor::from_vec(
            (0..36).map(|i| (i as f32) * 0.1 - 1.5).collect(),
            (1, 12, 3),
            &Device::Cpu,
        )
        .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "x", e))?;
        let lf_in = Tensor::from_vec(vec![0.1_f32, -0.2, 0.3], (1, 3), &Device::Cpu)
            .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "lf", e))?;
        let out = qc_zero.forward(&x_in, &lf_in)?;
        let baseline = x_in
            .narrow(1, 11, 1)
            .and_then(|t| t.repeat((1, 8, 1)))
            .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "baseline", e))?;
        let diff = out
            .main_output
            .sub(&baseline)
            .and_then(|d| d.abs())
            .and_then(|d| d.flatten_all())
            .and_then(|d| d.to_vec1::<f32>())
            .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "diff", e))?
            .into_iter()
            .fold(0.0_f32, f32::max);
        assert_eq!(diff, 0.0);
        Ok(())
    }
}
