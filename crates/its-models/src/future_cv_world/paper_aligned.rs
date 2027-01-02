//! `FutureCVPaperAlignedWorldModel` 及其子类（`ConcatFusion` / `OracleZeroed`）纯 Rust CPU 实现（#26，4.0.1-cpu-9，方案 A）。
//!
//! 精确对齐上游 `FutureCVPaperAlignedWorldModel.py`、`FutureCVPaperAlignedWorldModelConcatFusion.py`、
//! `FutureCVPaperAlignedWorldModelOracleZeroed.py` 及 `AttnRes.py`、`WaveletEncoderLayer.py`、
//! `idwt_inverse.py`、`lightweight_graph_prop.py`：
//! - 历史分支：`RevIN(norm) -> permute -> DWT1D -> LightweightGraphProp(low+high) -> IDWT1D -> permute -> RevIN(denorm) -> hist_proj`
//!   （`enable_dwt_gp=false` 时仍执行 `RevIN(norm) -> RevIN(denorm) -> hist_proj`）
//! - 候选分支：`RevIN(norm) -> cv_proj + cv_pe -> 可选 cv_mixer -> 可选 target_history_conditioning`
//! - 跨分支融合：标准模型用 `fusion_attn + fusion_ln`；`ConcatFusion` 删除 `fusion_attn` 改为 `fusion_concat_proj + fusion_ln`
//! - 主干：`e_layers` 个 `AttnResMambaMoEBlock`（`cross_attn -> AttnRes -> HybridSequenceMixer -> MoE/moe_replacement -> FFN`）
//! - 输出头：`head` + 可选 `residual_shortcut` + `direct/hybrid` 基线混合 + `fcao_alias_from_main`
//! - 负对照：`FutureCVPaperAlignedWorldModelOracleZeroed` 用 `x_hist[:, -1:, :n_cv]` 重复 `pred_len` 替换 `future_cv`（断链、不可 `Respond`）

use std::collections::BTreeSet;

use candle_core::{DType, Device, Tensor};
use its_nn::revin::RevIN;
use its_nn::tensor_ops::linear_nd_f32;
use its_nn::wavelet_filters::wavelet_filters;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::future_cv::{FutureCvError, FutureCvErrorKind, FutureCvInputs, FutureCvOutput, Respond};

use super::shared::{
    FcvGru, FcvLayerNorm, FcvLinear, HybridSequenceMixer, LightweightMoEBlock, MultiheadAttention,
    SequenceMixerType,
};
use super::{
    FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID, FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID,
    FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID, FutureCvInitSpec, FutureCvWorldError,
    FutureCvWorldErrorKind, FutureCvWorldModel, NamedTensors, check_dropout_zero, check_exact_keys,
    check_finite_f32, fcao_alias_from_main, require_f32, tensor_err, tensor_has_nonzero_f32,
};

// ---------------------------------------------------------------------------
// 配置与校验
// ---------------------------------------------------------------------------

fn default_c_out() -> usize {
    10
}
fn default_d_model() -> usize {
    64
}
fn default_n_heads() -> usize {
    4
}
fn default_e_layers() -> usize {
    2
}
fn default_d_state() -> usize {
    16
}
fn default_d_conv() -> usize {
    4
}
fn default_expand() -> usize {
    2
}
fn default_num_experts() -> usize {
    4
}
fn default_moe_top_k() -> usize {
    2
}
fn default_dropout() -> f64 {
    0.1
}
fn default_history_wavelet() -> String {
    "db4".to_owned()
}
fn default_history_gcn_depth() -> usize {
    2
}
fn default_history_gcn_alpha() -> f64 {
    0.05
}
fn default_main_output_mode() -> String {
    "direct".to_owned()
}
fn default_one_f64() -> f64 {
    1.0
}
fn default_none_str() -> String {
    "none".to_owned()
}
fn default_default_str() -> String {
    "default".to_owned()
}
fn default_match_residual_head() -> String {
    "match_residual_head".to_owned()
}
fn default_auto_str() -> String {
    "auto".to_owned()
}
fn default_mamba_str() -> String {
    "mamba".to_owned()
}
fn default_math_str() -> String {
    "math".to_owned()
}
fn default_true() -> bool {
    true
}
fn default_task_name() -> String {
    "long_term_forecast".to_owned()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MainOutputMode {
    Direct,
    Hybrid,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TargetHistoryEncoderType {
    None,
    Mean,
    Gru,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidualHeadInit {
    Default,
    Zero,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidualShortcutInit {
    MatchResidualHead,
    Default,
    Zero,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SafeMode {
    Auto,
    StrictGru,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FutureMixerChoice {
    Identity,
    Ffn,
    Gru,
    Mamba,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResolvedPaperAlignedOptions {
    pub main_output_mode: MainOutputMode,
    pub target_history_encoder_type: TargetHistoryEncoderType,
    pub residual_head_init: ResidualHeadInit,
    pub residual_shortcut_init: ResidualShortcutInit,
    pub safe_mode: SafeMode,
    pub sequence_mixer_type: SequenceMixerType,
    pub future_mixer_choice: FutureMixerChoice,
    pub cv_mixer_type: SequenceMixerType,
    pub cv_use_mixer: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FutureCVPaperAlignedConfig {
    pub n_hist_features: usize,
    pub n_future_cv_features: usize,
    pub n_quality_features: usize,
    pub pred_len: usize,
    #[serde(default = "default_c_out")]
    pub c_out: usize,
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    #[serde(default = "default_n_heads")]
    pub n_heads: usize,
    #[serde(default = "default_e_layers")]
    pub e_layers: usize,
    #[serde(default = "default_d_state")]
    pub d_state: usize,
    #[serde(default = "default_d_conv")]
    pub d_conv: usize,
    #[serde(default = "default_expand")]
    pub expand: usize,
    #[serde(default = "default_num_experts")]
    pub num_experts: usize,
    #[serde(default = "default_moe_top_k")]
    pub moe_top_k: usize,
    #[serde(default = "default_dropout")]
    pub dropout: f64,
    #[serde(default = "default_history_wavelet")]
    pub history_wavelet: String,
    #[serde(default = "default_history_gcn_depth")]
    pub history_gcn_depth: usize,
    #[serde(default = "default_history_gcn_alpha")]
    pub history_gcn_alpha: f64,
    #[serde(default = "default_main_output_mode")]
    pub main_output_mode: String,
    #[serde(default = "default_one_f64")]
    pub main_residual_scale: f64,
    #[serde(default)]
    pub hybrid_direct_residual_blend: f64,
    #[serde(default = "default_none_str")]
    pub target_history_encoder_type: String,
    #[serde(default)]
    pub residual_shortcut_enabled: bool,
    #[serde(default = "default_one_f64")]
    pub residual_shortcut_scale: f64,
    #[serde(default)]
    pub residual_shortcut_hidden: Option<usize>,
    #[serde(default = "default_default_str")]
    pub residual_head_init: String,
    #[serde(default = "default_match_residual_head")]
    pub residual_shortcut_init: String,
    #[serde(default = "default_auto_str")]
    pub world_model_mixer_safe_mode: String,
    #[serde(default = "default_mamba_str")]
    pub sequence_mixer_type: String,
    #[serde(default = "default_mamba_str")]
    pub future_mixer_type: String,
    #[serde(default = "default_math_str")]
    pub attention_backend: String,
    #[serde(default = "default_true")]
    pub enable_future_cv_branch: bool,
    #[serde(default = "default_true")]
    pub enable_quality_ctx: bool,
    #[serde(default = "default_true")]
    pub enable_dwt_gp: bool,
    #[serde(default = "default_true")]
    pub enable_mamba_in_blocks: bool,
    #[serde(default = "default_true")]
    pub enable_moe: bool,
    #[serde(default = "default_true")]
    pub enable_attn_res: bool,
    #[serde(default)]
    pub world_model_stage: Option<String>,
    #[serde(default)]
    pub seq_len: Option<usize>,
    #[serde(default)]
    pub label_len: Option<usize>,
    #[serde(default = "default_task_name")]
    pub task_name: String,
}

impl FutureCVPaperAlignedConfig {
    pub fn from_json_checked(raw: &Value, origin: &str) -> Result<Self, FutureCvWorldError> {
        let cfg: Self = serde_json::from_value(raw.clone()).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "config",
                origin,
                "FutureCVPaperAlignedConfig 字段非法或含未知字段",
            )
        })?;
        cfg.resolve_and_validate(origin)?;
        Ok(cfg)
    }

    pub fn eff_residual_shortcut_hidden(&self) -> usize {
        self.residual_shortcut_hidden
            .filter(|&v| v > 0)
            .unwrap_or_else(|| self.d_model.max(64))
    }

    pub fn eff_residual_shortcut_scale(&self) -> f64 {
        if self.residual_shortcut_scale == 0.0 {
            1.0
        } else {
            self.residual_shortcut_scale
        }
    }

    pub fn ffn_hidden(&self) -> usize {
        self.d_model.saturating_mul(2).max(32)
    }

    pub fn shortcut_in_dim(&self) -> Result<usize, FutureCvWorldError> {
        let cv2 = self.n_future_cv_features.checked_mul(2);
        let t2 = self.c_out.checked_mul(2);
        cv2.and_then(|v| v.checked_add(self.n_quality_features))
            .and_then(|v| t2.and_then(|x| v.checked_add(x)))
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "residual_shortcut",
                    FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID,
                    "residual_shortcut 输入维度溢出",
                )
            })
    }

    pub fn resolve_and_validate(
        &self,
        origin: &str,
    ) -> Result<ResolvedPaperAlignedOptions, FutureCvWorldError> {
        check_dropout_zero(self.dropout, origin)?;

        if !matches!(
            self.task_name.as_str(),
            "long_term_forecast" | "short_term_forecast"
        ) {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::UnsupportedTask,
                "task_name",
                origin,
                "FutureCVPaperAlignedWorldModel 系列仅支持预测任务",
            ));
        }

        if self.n_hist_features == 0
            || self.n_future_cv_features == 0
            || self.n_quality_features == 0
            || self.pred_len == 0
            || self.c_out == 0
            || self.d_model == 0
            || self.n_heads == 0
            || !self.d_model.is_multiple_of(self.n_heads)
            || self.e_layers == 0
            || self.d_state == 0
            || self.d_conv == 0
            || self.expand == 0
            || self.history_gcn_depth == 0
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "config",
                origin,
                "模型维度、头数、层数与图传播深度须为正且 d_model 可被 n_heads 整除",
            ));
        }

        if !self.history_gcn_alpha.is_finite()
            || !self.main_residual_scale.is_finite()
            || !self.residual_shortcut_scale.is_finite()
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "config",
                origin,
                "浮点超参数含非有限值",
            ));
        }

        wavelet_filters(&self.history_wavelet).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "history_wavelet",
                origin,
                "不支持的小波基",
            )
        })?;

        let raw_mode = self.main_output_mode.trim().to_ascii_lowercase();
        let norm_mode = if raw_mode.is_empty() {
            "direct"
        } else {
            raw_mode.as_str()
        };
        let main_output_mode = match norm_mode {
            "direct" => MainOutputMode::Direct,
            "hybrid" => MainOutputMode::Hybrid,
            _ => {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "main_output_mode",
                    origin,
                    "invalid_main_output_mode",
                ));
            }
        };

        if !self.hybrid_direct_residual_blend.is_finite()
            || !(0.0..=1.0).contains(&self.hybrid_direct_residual_blend)
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "hybrid_direct_residual_blend",
                origin,
                "invalid_hybrid_direct_residual_blend",
            ));
        }

        let raw_th = self.target_history_encoder_type.trim().to_ascii_lowercase();
        let norm_th = if raw_th.is_empty() {
            "none"
        } else if raw_th == "identity" {
            "mean"
        } else {
            raw_th.as_str()
        };
        let target_history_encoder_type = match norm_th {
            "none" => TargetHistoryEncoderType::None,
            "mean" => TargetHistoryEncoderType::Mean,
            "gru" => TargetHistoryEncoderType::Gru,
            _ => {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "target_history_encoder_type",
                    origin,
                    "invalid_target_history_encoder_type",
                ));
            }
        };

        let raw_rhi = self.residual_head_init.trim().to_ascii_lowercase();
        let norm_rhi = if raw_rhi.is_empty() {
            "default"
        } else {
            raw_rhi.as_str()
        };
        let residual_head_init = match norm_rhi {
            "default" => ResidualHeadInit::Default,
            "zero" => ResidualHeadInit::Zero,
            _ => {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "residual_head_init",
                    origin,
                    "invalid_residual_head_init",
                ));
            }
        };

        let raw_rsi = self.residual_shortcut_init.trim().to_ascii_lowercase();
        let norm_rsi = if raw_rsi.is_empty() {
            "match_residual_head"
        } else {
            raw_rsi.as_str()
        };
        let residual_shortcut_init = match norm_rsi {
            "match_residual_head" => ResidualShortcutInit::MatchResidualHead,
            "default" => ResidualShortcutInit::Default,
            "zero" => ResidualShortcutInit::Zero,
            _ => {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "residual_shortcut_init",
                    origin,
                    "invalid_residual_shortcut_init",
                ));
            }
        };

        let raw_sm = self.world_model_mixer_safe_mode.trim().to_ascii_lowercase();
        let safe_mode = match raw_sm.as_str() {
            "auto" => SafeMode::Auto,
            "strict_gru" => SafeMode::StrictGru,
            _ => {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "world_model_mixer_safe_mode",
                    origin,
                    "invalid_safe_mode",
                ));
            }
        };

        let raw_seq = self.sequence_mixer_type.trim().to_ascii_lowercase();
        let norm_seq = if raw_seq.is_empty() {
            "mamba"
        } else {
            raw_seq.as_str()
        };
        let mut seq_choice = match norm_seq {
            "mamba" => SequenceMixerType::Mamba,
            "gru" => SequenceMixerType::Gru,
            "ffn" => SequenceMixerType::Ffn,
            _ => {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "sequence_mixer_type",
                    origin,
                    "invalid_sequence_mixer_type",
                ));
            }
        };

        let raw_fut = self.future_mixer_type.trim().to_ascii_lowercase();
        let norm_fut = if raw_fut.is_empty() {
            "mamba"
        } else if raw_fut == "none" {
            "identity"
        } else {
            raw_fut.as_str()
        };
        let mut fut_choice = match norm_fut {
            "identity" => FutureMixerChoice::Identity,
            "ffn" => FutureMixerChoice::Ffn,
            "gru" => FutureMixerChoice::Gru,
            "mamba" => FutureMixerChoice::Mamba,
            _ => {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "future_mixer_type",
                    origin,
                    "invalid_future_mixer_type",
                ));
            }
        };

        if !self.enable_mamba_in_blocks {
            seq_choice = SequenceMixerType::Ffn;
            if matches!(
                fut_choice,
                FutureMixerChoice::Mamba | FutureMixerChoice::Gru
            ) {
                fut_choice = FutureMixerChoice::Ffn;
            }
        }

        let sequence_mixer_type = match safe_mode {
            SafeMode::StrictGru => SequenceMixerType::Gru,
            SafeMode::Auto => seq_choice,
        };
        let future_mixer_choice = match safe_mode {
            SafeMode::StrictGru => FutureMixerChoice::Gru,
            SafeMode::Auto => fut_choice,
        };
        let cv_use_mixer = future_mixer_choice != FutureMixerChoice::Identity;
        let cv_mixer_type = match future_mixer_choice {
            FutureMixerChoice::Identity | FutureMixerChoice::Ffn => SequenceMixerType::Ffn,
            FutureMixerChoice::Gru => SequenceMixerType::Gru,
            FutureMixerChoice::Mamba => SequenceMixerType::Mamba,
        };

        let raw_ab = self.attention_backend.trim().to_ascii_lowercase();
        let norm_ab = if raw_ab.is_empty() {
            "math"
        } else {
            raw_ab.as_str()
        };
        if !matches!(norm_ab, "auto" | "math") {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "attention_backend",
                origin,
                "invalid_attention_backend",
            ));
        }

        Ok(ResolvedPaperAlignedOptions {
            main_output_mode,
            target_history_encoder_type,
            residual_head_init,
            residual_shortcut_init,
            safe_mode,
            sequence_mixer_type,
            future_mixer_choice,
            cv_mixer_type,
            cv_use_mixer,
        })
    }
}

// ---------------------------------------------------------------------------
// 专用算子：DWT1D / IDWT1D / LightweightGraphProp / AttnResOperator
// ---------------------------------------------------------------------------

fn validate_wavelet_buffer(
    buf: &Tensor,
    expected: &[f32],
    field: &str,
    origin: &str,
) -> Result<(), FutureCvWorldError> {
    if buf.dtype() != DType::F32 || !buf.device().is_cpu() {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::IncompatibleCheckpoint,
            field,
            origin,
            "小波滤波器缓冲区须为 CPU F32 张量",
        ));
    }
    if buf.dims() != [expected.len()] {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::IncompatibleCheckpoint,
            field,
            origin,
            "小波滤波器缓冲区形状不符",
        ));
    }
    let vals = buf
        .detach()
        .contiguous()
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                field,
                origin,
                "读取小波滤波器缓冲区失败",
            )
        })?;
    for (&actual, &exp) in vals.iter().zip(expected.iter()) {
        if !actual.is_finite() {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                field,
                origin,
                "小波滤波器缓冲区含非有限值",
            ));
        }
        if (actual - exp).abs() > 1e-6_f32 {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                field,
                origin,
                "小波滤波器缓冲区系数与配置小波基不符",
            ));
        }
    }
    Ok(())
}

/// 精确匹配上游 `WaveletEncoderLayer.DWT1D(wavelet, mode="symmetric")` 的一维小波分解。
///
/// 滤波器 `lo_d`/`hi_d` 为反转后的不可训练缓冲区（归属 `f32_buffers()`），通过显式 reflect 填充
/// 与 stride=2 Toeplitz 矩阵乘法保证输入端精确可微。
#[derive(Clone, Debug)]
pub struct PaDwt1d {
    pub lo_d: Tensor,
    pub hi_d: Tensor,
}

impl PaDwt1d {
    pub fn from_wavelet(wavelet: &str, origin: &str) -> Result<Self, FutureCvWorldError> {
        let f = wavelet_filters(wavelet).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "history_wavelet",
                origin,
                "不支持的小波基",
            )
        })?;
        let lo_rev: Vec<f32> = f.dec_lo.iter().rev().map(|&v| v as f32).collect();
        let hi_rev: Vec<f32> = f.dec_hi.iter().rev().map(|&v| v as f32).collect();
        let n = lo_rev.len();
        let lo_d =
            Tensor::from_vec(lo_rev, n, &Device::Cpu).map_err(|e| tensor_err(origin, "lo_d", e))?;
        let hi_d =
            Tensor::from_vec(hi_rev, n, &Device::Cpu).map_err(|e| tensor_err(origin, "hi_d", e))?;
        Ok(Self { lo_d, hi_d })
    }

    pub fn from_buffers(
        lo_d: Tensor,
        hi_d: Tensor,
        wavelet: &str,
        origin: &str,
    ) -> Result<Self, FutureCvWorldError> {
        let f = wavelet_filters(wavelet).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "history_wavelet",
                origin,
                "不支持的小波基",
            )
        })?;
        let lo_exp: Vec<f32> = f.dec_lo.iter().rev().map(|&v| v as f32).collect();
        let hi_exp: Vec<f32> = f.dec_hi.iter().rev().map(|&v| v as f32).collect();
        validate_wavelet_buffer(&lo_d, &lo_exp, "hist_dwt.lo_d", origin)?;
        validate_wavelet_buffer(&hi_d, &hi_exp, "hist_dwt.hi_d", origin)?;
        Ok(Self { lo_d, hi_d })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        origin: &str,
    ) -> Result<(Tensor, Tensor), FutureCvWorldError> {
        let (batch, channels, seq_len) = x.dims3().map_err(|e| tensor_err(origin, "dwt_x", e))?;
        let filter_len = self
            .lo_d
            .dims1()
            .map_err(|e| tensor_err(origin, "lo_d", e))?;
        let hi_filter_len = self
            .hi_d
            .dims1()
            .map_err(|e| tensor_err(origin, "hi_d", e))?;
        if batch == 0
            || channels == 0
            || seq_len == 0
            || filter_len == 0
            || hi_filter_len != filter_len
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "x_hist",
                origin,
                "DWT1D 输入维度或滤波器长度非法",
            ));
        }
        let bc = batch.checked_mul(channels).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "x_hist",
                origin,
                "DWT1D 批次通道乘积溢出",
            )
        })?;
        let pad_len = filter_len - 1;
        let target_len = seq_len.div_ceil(2);
        let padded = if pad_len == 0 {
            x.clone()
        } else {
            if seq_len <= pad_len {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidInput,
                    "x_hist",
                    origin,
                    "DWT1D reflect padding 要求序列长度大于滤波器长度减一",
                ));
            }
            let mut parts = Vec::with_capacity(2 * pad_len + 1);
            for i in (1..=pad_len).rev() {
                parts.push(
                    x.narrow(2, i, 1)
                        .map_err(|e| tensor_err(origin, "dwt_pad_l", e))?,
                );
            }
            parts.push(x.clone());
            for step in 1..=pad_len {
                parts.push(
                    x.narrow(2, seq_len - 1 - step, 1)
                        .map_err(|e| tensor_err(origin, "dwt_pad_r", e))?,
                );
            }
            Tensor::cat(&parts, 2).map_err(|e| tensor_err(origin, "dwt_pad", e))?
        };

        let padded_len = padded
            .dim(2)
            .map_err(|e| tensor_err(origin, "dwt_padded", e))?;
        let lo_vec = self
            .lo_d
            .detach()
            .to_vec1::<f32>()
            .map_err(|e| tensor_err(origin, "lo_d", e))?;
        let hi_vec = self
            .hi_d
            .detach()
            .to_vec1::<f32>()
            .map_err(|e| tensor_err(origin, "hi_d", e))?;

        let m_lo = build_dwt_toeplitz(&lo_vec, padded_len, target_len, x.device(), origin)?;
        let m_hi = build_dwt_toeplitz(&hi_vec, padded_len, target_len, x.device(), origin)?;

        let x_2d = padded
            .contiguous()
            .and_then(|t| t.reshape((bc, padded_len)))
            .map_err(|e| tensor_err(origin, "dwt_flat", e))?;
        let x_low = x_2d
            .matmul(&m_lo)
            .and_then(|t| t.reshape((batch, channels, target_len)))
            .map_err(|e| tensor_err(origin, "dwt_low", e))?;
        let x_high = x_2d
            .matmul(&m_hi)
            .and_then(|t| t.reshape((batch, channels, target_len)))
            .map_err(|e| tensor_err(origin, "dwt_high", e))?;
        Ok((x_low, x_high))
    }
}

fn build_dwt_toeplitz(
    filt: &[f32],
    padded_len: usize,
    target_len: usize,
    device: &Device,
    origin: &str,
) -> Result<Tensor, FutureCvWorldError> {
    let f_len = filt.len();
    if f_len == 0 || target_len == 0 {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "dwt",
            origin,
            "DWT1D 滤波器长度与目标长度须为正",
        ));
    }
    let max_needed = (target_len - 1)
        .checked_mul(2)
        .and_then(|v| v.checked_add(f_len))
        .ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "dwt",
                origin,
                "DWT1D 卷积窗口长度溢出",
            )
        })?;
    if padded_len < max_needed {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "dwt",
            origin,
            "DWT1D 填充长度不足卷积窗口",
        ));
    }
    let total = padded_len.checked_mul(target_len).ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "dwt",
            origin,
            "DWT1D 矩阵尺寸溢出",
        )
    })?;
    let mut mat = vec![0.0_f32; total];
    for t in 0..target_len {
        let base = t.checked_mul(2).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "dwt",
                origin,
                "DWT1D 步长偏移溢出",
            )
        })?;
        for (k, &coef) in filt.iter().enumerate() {
            let idx = base
                .checked_add(k)
                .and_then(|row| row.checked_mul(target_len))
                .and_then(|off| off.checked_add(t))
                .ok_or_else(|| {
                    FutureCvWorldError::new(
                        FutureCvWorldErrorKind::InvalidInput,
                        "dwt",
                        origin,
                        "DWT1D 矩阵下标溢出",
                    )
                })?;
            let slot = mat.get_mut(idx).ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidInput,
                    "dwt",
                    origin,
                    "DWT1D 矩阵下标越界",
                )
            })?;
            *slot = coef;
        }
    }
    Tensor::from_vec(mat, (padded_len, target_len), device)
        .map_err(|e| tensor_err(origin, "dwt_mat", e))
}

/// 精确匹配上游 `idwt_inverse.IDWT1D(wavelet)` 的一维逆离散小波变换。
///
/// 滤波器 `lo_r`/`hi_r` 为未反转重构滤波器（归属 `f32_buffers()`），通过转置卷积 Toeplitz 矩阵乘法
/// 与对称裁剪/零填充保持相位对齐及精确输入反向传播。
#[derive(Clone, Debug)]
pub struct PaIdwt1d {
    pub lo_r: Tensor,
    pub hi_r: Tensor,
}

impl PaIdwt1d {
    pub fn from_wavelet(wavelet: &str, origin: &str) -> Result<Self, FutureCvWorldError> {
        let f = wavelet_filters(wavelet).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "history_wavelet",
                origin,
                "不支持的小波基",
            )
        })?;
        let lo_vals: Vec<f32> = f.rec_lo.iter().map(|&v| v as f32).collect();
        let hi_vals: Vec<f32> = f.rec_hi.iter().map(|&v| v as f32).collect();
        let n = lo_vals.len();
        let lo_r = Tensor::from_vec(lo_vals, n, &Device::Cpu)
            .map_err(|e| tensor_err(origin, "lo_r", e))?;
        let hi_r = Tensor::from_vec(hi_vals, n, &Device::Cpu)
            .map_err(|e| tensor_err(origin, "hi_r", e))?;
        Ok(Self { lo_r, hi_r })
    }

    pub fn from_buffers(
        lo_r: Tensor,
        hi_r: Tensor,
        wavelet: &str,
        origin: &str,
    ) -> Result<Self, FutureCvWorldError> {
        let f = wavelet_filters(wavelet).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "history_wavelet",
                origin,
                "不支持的小波基",
            )
        })?;
        let lo_exp: Vec<f32> = f.rec_lo.iter().map(|&v| v as f32).collect();
        let hi_exp: Vec<f32> = f.rec_hi.iter().map(|&v| v as f32).collect();
        validate_wavelet_buffer(&lo_r, &lo_exp, "hist_idwt.lo_r", origin)?;
        validate_wavelet_buffer(&hi_r, &hi_exp, "hist_idwt.hi_r", origin)?;
        Ok(Self { lo_r, hi_r })
    }

    pub fn forward(
        &self,
        x_low: &Tensor,
        x_high: &Tensor,
        target_length: Option<usize>,
        origin: &str,
    ) -> Result<Tensor, FutureCvWorldError> {
        if x_low.dims() != x_high.dims() {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "idwt",
                origin,
                "IDWT1D 低频与高频张量形状不一致",
            ));
        }
        let (batch, channels, l_half) =
            x_low.dims3().map_err(|e| tensor_err(origin, "idwt_x", e))?;
        let filter_len = self
            .lo_r
            .dims1()
            .map_err(|e| tensor_err(origin, "lo_r", e))?;
        let hi_filter_len = self
            .hi_r
            .dims1()
            .map_err(|e| tensor_err(origin, "hi_r", e))?;
        if batch == 0
            || channels == 0
            || l_half == 0
            || filter_len == 0
            || hi_filter_len != filter_len
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "idwt",
                origin,
                "IDWT1D 输入维度或滤波器长度非法",
            ));
        }
        let bc = batch.checked_mul(channels).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "idwt",
                origin,
                "IDWT1D 批次通道乘积溢出",
            )
        })?;
        let default_target = l_half.checked_mul(2).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "idwt",
                origin,
                "IDWT1D 默认目标长度溢出",
            )
        })?;
        let target_len = target_length.unwrap_or(default_target);
        let full_len = (l_half - 1)
            .checked_mul(2)
            .and_then(|v| v.checked_add(filter_len))
            .ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidInput,
                    "idwt",
                    origin,
                    "IDWT1D 重构长度计算溢出",
                )
            })?;

        let lo_vec = self
            .lo_r
            .detach()
            .to_vec1::<f32>()
            .map_err(|e| tensor_err(origin, "lo_r", e))?;
        let hi_vec = self
            .hi_r
            .detach()
            .to_vec1::<f32>()
            .map_err(|e| tensor_err(origin, "hi_r", e))?;

        let t_lo = build_idwt_toeplitz(&lo_vec, l_half, full_len, x_low.device(), origin)?;
        let t_hi = build_idwt_toeplitz(&hi_vec, l_half, full_len, x_low.device(), origin)?;

        let low_2d = x_low
            .contiguous()
            .and_then(|t| t.reshape((bc, l_half)))
            .map_err(|e| tensor_err(origin, "idwt_low", e))?;
        let high_2d = x_high
            .contiguous()
            .and_then(|t| t.reshape((bc, l_half)))
            .map_err(|e| tensor_err(origin, "idwt_high", e))?;

        let y_low = low_2d
            .matmul(&t_lo)
            .map_err(|e| tensor_err(origin, "idwt_y_low", e))?;
        let y_high = high_2d
            .matmul(&t_hi)
            .map_err(|e| tensor_err(origin, "idwt_y_high", e))?;
        let y = y_low
            .add(&y_high)
            .and_then(|t| t.reshape((batch, channels, full_len)))
            .map_err(|e| tensor_err(origin, "idwt_sum", e))?;

        if full_len < target_len {
            let pad_total = target_len - full_len;
            let pad_left = pad_total / 2;
            let pad_right = pad_total - pad_left;
            let mut parts: Vec<Tensor> = Vec::with_capacity(3);
            if pad_left > 0 {
                parts.push(
                    Tensor::zeros((batch, channels, pad_left), DType::F32, x_low.device())
                        .map_err(|e| tensor_err(origin, "idwt_pad_l", e))?,
                );
            }
            parts.push(y);
            if pad_right > 0 {
                parts.push(
                    Tensor::zeros((batch, channels, pad_right), DType::F32, x_low.device())
                        .map_err(|e| tensor_err(origin, "idwt_pad_r", e))?,
                );
            }
            Tensor::cat(&parts, 2).map_err(|e| tensor_err(origin, "idwt_pad", e))
        } else if full_len > target_len {
            let trim_total = full_len - target_len;
            let trim_left = trim_total / 2;
            y.narrow(2, trim_left, target_len)
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(origin, "idwt_trim", e))
        } else {
            Ok(y)
        }
    }
}

fn build_idwt_toeplitz(
    filt: &[f32],
    l_half: usize,
    full_len: usize,
    device: &Device,
    origin: &str,
) -> Result<Tensor, FutureCvWorldError> {
    if filt.is_empty() || l_half == 0 || full_len == 0 {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "idwt",
            origin,
            "IDWT1D 滤波器或长度须为正",
        ));
    }
    let min_full = (l_half - 1)
        .checked_mul(2)
        .and_then(|v| v.checked_add(filt.len()))
        .ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "idwt",
                origin,
                "IDWT1D 最小重构长度溢出",
            )
        })?;
    if full_len < min_full {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "idwt",
            origin,
            "IDWT1D full_len 不足滤波器展开长度",
        ));
    }
    let total = l_half.checked_mul(full_len).ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "idwt",
            origin,
            "IDWT1D 矩阵尺寸溢出",
        )
    })?;
    let mut mat = vec![0.0_f32; total];
    for u in 0..l_half {
        let row_off = u.checked_mul(full_len).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "idwt",
                origin,
                "IDWT1D 行偏移溢出",
            )
        })?;
        let base = u.checked_mul(2).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "idwt",
                origin,
                "IDWT1D 步长偏移溢出",
            )
        })?;
        for (k, &coef) in filt.iter().enumerate() {
            let idx = base
                .checked_add(k)
                .and_then(|col| row_off.checked_add(col))
                .ok_or_else(|| {
                    FutureCvWorldError::new(
                        FutureCvWorldErrorKind::InvalidInput,
                        "idwt",
                        origin,
                        "IDWT1D 矩阵下标溢出",
                    )
                })?;
            let slot = mat.get_mut(idx).ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidInput,
                    "idwt",
                    origin,
                    "IDWT1D 矩阵下标越界",
                )
            })?;
            *slot = coef;
        }
    }
    Tensor::from_vec(mat, (l_half, full_len), device).map_err(|e| tensor_err(origin, "idwt_mat", e))
}

/// 精确匹配上游 `layers/lightweight_graph_prop.py::LightweightGraphProp`。
///
/// 1x1 卷积参数保持 PyTorch 3D 形状 `[C, C * (gcn_depth + 1), 1]` 与偏置 `[C]`，
/// 前向经 `squeeze(2)` + `transpose` + `linear_nd_f32` 执行以保证参数与输入全链路精确可微。
#[derive(Clone, Debug)]
pub struct LightweightGraphProp {
    pub num_features: usize,
    pub gcn_depth: usize,
    pub alpha: f64,
    pub normalize_adjacency: bool,
    pub mlp_weight: Tensor,
    pub mlp_bias: Tensor,
}

impl LightweightGraphProp {
    pub fn add_keys(prefix: &str, expected: &mut BTreeSet<String>) {
        expected.insert(format!("{prefix}.mlp.weight"));
        expected.insert(format!("{prefix}.mlp.bias"));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn init_params(
        spec: &FutureCvInitSpec,
        seed: u64,
        prefix: &str,
        num_features: usize,
        gcn_depth: usize,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), FutureCvWorldError> {
        let in_ch = num_features
            .checked_mul(gcn_depth.saturating_add(1))
            .ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    prefix,
                    origin,
                    "LightweightGraphProp 通道维度溢出",
                )
            })?;
        let wk = format!("{prefix}.mlp.weight");
        let bk = format!("{prefix}.mlp.bias");
        out.insert(
            wk.clone(),
            spec.gen_tensor(seed, &wk, &[num_features, in_ch, 1], origin)?,
        );
        out.insert(
            bk.clone(),
            spec.gen_tensor(seed, &bk, &[num_features], origin)?,
        );
        Ok(())
    }

    pub fn from_named(
        prefix: &str,
        num_features: usize,
        gcn_depth: usize,
        alpha: f64,
        normalize_adjacency: bool,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, FutureCvWorldError> {
        if gcn_depth == 0 {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                prefix,
                origin,
                "gcn_depth 必须 >= 1",
            ));
        }
        let in_ch = num_features
            .checked_mul(gcn_depth.saturating_add(1))
            .ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    prefix,
                    origin,
                    "LightweightGraphProp 通道维度溢出",
                )
            })?;
        Ok(Self {
            num_features,
            gcn_depth,
            alpha,
            normalize_adjacency,
            mlp_weight: require_f32(
                params,
                &format!("{prefix}.mlp.weight"),
                &[num_features, in_ch, 1],
                origin,
            )?,
            mlp_bias: require_f32(
                params,
                &format!("{prefix}.mlp.bias"),
                &[num_features],
                origin,
            )?,
        })
    }

    pub fn insert_params(&self, prefix: &str, out: &mut NamedTensors) {
        out.insert(format!("{prefix}.mlp.weight"), self.mlp_weight.clone());
        out.insert(format!("{prefix}.mlp.bias"), self.mlp_bias.clone());
    }

    fn normalize_adj(
        adjacency: &Tensor,
        origin: &str,
        field: &str,
    ) -> Result<Tensor, FutureCvWorldError> {
        let (batch, n_rows, n_cols) = adjacency
            .dims3()
            .map_err(|e| tensor_err(origin, field, e))?;
        if n_rows != n_cols {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                field,
                origin,
                "邻接矩阵须为方阵",
            ));
        }
        let eye = Tensor::eye(n_cols, DType::F32, adjacency.device())
            .and_then(|e| e.unsqueeze(0))
            .map_err(|e| tensor_err(origin, field, e))?;
        let with_self = adjacency
            .broadcast_add(&eye)
            .map_err(|e| tensor_err(origin, field, e))?;
        let row_sum = with_self
            .sum_keepdim(2)
            .map_err(|e| tensor_err(origin, field, e))?;
        let eps = Tensor::full(1e-6_f32, (batch, n_rows, 1), adjacency.device())
            .map_err(|e| tensor_err(origin, field, e))?;
        let clamped = row_sum
            .maximum(&eps)
            .map_err(|e| tensor_err(origin, field, e))?;
        with_self
            .broadcast_div(&clamped)
            .map_err(|e| tensor_err(origin, field, e))
    }

    pub fn forward(
        &self,
        x: &Tensor,
        adjacency: &Tensor,
        origin: &str,
        field: &str,
    ) -> Result<Tensor, FutureCvWorldError> {
        let (bx, cx, _tx) = x.dims3().map_err(|e| tensor_err(origin, field, e))?;
        let (ba, ca1, ca2) = adjacency
            .dims3()
            .map_err(|e| tensor_err(origin, field, e))?;
        if bx != ba
            || cx != self.num_features
            || ca1 != self.num_features
            || ca2 != self.num_features
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                field,
                origin,
                "LightweightGraphProp 输入或邻接矩阵形状不匹配",
            ));
        }
        let adj = if self.normalize_adjacency {
            Self::normalize_adj(adjacency, origin, field)?
        } else {
            adjacency.clone()
        };

        let mut hops = Vec::with_capacity(self.gcn_depth + 1);
        hops.push(x.clone());
        let mut h = x.clone();
        for _ in 0..self.gcn_depth {
            let prop = adj.matmul(&h).map_err(|e| tensor_err(origin, field, e))?;
            let x_part = x
                .affine(self.alpha, 0.0)
                .map_err(|e| tensor_err(origin, field, e))?;
            let prop_part = prop
                .affine(1.0 - self.alpha, 0.0)
                .map_err(|e| tensor_err(origin, field, e))?;
            h = x_part
                .add(&prop_part)
                .map_err(|e| tensor_err(origin, field, e))?;
            hops.push(h.clone());
        }

        let stacked = Tensor::cat(&hops, 1).map_err(|e| tensor_err(origin, field, e))?;
        let stacked_t = stacked
            .transpose(1, 2)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, field, e))?;
        let w_2d = self
            .mlp_weight
            .squeeze(2)
            .map_err(|e| tensor_err(origin, field, e))?;
        let out_t = linear_nd_f32(&stacked_t, &w_2d, Some(&self.mlp_bias))
            .map_err(|e| tensor_err(origin, field, e))?;
        out_t
            .transpose(1, 2)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, field, e))
    }
}

/// 精确匹配上游 `layers/AttnRes.py::AttnResOperator(d_model, eps=1e-6)`。
#[derive(Clone, Debug)]
pub struct AttnResOperator {
    pub d_model: usize,
    pub eps: f64,
    pub pseudo_query: Tensor,
}

impl AttnResOperator {
    pub fn add_keys(prefix: &str, expected: &mut BTreeSet<String>) {
        expected.insert(format!("{prefix}.pseudo_query"));
    }

    pub fn init_params(
        spec: &FutureCvInitSpec,
        seed: u64,
        prefix: &str,
        d_model: usize,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), FutureCvWorldError> {
        let k = format!("{prefix}.pseudo_query");
        out.insert(k.clone(), spec.gen_tensor(seed, &k, &[d_model], origin)?);
        Ok(())
    }

    pub fn from_named(
        prefix: &str,
        d_model: usize,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, FutureCvWorldError> {
        Ok(Self {
            d_model,
            eps: 1e-6,
            pseudo_query: require_f32(
                params,
                &format!("{prefix}.pseudo_query"),
                &[d_model],
                origin,
            )?,
        })
    }

    pub fn insert_params(&self, prefix: &str, out: &mut NamedTensors) {
        out.insert(format!("{prefix}.pseudo_query"), self.pseudo_query.clone());
    }

    /// 输入 `sources: [N_src, B, T, d]`，输出 `[B, T, d]`。
    pub fn forward(
        &self,
        sources: &Tensor,
        origin: &str,
        field: &str,
    ) -> Result<Tensor, FutureCvWorldError> {
        let (_n_src, _b, _t, d) = sources.dims4().map_err(|e| tensor_err(origin, field, e))?;
        if d != self.d_model {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                field,
                origin,
                "AttnResOperator 输入末维与 d_model 不符",
            ));
        }
        // RMSNormNoWeight(eps=1e-6)
        let denom = sources
            .sqr()
            .and_then(|t| t.mean_keepdim(3))
            .and_then(|t| t.affine(1.0, self.eps))
            .and_then(|t| t.sqrt())
            .map_err(|e| tensor_err(origin, field, e))?;
        let keys = sources
            .broadcast_div(&denom)
            .map_err(|e| tensor_err(origin, field, e))?;
        let q = self
            .pseudo_query
            .reshape((1, 1, 1, d))
            .map_err(|e| tensor_err(origin, field, e))?;
        let logits = keys
            .broadcast_mul(&q)
            .and_then(|t| t.sum(3))
            .map_err(|e| tensor_err(origin, field, e))?;
        let max_shift = logits
            .max_keepdim(0)
            .map_err(|e| tensor_err(origin, field, e))?
            .detach();
        let exps = logits
            .broadcast_sub(&max_shift)
            .and_then(|t| t.exp())
            .map_err(|e| tensor_err(origin, field, e))?;
        let exp_sum = exps
            .sum_keepdim(0)
            .map_err(|e| tensor_err(origin, field, e))?;
        let weights = exps
            .broadcast_div(&exp_sum)
            .map_err(|e| tensor_err(origin, field, e))?;
        sources
            .broadcast_mul(
                &weights
                    .unsqueeze(3)
                    .map_err(|e| tensor_err(origin, field, e))?,
            )
            .and_then(|t| t.sum(0))
            .map_err(|e| tensor_err(origin, field, e))
    }
}

// ---------------------------------------------------------------------------
// 骨干块与快捷残差头
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct MoeReplacement {
    pub norm: FcvLayerNorm,
    pub fc1: FcvLinear,
    pub fc2: FcvLinear,
}

impl MoeReplacement {
    pub fn add_keys(prefix: &str, expected: &mut BTreeSet<String>) {
        FcvLayerNorm::add_keys(&format!("{prefix}.0"), expected);
        FcvLinear::add_keys(&format!("{prefix}.1"), expected);
        FcvLinear::add_keys(&format!("{prefix}.4"), expected);
    }

    pub fn init_params(
        spec: &FutureCvInitSpec,
        seed: u64,
        prefix: &str,
        d_model: usize,
        hidden: usize,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), FutureCvWorldError> {
        FcvLayerNorm::init_params(spec, seed, &format!("{prefix}.0"), d_model, out, origin)?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}.1"),
            d_model,
            hidden,
            out,
            origin,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}.4"),
            hidden,
            d_model,
            out,
            origin,
        )?;
        Ok(())
    }

    pub fn from_named(
        prefix: &str,
        d_model: usize,
        hidden: usize,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, FutureCvWorldError> {
        Ok(Self {
            norm: FcvLayerNorm::from_named(&format!("{prefix}.0"), d_model, 1e-5, params, origin)?,
            fc1: FcvLinear::from_named(&format!("{prefix}.1"), d_model, hidden, params, origin)?,
            fc2: FcvLinear::from_named(&format!("{prefix}.4"), hidden, d_model, params, origin)?,
        })
    }

    pub fn insert_params(&self, prefix: &str, out: &mut NamedTensors) {
        self.norm.insert_params(&format!("{prefix}.0"), out);
        self.fc1.insert_params(&format!("{prefix}.1"), out);
        self.fc2.insert_params(&format!("{prefix}.4"), out);
    }

    pub fn forward(
        &self,
        x: &Tensor,
        origin: &str,
        field: &str,
    ) -> Result<Tensor, FutureCvWorldError> {
        let h = self.norm.forward(x, origin, field)?;
        let h = self
            .fc1
            .forward(&h, origin, field)?
            .gelu_erf()
            .map_err(|e| tensor_err(origin, field, e))?;
        self.fc2.forward(&h, origin, field)
    }
}

#[derive(Clone, Debug)]
pub struct AttnResMambaMoEBlock {
    pub enable_attn_res: bool,
    pub enable_moe: bool,
    pub cross_attn: MultiheadAttention,
    pub attn_res: AttnResOperator,
    pub mixer: HybridSequenceMixer,
    pub moe: LightweightMoEBlock,
    pub moe_replacement: Option<MoeReplacement>,
    pub ffn_norm: FcvLayerNorm,
    pub ffn_0: FcvLinear,
    pub ffn_3: FcvLinear,
}

impl AttnResMambaMoEBlock {
    pub fn add_keys(
        prefix: &str,
        cfg: &FutureCVPaperAlignedConfig,
        opts: &ResolvedPaperAlignedOptions,
        expected: &mut BTreeSet<String>,
    ) {
        MultiheadAttention::add_keys(&format!("{prefix}.cross_attn"), expected);
        AttnResOperator::add_keys(&format!("{prefix}.attn_res"), expected);
        HybridSequenceMixer::add_keys(
            &format!("{prefix}.mixer"),
            cfg.d_model,
            cfg.d_state,
            cfg.d_conv,
            cfg.expand,
            opts.sequence_mixer_type,
            expected,
        );
        let moe_experts = if cfg.enable_moe { cfg.num_experts } else { 1 };
        LightweightMoEBlock::add_keys(&format!("{prefix}.moe"), moe_experts, expected);
        if !cfg.enable_moe {
            MoeReplacement::add_keys(&format!("{prefix}.moe_replacement"), expected);
        }
        FcvLayerNorm::add_keys(&format!("{prefix}.ffn_norm"), expected);
        FcvLinear::add_keys(&format!("{prefix}.ffn.0"), expected);
        FcvLinear::add_keys(&format!("{prefix}.ffn.3"), expected);
    }

    pub fn init_params(
        spec: &FutureCvInitSpec,
        seed: u64,
        prefix: &str,
        cfg: &FutureCVPaperAlignedConfig,
        opts: &ResolvedPaperAlignedOptions,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), FutureCvWorldError> {
        let hidden = cfg.ffn_hidden();
        MultiheadAttention::init_params(
            spec,
            seed,
            &format!("{prefix}.cross_attn"),
            cfg.d_model,
            out,
            origin,
        )?;
        AttnResOperator::init_params(
            spec,
            seed,
            &format!("{prefix}.attn_res"),
            cfg.d_model,
            out,
            origin,
        )?;
        HybridSequenceMixer::init_params(
            spec,
            seed,
            &format!("{prefix}.mixer"),
            cfg.d_model,
            cfg.d_state,
            cfg.d_conv,
            cfg.expand,
            opts.sequence_mixer_type,
            out,
            origin,
        )?;
        let moe_experts = if cfg.enable_moe { cfg.num_experts } else { 1 };
        LightweightMoEBlock::init_params(
            spec,
            seed,
            &format!("{prefix}.moe"),
            cfg.d_model,
            moe_experts,
            out,
            origin,
        )?;
        if !cfg.enable_moe {
            MoeReplacement::init_params(
                spec,
                seed,
                &format!("{prefix}.moe_replacement"),
                cfg.d_model,
                hidden,
                out,
                origin,
            )?;
        }
        FcvLayerNorm::init_params(
            spec,
            seed,
            &format!("{prefix}.ffn_norm"),
            cfg.d_model,
            out,
            origin,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}.ffn.0"),
            cfg.d_model,
            hidden,
            out,
            origin,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}.ffn.3"),
            hidden,
            cfg.d_model,
            out,
            origin,
        )?;
        Ok(())
    }

    pub fn from_named(
        prefix: &str,
        cfg: &FutureCVPaperAlignedConfig,
        opts: &ResolvedPaperAlignedOptions,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, FutureCvWorldError> {
        let hidden = cfg.ffn_hidden();
        let (moe_experts, moe_top_k) = if cfg.enable_moe {
            (cfg.num_experts, cfg.moe_top_k)
        } else {
            (1, 1)
        };
        let moe_replacement = if cfg.enable_moe {
            None
        } else {
            Some(MoeReplacement::from_named(
                &format!("{prefix}.moe_replacement"),
                cfg.d_model,
                hidden,
                params,
                origin,
            )?)
        };
        Ok(Self {
            enable_attn_res: cfg.enable_attn_res,
            enable_moe: cfg.enable_moe,
            cross_attn: MultiheadAttention::from_named(
                &format!("{prefix}.cross_attn"),
                cfg.d_model,
                cfg.n_heads,
                params,
                origin,
            )?,
            attn_res: AttnResOperator::from_named(
                &format!("{prefix}.attn_res"),
                cfg.d_model,
                params,
                origin,
            )?,
            mixer: HybridSequenceMixer::from_named(
                &format!("{prefix}.mixer"),
                cfg.d_model,
                cfg.d_state,
                cfg.d_conv,
                cfg.expand,
                opts.sequence_mixer_type,
                params,
                origin,
            )?,
            moe: LightweightMoEBlock::from_named(
                &format!("{prefix}.moe"),
                cfg.d_model,
                moe_experts,
                moe_top_k,
                params,
                origin,
            )?,
            moe_replacement,
            ffn_norm: FcvLayerNorm::from_named(
                &format!("{prefix}.ffn_norm"),
                cfg.d_model,
                1e-5,
                params,
                origin,
            )?,
            ffn_0: FcvLinear::from_named(
                &format!("{prefix}.ffn.0"),
                cfg.d_model,
                hidden,
                params,
                origin,
            )?,
            ffn_3: FcvLinear::from_named(
                &format!("{prefix}.ffn.3"),
                hidden,
                cfg.d_model,
                params,
                origin,
            )?,
        })
    }

    pub fn insert_params(&self, prefix: &str, out: &mut NamedTensors) {
        self.cross_attn
            .insert_params(&format!("{prefix}.cross_attn"), out);
        self.attn_res
            .insert_params(&format!("{prefix}.attn_res"), out);
        self.mixer.insert_params(&format!("{prefix}.mixer"), out);
        self.moe.insert_params(&format!("{prefix}.moe"), out);
        if let Some(rep) = &self.moe_replacement {
            rep.insert_params(&format!("{prefix}.moe_replacement"), out);
        }
        self.ffn_norm
            .insert_params(&format!("{prefix}.ffn_norm"), out);
        self.ffn_0.insert_params(&format!("{prefix}.ffn.0"), out);
        self.ffn_3.insert_params(&format!("{prefix}.ffn.3"), out);
    }

    pub fn forward(
        &self,
        x: &Tensor,
        history_memory: &Tensor,
        previous_summaries: &[Tensor],
        origin: &str,
    ) -> Result<(Tensor, Tensor, Option<Tensor>), FutureCvWorldError> {
        let (batch, horizon, d_model) = x.dims3().map_err(|e| tensor_err(origin, "block_x", e))?;

        let attn_out =
            self.cross_attn
                .forward(x, history_memory, history_memory, origin, "cross_attn")?;
        let mut h = x
            .add(&attn_out)
            .map_err(|e| tensor_err(origin, "cross_attn_res", e))?;

        if self.enable_attn_res && !previous_summaries.is_empty() {
            let current_summary = h
                .mean_keepdim(1)
                .and_then(|t| t.broadcast_as((batch, horizon, d_model)))
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(origin, "attn_res_cur", e))?;
            let mut src_list = Vec::with_capacity(previous_summaries.len() + 1);
            for prev in previous_summaries {
                let expanded = prev
                    .unsqueeze(1)
                    .and_then(|t| t.broadcast_as((batch, horizon, d_model)))
                    .and_then(|t| t.contiguous())
                    .map_err(|e| tensor_err(origin, "attn_res_prev", e))?;
                src_list.push(expanded);
            }
            src_list.push(current_summary);
            let sources =
                Tensor::stack(&src_list, 0).map_err(|e| tensor_err(origin, "attn_res_src", e))?;
            let ar_out = self.attn_res.forward(&sources, origin, "attn_res")?;
            h = h
                .add(&ar_out)
                .map_err(|e| tensor_err(origin, "attn_res_add", e))?;
        }

        h = self.mixer.forward(&h, origin, "mixer")?;

        let balance_loss = if self.enable_moe {
            let moe_out = self.moe.forward(&h, origin, "moe")?;
            h = moe_out.output;
            Some(moe_out.balance_loss)
        } else {
            let Some(rep) = &self.moe_replacement else {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::Core,
                    "moe_replacement",
                    origin,
                    "禁用 MoE 时缺少 moe_replacement 模块",
                ));
            };
            let rep_out = rep.forward(&h, origin, "moe_replacement")?;
            h = h
                .add(&rep_out)
                .map_err(|e| tensor_err(origin, "moe_rep_add", e))?;
            None
        };

        let ffn_in = self.ffn_norm.forward(&h, origin, "ffn_norm")?;
        let ffn_h = self
            .ffn_0
            .forward(&ffn_in, origin, "ffn.0")?
            .gelu_erf()
            .map_err(|e| tensor_err(origin, "ffn.gelu", e))?;
        let ffn_out = self.ffn_3.forward(&ffn_h, origin, "ffn.3")?;
        h = h
            .add(&ffn_out)
            .map_err(|e| tensor_err(origin, "ffn_add", e))?;

        let summary = h
            .mean(1)
            .map_err(|e| tensor_err(origin, "block_summary", e))?;
        Ok((h, summary, balance_loss))
    }
}

#[derive(Clone, Debug)]
pub struct TargetHistoryConditioner {
    pub encoder_type: TargetHistoryEncoderType,
    pub proj: FcvLinear,
    pub gru: Option<FcvGru>,
    pub gate_norm: FcvLayerNorm,
    pub gate_linear: FcvLinear,
}

impl TargetHistoryConditioner {
    pub fn add_keys(
        prefix: &str,
        enc_type: TargetHistoryEncoderType,
        expected: &mut BTreeSet<String>,
    ) {
        if enc_type == TargetHistoryEncoderType::None {
            return;
        }
        FcvLinear::add_keys(&format!("{prefix}target_history_proj"), expected);
        if enc_type == TargetHistoryEncoderType::Gru {
            FcvGru::add_keys(&format!("{prefix}target_history_gru"), expected);
        }
        FcvLayerNorm::add_keys(&format!("{prefix}target_history_gate.0"), expected);
        FcvLinear::add_keys(&format!("{prefix}target_history_gate.1"), expected);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn init_params(
        spec: &FutureCvInitSpec,
        seed: u64,
        prefix: &str,
        enc_type: TargetHistoryEncoderType,
        target_dim: usize,
        d_model: usize,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), FutureCvWorldError> {
        if enc_type == TargetHistoryEncoderType::None {
            return Ok(());
        }
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}target_history_proj"),
            target_dim,
            d_model,
            out,
            origin,
        )?;
        if enc_type == TargetHistoryEncoderType::Gru {
            FcvGru::init_params(
                spec,
                seed,
                &format!("{prefix}target_history_gru"),
                d_model,
                d_model,
                out,
                origin,
            )?;
        }
        FcvLayerNorm::init_params(
            spec,
            seed,
            &format!("{prefix}target_history_gate.0"),
            d_model * 2,
            out,
            origin,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}target_history_gate.1"),
            d_model * 2,
            d_model,
            out,
            origin,
        )?;
        Ok(())
    }

    pub fn from_named(
        enc_type: TargetHistoryEncoderType,
        target_dim: usize,
        d_model: usize,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Option<Self>, FutureCvWorldError> {
        if enc_type == TargetHistoryEncoderType::None {
            return Ok(None);
        }
        let proj =
            FcvLinear::from_named("target_history_proj", target_dim, d_model, params, origin)?;
        let gru = if enc_type == TargetHistoryEncoderType::Gru {
            Some(FcvGru::from_named(
                "target_history_gru",
                d_model,
                d_model,
                params,
                origin,
            )?)
        } else {
            None
        };
        let gate_norm =
            FcvLayerNorm::from_named("target_history_gate.0", d_model * 2, 1e-5, params, origin)?;
        let gate_linear = FcvLinear::from_named(
            "target_history_gate.1",
            d_model * 2,
            d_model,
            params,
            origin,
        )?;
        Ok(Some(Self {
            encoder_type: enc_type,
            proj,
            gru,
            gate_norm,
            gate_linear,
        }))
    }

    pub fn insert_params(&self, out: &mut NamedTensors) {
        self.proj.insert_params("target_history_proj", out);
        if let Some(g) = &self.gru {
            g.insert_params("target_history_gru", out);
        }
        self.gate_norm.insert_params("target_history_gate.0", out);
        self.gate_linear.insert_params("target_history_gate.1", out);
    }

    pub fn apply(
        &self,
        z_cv: &Tensor,
        y_history: Option<&Tensor>,
        target_dim: usize,
        origin: &str,
    ) -> Result<Tensor, FutureCvWorldError> {
        let Some(yh) = y_history else {
            return Ok(z_cv.clone());
        };
        let (yb, yt, yc) = yh.dims3().map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "y_history",
                origin,
                "y_history 须为三维张量 [B, T, c_out]",
            )
        })?;
        let (batch, horizon, d_model) = z_cv.dims3().map_err(|e| tensor_err(origin, "z_cv", e))?;
        if yb != batch || yc != target_dim {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "y_history",
                origin,
                "y_history 批次大小或通道数与配置不符",
            ));
        }
        if yt == 0 {
            return Ok(z_cv.clone());
        }
        let target_repr = self.proj.forward(yh, origin, "target_history_proj")?;
        let ctx = match self.encoder_type {
            TargetHistoryEncoderType::None => return Ok(z_cv.clone()),
            TargetHistoryEncoderType::Mean => target_repr
                .mean(1)
                .map_err(|e| tensor_err(origin, "target_history_mean", e))?,
            TargetHistoryEncoderType::Gru => {
                let Some(g) = &self.gru else {
                    return Err(FutureCvWorldError::new(
                        FutureCvWorldErrorKind::Core,
                        "target_history_gru",
                        origin,
                        "缺少 target_history_gru",
                    ));
                };
                g.forward_seq(&target_repr, origin, "target_history_gru")?.1
            }
        };
        let expanded = ctx
            .unsqueeze(1)
            .and_then(|t| t.broadcast_as((batch, horizon, d_model)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "target_history_exp", e))?;
        let gate_in = Tensor::cat(&[z_cv, &expanded], 2)
            .map_err(|e| tensor_err(origin, "target_history_cat", e))?;
        let gate = self
            .gate_norm
            .forward(&gate_in, origin, "target_history_gate.0")?;
        let gate = self
            .gate_linear
            .forward(&gate, origin, "target_history_gate.1")?
            .tanh()
            .map_err(|e| tensor_err(origin, "target_history_tanh", e))?;
        z_cv.add(&gate)
            .map_err(|e| tensor_err(origin, "target_history_add", e))
    }
}

#[derive(Clone, Debug)]
pub struct ResidualShortcutHead {
    pub norm: FcvLayerNorm,
    pub fc1: FcvLinear,
    pub fc2: FcvLinear,
}

impl ResidualShortcutHead {
    pub fn add_keys(prefix: &str, expected: &mut BTreeSet<String>) {
        FcvLayerNorm::add_keys(&format!("{prefix}.0"), expected);
        FcvLinear::add_keys(&format!("{prefix}.1"), expected);
        FcvLinear::add_keys(&format!("{prefix}.4"), expected);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn init_params(
        spec: &FutureCvInitSpec,
        seed: u64,
        prefix: &str,
        in_dim: usize,
        hidden: usize,
        out_dim: usize,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), FutureCvWorldError> {
        FcvLayerNorm::init_params(spec, seed, &format!("{prefix}.0"), in_dim, out, origin)?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}.1"),
            in_dim,
            hidden,
            out,
            origin,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}.4"),
            hidden,
            out_dim,
            out,
            origin,
        )?;
        Ok(())
    }

    pub fn from_named(
        prefix: &str,
        in_dim: usize,
        hidden: usize,
        out_dim: usize,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, FutureCvWorldError> {
        Ok(Self {
            norm: FcvLayerNorm::from_named(&format!("{prefix}.0"), in_dim, 1e-5, params, origin)?,
            fc1: FcvLinear::from_named(&format!("{prefix}.1"), in_dim, hidden, params, origin)?,
            fc2: FcvLinear::from_named(&format!("{prefix}.4"), hidden, out_dim, params, origin)?,
        })
    }

    pub fn insert_params(&self, prefix: &str, out: &mut NamedTensors) {
        self.norm.insert_params(&format!("{prefix}.0"), out);
        self.fc1.insert_params(&format!("{prefix}.1"), out);
        self.fc2.insert_params(&format!("{prefix}.4"), out);
    }

    pub fn forward(
        &self,
        x: &Tensor,
        origin: &str,
        field: &str,
    ) -> Result<Tensor, FutureCvWorldError> {
        let h = self.norm.forward(x, origin, field)?;
        let h = self
            .fc1
            .forward(&h, origin, field)?
            .gelu_erf()
            .map_err(|e| tensor_err(origin, field, e))?;
        self.fc2.forward(&h, origin, field)
    }
}

#[derive(Clone, Debug)]
pub enum FusionStage {
    CrossAttn(MultiheadAttention),
    ConcatProj { fc0: FcvLinear, fc3: FcvLinear },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FusionKind {
    CrossAttn,
    ConcatProj,
}

#[derive(Clone, Debug)]
pub struct PaperAlignedOutput {
    pub y_main: Tensor,
    pub y_fcao: Tensor,
    pub main_delta_output: Tensor,
    pub main_direct_output: Tensor,
    pub world_model_shortcut_delta_output: Option<Tensor>,
    pub moe_balance_loss: Option<Tensor>,
}

fn check_loaded_params_finite(
    params: &NamedTensors,
    origin: &str,
) -> Result<(), FutureCvWorldError> {
    for (k, t) in params {
        check_finite_f32(t, origin, k).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                k.clone(),
                origin,
                "检查点参数须为有限 CPU F32 张量",
            )
        })?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 核心共享主体：FutureCVPaperAlignedWorldModel
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct FutureCVPaperAlignedWorldModel {
    pub config: FutureCVPaperAlignedConfig,
    pub options: ResolvedPaperAlignedOptions,
    pub hist_revin: RevIN,
    pub hist_dwt: PaDwt1d,
    pub hist_idwt: PaIdwt1d,
    pub hist_graph_prop_low: LightweightGraphProp,
    pub hist_graph_prop_high: LightweightGraphProp,
    pub hist_proj: FcvLinear,
    pub dynamic_modulator_0: FcvLinear,
    pub dynamic_modulator_2: FcvLinear,
    pub cv_revin: RevIN,
    pub cv_proj: FcvLinear,
    pub cv_pe: Tensor,
    pub cv_mixer: HybridSequenceMixer,
    pub target_history: Option<TargetHistoryConditioner>,
    pub fusion: FusionStage,
    pub fusion_ln: FcvLayerNorm,
    pub blocks: Vec<AttnResMambaMoEBlock>,
    pub head_0: FcvLayerNorm,
    pub head_1: FcvLinear,
    pub head_4: FcvLinear,
    pub residual_shortcut: Option<ResidualShortcutHead>,
}

impl FutureCVPaperAlignedWorldModel {
    fn expected_param_keys_with(
        cfg: &FutureCVPaperAlignedConfig,
        opts: &ResolvedPaperAlignedOptions,
        fusion_kind: FusionKind,
        prefix: &str,
    ) -> BTreeSet<String> {
        let mut expected = BTreeSet::new();
        expected.insert(format!("{prefix}hist_revin.affine_weight"));
        expected.insert(format!("{prefix}hist_revin.affine_bias"));
        LightweightGraphProp::add_keys(&format!("{prefix}hist_graph_prop_low"), &mut expected);
        LightweightGraphProp::add_keys(&format!("{prefix}hist_graph_prop_high"), &mut expected);
        FcvLinear::add_keys(&format!("{prefix}hist_proj"), &mut expected);
        FcvLinear::add_keys(&format!("{prefix}dynamic_modulator.0"), &mut expected);
        FcvLinear::add_keys(&format!("{prefix}dynamic_modulator.2"), &mut expected);
        expected.insert(format!("{prefix}cv_revin.affine_weight"));
        expected.insert(format!("{prefix}cv_revin.affine_bias"));
        FcvLinear::add_keys(&format!("{prefix}cv_proj"), &mut expected);
        expected.insert(format!("{prefix}cv_pe"));
        HybridSequenceMixer::add_keys(
            &format!("{prefix}cv_mixer"),
            cfg.d_model,
            cfg.d_state,
            cfg.d_conv,
            cfg.expand,
            opts.cv_mixer_type,
            &mut expected,
        );
        TargetHistoryConditioner::add_keys(prefix, opts.target_history_encoder_type, &mut expected);
        match fusion_kind {
            FusionKind::CrossAttn => {
                MultiheadAttention::add_keys(&format!("{prefix}fusion_attn"), &mut expected);
            }
            FusionKind::ConcatProj => {
                FcvLinear::add_keys(&format!("{prefix}fusion_concat_proj.0"), &mut expected);
                FcvLinear::add_keys(&format!("{prefix}fusion_concat_proj.3"), &mut expected);
            }
        }
        FcvLayerNorm::add_keys(&format!("{prefix}fusion_ln"), &mut expected);
        for i in 0..cfg.e_layers {
            AttnResMambaMoEBlock::add_keys(
                &format!("{prefix}blocks.{i}"),
                cfg,
                opts,
                &mut expected,
            );
        }
        FcvLayerNorm::add_keys(&format!("{prefix}head.0"), &mut expected);
        FcvLinear::add_keys(&format!("{prefix}head.1"), &mut expected);
        FcvLinear::add_keys(&format!("{prefix}head.4"), &mut expected);
        if cfg.residual_shortcut_enabled {
            ResidualShortcutHead::add_keys(&format!("{prefix}residual_shortcut"), &mut expected);
        }
        expected
    }

    pub fn expected_param_keys(
        cfg: &FutureCVPaperAlignedConfig,
    ) -> Result<BTreeSet<String>, FutureCvWorldError> {
        let opts = cfg.resolve_and_validate(FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID)?;
        Ok(Self::expected_param_keys_with(
            cfg,
            &opts,
            FusionKind::CrossAttn,
            "",
        ))
    }

    pub fn expected_buffer_keys() -> BTreeSet<String> {
        [
            "hist_dwt.lo_d",
            "hist_dwt.hi_d",
            "hist_idwt.lo_r",
            "hist_idwt.hi_r",
        ]
        .into_iter()
        .map(String::from)
        .collect()
    }

    /// 以带前缀的完整参数键按 `FutureCvInitSpec` 确定性初始化全部可训练参数（供子类与 `MambaCrossAttnOnly` 复用）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn init_params_with_prefix(
        cfg: &FutureCVPaperAlignedConfig,
        opts: &ResolvedPaperAlignedOptions,
        fusion_kind: FusionKind,
        spec: &FutureCvInitSpec,
        seed: u64,
        prefix: &str,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), FutureCvWorldError> {
        spec.validate(origin)?;
        let hist_sq = cfg
            .n_hist_features
            .checked_mul(cfg.n_hist_features)
            .ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "n_hist_features",
                    origin,
                    "n_hist_features^2 溢出",
                )
            })?;
        let hidden = cfg.ffn_hidden();

        for (suffix, shape) in [
            ("hist_revin.affine_weight", vec![cfg.n_hist_features]),
            ("hist_revin.affine_bias", vec![cfg.n_hist_features]),
            ("cv_revin.affine_weight", vec![cfg.n_future_cv_features]),
            ("cv_revin.affine_bias", vec![cfg.n_future_cv_features]),
            ("cv_pe", vec![1, cfg.pred_len, cfg.d_model]),
        ] {
            let k = format!("{prefix}{suffix}");
            out.insert(k.clone(), spec.gen_tensor(seed, &k, &shape, origin)?);
        }

        LightweightGraphProp::init_params(
            spec,
            seed,
            &format!("{prefix}hist_graph_prop_low"),
            cfg.n_hist_features,
            cfg.history_gcn_depth,
            out,
            origin,
        )?;
        LightweightGraphProp::init_params(
            spec,
            seed,
            &format!("{prefix}hist_graph_prop_high"),
            cfg.n_hist_features,
            cfg.history_gcn_depth,
            out,
            origin,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}hist_proj"),
            cfg.n_hist_features,
            cfg.d_model,
            out,
            origin,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}dynamic_modulator.0"),
            cfg.n_quality_features,
            cfg.d_model,
            out,
            origin,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}dynamic_modulator.2"),
            cfg.d_model,
            hist_sq,
            out,
            origin,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}cv_proj"),
            cfg.n_future_cv_features,
            cfg.d_model,
            out,
            origin,
        )?;
        HybridSequenceMixer::init_params(
            spec,
            seed,
            &format!("{prefix}cv_mixer"),
            cfg.d_model,
            cfg.d_state,
            cfg.d_conv,
            cfg.expand,
            opts.cv_mixer_type,
            out,
            origin,
        )?;
        TargetHistoryConditioner::init_params(
            spec,
            seed,
            prefix,
            opts.target_history_encoder_type,
            cfg.c_out,
            cfg.d_model,
            out,
            origin,
        )?;
        match fusion_kind {
            FusionKind::CrossAttn => {
                MultiheadAttention::init_params(
                    spec,
                    seed,
                    &format!("{prefix}fusion_attn"),
                    cfg.d_model,
                    out,
                    origin,
                )?;
            }
            FusionKind::ConcatProj => {
                FcvLinear::init_params(
                    spec,
                    seed,
                    &format!("{prefix}fusion_concat_proj.0"),
                    cfg.d_model * 2,
                    hidden,
                    out,
                    origin,
                )?;
                FcvLinear::init_params(
                    spec,
                    seed,
                    &format!("{prefix}fusion_concat_proj.3"),
                    hidden,
                    cfg.d_model,
                    out,
                    origin,
                )?;
            }
        }
        FcvLayerNorm::init_params(
            spec,
            seed,
            &format!("{prefix}fusion_ln"),
            cfg.d_model,
            out,
            origin,
        )?;
        for i in 0..cfg.e_layers {
            AttnResMambaMoEBlock::init_params(
                spec,
                seed,
                &format!("{prefix}blocks.{i}"),
                cfg,
                opts,
                out,
                origin,
            )?;
        }
        FcvLayerNorm::init_params(
            spec,
            seed,
            &format!("{prefix}head.0"),
            cfg.d_model,
            out,
            origin,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}head.1"),
            cfg.d_model,
            hidden,
            out,
            origin,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}head.4"),
            hidden,
            cfg.c_out,
            out,
            origin,
        )?;
        if cfg.residual_shortcut_enabled {
            let sc_in = cfg.shortcut_in_dim()?;
            let sc_h = cfg.eff_residual_shortcut_hidden();
            ResidualShortcutHead::init_params(
                spec,
                seed,
                &format!("{prefix}residual_shortcut"),
                sc_in,
                sc_h,
                cfg.c_out,
                out,
                origin,
            )?;
        }
        Ok(())
    }

    fn apply_residual_zero_policy(
        cfg: &FutureCVPaperAlignedConfig,
        opts: &ResolvedPaperAlignedOptions,
        prefix: &str,
        params: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), FutureCvWorldError> {
        let hidden = cfg.ffn_hidden();
        if opts.residual_head_init == ResidualHeadInit::Zero {
            FcvLinear::init_zeros(
                &format!("{prefix}head.4"),
                hidden,
                cfg.c_out,
                params,
                origin,
            )?;
        }
        let shortcut_should_zero = opts.residual_shortcut_init == ResidualShortcutInit::Zero
            || (opts.residual_shortcut_init == ResidualShortcutInit::MatchResidualHead
                && opts.residual_head_init == ResidualHeadInit::Zero);
        if cfg.residual_shortcut_enabled && shortcut_should_zero {
            let sc_h = cfg.eff_residual_shortcut_hidden();
            FcvLinear::init_zeros(
                &format!("{prefix}residual_shortcut.4"),
                sc_h,
                cfg.c_out,
                params,
                origin,
            )?;
        }
        Ok(())
    }

    fn build_with_fusion(
        config: FutureCVPaperAlignedConfig,
        fusion_kind: FusionKind,
        params: &NamedTensors,
        buffers: Option<&NamedTensors>,
        origin: &str,
    ) -> Result<Self, FutureCvWorldError> {
        let options = config.resolve_and_validate(origin)?;
        let expected = Self::expected_param_keys_with(&config, &options, fusion_kind, "");
        check_exact_keys(params, &expected, origin, "参数")?;

        let filter_len = wavelet_filters(&config.history_wavelet)
            .map_err(|_| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "history_wavelet",
                    origin,
                    "不支持的小波基",
                )
            })?
            .dec_lo
            .len();

        let (hist_dwt, hist_idwt) = match buffers {
            None => (
                PaDwt1d::from_wavelet(&config.history_wavelet, origin)?,
                PaIdwt1d::from_wavelet(&config.history_wavelet, origin)?,
            ),
            Some(bufs) => {
                let exp_bufs = Self::expected_buffer_keys();
                check_exact_keys(bufs, &exp_bufs, origin, "缓冲区")?;
                let lo_d = require_f32(bufs, "hist_dwt.lo_d", &[filter_len], origin)?;
                let hi_d = require_f32(bufs, "hist_dwt.hi_d", &[filter_len], origin)?;
                let lo_r = require_f32(bufs, "hist_idwt.lo_r", &[filter_len], origin)?;
                let hi_r = require_f32(bufs, "hist_idwt.hi_r", &[filter_len], origin)?;
                (
                    PaDwt1d::from_buffers(lo_d, hi_d, &config.history_wavelet, origin)?,
                    PaIdwt1d::from_buffers(lo_r, hi_r, &config.history_wavelet, origin)?,
                )
            }
        };

        let hist_sq = config
            .n_hist_features
            .checked_mul(config.n_hist_features)
            .ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "n_hist_features",
                    origin,
                    "n_hist_features^2 溢出",
                )
            })?;
        let hidden = config.ffn_hidden();

        let hist_revin = RevIN {
            num_features: config.n_hist_features,
            eps: 1e-5,
            subtract_last: false,
            affine_weight: Some(require_f32(
                params,
                "hist_revin.affine_weight",
                &[config.n_hist_features],
                origin,
            )?),
            affine_bias: Some(require_f32(
                params,
                "hist_revin.affine_bias",
                &[config.n_hist_features],
                origin,
            )?),
        };
        let hist_graph_prop_low = LightweightGraphProp::from_named(
            "hist_graph_prop_low",
            config.n_hist_features,
            config.history_gcn_depth,
            config.history_gcn_alpha,
            true,
            params,
            origin,
        )?;
        let hist_graph_prop_high = LightweightGraphProp::from_named(
            "hist_graph_prop_high",
            config.n_hist_features,
            config.history_gcn_depth,
            config.history_gcn_alpha,
            true,
            params,
            origin,
        )?;
        let hist_proj = FcvLinear::from_named(
            "hist_proj",
            config.n_hist_features,
            config.d_model,
            params,
            origin,
        )?;
        let dynamic_modulator_0 = FcvLinear::from_named(
            "dynamic_modulator.0",
            config.n_quality_features,
            config.d_model,
            params,
            origin,
        )?;
        let dynamic_modulator_2 = FcvLinear::from_named(
            "dynamic_modulator.2",
            config.d_model,
            hist_sq,
            params,
            origin,
        )?;

        let cv_revin = RevIN {
            num_features: config.n_future_cv_features,
            eps: 1e-5,
            subtract_last: false,
            affine_weight: Some(require_f32(
                params,
                "cv_revin.affine_weight",
                &[config.n_future_cv_features],
                origin,
            )?),
            affine_bias: Some(require_f32(
                params,
                "cv_revin.affine_bias",
                &[config.n_future_cv_features],
                origin,
            )?),
        };
        let cv_proj = FcvLinear::from_named(
            "cv_proj",
            config.n_future_cv_features,
            config.d_model,
            params,
            origin,
        )?;
        let cv_pe = require_f32(
            params,
            "cv_pe",
            &[1, config.pred_len, config.d_model],
            origin,
        )?;
        let cv_mixer = HybridSequenceMixer::from_named(
            "cv_mixer",
            config.d_model,
            config.d_state,
            config.d_conv,
            config.expand,
            options.cv_mixer_type,
            params,
            origin,
        )?;
        let target_history = TargetHistoryConditioner::from_named(
            options.target_history_encoder_type,
            config.c_out,
            config.d_model,
            params,
            origin,
        )?;

        let fusion = match fusion_kind {
            FusionKind::CrossAttn => FusionStage::CrossAttn(MultiheadAttention::from_named(
                "fusion_attn",
                config.d_model,
                config.n_heads,
                params,
                origin,
            )?),
            FusionKind::ConcatProj => FusionStage::ConcatProj {
                fc0: FcvLinear::from_named(
                    "fusion_concat_proj.0",
                    config.d_model * 2,
                    hidden,
                    params,
                    origin,
                )?,
                fc3: FcvLinear::from_named(
                    "fusion_concat_proj.3",
                    hidden,
                    config.d_model,
                    params,
                    origin,
                )?,
            },
        };
        let fusion_ln =
            FcvLayerNorm::from_named("fusion_ln", config.d_model, 1e-5, params, origin)?;

        let mut blocks = Vec::with_capacity(config.e_layers);
        for i in 0..config.e_layers {
            blocks.push(AttnResMambaMoEBlock::from_named(
                &format!("blocks.{i}"),
                &config,
                &options,
                params,
                origin,
            )?);
        }

        let head_0 = FcvLayerNorm::from_named("head.0", config.d_model, 1e-5, params, origin)?;
        let head_1 = FcvLinear::from_named("head.1", config.d_model, hidden, params, origin)?;
        let head_4 = FcvLinear::from_named("head.4", hidden, config.c_out, params, origin)?;

        let residual_shortcut = if config.residual_shortcut_enabled {
            let sc_in = config.shortcut_in_dim()?;
            let sc_h = config.eff_residual_shortcut_hidden();
            Some(ResidualShortcutHead::from_named(
                "residual_shortcut",
                sc_in,
                sc_h,
                config.c_out,
                params,
                origin,
            )?)
        } else {
            None
        };

        Ok(Self {
            config,
            options,
            hist_revin,
            hist_dwt,
            hist_idwt,
            hist_graph_prop_low,
            hist_graph_prop_high,
            hist_proj,
            dynamic_modulator_0,
            dynamic_modulator_2,
            cv_revin,
            cv_proj,
            cv_pe,
            cv_mixer,
            target_history,
            fusion,
            fusion_ln,
            blocks,
            head_0,
            head_1,
            head_4,
            residual_shortcut,
        })
    }

    pub fn init(
        config: FutureCVPaperAlignedConfig,
        spec: &FutureCvInitSpec,
        seed: u64,
    ) -> Result<Self, FutureCvWorldError> {
        let origin = FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID;
        let opts = config.resolve_and_validate(origin)?;
        let mut params = NamedTensors::new();
        Self::init_params_with_prefix(
            &config,
            &opts,
            FusionKind::CrossAttn,
            spec,
            seed,
            "",
            &mut params,
            origin,
        )?;
        Self::build_with_fusion(config, FusionKind::CrossAttn, &params, None, origin)
    }

    /// 确定性初始化后按 `residual_head_init` / `residual_shortcut_init` 策略清零输出末层（对齐上游原始构造）。
    pub fn init_with_residual_policy(
        config: FutureCVPaperAlignedConfig,
        spec: &FutureCvInitSpec,
        seed: u64,
    ) -> Result<Self, FutureCvWorldError> {
        let origin = FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID;
        let opts = config.resolve_and_validate(origin)?;
        let mut params = NamedTensors::new();
        Self::init_params_with_prefix(
            &config,
            &opts,
            FusionKind::CrossAttn,
            spec,
            seed,
            "",
            &mut params,
            origin,
        )?;
        Self::apply_residual_zero_policy(&config, &opts, "", &mut params, origin)?;
        Self::build_with_fusion(config, FusionKind::CrossAttn, &params, None, origin)
    }

    pub fn from_named_and_buffers(
        config: FutureCVPaperAlignedConfig,
        params: &NamedTensors,
        buffers: Option<&NamedTensors>,
    ) -> Result<Self, FutureCvWorldError> {
        check_loaded_params_finite(params, FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID)?;
        Self::build_with_fusion(
            config,
            FusionKind::CrossAttn,
            params,
            buffers,
            FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID,
        )
    }

    fn fusion_kind(&self) -> FusionKind {
        match self.fusion {
            FusionStage::CrossAttn(_) => FusionKind::CrossAttn,
            FusionStage::ConcatProj { .. } => FusionKind::ConcatProj,
        }
    }

    pub fn rebind_vars(&mut self, vars: &NamedTensors) -> Result<(), FutureCvWorldError> {
        let bufs = self.f32_buffers()?;
        let rebuilt = Self::build_with_fusion(
            self.config.clone(),
            self.fusion_kind(),
            vars,
            Some(&bufs),
            FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID,
        )?;
        *self = rebuilt;
        Ok(())
    }

    pub fn uses_mamba(&self) -> bool {
        self.options.safe_mode != SafeMode::StrictGru
            && (self.options.sequence_mixer_type == SequenceMixerType::Mamba
                || (self.config.enable_future_cv_branch
                    && self.options.cv_use_mixer
                    && self.options.cv_mixer_type == SequenceMixerType::Mamba))
    }

    pub fn is_responsive_config(&self) -> bool {
        let residual_active = match self.options.main_output_mode {
            MainOutputMode::Direct => true,
            MainOutputMode::Hybrid => {
                let blend = self.config.hybrid_direct_residual_blend;
                let eff_scale = (1.0 - blend) * self.config.main_residual_scale + blend;
                (self.config.main_residual_scale != 0.0 || blend > 0.0) && eff_scale != 0.0
            }
        };
        let main_head_active = self.config.enable_future_cv_branch
            && self
                .cv_revin
                .affine_weight
                .as_ref()
                .is_none_or(tensor_has_nonzero_f32)
            && tensor_has_nonzero_f32(&self.cv_proj.weight)
            && tensor_has_nonzero_f32(&self.head_4.weight);
        let shortcut_active = match &self.residual_shortcut {
            Some(sc) => {
                let cv_cols = self.config.n_future_cv_features.saturating_mul(2);
                let fc1_cv_nonzero = sc
                    .fc1
                    .weight
                    .narrow(1, 0, cv_cols)
                    .map(|w| tensor_has_nonzero_f32(&w))
                    .unwrap_or(false);
                let norm_cv_nonzero = sc
                    .norm
                    .weight
                    .narrow(0, 0, cv_cols)
                    .map(|w| tensor_has_nonzero_f32(&w))
                    .unwrap_or(false);
                self.config.eff_residual_shortcut_scale() != 0.0
                    && norm_cv_nonzero
                    && fc1_cv_nonzero
                    && tensor_has_nonzero_f32(&sc.fc2.weight)
            }
            None => false,
        };
        residual_active && (main_head_active || shortcut_active)
    }

    pub fn can_respond(&self) -> bool {
        self.is_responsive_config()
    }

    pub fn require_respond(&self) -> Result<&dyn Respond, FutureCvError> {
        if !self.can_respond() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::UnsupportedCapability,
                "Respond",
                FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID,
                "当前配置未证实对 future_cv 敏感，禁止声明 Respond",
            ));
        }
        Ok(self)
    }

    pub fn build_dynamic_adjacency(
        &self,
        quality_ctx: &Tensor,
        origin: &str,
    ) -> Result<Tensor, FutureCvWorldError> {
        let (batch, q_dim) = quality_ctx
            .dims2()
            .map_err(|e| tensor_err(origin, "quality_ctx", e))?;
        if batch == 0 || q_dim != self.config.n_quality_features {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "quality_ctx",
                origin,
                "quality_ctx 形状与配置不符",
            ));
        }
        let ctx = if self.config.enable_quality_ctx {
            quality_ctx.clone()
        } else {
            Tensor::zeros_like(quality_ctx)
                .map_err(|e| tensor_err(origin, "quality_ctx_zero", e))?
        };
        let h = self
            .dynamic_modulator_0
            .forward(&ctx, origin, "dynamic_modulator.0")?
            .gelu_erf()
            .map_err(|e| tensor_err(origin, "dynamic_modulator.gelu", e))?;
        let flat = self
            .dynamic_modulator_2
            .forward(&h, origin, "dynamic_modulator.2")?;
        flat.reshape((
            batch,
            self.config.n_hist_features,
            self.config.n_hist_features,
        ))
        .and_then(|t| t.tanh())
        .map_err(|e| tensor_err(origin, "dynamic_adj", e))
    }

    pub fn encode_history(
        &self,
        x_hist: &Tensor,
        adjacency: &Tensor,
        origin: &str,
    ) -> Result<Tensor, FutureCvWorldError> {
        let (_batch, seq_len, hist_c) = x_hist
            .dims3()
            .map_err(|e| tensor_err(origin, "x_hist", e))?;
        if seq_len == 0 || hist_c != self.config.n_hist_features {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "x_hist",
                origin,
                "x_hist 形状与配置不符",
            ));
        }
        let (h_norm, stats) = self
            .hist_revin
            .norm(x_hist)
            .map_err(|e| tensor_err(origin, "hist_revin.norm", e))?;
        if !self.config.enable_dwt_gp {
            let h = self
                .hist_revin
                .denorm(&h_norm, &stats)
                .map_err(|e| tensor_err(origin, "hist_revin.denorm", e))?;
            return self.hist_proj.forward(&h, origin, "hist_proj");
        }
        let h_t = h_norm
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "hist_permute", e))?;
        let (h_low, h_high) = self.hist_dwt.forward(&h_t, origin)?;
        let h_low =
            self.hist_graph_prop_low
                .forward(&h_low, adjacency, origin, "hist_graph_prop_low")?;
        let h_high = self.hist_graph_prop_high.forward(
            &h_high,
            adjacency,
            origin,
            "hist_graph_prop_high",
        )?;
        let h_recon = self
            .hist_idwt
            .forward(&h_low, &h_high, Some(seq_len), origin)?;
        let h = h_recon
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "hist_recon_permute", e))?;
        let h = self
            .hist_revin
            .denorm(&h, &stats)
            .map_err(|e| tensor_err(origin, "hist_revin.denorm", e))?;
        self.hist_proj.forward(&h, origin, "hist_proj")
    }

    pub fn encode_future_cv(
        &self,
        future_cv: &Tensor,
        origin: &str,
    ) -> Result<Tensor, FutureCvWorldError> {
        let (_batch, horizon, fcv_c) = future_cv
            .dims3()
            .map_err(|e| tensor_err(origin, "future_cv", e))?;
        if horizon == 0
            || horizon > self.config.pred_len
            || fcv_c != self.config.n_future_cv_features
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "future_cv",
                origin,
                "future_cv 形状与配置不符",
            ));
        }
        let (cv, _stats) = self
            .cv_revin
            .norm(future_cv)
            .map_err(|e| tensor_err(origin, "cv_revin.norm", e))?;
        let mut z_cv = self.cv_proj.forward(&cv, origin, "cv_proj")?;
        let pe = self
            .cv_pe
            .narrow(1, 0, horizon)
            .map_err(|e| tensor_err(origin, "cv_pe", e))?;
        z_cv = z_cv
            .broadcast_add(&pe)
            .map_err(|e| tensor_err(origin, "cv_pe_add", e))?;
        if self.options.cv_use_mixer {
            z_cv = self.cv_mixer.forward(&z_cv, origin, "cv_mixer")?;
        }
        Ok(z_cv)
    }

    pub fn fuse(
        &self,
        z_cv: &Tensor,
        z_hist: &Tensor,
        origin: &str,
    ) -> Result<Tensor, FutureCvWorldError> {
        let (batch, horizon, d_model) = z_cv.dims3().map_err(|e| tensor_err(origin, "z_cv", e))?;
        let fused_delta = match &self.fusion {
            FusionStage::CrossAttn(attn) => {
                attn.forward(z_cv, z_hist, z_hist, origin, "fusion_attn")?
            }
            FusionStage::ConcatProj { fc0, fc3 } => {
                let z_hist_pooled = z_hist
                    .mean_keepdim(1)
                    .and_then(|t| t.broadcast_as((batch, horizon, d_model)))
                    .and_then(|t| t.contiguous())
                    .map_err(|e| tensor_err(origin, "fusion_hist_pool", e))?;
                let concat = Tensor::cat(&[z_cv, &z_hist_pooled], 2)
                    .map_err(|e| tensor_err(origin, "fusion_concat", e))?;
                let h = fc0
                    .forward(&concat, origin, "fusion_concat_proj.0")?
                    .gelu_erf()
                    .map_err(|e| tensor_err(origin, "fusion_concat_proj.gelu", e))?;
                fc3.forward(&h, origin, "fusion_concat_proj.3")?
            }
        };
        let sum = z_cv
            .add(&fused_delta)
            .map_err(|e| tensor_err(origin, "fusion_add", e))?;
        self.fusion_ln.forward(&sum, origin, "fusion_ln")
    }

    fn compute_residual_shortcut(
        &self,
        x_hist: &Tensor,
        quality_ctx: &Tensor,
        future_cv: &Tensor,
        y_baseline: Option<&Tensor>,
        y_history: Option<&Tensor>,
        origin: &str,
    ) -> Result<Option<Tensor>, FutureCvWorldError> {
        let Some(sc) = &self.residual_shortcut else {
            return Ok(None);
        };
        let (batch, seq_len, hist_c) = x_hist
            .dims3()
            .map_err(|e| tensor_err(origin, "x_hist", e))?;
        if seq_len == 0 || hist_c < self.config.n_future_cv_features {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "x_hist",
                origin,
                "residual_shortcut 要求 seq_len > 0 且 n_hist_features >= n_future_cv_features",
            ));
        }
        let horizon = future_cv
            .dim(1)
            .map_err(|e| tensor_err(origin, "future_cv", e))?;
        if horizon == 0 {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "future_cv",
                origin,
                "residual_shortcut 要求预测步长 horizon > 0",
            ));
        }
        let dev = future_cv.device();

        let baseline = match y_baseline {
            Some(yb) if yb.dims() == [batch, horizon, self.config.c_out] => yb.clone(),
            _ => Tensor::zeros((batch, horizon, self.config.c_out), DType::F32, dev)
                .map_err(|e| tensor_err(origin, "shortcut_baseline", e))?,
        };
        let last_cv = x_hist
            .narrow(1, seq_len - 1, 1)
            .and_then(|t| t.narrow(2, 0, self.config.n_future_cv_features))
            .and_then(|t| t.broadcast_as((batch, horizon, self.config.n_future_cv_features)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "shortcut_last_cv", e))?;
        let cv_delta = future_cv
            .sub(&last_cv)
            .map_err(|e| tensor_err(origin, "shortcut_cv_delta", e))?;
        let quality_context = quality_ctx
            .unsqueeze(1)
            .and_then(|t| t.broadcast_as((batch, horizon, self.config.n_quality_features)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "shortcut_q_ctx", e))?;
        let target_trend = match y_history {
            Some(yh)
                if yh.rank() == 3
                    && yh.dims()[0] == batch
                    && yh.dims()[1] > 0
                    && yh.dims()[2] == self.config.c_out =>
            {
                let t_len = yh.dims()[1];
                let tail = yh
                    .narrow(1, t_len - 1, 1)
                    .and_then(|t| t.squeeze(1))
                    .map_err(|e| tensor_err(origin, "shortcut_yh_tail", e))?;
                let head = yh
                    .narrow(1, 0, 1)
                    .and_then(|t| t.squeeze(1))
                    .map_err(|e| tensor_err(origin, "shortcut_yh_head", e))?;
                tail.sub(&head)
                    .map_err(|e| tensor_err(origin, "shortcut_yh_diff", e))?
            }
            _ => Tensor::zeros((batch, self.config.c_out), DType::F32, dev)
                .map_err(|e| tensor_err(origin, "shortcut_trend_zero", e))?,
        };
        let target_trend = target_trend
            .unsqueeze(1)
            .and_then(|t| t.broadcast_as((batch, horizon, self.config.c_out)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "shortcut_trend_exp", e))?;

        let mut h_vals = Vec::with_capacity(horizon);
        if horizon == 1 {
            h_vals.push(1.0_f32);
        } else {
            let start = 1.0_f64 / (horizon as f64);
            let denom = (horizon - 1) as f64;
            for i in 0..horizon {
                let v = if i + 1 == horizon {
                    1.0_f32
                } else {
                    (start + (1.0_f64 - start) * (i as f64) / denom) as f32
                };
                h_vals.push(v);
            }
        }
        let horizon_index = Tensor::from_vec(h_vals, (1, horizon, 1), dev)
            .and_then(|t| t.broadcast_as((batch, horizon, 1)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "shortcut_horizon_idx", e))?;

        let sc_in = Tensor::cat(
            &[
                future_cv,
                &cv_delta,
                &quality_context,
                &baseline,
                &target_trend,
                &horizon_index,
            ],
            2,
        )
        .map_err(|e| tensor_err(origin, "shortcut_cat", e))?;
        let raw = sc.forward(&sc_in, origin, "residual_shortcut")?;
        let scaled = raw
            .affine(self.config.eff_residual_shortcut_scale(), 0.0)
            .map_err(|e| tensor_err(origin, "shortcut_scale", e))?;
        Ok(Some(scaled))
    }

    fn apply_main_residual_baseline(
        &self,
        future_delta: &Tensor,
        y_baseline: Option<&Tensor>,
        origin: &str,
    ) -> Result<(Tensor, Tensor), FutureCvWorldError> {
        let Some(yb) = y_baseline else {
            return Ok((future_delta.clone(), future_delta.clone()));
        };
        if yb.dims() != future_delta.dims() {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "y_baseline",
                origin,
                "baseline_shape_mismatch",
            ));
        }
        let direct_output = yb
            .add(future_delta)
            .map_err(|e| tensor_err(origin, "direct_output", e))?;
        if self.options.main_output_mode == MainOutputMode::Direct {
            return Ok((direct_output.clone(), direct_output));
        }
        let residual_output = yb
            .add(
                &future_delta
                    .affine(self.config.main_residual_scale, 0.0)
                    .map_err(|e| tensor_err(origin, "residual_scale", e))?,
            )
            .map_err(|e| tensor_err(origin, "residual_output", e))?;
        let blend = self.config.hybrid_direct_residual_blend;
        if blend <= 0.0 {
            return Ok((residual_output, direct_output));
        }
        let y_main = residual_output
            .affine(1.0 - blend, 0.0)
            .and_then(|a| direct_output.affine(blend, 0.0).and_then(|b| a.add(&b)))
            .map_err(|e| tensor_err(origin, "hybrid_blend", e))?;
        Ok((y_main, direct_output))
    }

    fn forward_with_origin(
        &self,
        x_hist: &Tensor,
        quality_ctx: &Tensor,
        future_cv: &Tensor,
        y_baseline: Option<&Tensor>,
        y_history: Option<&Tensor>,
        origin: &str,
    ) -> Result<PaperAlignedOutput, FutureCvWorldError> {
        check_finite_f32(x_hist, origin, "x_hist")?;
        check_finite_f32(quality_ctx, origin, "quality_ctx")?;
        check_finite_f32(future_cv, origin, "future_cv")?;
        if let Some(yb) = y_baseline {
            check_finite_f32(yb, origin, "y_baseline")?;
        }
        if let Some(yh) = y_history {
            check_finite_f32(yh, origin, "y_history")?;
        }

        let (bx, seq_len, hc) = x_hist
            .dims3()
            .map_err(|e| tensor_err(origin, "x_hist", e))?;
        let (bq, qc) = quality_ctx
            .dims2()
            .map_err(|e| tensor_err(origin, "quality_ctx", e))?;
        let (bf, horizon, fc) = future_cv
            .dims3()
            .map_err(|e| tensor_err(origin, "future_cv", e))?;
        if bx == 0 || bx != bq || bx != bf {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "batch",
                origin,
                "输入批次大小为空或不一致",
            ));
        }
        if seq_len == 0 || hc != self.config.n_hist_features {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "x_hist",
                origin,
                "x_hist 形状与配置不符",
            ));
        }
        if qc != self.config.n_quality_features {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "quality_ctx",
                origin,
                "quality_ctx 形状与配置不符",
            ));
        }
        if horizon == 0 || horizon > self.config.pred_len || fc != self.config.n_future_cv_features
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "future_cv",
                origin,
                "future_cv 形状与配置不符",
            ));
        }

        let adjacency = self.build_dynamic_adjacency(quality_ctx, origin)?;
        let z_hist = self.encode_history(x_hist, &adjacency, origin)?;

        let mut z = if self.config.enable_future_cv_branch {
            let mut z_cv = self.encode_future_cv(future_cv, origin)?;
            if let Some(th) = &self.target_history {
                z_cv = th.apply(&z_cv, y_history, self.config.c_out, origin)?;
            }
            self.fuse(&z_cv, &z_hist, origin)?
        } else {
            z_hist
                .narrow(1, seq_len - 1, 1)
                .and_then(|t| t.broadcast_as((bx, horizon, self.config.d_model)))
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(origin, "no_cv_seed", e))?
        };

        let mut summaries = Vec::with_capacity(self.blocks.len());
        let mut balance_losses = Vec::new();
        for block in &self.blocks {
            let (next_z, summary, bal) = block.forward(&z, &z_hist, &summaries, origin)?;
            z = next_z;
            summaries.push(summary);
            if let Some(b) = bal {
                balance_losses.push(b);
            }
        }

        let head_h = self.head_0.forward(&z, origin, "head.0")?;
        let head_h = self
            .head_1
            .forward(&head_h, origin, "head.1")?
            .gelu_erf()
            .map_err(|e| tensor_err(origin, "head.gelu", e))?;
        let mut future_delta = self.head_4.forward(&head_h, origin, "head.4")?;

        let shortcut_delta = self.compute_residual_shortcut(
            x_hist,
            quality_ctx,
            future_cv,
            y_baseline,
            y_history,
            origin,
        )?;
        if let Some(sc) = &shortcut_delta {
            future_delta = future_delta
                .add(sc)
                .map_err(|e| tensor_err(origin, "shortcut_add", e))?;
        }

        let (y_main, main_direct_output) =
            self.apply_main_residual_baseline(&future_delta, y_baseline, origin)?;
        let y_fcao = fcao_alias_from_main(&y_main, origin)?;

        let moe_balance_loss = if balance_losses.is_empty() {
            None
        } else {
            Some(
                Tensor::stack(&balance_losses, 0)
                    .and_then(|t| t.mean_all())
                    .map_err(|e| tensor_err(origin, "moe_balance_loss", e))?,
            )
        };

        Ok(PaperAlignedOutput {
            y_main,
            y_fcao,
            main_delta_output: future_delta,
            main_direct_output,
            world_model_shortcut_delta_output: shortcut_delta,
            moe_balance_loss,
        })
    }

    pub fn forward(
        &self,
        x_hist: &Tensor,
        quality_ctx: &Tensor,
        future_cv: &Tensor,
        y_baseline: Option<&Tensor>,
        y_history: Option<&Tensor>,
    ) -> Result<PaperAlignedOutput, FutureCvWorldError> {
        self.forward_with_origin(
            x_hist,
            quality_ctx,
            future_cv,
            y_baseline,
            y_history,
            FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID,
        )
    }

    fn collect_named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        if let Some(w) = &self.hist_revin.affine_weight {
            out.insert("hist_revin.affine_weight".to_owned(), w.clone());
        }
        if let Some(b) = &self.hist_revin.affine_bias {
            out.insert("hist_revin.affine_bias".to_owned(), b.clone());
        }
        self.hist_graph_prop_low
            .insert_params("hist_graph_prop_low", &mut out);
        self.hist_graph_prop_high
            .insert_params("hist_graph_prop_high", &mut out);
        self.hist_proj.insert_params("hist_proj", &mut out);
        self.dynamic_modulator_0
            .insert_params("dynamic_modulator.0", &mut out);
        self.dynamic_modulator_2
            .insert_params("dynamic_modulator.2", &mut out);
        if let Some(w) = &self.cv_revin.affine_weight {
            out.insert("cv_revin.affine_weight".to_owned(), w.clone());
        }
        if let Some(b) = &self.cv_revin.affine_bias {
            out.insert("cv_revin.affine_bias".to_owned(), b.clone());
        }
        self.cv_proj.insert_params("cv_proj", &mut out);
        out.insert("cv_pe".to_owned(), self.cv_pe.clone());
        self.cv_mixer.insert_params("cv_mixer", &mut out);
        if let Some(th) = &self.target_history {
            th.insert_params(&mut out);
        }
        match &self.fusion {
            FusionStage::CrossAttn(attn) => attn.insert_params("fusion_attn", &mut out),
            FusionStage::ConcatProj { fc0, fc3 } => {
                fc0.insert_params("fusion_concat_proj.0", &mut out);
                fc3.insert_params("fusion_concat_proj.3", &mut out);
            }
        }
        self.fusion_ln.insert_params("fusion_ln", &mut out);
        for (i, blk) in self.blocks.iter().enumerate() {
            blk.insert_params(&format!("blocks.{i}"), &mut out);
        }
        self.head_0.insert_params("head.0", &mut out);
        self.head_1.insert_params("head.1", &mut out);
        self.head_4.insert_params("head.4", &mut out);
        if let Some(sc) = &self.residual_shortcut {
            sc.insert_params("residual_shortcut", &mut out);
        }
        out
    }

    fn collect_f32_buffers(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        out.insert("hist_dwt.lo_d".to_owned(), self.hist_dwt.lo_d.clone());
        out.insert("hist_dwt.hi_d".to_owned(), self.hist_dwt.hi_d.clone());
        out.insert("hist_idwt.lo_r".to_owned(), self.hist_idwt.lo_r.clone());
        out.insert("hist_idwt.hi_r".to_owned(), self.hist_idwt.hi_r.clone());
        out
    }
}

impl FutureCvWorldModel for FutureCVPaperAlignedWorldModel {
    fn id(&self) -> &'static str {
        FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID
    }

    fn task(&self) -> &str {
        self.config.task_name.as_str()
    }

    fn named_parameters(&self) -> NamedTensors {
        self.collect_named_parameters()
    }

    fn f32_buffers(&self) -> Result<NamedTensors, FutureCvWorldError> {
        Ok(self.collect_f32_buffers())
    }

    fn config_json(&self) -> Result<Value, FutureCvWorldError> {
        serde_json::to_value(&self.config).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "config",
                FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID,
                "FutureCVPaperAlignedConfig 序列化失败",
            )
        })
    }
}

impl Respond for FutureCVPaperAlignedWorldModel {
    fn respond_forward(
        &self,
        inputs: &FutureCvInputs<'_>,
    ) -> Result<FutureCvOutput, FutureCvError> {
        if !self.is_responsive_config() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::UnsupportedCapability,
                "Respond",
                FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID,
                "当前配置未证实对 future_cv 敏感，禁止调用 Respond",
            ));
        }
        let out = self.forward(
            inputs.x_hist,
            inputs.quality_ctx,
            inputs.future_cv,
            inputs.y_baseline,
            inputs.y_history,
        )?;
        Ok(FutureCvOutput::Joint {
            y_main: out.y_main,
            y_quality: out.y_fcao,
            aux: None,
        })
    }
}

// ---------------------------------------------------------------------------
// 子类 1：FutureCVPaperAlignedWorldModelConcatFusion
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct FutureCVPaperAlignedWorldModelConcatFusion {
    pub inner: FutureCVPaperAlignedWorldModel,
}

impl FutureCVPaperAlignedWorldModelConcatFusion {
    pub fn expected_param_keys(
        cfg: &FutureCVPaperAlignedConfig,
    ) -> Result<BTreeSet<String>, FutureCvWorldError> {
        let opts = cfg.resolve_and_validate(FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID)?;
        Ok(FutureCVPaperAlignedWorldModel::expected_param_keys_with(
            cfg,
            &opts,
            FusionKind::ConcatProj,
            "",
        ))
    }

    pub fn expected_buffer_keys() -> BTreeSet<String> {
        FutureCVPaperAlignedWorldModel::expected_buffer_keys()
    }

    pub fn init(
        config: FutureCVPaperAlignedConfig,
        spec: &FutureCvInitSpec,
        seed: u64,
    ) -> Result<Self, FutureCvWorldError> {
        let origin = FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID;
        let opts = config.resolve_and_validate(origin)?;
        let mut params = NamedTensors::new();
        FutureCVPaperAlignedWorldModel::init_params_with_prefix(
            &config,
            &opts,
            FusionKind::ConcatProj,
            spec,
            seed,
            "",
            &mut params,
            origin,
        )?;
        let inner = FutureCVPaperAlignedWorldModel::build_with_fusion(
            config,
            FusionKind::ConcatProj,
            &params,
            None,
            origin,
        )?;
        Ok(Self { inner })
    }

    pub fn from_named_and_buffers(
        config: FutureCVPaperAlignedConfig,
        params: &NamedTensors,
        buffers: Option<&NamedTensors>,
    ) -> Result<Self, FutureCvWorldError> {
        check_loaded_params_finite(params, FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID)?;
        let inner = FutureCVPaperAlignedWorldModel::build_with_fusion(
            config,
            FusionKind::ConcatProj,
            params,
            buffers,
            FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID,
        )?;
        Ok(Self { inner })
    }

    pub fn rebind_vars(&mut self, vars: &NamedTensors) -> Result<(), FutureCvWorldError> {
        let bufs = self.f32_buffers()?;
        self.inner = FutureCVPaperAlignedWorldModel::build_with_fusion(
            self.inner.config.clone(),
            FusionKind::ConcatProj,
            vars,
            Some(&bufs),
            FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID,
        )?;
        Ok(())
    }

    pub fn has_fusion_attn(&self) -> bool {
        matches!(self.inner.fusion, FusionStage::CrossAttn(_))
    }

    pub fn has_fusion_concat_proj(&self) -> bool {
        matches!(self.inner.fusion, FusionStage::ConcatProj { .. })
    }

    pub fn can_respond(&self) -> bool {
        self.inner.is_responsive_config()
    }

    pub fn require_respond(&self) -> Result<&dyn Respond, FutureCvError> {
        if !self.can_respond() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::UnsupportedCapability,
                "Respond",
                FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID,
                "当前配置未证实对 future_cv 敏感，禁止声明 Respond",
            ));
        }
        Ok(self)
    }

    pub fn forward(
        &self,
        x_hist: &Tensor,
        quality_ctx: &Tensor,
        future_cv: &Tensor,
        y_baseline: Option<&Tensor>,
        y_history: Option<&Tensor>,
    ) -> Result<PaperAlignedOutput, FutureCvWorldError> {
        self.inner.forward_with_origin(
            x_hist,
            quality_ctx,
            future_cv,
            y_baseline,
            y_history,
            FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID,
        )
    }
}

impl FutureCvWorldModel for FutureCVPaperAlignedWorldModelConcatFusion {
    fn id(&self) -> &'static str {
        FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID
    }

    fn task(&self) -> &str {
        self.inner.config.task_name.as_str()
    }

    fn named_parameters(&self) -> NamedTensors {
        self.inner.collect_named_parameters()
    }

    fn f32_buffers(&self) -> Result<NamedTensors, FutureCvWorldError> {
        Ok(self.inner.collect_f32_buffers())
    }

    fn config_json(&self) -> Result<Value, FutureCvWorldError> {
        serde_json::to_value(&self.inner.config).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "config",
                FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID,
                "FutureCVPaperAlignedConfig 序列化失败",
            )
        })
    }
}

impl Respond for FutureCVPaperAlignedWorldModelConcatFusion {
    fn respond_forward(
        &self,
        inputs: &FutureCvInputs<'_>,
    ) -> Result<FutureCvOutput, FutureCvError> {
        if !self.can_respond() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::UnsupportedCapability,
                "Respond",
                FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID,
                "当前配置未证实对 future_cv 敏感，禁止调用 Respond",
            ));
        }
        let out = self.forward(
            inputs.x_hist,
            inputs.quality_ctx,
            inputs.future_cv,
            inputs.y_baseline,
            inputs.y_history,
        )?;
        Ok(FutureCvOutput::Joint {
            y_main: out.y_main,
            y_quality: out.y_fcao,
            aux: None,
        })
    }
}

// ---------------------------------------------------------------------------
// 子类 2：FutureCVPaperAlignedWorldModelOracleZeroed（负对照，严禁实现 Respond）
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct FutureCVPaperAlignedWorldModelOracleZeroed {
    pub inner: FutureCVPaperAlignedWorldModel,
}

impl FutureCVPaperAlignedWorldModelOracleZeroed {
    pub fn expected_param_keys(
        cfg: &FutureCVPaperAlignedConfig,
    ) -> Result<BTreeSet<String>, FutureCvWorldError> {
        let opts = cfg.resolve_and_validate(FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID)?;
        Ok(FutureCVPaperAlignedWorldModel::expected_param_keys_with(
            cfg,
            &opts,
            FusionKind::CrossAttn,
            "",
        ))
    }

    pub fn expected_buffer_keys() -> BTreeSet<String> {
        FutureCVPaperAlignedWorldModel::expected_buffer_keys()
    }

    pub fn init(
        config: FutureCVPaperAlignedConfig,
        spec: &FutureCvInitSpec,
        seed: u64,
    ) -> Result<Self, FutureCvWorldError> {
        let origin = FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID;
        let opts = config.resolve_and_validate(origin)?;
        let mut params = NamedTensors::new();
        FutureCVPaperAlignedWorldModel::init_params_with_prefix(
            &config,
            &opts,
            FusionKind::CrossAttn,
            spec,
            seed,
            "",
            &mut params,
            origin,
        )?;
        let inner = FutureCVPaperAlignedWorldModel::build_with_fusion(
            config,
            FusionKind::CrossAttn,
            &params,
            None,
            origin,
        )?;
        Ok(Self { inner })
    }

    pub fn from_named_and_buffers(
        config: FutureCVPaperAlignedConfig,
        params: &NamedTensors,
        buffers: Option<&NamedTensors>,
    ) -> Result<Self, FutureCvWorldError> {
        check_loaded_params_finite(params, FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID)?;
        let inner = FutureCVPaperAlignedWorldModel::build_with_fusion(
            config,
            FusionKind::CrossAttn,
            params,
            buffers,
            FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID,
        )?;
        Ok(Self { inner })
    }

    pub fn rebind_vars(&mut self, vars: &NamedTensors) -> Result<(), FutureCvWorldError> {
        let bufs = self.f32_buffers()?;
        self.inner = FutureCVPaperAlignedWorldModel::build_with_fusion(
            self.inner.config.clone(),
            FusionKind::CrossAttn,
            vars,
            Some(&bufs),
            FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID,
        )?;
        Ok(())
    }

    /// 负对照模型永不开放 `Respond` 能力。
    pub fn can_respond(&self) -> bool {
        false
    }

    /// 负对照模型调用 `require_respond` 必须恒返回 `UnsupportedCapability`。
    pub fn require_respond(&self) -> Result<(), FutureCvError> {
        Err(FutureCvError::new(
            FutureCvErrorKind::UnsupportedCapability,
            "Respond",
            FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID,
            "OracleZeroed 负对照模型屏蔽 future_cv 通道，禁止声明 Respond",
        ))
    }

    /// 将 `future_cv` 替换为历史末步 `x_hist[:, -1:, :n_cv]` 重复 `pred_len`，不将 `future_cv` 接入计算图。
    pub fn forward(
        &self,
        x_hist: &Tensor,
        quality_ctx: &Tensor,
        future_cv: &Tensor,
        y_baseline: Option<&Tensor>,
        y_history: Option<&Tensor>,
    ) -> Result<PaperAlignedOutput, FutureCvWorldError> {
        let origin = FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID;
        check_finite_f32(x_hist, origin, "x_hist")?;
        check_finite_f32(future_cv, origin, "future_cv")?;
        let (bx, seq_len, hist_c) = x_hist
            .dims3()
            .map_err(|e| tensor_err(origin, "x_hist", e))?;
        let (bf, horizon, fcv_c) = future_cv
            .dims3()
            .map_err(|e| tensor_err(origin, "future_cv", e))?;
        if bx == 0
            || bx != bf
            || seq_len == 0
            || horizon == 0
            || horizon > self.inner.config.pred_len
            || fcv_c != self.inner.config.n_future_cv_features
            || hist_c < self.inner.config.n_future_cv_features
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "future_cv",
                origin,
                "OracleZeroed 输入形状非法",
            ));
        }
        let last_cv = x_hist
            .narrow(1, seq_len - 1, 1)
            .and_then(|t| t.narrow(2, 0, self.inner.config.n_future_cv_features))
            .and_then(|t| t.broadcast_as((bx, horizon, self.inner.config.n_future_cv_features)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "last_cv", e))?;
        self.inner
            .forward_with_origin(x_hist, quality_ctx, &last_cv, y_baseline, y_history, origin)
    }
}

impl FutureCvWorldModel for FutureCVPaperAlignedWorldModelOracleZeroed {
    fn id(&self) -> &'static str {
        FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID
    }

    fn task(&self) -> &str {
        self.inner.config.task_name.as_str()
    }

    fn named_parameters(&self) -> NamedTensors {
        self.inner.collect_named_parameters()
    }

    fn f32_buffers(&self) -> Result<NamedTensors, FutureCvWorldError> {
        Ok(self.inner.collect_f32_buffers())
    }

    fn config_json(&self) -> Result<Value, FutureCvWorldError> {
        serde_json::to_value(&self.inner.config).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "config",
                FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID,
                "FutureCVPaperAlignedConfig 序列化失败",
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Tensor};
    use serde_json::json;

    use crate::future_cv::FutureCvErrorKind;
    use crate::future_cv_world::mamba_cross_attn::FutureCVMambaCrossAttnOnlyConfig;
    use crate::future_cv_world::{
        FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID, FutureCvInitSpec, FutureCvWorldErrorKind,
        FutureCvWorldModel,
    };

    use super::{
        FutureCVPaperAlignedConfig, FutureCVPaperAlignedWorldModel, PaDwt1d, PaIdwt1d,
        build_dwt_toeplitz, build_idwt_toeplitz,
    };

    fn sample_cfg() -> FutureCVPaperAlignedConfig {
        FutureCVPaperAlignedConfig::from_json_checked(
            &json!({
                "n_hist_features": 5,
                "n_future_cv_features": 2,
                "n_quality_features": 3,
                "pred_len": 4,
                "c_out": 3,
                "d_model": 8,
                "n_heads": 2,
                "e_layers": 1,
                "d_state": 4,
                "d_conv": 2,
                "expand": 2,
                "num_experts": 2,
                "moe_top_k": 1,
                "dropout": 0.0,
                "history_wavelet": "db4"
            }),
            FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID,
        )
        .unwrap()
    }

    #[test]
    fn rejects_unsupported_task_name_for_paper_aligned_and_mamba_cross_attn() {
        for bad_task in ["classification", "imputation", "anomaly_detection", ""] {
            let mut cfg = sample_cfg();
            cfg.task_name = bad_task.to_owned();
            let err = cfg
                .resolve_and_validate(FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID)
                .unwrap_err();
            assert_eq!(err.kind, FutureCvWorldErrorKind::UnsupportedTask);

            let mc_err = FutureCVMambaCrossAttnOnlyConfig::from_json_checked(&json!({
                "n_hist_features": 5,
                "n_future_cv_features": 2,
                "n_quality_features": 3,
                "pred_len": 4,
                "c_out": 3,
                "d_model": 8,
                "n_heads": 2,
                "e_layers": 1,
                "d_state": 4,
                "d_conv": 2,
                "expand": 2,
                "num_experts": 2,
                "moe_top_k": 1,
                "dropout": 0.0,
                "task_name": bad_task
            }))
            .unwrap_err();
            assert_eq!(mc_err.kind, FutureCvWorldErrorKind::UnsupportedTask);
        }
    }

    #[test]
    fn forward_rejects_bad_horizon_and_fc_even_when_future_cv_branch_disabled() {
        let spec = FutureCvInitSpec::default();
        let mut cfg = sample_cfg();
        cfg.enable_future_cv_branch = false;
        cfg.residual_shortcut_enabled = true;
        let m = FutureCVPaperAlignedWorldModel::init(cfg, &spec, 401).unwrap();

        let xh = Tensor::ones((1, 12, 5), DType::F32, &Device::Cpu).unwrap();
        let qc = Tensor::ones((1, 3), DType::F32, &Device::Cpu).unwrap();

        let fcv_zero_h = Tensor::zeros((1, 0, 2), DType::F32, &Device::Cpu).unwrap();
        assert_eq!(
            m.forward(&xh, &qc, &fcv_zero_h, None, None)
                .unwrap_err()
                .kind,
            FutureCvWorldErrorKind::InvalidInput
        );

        let fcv_over_h = Tensor::ones((1, 5, 2), DType::F32, &Device::Cpu).unwrap();
        assert_eq!(
            m.forward(&xh, &qc, &fcv_over_h, None, None)
                .unwrap_err()
                .kind,
            FutureCvWorldErrorKind::InvalidInput
        );

        let fcv_bad_fc = Tensor::ones((1, 4, 3), DType::F32, &Device::Cpu).unwrap();
        assert_eq!(
            m.forward(&xh, &qc, &fcv_bad_fc, None, None)
                .unwrap_err()
                .kind,
            FutureCvWorldErrorKind::InvalidInput
        );
    }

    #[test]
    fn wavelet_from_buffers_and_toeplitz_guards_reject_corrupt_or_mismatched_inputs() {
        let dwt_ok = PaDwt1d::from_wavelet("db4", "test").unwrap();
        let idwt_ok = PaIdwt1d::from_wavelet("db4", "test").unwrap();
        let zeros = Tensor::zeros(8, DType::F32, &Device::Cpu).unwrap();
        let nan_buf = Tensor::from_vec(vec![f32::NAN; 8], 8, &Device::Cpu).unwrap();
        let wrong_wavelet = PaDwt1d::from_wavelet("sym4", "test").unwrap();

        assert_eq!(
            PaDwt1d::from_buffers(zeros.clone(), dwt_ok.hi_d.clone(), "db4", "test")
                .unwrap_err()
                .kind,
            FutureCvWorldErrorKind::IncompatibleCheckpoint
        );
        assert_eq!(
            PaDwt1d::from_buffers(nan_buf.clone(), dwt_ok.hi_d.clone(), "db4", "test")
                .unwrap_err()
                .kind,
            FutureCvWorldErrorKind::IncompatibleCheckpoint
        );
        assert_eq!(
            PaDwt1d::from_buffers(wrong_wavelet.lo_d, wrong_wavelet.hi_d, "db4", "test")
                .unwrap_err()
                .kind,
            FutureCvWorldErrorKind::IncompatibleCheckpoint
        );
        assert_eq!(
            PaIdwt1d::from_buffers(zeros, idwt_ok.hi_r.clone(), "db4", "test")
                .unwrap_err()
                .kind,
            FutureCvWorldErrorKind::IncompatibleCheckpoint
        );
        assert_eq!(
            PaIdwt1d::from_buffers(nan_buf, idwt_ok.hi_r.clone(), "db4", "test")
                .unwrap_err()
                .kind,
            FutureCvWorldErrorKind::IncompatibleCheckpoint
        );

        let mut bad_idwt = idwt_ok;
        bad_idwt.hi_r = Tensor::ones(4, DType::F32, &Device::Cpu).unwrap();
        let x = Tensor::ones((1, 2, 4), DType::F32, &Device::Cpu).unwrap();
        assert_eq!(
            bad_idwt.forward(&x, &x, None, "test").unwrap_err().kind,
            FutureCvWorldErrorKind::InvalidInput
        );
        assert_eq!(
            build_dwt_toeplitz(&[], 8, 4, &Device::Cpu, "test")
                .unwrap_err()
                .kind,
            FutureCvWorldErrorKind::InvalidInput
        );
        assert_eq!(
            build_idwt_toeplitz(&[1.0, 2.0, 3.0, 4.0], 4, 2, &Device::Cpu, "test")
                .unwrap_err()
                .kind,
            FutureCvWorldErrorKind::InvalidInput
        );
    }

    #[test]
    fn zero_output_head_without_active_shortcut_rejects_respond() {
        let spec = FutureCvInitSpec::default();
        let mut cfg_zero_no_sc = sample_cfg();
        cfg_zero_no_sc.residual_head_init = "zero".to_owned();
        cfg_zero_no_sc.residual_shortcut_enabled = false;
        let m_zero =
            FutureCVPaperAlignedWorldModel::init_with_residual_policy(cfg_zero_no_sc, &spec, 401)
                .unwrap();
        assert!(!m_zero.can_respond());
        assert_eq!(
            m_zero.require_respond().err().unwrap().kind,
            FutureCvErrorKind::UnsupportedCapability
        );

        // residual_head_init="zero" + shortcut match_residual_head -> 均全零，拒绝 Respond
        let mut cfg_zero_match = sample_cfg();
        cfg_zero_match.residual_head_init = "zero".to_owned();
        cfg_zero_match.residual_shortcut_enabled = true;
        cfg_zero_match.residual_shortcut_init = "match_residual_head".to_owned();
        let m_zm =
            FutureCVPaperAlignedWorldModel::init_with_residual_policy(cfg_zero_match, &spec, 401)
                .unwrap();
        assert!(!m_zm.can_respond());
        assert!(m_zm.require_respond().is_err());

        // residual_head_init="zero" + shortcut default -> shortcut 非零，允许 Respond
        let mut cfg_zero_default = sample_cfg();
        cfg_zero_default.residual_head_init = "zero".to_owned();
        cfg_zero_default.residual_shortcut_enabled = true;
        cfg_zero_default.residual_shortcut_init = "default".to_owned();
        let m_zd =
            FutureCVPaperAlignedWorldModel::init_with_residual_policy(cfg_zero_default, &spec, 401)
                .unwrap();
        assert!(m_zd.can_respond());
        assert!(m_zd.require_respond().is_ok());

        // 若把 shortcut 对 future_cv 的输入权重清零，亦应拒绝 Respond
        let mut params = m_zd.named_parameters();
        let sc_fc1_shape = params["residual_shortcut.1.weight"].dims().to_vec();
        let (rows, cols) = (sc_fc1_shape[0], sc_fc1_shape[1]);
        let mut flat = params["residual_shortcut.1.weight"]
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let cv_cols = m_zd.config.n_future_cv_features * 2;
        for r in 0..rows {
            for c in 0..cv_cols {
                flat[r * cols + c] = 0.0;
            }
        }
        params.insert(
            "residual_shortcut.1.weight".to_owned(),
            Tensor::from_vec(flat, (rows, cols), &Device::Cpu).unwrap(),
        );
        let m_sc_zero_cv = FutureCVPaperAlignedWorldModel::from_named_and_buffers(
            m_zd.config.clone(),
            &params,
            None,
        )
        .unwrap();
        assert!(!m_sc_zero_cv.can_respond());
        assert!(m_sc_zero_cv.require_respond().is_err());
    }
}
