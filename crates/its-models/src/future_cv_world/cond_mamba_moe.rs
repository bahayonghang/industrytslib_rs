//! `FutureCVCondMambaMoEWorld` 纯 Rust CPU `f32` 实现（#26，4.0.1-cpu-9，方案 A）。
//!
//! 严格对齐上游 `FutureCVCondMambaMoEWorld.py`：
//! - 历史特征投影 + 质量上下文 FiLM 调制；
//! - 候选 `future_cv` 投影 + 可学习位置嵌入 + 可选目标历史编码门控（`none`/`mean`/`gru`）
//!   + 可选候选时序混合器（`identity`/`ffn`/`gru`/`mamba`）+ 质量上下文门控；
//! - 多层 `AttnResidualBlock`（交叉注意力 + Block AttnRes 历史摘要加权残差 + `HybridSequenceMixer`
//!   + 稀疏 Top-K `LightweightMoEBlock` + FFN）；
//! - 主预测头（支持 `residual`/`direct`/`hybrid` 基线叠加）、分块池化质量头（`quality_horizon_steps`）
//!   以及可选 `OODHead`（流式 Welford 统计缓冲）与 `NLLHead`（高斯负对数似然与超界概率）。

use std::collections::{BTreeMap, BTreeSet};

use candle_core::{DType, Device, Tensor};
use its_nn::tensor_ops::softmax_last_dim_f32;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::future_cv::{
    FutureCvAux, FutureCvError, FutureCvErrorKind, FutureCvInputs, FutureCvOutput, Respond,
};
use crate::future_cv_world::shared::{
    FcvGru, FcvLayerNorm, FcvLinear, HybridSequenceMixer, LightweightMoEBlock, MultiheadAttention,
    SequenceMixerType, default_mamba_block_cfg,
};
use crate::future_cv_world::{
    FUTURE_CV_COND_MAMBA_MOE_WORLD_ID, FutureCvInitSpec, FutureCvWorldError,
    FutureCvWorldErrorKind, FutureCvWorldModel, NamedTensors, check_dropout_zero, check_exact_keys,
    check_finite_f32, require_f32, tensor_err,
};
use crate::graph_lf_world::lfcond_shared::{
    NLLHead, OODHead, decode_glw_safetensors, encode_glw_safetensors,
};

const ORIGIN: &str = FUTURE_CV_COND_MAMBA_MOE_WORLD_ID;

fn default_task_name() -> String {
    "long_term_forecast".to_owned()
}
fn default_one() -> usize {
    1
}
fn default_two() -> usize {
    2
}
fn default_four() -> usize {
    4
}
fn default_sixteen() -> usize {
    16
}
fn default_thirty_two() -> usize {
    32
}
fn default_sixty_four() -> usize {
    64
}
fn default_main_residual_scale() -> f64 {
    0.05
}
fn default_main_output_mode() -> String {
    "residual".to_owned()
}
fn default_sequence_mixer_type() -> String {
    "auto".to_owned()
}
fn default_future_sequence_mixer_type() -> String {
    "identity".to_owned()
}
fn default_target_history_encoder_type() -> String {
    "none".to_owned()
}
fn default_attention_backend() -> String {
    "auto".to_owned()
}
fn default_support_limit() -> f64 {
    3.0
}
fn default_nll_sigma_floor() -> f64 {
    1e-3
}

fn deserialize_opt_f64_zero<'de, D>(deserializer: D) -> Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<f64>::deserialize(deserializer)?.unwrap_or(0.0))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MainOutputMode {
    Residual,
    Direct,
    Hybrid,
}

impl MainOutputMode {
    pub fn parse(raw: &str, origin: &str) -> Result<Self, FutureCvWorldError> {
        let norm = raw.trim().to_ascii_lowercase();
        let s = if norm.is_empty() {
            "residual"
        } else {
            norm.as_str()
        };
        match s {
            "residual" => Ok(Self::Residual),
            "direct" => Ok(Self::Direct),
            "hybrid" => Ok(Self::Hybrid),
            _ => Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "main_output_mode",
                origin,
                "invalid_main_output_mode",
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Residual => "residual",
            Self::Direct => "direct",
            Self::Hybrid => "hybrid",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FutureSequenceMixerType {
    Identity,
    Ffn,
    Gru,
    Mamba,
}

impl FutureSequenceMixerType {
    pub fn parse(raw: &str, origin: &str) -> Result<Self, FutureCvWorldError> {
        let norm = raw.trim().to_ascii_lowercase();
        let s = if norm.is_empty() || norm == "none" {
            "identity"
        } else {
            norm.as_str()
        };
        match s {
            "identity" => Ok(Self::Identity),
            "ffn" => Ok(Self::Ffn),
            "gru" => Ok(Self::Gru),
            "mamba" => Ok(Self::Mamba),
            _ => Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "future_sequence_mixer_type",
                origin,
                "invalid_future_sequence_mixer_type",
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::Ffn => "ffn",
            Self::Gru => "gru",
            Self::Mamba => "mamba",
        }
    }

    fn to_hybrid_type(self) -> Option<SequenceMixerType> {
        match self {
            Self::Identity => None,
            Self::Ffn => Some(SequenceMixerType::Ffn),
            Self::Gru => Some(SequenceMixerType::Gru),
            Self::Mamba => Some(SequenceMixerType::Mamba),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TargetHistoryEncoderType {
    None,
    Mean,
    Gru,
}

impl TargetHistoryEncoderType {
    pub fn parse(raw: &str, origin: &str) -> Result<Self, FutureCvWorldError> {
        let norm = raw.trim().to_ascii_lowercase();
        let s = if norm.is_empty() {
            "none"
        } else if norm == "identity" {
            "mean"
        } else {
            norm.as_str()
        };
        match s {
            "none" => Ok(Self::None),
            "mean" => Ok(Self::Mean),
            "gru" => Ok(Self::Gru),
            _ => Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "target_history_encoder_type",
                origin,
                "invalid_target_history_encoder_type",
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Mean => "mean",
            Self::Gru => "gru",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttentionBackend {
    Auto,
    Math,
}

impl AttentionBackend {
    pub fn parse(raw: &str, origin: &str) -> Result<Self, FutureCvWorldError> {
        let norm = raw.trim().to_ascii_lowercase();
        let s = if norm.is_empty() {
            "auto"
        } else {
            norm.as_str()
        };
        match s {
            "auto" => Ok(Self::Auto),
            "math" => Ok(Self::Math),
            _ => Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "attention_backend",
                origin,
                "invalid_attention_backend",
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Math => "math",
        }
    }
}

/// `FutureCVCondMambaMoEWorld` 配置（严格拒绝未知字段）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FutureCVCondMambaMoEWorldConfig {
    #[serde(default = "default_task_name")]
    pub task_name: String,
    pub n_hist_features: usize,
    pub n_future_cv_features: usize,
    pub n_quality_features: usize,
    pub pred_len: usize,
    #[serde(default = "default_one", alias = "target_dim")]
    pub c_out: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality_horizon_steps: Option<usize>,
    #[serde(default = "default_sixty_four")]
    pub d_model: usize,
    #[serde(default = "default_four")]
    pub n_heads: usize,
    #[serde(default = "default_two")]
    pub e_layers: usize,
    #[serde(default = "default_sixteen")]
    pub d_state: usize,
    #[serde(default = "default_four")]
    pub d_conv: usize,
    #[serde(default = "default_two")]
    pub expand: usize,
    #[serde(default = "default_four")]
    pub num_experts: usize,
    #[serde(default = "default_two", alias = "gating_top_n")]
    pub moe_top_k: usize,
    #[serde(default)]
    pub dropout: f64,
    #[serde(default = "default_main_residual_scale")]
    pub main_residual_scale: f64,
    #[serde(default = "default_main_output_mode")]
    pub main_output_mode: String,
    #[serde(default, deserialize_with = "deserialize_opt_f64_zero")]
    pub hybrid_direct_residual_blend: f64,
    #[serde(default = "default_sequence_mixer_type")]
    pub sequence_mixer_type: String,
    #[serde(default = "default_future_sequence_mixer_type")]
    pub future_sequence_mixer_type: String,
    #[serde(default = "default_target_history_encoder_type")]
    pub target_history_encoder_type: String,
    #[serde(default = "default_attention_backend")]
    pub attention_backend: String,
    #[serde(default = "default_support_limit")]
    pub future_cv_support_zscore_limit: f64,
    #[serde(default = "default_support_limit")]
    pub latent_support_norm_limit: f64,
    #[serde(default)]
    pub enable_ood_head: bool,
    #[serde(default = "default_thirty_two")]
    pub ood_embed_dim: usize,
    #[serde(default = "default_sixty_four")]
    pub ood_hidden_dim: usize,
    #[serde(default = "default_sixteen")]
    pub ood_min_support_samples: usize,
    #[serde(default)]
    pub enable_nll_head: bool,
    #[serde(default = "default_one")]
    pub nll_out_dim: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nll_hidden_dim: Option<usize>,
    #[serde(default = "default_nll_sigma_floor")]
    pub nll_sigma_floor: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_model_stage: Option<String>,
}

impl FutureCVCondMambaMoEWorldConfig {
    pub fn from_json_checked(raw: &Value) -> Result<Self, FutureCvWorldError> {
        if !raw.is_object() {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "config",
                ORIGIN,
                "配置须为 JSON 对象",
            ));
        }
        let cfg: Self = serde_json::from_value(raw.clone()).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "config",
                ORIGIN,
                "FutureCVCondMambaMoEWorld 配置字段非法或含未知字段",
            )
        })?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn resolved_quality_horizon_steps(&self) -> usize {
        self.quality_horizon_steps
            .unwrap_or(self.pred_len)
            .clamp(1, self.pred_len.max(1))
    }

    pub fn parsed_main_output_mode(&self) -> Result<MainOutputMode, FutureCvWorldError> {
        MainOutputMode::parse(&self.main_output_mode, ORIGIN)
    }

    pub fn parsed_sequence_mixer_type(&self) -> Result<SequenceMixerType, FutureCvWorldError> {
        SequenceMixerType::parse(&self.sequence_mixer_type, "sequence_mixer_type", ORIGIN)
    }

    pub fn parsed_future_sequence_mixer_type(
        &self,
    ) -> Result<FutureSequenceMixerType, FutureCvWorldError> {
        FutureSequenceMixerType::parse(&self.future_sequence_mixer_type, ORIGIN)
    }

    pub fn parsed_target_history_encoder_type(
        &self,
    ) -> Result<TargetHistoryEncoderType, FutureCvWorldError> {
        TargetHistoryEncoderType::parse(&self.target_history_encoder_type, ORIGIN)
    }

    pub fn parsed_attention_backend(&self) -> Result<AttentionBackend, FutureCvWorldError> {
        AttentionBackend::parse(&self.attention_backend, ORIGIN)
    }

    pub fn eff_nll_hidden_dim(&self) -> usize {
        NLLHead::eff_hidden_dim(self.d_model, self.nll_hidden_dim)
    }

    pub fn validate(&self) -> Result<(), FutureCvWorldError> {
        check_dropout_zero(self.dropout, ORIGIN)?;
        if !matches!(
            self.task_name.as_str(),
            "long_term_forecast" | "short_term_forecast"
        ) {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::UnsupportedTask,
                "task_name",
                ORIGIN,
                "不支持的预测任务类型",
            ));
        }
        let _ = self.parsed_main_output_mode()?;
        if !self.hybrid_direct_residual_blend.is_finite()
            || !(0.0..=1.0).contains(&self.hybrid_direct_residual_blend)
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "hybrid_direct_residual_blend",
                ORIGIN,
                "invalid_hybrid_direct_residual_blend",
            ));
        }
        let seq_mixer = self.parsed_sequence_mixer_type()?;
        let fut_mixer = self.parsed_future_sequence_mixer_type()?;
        let _ = self.parsed_target_history_encoder_type()?;
        let _ = self.parsed_attention_backend()?;

        if self.n_hist_features == 0
            || self.n_future_cv_features == 0
            || self.n_quality_features == 0
            || self.pred_len == 0
            || self.c_out == 0
            || self.d_model == 0
            || self.n_heads == 0
            || self.e_layers == 0
            || self.d_state == 0
            || self.d_conv == 0
            || self.expand == 0
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "config",
                ORIGIN,
                "FutureCVCondMambaMoEWorld 维度与层数参数须为正整数",
            ));
        }
        if !self.d_model.is_multiple_of(self.n_heads) {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "n_heads",
                ORIGIN,
                "d_model 须能被 n_heads 整除",
            ));
        }
        if self.d_model.checked_mul(2).is_none() || self.d_model.checked_mul(3).is_none() {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "d_model",
                ORIGIN,
                "d_model 倍数溢出",
            ));
        }
        if !self.main_residual_scale.is_finite()
            || !self.future_cv_support_zscore_limit.is_finite()
            || !self.latent_support_norm_limit.is_finite()
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "config",
                ORIGIN,
                "缩放或支持域限制参数含非有限值",
            ));
        }
        if matches!(
            seq_mixer,
            SequenceMixerType::Auto | SequenceMixerType::Mamba
        ) || fut_mixer == FutureSequenceMixerType::Mamba
        {
            let mcfg =
                default_mamba_block_cfg(self.d_model, self.d_state, self.d_conv, self.expand);
            mcfg.validate()
                .map_err(|e| tensor_err(ORIGIN, "mamba_cfg", e))?;
        }
        if self.enable_ood_head && (self.ood_embed_dim == 0 || self.ood_hidden_dim == 0) {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "ood_head",
                ORIGIN,
                "OODHead 隐藏维与嵌入维须为正整数",
            ));
        }
        if self.enable_nll_head {
            if self.nll_out_dim == 0 {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "nll_out_dim",
                    ORIGIN,
                    "nll_out_dim 须为正整数",
                ));
            }
            if !self.nll_sigma_floor.is_finite() || self.nll_sigma_floor <= 0.0 {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "nll_sigma_floor",
                    ORIGIN,
                    "nll_sigma_floor 须为正有限浮点数",
                ));
            }
        }
        Ok(())
    }
}

/// 单层 Block AttnRes + HybridSequenceMixer + LightweightMoE + FFN。
#[derive(Clone, Debug)]
pub struct AttnResidualBlock {
    pub d_model: usize,
    pub cross_attn: MultiheadAttention,
    pub query_proj: FcvLinear,
    pub mixer: HybridSequenceMixer,
    pub moe: LightweightMoEBlock,
    pub ffn_norm: FcvLayerNorm,
    pub ffn_1: FcvLinear,
    pub ffn_4: FcvLinear,
}

impl AttnResidualBlock {
    fn ffn_hidden_dim(d_model: usize) -> usize {
        d_model.saturating_mul(2).max(32)
    }

    pub fn add_keys(
        prefix: &str,
        cfg: &FutureCVCondMambaMoEWorldConfig,
        seq_mixer: SequenceMixerType,
        expected: &mut BTreeSet<String>,
    ) {
        MultiheadAttention::add_keys(&format!("{prefix}.cross_attn"), expected);
        FcvLinear::add_keys(&format!("{prefix}.query_proj"), expected);
        HybridSequenceMixer::add_keys(
            &format!("{prefix}.mixer"),
            cfg.d_model,
            cfg.d_state,
            cfg.d_conv,
            cfg.expand,
            seq_mixer,
            expected,
        );
        LightweightMoEBlock::add_keys(&format!("{prefix}.moe"), cfg.num_experts, expected);
        FcvLayerNorm::add_keys(&format!("{prefix}.ffn.0"), expected);
        FcvLinear::add_keys(&format!("{prefix}.ffn.1"), expected);
        FcvLinear::add_keys(&format!("{prefix}.ffn.4"), expected);
    }

    pub fn init_params(
        spec: &FutureCvInitSpec,
        seed: u64,
        prefix: &str,
        cfg: &FutureCVCondMambaMoEWorldConfig,
        seq_mixer: SequenceMixerType,
        out: &mut NamedTensors,
    ) -> Result<(), FutureCvWorldError> {
        MultiheadAttention::init_params(
            spec,
            seed,
            &format!("{prefix}.cross_attn"),
            cfg.d_model,
            out,
            ORIGIN,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}.query_proj"),
            cfg.d_model,
            1,
            out,
            ORIGIN,
        )?;
        HybridSequenceMixer::init_params(
            spec,
            seed,
            &format!("{prefix}.mixer"),
            cfg.d_model,
            cfg.d_state,
            cfg.d_conv,
            cfg.expand,
            seq_mixer,
            out,
            ORIGIN,
        )?;
        LightweightMoEBlock::init_params(
            spec,
            seed,
            &format!("{prefix}.moe"),
            cfg.d_model,
            cfg.num_experts,
            out,
            ORIGIN,
        )?;
        let ffn_h = Self::ffn_hidden_dim(cfg.d_model);
        FcvLayerNorm::init_params(
            spec,
            seed,
            &format!("{prefix}.ffn.0"),
            cfg.d_model,
            out,
            ORIGIN,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}.ffn.1"),
            cfg.d_model,
            ffn_h,
            out,
            ORIGIN,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}.ffn.4"),
            ffn_h,
            cfg.d_model,
            out,
            ORIGIN,
        )?;
        Ok(())
    }

    pub fn from_named(
        prefix: &str,
        cfg: &FutureCVCondMambaMoEWorldConfig,
        seq_mixer: SequenceMixerType,
        params: &NamedTensors,
    ) -> Result<Self, FutureCvWorldError> {
        let ffn_h = Self::ffn_hidden_dim(cfg.d_model);
        Ok(Self {
            d_model: cfg.d_model,
            cross_attn: MultiheadAttention::from_named(
                &format!("{prefix}.cross_attn"),
                cfg.d_model,
                cfg.n_heads,
                params,
                ORIGIN,
            )?,
            query_proj: FcvLinear::from_named(
                &format!("{prefix}.query_proj"),
                cfg.d_model,
                1,
                params,
                ORIGIN,
            )?,
            mixer: HybridSequenceMixer::from_named(
                &format!("{prefix}.mixer"),
                cfg.d_model,
                cfg.d_state,
                cfg.d_conv,
                cfg.expand,
                seq_mixer,
                params,
                ORIGIN,
            )?,
            moe: LightweightMoEBlock::from_named(
                &format!("{prefix}.moe"),
                cfg.d_model,
                cfg.num_experts,
                cfg.moe_top_k,
                params,
                ORIGIN,
            )?,
            ffn_norm: FcvLayerNorm::from_named(
                &format!("{prefix}.ffn.0"),
                cfg.d_model,
                1e-5,
                params,
                ORIGIN,
            )?,
            ffn_1: FcvLinear::from_named(
                &format!("{prefix}.ffn.1"),
                cfg.d_model,
                ffn_h,
                params,
                ORIGIN,
            )?,
            ffn_4: FcvLinear::from_named(
                &format!("{prefix}.ffn.4"),
                ffn_h,
                cfg.d_model,
                params,
                ORIGIN,
            )?,
        })
    }

    pub fn insert_params(&self, prefix: &str, out: &mut NamedTensors) {
        self.cross_attn
            .insert_params(&format!("{prefix}.cross_attn"), out);
        self.query_proj
            .insert_params(&format!("{prefix}.query_proj"), out);
        self.mixer.insert_params(&format!("{prefix}.mixer"), out);
        self.moe.insert_params(&format!("{prefix}.moe"), out);
        self.ffn_norm.insert_params(&format!("{prefix}.ffn.0"), out);
        self.ffn_1.insert_params(&format!("{prefix}.ffn.1"), out);
        self.ffn_4.insert_params(&format!("{prefix}.ffn.4"), out);
    }

    /// 返回 `(next_x, block_summary, moe_balance_loss)`。
    pub fn forward(
        &self,
        x: &Tensor,
        history_memory: &Tensor,
        previous_summaries: &[Tensor],
        field: &str,
    ) -> Result<(Tensor, Tensor, Tensor), FutureCvWorldError> {
        let attn_out = self
            .cross_attn
            .forward(x, history_memory, history_memory, ORIGIN, field)?;
        let mut cur = x.add(&attn_out).map_err(|e| tensor_err(ORIGIN, field, e))?;

        if !previous_summaries.is_empty() {
            let cur_summary = cur.mean(1).map_err(|e| tensor_err(ORIGIN, field, e))?;
            let mut all_summaries: Vec<&Tensor> = Vec::with_capacity(previous_summaries.len() + 1);
            for s in previous_summaries {
                all_summaries.push(s);
            }
            all_summaries.push(&cur_summary);
            let stacked =
                Tensor::stack(&all_summaries, 1).map_err(|e| tensor_err(ORIGIN, field, e))?;
            let scores = self
                .query_proj
                .forward(&stacked, ORIGIN, field)?
                .squeeze(2)
                .map_err(|e| tensor_err(ORIGIN, field, e))?;
            let weights =
                softmax_last_dim_f32(&scores).map_err(|e| tensor_err(ORIGIN, field, e))?;
            let attn_residual = stacked
                .broadcast_mul(
                    &weights
                        .unsqueeze(2)
                        .map_err(|e| tensor_err(ORIGIN, field, e))?,
                )
                .and_then(|t| t.sum_keepdim(1))
                .map_err(|e| tensor_err(ORIGIN, field, e))?;
            cur = cur
                .broadcast_add(&attn_residual)
                .map_err(|e| tensor_err(ORIGIN, field, e))?;
        }

        cur = self.mixer.forward(&cur, ORIGIN, field)?;
        let moe_out = self.moe.forward(&cur, ORIGIN, field)?;
        cur = moe_out.output;

        let ffn_h = self
            .ffn_norm
            .forward(&cur, ORIGIN, field)
            .and_then(|h| self.ffn_1.forward(&h, ORIGIN, field))?
            .gelu_erf()
            .map_err(|e| tensor_err(ORIGIN, field, e))?;
        let ffn_out = self.ffn_4.forward(&ffn_h, ORIGIN, field)?;
        cur = cur
            .add(&ffn_out)
            .map_err(|e| tensor_err(ORIGIN, field, e))?;

        let summary = cur.mean(1).map_err(|e| tensor_err(ORIGIN, field, e))?;
        Ok((cur, summary, moe_out.balance_loss))
    }
}

/// `FutureCVCondMambaMoEWorld` 完整前向输出与辅助诊断张量。
#[derive(Clone, Debug)]
pub struct FutureCVCondMambaMoEWorldOutput {
    pub y_main: Tensor,
    pub y_quality: Tensor,
    pub main_delta_output: Tensor,
    pub main_direct_output: Tensor,
    pub quality_delta_output: Tensor,
    pub future_cv_support_violation: Tensor,
    pub latent_support_violation: Tensor,
    pub moe_balance_loss: Option<Tensor>,
    pub ood_embedding: Option<Tensor>,
    pub ood_distance: Option<Tensor>,
    pub nll_mu: Option<Tensor>,
    pub nll_log_sigma_sq: Option<Tensor>,
}

/// `FutureCVCondMambaMoEWorld` 纯 CPU `f32` 世界模型。
#[derive(Clone, Debug)]
pub struct FutureCVCondMambaMoEWorld {
    pub config: FutureCVCondMambaMoEWorldConfig,
    pub main_output_mode: MainOutputMode,
    pub sequence_mixer_type: SequenceMixerType,
    pub future_sequence_mixer_type: FutureSequenceMixerType,
    pub target_history_encoder_type: TargetHistoryEncoderType,
    pub attention_backend: AttentionBackend,
    pub quality_horizon_steps: usize,
    pub history_proj: FcvLinear,
    pub future_cv_proj: FcvLinear,
    pub future_sequence_mixer: Option<HybridSequenceMixer>,
    pub target_history_proj: Option<FcvLinear>,
    pub target_history_gru: Option<FcvGru>,
    pub target_history_gate_norm: Option<FcvLayerNorm>,
    pub target_history_gate_linear: Option<FcvLinear>,
    pub future_pos_embedding: Tensor,
    pub quality_proj_0: FcvLinear,
    pub quality_proj_2: FcvLinear,
    pub history_film: FcvLinear,
    pub future_context_gate: FcvLinear,
    pub blocks: Vec<AttnResidualBlock>,
    pub output_head_0: FcvLayerNorm,
    pub output_head_1: FcvLinear,
    pub output_head_3: FcvLinear,
    pub quality_head_0: FcvLayerNorm,
    pub quality_head_1: FcvLinear,
    pub quality_head_3: FcvLinear,
    pub ood_head: Option<OODHead>,
    pub nll_head: Option<NLLHead>,
}

fn init_ood_head_params_fcv(
    spec: &FutureCvInitSpec,
    seed: u64,
    cfg: &FutureCVCondMambaMoEWorldConfig,
    out: &mut NamedTensors,
) -> Result<(), FutureCvWorldError> {
    let in_dim = cfg.d_model.checked_mul(2).ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "ood_head",
            ORIGIN,
            "OODHead 输入维度溢出",
        )
    })?;
    for (suffix, shape) in [
        ("encoder.0.weight", vec![cfg.ood_hidden_dim, in_dim]),
        ("encoder.0.bias", vec![cfg.ood_hidden_dim]),
        (
            "encoder.2.weight",
            vec![cfg.ood_hidden_dim, cfg.ood_hidden_dim],
        ),
        ("encoder.2.bias", vec![cfg.ood_hidden_dim]),
        (
            "encoder.4.weight",
            vec![cfg.ood_embed_dim, cfg.ood_hidden_dim],
        ),
        ("encoder.4.bias", vec![cfg.ood_embed_dim]),
    ] {
        let k = format!("ood_head.{suffix}");
        out.insert(k.clone(), spec.gen_tensor(seed, &k, &shape, ORIGIN)?);
    }
    Ok(())
}

fn init_nll_head_params_fcv(
    spec: &FutureCvInitSpec,
    seed: u64,
    cfg: &FutureCVCondMambaMoEWorldConfig,
    out: &mut NamedTensors,
) -> Result<(), FutureCvWorldError> {
    let hidden = cfg.eff_nll_hidden_dim();
    for (suffix, shape) in [
        ("shared.0.weight", vec![hidden, cfg.d_model]),
        ("shared.0.bias", vec![hidden]),
        ("shared.2.weight", vec![hidden, hidden]),
        ("shared.2.bias", vec![hidden]),
        ("mean_head.weight", vec![cfg.nll_out_dim, hidden]),
        ("mean_head.bias", vec![cfg.nll_out_dim]),
        ("logvar_head.weight", vec![cfg.nll_out_dim, hidden]),
        ("logvar_head.bias", vec![cfg.nll_out_dim]),
    ] {
        let k = format!("nll_head.{suffix}");
        out.insert(k.clone(), spec.gen_tensor(seed, &k, &shape, ORIGIN)?);
    }
    Ok(())
}

fn check_exact_i64_keys(
    map: &BTreeMap<String, i64>,
    expected: &BTreeSet<String>,
    origin: &str,
) -> Result<(), FutureCvWorldError> {
    if let Some(missing) = expected.iter().find(|k| !map.contains_key(*k)) {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::IncompatibleCheckpoint,
            missing.clone(),
            origin,
            "缺少必需整数缓冲键",
        ));
    }
    if let Some(extra) = map.keys().find(|k| !expected.contains(*k)) {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::IncompatibleCheckpoint,
            extra.clone(),
            origin,
            "存在未登记的整数缓冲键",
        ));
    }
    Ok(())
}

fn tensor_has_nonzero_f32(t: &Tensor) -> bool {
    t.detach()
        .contiguous()
        .and_then(|v| v.flatten_all())
        .and_then(|v| v.to_vec1::<f32>())
        .map(|vals| vals.iter().any(|&x| x.is_finite() && x != 0.0_f32))
        .unwrap_or(false)
}

fn to_future_cv_err(err: FutureCvWorldError) -> FutureCvError {
    let kind = match err.kind {
        FutureCvWorldErrorKind::InvalidConfig => FutureCvErrorKind::InvalidConfig,
        FutureCvWorldErrorKind::InvalidInput => FutureCvErrorKind::InvalidInput,
        FutureCvWorldErrorKind::UnsupportedTask => FutureCvErrorKind::UnsupportedCapability,
        FutureCvWorldErrorKind::IncompatibleCheckpoint => FutureCvErrorKind::IncompatibleCheckpoint,
        FutureCvWorldErrorKind::Tensor => FutureCvErrorKind::Tensor,
        FutureCvWorldErrorKind::Io => FutureCvErrorKind::Io,
        FutureCvWorldErrorKind::Core => FutureCvErrorKind::Core,
    };
    let mut out = FutureCvError::new(kind, err.field, err.origin, err.reason);
    out.core_code = err.core_code;
    out
}

impl FutureCVCondMambaMoEWorld {
    pub fn expected_param_keys(
        cfg: &FutureCVCondMambaMoEWorldConfig,
    ) -> Result<BTreeSet<String>, FutureCvWorldError> {
        cfg.validate()?;
        let seq_mixer = cfg.parsed_sequence_mixer_type()?;
        let fut_mixer = cfg.parsed_future_sequence_mixer_type()?;
        let th_enc = cfg.parsed_target_history_encoder_type()?;

        let mut expected = BTreeSet::new();
        FcvLinear::add_keys("history_proj", &mut expected);
        FcvLinear::add_keys("future_cv_proj", &mut expected);
        if let Some(mt) = fut_mixer.to_hybrid_type() {
            HybridSequenceMixer::add_keys(
                "future_sequence_mixer.mixer",
                cfg.d_model,
                cfg.d_state,
                cfg.d_conv,
                cfg.expand,
                mt,
                &mut expected,
            );
        }
        if th_enc != TargetHistoryEncoderType::None {
            FcvLinear::add_keys("target_history_proj", &mut expected);
            if th_enc == TargetHistoryEncoderType::Gru {
                FcvGru::add_keys("target_history_gru", &mut expected);
            }
            FcvLayerNorm::add_keys("target_history_gate.0", &mut expected);
            FcvLinear::add_keys("target_history_gate.1", &mut expected);
        }
        expected.insert("future_pos_embedding".to_owned());
        FcvLinear::add_keys("quality_proj.0", &mut expected);
        FcvLinear::add_keys("quality_proj.2", &mut expected);
        FcvLinear::add_keys("history_film", &mut expected);
        FcvLinear::add_keys("future_context_gate", &mut expected);
        for i in 0..cfg.e_layers {
            AttnResidualBlock::add_keys(&format!("blocks.{i}"), cfg, seq_mixer, &mut expected);
        }
        FcvLayerNorm::add_keys("output_head.0", &mut expected);
        FcvLinear::add_keys("output_head.1", &mut expected);
        FcvLinear::add_keys("output_head.3", &mut expected);
        FcvLayerNorm::add_keys("quality_head.0", &mut expected);
        FcvLinear::add_keys("quality_head.1", &mut expected);
        FcvLinear::add_keys("quality_head.3", &mut expected);
        if cfg.enable_ood_head {
            OODHead::add_param_keys("ood_head", &mut expected);
        }
        if cfg.enable_nll_head {
            NLLHead::add_keys("nll_head", &mut expected);
        }
        Ok(expected)
    }

    pub fn expected_f32_buffer_keys(cfg: &FutureCVCondMambaMoEWorldConfig) -> BTreeSet<String> {
        let mut expected = BTreeSet::new();
        if cfg.enable_ood_head {
            OODHead::add_f32_buffer_keys("ood_head", &mut expected);
        }
        expected
    }

    pub fn expected_i64_buffer_keys(cfg: &FutureCVCondMambaMoEWorldConfig) -> BTreeSet<String> {
        let mut expected = BTreeSet::new();
        if cfg.enable_ood_head {
            OODHead::add_i64_buffer_keys("ood_head", &mut expected);
        }
        expected
    }

    fn init_params_map(
        cfg: &FutureCVCondMambaMoEWorldConfig,
        spec: &FutureCvInitSpec,
        seed: u64,
    ) -> Result<NamedTensors, FutureCvWorldError> {
        cfg.validate()?;
        spec.validate(ORIGIN)?;
        let seq_mixer = cfg.parsed_sequence_mixer_type()?;
        let fut_mixer = cfg.parsed_future_sequence_mixer_type()?;
        let th_enc = cfg.parsed_target_history_encoder_type()?;
        let two_d = cfg.d_model.checked_mul(2).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "d_model",
                ORIGIN,
                "d_model 倍数溢出",
            )
        })?;

        let mut out = NamedTensors::new();
        FcvLinear::init_params(
            spec,
            seed,
            "history_proj",
            cfg.n_hist_features,
            cfg.d_model,
            &mut out,
            ORIGIN,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            "future_cv_proj",
            cfg.n_future_cv_features,
            cfg.d_model,
            &mut out,
            ORIGIN,
        )?;
        if let Some(mt) = fut_mixer.to_hybrid_type() {
            HybridSequenceMixer::init_params(
                spec,
                seed,
                "future_sequence_mixer.mixer",
                cfg.d_model,
                cfg.d_state,
                cfg.d_conv,
                cfg.expand,
                mt,
                &mut out,
                ORIGIN,
            )?;
        }
        if th_enc != TargetHistoryEncoderType::None {
            FcvLinear::init_params(
                spec,
                seed,
                "target_history_proj",
                cfg.c_out,
                cfg.d_model,
                &mut out,
                ORIGIN,
            )?;
            if th_enc == TargetHistoryEncoderType::Gru {
                FcvGru::init_params(
                    spec,
                    seed,
                    "target_history_gru",
                    cfg.d_model,
                    cfg.d_model,
                    &mut out,
                    ORIGIN,
                )?;
            }
            FcvLayerNorm::init_params(
                spec,
                seed,
                "target_history_gate.0",
                two_d,
                &mut out,
                ORIGIN,
            )?;
            FcvLinear::init_params(
                spec,
                seed,
                "target_history_gate.1",
                two_d,
                cfg.d_model,
                &mut out,
                ORIGIN,
            )?;
        }
        out.insert(
            "future_pos_embedding".to_owned(),
            spec.gen_tensor(
                seed,
                "future_pos_embedding",
                &[1, cfg.pred_len, cfg.d_model],
                ORIGIN,
            )?,
        );
        FcvLinear::init_params(
            spec,
            seed,
            "quality_proj.0",
            cfg.n_quality_features,
            cfg.d_model,
            &mut out,
            ORIGIN,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            "quality_proj.2",
            cfg.d_model,
            cfg.d_model,
            &mut out,
            ORIGIN,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            "history_film",
            cfg.d_model,
            two_d,
            &mut out,
            ORIGIN,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            "future_context_gate",
            two_d,
            cfg.d_model,
            &mut out,
            ORIGIN,
        )?;
        for i in 0..cfg.e_layers {
            AttnResidualBlock::init_params(
                spec,
                seed,
                &format!("blocks.{i}"),
                cfg,
                seq_mixer,
                &mut out,
            )?;
        }
        FcvLayerNorm::init_params(spec, seed, "output_head.0", cfg.d_model, &mut out, ORIGIN)?;
        FcvLinear::init_params(
            spec,
            seed,
            "output_head.1",
            cfg.d_model,
            cfg.d_model,
            &mut out,
            ORIGIN,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            "output_head.3",
            cfg.d_model,
            cfg.c_out,
            &mut out,
            ORIGIN,
        )?;
        FcvLayerNorm::init_params(spec, seed, "quality_head.0", two_d, &mut out, ORIGIN)?;
        FcvLinear::init_params(
            spec,
            seed,
            "quality_head.1",
            two_d,
            cfg.d_model,
            &mut out,
            ORIGIN,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            "quality_head.3",
            cfg.d_model,
            1,
            &mut out,
            ORIGIN,
        )?;
        if cfg.enable_ood_head {
            init_ood_head_params_fcv(spec, seed, cfg, &mut out)?;
        }
        if cfg.enable_nll_head {
            init_nll_head_params_fcv(spec, seed, cfg, &mut out)?;
        }
        Ok(out)
    }

    /// 按确定性 `FutureCvInitSpec` 与种子初始化模型（对齐 `tools/reference/future_cv_world.py::_build_model`）。
    pub fn init(
        cfg: FutureCVCondMambaMoEWorldConfig,
        spec: &FutureCvInitSpec,
        seed: u64,
    ) -> Result<Self, FutureCvWorldError> {
        let params = Self::init_params_map(&cfg, spec, seed)?;
        Self::from_named_and_buffers(cfg, &params, None, None)
    }

    /// 原始中性条件调制与零残差头初始化（对齐上游 `__init__` 的 `_initialize_conditioning_layers` 与 `_initialize_residual_heads`）。
    pub fn init_neutral(
        cfg: FutureCVCondMambaMoEWorldConfig,
        spec: &FutureCvInitSpec,
        seed: u64,
    ) -> Result<Self, FutureCvWorldError> {
        let mut params = Self::init_params_map(&cfg, spec, seed)?;
        let two_d = cfg.d_model.checked_mul(2).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "d_model",
                ORIGIN,
                "d_model 倍数溢出",
            )
        })?;
        params.insert(
            "future_pos_embedding".to_owned(),
            Tensor::zeros((1, cfg.pred_len, cfg.d_model), DType::F32, &Device::Cpu)
                .map_err(|e| tensor_err(ORIGIN, "future_pos_embedding", e))?,
        );
        FcvLinear::init_zeros("history_film", cfg.d_model, two_d, &mut params, ORIGIN)?;
        FcvLinear::init_zeros(
            "future_context_gate",
            two_d,
            cfg.d_model,
            &mut params,
            ORIGIN,
        )?;
        FcvLinear::init_zeros("output_head.3", cfg.d_model, cfg.c_out, &mut params, ORIGIN)?;
        FcvLinear::init_zeros("quality_head.3", cfg.d_model, 1, &mut params, ORIGIN)?;
        if cfg.enable_nll_head {
            params.insert(
                "nll_head.logvar_head.bias".to_owned(),
                Tensor::zeros(cfg.nll_out_dim, DType::F32, &Device::Cpu)
                    .map_err(|e| tensor_err(ORIGIN, "nll_head.logvar_head.bias", e))?,
            );
        }
        Self::from_named_and_buffers(cfg, &params, None, None)
    }

    pub fn from_named(
        cfg: FutureCVCondMambaMoEWorldConfig,
        params: &NamedTensors,
    ) -> Result<Self, FutureCvWorldError> {
        Self::from_named_and_buffers(cfg, params, None, None)
    }

    pub fn from_named_and_buffers(
        cfg: FutureCVCondMambaMoEWorldConfig,
        params: &NamedTensors,
        f32_buffers: Option<&NamedTensors>,
        i64_buffers: Option<&BTreeMap<String, i64>>,
    ) -> Result<Self, FutureCvWorldError> {
        cfg.validate()?;
        let expected_params = Self::expected_param_keys(&cfg)?;
        check_exact_keys(params, &expected_params, ORIGIN, "参数")?;
        for (k, v) in params {
            check_finite_f32(v, ORIGIN, k)?;
        }
        if let Some(fb) = f32_buffers {
            let expected_f32 = Self::expected_f32_buffer_keys(&cfg);
            check_exact_keys(fb, &expected_f32, ORIGIN, "浮点缓冲")?;
            for (k, v) in fb {
                check_finite_f32(v, ORIGIN, k)?;
            }
        }
        if let Some(ib) = i64_buffers {
            let expected_i64 = Self::expected_i64_buffer_keys(&cfg);
            check_exact_i64_keys(ib, &expected_i64, ORIGIN)?;
        }

        let main_output_mode = cfg.parsed_main_output_mode()?;
        let sequence_mixer_type = cfg.parsed_sequence_mixer_type()?;
        let future_sequence_mixer_type = cfg.parsed_future_sequence_mixer_type()?;
        let target_history_encoder_type = cfg.parsed_target_history_encoder_type()?;
        let attention_backend = cfg.parsed_attention_backend()?;
        let quality_horizon_steps = cfg.resolved_quality_horizon_steps();
        let two_d = cfg.d_model.checked_mul(2).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "d_model",
                ORIGIN,
                "d_model 倍数溢出",
            )
        })?;

        let history_proj = FcvLinear::from_named(
            "history_proj",
            cfg.n_hist_features,
            cfg.d_model,
            params,
            ORIGIN,
        )?;
        let future_cv_proj = FcvLinear::from_named(
            "future_cv_proj",
            cfg.n_future_cv_features,
            cfg.d_model,
            params,
            ORIGIN,
        )?;
        let future_sequence_mixer = match future_sequence_mixer_type.to_hybrid_type() {
            Some(mt) => Some(HybridSequenceMixer::from_named(
                "future_sequence_mixer.mixer",
                cfg.d_model,
                cfg.d_state,
                cfg.d_conv,
                cfg.expand,
                mt,
                params,
                ORIGIN,
            )?),
            None => None,
        };
        let (
            target_history_proj,
            target_history_gru,
            target_history_gate_norm,
            target_history_gate_linear,
        ) = if target_history_encoder_type != TargetHistoryEncoderType::None {
            let proj = FcvLinear::from_named(
                "target_history_proj",
                cfg.c_out,
                cfg.d_model,
                params,
                ORIGIN,
            )?;
            let gru = if target_history_encoder_type == TargetHistoryEncoderType::Gru {
                Some(FcvGru::from_named(
                    "target_history_gru",
                    cfg.d_model,
                    cfg.d_model,
                    params,
                    ORIGIN,
                )?)
            } else {
                None
            };
            let gnorm =
                FcvLayerNorm::from_named("target_history_gate.0", two_d, 1e-5, params, ORIGIN)?;
            let glin =
                FcvLinear::from_named("target_history_gate.1", two_d, cfg.d_model, params, ORIGIN)?;
            (Some(proj), gru, Some(gnorm), Some(glin))
        } else {
            (None, None, None, None)
        };

        let future_pos_embedding = require_f32(
            params,
            "future_pos_embedding",
            &[1, cfg.pred_len, cfg.d_model],
            ORIGIN,
        )?;
        let quality_proj_0 = FcvLinear::from_named(
            "quality_proj.0",
            cfg.n_quality_features,
            cfg.d_model,
            params,
            ORIGIN,
        )?;
        let quality_proj_2 =
            FcvLinear::from_named("quality_proj.2", cfg.d_model, cfg.d_model, params, ORIGIN)?;
        let history_film =
            FcvLinear::from_named("history_film", cfg.d_model, two_d, params, ORIGIN)?;
        let future_context_gate =
            FcvLinear::from_named("future_context_gate", two_d, cfg.d_model, params, ORIGIN)?;

        let mut blocks = Vec::with_capacity(cfg.e_layers);
        for i in 0..cfg.e_layers {
            blocks.push(AttnResidualBlock::from_named(
                &format!("blocks.{i}"),
                &cfg,
                sequence_mixer_type,
                params,
            )?);
        }

        let output_head_0 =
            FcvLayerNorm::from_named("output_head.0", cfg.d_model, 1e-5, params, ORIGIN)?;
        let output_head_1 =
            FcvLinear::from_named("output_head.1", cfg.d_model, cfg.d_model, params, ORIGIN)?;
        let output_head_3 =
            FcvLinear::from_named("output_head.3", cfg.d_model, cfg.c_out, params, ORIGIN)?;
        let quality_head_0 =
            FcvLayerNorm::from_named("quality_head.0", two_d, 1e-5, params, ORIGIN)?;
        let quality_head_1 =
            FcvLinear::from_named("quality_head.1", two_d, cfg.d_model, params, ORIGIN)?;
        let quality_head_3 =
            FcvLinear::from_named("quality_head.3", cfg.d_model, 1, params, ORIGIN)?;

        let ood_head = if cfg.enable_ood_head {
            Some(
                OODHead::from_named(
                    "ood_head",
                    cfg.d_model,
                    cfg.d_model,
                    cfg.ood_embed_dim,
                    cfg.ood_hidden_dim,
                    OODHead::DEFAULT_EPSILON,
                    cfg.ood_min_support_samples,
                    params,
                    f32_buffers,
                    i64_buffers,
                    ORIGIN,
                )
                .map_err(FutureCvWorldError::from)?,
            )
        } else {
            None
        };
        let nll_head = if cfg.enable_nll_head {
            Some(
                NLLHead::from_named(
                    "nll_head",
                    cfg.d_model,
                    cfg.pred_len,
                    cfg.nll_out_dim,
                    cfg.eff_nll_hidden_dim(),
                    cfg.nll_sigma_floor,
                    params,
                    ORIGIN,
                )
                .map_err(FutureCvWorldError::from)?,
            )
        } else {
            None
        };

        Ok(Self {
            config: cfg,
            main_output_mode,
            sequence_mixer_type,
            future_sequence_mixer_type,
            target_history_encoder_type,
            attention_backend,
            quality_horizon_steps,
            history_proj,
            future_cv_proj,
            future_sequence_mixer,
            target_history_proj,
            target_history_gru,
            target_history_gate_norm,
            target_history_gate_linear,
            future_pos_embedding,
            quality_proj_0,
            quality_proj_2,
            history_film,
            future_context_gate,
            blocks,
            output_head_0,
            output_head_1,
            output_head_3,
            quality_head_0,
            quality_head_1,
            quality_head_3,
            ood_head,
            nll_head,
        })
    }

    /// 保留当前非训练缓冲区（例如 `ood_head` Welford 统计），将全部可训练参数重绑定到新变量表。
    pub fn rebind_vars(&self, vars: &NamedTensors) -> Result<Self, FutureCvWorldError> {
        let f32_bufs = self.f32_buffers()?;
        let i64_bufs = self.i64_buffers();
        Self::from_named_and_buffers(self.config.clone(), vars, Some(&f32_bufs), Some(&i64_bufs))
    }

    pub fn encode_safetensors(&self) -> Result<Vec<u8>, FutureCvWorldError> {
        let f32_bufs = self.f32_buffers()?;
        let i64_bufs = self.i64_buffers();
        encode_glw_safetensors(&self.named_parameters(), &f32_bufs, &i64_bufs, ORIGIN)
            .map_err(FutureCvWorldError::from)
    }

    pub fn decode_from_safetensors(
        cfg: FutureCVCondMambaMoEWorldConfig,
        bytes: &[u8],
    ) -> Result<Self, FutureCvWorldError> {
        cfg.validate()?;
        let param_keys = Self::expected_param_keys(&cfg)?;
        let f32_buf_keys = Self::expected_f32_buffer_keys(&cfg);
        let (all_f32, i64_bufs) =
            decode_glw_safetensors(bytes, ORIGIN).map_err(FutureCvWorldError::from)?;
        let mut params = NamedTensors::new();
        let mut f32_bufs = NamedTensors::new();
        for (k, v) in all_f32 {
            if param_keys.contains(&k) {
                params.insert(k, v);
            } else if f32_buf_keys.contains(&k) {
                f32_bufs.insert(k, v);
            } else {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::IncompatibleCheckpoint,
                    k,
                    ORIGIN,
                    "存在未登记的检查点键",
                ));
            }
        }
        Self::from_named_and_buffers(cfg, &params, Some(&f32_bufs), Some(&i64_bufs))
    }

    pub fn encode_quality_context(
        &self,
        quality_ctx: &Tensor,
    ) -> Result<Tensor, FutureCvWorldError> {
        let h = self
            .quality_proj_0
            .forward(quality_ctx, ORIGIN, "quality_proj.0")?
            .gelu_erf()
            .map_err(|e| tensor_err(ORIGIN, "quality_proj.1", e))?;
        self.quality_proj_2.forward(&h, ORIGIN, "quality_proj.2")
    }

    pub fn apply_history_conditioning(
        &self,
        history_repr: &Tensor,
        quality_context: &Tensor,
    ) -> Result<Tensor, FutureCvWorldError> {
        let d = self.config.d_model;
        let gamma_beta = self
            .history_film
            .forward(quality_context, ORIGIN, "history_film")?;
        let gamma = gamma_beta
            .narrow(1, 0, d)
            .and_then(|t| t.unsqueeze(1))
            .and_then(|t| t.affine(1.0, 1.0))
            .map_err(|e| tensor_err(ORIGIN, "history_film.gamma", e))?;
        let beta = gamma_beta
            .narrow(1, d, d)
            .and_then(|t| t.unsqueeze(1))
            .map_err(|e| tensor_err(ORIGIN, "history_film.beta", e))?;
        history_repr
            .broadcast_mul(&gamma)
            .and_then(|t| t.broadcast_add(&beta))
            .map_err(|e| tensor_err(ORIGIN, "history_film.apply", e))
    }

    pub fn apply_future_context_gate(
        &self,
        future_repr: &Tensor,
        quality_context: &Tensor,
    ) -> Result<Tensor, FutureCvWorldError> {
        let (batch, t_fut, d) = future_repr
            .dims3()
            .map_err(|e| tensor_err(ORIGIN, "future_context_gate", e))?;
        let q_exp = quality_context
            .unsqueeze(1)
            .and_then(|t| t.broadcast_as((batch, t_fut, d)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(ORIGIN, "future_context_gate.q", e))?;
        let fused = Tensor::cat(&[future_repr, &q_exp], 2)
            .map_err(|e| tensor_err(ORIGIN, "future_context_gate.cat", e))?;
        let delta = self
            .future_context_gate
            .forward(&fused, ORIGIN, "future_context_gate")?
            .tanh()
            .map_err(|e| tensor_err(ORIGIN, "future_context_gate.tanh", e))?;
        future_repr
            .add(&delta)
            .map_err(|e| tensor_err(ORIGIN, "future_context_gate.add", e))
    }

    fn encode_target_history(
        &self,
        y_history: Option<&Tensor>,
        expected_batch: usize,
    ) -> Result<Option<Tensor>, FutureCvWorldError> {
        if self.target_history_encoder_type == TargetHistoryEncoderType::None {
            return Ok(None);
        }
        let Some(yh) = y_history else {
            return Ok(None);
        };
        check_finite_f32(yh, ORIGIN, "y_history")?;
        if yh.rank() != 3 {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "y_history",
                ORIGIN,
                "y_history 须为三维张量 [B, T, target_dim]",
            ));
        }
        let (by, ty, dy) = yh.dims3().map_err(|e| tensor_err(ORIGIN, "y_history", e))?;
        if by != expected_batch || dy != self.config.c_out {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "y_history",
                ORIGIN,
                "y_history 批次或通道维度与配置不符",
            ));
        }
        if ty == 0 {
            return Ok(None);
        }
        let Some(proj) = &self.target_history_proj else {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::Core,
                "target_history_proj",
                ORIGIN,
                "缺少 target_history_proj 层",
            ));
        };
        let target_repr = proj.forward(yh, ORIGIN, "target_history_proj")?;
        match self.target_history_encoder_type {
            TargetHistoryEncoderType::Gru => {
                let Some(gru) = &self.target_history_gru else {
                    return Err(FutureCvWorldError::new(
                        FutureCvWorldErrorKind::Core,
                        "target_history_gru",
                        ORIGIN,
                        "缺少 target_history_gru 层",
                    ));
                };
                let (_seq, hidden) = gru.forward_seq(&target_repr, ORIGIN, "target_history_gru")?;
                Ok(Some(hidden))
            }
            TargetHistoryEncoderType::Mean => {
                let pooled = target_repr
                    .mean(1)
                    .map_err(|e| tensor_err(ORIGIN, "target_history_mean", e))?;
                Ok(Some(pooled))
            }
            TargetHistoryEncoderType::None => Ok(None),
        }
    }

    fn apply_target_history_conditioning(
        &self,
        future_repr: &Tensor,
        y_history: Option<&Tensor>,
        expected_batch: usize,
    ) -> Result<Tensor, FutureCvWorldError> {
        let Some(target_ctx) = self.encode_target_history(y_history, expected_batch)? else {
            return Ok(future_repr.clone());
        };
        let (Some(gnorm), Some(glin)) = (
            &self.target_history_gate_norm,
            &self.target_history_gate_linear,
        ) else {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::Core,
                "target_history_gate",
                ORIGIN,
                "缺少 target_history_gate 层",
            ));
        };
        let (batch, t_fut, d) = future_repr
            .dims3()
            .map_err(|e| tensor_err(ORIGIN, "target_history_gate", e))?;
        let ctx_exp = target_ctx
            .unsqueeze(1)
            .and_then(|t| t.broadcast_as((batch, t_fut, d)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(ORIGIN, "target_history_gate.expand", e))?;
        let gate_in = Tensor::cat(&[future_repr, &ctx_exp], 2)
            .map_err(|e| tensor_err(ORIGIN, "target_history_gate.cat", e))?;
        let normed = gnorm.forward(&gate_in, ORIGIN, "target_history_gate.0")?;
        let delta = glin
            .forward(&normed, ORIGIN, "target_history_gate.1")?
            .tanh()
            .map_err(|e| tensor_err(ORIGIN, "target_history_gate.tanh", e))?;
        future_repr
            .add(&delta)
            .map_err(|e| tensor_err(ORIGIN, "target_history_gate.add", e))
    }

    fn apply_main_residual_baseline(
        &self,
        future_delta: &Tensor,
        y_baseline: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor), FutureCvWorldError> {
        let Some(yb) = y_baseline else {
            return Ok((future_delta.clone(), future_delta.clone()));
        };
        check_finite_f32(yb, ORIGIN, "y_baseline")?;
        if yb.dims() != future_delta.dims() {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "y_baseline",
                ORIGIN,
                "baseline_shape_mismatch",
            ));
        }
        let direct_output = yb
            .add(future_delta)
            .map_err(|e| tensor_err(ORIGIN, "direct_output", e))?;
        match self.main_output_mode {
            MainOutputMode::Direct => Ok((direct_output.clone(), direct_output)),
            MainOutputMode::Residual => {
                let scaled = future_delta
                    .affine(self.config.main_residual_scale, 0.0)
                    .map_err(|e| tensor_err(ORIGIN, "residual_scale", e))?;
                let res_out = yb
                    .add(&scaled)
                    .map_err(|e| tensor_err(ORIGIN, "residual_output", e))?;
                Ok((res_out, direct_output))
            }
            MainOutputMode::Hybrid => {
                let scaled = future_delta
                    .affine(self.config.main_residual_scale, 0.0)
                    .map_err(|e| tensor_err(ORIGIN, "hybrid_residual_scale", e))?;
                let residual_output = yb
                    .add(&scaled)
                    .map_err(|e| tensor_err(ORIGIN, "hybrid_residual_output", e))?;
                let blend = self.config.hybrid_direct_residual_blend;
                if blend <= 0.0 {
                    return Ok((residual_output, direct_output));
                }
                let lhs = residual_output
                    .affine(1.0 - blend, 0.0)
                    .map_err(|e| tensor_err(ORIGIN, "hybrid_lhs", e))?;
                let rhs = direct_output
                    .affine(blend, 0.0)
                    .map_err(|e| tensor_err(ORIGIN, "hybrid_rhs", e))?;
                let blended = lhs
                    .add(&rhs)
                    .map_err(|e| tensor_err(ORIGIN, "hybrid_blend", e))?;
                Ok((blended, direct_output))
            }
        }
    }

    fn pool_quality_horizon(
        &self,
        fused_repr: &Tensor,
        quality_context: &Tensor,
    ) -> Result<Tensor, FutureCvWorldError> {
        let (batch, t_fut, d) = fused_repr
            .dims3()
            .map_err(|e| tensor_err(ORIGIN, "quality_pool", e))?;
        let chunk_size = t_fut.div_ceil(self.quality_horizon_steps).max(1);
        let mut chunks = Vec::new();
        let mut start = 0usize;
        while start < t_fut {
            let len = chunk_size.min(t_fut - start);
            let mean_chunk = fused_repr
                .narrow(1, start, len)
                .and_then(|c| c.mean(1))
                .map_err(|e| tensor_err(ORIGIN, "quality_pool.chunk", e))?;
            chunks.push(mean_chunk);
            start += len;
        }
        let pooled =
            Tensor::stack(&chunks, 1).map_err(|e| tensor_err(ORIGIN, "quality_pool.stack", e))?;
        let h_steps = pooled
            .dim(1)
            .map_err(|e| tensor_err(ORIGIN, "quality_pool.steps", e))?;
        let q_exp = quality_context
            .unsqueeze(1)
            .and_then(|t| t.broadcast_as((batch, h_steps, d)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(ORIGIN, "quality_pool.q", e))?;
        let q_in = Tensor::cat(&[&pooled, &q_exp], 2)
            .map_err(|e| tensor_err(ORIGIN, "quality_pool.cat", e))?;
        let two_d = d.checked_mul(2).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "d_model",
                ORIGIN,
                "质量头输入维度溢出",
            )
        })?;
        let bh = batch.checked_mul(h_steps).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "quality_pool",
                ORIGIN,
                "质量头批次展开溢出",
            )
        })?;
        let flat = q_in
            .reshape((bh, two_d))
            .map_err(|e| tensor_err(ORIGIN, "quality_head.reshape_in", e))?;
        let h0 = self
            .quality_head_0
            .forward(&flat, ORIGIN, "quality_head.0")?;
        let h1 = self
            .quality_head_1
            .forward(&h0, ORIGIN, "quality_head.1")?
            .gelu_erf()
            .map_err(|e| tensor_err(ORIGIN, "quality_head.2", e))?;
        let out_flat = self.quality_head_3.forward(&h1, ORIGIN, "quality_head.3")?;
        out_flat
            .reshape((batch, h_steps, 1))
            .map_err(|e| tensor_err(ORIGIN, "quality_head.reshape_out", e))
    }

    fn forward_impl(
        &self,
        x_hist: &Tensor,
        quality_ctx: &Tensor,
        future_cv: &Tensor,
        y_baseline: Option<&Tensor>,
        y_history: Option<&Tensor>,
        ood_mut: Option<&mut OODHead>,
        training: bool,
    ) -> Result<FutureCVCondMambaMoEWorldOutput, FutureCvWorldError> {
        check_finite_f32(x_hist, ORIGIN, "x_hist")?;
        check_finite_f32(quality_ctx, ORIGIN, "quality_ctx")?;
        check_finite_f32(future_cv, ORIGIN, "future_cv")?;

        let (b_hist, t_hist, f_hist) = x_hist
            .dims3()
            .map_err(|e| tensor_err(ORIGIN, "x_hist", e))?;
        let (b_q, f_q) = quality_ctx
            .dims2()
            .map_err(|e| tensor_err(ORIGIN, "quality_ctx", e))?;
        let (b_fut, t_fut, f_fut) = future_cv
            .dims3()
            .map_err(|e| tensor_err(ORIGIN, "future_cv", e))?;

        if b_hist == 0
            || t_hist == 0
            || t_fut == 0
            || b_q != b_hist
            || b_fut != b_hist
            || f_hist != self.config.n_hist_features
            || f_q != self.config.n_quality_features
            || f_fut != self.config.n_future_cv_features
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "inputs",
                ORIGIN,
                "x_hist、quality_ctx 或 future_cv 形状与配置不符",
            ));
        }

        let quality_context = self.encode_quality_context(quality_ctx)?;
        let history_proj_out = self.history_proj.forward(x_hist, ORIGIN, "history_proj")?;
        let history_repr = self.apply_history_conditioning(&history_proj_out, &quality_context)?;

        let mut future_repr = self
            .future_cv_proj
            .forward(future_cv, ORIGIN, "future_cv_proj")?;
        if t_fut <= self.config.pred_len {
            let pos = self
                .future_pos_embedding
                .narrow(1, 0, t_fut)
                .map_err(|e| tensor_err(ORIGIN, "future_pos_embedding", e))?;
            future_repr = future_repr
                .broadcast_add(&pos)
                .map_err(|e| tensor_err(ORIGIN, "future_pos_embedding", e))?;
        }
        future_repr = self.apply_target_history_conditioning(&future_repr, y_history, b_hist)?;
        if let Some(fmix) = &self.future_sequence_mixer {
            future_repr = fmix.forward(&future_repr, ORIGIN, "future_sequence_mixer")?;
        }
        future_repr = self.apply_future_context_gate(&future_repr, &quality_context)?;

        let mut summaries = Vec::with_capacity(self.blocks.len());
        let mut balance_losses = Vec::with_capacity(self.blocks.len());
        for (idx, block) in self.blocks.iter().enumerate() {
            let (next_x, summary, bal) = block.forward(
                &future_repr,
                &history_repr,
                &summaries,
                &format!("blocks.{idx}"),
            )?;
            future_repr = next_x;
            summaries.push(summary);
            balance_losses.push(bal);
        }

        let h0 = self
            .output_head_0
            .forward(&future_repr, ORIGIN, "output_head.0")?;
        let h1 = self
            .output_head_1
            .forward(&h0, ORIGIN, "output_head.1")?
            .gelu_erf()
            .map_err(|e| tensor_err(ORIGIN, "output_head.2", e))?;
        let future_delta = self.output_head_3.forward(&h1, ORIGIN, "output_head.3")?;

        let (y_main, main_direct_output) =
            self.apply_main_residual_baseline(&future_delta, y_baseline)?;
        let y_quality = self.pool_quality_horizon(&future_repr, &quality_context)?;

        let support_limit = self.config.future_cv_support_zscore_limit.max(1e-6);
        let future_cv_support_violation = future_cv
            .abs()
            .and_then(|t| t.affine(1.0, -support_limit))
            .and_then(|t| t.relu())
            .map_err(|e| tensor_err(ORIGIN, "future_cv_support_violation", e))?;

        let latent_limit = self.config.latent_support_norm_limit.max(1e-6);
        let inv_sqrt_d = 1.0 / (self.config.d_model as f64).sqrt();
        let latent_support_violation = future_repr
            .sqr()
            .and_then(|t| t.sum_keepdim(2))
            .and_then(|t| t.sqrt())
            .and_then(|t| t.affine(inv_sqrt_d, -latent_limit))
            .and_then(|t| t.relu())
            .map_err(|e| tensor_err(ORIGIN, "latent_support_violation", e))?;

        let moe_balance_loss = if balance_losses.is_empty() {
            None
        } else {
            let refs: Vec<&Tensor> = balance_losses.iter().collect();
            Some(
                Tensor::stack(&refs, 0)
                    .and_then(|t| t.mean(0))
                    .map_err(|e| tensor_err(ORIGIN, "moe_balance_loss", e))?,
            )
        };

        let (ood_embedding, ood_distance) = match ood_mut {
            Some(ood) => {
                let hist_emb = history_repr
                    .mean(1)
                    .map_err(|e| tensor_err(ORIGIN, "ood.hist_emb", e))?;
                let act_emb = future_repr
                    .mean(1)
                    .map_err(|e| tensor_err(ORIGIN, "ood.act_emb", e))?;
                let (z_ood, d_ood) = ood
                    .forward(&hist_emb, &act_emb, training, training, ORIGIN)
                    .map_err(FutureCvWorldError::from)?;
                (Some(z_ood), Some(d_ood))
            }
            None => match &self.ood_head {
                Some(ood) => {
                    let mut ood_eval = ood.clone();
                    let hist_emb = history_repr
                        .mean(1)
                        .map_err(|e| tensor_err(ORIGIN, "ood.hist_emb", e))?;
                    let act_emb = future_repr
                        .mean(1)
                        .map_err(|e| tensor_err(ORIGIN, "ood.act_emb", e))?;
                    let (z_ood, d_ood) = ood_eval
                        .forward(&hist_emb, &act_emb, false, false, ORIGIN)
                        .map_err(FutureCvWorldError::from)?;
                    (Some(z_ood), Some(d_ood))
                }
                None => (None, None),
            },
        };

        let (nll_mu, nll_log_sigma_sq) = match &self.nll_head {
            Some(nll) => {
                let (mu, lv) = nll
                    .forward(&future_repr, ORIGIN)
                    .map_err(FutureCvWorldError::from)?;
                (Some(mu), Some(lv))
            }
            None => (None, None),
        };

        Ok(FutureCVCondMambaMoEWorldOutput {
            y_main,
            y_quality: y_quality.clone(),
            main_delta_output: future_delta,
            main_direct_output,
            quality_delta_output: y_quality,
            future_cv_support_violation,
            latent_support_violation,
            moe_balance_loss,
            ood_embedding,
            ood_distance,
            nll_mu,
            nll_log_sigma_sq,
        })
    }

    /// 评估模式前向（不修改 `ood_head` Welford 缓冲）。
    pub fn forward(
        &self,
        x_hist: &Tensor,
        quality_ctx: &Tensor,
        future_cv: &Tensor,
        y_baseline: Option<&Tensor>,
        y_history: Option<&Tensor>,
    ) -> Result<FutureCVCondMambaMoEWorldOutput, FutureCvWorldError> {
        self.forward_impl(
            x_hist,
            quality_ctx,
            future_cv,
            y_baseline,
            y_history,
            None,
            false,
        )
    }

    /// 评估模式前向别名（与 `forward` 等价）。
    pub fn forward_eval(
        &self,
        x_hist: &Tensor,
        quality_ctx: &Tensor,
        future_cv: &Tensor,
        y_baseline: Option<&Tensor>,
        y_history: Option<&Tensor>,
    ) -> Result<FutureCVCondMambaMoEWorldOutput, FutureCvWorldError> {
        self.forward(x_hist, quality_ctx, future_cv, y_baseline, y_history)
    }

    /// 支持训练期更新 `ood_head` Welford 统计缓冲的前向接口。
    pub fn forward_mut(
        &mut self,
        x_hist: &Tensor,
        quality_ctx: &Tensor,
        future_cv: &Tensor,
        y_baseline: Option<&Tensor>,
        y_history: Option<&Tensor>,
        training: bool,
    ) -> Result<FutureCVCondMambaMoEWorldOutput, FutureCvWorldError> {
        let mut ood_opt = self.ood_head.take();
        let res = self.forward_impl(
            x_hist,
            quality_ctx,
            future_cv,
            y_baseline,
            y_history,
            ood_opt.as_mut(),
            training,
        );
        self.ood_head = ood_opt;
        res
    }

    /// 响应能力判定：配置与输入/输出投影权重均未将候选 `future_cv` 支路清零时才允许声明 `Respond`。
    pub fn is_responsive_config(&self) -> bool {
        let scale_active = match self.main_output_mode {
            MainOutputMode::Direct => true,
            MainOutputMode::Residual => self.config.main_residual_scale != 0.0,
            MainOutputMode::Hybrid => {
                self.config.main_residual_scale != 0.0
                    || self.config.hybrid_direct_residual_blend > 0.0
            }
        };
        scale_active
            && tensor_has_nonzero_f32(&self.future_cv_proj.weight)
            && tensor_has_nonzero_f32(&self.output_head_3.weight)
    }

    pub fn can_respond(&self) -> bool {
        self.is_responsive_config()
    }

    pub fn require_respond(&self) -> Result<&dyn Respond, FutureCvError> {
        if !self.can_respond() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::UnsupportedCapability,
                "Respond",
                ORIGIN,
                "当前配置或权重未证实对 future_cv 敏感，禁止声明 Respond",
            ));
        }
        Ok(self)
    }

    /// 包装为统一 `FutureCvOutput`（本模型始终输出 `(y_main, y_quality)` 双头，不受 `world_model_stage` 切换为单头）。
    pub fn forward_contract_output(
        &self,
        inputs: &FutureCvInputs<'_>,
    ) -> Result<FutureCvOutput, FutureCvWorldError> {
        let out = self.forward(
            inputs.x_hist,
            inputs.quality_ctx,
            inputs.future_cv,
            inputs.y_baseline,
            inputs.y_history,
        )?;
        Ok(FutureCvOutput::Joint {
            y_main: out.y_main,
            y_quality: out.y_quality,
            aux: Some(FutureCvAux {
                main_delta_output: out.main_delta_output,
                main_direct_output: out.main_direct_output,
            }),
        })
    }
}

impl FutureCvWorldModel for FutureCVCondMambaMoEWorld {
    fn id(&self) -> &'static str {
        FUTURE_CV_COND_MAMBA_MOE_WORLD_ID
    }

    fn task(&self) -> &str {
        &self.config.task_name
    }

    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        self.history_proj.insert_params("history_proj", &mut out);
        self.future_cv_proj
            .insert_params("future_cv_proj", &mut out);
        if let Some(fmix) = &self.future_sequence_mixer {
            fmix.insert_params("future_sequence_mixer.mixer", &mut out);
        }
        if let Some(proj) = &self.target_history_proj {
            proj.insert_params("target_history_proj", &mut out);
        }
        if let Some(gru) = &self.target_history_gru {
            gru.insert_params("target_history_gru", &mut out);
        }
        if let Some(gnorm) = &self.target_history_gate_norm {
            gnorm.insert_params("target_history_gate.0", &mut out);
        }
        if let Some(glin) = &self.target_history_gate_linear {
            glin.insert_params("target_history_gate.1", &mut out);
        }
        out.insert(
            "future_pos_embedding".to_owned(),
            self.future_pos_embedding.clone(),
        );
        self.quality_proj_0
            .insert_params("quality_proj.0", &mut out);
        self.quality_proj_2
            .insert_params("quality_proj.2", &mut out);
        self.history_film.insert_params("history_film", &mut out);
        self.future_context_gate
            .insert_params("future_context_gate", &mut out);
        for (i, blk) in self.blocks.iter().enumerate() {
            blk.insert_params(&format!("blocks.{i}"), &mut out);
        }
        self.output_head_0.insert_params("output_head.0", &mut out);
        self.output_head_1.insert_params("output_head.1", &mut out);
        self.output_head_3.insert_params("output_head.3", &mut out);
        self.quality_head_0
            .insert_params("quality_head.0", &mut out);
        self.quality_head_1
            .insert_params("quality_head.1", &mut out);
        self.quality_head_3
            .insert_params("quality_head.3", &mut out);
        if let Some(ood) = &self.ood_head {
            ood.insert_params("ood_head", &mut out);
        }
        if let Some(nll) = &self.nll_head {
            nll.insert_params("nll_head", &mut out);
        }
        out
    }

    fn f32_buffers(&self) -> Result<NamedTensors, FutureCvWorldError> {
        let mut out = NamedTensors::new();
        if let Some(ood) = &self.ood_head {
            ood.insert_f32_buffers("ood_head", &mut out);
        }
        Ok(out)
    }

    fn i64_buffers(&self) -> BTreeMap<String, i64> {
        let mut out = BTreeMap::new();
        if let Some(ood) = &self.ood_head {
            ood.insert_i64_buffers("ood_head", &mut out);
        }
        out
    }

    fn config_json(&self) -> Result<Value, FutureCvWorldError> {
        serde_json::to_value(&self.config).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "config",
                ORIGIN,
                "FutureCVCondMambaMoEWorld 配置序列化失败",
            )
        })
    }
}

impl Respond for FutureCVCondMambaMoEWorld {
    fn respond_forward(
        &self,
        inputs: &FutureCvInputs<'_>,
    ) -> Result<FutureCvOutput, FutureCvError> {
        if !self.can_respond() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::UnsupportedCapability,
                "Respond",
                ORIGIN,
                "当前配置或权重未证实对 future_cv 敏感，禁止调用 Respond",
            ));
        }
        self.forward_contract_output(inputs)
            .map_err(to_future_cv_err)
    }
}
