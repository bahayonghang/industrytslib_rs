//! `FutureCVDirectFusionWorldModel` 纯 Rust CPU `f32` 实现（#26，4.0.1-cpu-9，`mamba_ssm_used=false`）。
//!
//! 精确对齐上游 `FutureCVDirectFusionWorldModel.py`：
//! - 历史编码：`RevIN(affine=true) -> Linear -> 1-layer GRU -> last step -> LayerNorm`；
//! - 低频 FiLM：`MLP(quality_ctx) -> (gamma, beta)`，对池化历史表征做 `z * (1 + tanh(gamma)) + beta`；
//! - 未来 CV 编码：`RevIN(affine=true) -> Linear -> + cv_pe -> 1-layer GRU`；
//! - 变量轴融合：逐预测步拼接 `[z_cv, z_hist_lf, z_hist_lf]`，经 `fusion` MLP、`_MLPBlock` 与单层 `horizon_attn`；
//! - 双头与直连跳接：`mv_kpi_head`（`c_out - 1` 通道）、`fcao_head`（1 通道）及可选 `cv_skip(future_cv)` 旁路；
//! - `direct` / `hybrid` 基线残差融合与 `fcao_alias_from_main` 末通道别名输出。

use std::collections::BTreeSet;

use candle_core::Tensor;
use its_nn::revin::RevIN;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::future_cv::{
    FutureCvAux, FutureCvError, FutureCvErrorKind, FutureCvInputs, FutureCvOutput, Respond,
};

use super::package::{decode_future_cv_world_safetensors, encode_future_cv_world_safetensors};
use super::shared::{FcvGru, FcvLayerNorm, FcvLinear, MultiheadAttention};
use super::{
    FUTURE_CV_DIRECT_FUSION_WORLD_MODEL_ID, FutureCvInitSpec, FutureCvWorldError,
    FutureCvWorldErrorKind, FutureCvWorldModel, NamedTensors, check_dropout_zero, check_exact_keys,
    check_finite_f32, fcao_alias_from_main, require_f32, tensor_err, tensor_has_nonzero_f32,
};

const ORIGIN: &str = FUTURE_CV_DIRECT_FUSION_WORLD_MODEL_ID;
const NORM_EPS: f64 = 1e-5;

fn default_task_name() -> String {
    "long_term_forecast".to_owned()
}
fn default_c_out() -> usize {
    10
}
fn default_d_model() -> usize {
    64
}
fn default_n_heads() -> usize {
    4
}
fn default_main_residual_scale() -> f64 {
    1.0
}
fn default_main_output_mode() -> String {
    "direct".to_owned()
}
fn default_enable_cv_skip() -> bool {
    true
}
fn default_cv_skip_init() -> String {
    "default".to_owned()
}

/// `FutureCVDirectFusionWorldModel` 配置（严格拒绝未知字段）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default = "default_task_name")]
    pub task_name: String,
    pub n_hist_features: usize,
    pub n_future_cv_features: usize,
    pub n_quality_features: usize,
    pub pred_len: usize,
    #[serde(default = "default_c_out")]
    pub c_out: usize,
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    #[serde(default)]
    pub dropout: f64,
    #[serde(default = "default_n_heads")]
    pub n_heads: usize,
    #[serde(default = "default_main_residual_scale")]
    pub main_residual_scale: f64,
    #[serde(default = "default_main_output_mode")]
    pub main_output_mode: String,
    #[serde(default)]
    pub hybrid_direct_residual_blend: f64,
    #[serde(default = "default_enable_cv_skip")]
    pub enable_cv_skip: bool,
    #[serde(default = "default_cv_skip_init")]
    pub cv_skip_init: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_model_stage: Option<String>,
}

impl Config {
    pub fn normalized_main_output_mode(&self) -> Result<&'static str, FutureCvWorldError> {
        let trimmed = self.main_output_mode.trim().to_ascii_lowercase();
        let mode = if trimmed.is_empty() {
            "direct"
        } else {
            trimmed.as_str()
        };
        match mode {
            "direct" => Ok("direct"),
            "hybrid" => Ok("hybrid"),
            _ => Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "main_output_mode",
                ORIGIN,
                "invalid_main_output_mode",
            )),
        }
    }

    pub fn normalized_cv_skip_init(&self) -> Result<&'static str, FutureCvWorldError> {
        let trimmed = self.cv_skip_init.trim().to_ascii_lowercase();
        match trimmed.as_str() {
            "default" => Ok("default"),
            "zeros" => Ok("zeros"),
            _ => Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "cv_skip_init",
                ORIGIN,
                "invalid_cv_skip_init",
            )),
        }
    }

    pub fn resolved_n_heads(&self) -> usize {
        if self.d_model == 0 {
            return 1;
        }
        let mut h = self.n_heads;
        while h > 1 && !self.d_model.is_multiple_of(h) {
            h -= 1;
        }
        h.max(1)
    }

    pub fn validate(&self) -> Result<(), FutureCvWorldError> {
        if !matches!(
            self.task_name.as_str(),
            "long_term_forecast" | "short_term_forecast"
        ) {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::UnsupportedTask,
                "task_name",
                ORIGIN,
                "FutureCVDirectFusionWorldModel 仅支持预测任务",
            ));
        }
        if self.n_hist_features == 0
            || self.n_future_cv_features == 0
            || self.n_quality_features == 0
            || self.pred_len == 0
            || self.d_model == 0
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "dimensions",
                ORIGIN,
                "特征维度、预测长度与模型宽度须为正整数",
            ));
        }
        if self.c_out < 2 {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "c_out",
                ORIGIN,
                "FutureCVDirectFusionWorldModel 要求 c_out >= 2",
            ));
        }
        let _ = self
            .d_model
            .checked_mul(3)
            .and_then(|_| self.d_model.checked_add(self.n_future_cv_features))
            .and_then(|_| self.d_model.checked_add(1))
            .ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "d_model",
                    ORIGIN,
                    "隐藏维度计算溢出",
                )
            })?;
        check_dropout_zero(self.dropout, ORIGIN)?;
        if !self.main_residual_scale.is_finite() {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "main_residual_scale",
                ORIGIN,
                "main_residual_scale 须为有限浮点数",
            ));
        }
        let _ = self.normalized_main_output_mode()?;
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
        if self.enable_cv_skip {
            let _ = self.normalized_cv_skip_init()?;
        }
        Ok(())
    }

    fn lf_hidden(&self) -> usize {
        self.d_model.saturating_mul(2).max(32)
    }

    fn mv_kpi_hidden(&self) -> usize {
        self.d_model.saturating_mul(2).max(32)
    }

    fn fcao_hidden(&self) -> usize {
        self.d_model.max(32)
    }
}

/// `FutureCVDirectFusionWorldModel` 前向输出（含训练诊断辅助张量）。
#[derive(Clone, Debug)]
pub struct Output {
    pub y_main: Tensor,
    pub y_fcao_alias: Tensor,
    pub main_delta_output: Tensor,
    pub main_direct_output: Tensor,
}

/// `FutureCVDirectFusionWorldModel` 纯 Rust CPU 实现。
#[derive(Clone, Debug)]
pub struct FutureCVDirectFusionWorldModel {
    pub config: Config,
    hist_revin: RevIN,
    hist_proj: FcvLinear,
    hist_gru: FcvGru,
    hist_pool_norm: FcvLayerNorm,
    lf_film_0: FcvLinear,
    lf_film_2: FcvLinear,
    cv_revin: RevIN,
    cv_proj: FcvLinear,
    cv_pe: Tensor,
    cv_gru: FcvGru,
    fusion_norm: FcvLayerNorm,
    fusion_fc1: FcvLinear,
    fusion_fc2: FcvLinear,
    fusion_block_norm: FcvLayerNorm,
    fusion_block_fc1: FcvLinear,
    fusion_block_fc2: FcvLinear,
    horizon_attn: MultiheadAttention,
    horizon_attn_norm: FcvLayerNorm,
    cv_skip: Option<FcvLinear>,
    mv_kpi_norm: FcvLayerNorm,
    mv_kpi_fc1: FcvLinear,
    mv_kpi_fc2: FcvLinear,
    fcao_norm: FcvLayerNorm,
    fcao_fc1: FcvLinear,
    fcao_fc2: FcvLinear,
}

impl FutureCVDirectFusionWorldModel {
    pub fn expected_param_keys(cfg: &Config) -> Result<BTreeSet<String>, FutureCvWorldError> {
        cfg.validate()?;
        let mut keys = BTreeSet::new();
        keys.insert("hist_revin.affine_weight".to_owned());
        keys.insert("hist_revin.affine_bias".to_owned());
        FcvLinear::add_keys("hist_proj", &mut keys);
        FcvGru::add_keys("hist_gru", &mut keys);
        FcvLayerNorm::add_keys("hist_pool_norm", &mut keys);
        FcvLinear::add_keys("lf_film.0", &mut keys);
        FcvLinear::add_keys("lf_film.2", &mut keys);
        keys.insert("cv_revin.affine_weight".to_owned());
        keys.insert("cv_revin.affine_bias".to_owned());
        FcvLinear::add_keys("cv_proj", &mut keys);
        keys.insert("cv_pe".to_owned());
        FcvGru::add_keys("cv_gru", &mut keys);
        FcvLayerNorm::add_keys("fusion.0", &mut keys);
        FcvLinear::add_keys("fusion.1", &mut keys);
        FcvLinear::add_keys("fusion.4", &mut keys);
        FcvLayerNorm::add_keys("fusion_block.norm", &mut keys);
        FcvLinear::add_keys("fusion_block.fc1", &mut keys);
        FcvLinear::add_keys("fusion_block.fc2", &mut keys);
        MultiheadAttention::add_keys("horizon_attn", &mut keys);
        FcvLayerNorm::add_keys("horizon_attn_norm", &mut keys);
        if cfg.enable_cv_skip {
            FcvLinear::add_keys("cv_skip", &mut keys);
        }
        FcvLayerNorm::add_keys("mv_kpi_head.0", &mut keys);
        FcvLinear::add_keys("mv_kpi_head.1", &mut keys);
        FcvLinear::add_keys("mv_kpi_head.4", &mut keys);
        FcvLayerNorm::add_keys("fcao_head.0", &mut keys);
        FcvLinear::add_keys("fcao_head.1", &mut keys);
        FcvLinear::add_keys("fcao_head.4", &mut keys);
        Ok(keys)
    }

    pub fn expected_f32_buffer_keys(cfg: &Config) -> Result<BTreeSet<String>, FutureCvWorldError> {
        cfg.validate()?;
        Ok(BTreeSet::new())
    }

    pub fn init(
        cfg: Config,
        spec: &FutureCvInitSpec,
        seed: u64,
    ) -> Result<Self, FutureCvWorldError> {
        cfg.validate()?;
        spec.validate(ORIGIN)?;
        let d = cfg.d_model;
        let lf_h = cfg.lf_hidden();
        let fusion_in = d * 3;
        let fusion_h = d * 2;
        let mv_in = d + cfg.n_future_cv_features;
        let mv_h = cfg.mv_kpi_hidden();
        let fcao_in = d + 1;
        let fcao_h = cfg.fcao_hidden();

        let mut params = NamedTensors::new();
        params.insert(
            "hist_revin.affine_weight".to_owned(),
            spec.gen_tensor(
                seed,
                "hist_revin.affine_weight",
                &[cfg.n_hist_features],
                ORIGIN,
            )?,
        );
        params.insert(
            "hist_revin.affine_bias".to_owned(),
            spec.gen_tensor(
                seed,
                "hist_revin.affine_bias",
                &[cfg.n_hist_features],
                ORIGIN,
            )?,
        );
        FcvLinear::init_params(
            spec,
            seed,
            "hist_proj",
            cfg.n_hist_features,
            d,
            &mut params,
            ORIGIN,
        )?;
        FcvGru::init_params(spec, seed, "hist_gru", d, d, &mut params, ORIGIN)?;
        FcvLayerNorm::init_params(spec, seed, "hist_pool_norm", d, &mut params, ORIGIN)?;

        FcvLinear::init_params(
            spec,
            seed,
            "lf_film.0",
            cfg.n_quality_features,
            lf_h,
            &mut params,
            ORIGIN,
        )?;
        FcvLinear::init_params(spec, seed, "lf_film.2", lf_h, d * 2, &mut params, ORIGIN)?;

        params.insert(
            "cv_revin.affine_weight".to_owned(),
            spec.gen_tensor(
                seed,
                "cv_revin.affine_weight",
                &[cfg.n_future_cv_features],
                ORIGIN,
            )?,
        );
        params.insert(
            "cv_revin.affine_bias".to_owned(),
            spec.gen_tensor(
                seed,
                "cv_revin.affine_bias",
                &[cfg.n_future_cv_features],
                ORIGIN,
            )?,
        );
        FcvLinear::init_params(
            spec,
            seed,
            "cv_proj",
            cfg.n_future_cv_features,
            d,
            &mut params,
            ORIGIN,
        )?;
        params.insert(
            "cv_pe".to_owned(),
            spec.gen_tensor(seed, "cv_pe", &[1, cfg.pred_len, d], ORIGIN)?,
        );
        FcvGru::init_params(spec, seed, "cv_gru", d, d, &mut params, ORIGIN)?;

        FcvLayerNorm::init_params(spec, seed, "fusion.0", fusion_in, &mut params, ORIGIN)?;
        FcvLinear::init_params(
            spec,
            seed,
            "fusion.1",
            fusion_in,
            fusion_h,
            &mut params,
            ORIGIN,
        )?;
        FcvLinear::init_params(spec, seed, "fusion.4", fusion_h, d, &mut params, ORIGIN)?;

        FcvLayerNorm::init_params(spec, seed, "fusion_block.norm", d, &mut params, ORIGIN)?;
        FcvLinear::init_params(
            spec,
            seed,
            "fusion_block.fc1",
            d,
            fusion_h,
            &mut params,
            ORIGIN,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            "fusion_block.fc2",
            fusion_h,
            d,
            &mut params,
            ORIGIN,
        )?;

        MultiheadAttention::init_params(spec, seed, "horizon_attn", d, &mut params, ORIGIN)?;
        FcvLayerNorm::init_params(spec, seed, "horizon_attn_norm", d, &mut params, ORIGIN)?;

        if cfg.enable_cv_skip {
            if cfg.normalized_cv_skip_init()? == "zeros" {
                FcvLinear::init_zeros(
                    "cv_skip",
                    cfg.n_future_cv_features,
                    cfg.c_out,
                    &mut params,
                    ORIGIN,
                )?;
            } else {
                FcvLinear::init_params(
                    spec,
                    seed,
                    "cv_skip",
                    cfg.n_future_cv_features,
                    cfg.c_out,
                    &mut params,
                    ORIGIN,
                )?;
            }
        }

        FcvLayerNorm::init_params(spec, seed, "mv_kpi_head.0", mv_in, &mut params, ORIGIN)?;
        FcvLinear::init_params(
            spec,
            seed,
            "mv_kpi_head.1",
            mv_in,
            mv_h,
            &mut params,
            ORIGIN,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            "mv_kpi_head.4",
            mv_h,
            cfg.c_out - 1,
            &mut params,
            ORIGIN,
        )?;

        FcvLayerNorm::init_params(spec, seed, "fcao_head.0", fcao_in, &mut params, ORIGIN)?;
        FcvLinear::init_params(
            spec,
            seed,
            "fcao_head.1",
            fcao_in,
            fcao_h,
            &mut params,
            ORIGIN,
        )?;
        FcvLinear::init_params(spec, seed, "fcao_head.4", fcao_h, 1, &mut params, ORIGIN)?;

        Self::from_named(cfg, &params)
    }

    pub fn from_named(cfg: Config, params: &NamedTensors) -> Result<Self, FutureCvWorldError> {
        let empty = NamedTensors::new();
        Self::from_named_and_buffers(cfg, params, &empty)
    }

    pub fn from_named_and_buffers(
        cfg: Config,
        params: &NamedTensors,
        buffers: &NamedTensors,
    ) -> Result<Self, FutureCvWorldError> {
        cfg.validate()?;
        let expected_params = Self::expected_param_keys(&cfg)?;
        let expected_bufs = Self::expected_f32_buffer_keys(&cfg)?;
        check_exact_keys(params, &expected_params, ORIGIN, "参数")?;
        check_exact_keys(buffers, &expected_bufs, ORIGIN, "缓冲")?;
        for (k, t) in params {
            check_finite_f32(t, ORIGIN, k)?;
        }

        let d = cfg.d_model;
        let lf_h = cfg.lf_hidden();
        let fusion_in = d * 3;
        let fusion_h = d * 2;
        let mv_in = d + cfg.n_future_cv_features;
        let mv_h = cfg.mv_kpi_hidden();
        let fcao_in = d + 1;
        let fcao_h = cfg.fcao_hidden();
        let n_heads = cfg.resolved_n_heads();

        let hist_revin = RevIN {
            num_features: cfg.n_hist_features,
            eps: NORM_EPS,
            subtract_last: false,
            affine_weight: Some(require_f32(
                params,
                "hist_revin.affine_weight",
                &[cfg.n_hist_features],
                ORIGIN,
            )?),
            affine_bias: Some(require_f32(
                params,
                "hist_revin.affine_bias",
                &[cfg.n_hist_features],
                ORIGIN,
            )?),
        };
        let hist_proj = FcvLinear::from_named("hist_proj", cfg.n_hist_features, d, params, ORIGIN)?;
        let hist_gru = FcvGru::from_named("hist_gru", d, d, params, ORIGIN)?;
        let hist_pool_norm =
            FcvLayerNorm::from_named("hist_pool_norm", d, NORM_EPS, params, ORIGIN)?;

        let lf_film_0 =
            FcvLinear::from_named("lf_film.0", cfg.n_quality_features, lf_h, params, ORIGIN)?;
        let lf_film_2 = FcvLinear::from_named("lf_film.2", lf_h, d * 2, params, ORIGIN)?;

        let cv_revin = RevIN {
            num_features: cfg.n_future_cv_features,
            eps: NORM_EPS,
            subtract_last: false,
            affine_weight: Some(require_f32(
                params,
                "cv_revin.affine_weight",
                &[cfg.n_future_cv_features],
                ORIGIN,
            )?),
            affine_bias: Some(require_f32(
                params,
                "cv_revin.affine_bias",
                &[cfg.n_future_cv_features],
                ORIGIN,
            )?),
        };
        let cv_proj =
            FcvLinear::from_named("cv_proj", cfg.n_future_cv_features, d, params, ORIGIN)?;
        let cv_pe = require_f32(params, "cv_pe", &[1, cfg.pred_len, d], ORIGIN)?;
        let cv_gru = FcvGru::from_named("cv_gru", d, d, params, ORIGIN)?;

        let fusion_norm =
            FcvLayerNorm::from_named("fusion.0", fusion_in, NORM_EPS, params, ORIGIN)?;
        let fusion_fc1 = FcvLinear::from_named("fusion.1", fusion_in, fusion_h, params, ORIGIN)?;
        let fusion_fc2 = FcvLinear::from_named("fusion.4", fusion_h, d, params, ORIGIN)?;

        let fusion_block_norm =
            FcvLayerNorm::from_named("fusion_block.norm", d, NORM_EPS, params, ORIGIN)?;
        let fusion_block_fc1 =
            FcvLinear::from_named("fusion_block.fc1", d, fusion_h, params, ORIGIN)?;
        let fusion_block_fc2 =
            FcvLinear::from_named("fusion_block.fc2", fusion_h, d, params, ORIGIN)?;

        let horizon_attn =
            MultiheadAttention::from_named("horizon_attn", d, n_heads, params, ORIGIN)?;
        let horizon_attn_norm =
            FcvLayerNorm::from_named("horizon_attn_norm", d, NORM_EPS, params, ORIGIN)?;

        let cv_skip = if cfg.enable_cv_skip {
            Some(FcvLinear::from_named(
                "cv_skip",
                cfg.n_future_cv_features,
                cfg.c_out,
                params,
                ORIGIN,
            )?)
        } else {
            None
        };

        let mv_kpi_norm =
            FcvLayerNorm::from_named("mv_kpi_head.0", mv_in, NORM_EPS, params, ORIGIN)?;
        let mv_kpi_fc1 = FcvLinear::from_named("mv_kpi_head.1", mv_in, mv_h, params, ORIGIN)?;
        let mv_kpi_fc2 =
            FcvLinear::from_named("mv_kpi_head.4", mv_h, cfg.c_out - 1, params, ORIGIN)?;

        let fcao_norm = FcvLayerNorm::from_named("fcao_head.0", fcao_in, NORM_EPS, params, ORIGIN)?;
        let fcao_fc1 = FcvLinear::from_named("fcao_head.1", fcao_in, fcao_h, params, ORIGIN)?;
        let fcao_fc2 = FcvLinear::from_named("fcao_head.4", fcao_h, 1, params, ORIGIN)?;

        Ok(Self {
            config: cfg,
            hist_revin,
            hist_proj,
            hist_gru,
            hist_pool_norm,
            lf_film_0,
            lf_film_2,
            cv_revin,
            cv_proj,
            cv_pe,
            cv_gru,
            fusion_norm,
            fusion_fc1,
            fusion_fc2,
            fusion_block_norm,
            fusion_block_fc1,
            fusion_block_fc2,
            horizon_attn,
            horizon_attn_norm,
            cv_skip,
            mv_kpi_norm,
            mv_kpi_fc1,
            mv_kpi_fc2,
            fcao_norm,
            fcao_fc1,
            fcao_fc2,
        })
    }

    pub fn rebind_vars(&self, vars: &NamedTensors) -> Result<Self, FutureCvWorldError> {
        Self::from_named(self.config.clone(), vars)
    }

    pub fn has_cv_skip(&self) -> bool {
        self.cv_skip.is_some()
    }

    pub fn cv_skip_is_zero(&self) -> Result<bool, FutureCvWorldError> {
        let Some(skip) = &self.cv_skip else {
            return Ok(false);
        };
        let w_max = skip
            .weight
            .detach()
            .contiguous()
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| tensor_err(ORIGIN, "cv_skip.weight", e))?
            .into_iter()
            .map(f32::abs)
            .fold(0.0_f32, f32::max);
        let b_max = skip
            .bias
            .detach()
            .contiguous()
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| tensor_err(ORIGIN, "cv_skip.bias", e))?
            .into_iter()
            .map(f32::abs)
            .fold(0.0_f32, f32::max);
        Ok(w_max == 0.0 && b_max == 0.0)
    }

    pub fn is_responsive_config(&self) -> bool {
        let scale_active = match self.config.normalized_main_output_mode() {
            Ok("direct") => true,
            Ok("hybrid") => {
                let blend = self.config.hybrid_direct_residual_blend;
                let eff_scale = (1.0 - blend) * self.config.main_residual_scale + blend;
                (self.config.main_residual_scale != 0.0 || blend > 0.0) && eff_scale != 0.0
            }
            _ => false,
        };
        let head_active = tensor_has_nonzero_f32(&self.mv_kpi_fc2.weight)
            || (self
                .cv_revin
                .affine_weight
                .as_ref()
                .is_none_or(tensor_has_nonzero_f32)
                && tensor_has_nonzero_f32(&self.cv_proj.weight)
                && tensor_has_nonzero_f32(&self.fcao_fc2.weight));
        let skip_active = self
            .cv_skip
            .as_ref()
            .is_some_and(|s| tensor_has_nonzero_f32(&s.weight));
        scale_active && (head_active || skip_active)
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

    pub fn input_channels(&self) -> usize {
        self.config.n_hist_features
    }

    pub fn encode_safetensors(&self) -> Result<Vec<u8>, FutureCvWorldError> {
        let params = self.named_parameters();
        let f32_bufs = self.f32_buffers()?;
        let i64_bufs = self.i64_buffers();
        encode_future_cv_world_safetensors(&params, &f32_bufs, &i64_bufs)
    }

    pub fn decode_from_safetensors(cfg: Config, bytes: &[u8]) -> Result<Self, FutureCvWorldError> {
        cfg.validate()?;
        let (f32_all, i64_bufs) = decode_future_cv_world_safetensors(bytes)?;
        if let Some(key) = i64_bufs.keys().next() {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                key.clone(),
                ORIGIN,
                "该模型不包含整数缓冲区",
            ));
        }
        Self::from_named(cfg, &f32_all)
    }

    fn encode_history(&self, x_hist: &Tensor) -> Result<Tensor, FutureCvWorldError> {
        let (h, _) = self
            .hist_revin
            .norm(x_hist)
            .map_err(|e| tensor_err(ORIGIN, "hist_revin", e))?;
        let h = self.hist_proj.forward(&h, ORIGIN, "hist_proj")?;
        let (_, z_last) = self.hist_gru.forward_seq(&h, ORIGIN, "hist_gru")?;
        self.hist_pool_norm
            .forward(&z_last, ORIGIN, "hist_pool_norm")
    }

    fn apply_lf_film(
        &self,
        z_hist_pool: &Tensor,
        quality_ctx: &Tensor,
    ) -> Result<Tensor, FutureCvWorldError> {
        let d = self.config.d_model;
        let h = self
            .lf_film_0
            .forward(quality_ctx, ORIGIN, "lf_film.0")?
            .gelu_erf()
            .map_err(|e| tensor_err(ORIGIN, "lf_film.gelu", e))?;
        let gamma_beta = self.lf_film_2.forward(&h, ORIGIN, "lf_film.2")?;
        let gamma = gamma_beta
            .narrow(1, 0, d)
            .map_err(|e| tensor_err(ORIGIN, "lf_film.gamma", e))?;
        let beta = gamma_beta
            .narrow(1, d, d)
            .map_err(|e| tensor_err(ORIGIN, "lf_film.beta", e))?;
        let scale = gamma
            .tanh()
            .and_then(|v| v.affine(1.0, 1.0))
            .map_err(|e| tensor_err(ORIGIN, "lf_film.scale", e))?;
        z_hist_pool
            .mul(&scale)
            .and_then(|v| v.add(&beta))
            .map_err(|e| tensor_err(ORIGIN, "lf_film.out", e))
    }

    fn encode_future_cv(&self, future_cv: &Tensor) -> Result<Tensor, FutureCvWorldError> {
        let (cv_norm, _) = self
            .cv_revin
            .norm(future_cv)
            .map_err(|e| tensor_err(ORIGIN, "cv_revin", e))?;
        let z_cv = self.cv_proj.forward(&cv_norm, ORIGIN, "cv_proj")?;
        let horizon = z_cv
            .dim(1)
            .map_err(|e| tensor_err(ORIGIN, "future_cv", e))?;
        let pe_slice = self
            .cv_pe
            .narrow(1, 0, horizon)
            .map_err(|e| tensor_err(ORIGIN, "cv_pe", e))?;
        let z_cv = z_cv
            .broadcast_add(&pe_slice)
            .map_err(|e| tensor_err(ORIGIN, "cv_pe_add", e))?;
        let (z_cv, _) = self.cv_gru.forward_seq(&z_cv, ORIGIN, "cv_gru")?;
        Ok(z_cv)
    }

    fn fuse(&self, z_cv: &Tensor, z_hist_lf: &Tensor) -> Result<Tensor, FutureCvWorldError> {
        let (batch, horizon, d) = z_cv.dims3().map_err(|e| tensor_err(ORIGIN, "z_cv", e))?;
        let hist_broadcast = z_hist_lf
            .unsqueeze(1)
            .and_then(|t| t.broadcast_as((batch, horizon, d)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(ORIGIN, "hist_broadcast", e))?;
        let fused_input = Tensor::cat(&[z_cv, &hist_broadcast, &hist_broadcast], 2)
            .map_err(|e| tensor_err(ORIGIN, "fusion_cat", e))?;

        let z = self.fusion_norm.forward(&fused_input, ORIGIN, "fusion.0")?;
        let z = self
            .fusion_fc1
            .forward(&z, ORIGIN, "fusion.1")?
            .gelu_erf()
            .map_err(|e| tensor_err(ORIGIN, "fusion.gelu", e))?;
        let z = self.fusion_fc2.forward(&z, ORIGIN, "fusion.4")?;

        let fb = self
            .fusion_block_norm
            .forward(&z, ORIGIN, "fusion_block.norm")?;
        let fb = self
            .fusion_block_fc1
            .forward(&fb, ORIGIN, "fusion_block.fc1")?
            .gelu_erf()
            .map_err(|e| tensor_err(ORIGIN, "fusion_block.gelu", e))?;
        let fb = self
            .fusion_block_fc2
            .forward(&fb, ORIGIN, "fusion_block.fc2")?;
        let z = z
            .add(&fb)
            .map_err(|e| tensor_err(ORIGIN, "fusion_block.res", e))?;

        let attn_out = self.horizon_attn.forward_self(&z, ORIGIN, "horizon_attn")?;
        let z_res = z
            .add(&attn_out)
            .map_err(|e| tensor_err(ORIGIN, "horizon_attn.res", e))?;
        self.horizon_attn_norm
            .forward(&z_res, ORIGIN, "horizon_attn_norm")
    }

    fn apply_main_residual_baseline(
        &self,
        future_delta: &Tensor,
        y_baseline: Option<&Tensor>,
    ) -> Result<Tensor, FutureCvWorldError> {
        let Some(yb) = y_baseline else {
            return Ok(future_delta.clone());
        };
        if yb.dims() != future_delta.dims() {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "y_baseline",
                ORIGIN,
                "baseline_shape_mismatch",
            ));
        }
        check_finite_f32(yb, ORIGIN, "y_baseline")?;
        let direct_output = yb
            .add(future_delta)
            .map_err(|e| tensor_err(ORIGIN, "direct_output", e))?;
        if self.config.normalized_main_output_mode()? == "direct" {
            return Ok(direct_output);
        }
        let residual_output = future_delta
            .affine(self.config.main_residual_scale, 0.0)
            .and_then(|scaled| yb.add(&scaled))
            .map_err(|e| tensor_err(ORIGIN, "residual_output", e))?;
        let blend = self.config.hybrid_direct_residual_blend;
        if blend <= 0.0 {
            return Ok(residual_output);
        }
        let r_part = residual_output
            .affine(1.0 - blend, 0.0)
            .map_err(|e| tensor_err(ORIGIN, "hybrid_blend_res", e))?;
        let d_part = direct_output
            .affine(blend, 0.0)
            .map_err(|e| tensor_err(ORIGIN, "hybrid_blend_dir", e))?;
        r_part
            .add(&d_part)
            .map_err(|e| tensor_err(ORIGIN, "hybrid_blend", e))
    }

    pub fn forward(
        &self,
        x_hist: &Tensor,
        quality_ctx: &Tensor,
        future_cv: &Tensor,
        y_baseline: Option<&Tensor>,
        y_history: Option<&Tensor>,
    ) -> Result<Output, FutureCvWorldError> {
        let _ = y_history;
        check_finite_f32(x_hist, ORIGIN, "x_hist")?;
        check_finite_f32(quality_ctx, ORIGIN, "quality_ctx")?;
        check_finite_f32(future_cv, ORIGIN, "future_cv")?;

        let (batch, seq_len, n_hist) = x_hist
            .dims3()
            .map_err(|e| tensor_err(ORIGIN, "x_hist", e))?;
        let (q_batch, n_qual) = quality_ctx
            .dims2()
            .map_err(|e| tensor_err(ORIGIN, "quality_ctx", e))?;
        let (f_batch, horizon, n_cv) = future_cv
            .dims3()
            .map_err(|e| tensor_err(ORIGIN, "future_cv", e))?;
        if batch == 0 || seq_len == 0 || n_hist != self.config.n_hist_features {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "x_hist",
                ORIGIN,
                "x_hist 形状非法或通道数与配置不符",
            ));
        }
        if q_batch != batch || n_qual != self.config.n_quality_features {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "quality_ctx",
                ORIGIN,
                "quality_ctx 批次或通道数与配置不符",
            ));
        }
        if f_batch != batch
            || horizon != self.config.pred_len
            || n_cv != self.config.n_future_cv_features
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "future_cv",
                ORIGIN,
                "future_cv 批次、预测长度或通道数与配置不符",
            ));
        }

        // 1. 历史编码 + 低频 FiLM 调制
        let z_hist_pool = self.encode_history(x_hist)?;
        let z_hist_lf = self.apply_lf_film(&z_hist_pool, quality_ctx)?;

        // 2. 未来 CV 编码
        let z_cv = self.encode_future_cv(future_cv)?;

        // 3. 变量轴融合 + 预测步自注意
        let z_fused = self.fuse(&z_cv, &z_hist_lf)?;

        // 4. 双头解码
        let mv_in = Tensor::cat(&[&z_fused, future_cv], 2)
            .map_err(|e| tensor_err(ORIGIN, "mv_kpi_in", e))?;
        let mv_h = self.mv_kpi_norm.forward(&mv_in, ORIGIN, "mv_kpi_head.0")?;
        let mv_h = self
            .mv_kpi_fc1
            .forward(&mv_h, ORIGIN, "mv_kpi_head.1")?
            .gelu_erf()
            .map_err(|e| tensor_err(ORIGIN, "mv_kpi_head.gelu", e))?;
        let mv_kpi_pred = self.mv_kpi_fc2.forward(&mv_h, ORIGIN, "mv_kpi_head.4")?;

        let last_fcao = x_hist
            .narrow(1, seq_len - 1, 1)
            .and_then(|t| t.narrow(2, n_hist - 1, 1))
            .and_then(|t| t.broadcast_as((batch, self.config.pred_len, 1)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(ORIGIN, "last_fcao", e))?;
        let fcao_in = Tensor::cat(&[&z_fused, &last_fcao], 2)
            .map_err(|e| tensor_err(ORIGIN, "fcao_in", e))?;
        let fcao_h = self.fcao_norm.forward(&fcao_in, ORIGIN, "fcao_head.0")?;
        let fcao_h = self
            .fcao_fc1
            .forward(&fcao_h, ORIGIN, "fcao_head.1")?
            .gelu_erf()
            .map_err(|e| tensor_err(ORIGIN, "fcao_head.gelu", e))?;
        let fcao_pred = self.fcao_fc2.forward(&fcao_h, ORIGIN, "fcao_head.4")?;

        let head_delta = Tensor::cat(&[&mv_kpi_pred, &fcao_pred], 2)
            .map_err(|e| tensor_err(ORIGIN, "head_delta", e))?;

        // 5. 未来 CV 直连旁路
        let future_delta = match &self.cv_skip {
            Some(skip) => {
                let skip_delta = skip.forward(future_cv, ORIGIN, "cv_skip")?;
                head_delta
                    .add(&skip_delta)
                    .map_err(|e| tensor_err(ORIGIN, "future_delta", e))?
            }
            None => head_delta,
        };

        // 6. 主输出基线残差融合与末通道别名
        let y_main = self.apply_main_residual_baseline(&future_delta, y_baseline)?;
        let y_fcao_alias = fcao_alias_from_main(&y_main, ORIGIN)?;

        // 7. 辅助诊断输出
        let main_direct_output = match y_baseline {
            Some(yb) if yb.dims() == future_delta.dims() => yb
                .add(&future_delta)
                .map_err(|e| tensor_err(ORIGIN, "main_direct_output", e))?,
            _ => y_main.clone(),
        };

        Ok(Output {
            y_main,
            y_fcao_alias,
            main_delta_output: future_delta,
            main_direct_output,
        })
    }
}

impl FutureCvWorldModel for FutureCVDirectFusionWorldModel {
    fn id(&self) -> &'static str {
        ORIGIN
    }

    fn task(&self) -> &str {
        &self.config.task_name
    }

    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        if let Some(w) = &self.hist_revin.affine_weight {
            out.insert("hist_revin.affine_weight".to_owned(), w.clone());
        }
        if let Some(b) = &self.hist_revin.affine_bias {
            out.insert("hist_revin.affine_bias".to_owned(), b.clone());
        }
        self.hist_proj.insert_params("hist_proj", &mut out);
        self.hist_gru.insert_params("hist_gru", &mut out);
        self.hist_pool_norm
            .insert_params("hist_pool_norm", &mut out);
        self.lf_film_0.insert_params("lf_film.0", &mut out);
        self.lf_film_2.insert_params("lf_film.2", &mut out);
        if let Some(w) = &self.cv_revin.affine_weight {
            out.insert("cv_revin.affine_weight".to_owned(), w.clone());
        }
        if let Some(b) = &self.cv_revin.affine_bias {
            out.insert("cv_revin.affine_bias".to_owned(), b.clone());
        }
        self.cv_proj.insert_params("cv_proj", &mut out);
        out.insert("cv_pe".to_owned(), self.cv_pe.clone());
        self.cv_gru.insert_params("cv_gru", &mut out);
        self.fusion_norm.insert_params("fusion.0", &mut out);
        self.fusion_fc1.insert_params("fusion.1", &mut out);
        self.fusion_fc2.insert_params("fusion.4", &mut out);
        self.fusion_block_norm
            .insert_params("fusion_block.norm", &mut out);
        self.fusion_block_fc1
            .insert_params("fusion_block.fc1", &mut out);
        self.fusion_block_fc2
            .insert_params("fusion_block.fc2", &mut out);
        self.horizon_attn.insert_params("horizon_attn", &mut out);
        self.horizon_attn_norm
            .insert_params("horizon_attn_norm", &mut out);
        if let Some(skip) = &self.cv_skip {
            skip.insert_params("cv_skip", &mut out);
        }
        self.mv_kpi_norm.insert_params("mv_kpi_head.0", &mut out);
        self.mv_kpi_fc1.insert_params("mv_kpi_head.1", &mut out);
        self.mv_kpi_fc2.insert_params("mv_kpi_head.4", &mut out);
        self.fcao_norm.insert_params("fcao_head.0", &mut out);
        self.fcao_fc1.insert_params("fcao_head.1", &mut out);
        self.fcao_fc2.insert_params("fcao_head.4", &mut out);
        out
    }

    fn f32_buffers(&self) -> Result<NamedTensors, FutureCvWorldError> {
        Ok(NamedTensors::new())
    }

    fn config_json(&self) -> Result<Value, FutureCvWorldError> {
        serde_json::to_value(&self.config).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "config",
                ORIGIN,
                "模型配置 JSON 序列化失败",
            )
        })
    }
}

impl Respond for FutureCVDirectFusionWorldModel {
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
        let out = self.forward(
            inputs.x_hist,
            inputs.quality_ctx,
            inputs.future_cv,
            inputs.y_baseline,
            inputs.y_history,
        )?;
        Ok(FutureCvOutput::Joint {
            y_main: out.y_main,
            y_quality: out.y_fcao_alias,
            aux: Some(FutureCvAux {
                main_delta_output: out.main_delta_output,
                main_direct_output: out.main_direct_output,
            }),
        })
    }
}
