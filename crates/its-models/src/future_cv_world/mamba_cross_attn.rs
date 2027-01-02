//! `FutureCVMambaCrossAttnOnly` 纯 Rust CPU 实现（#26，4.0.1-cpu-9，方案 A）。
//!
//! 精确对齐上游 `world_model_adapters/mamba_cross_attn_only.py`：
//! - 内部包裹 `inner: FutureCVPaperAlignedWorldModel`，强制覆写
//!   `enable_moe=false`、`enable_attn_res=false`、`enable_mamba_in_blocks=true`；
//! - 复用 `#20` `IndependentQualityHead`、`WorldModelStage`、`resolve_quality_context_dim`、
//!   `legacy_default_weights` 与 `QUALITY_HEAD_KEYS`：
//!   - `world_model_stage == "process_pretrain"` 时不构造质量头，前向返回单主输出；
//!   - `world_model_stage == "joint"` 时输出 `(y_main, y_quality)` 且质量头通过 `y_main.detach()` 阻断梯度回传；
//!   - 兼容全缺 `quality_head.*` 旧检查点（`legacy_full_missing_ok`），半缺时严格拒绝并报 `partial_legacy_quality_head`。

use std::collections::BTreeSet;

use candle_core::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::future_cv::quality_head::{
    IndependentQualityHead, QUALITY_HEAD_KEYS, QUALITY_HEAD_PREFIX, WorldModelStage,
    legacy_default_weights, resolve_quality_context_dim,
};
use crate::future_cv::{FutureCvError, FutureCvErrorKind, FutureCvInputs, FutureCvOutput, Respond};

use super::paper_aligned::{
    FusionKind, FutureCVPaperAlignedConfig, FutureCVPaperAlignedWorldModel, PaperAlignedOutput,
};
use super::{
    FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID, FutureCvInitSpec, FutureCvWorldError,
    FutureCvWorldErrorKind, FutureCvWorldModel, NamedTensors, tensor_err,
};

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
fn default_stage() -> String {
    "joint".to_owned()
}
fn default_task_name() -> String {
    "long_term_forecast".to_owned()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FutureCVMambaCrossAttnOnlyConfig {
    pub n_hist_features: usize,
    pub n_future_cv_features: usize,
    #[serde(default)]
    pub n_quality_features: Option<usize>,
    #[serde(default)]
    pub n_process_context_features: Option<usize>,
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
    #[serde(default = "default_stage")]
    pub world_model_stage: String,
    #[serde(default)]
    pub seq_len: Option<usize>,
    #[serde(default)]
    pub label_len: Option<usize>,
    #[serde(default = "default_task_name")]
    pub task_name: String,
}

impl FutureCVMambaCrossAttnOnlyConfig {
    pub fn from_json_checked(raw: &Value) -> Result<Self, FutureCvWorldError> {
        let cfg: Self = serde_json::from_value(raw.clone()).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "config",
                FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID,
                "FutureCVMambaCrossAttnOnlyConfig 字段非法或含未知字段",
            )
        })?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn stage(&self) -> Result<WorldModelStage, FutureCvWorldError> {
        WorldModelStage::parse(&self.world_model_stage).map_err(FutureCvWorldError::from)
    }

    pub fn quality_dim(&self) -> Result<usize, FutureCvWorldError> {
        resolve_quality_context_dim(
            self.n_quality_features,
            self.n_process_context_features,
            FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID,
        )
        .map_err(FutureCvWorldError::from)
    }

    /// 对齐上游 `_override_flags`：强制 `enable_moe=false`、`enable_attn_res=false`、`enable_mamba_in_blocks=true`。
    pub fn to_inner_config(&self) -> Result<FutureCVPaperAlignedConfig, FutureCvWorldError> {
        let q_dim = self.quality_dim()?;
        let inner = FutureCVPaperAlignedConfig {
            n_hist_features: self.n_hist_features,
            n_future_cv_features: self.n_future_cv_features,
            n_quality_features: q_dim,
            pred_len: self.pred_len,
            c_out: self.c_out,
            d_model: self.d_model,
            n_heads: self.n_heads,
            e_layers: self.e_layers,
            d_state: self.d_state,
            d_conv: self.d_conv,
            expand: self.expand,
            num_experts: self.num_experts,
            moe_top_k: self.moe_top_k,
            dropout: self.dropout,
            history_wavelet: self.history_wavelet.clone(),
            history_gcn_depth: self.history_gcn_depth,
            history_gcn_alpha: self.history_gcn_alpha,
            main_output_mode: self.main_output_mode.clone(),
            main_residual_scale: self.main_residual_scale,
            hybrid_direct_residual_blend: self.hybrid_direct_residual_blend,
            target_history_encoder_type: self.target_history_encoder_type.clone(),
            residual_shortcut_enabled: self.residual_shortcut_enabled,
            residual_shortcut_scale: self.residual_shortcut_scale,
            residual_shortcut_hidden: self.residual_shortcut_hidden,
            residual_head_init: self.residual_head_init.clone(),
            residual_shortcut_init: self.residual_shortcut_init.clone(),
            world_model_mixer_safe_mode: self.world_model_mixer_safe_mode.clone(),
            sequence_mixer_type: self.sequence_mixer_type.clone(),
            future_mixer_type: self.future_mixer_type.clone(),
            attention_backend: self.attention_backend.clone(),
            enable_future_cv_branch: self.enable_future_cv_branch,
            enable_quality_ctx: self.enable_quality_ctx,
            enable_dwt_gp: self.enable_dwt_gp,
            enable_mamba_in_blocks: true,
            enable_moe: false,
            enable_attn_res: false,
            world_model_stage: Some(self.world_model_stage.clone()),
            seq_len: self.seq_len,
            label_len: self.label_len,
            task_name: self.task_name.clone(),
        };
        inner.resolve_and_validate(FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID)?;
        Ok(inner)
    }

    pub fn validate(&self) -> Result<(), FutureCvWorldError> {
        self.stage()?;
        self.to_inner_config()?;
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub enum MambaCrossAttnOutput {
    ProcessOnly {
        y_main: Tensor,
        inner_aux: PaperAlignedOutput,
    },
    Joint {
        y_main: Tensor,
        y_quality: Tensor,
        inner_aux: PaperAlignedOutput,
    },
}

impl MambaCrossAttnOutput {
    pub fn is_single(&self) -> bool {
        matches!(self, Self::ProcessOnly { .. })
    }

    pub fn y_main(&self) -> &Tensor {
        match self {
            Self::ProcessOnly { y_main, .. } | Self::Joint { y_main, .. } => y_main,
        }
    }

    pub fn y_quality(&self) -> Option<&Tensor> {
        match self {
            Self::ProcessOnly { .. } => None,
            Self::Joint { y_quality, .. } => Some(y_quality),
        }
    }
}

fn world_err_to_future_cv(err: FutureCvWorldError) -> FutureCvError {
    let kind = match err.kind {
        FutureCvWorldErrorKind::InvalidConfig => FutureCvErrorKind::InvalidConfig,
        FutureCvWorldErrorKind::InvalidInput | FutureCvWorldErrorKind::UnsupportedTask => {
            FutureCvErrorKind::InvalidInput
        }
        FutureCvWorldErrorKind::IncompatibleCheckpoint => FutureCvErrorKind::IncompatibleCheckpoint,
        FutureCvWorldErrorKind::Tensor => FutureCvErrorKind::Tensor,
        FutureCvWorldErrorKind::Io => FutureCvErrorKind::Io,
        FutureCvWorldErrorKind::Core => FutureCvErrorKind::Core,
    };
    let mut out = FutureCvError::new(kind, err.field, err.origin, err.reason);
    out.core_code = err.core_code;
    out
}

#[derive(Clone, Debug)]
pub struct FutureCVMambaCrossAttnOnly {
    pub config: FutureCVMambaCrossAttnOnlyConfig,
    pub inner: FutureCVPaperAlignedWorldModel,
    pub quality_head: Option<IndependentQualityHead>,
    quality_head_params: NamedTensors,
}

impl FutureCVMambaCrossAttnOnly {
    pub fn expected_param_keys(
        cfg: &FutureCVMambaCrossAttnOnlyConfig,
    ) -> Result<BTreeSet<String>, FutureCvWorldError> {
        let stage = cfg.stage()?;
        let inner_cfg = cfg.to_inner_config()?;
        let inner_keys = FutureCVPaperAlignedWorldModel::expected_param_keys(&inner_cfg)?;
        let mut out: BTreeSet<String> = inner_keys
            .into_iter()
            .map(|k| format!("inner.{k}"))
            .collect();
        if !stage.is_process_pretrain() {
            for k in QUALITY_HEAD_KEYS {
                out.insert(k.to_owned());
            }
        }
        Ok(out)
    }

    pub fn expected_buffer_keys() -> BTreeSet<String> {
        FutureCVPaperAlignedWorldModel::expected_buffer_keys()
            .into_iter()
            .map(|k| format!("inner.{k}"))
            .collect()
    }

    fn init_quality_head_params(
        spec: &FutureCvInitSpec,
        seed: u64,
        process_dim: usize,
        quality_dim: usize,
        d_model: usize,
        out: &mut NamedTensors,
        origin: &str,
    ) -> Result<(), FutureCvWorldError> {
        let in_dim = process_dim.checked_add(quality_dim).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "quality_head",
                origin,
                "quality_head 输入维度溢出",
            )
        })?;
        let hidden_dim = d_model.max(16);
        for (key, shape) in [
            ("quality_head.network.0.weight", vec![in_dim]),
            ("quality_head.network.0.bias", vec![in_dim]),
            ("quality_head.network.1.weight", vec![hidden_dim, in_dim]),
            ("quality_head.network.1.bias", vec![hidden_dim]),
            ("quality_head.network.4.weight", vec![1, hidden_dim]),
            ("quality_head.network.4.bias", vec![1]),
        ] {
            out.insert(key.to_owned(), spec.gen_tensor(seed, key, &shape, origin)?);
        }
        Ok(())
    }

    fn init_all_params(
        config: &FutureCVMambaCrossAttnOnlyConfig,
        spec: &FutureCvInitSpec,
        seed: u64,
        zero_quality_head_out: bool,
    ) -> Result<NamedTensors, FutureCvWorldError> {
        let origin = FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID;
        spec.validate(origin)?;
        let stage = config.stage()?;
        let inner_cfg = config.to_inner_config()?;
        let inner_opts = inner_cfg.resolve_and_validate(origin)?;
        let mut params = NamedTensors::new();

        // 严格使用带 `inner.` 前缀的完整键名初始化，确保 FNV-1a 种子与上游完全一致。
        FutureCVPaperAlignedWorldModel::init_params_with_prefix(
            &inner_cfg,
            &inner_opts,
            FusionKind::CrossAttn,
            spec,
            seed,
            "inner.",
            &mut params,
            origin,
        )?;

        if !stage.is_process_pretrain() {
            let q_dim = config.quality_dim()?;
            Self::init_quality_head_params(
                spec,
                seed,
                config.c_out,
                q_dim,
                config.d_model,
                &mut params,
                origin,
            )?;
            if zero_quality_head_out {
                let hidden_dim = config.d_model.max(16);
                params.insert(
                    "quality_head.network.4.weight".to_owned(),
                    Tensor::zeros((1, hidden_dim), DType::F32, &Device::Cpu)
                        .map_err(|e| tensor_err(origin, "quality_head.network.4.weight", e))?,
                );
                params.insert(
                    "quality_head.network.4.bias".to_owned(),
                    Tensor::zeros(1, DType::F32, &Device::Cpu)
                        .map_err(|e| tensor_err(origin, "quality_head.network.4.bias", e))?,
                );
            }
        }
        Ok(params)
    }

    pub fn init(
        config: FutureCVMambaCrossAttnOnlyConfig,
        spec: &FutureCvInitSpec,
        seed: u64,
    ) -> Result<Self, FutureCvWorldError> {
        let params = Self::init_all_params(&config, spec, seed, false)?;
        Self::from_named_and_buffers(config, &params, None)
    }

    /// 对齐上游 `IndependentQualityHead.__init__` 零输出初始化（用于原始零初始化契约核验）。
    pub fn init_with_zero_quality_head(
        config: FutureCVMambaCrossAttnOnlyConfig,
        spec: &FutureCvInitSpec,
        seed: u64,
    ) -> Result<Self, FutureCvWorldError> {
        let params = Self::init_all_params(&config, spec, seed, true)?;
        Self::from_named_and_buffers(config, &params, None)
    }

    pub fn from_named_and_buffers(
        config: FutureCVMambaCrossAttnOnlyConfig,
        params: &NamedTensors,
        buffers: Option<&NamedTensors>,
    ) -> Result<Self, FutureCvWorldError> {
        let origin = FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID;
        let stage = config.stage()?;
        let q_dim = config.quality_dim()?;
        let inner_cfg = config.to_inner_config()?;

        let mut inner_params = NamedTensors::new();
        let mut qh_params = NamedTensors::new();
        for (k, v) in params {
            if let Some(sub) = k.strip_prefix("inner.") {
                inner_params.insert(sub.to_owned(), v.clone());
            } else if k.starts_with(QUALITY_HEAD_PREFIX) {
                qh_params.insert(k.clone(), v.clone());
            } else {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::IncompatibleCheckpoint,
                    k.clone(),
                    origin,
                    "存在未登记的参数键",
                ));
            }
        }

        let inner_bufs_owned = match buffers {
            None => None,
            Some(bufs) => {
                let mut stripped = NamedTensors::new();
                for (k, v) in bufs {
                    let Some(sub) = k.strip_prefix("inner.") else {
                        return Err(FutureCvWorldError::new(
                            FutureCvWorldErrorKind::IncompatibleCheckpoint,
                            k.clone(),
                            origin,
                            "存在未登记的缓冲区键",
                        ));
                    };
                    stripped.insert(sub.to_owned(), v.clone());
                }
                Some(stripped)
            }
        };

        let inner = FutureCVPaperAlignedWorldModel::from_named_and_buffers(
            inner_cfg,
            &inner_params,
            inner_bufs_owned.as_ref(),
        )?;

        if stage.is_process_pretrain() {
            if !qh_params.is_empty() {
                let extra = qh_params
                    .keys()
                    .next()
                    .cloned()
                    .unwrap_or_else(|| "quality_head".to_owned());
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::IncompatibleCheckpoint,
                    extra,
                    origin,
                    "process_pretrain 阶段不应包含 quality_head 参数",
                ));
            }
            return Ok(Self {
                config,
                inner,
                quality_head: None,
                quality_head_params: NamedTensors::new(),
            });
        }

        // joint 阶段：全缺 quality_head.* 时自动注入零输出默认头，半缺时严格报错 partial_legacy_quality_head。
        if qh_params.is_empty() {
            qh_params = legacy_default_weights(config.c_out, q_dim, config.d_model)
                .map_err(|e| tensor_err(origin, "quality_head", e))?;
        } else if qh_params.len() != QUALITY_HEAD_KEYS.len()
            || QUALITY_HEAD_KEYS
                .iter()
                .any(|k| !qh_params.contains_key(*k))
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                "quality_head",
                origin,
                "partial_legacy_quality_head",
            ));
        }

        let mut order = Vec::with_capacity(QUALITY_HEAD_KEYS.len());
        let qh = IndependentQualityHead::from_named(
            &qh_params,
            &mut order,
            config.c_out,
            q_dim,
            config.d_model,
        )
        .map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                "quality_head",
                origin,
                "quality_head 参数形状或类型非法",
            )
        })?;

        Ok(Self {
            config,
            inner,
            quality_head: Some(qh),
            quality_head_params: qh_params,
        })
    }

    pub fn rebind_vars(&mut self, vars: &NamedTensors) -> Result<(), FutureCvWorldError> {
        let bufs = self.f32_buffers()?;
        let rebuilt = Self::from_named_and_buffers(self.config.clone(), vars, Some(&bufs))?;
        *self = rebuilt;
        Ok(())
    }

    pub fn has_quality_head(&self) -> bool {
        self.quality_head.is_some()
    }

    pub fn can_respond(&self) -> bool {
        self.inner.is_responsive_config()
    }

    pub fn require_respond(&self) -> Result<&dyn Respond, FutureCvError> {
        if !self.can_respond() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::UnsupportedCapability,
                "Respond",
                FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID,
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
    ) -> Result<MambaCrossAttnOutput, FutureCvWorldError> {
        let origin = FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID;
        let inner_out =
            self.inner
                .forward(x_hist, quality_ctx, future_cv, y_baseline, y_history)?;
        let y_main = inner_out.y_main.clone();
        match &self.quality_head {
            None => Ok(MambaCrossAttnOutput::ProcessOnly {
                y_main,
                inner_aux: inner_out,
            }),
            Some(qh) => {
                let y_quality = qh
                    .forward(&y_main, quality_ctx)
                    .map_err(|e| tensor_err(origin, "quality_head", e))?;
                Ok(MambaCrossAttnOutput::Joint {
                    y_main,
                    y_quality,
                    inner_aux: inner_out,
                })
            }
        }
    }
}

impl FutureCvWorldModel for FutureCVMambaCrossAttnOnly {
    fn id(&self) -> &'static str {
        FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID
    }

    fn task(&self) -> &str {
        self.config.task_name.as_str()
    }

    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        for (k, v) in self.inner.named_parameters() {
            out.insert(format!("inner.{k}"), v);
        }
        for (k, v) in &self.quality_head_params {
            out.insert(k.clone(), v.clone());
        }
        out
    }

    fn f32_buffers(&self) -> Result<NamedTensors, FutureCvWorldError> {
        let mut out = NamedTensors::new();
        for (k, v) in self.inner.f32_buffers()? {
            out.insert(format!("inner.{k}"), v);
        }
        Ok(out)
    }

    fn config_json(&self) -> Result<Value, FutureCvWorldError> {
        serde_json::to_value(&self.config).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "config",
                FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID,
                "FutureCVMambaCrossAttnOnlyConfig 序列化失败",
            )
        })
    }
}

impl Respond for FutureCVMambaCrossAttnOnly {
    fn respond_forward(
        &self,
        inputs: &FutureCvInputs<'_>,
    ) -> Result<FutureCvOutput, FutureCvError> {
        if !self.can_respond() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::UnsupportedCapability,
                "Respond",
                FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID,
                "当前配置未证实对 future_cv 敏感，禁止调用 Respond",
            ));
        }
        let out = self
            .forward(
                inputs.x_hist,
                inputs.quality_ctx,
                inputs.future_cv,
                inputs.y_baseline,
                inputs.y_history,
            )
            .map_err(world_err_to_future_cv)?;
        match out {
            MambaCrossAttnOutput::ProcessOnly { y_main, .. } => {
                Ok(FutureCvOutput::ProcessOnly { y_main, aux: None })
            }
            MambaCrossAttnOutput::Joint {
                y_main, y_quality, ..
            } => Ok(FutureCvOutput::Joint {
                y_main,
                y_quality,
                aux: None,
            }),
        }
    }
}
