//! FutureCVAdapterTimeMixer 世界模型适配器（#25，4.0.1-cpu-8）。
//!
//! 严格对齐上游 `world_model_adapters/forecasting_adapter.py` 与 `quality_head.py`：
//! - 将 `future_cv [B, pred_len, F_cv]` 在时间维前端零填充至 `seq_len`，与 `x_hist [B, seq_len, F_hist]`
//!   沿通道维拼接为 `[B, seq_len, F_hist + F_cv]`，送入同质通道 `inner`（`TimeMixer`）骨干；
//! - `inner.` 前缀下冻结 `FixedEmbedding` 与 `enc_embedding.position_embedding.pe` 归入 `f32_buffers()`，
//!   不进入 `named_parameters()` 或 `weights_sha256()`；
//! - `output_head` 投影回 `c_out`，叠加 `quality_bias(quality_ctx)` 广播偏置得到 `y_main`；
//! - `process_pretrain` 阶段省略 `quality_head` 并返回单张量 `ProcessOnly`；`joint` 阶段复用
//!   `IndependentQualityHead` 输出 `Joint { y_main, y_quality }`，严格阻断质量损失回传至主干；
//! - 拒绝 `seq_len < pred_len`，并通过 `Respond` 能力门禁拦截非响应配置。

use std::collections::BTreeSet;

use candle_core::{DType, Device, Tensor};
use its_nn::attention::LinearParams;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::future_cv::{
    FutureCvError, FutureCvErrorKind, FutureCvInputs, FutureCvOutput, IndependentQualityHead,
    QUALITY_HEAD_KEYS, Respond, WorldModelStage, inject_legacy_quality_head,
    resolve_quality_context_dim,
};
use crate::graph_lf_world::timemixer::{TimeMixer, TimeMixerConfig};
use crate::graph_lf_world::{
    FUTURE_CV_ADAPTER_TIMEMIXER_ID, GraphLfWorldError, GraphLfWorldErrorKind, GraphLfWorldModel,
    InitSpec, NamedTensors, check_dropout_zero, check_exact_keys, check_finite_f32, require_f32,
    tensor_err,
};
use crate::multiscale_mamba::package::{
    decode_multiscale_mamba_safetensors, encode_multiscale_mamba_safetensors,
};

const INNER_PREFIX: &str = "inner";
const TIME_MARK_COLS: usize = 5;

fn default_task_name() -> String {
    "long_term_forecast".to_owned()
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
fn default_d_layers() -> usize {
    1
}
fn default_moving_avg() -> usize {
    25
}
fn default_factor() -> usize {
    3
}
fn default_distil() -> bool {
    true
}
fn default_embed() -> String {
    "fixed".to_owned()
}
fn default_freq() -> String {
    "t".to_owned()
}
fn default_activation() -> String {
    "gelu".to_owned()
}
fn default_num_kernels() -> usize {
    6
}
fn default_top_k() -> usize {
    5
}
fn default_patch_len() -> usize {
    16
}
fn default_stride() -> usize {
    8
}
fn default_down_sampling_window() -> usize {
    2
}
fn default_down_sampling_layers() -> usize {
    1
}
fn default_down_sampling_method() -> String {
    "avg".to_owned()
}
fn default_decomp_method() -> String {
    "moving_avg".to_owned()
}
fn default_use_norm() -> usize {
    1
}
fn default_num_class() -> usize {
    1
}
fn default_stage() -> String {
    "joint".to_owned()
}

/// `FutureCVAdapterTimeMixer` 配置（严格拒绝未知字段）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FutureCvAdapterTimeMixerConfig {
    #[serde(default = "default_task_name")]
    pub task_name: String,
    pub seq_len: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label_len: Option<usize>,
    pub pred_len: usize,
    pub n_hist_features: usize,
    pub n_future_cv_features: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_quality_features: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_process_context_features: Option<usize>,
    pub c_out: usize,
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    #[serde(default = "default_n_heads")]
    pub n_heads: usize,
    #[serde(default = "default_e_layers")]
    pub e_layers: usize,
    #[serde(default = "default_d_layers")]
    pub d_layers: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub d_ff: Option<usize>,
    #[serde(default = "default_moving_avg")]
    pub moving_avg: usize,
    #[serde(default = "default_factor")]
    pub factor: usize,
    #[serde(default = "default_distil")]
    pub distil: bool,
    #[serde(default)]
    pub dropout: f64,
    #[serde(default = "default_embed")]
    pub embed: String,
    #[serde(default = "default_freq")]
    pub freq: String,
    #[serde(default = "default_activation")]
    pub activation: String,
    #[serde(default = "default_num_kernels")]
    pub num_kernels: usize,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_patch_len")]
    pub patch_len: usize,
    #[serde(default = "default_stride")]
    pub stride: usize,
    #[serde(default = "default_down_sampling_window")]
    pub down_sampling_window: usize,
    #[serde(default = "default_down_sampling_layers")]
    pub down_sampling_layers: usize,
    #[serde(default = "default_down_sampling_method")]
    pub down_sampling_method: String,
    #[serde(default = "default_decomp_method")]
    pub decomp_method: String,
    #[serde(default = "default_use_norm")]
    pub use_norm: usize,
    #[serde(default)]
    pub channel_independence: usize,
    #[serde(default = "default_num_class")]
    pub num_class: usize,
    #[serde(default = "default_stage")]
    pub world_model_stage: String,
}

impl FutureCvAdapterTimeMixerConfig {
    pub fn stage(&self) -> Result<WorldModelStage, GraphLfWorldError> {
        WorldModelStage::parse(&self.world_model_stage).map_err(GraphLfWorldError::from)
    }

    pub fn quality_dim(&self, origin: &str) -> Result<usize, GraphLfWorldError> {
        resolve_quality_context_dim(
            self.n_quality_features,
            self.n_process_context_features,
            origin,
        )
        .map_err(GraphLfWorldError::from)
    }

    pub fn combined_in_dim(&self, origin: &str) -> Result<usize, GraphLfWorldError> {
        self.n_hist_features
            .checked_add(self.n_future_cv_features)
            .ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidConfig,
                    "n_hist_features",
                    origin,
                    "合并输入通道数溢出",
                )
            })
    }

    pub fn resolved_d_ff(&self) -> usize {
        self.d_ff
            .unwrap_or_else(|| self.d_model.saturating_mul(2).max(128))
    }

    pub fn resolved_label_len(&self) -> usize {
        self.label_len.unwrap_or(self.seq_len / 2)
    }

    pub fn inner_config(&self, origin: &str) -> Result<TimeMixerConfig, GraphLfWorldError> {
        let combined = self.combined_in_dim(origin)?;
        Ok(TimeMixerConfig {
            task_name: self.task_name.clone(),
            seq_len: self.seq_len,
            label_len: self.resolved_label_len(),
            pred_len: self.pred_len,
            down_sampling_window: self.down_sampling_window,
            down_sampling_layers: self.down_sampling_layers,
            down_sampling_method: self.down_sampling_method.clone(),
            channel_independence: self.channel_independence,
            e_layers: self.e_layers,
            d_model: self.d_model,
            d_ff: self.resolved_d_ff(),
            enc_in: combined,
            c_out: combined,
            embed: self.embed.clone(),
            freq: self.freq.clone(),
            dropout: self.dropout,
            use_norm: self.use_norm,
            decomp_method: self.decomp_method.clone(),
            moving_avg: self.moving_avg,
            top_k: self.top_k,
            num_class: self.num_class,
        })
    }

    pub fn validate(&self, origin: &str) -> Result<(), GraphLfWorldError> {
        let _ = self.stage()?;
        if !matches!(
            self.task_name.as_str(),
            "long_term_forecast" | "short_term_forecast"
        ) {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::UnsupportedTask,
                "task_name",
                origin,
                "FutureCVAdapterTimeMixer 仅支持预测任务",
            ));
        }
        if self.n_hist_features == 0 || self.n_future_cv_features == 0 || self.c_out == 0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "channels",
                origin,
                "历史特征数、候选特征数与输出维度须为正整数",
            ));
        }
        if !matches!(self.activation.as_str(), "gelu" | "relu") {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "activation",
                origin,
                "仅支持 gelu 或 relu 激活函数",
            ));
        }
        let qd = self.quality_dim(origin)?;
        let _ = self.c_out.checked_add(qd).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "c_out",
                origin,
                "质量头输入维度溢出",
            )
        })?;
        check_dropout_zero(self.dropout, origin)?;
        let inner_cfg = self.inner_config(origin)?;
        inner_cfg.validate(origin)?;
        Ok(())
    }
}

fn qualify_inner(key: &str) -> String {
    format!("{INNER_PREFIX}.{key}")
}

fn load_linear(
    params: &NamedTensors,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    origin: &str,
) -> Result<LinearParams, GraphLfWorldError> {
    let w_key = format!("{prefix}.weight");
    let b_key = format!("{prefix}.bias");
    let weight = require_f32(params, &w_key, &[out_dim, in_dim], origin)?;
    let bias = require_f32(params, &b_key, &[out_dim], origin)?;
    check_finite_f32(&weight, origin, &w_key)?;
    check_finite_f32(&bias, origin, &b_key)?;
    Ok(LinearParams {
        weight,
        bias: Some(bias),
    })
}

fn graph_err_to_future_cv_err(err: GraphLfWorldError) -> FutureCvError {
    let kind = match err.kind {
        GraphLfWorldErrorKind::InvalidConfig => FutureCvErrorKind::InvalidConfig,
        GraphLfWorldErrorKind::InvalidInput => FutureCvErrorKind::InvalidInput,
        GraphLfWorldErrorKind::UnsupportedTask => FutureCvErrorKind::UnsupportedCapability,
        GraphLfWorldErrorKind::IncompatibleCheckpoint => FutureCvErrorKind::IncompatibleCheckpoint,
        GraphLfWorldErrorKind::Tensor => FutureCvErrorKind::Tensor,
        GraphLfWorldErrorKind::Io => FutureCvErrorKind::Io,
        GraphLfWorldErrorKind::Core => FutureCvErrorKind::Core,
    };
    let mut out = FutureCvError::new(kind, err.field, err.origin, err.reason);
    out.core_code = err.core_code;
    out
}

/// `FutureCVAdapterTimeMixer` 包装模型。
#[derive(Clone, Debug)]
pub struct FutureCvAdapterTimeMixer {
    pub config: FutureCvAdapterTimeMixerConfig,
    inner: TimeMixer,
    output_head: LinearParams,
    quality_bias: LinearParams,
    quality_head: Option<IndependentQualityHead>,
    quality_head_params: Option<NamedTensors>,
}

impl FutureCvAdapterTimeMixer {
    /// 返回全部可训练参数的键名与形状清单（不含 `inner` 冻结缓冲）。
    pub fn param_specs(
        cfg: &FutureCvAdapterTimeMixerConfig,
    ) -> Result<Vec<(String, Vec<usize>)>, GraphLfWorldError> {
        let origin = FUTURE_CV_ADAPTER_TIMEMIXER_ID;
        cfg.validate(origin)?;
        let stage = cfg.stage()?;
        let combined = cfg.combined_in_dim(origin)?;
        let qd = cfg.quality_dim(origin)?;
        let inner_cfg = cfg.inner_config(origin)?;

        let mut specs: Vec<(String, Vec<usize>)> = TimeMixer::param_specs(&inner_cfg)?
            .into_iter()
            .map(|(k, shape)| (qualify_inner(&k), shape))
            .collect();
        specs.push(("output_head.weight".to_owned(), vec![cfg.c_out, combined]));
        specs.push(("output_head.bias".to_owned(), vec![cfg.c_out]));
        specs.push(("quality_bias.weight".to_owned(), vec![cfg.c_out, qd]));
        specs.push(("quality_bias.bias".to_owned(), vec![cfg.c_out]));
        if !stage.is_process_pretrain() {
            let in_dim = cfg.c_out + qd;
            let hidden_dim = cfg.d_model.max(16);
            specs.push(("quality_head.network.0.weight".to_owned(), vec![in_dim]));
            specs.push(("quality_head.network.0.bias".to_owned(), vec![in_dim]));
            specs.push((
                "quality_head.network.1.weight".to_owned(),
                vec![hidden_dim, in_dim],
            ));
            specs.push(("quality_head.network.1.bias".to_owned(), vec![hidden_dim]));
            specs.push((
                "quality_head.network.4.weight".to_owned(),
                vec![1, hidden_dim],
            ));
            specs.push(("quality_head.network.4.bias".to_owned(), vec![1]));
        }
        Ok(specs)
    }

    /// 返回全部 `f32` 冻结缓冲区键名与形状清单（含 `inner.enc_embedding.position_embedding.pe` 与固定时间查表）。
    pub fn buffer_specs(
        cfg: &FutureCvAdapterTimeMixerConfig,
    ) -> Result<Vec<(String, Vec<usize>)>, GraphLfWorldError> {
        let origin = FUTURE_CV_ADAPTER_TIMEMIXER_ID;
        cfg.validate(origin)?;
        let inner_cfg = cfg.inner_config(origin)?;
        Ok(TimeMixer::buffer_specs(&inner_cfg)?
            .into_iter()
            .map(|(k, shape)| (qualify_inner(&k), shape))
            .collect())
    }

    pub fn expected_param_keys(
        cfg: &FutureCvAdapterTimeMixerConfig,
    ) -> Result<BTreeSet<String>, GraphLfWorldError> {
        Ok(Self::param_specs(cfg)?
            .into_iter()
            .map(|(k, _)| k)
            .collect())
    }

    pub fn expected_buffer_keys(
        cfg: &FutureCvAdapterTimeMixerConfig,
    ) -> Result<BTreeSet<String>, GraphLfWorldError> {
        Ok(Self::buffer_specs(cfg)?
            .into_iter()
            .map(|(k, _)| k)
            .collect())
    }

    /// 按确定性 `InitSpec` 与 `seed` 初始化全部可训练参数，并构造冻结缓冲区。
    pub fn init(
        cfg: FutureCvAdapterTimeMixerConfig,
        spec: &InitSpec,
        seed: u64,
    ) -> Result<Self, GraphLfWorldError> {
        let origin = FUTURE_CV_ADAPTER_TIMEMIXER_ID;
        cfg.validate(origin)?;
        spec.validate(origin).map_err(GraphLfWorldError::from)?;
        let inner_cfg = cfg.inner_config(origin)?;
        let inner = TimeMixer::init_with_prefix(inner_cfg, spec, seed, INNER_PREFIX, origin)?;

        let mut params = NamedTensors::new();
        inner.insert_named_parameters_with_prefix(INNER_PREFIX, &mut params);

        let stage = cfg.stage()?;
        let combined = cfg.combined_in_dim(origin)?;
        let qd = cfg.quality_dim(origin)?;
        let mut head_specs = vec![
            ("output_head.weight".to_owned(), vec![cfg.c_out, combined]),
            ("output_head.bias".to_owned(), vec![cfg.c_out]),
            ("quality_bias.weight".to_owned(), vec![cfg.c_out, qd]),
            ("quality_bias.bias".to_owned(), vec![cfg.c_out]),
        ];
        if !stage.is_process_pretrain() {
            let in_dim = cfg.c_out + qd;
            let hidden_dim = cfg.d_model.max(16);
            head_specs.push(("quality_head.network.0.weight".to_owned(), vec![in_dim]));
            head_specs.push(("quality_head.network.0.bias".to_owned(), vec![in_dim]));
            head_specs.push((
                "quality_head.network.1.weight".to_owned(),
                vec![hidden_dim, in_dim],
            ));
            head_specs.push(("quality_head.network.1.bias".to_owned(), vec![hidden_dim]));
            head_specs.push((
                "quality_head.network.4.weight".to_owned(),
                vec![1, hidden_dim],
            ));
            head_specs.push(("quality_head.network.4.bias".to_owned(), vec![1]));
        }
        for (key, shape) in head_specs {
            let t = spec
                .gen_tensor(seed, &key, &shape, origin)
                .map_err(GraphLfWorldError::from)?;
            params.insert(key, t);
        }

        let mut bufs = NamedTensors::new();
        inner.insert_f32_buffers_with_prefix(INNER_PREFIX, &mut bufs)?;
        Self::from_named(cfg, &params, Some(&bufs))
    }

    /// 从严格匹配的具名参数与可选 `f32` 缓冲区加载模型（缺键或多键一律拒绝）。
    pub fn from_named(
        cfg: FutureCvAdapterTimeMixerConfig,
        params: &NamedTensors,
        f32_buffers: Option<&NamedTensors>,
    ) -> Result<Self, GraphLfWorldError> {
        let origin = FUTURE_CV_ADAPTER_TIMEMIXER_ID;
        cfg.validate(origin)?;
        let expected_params = Self::expected_param_keys(&cfg)?;
        check_exact_keys(params, &expected_params, origin, "参数")?;
        for (k, v) in params {
            check_finite_f32(v, origin, k)?;
        }
        if let Some(buf) = f32_buffers {
            let expected_bufs = Self::expected_buffer_keys(&cfg)?;
            check_exact_keys(buf, &expected_bufs, origin, "缓冲")?;
            for (k, v) in buf {
                check_finite_f32(v, origin, k)?;
            }
        }

        let inner_cfg = cfg.inner_config(origin)?;
        let inner = TimeMixer::from_prefixed(inner_cfg, params, f32_buffers, INNER_PREFIX, origin)?;

        let combined = cfg.combined_in_dim(origin)?;
        let qd = cfg.quality_dim(origin)?;
        let output_head = load_linear(params, "output_head", cfg.c_out, combined, origin)?;
        let quality_bias = load_linear(params, "quality_bias", cfg.c_out, qd, origin)?;

        let stage = cfg.stage()?;
        let (quality_head, quality_head_params) = if stage.is_process_pretrain() {
            (None, None)
        } else {
            let mut qh_order = Vec::with_capacity(QUALITY_HEAD_KEYS.len());
            let qh = IndependentQualityHead::from_named(
                params,
                &mut qh_order,
                cfg.c_out,
                qd,
                cfg.d_model,
            )
            .map_err(|_| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    "quality_head",
                    origin,
                    "独立质量头权重缺失或形状不符",
                )
            })?;
            let mut qh_map = NamedTensors::new();
            for key in QUALITY_HEAD_KEYS {
                let t = params.get(key).ok_or_else(|| {
                    GraphLfWorldError::new(
                        GraphLfWorldErrorKind::IncompatibleCheckpoint,
                        key,
                        origin,
                        "缺少必需质量头权重键",
                    )
                })?;
                qh_map.insert(key.to_owned(), t.clone());
            }
            (Some(qh), Some(qh_map))
        };

        Ok(Self {
            config: cfg,
            inner,
            output_head,
            quality_bias,
            quality_head,
            quality_head_params,
        })
    }

    /// 兼容旧检查点加载：当 `joint` 阶段完全缺失 `quality_head.*` 时注入零输出默认质量头，
    /// 半缺或键名异常时一律拒绝。
    pub fn from_legacy_compat(
        cfg: FutureCvAdapterTimeMixerConfig,
        params: &NamedTensors,
        f32_buffers: Option<&NamedTensors>,
    ) -> Result<Self, GraphLfWorldError> {
        let origin = FUTURE_CV_ADAPTER_TIMEMIXER_ID;
        cfg.validate(origin)?;
        let mut merged = params.clone();
        if !cfg.stage()?.is_process_pretrain() {
            let qd = cfg.quality_dim(origin)?;
            inject_legacy_quality_head(&mut merged, cfg.c_out, qd, cfg.d_model, origin)
                .map_err(GraphLfWorldError::from)?;
        }
        Self::from_named(cfg, &merged, f32_buffers)
    }

    /// 保留当前冻结缓冲区（`pe` 与 `FixedEmbedding` 表），将全部可训练参数重绑定到新变量表。
    pub fn rebind_vars(&self, vars: &NamedTensors) -> Result<Self, GraphLfWorldError> {
        let origin = FUTURE_CV_ADAPTER_TIMEMIXER_ID;
        let expected_params = Self::expected_param_keys(&self.config)?;
        check_exact_keys(vars, &expected_params, origin, "参数")?;
        for (k, v) in vars {
            check_finite_f32(v, origin, k)?;
        }
        let inner = self
            .inner
            .rebind_prefixed_vars(vars, INNER_PREFIX, origin)?;
        let combined = self.config.combined_in_dim(origin)?;
        let qd = self.config.quality_dim(origin)?;
        let output_head = load_linear(vars, "output_head", self.config.c_out, combined, origin)?;
        let quality_bias = load_linear(vars, "quality_bias", self.config.c_out, qd, origin)?;
        let (quality_head, quality_head_params) = if self.config.stage()?.is_process_pretrain() {
            (None, None)
        } else {
            let mut qh_order = Vec::with_capacity(QUALITY_HEAD_KEYS.len());
            let qh = IndependentQualityHead::from_named(
                vars,
                &mut qh_order,
                self.config.c_out,
                qd,
                self.config.d_model,
            )
            .map_err(|_| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    "quality_head",
                    origin,
                    "重绑定独立质量头权重失败",
                )
            })?;
            let mut qh_map = NamedTensors::new();
            for key in QUALITY_HEAD_KEYS {
                let t = vars.get(key).ok_or_else(|| {
                    GraphLfWorldError::new(
                        GraphLfWorldErrorKind::IncompatibleCheckpoint,
                        key,
                        origin,
                        "缺少必需质量头权重键",
                    )
                })?;
                qh_map.insert(key.to_owned(), t.clone());
            }
            (Some(qh), Some(qh_map))
        };
        Ok(Self {
            config: self.config.clone(),
            inner,
            output_head,
            quality_bias,
            quality_head,
            quality_head_params,
        })
    }

    /// 返回将 `quality_head` 末层权重与偏置清零的副本（对应独立质量头零初始化契约）。
    pub fn with_zero_init_quality_head(&self) -> Result<Self, GraphLfWorldError> {
        let origin = FUTURE_CV_ADAPTER_TIMEMIXER_ID;
        if self.quality_head.is_none() {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "quality_head",
                origin,
                "当前阶段未启用独立质量头",
            ));
        }
        let mut params = self.named_parameters();
        let hidden_dim = self.config.d_model.max(16);
        let z_w = Tensor::zeros((1, hidden_dim), DType::F32, &Device::Cpu)
            .map_err(|e| tensor_err(origin, "quality_head.network.4.weight", e))?;
        let z_b = Tensor::zeros((1,), DType::F32, &Device::Cpu)
            .map_err(|e| tensor_err(origin, "quality_head.network.4.bias", e))?;
        params.insert("quality_head.network.4.weight".to_owned(), z_w);
        params.insert("quality_head.network.4.bias".to_owned(), z_b);
        self.rebind_vars(&params)
    }

    pub fn has_quality_head(&self) -> bool {
        self.quality_head.is_some()
    }

    pub fn is_responsive_config(&self) -> bool {
        self.config.seq_len >= self.config.pred_len
    }

    pub fn can_respond(&self) -> bool {
        self.is_responsive_config()
    }

    pub fn require_respond(&self) -> Result<&dyn Respond, FutureCvError> {
        if !self.can_respond() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::UnsupportedCapability,
                "Respond",
                FUTURE_CV_ADAPTER_TIMEMIXER_ID,
                "当前配置未证实对 future_cv 敏感，禁止声明 Respond",
            ));
        }
        Ok(self)
    }

    /// 构造送入 `inner`（`TimeMixer`）的拼接输入与全零 5 列时间标记。
    pub fn build_inner_inputs(
        &self,
        x_hist: &Tensor,
        future_cv: &Tensor,
    ) -> Result<(Tensor, Tensor, usize), GraphLfWorldError> {
        let origin = FUTURE_CV_ADAPTER_TIMEMIXER_ID;
        check_finite_f32(x_hist, origin, "x_hist")?;
        check_finite_f32(future_cv, origin, "future_cv")?;
        let (bh, sl, hf) = x_hist
            .dims3()
            .map_err(|e| tensor_err(origin, "x_hist", e))?;
        let (bf, pl, ff) = future_cv
            .dims3()
            .map_err(|e| tensor_err(origin, "future_cv", e))?;
        if bh == 0 || bh != bf || sl != self.config.seq_len || hf != self.config.n_hist_features {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_hist",
                origin,
                "x_hist 或批次形状与配置不符",
            ));
        }
        if pl != self.config.pred_len || ff != self.config.n_future_cv_features {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "future_cv",
                origin,
                "future_cv 形状与配置不符",
            ));
        }
        if self.config.seq_len < self.config.pred_len {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "seq_len",
                origin,
                "FutureCVAdapterTimeMixer 要求 seq_len 不小于 pred_len",
            ));
        }
        let pad_steps = self.config.seq_len - self.config.pred_len;
        let future_pad = if pad_steps > 0 {
            let zeros = Tensor::zeros((bh, pad_steps, ff), DType::F32, &Device::Cpu)
                .map_err(|e| tensor_err(origin, "future_cv", e))?;
            Tensor::cat(&[&zeros, future_cv], 1).map_err(|e| tensor_err(origin, "future_cv", e))?
        } else {
            future_cv.clone()
        };
        let x_enc =
            Tensor::cat(&[x_hist, &future_pad], 2).map_err(|e| tensor_err(origin, "x_enc", e))?;
        let x_mark_enc = Tensor::zeros(
            (bh, self.config.seq_len, TIME_MARK_COLS),
            DType::F32,
            &Device::Cpu,
        )
        .map_err(|e| tensor_err(origin, "x_mark_enc", e))?;
        Ok((x_enc, x_mark_enc, pad_steps))
    }

    /// 执行世界模型前向：`y_baseline` 与 `y_history` 仅保留接口兼容且严格不参与计算。
    pub fn forward(
        &self,
        inputs: &FutureCvInputs<'_>,
    ) -> Result<FutureCvOutput, GraphLfWorldError> {
        let origin = FUTURE_CV_ADAPTER_TIMEMIXER_ID;
        let (x_enc, x_mark_enc, _) = self.build_inner_inputs(inputs.x_hist, inputs.future_cv)?;
        let batch = x_enc.dim(0).map_err(|e| tensor_err(origin, "x_enc", e))?;
        check_finite_f32(inputs.quality_ctx, origin, "quality_ctx")?;
        let (qb, qd) = inputs
            .quality_ctx
            .dims2()
            .map_err(|e| tensor_err(origin, "quality_ctx", e))?;
        let expected_qd = self.config.quality_dim(origin)?;
        if qb != batch || qd != expected_qd {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "quality_ctx",
                origin,
                "quality_ctx 形状与配置不符",
            ));
        }

        let inner_out = self
            .inner
            .forward(&x_enc, Some(&x_mark_enc), None, None, None)?;
        let total_steps = inner_out
            .dim(1)
            .map_err(|e| tensor_err(origin, "inner_out", e))?;
        if total_steps < self.config.pred_len {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::Tensor,
                "inner_out",
                origin,
                "骨干输出时间步数小于 pred_len",
            ));
        }
        let y_step_inner = inner_out
            .narrow(1, total_steps - self.config.pred_len, self.config.pred_len)
            .map_err(|e| tensor_err(origin, "inner_out", e))?;
        let y_step = self
            .output_head
            .forward(&y_step_inner)
            .map_err(|e| tensor_err(origin, "output_head", e))?;
        let bias = self
            .quality_bias
            .forward(inputs.quality_ctx)
            .and_then(|t| t.unsqueeze(1))
            .map_err(|e| tensor_err(origin, "quality_bias", e))?;
        let y_main = y_step
            .broadcast_add(&bias)
            .map_err(|e| tensor_err(origin, "quality_bias", e))?;

        match &self.quality_head {
            None => Ok(FutureCvOutput::ProcessOnly { y_main, aux: None }),
            Some(qh) => {
                let y_quality = qh
                    .forward(&y_main, inputs.quality_ctx)
                    .map_err(|e| tensor_err(origin, "quality_head", e))?;
                Ok(FutureCvOutput::Joint {
                    y_main,
                    y_quality,
                    aux: None,
                })
            }
        }
    }

    pub fn encode_safetensors(&self) -> Result<Vec<u8>, GraphLfWorldError> {
        let bufs = self.f32_buffers()?;
        encode_multiscale_mamba_safetensors(&self.named_parameters(), &bufs)
            .map_err(GraphLfWorldError::from)
    }

    pub fn to_safetensors_bytes(&self) -> Result<Vec<u8>, GraphLfWorldError> {
        self.encode_safetensors()
    }

    pub fn decode_from_safetensors(
        cfg: FutureCvAdapterTimeMixerConfig,
        bytes: &[u8],
    ) -> Result<Self, GraphLfWorldError> {
        let origin = FUTURE_CV_ADAPTER_TIMEMIXER_ID;
        cfg.validate(origin)?;
        let param_keys = Self::expected_param_keys(&cfg)?;
        let buf_keys = Self::expected_buffer_keys(&cfg)?;
        let all = decode_multiscale_mamba_safetensors(bytes).map_err(GraphLfWorldError::from)?;
        let mut params = NamedTensors::new();
        let mut buffers = NamedTensors::new();
        for (k, v) in all {
            if param_keys.contains(&k) {
                params.insert(k, v);
            } else if buf_keys.contains(&k) {
                buffers.insert(k, v);
            } else {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    k,
                    origin,
                    "存在未登记的检查点键",
                ));
            }
        }
        Self::from_named(cfg, &params, Some(&buffers))
    }

    pub fn from_safetensors_bytes(
        cfg: FutureCvAdapterTimeMixerConfig,
        bytes: &[u8],
    ) -> Result<Self, GraphLfWorldError> {
        Self::decode_from_safetensors(cfg, bytes)
    }
}

impl GraphLfWorldModel for FutureCvAdapterTimeMixer {
    fn id(&self) -> &'static str {
        FUTURE_CV_ADAPTER_TIMEMIXER_ID
    }

    fn task(&self) -> &str {
        &self.config.task_name
    }

    fn input_channels(&self) -> usize {
        self.config.n_hist_features
    }

    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        self.inner
            .insert_named_parameters_with_prefix(INNER_PREFIX, &mut out);
        out.insert(
            "output_head.weight".to_owned(),
            self.output_head.weight.clone(),
        );
        if let Some(b) = &self.output_head.bias {
            out.insert("output_head.bias".to_owned(), b.clone());
        }
        out.insert(
            "quality_bias.weight".to_owned(),
            self.quality_bias.weight.clone(),
        );
        if let Some(b) = &self.quality_bias.bias {
            out.insert("quality_bias.bias".to_owned(), b.clone());
        }
        if let Some(qh_params) = &self.quality_head_params {
            for (k, v) in qh_params {
                out.insert(k.clone(), v.clone());
            }
        }
        out
    }

    fn f32_buffers(&self) -> Result<NamedTensors, GraphLfWorldError> {
        let mut out = NamedTensors::new();
        self.inner
            .insert_f32_buffers_with_prefix(INNER_PREFIX, &mut out)?;
        Ok(out)
    }

    fn config_json(&self) -> Result<Value, GraphLfWorldError> {
        serde_json::to_value(&self.config).map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "config",
                FUTURE_CV_ADAPTER_TIMEMIXER_ID,
                "FutureCVAdapterTimeMixer 配置序列化失败",
            )
        })
    }
}

impl Respond for FutureCvAdapterTimeMixer {
    fn respond_forward(
        &self,
        inputs: &FutureCvInputs<'_>,
    ) -> Result<FutureCvOutput, FutureCvError> {
        if !self.is_responsive_config() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::UnsupportedCapability,
                "Respond",
                FUTURE_CV_ADAPTER_TIMEMIXER_ID,
                "当前配置未证实对 future_cv 敏感，禁止调用 Respond",
            ));
        }
        self.forward(inputs).map_err(graph_err_to_future_cv_err)
    }
}
