//! `LFCondTimeMixerWorld` CPU `f32` 原生实现（#25，4.0.1-cpu-8，`mamba_ssm_used=false`）。
//!
//! 严格对齐上游 `LFCondMambaMoEWorld.py::LFCondTimeMixerWorld`（`_LFConditionedForecastWorldBase`）：
//! - 以 `backbone.` 前缀复用 `TimeMixer` 作为多尺度高频预测骨干；
//! - 将冻结缓冲 `backbone.enc_embedding.position_embedding.pe`（及 `embed="fixed"` 时的
//!   `FixedEmbedding` 冻结表）隔离在 `f32_buffers()` 中，严禁进入 `named_parameters()` 与 `weights_sha256()`；
//! - 复用 `lfcond_shared` 的 `LfGru`、`LFContextFiLM`、`QualityRiskHead` 与 `align_time_marks`
//!   （按 `embed="timeF"` 与 `freq` 推断目标宽度，对 3D 时间标记补零或截断）；
//! - 纯函数式 `forward`（无原地修改），输入反传状态恒为 `"ok"`。

use std::collections::BTreeSet;

use candle_core::Tensor;
use its_nn::tensor_ops::linear_nd_f32;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::graph_lf_world::lfcond_shared::{
    LFContextFiLM, LfGru, LfInputMode, QualityRiskHead, align_time_marks, apply_optional_film,
    decode_glw_safetensors, encode_glw_safetensors, encode_lf_context_opt, wrap_leaf_vars,
};
use crate::graph_lf_world::timemixer::{TimeMixer, TimeMixerConfig};
use crate::graph_lf_world::{
    GraphLfWorldError, GraphLfWorldErrorKind, GraphLfWorldModel, InitSpec,
    LFCOND_TIMEMIXER_WORLD_ID, NamedTensors, check_dropout_zero, check_exact_keys,
    check_finite_f32, require_f32, tensor_err,
};

const BACKBONE_PREFIX: &str = "backbone";

fn default_task_name() -> String {
    "long_term_forecast".to_owned()
}

fn default_c_out_one() -> usize {
    1
}

fn default_film_hidden() -> usize {
    LFContextFiLM::DEFAULT_HIDDEN_DIM
}

fn default_quality_knot_count() -> usize {
    4
}

fn default_down_sampling_window() -> usize {
    2
}

fn default_down_sampling_layers() -> usize {
    2
}

fn default_down_sampling_method() -> String {
    "avg".to_owned()
}

fn default_e_layers() -> usize {
    2
}

fn default_d_model() -> usize {
    64
}

fn default_embed() -> String {
    "timeF".to_owned()
}

fn default_freq() -> String {
    "t".to_owned()
}

fn default_use_norm() -> usize {
    1
}

fn default_moving_avg() -> usize {
    25
}

fn default_decomp_method() -> String {
    "moving_avg".to_owned()
}

fn default_top_k() -> usize {
    5
}

fn qualify_backbone(key: &str) -> String {
    format!("{BACKBONE_PREFIX}.{key}")
}

/// `LFCondTimeMixerWorld` 配置（严格拒绝未知字段）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LfCondTimeMixerWorldConfig {
    #[serde(default = "default_task_name")]
    pub task_name: String,
    pub seq_len: usize,
    pub pred_len: usize,
    #[serde(default)]
    pub label_len: Option<usize>,
    pub n_points: usize,
    #[serde(default = "default_c_out_one")]
    pub c_out: usize,
    pub n_lf_features: usize,
    #[serde(default)]
    pub lf_input_mode: LfInputMode,
    #[serde(default)]
    pub lf_encoder_hidden_dim: Option<usize>,
    #[serde(default)]
    pub lf_feature_modulation: bool,
    #[serde(default = "default_film_hidden")]
    pub lf_feature_modulation_hidden_dim: usize,
    #[serde(default = "default_quality_knot_count")]
    pub quality_knot_count: usize,
    #[serde(default)]
    pub quality_head_hidden_dim: Option<usize>,
    #[serde(default = "default_down_sampling_window")]
    pub down_sampling_window: usize,
    #[serde(default = "default_down_sampling_layers")]
    pub down_sampling_layers: usize,
    #[serde(default = "default_down_sampling_method")]
    pub down_sampling_method: String,
    #[serde(default)]
    pub channel_independence: usize,
    #[serde(default = "default_e_layers")]
    pub e_layers: usize,
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    #[serde(default)]
    pub d_ff: Option<usize>,
    #[serde(default = "default_embed")]
    pub embed: String,
    #[serde(default = "default_freq")]
    pub freq: String,
    #[serde(default = "default_use_norm")]
    pub use_norm: usize,
    #[serde(default = "default_moving_avg")]
    pub moving_avg: usize,
    #[serde(default = "default_decomp_method")]
    pub decomp_method: String,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub dropout: f64,
}

impl LfCondTimeMixerWorldConfig {
    pub fn eff_label_len(&self) -> usize {
        self.label_len
            .unwrap_or_else(|| self.pred_len.max(self.seq_len / 2))
    }

    pub fn eff_lf_encoder_hidden_dim(&self) -> usize {
        self.lf_encoder_hidden_dim.unwrap_or(self.n_lf_features)
    }

    pub fn lf_context_dim(&self) -> usize {
        match self.lf_input_mode {
            LfInputMode::Vector => self.n_lf_features,
            LfInputMode::Sequence => self.eff_lf_encoder_hidden_dim(),
        }
    }

    pub fn eff_quality_hidden_dim(&self) -> usize {
        QualityRiskHead::eff_hidden_dim(self.n_points, self.quality_head_hidden_dim)
    }

    pub fn eff_d_ff(&self) -> usize {
        self.d_ff.unwrap_or_else(|| (self.n_points * 8).max(128))
    }

    /// 对齐上游 `_infer_time_mark_dim`：仅在 `embed == "timeF"` 时按 `freq` 映射目标时间标记宽度。
    pub fn inferred_time_mark_dim(&self) -> Option<usize> {
        if self.embed != "timeF" {
            return None;
        }
        match self.freq.as_str() {
            "h" => Some(4),
            "t" => Some(5),
            "s" => Some(6),
            "m" | "a" => Some(1),
            "w" => Some(2),
            "d" | "b" => Some(3),
            _ => None,
        }
    }

    pub fn backbone_config(&self) -> TimeMixerConfig {
        TimeMixerConfig {
            task_name: self.task_name.clone(),
            seq_len: self.seq_len,
            label_len: self.eff_label_len(),
            pred_len: self.pred_len,
            down_sampling_window: self.down_sampling_window,
            down_sampling_layers: self.down_sampling_layers,
            down_sampling_method: self.down_sampling_method.clone(),
            channel_independence: self.channel_independence,
            e_layers: self.e_layers,
            d_model: self.d_model,
            d_ff: self.eff_d_ff(),
            enc_in: self.n_points,
            c_out: self.n_points,
            embed: self.embed.clone(),
            freq: self.freq.clone(),
            dropout: self.dropout,
            use_norm: self.use_norm,
            decomp_method: self.decomp_method.clone(),
            moving_avg: self.moving_avg,
            top_k: self.top_k,
            num_class: 1,
        }
    }

    pub fn validate(&self) -> Result<(), GraphLfWorldError> {
        let origin = LFCOND_TIMEMIXER_WORLD_ID;
        check_dropout_zero(self.dropout, origin)?;
        if !matches!(
            self.task_name.as_str(),
            "long_term_forecast" | "short_term_forecast"
        ) {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::UnsupportedTask,
                "task_name",
                origin,
                "LFCondTimeMixerWorld 仅支持预测任务",
            ));
        }
        if self.seq_len == 0
            || self.pred_len == 0
            || self.n_points == 0
            || self.c_out == 0
            || self.n_lf_features == 0
            || self.lf_context_dim() == 0
        {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "config",
                origin,
                "LFCondTimeMixerWorld 维度配置非法",
            ));
        }
        if self.lf_feature_modulation && self.lf_feature_modulation_hidden_dim == 0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "lf_feature_modulation_hidden_dim",
                origin,
                "FiLM 隐藏维度须为正",
            ));
        }
        self.backbone_config().validate(origin)?;
        Ok(())
    }
}

/// `LFCondTimeMixerWorld` 双输入低频条件世界模型。
#[derive(Clone, Debug)]
pub struct LfCondTimeMixerWorld {
    pub config: LfCondTimeMixerWorldConfig,
    pub backbone: TimeMixer,
    pub lf_encoder: Option<LfGru>,
    pub lf_feature_modulation: Option<LFContextFiLM>,
    pub quality_head: QualityRiskHead,
    pub output_projection_w: Tensor,
    pub output_projection_b: Tensor,
}

impl LfCondTimeMixerWorld {
    /// 返回全部可训练参数的键名与形状清单（不含 `backbone` 冻结缓冲）。
    pub fn param_specs(
        cfg: &LfCondTimeMixerWorldConfig,
    ) -> Result<Vec<(String, Vec<usize>)>, GraphLfWorldError> {
        let origin = LFCOND_TIMEMIXER_WORLD_ID;
        cfg.validate()?;
        let lf_ctx_dim = cfg.lf_context_dim();
        let q_hidden = cfg.eff_quality_hidden_dim();

        let mut specs: Vec<(String, Vec<usize>)> = TimeMixer::param_specs(&cfg.backbone_config())?
            .into_iter()
            .map(|(k, shape)| (qualify_backbone(&k), shape))
            .collect();
        if cfg.lf_input_mode == LfInputMode::Sequence {
            let h = cfg.eff_lf_encoder_hidden_dim();
            let g = h.checked_mul(3).ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidConfig,
                    "lf_encoder",
                    origin,
                    "GRU 门控维度溢出",
                )
            })?;
            specs.push((
                "lf_encoder.weight_ih_l0".to_owned(),
                vec![g, cfg.n_lf_features],
            ));
            specs.push(("lf_encoder.weight_hh_l0".to_owned(), vec![g, h]));
            specs.push(("lf_encoder.bias_ih_l0".to_owned(), vec![g]));
            specs.push(("lf_encoder.bias_hh_l0".to_owned(), vec![g]));
        }
        if cfg.lf_feature_modulation {
            let out_dim = cfg.n_points.checked_mul(2).ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidConfig,
                    "lf_feature_modulation",
                    origin,
                    "FiLM 输出维度溢出",
                )
            })?;
            let h = cfg.lf_feature_modulation_hidden_dim;
            specs.push((
                "lf_feature_modulation.mlp.0.weight".to_owned(),
                vec![h, lf_ctx_dim],
            ));
            specs.push(("lf_feature_modulation.mlp.0.bias".to_owned(), vec![h]));
            specs.push((
                "lf_feature_modulation.mlp.2.weight".to_owned(),
                vec![out_dim, h],
            ));
            specs.push(("lf_feature_modulation.mlp.2.bias".to_owned(), vec![out_dim]));
        }
        specs.extend(QualityRiskHead::param_specs(
            "quality_head",
            cfg.n_points,
            lf_ctx_dim,
            cfg.quality_knot_count,
            q_hidden,
            1,
        ));
        specs.push((
            "output_projection.weight".to_owned(),
            vec![cfg.c_out, cfg.n_points],
        ));
        specs.push(("output_projection.bias".to_owned(), vec![cfg.c_out]));
        Ok(specs)
    }

    /// 返回全部 `f32` 冻结缓冲区键名与形状清单（含 `backbone.enc_embedding.position_embedding.pe`
    /// 及 `embed == "fixed"` 时的 `FixedEmbedding` 表）。
    pub fn buffer_specs(
        cfg: &LfCondTimeMixerWorldConfig,
    ) -> Result<Vec<(String, Vec<usize>)>, GraphLfWorldError> {
        cfg.validate()?;
        Ok(TimeMixer::buffer_specs(&cfg.backbone_config())?
            .into_iter()
            .map(|(k, shape)| (qualify_backbone(&k), shape))
            .collect())
    }

    pub fn expected_param_keys(
        cfg: &LfCondTimeMixerWorldConfig,
    ) -> Result<BTreeSet<String>, GraphLfWorldError> {
        Ok(Self::param_specs(cfg)?
            .into_iter()
            .map(|(k, _)| k)
            .collect())
    }

    pub fn expected_buffer_keys(
        cfg: &LfCondTimeMixerWorldConfig,
    ) -> Result<BTreeSet<String>, GraphLfWorldError> {
        Ok(Self::buffer_specs(cfg)?
            .into_iter()
            .map(|(k, _)| k)
            .collect())
    }

    /// 按确定性 `InitSpec` 与 `seed` 初始化全部可训练参数，并构造冻结缓冲区。
    pub fn init(
        cfg: LfCondTimeMixerWorldConfig,
        spec: &InitSpec,
        seed: u64,
    ) -> Result<Self, GraphLfWorldError> {
        let origin = LFCOND_TIMEMIXER_WORLD_ID;
        cfg.validate()?;
        spec.validate(origin).map_err(GraphLfWorldError::from)?;

        let bb_init = TimeMixer::init_with_prefix(
            cfg.backbone_config(),
            spec,
            seed,
            BACKBONE_PREFIX,
            origin,
        )?;
        let mut params = NamedTensors::new();
        bb_init.insert_named_parameters_with_prefix(BACKBONE_PREFIX, &mut params);

        if cfg.lf_input_mode == LfInputMode::Sequence {
            LfGru::init_params(
                spec,
                seed,
                "lf_encoder",
                cfg.n_lf_features,
                cfg.eff_lf_encoder_hidden_dim(),
                &mut params,
                origin,
            )?;
        }
        let lf_ctx_dim = cfg.lf_context_dim();
        if cfg.lf_feature_modulation {
            LFContextFiLM::init_params(
                spec,
                seed,
                "lf_feature_modulation",
                lf_ctx_dim,
                cfg.n_points,
                cfg.lf_feature_modulation_hidden_dim,
                &mut params,
                origin,
            )?;
        }
        QualityRiskHead::init_params(
            spec,
            seed,
            "quality_head",
            cfg.n_points,
            lf_ctx_dim,
            cfg.quality_knot_count,
            cfg.eff_quality_hidden_dim(),
            1,
            &mut params,
            origin,
        )?;
        params.insert(
            "output_projection.weight".into(),
            spec.gen_tensor(
                seed,
                "output_projection.weight",
                &[cfg.c_out, cfg.n_points],
                origin,
            )
            .map_err(GraphLfWorldError::from)?,
        );
        params.insert(
            "output_projection.bias".into(),
            spec.gen_tensor(seed, "output_projection.bias", &[cfg.c_out], origin)
                .map_err(GraphLfWorldError::from)?,
        );

        let mut bufs = NamedTensors::new();
        bb_init.insert_f32_buffers_with_prefix(BACKBONE_PREFIX, &mut bufs)?;
        Self::from_named(cfg, &params, Some(&bufs))
    }

    fn build_heads(
        cfg: &LfCondTimeMixerWorldConfig,
        leaf_params: &NamedTensors,
        origin: &str,
    ) -> Result<
        (
            Option<LfGru>,
            Option<LFContextFiLM>,
            QualityRiskHead,
            Tensor,
            Tensor,
        ),
        GraphLfWorldError,
    > {
        let lf_ctx_dim = cfg.lf_context_dim();
        let q_hidden = cfg.eff_quality_hidden_dim();
        let lf_encoder = if cfg.lf_input_mode == LfInputMode::Sequence {
            Some(LfGru::from_named(
                "lf_encoder",
                cfg.n_lf_features,
                cfg.eff_lf_encoder_hidden_dim(),
                leaf_params,
                origin,
            )?)
        } else {
            None
        };
        let lf_feature_modulation = if cfg.lf_feature_modulation {
            Some(LFContextFiLM::from_named(
                "lf_feature_modulation",
                lf_ctx_dim,
                cfg.n_points,
                cfg.lf_feature_modulation_hidden_dim,
                leaf_params,
                origin,
            )?)
        } else {
            None
        };
        let quality_head = QualityRiskHead::from_named(
            "quality_head",
            cfg.n_points,
            lf_ctx_dim,
            cfg.pred_len,
            cfg.quality_knot_count,
            q_hidden,
            1,
            leaf_params,
            origin,
        )?;
        let output_projection_w = require_f32(
            leaf_params,
            "output_projection.weight",
            &[cfg.c_out, cfg.n_points],
            origin,
        )?;
        let output_projection_b =
            require_f32(leaf_params, "output_projection.bias", &[cfg.c_out], origin)?;
        Ok((
            lf_encoder,
            lf_feature_modulation,
            quality_head,
            output_projection_w,
            output_projection_b,
        ))
    }

    /// 从严格匹配的具名参数与可选 `f32` 缓冲区加载模型（缺键、多键或非有限值一律拒绝）。
    ///
    /// 全部可训练参数均包装为独立叶子 `Var`，直接支持 CPU `f32` 反传求导。
    pub fn from_named(
        cfg: LfCondTimeMixerWorldConfig,
        params: &NamedTensors,
        f32_buffers: Option<&NamedTensors>,
    ) -> Result<Self, GraphLfWorldError> {
        let origin = LFCOND_TIMEMIXER_WORLD_ID;
        cfg.validate()?;
        let expected_params = Self::expected_param_keys(&cfg)?;
        check_exact_keys(params, &expected_params, origin, "参数")?;
        for (k, v) in params {
            check_finite_f32(v, origin, k)?;
        }
        if let Some(buf) = f32_buffers {
            let expected_bufs = Self::expected_buffer_keys(&cfg)?;
            check_exact_keys(buf, &expected_bufs, origin, "浮点缓冲")?;
            for (k, v) in buf {
                check_finite_f32(v, origin, k)?;
            }
        }

        let leaf_params = wrap_leaf_vars(params, origin)?;
        let backbone = TimeMixer::from_prefixed(
            cfg.backbone_config(),
            &leaf_params,
            f32_buffers,
            BACKBONE_PREFIX,
            origin,
        )?;
        let (
            lf_encoder,
            lf_feature_modulation,
            quality_head,
            output_projection_w,
            output_projection_b,
        ) = Self::build_heads(&cfg, &leaf_params, origin)?;

        Ok(Self {
            config: cfg,
            backbone,
            lf_encoder,
            lf_feature_modulation,
            quality_head,
            output_projection_w,
            output_projection_b,
        })
    }

    /// 原子替换全部可训练参数（并重包装为叶子 `Var`），保留当前 `backbone` 冻结缓冲区。
    pub fn rebind_vars(&mut self, params: &NamedTensors) -> Result<(), GraphLfWorldError> {
        let origin = LFCOND_TIMEMIXER_WORLD_ID;
        let expected_params = Self::expected_param_keys(&self.config)?;
        check_exact_keys(params, &expected_params, origin, "参数")?;
        for (k, v) in params {
            check_finite_f32(v, origin, k)?;
        }
        let leaf_params = wrap_leaf_vars(params, origin)?;
        let backbone = self
            .backbone
            .rebind_prefixed_vars(&leaf_params, BACKBONE_PREFIX, origin)?;
        let (
            lf_encoder,
            lf_feature_modulation,
            quality_head,
            output_projection_w,
            output_projection_b,
        ) = Self::build_heads(&self.config, &leaf_params, origin)?;
        *self = Self {
            config: self.config.clone(),
            backbone,
            lf_encoder,
            lf_feature_modulation,
            quality_head,
            output_projection_w,
            output_projection_b,
        };
        Ok(())
    }

    pub fn encode_safetensors(&self) -> Result<Vec<u8>, GraphLfWorldError> {
        let params = self.named_parameters();
        let bufs = self.f32_buffers()?;
        let ibufs = self.i64_buffers();
        encode_glw_safetensors(&params, &bufs, &ibufs, LFCOND_TIMEMIXER_WORLD_ID)
    }

    pub fn decode_from_safetensors(
        cfg: LfCondTimeMixerWorldConfig,
        bytes: &[u8],
    ) -> Result<Self, GraphLfWorldError> {
        let origin = LFCOND_TIMEMIXER_WORLD_ID;
        cfg.validate()?;
        let param_keys = Self::expected_param_keys(&cfg)?;
        let buf_keys = Self::expected_buffer_keys(&cfg)?;
        let (f32_all, i64_bufs) = decode_glw_safetensors(bytes, origin)?;
        if let Some(unexpected_i64) = i64_bufs.keys().next() {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                unexpected_i64.clone(),
                origin,
                "存在未登记的整数缓冲键",
            ));
        }
        let mut params = NamedTensors::new();
        let mut f32_bufs = NamedTensors::new();
        for (k, v) in f32_all {
            if param_keys.contains(&k) {
                params.insert(k, v);
            } else if buf_keys.contains(&k) {
                f32_bufs.insert(k, v);
            } else {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    k,
                    origin,
                    "存在未登记的检查点键",
                ));
            }
        }
        Self::from_named(cfg, &params, Some(&f32_bufs))
    }

    pub fn encode_lf_context(
        &self,
        x_lf: &Tensor,
        expected_batch: usize,
    ) -> Result<Tensor, GraphLfWorldError> {
        encode_lf_context_opt(
            x_lf,
            self.lf_encoder.as_ref(),
            self.config.n_lf_features,
            expected_batch,
            LFCOND_TIMEMIXER_WORLD_ID,
        )
    }

    pub fn apply_lf_feature_modulation(
        &self,
        pred_out: &Tensor,
        lf_context: &Tensor,
    ) -> Result<Tensor, GraphLfWorldError> {
        apply_optional_film(
            self.lf_feature_modulation.as_ref(),
            pred_out,
            lf_context,
            LFCOND_TIMEMIXER_WORLD_ID,
        )
    }

    /// 对齐上游 `_align_time_marks`：按 `inferred_time_mark_dim()` 对 3D 时间标记末尾补零或截断。
    pub fn align_time_marks(&self, x_mark: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        align_time_marks(
            x_mark,
            self.config.inferred_time_mark_dim(),
            LFCOND_TIMEMIXER_WORLD_ID,
        )
    }

    /// 前向传播，返回 `(main_part, main_pred, quality_pred)`，形状分别为
    /// `[B, pred_len, N]`、`[B, pred_len, c_out]`、`[B, pred_len, 1]`。
    ///
    /// `x_dec` 与 `x_mark_dec` 经有限性与时间标记宽度对齐校验后透传给 `TimeMixer`，
    /// 对预测输出严格不变。
    pub fn forward(
        &self,
        x_fast: &Tensor,
        x_lf: &Tensor,
        x_mark_enc: Option<&Tensor>,
        x_dec: Option<&Tensor>,
        x_mark_dec: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor, Tensor), GraphLfWorldError> {
        let origin = LFCOND_TIMEMIXER_WORLD_ID;
        check_finite_f32(x_fast, origin, "x_fast")?;
        check_finite_f32(x_lf, origin, "x_lf")?;
        let (batch, seq_len, width) = x_fast
            .dims3()
            .map_err(|e| tensor_err(origin, "x_fast", e))?;
        if batch == 0 || seq_len != self.config.seq_len || width != self.config.n_points {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_fast",
                origin,
                "x_fast 形状与模型配置不符",
            ));
        }

        let lf_context = self.encode_lf_context(x_lf, batch)?;
        let aligned_mark_enc = match x_mark_enc {
            Some(m) => {
                check_finite_f32(m, origin, "x_mark_enc")?;
                Some(self.align_time_marks(m)?)
            }
            None => None,
        };
        if let Some(d) = x_dec {
            check_finite_f32(d, origin, "x_dec")?;
        }
        let aligned_mark_dec = match x_mark_dec {
            Some(m) => {
                check_finite_f32(m, origin, "x_mark_dec")?;
                Some(self.align_time_marks(m)?)
            }
            None => None,
        };

        let raw_pred = self.backbone.forward(
            x_fast,
            aligned_mark_enc.as_ref(),
            x_dec,
            aligned_mark_dec.as_ref(),
            None,
        )?;
        let total_l = raw_pred
            .dim(1)
            .map_err(|e| tensor_err(origin, "backbone.out", e))?;
        if total_l < self.config.pred_len {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::Tensor,
                "backbone.out",
                origin,
                "TimeMixer 预测长度不足",
            ));
        }
        let pred_slice = raw_pred
            .narrow(1, total_l - self.config.pred_len, self.config.pred_len)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "pred_slice", e))?;
        let pred_out = self.apply_lf_feature_modulation(&pred_slice, &lf_context)?;
        let main_pred = linear_nd_f32(
            &pred_out,
            &self.output_projection_w,
            Some(&self.output_projection_b),
        )
        .map_err(|e| tensor_err(origin, "output_projection", e))?;
        let quality_pred = self.quality_head.forward(&pred_out, &lf_context, origin)?;
        Ok((pred_out, main_pred, quality_pred))
    }
}

impl GraphLfWorldModel for LfCondTimeMixerWorld {
    fn id(&self) -> &'static str {
        LFCOND_TIMEMIXER_WORLD_ID
    }

    fn task(&self) -> &str {
        &self.config.task_name
    }

    fn input_channels(&self) -> usize {
        self.config.n_points
    }

    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        self.backbone
            .insert_named_parameters_with_prefix(BACKBONE_PREFIX, &mut out);
        if let Some(gru) = &self.lf_encoder {
            gru.insert_params("lf_encoder", &mut out);
        }
        if let Some(film) = &self.lf_feature_modulation {
            film.insert_params("lf_feature_modulation", &mut out);
        }
        self.quality_head.insert_params("quality_head", &mut out);
        out.insert(
            "output_projection.weight".into(),
            self.output_projection_w.clone(),
        );
        out.insert(
            "output_projection.bias".into(),
            self.output_projection_b.clone(),
        );
        out
    }

    fn f32_buffers(&self) -> Result<NamedTensors, GraphLfWorldError> {
        let mut out = NamedTensors::new();
        self.backbone
            .insert_f32_buffers_with_prefix(BACKBONE_PREFIX, &mut out)?;
        Ok(out)
    }

    fn config_json(&self) -> Result<Value, GraphLfWorldError> {
        serde_json::to_value(&self.config).map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "config",
                LFCOND_TIMEMIXER_WORLD_ID,
                "配置序列化失败",
            )
        })
    }
}
