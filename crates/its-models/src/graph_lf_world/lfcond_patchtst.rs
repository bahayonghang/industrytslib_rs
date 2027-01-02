//! `LFCondPatchTSTWorld` CPU `f32` 原生实现（#25，4.0.1-cpu-8，`mamba_ssm_used=false`）。
//!
//! 严格对齐上游 `LFCondMambaMoEWorld.py::LFCondPatchTSTWorld`（`_LFConditionedForecastWorldBase`）：
//! - 复用 `its-models::attention::PatchTST` 作为高频预测骨干（含 `BatchNorm1d` 浮点/整型缓冲与 `pe` 位置表）；
//! - 复用 `lfcond_shared` 的 `LfGru`、`LFContextFiLM` 与 `QualityRiskHead`；
//! - 忠实暴露 `has_inplace_input_backward_error()`（对应上游 `PatchTST` 中 `x_enc /= stdev` 原地除法触发的 `inplace_version`）。

use std::collections::{BTreeMap, BTreeSet};

use candle_core::{DType, Device, Tensor};
use its_nn::attention::ForwardOptions;
use its_nn::tensor_ops::linear_nd_f32;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::attention::{Buffers, Config as AttnConfig, PatchKwargs, PatchTST};
use crate::graph_lf_world::lfcond_shared::{
    LFContextFiLM, LfGru, LfInputMode, QualityRiskHead, apply_optional_film,
    decode_glw_safetensors, encode_glw_safetensors, encode_lf_context_opt, wrap_leaf_vars,
};
use crate::graph_lf_world::{
    GraphLfWorldError, GraphLfWorldErrorKind, GraphLfWorldModel, InitSpec,
    LFCOND_PATCHTST_WORLD_ID, NamedTensors, check_dropout_zero, check_exact_keys, require_f32,
    tensor_err,
};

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

fn default_patch_len() -> usize {
    16
}

fn default_stride() -> usize {
    8
}

fn default_d_model() -> usize {
    128
}

fn default_n_heads() -> usize {
    4
}

fn default_e_layers() -> usize {
    2
}

fn default_factor() -> usize {
    3
}

fn default_activation() -> String {
    "gelu".to_owned()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LFCondPatchTSTWorldConfig {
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
    #[serde(default = "default_patch_len")]
    pub patch_len: usize,
    #[serde(default = "default_stride")]
    pub stride: usize,
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    #[serde(default)]
    pub d_ff: Option<usize>,
    #[serde(default = "default_n_heads")]
    pub n_heads: usize,
    #[serde(default = "default_e_layers")]
    pub e_layers: usize,
    #[serde(default = "default_factor")]
    pub factor: usize,
    #[serde(default = "default_activation")]
    pub activation: String,
    #[serde(default)]
    pub dropout: f64,
}

impl LFCondPatchTSTWorldConfig {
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

    pub fn patch_num(&self) -> Result<usize, GraphLfWorldError> {
        let origin = LFCOND_PATCHTST_WORLD_ID;
        if self.patch_len == 0 || self.stride == 0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "patch_len",
                origin,
                "patch_len 与 stride 须为正",
            ));
        }
        let raw =
            ((self.seq_len as isize - self.patch_len as isize) as f64) / (self.stride as f64) + 2.0;
        if !raw.is_finite() || raw < 1.0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "seq_len",
                origin,
                "seq_len 与 patch_len/stride 组合无法构成有效 patch 数量",
            ));
        }
        Ok(raw as usize)
    }

    pub fn backbone_config(&self) -> AttnConfig {
        AttnConfig {
            task_name: self.task_name.clone(),
            seq_len: self.seq_len,
            pred_len: self.pred_len,
            label_len: self.eff_label_len(),
            enc_in: self.n_points,
            dec_in: self.n_points,
            in_channels: self.n_points,
            c_out: self.n_points,
            features: "M".to_owned(),
            d_model: self.d_model,
            n_heads: self.n_heads,
            d_ff: self.eff_d_ff(),
            e_layers: self.e_layers,
            d_layers: 1,
            num_class: 1,
            dropout: self.dropout,
            embed: "timeF".to_owned(),
            freq: "h".to_owned(),
            factor: self.factor,
            activation: self.activation.clone(),
        }
    }

    pub fn patch_kwargs(&self) -> PatchKwargs {
        PatchKwargs {
            patch_len: self.patch_len,
            stride: self.stride,
        }
    }

    pub fn validate(&self) -> Result<(), GraphLfWorldError> {
        let origin = LFCOND_PATCHTST_WORLD_ID;
        check_dropout_zero(self.dropout, origin)?;
        if !matches!(
            self.task_name.as_str(),
            "long_term_forecast" | "short_term_forecast"
        ) {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::UnsupportedTask,
                "task_name",
                origin,
                "LFCondPatchTSTWorld 仅支持预测任务",
            ));
        }
        if self.seq_len == 0
            || self.pred_len == 0
            || self.n_points == 0
            || self.c_out == 0
            || self.n_lf_features == 0
            || self.lf_context_dim() == 0
            || self.patch_len == 0
            || self.stride == 0
            || self.d_model == 0
            || self.n_heads == 0
            || !self.d_model.is_multiple_of(self.n_heads)
            || self.eff_d_ff() == 0
            || self.e_layers == 0
        {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "config",
                origin,
                "LFCondPatchTSTWorld 维度或注意力头数配置非法",
            ));
        }
        let _ = self.patch_num()?;
        if self.lf_feature_modulation && self.lf_feature_modulation_hidden_dim == 0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "lf_feature_modulation_hidden_dim",
                origin,
                "FiLM 隐藏维度须为正",
            ));
        }
        if self.activation != "gelu" && self.activation != "relu" {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "activation",
                origin,
                "不支持的激活函数类型",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct LFCondPatchTSTWorld {
    pub config: LFCondPatchTSTWorldConfig,
    pub backbone: PatchTST,
    pub lf_encoder: Option<LfGru>,
    pub lf_feature_modulation: Option<LFContextFiLM>,
    pub quality_head: QualityRiskHead,
    pub output_projection_w: Tensor,
    pub output_projection_b: Tensor,
}

impl LFCondPatchTSTWorld {
    const BN_MEAN_KEY: &'static str = "backbone.encoder.norm.1.running_mean";
    const BN_VAR_KEY: &'static str = "backbone.encoder.norm.1.running_var";
    const BN_TRACKED_KEY: &'static str = "backbone.encoder.norm.1.num_batches_tracked";
    const PE_KEY: &'static str = "backbone.patch_embedding.position_embedding.pe";

    fn is_f32_buffer_key(key: &str) -> bool {
        matches!(key, Self::BN_MEAN_KEY | Self::BN_VAR_KEY | Self::PE_KEY)
    }

    fn backbone_param_specs(
        self_cfg: &LFCondPatchTSTWorldConfig,
    ) -> Result<Vec<(String, Vec<usize>)>, GraphLfWorldError> {
        let d_model = self_cfg.d_model;
        let d_ff = self_cfg.eff_d_ff();
        let patch_num = self_cfg.patch_num()?;
        let head_nf = d_model.checked_mul(patch_num).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "head_nf",
                LFCOND_PATCHTST_WORLD_ID,
                "PatchTST head_nf 溢出",
            )
        })?;
        let mut specs = vec![(
            "backbone.patch_embedding.value_embedding.weight".to_owned(),
            vec![d_model, self_cfg.patch_len],
        )];
        for i in 0..self_cfg.e_layers {
            let p = format!("backbone.encoder.attn_layers.{i}");
            for proj in [
                "query_projection",
                "key_projection",
                "value_projection",
                "out_projection",
            ] {
                specs.push((
                    format!("{p}.attention.{proj}.weight"),
                    vec![d_model, d_model],
                ));
                specs.push((format!("{p}.attention.{proj}.bias"), vec![d_model]));
            }
            specs.push((format!("{p}.conv1.weight"), vec![d_ff, d_model, 1]));
            specs.push((format!("{p}.conv1.bias"), vec![d_ff]));
            specs.push((format!("{p}.conv2.weight"), vec![d_model, d_ff, 1]));
            specs.push((format!("{p}.conv2.bias"), vec![d_model]));
            specs.push((format!("{p}.norm1.weight"), vec![d_model]));
            specs.push((format!("{p}.norm1.bias"), vec![d_model]));
            specs.push((format!("{p}.norm2.weight"), vec![d_model]));
            specs.push((format!("{p}.norm2.bias"), vec![d_model]));
        }
        specs.push(("backbone.encoder.norm.1.weight".to_owned(), vec![d_model]));
        specs.push(("backbone.encoder.norm.1.bias".to_owned(), vec![d_model]));
        specs.push((
            "backbone.head.linear.weight".to_owned(),
            vec![self_cfg.pred_len, head_nf],
        ));
        specs.push((
            "backbone.head.linear.bias".to_owned(),
            vec![self_cfg.pred_len],
        ));
        Ok(specs)
    }

    pub fn init(
        cfg: LFCondPatchTSTWorldConfig,
        spec: &InitSpec,
        seed: u64,
    ) -> Result<Self, GraphLfWorldError> {
        let origin = LFCOND_PATCHTST_WORLD_ID;
        cfg.validate()?;
        spec.validate(origin).map_err(GraphLfWorldError::from)?;
        let mut params = NamedTensors::new();
        for (k, shape) in Self::backbone_param_specs(&cfg)? {
            let t = spec
                .gen_tensor(seed, &k, &shape, origin)
                .map_err(GraphLfWorldError::from)?;
            params.insert(k, t);
        }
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
        Self::from_state(cfg, &params, None, None)
    }

    pub fn from_state(
        cfg: LFCondPatchTSTWorldConfig,
        params: &NamedTensors,
        f32_buffers: Option<&NamedTensors>,
        i64_buffers: Option<&BTreeMap<String, i64>>,
    ) -> Result<Self, GraphLfWorldError> {
        let origin = LFCOND_PATCHTST_WORLD_ID;
        cfg.validate()?;
        let lf_ctx_dim = cfg.lf_context_dim();
        let q_hidden = cfg.eff_quality_hidden_dim();

        let mut expected = BTreeSet::new();
        for (k, _) in Self::backbone_param_specs(&cfg)? {
            expected.insert(k);
        }
        if cfg.lf_input_mode == LfInputMode::Sequence {
            LfGru::add_keys("lf_encoder", &mut expected);
        }
        if cfg.lf_feature_modulation {
            LFContextFiLM::add_keys("lf_feature_modulation", &mut expected);
        }
        QualityRiskHead::add_keys(
            "quality_head",
            cfg.n_points,
            lf_ctx_dim,
            cfg.quality_knot_count,
            q_hidden,
            1,
            &mut expected,
        );
        expected.insert("output_projection.weight".into());
        expected.insert("output_projection.bias".into());
        check_exact_keys(params, &expected, origin, "参数")?;

        let (bn_mean, bn_var, pe_map) = match f32_buffers {
            Some(buf) => {
                let mut exp_buf = BTreeSet::new();
                exp_buf.insert(Self::BN_MEAN_KEY.to_owned());
                exp_buf.insert(Self::BN_VAR_KEY.to_owned());
                if buf.contains_key(Self::PE_KEY) {
                    exp_buf.insert(Self::PE_KEY.to_owned());
                }
                check_exact_keys(buf, &exp_buf, origin, "浮点缓冲")?;
                let rm = require_f32(buf, Self::BN_MEAN_KEY, &[cfg.d_model], origin)?;
                let rv = require_f32(buf, Self::BN_VAR_KEY, &[cfg.d_model], origin)?;
                let mut pos = BTreeMap::new();
                if let Some(pe) = buf.get(Self::PE_KEY) {
                    pos.insert(
                        "patch_embedding.position_embedding.pe".to_owned(),
                        pe.clone(),
                    );
                }
                (rm, rv, pos)
            }
            None => (
                Tensor::zeros(cfg.d_model, DType::F32, &Device::Cpu)
                    .map_err(|e| tensor_err(origin, Self::BN_MEAN_KEY, e))?,
                Tensor::ones(cfg.d_model, DType::F32, &Device::Cpu)
                    .map_err(|e| tensor_err(origin, Self::BN_VAR_KEY, e))?,
                BTreeMap::new(),
            ),
        };
        let num_batches_tracked = match i64_buffers {
            Some(ibuf) => {
                if ibuf.len() != 1 || !ibuf.contains_key(Self::BN_TRACKED_KEY) {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::IncompatibleCheckpoint,
                        Self::BN_TRACKED_KEY,
                        origin,
                        "PatchTST 整数缓冲集合不匹配",
                    ));
                }
                ibuf[Self::BN_TRACKED_KEY]
            }
            None => 0,
        };

        // 拆分 backbone.* 交给 PatchTST::from_named（内部会为 backbone 参数创建叶子 Var）
        let mut bb_params = NamedTensors::new();
        let mut rest_raw = NamedTensors::new();
        for (k, v) in params {
            if let Some(short) = k.strip_prefix("backbone.") {
                bb_params.insert(short.to_owned(), v.clone());
            } else {
                rest_raw.insert(k.clone(), v.clone());
            }
        }
        let mut bb_bufs = Buffers::default();
        bb_bufs
            .floats
            .insert("encoder.norm.1.running_mean".to_owned(), bn_mean);
        bb_bufs
            .floats
            .insert("encoder.norm.1.running_var".to_owned(), bn_var);
        bb_bufs.ints.insert(
            "encoder.norm.1.num_batches_tracked".to_owned(),
            num_batches_tracked,
        );

        let backbone = PatchTST::from_named(
            cfg.backbone_config(),
            cfg.patch_kwargs(),
            bb_params,
            bb_bufs,
            pe_map,
        )
        .map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                "backbone",
                origin,
                "PatchTST 骨干参数或缓冲校验失败",
            )
        })?;

        // 将其余参数也包装为独立叶子 Var，使 model.named_parameters() 全量支持直接反传求梯度
        let rest_vars = wrap_leaf_vars(&rest_raw, origin)?;
        let lf_encoder = if cfg.lf_input_mode == LfInputMode::Sequence {
            Some(LfGru::from_named(
                "lf_encoder",
                cfg.n_lf_features,
                cfg.eff_lf_encoder_hidden_dim(),
                &rest_vars,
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
                &rest_vars,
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
            &rest_vars,
            origin,
        )?;
        let output_projection_w = require_f32(
            &rest_vars,
            "output_projection.weight",
            &[cfg.c_out, cfg.n_points],
            origin,
        )?;
        let output_projection_b =
            require_f32(&rest_vars, "output_projection.bias", &[cfg.c_out], origin)?;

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

    /// 原子替换可训练参数并保留当前 `BatchNorm1d` 运行统计与位置编码缓冲。
    pub fn rebind_vars(&mut self, params: &NamedTensors) -> Result<(), GraphLfWorldError> {
        let bufs = self.f32_buffers()?;
        let ibufs = self.i64_buffers();
        let next = Self::from_state(self.config.clone(), params, Some(&bufs), Some(&ibufs))?;
        *self = next;
        Ok(())
    }

    pub fn encode_safetensors(&self) -> Result<Vec<u8>, GraphLfWorldError> {
        let params = self.named_parameters();
        let bufs = self.f32_buffers()?;
        let ibufs = self.i64_buffers();
        encode_glw_safetensors(&params, &bufs, &ibufs, LFCOND_PATCHTST_WORLD_ID)
    }

    pub fn decode_from_safetensors(
        cfg: LFCondPatchTSTWorldConfig,
        bytes: &[u8],
    ) -> Result<Self, GraphLfWorldError> {
        let origin = LFCOND_PATCHTST_WORLD_ID;
        cfg.validate()?;
        let (f32_all, i64_bufs) = decode_glw_safetensors(bytes, origin)?;
        let mut params = NamedTensors::new();
        let mut f32_bufs = NamedTensors::new();
        for (k, v) in f32_all {
            if Self::is_f32_buffer_key(&k) {
                f32_bufs.insert(k, v);
            } else {
                params.insert(k, v);
            }
        }
        if let Some(pe) = f32_bufs.get(Self::PE_KEY) {
            let expected_pe = its_nn::attention::sinusoidal_pe(5000, cfg.d_model)
                .map_err(|e| tensor_err(origin, Self::PE_KEY, e))?;
            super::package::verify_tensor_close(pe, &expected_pe, 1e-4, Self::PE_KEY, origin)?;
        }
        Self::from_state(cfg, &params, Some(&f32_bufs), Some(&i64_bufs))
    }

    /// 上游 `PatchTST.forecast` 中 `x_enc /= stdev` 原地除法会在输入反传时触发 `inplace_version`。
    pub fn has_inplace_input_backward_error(&self) -> bool {
        true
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
            LFCOND_PATCHTST_WORLD_ID,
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
            LFCOND_PATCHTST_WORLD_ID,
        )
    }

    /// 前向传播（`train=true` 会更新 `PatchTST` 内部 `BatchNorm1d` 运行统计）。
    ///
    /// 返回 `(main_part, main_pred, quality_pred)`，形状分别为 `[B, pred_len, N]`、
    /// `[B, pred_len, c_out]`、`[B, pred_len, 1]`。`x_mark_*`/`x_dec` 对 PatchTST 不参与计算。
    pub fn forward_mut(
        &mut self,
        x_fast: &Tensor,
        x_lf: &Tensor,
        train: bool,
    ) -> Result<(Tensor, Tensor, Tensor), GraphLfWorldError> {
        let origin = LFCOND_PATCHTST_WORLD_ID;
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
        let mut opts = ForwardOptions {
            train,
            replay: None,
            capture: None,
            zero_padding_control: false,
        };
        let raw_pred = self
            .backbone
            .forward(x_fast, None, &mut opts)
            .map_err(|e| tensor_err(origin, "backbone", e))?;
        let total_l = raw_pred
            .dim(1)
            .map_err(|e| tensor_err(origin, "backbone.out", e))?;
        if total_l < self.config.pred_len {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::Tensor,
                "backbone.out",
                origin,
                "PatchTST 预测长度不足",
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

    pub fn forward_eval(
        &self,
        x_fast: &Tensor,
        x_lf: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor), GraphLfWorldError> {
        let mut cloned = self.clone();
        cloned.forward_mut(x_fast, x_lf, false)
    }
}

impl GraphLfWorldModel for LFCondPatchTSTWorld {
    fn id(&self) -> &'static str {
        LFCOND_PATCHTST_WORLD_ID
    }

    fn task(&self) -> &str {
        &self.config.task_name
    }

    fn input_channels(&self) -> usize {
        self.config.n_points
    }

    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        for (k, v) in &self.backbone.parameters {
            out.insert(format!("backbone.{k}"), v.clone());
        }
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
        let b = self.backbone.buffers();
        for (k, v) in b.floats {
            out.insert(format!("backbone.{k}"), v);
        }
        for (k, v) in self.backbone.positions() {
            out.insert(format!("backbone.{k}"), v);
        }
        Ok(out)
    }

    fn i64_buffers(&self) -> BTreeMap<String, i64> {
        let mut out = BTreeMap::new();
        for (k, v) in self.backbone.buffers().ints {
            out.insert(format!("backbone.{k}"), v);
        }
        out
    }

    fn config_json(&self) -> Result<Value, GraphLfWorldError> {
        serde_json::to_value(&self.config).map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "config",
                LFCOND_PATCHTST_WORLD_ID,
                "配置序列化失败",
            )
        })
    }
}
