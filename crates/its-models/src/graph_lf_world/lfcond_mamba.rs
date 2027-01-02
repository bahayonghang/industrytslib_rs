//! `LFCondMambaMoEWorld` CPU `f32` 原生实现（#25，4.0.1-cpu-8，方案 A）。
//!
//! 严格对齐上游 `LFCondMambaMoEWorld.py` 与 `graph_lf_world.py::_lfcond_mamba_cpu_forward`：
//! - 路径：`RevIN -> DWT -> DynamicModulator 条件邻接 A_t -> GPModule(build_adj=False, A_tilde=A_t)`
//!   `-> IDWT -> 可选 LFContextFiLM -> RevIN^{-1} (main_part) / Mamba+SparseMoE+Linear (main_pred)`
//!   `+ QualityRiskHead (quality_pred) + 可选 OODHead / NLLHead`
//! - 规范键去重：`named_parameters()` 严格遵循 PyTorch `data_ptr` 注册序规范键（`mamba_block.*`、
//!   `moe.*`、`moe_block.*`、`projection.*`），另提供 `dedup_shared_state_dict` 解析原始 PyTorch
//!   `state_dict` 中的 3 路/2 路共享存储别名并校验别名位一致。

use std::collections::{BTreeMap, BTreeSet};

use candle_core::Tensor;
use its_nn::frequency::graph::{GpModule, GraphConstructor};
use its_nn::frequency::wavelet::{Dwt1dForward, Dwt1dInverse};
use its_nn::mamba::MambaBlockConfig;
use its_nn::multiscale_mamba::WaveMambaBlock;
use its_nn::revin::RevIN;
use its_nn::st_moe::{MoeOutput, SparseMoEBlock};
use its_nn::tensor_ops::{linear_nd_f32, softmax_last_dim_f32};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::frequency::waveform::{
    add_graph_param_keys, gp_configs_for_wavelet, gp_param_specs, insert_gp_params,
    insert_graph_params, load_gp_module, load_graph_constructor,
};
use crate::frequency::wavemoe::build_moe_block_from_state;
use crate::graph_lf_world::lfcond_shared::{
    DynamicModulator, LFContextFiLM, LfGru, LfInputMode, NLLHead, OODHead, QualityRiskHead,
    apply_optional_film, decode_glw_safetensors, encode_glw_safetensors, encode_lf_context_opt,
};
use crate::graph_lf_world::{
    GraphLfWorldError, GraphLfWorldErrorKind, GraphLfWorldModel, InitSpec,
    LFCOND_MAMBA_MOE_WORLD_ID, NamedTensors, check_dropout_zero, check_exact_keys, require_f32,
    tensor_err,
};
use crate::multiscale_mamba::{
    add_moe_block_keys, add_wave_mamba_block_keys, dwt_buffer_keys, init_gp_params_ms,
    init_graph_params_ms, init_moe_block_params_ms, init_wave_mamba_block_params,
    insert_dwt_buffers, insert_moe_block_params, insert_moe_threshold_buffers,
    insert_wave_mamba_block_params, load_dwt_idwt_pair, load_wave_mamba_block,
    moe_threshold_buffer_keys,
};

fn default_c_out_one() -> usize {
    1
}

fn default_true() -> bool {
    true
}

fn default_film_hidden() -> usize {
    LFContextFiLM::DEFAULT_HIDDEN_DIM
}

fn default_d_model() -> usize {
    128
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
    8
}

fn default_gating_top_n() -> usize {
    2
}

fn default_quality_knot_count() -> usize {
    4
}

fn default_ood_embed_dim() -> usize {
    32
}

fn default_ood_hidden_dim() -> usize {
    64
}

fn default_ood_min_support() -> usize {
    16
}

fn default_nll_sigma_floor() -> f64 {
    1e-3
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LFCondMambaMoEWorldConfig {
    pub seq_len: usize,
    pub pred_len: usize,
    pub n_points: usize,
    #[serde(default = "default_c_out_one")]
    pub c_out: usize,
    #[serde(default)]
    pub dropout: f64,
    pub n_lf_features: usize,
    #[serde(default)]
    pub lf_input_mode: LfInputMode,
    #[serde(default)]
    pub lf_encoder_hidden_dim: Option<usize>,
    #[serde(default)]
    pub lf_feature_modulation: bool,
    #[serde(default = "default_film_hidden")]
    pub lf_feature_modulation_hidden_dim: usize,
    pub wavelet_j: usize,
    pub wavelet: String,
    pub subgraph_size: usize,
    pub node_dim: usize,
    pub n_gnn_layer: usize,
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    #[serde(default = "default_d_state")]
    pub d_state: usize,
    #[serde(default = "default_d_conv")]
    pub d_conv: usize,
    #[serde(default = "default_expand")]
    pub expand: usize,
    #[serde(default = "default_num_experts")]
    pub num_experts: usize,
    #[serde(default = "default_gating_top_n")]
    pub gating_top_n: usize,
    #[serde(default = "default_quality_knot_count")]
    pub quality_knot_count: usize,
    #[serde(default)]
    pub quality_head_hidden_dim: Option<usize>,
    #[serde(default = "default_true")]
    pub use_revin: bool,
    #[serde(default)]
    pub enable_ood_head: bool,
    #[serde(default = "default_ood_embed_dim")]
    pub ood_embed_dim: usize,
    #[serde(default = "default_ood_hidden_dim")]
    pub ood_hidden_dim: usize,
    #[serde(default = "default_ood_min_support")]
    pub ood_min_support_samples: usize,
    #[serde(default)]
    pub enable_nll_head: bool,
    #[serde(default = "default_c_out_one")]
    pub nll_out_dim: usize,
    #[serde(default)]
    pub nll_hidden_dim: Option<usize>,
    #[serde(default = "default_nll_sigma_floor")]
    pub nll_sigma_floor: f64,
}

impl LFCondMambaMoEWorldConfig {
    pub fn from_json_checked(raw: &Value) -> Result<Self, GraphLfWorldError> {
        let obj = raw.as_object().ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "config",
                LFCOND_MAMBA_MOE_WORLD_ID,
                "配置须为 JSON 对象",
            )
        })?;
        if !obj.contains_key("n_lf_features") || obj["n_lf_features"].is_null() {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "n_lf_features",
                LFCOND_MAMBA_MOE_WORLD_ID,
                "missing_n_lf_features",
            ));
        }
        let cfg: Self = serde_json::from_value(raw.clone()).map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "config",
                LFCOND_MAMBA_MOE_WORLD_ID,
                "LFCondMambaMoEWorld 配置字段非法或含未知字段",
            )
        })?;
        cfg.validate()?;
        Ok(cfg)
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

    pub fn eff_nll_hidden_dim(&self) -> usize {
        NLLHead::eff_hidden_dim(self.n_points, self.nll_hidden_dim)
    }

    pub fn mamba_cfg(&self) -> MambaBlockConfig {
        MambaBlockConfig {
            d_model: self.d_model,
            d_state: self.d_state,
            d_conv: self.d_conv,
            expand: self.expand,
            dt_rank: self.d_model.div_ceil(16),
            conv_bias: true,
            bias: false,
        }
    }

    pub fn validate(&self) -> Result<(), GraphLfWorldError> {
        let origin = LFCOND_MAMBA_MOE_WORLD_ID;
        check_dropout_zero(self.dropout, origin)?;
        if self.seq_len == 0
            || self.pred_len == 0
            || self.n_points == 0
            || self.c_out == 0
            || self.n_lf_features == 0
            || self.lf_context_dim() == 0
            || self.wavelet_j == 0
            || self.subgraph_size == 0
            || self.node_dim == 0
            || self.n_gnn_layer == 0
            || self.d_model == 0
            || self.d_state == 0
            || self.d_conv == 0
            || self.expand == 0
            || self.num_experts == 0
        {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "config",
                origin,
                "LFCondMambaMoEWorld 维度与层数参数须为正",
            ));
        }
        if self.subgraph_size > self.n_points {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "subgraph_size",
                origin,
                "subgraph_size 不能超过 n_points",
            ));
        }
        if self.gating_top_n < 2 || self.gating_top_n > self.num_experts {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "gating_top_n",
                origin,
                "gating_top_n 须满足 2 <= gating_top_n <= num_experts",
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
        if self.enable_ood_head && (self.ood_embed_dim == 0 || self.ood_hidden_dim == 0) {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "ood_head",
                origin,
                "OODHead 嵌入与隐藏维度须为正",
            ));
        }
        if self.enable_nll_head {
            if self.nll_out_dim == 0
                || !self.nll_sigma_floor.is_finite()
                || self.nll_sigma_floor <= 0.0
            {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidConfig,
                    "nll_head",
                    origin,
                    "NLLHead 输出维度与 sigma_floor 须为正有限值",
                ));
            }
        }
        Ok(())
    }
}

/// 将原始 PyTorch `state_dict` 中的 3 路/2 路共享存储别名键规范化为 `named_parameters()` 注册序主键。
///
/// 映射关系（对齐 `LFCondMambaMoEWorld.__init__` 注册顺序）：
/// - `output_proj.moe_block.moe.*` / `moe_block.moe.*` -> `moe.*`（3 路共享）
/// - `output_proj.moe_block.*` -> `moe_block.*`（2 路共享）
/// - `output_proj.mamba_block.*` -> `mamba_block.*`（2 路共享）
/// - `output_proj.projection.*` -> `projection.*`（2 路共享）
pub fn canonicalize_alias_key(key: &str) -> String {
    if let Some(rest) = key.strip_prefix("output_proj.moe_block.moe.") {
        return format!("moe.{rest}");
    }
    if let Some(rest) = key.strip_prefix("moe_block.moe.") {
        return format!("moe.{rest}");
    }
    if let Some(rest) = key.strip_prefix("output_proj.moe_block.") {
        return format!("moe_block.{rest}");
    }
    if let Some(rest) = key.strip_prefix("output_proj.mamba_block.") {
        return format!("mamba_block.{rest}");
    }
    if let Some(rest) = key.strip_prefix("output_proj.projection.") {
        return format!("projection.{rest}");
    }
    key.to_owned()
}

/// 对包含 PyTorch 共享存储别名的原始状态字典按规范键去重，并严格校验别名张量位级一致。
pub fn dedup_shared_state_dict(
    raw: &NamedTensors,
    origin: &str,
) -> Result<NamedTensors, GraphLfWorldError> {
    let mut canonical = NamedTensors::new();
    for (key, tensor) in raw {
        let canon = canonicalize_alias_key(key);
        if let Some(existing) = canonical.get(&canon) {
            if existing.dims() != tensor.dims() || existing.dtype() != tensor.dtype() {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    key.clone(),
                    origin,
                    "共享别名张量形状或类型与主键不一致",
                ));
            }
            let a = existing
                .detach()
                .contiguous()
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| tensor_err(origin, key, e))?;
            let b = tensor
                .detach()
                .contiguous()
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| tensor_err(origin, key, e))?;
            if a.len() != b.len() || a.iter().zip(&b).any(|(x, y)| x.to_bits() != y.to_bits()) {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    key.clone(),
                    origin,
                    "共享别名张量数值与主键不一致",
                ));
            }
        } else {
            canonical.insert(canon, tensor.clone());
        }
    }
    Ok(canonical)
}

#[derive(Clone, Debug, Default)]
pub struct LFCondAuxOutputs {
    pub ood_embedding: Option<Tensor>,
    pub ood_distance: Option<Tensor>,
    pub nll_mu: Option<Tensor>,
    pub nll_log_sigma_sq: Option<Tensor>,
}

pub struct LFCondMambaOutput {
    pub main_part: Tensor,
    pub main_pred: Tensor,
    pub quality_pred: Tensor,
    pub conditioned_adj: Tensor,
    pub dwt_shapes: Vec<Vec<usize>>,
    pub moe_out: MoeOutput,
    pub aux: LFCondAuxOutputs,
}

#[derive(Clone, Debug)]
pub struct LFCondMambaMoEWorld {
    pub config: LFCondMambaMoEWorldConfig,
    pub revin: Option<RevIN>,
    pub lf_encoder: Option<LfGru>,
    pub dwt: Dwt1dForward,
    pub idwt: Dwt1dInverse,
    pub graph_constructor: GraphConstructor,
    pub nets: Vec<GpModule>,
    pub mamba_block: WaveMambaBlock,
    pub moe_block: SparseMoEBlock,
    pub projection_w: Tensor,
    pub projection_b: Tensor,
    pub dynamic_modulator: DynamicModulator,
    pub quality_head: QualityRiskHead,
    pub lf_feature_modulation: Option<LFContextFiLM>,
    pub ood_head: Option<OODHead>,
    pub nll_head: Option<NLLHead>,
}

impl LFCondMambaMoEWorld {
    fn is_f32_buffer_key(key: &str) -> bool {
        matches!(key, "dwt.h0" | "dwt.h1" | "idwt.g0" | "idwt.g1")
            || key == "moe.gate.threshold_train"
            || key == "moe.gate.threshold_eval"
            || key == "ood_head.support_mean"
            || key == "ood_head.support_m2"
    }

    pub fn init(
        cfg: LFCondMambaMoEWorldConfig,
        spec: &InitSpec,
        seed: u64,
    ) -> Result<Self, GraphLfWorldError> {
        let origin = LFCOND_MAMBA_MOE_WORLD_ID;
        cfg.validate()?;
        spec.validate(origin).map_err(GraphLfWorldError::from)?;
        let (gp_cfgs, _) = gp_configs_for_wavelet(
            cfg.seq_len,
            cfg.pred_len,
            cfg.n_points,
            &cfg.wavelet,
            cfg.wavelet_j,
            cfg.n_gnn_layer,
            false,
            origin,
        )
        .map_err(GraphLfWorldError::from)?;

        let mut params = NamedTensors::new();
        if cfg.use_revin {
            params.insert(
                "revin_layer.affine_weight".into(),
                spec.gen_tensor(seed, "revin_layer.affine_weight", &[cfg.n_points], origin)
                    .map_err(GraphLfWorldError::from)?,
            );
            params.insert(
                "revin_layer.affine_bias".into(),
                spec.gen_tensor(seed, "revin_layer.affine_bias", &[cfg.n_points], origin)
                    .map_err(GraphLfWorldError::from)?,
            );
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
        init_graph_params_ms(spec, seed, cfg.n_points, cfg.node_dim, &mut params, origin)
            .map_err(GraphLfWorldError::from)?;
        init_gp_params_ms(spec, seed, &gp_cfgs, &mut params, origin)
            .map_err(GraphLfWorldError::from)?;
        init_wave_mamba_block_params(
            spec,
            seed,
            "mamba_block",
            cfg.n_points,
            &cfg.mamba_cfg(),
            &mut params,
            origin,
        )
        .map_err(GraphLfWorldError::from)?;
        init_moe_block_params_ms(
            spec,
            seed,
            cfg.n_points,
            cfg.num_experts,
            &mut params,
            origin,
        )
        .map_err(GraphLfWorldError::from)?;
        params.insert(
            "projection.weight".into(),
            spec.gen_tensor(
                seed,
                "projection.weight",
                &[cfg.c_out, cfg.n_points],
                origin,
            )
            .map_err(GraphLfWorldError::from)?,
        );
        params.insert(
            "projection.bias".into(),
            spec.gen_tensor(seed, "projection.bias", &[cfg.c_out], origin)
                .map_err(GraphLfWorldError::from)?,
        );
        let lf_ctx_dim = cfg.lf_context_dim();
        DynamicModulator::init_params(
            spec,
            seed,
            "dynamic_modulator",
            lf_ctx_dim,
            cfg.n_points,
            DynamicModulator::DEFAULT_HIDDEN_DIM,
            &mut params,
            origin,
        )?;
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
        if cfg.enable_ood_head {
            OODHead::init_params(
                spec,
                seed,
                "ood_head",
                cfg.n_points,
                lf_ctx_dim,
                cfg.ood_embed_dim,
                cfg.ood_hidden_dim,
                &mut params,
                origin,
            )?;
        }
        if cfg.enable_nll_head {
            NLLHead::init_params(
                spec,
                seed,
                "nll_head",
                cfg.n_points,
                cfg.nll_out_dim,
                cfg.eff_nll_hidden_dim(),
                &mut params,
                origin,
            )?;
        }
        Self::from_state(cfg, &params, None, None)
    }

    pub fn from_state(
        cfg: LFCondMambaMoEWorldConfig,
        params: &NamedTensors,
        f32_buffers: Option<&NamedTensors>,
        i64_buffers: Option<&BTreeMap<String, i64>>,
    ) -> Result<Self, GraphLfWorldError> {
        let origin = LFCOND_MAMBA_MOE_WORLD_ID;
        cfg.validate()?;
        let (gp_cfgs, _) = gp_configs_for_wavelet(
            cfg.seq_len,
            cfg.pred_len,
            cfg.n_points,
            &cfg.wavelet,
            cfg.wavelet_j,
            cfg.n_gnn_layer,
            false,
            origin,
        )
        .map_err(GraphLfWorldError::from)?;
        let m_cfg = cfg.mamba_cfg();
        let lf_ctx_dim = cfg.lf_context_dim();
        let q_hidden = cfg.eff_quality_hidden_dim();

        let mut expected = BTreeSet::new();
        if cfg.use_revin {
            expected.insert("revin_layer.affine_weight".into());
            expected.insert("revin_layer.affine_bias".into());
        }
        if cfg.lf_input_mode == LfInputMode::Sequence {
            LfGru::add_keys("lf_encoder", &mut expected);
        }
        add_graph_param_keys(&mut expected);
        for (i, gc) in gp_cfgs.iter().enumerate() {
            for (k, _) in gp_param_specs(i, gc) {
                expected.insert(k);
            }
        }
        add_wave_mamba_block_keys("mamba_block", &m_cfg, &mut expected);
        add_moe_block_keys(cfg.n_points, cfg.num_experts, &mut expected);
        expected.insert("projection.weight".into());
        expected.insert("projection.bias".into());
        DynamicModulator::add_keys("dynamic_modulator", &mut expected);
        QualityRiskHead::add_keys(
            "quality_head",
            cfg.n_points,
            lf_ctx_dim,
            cfg.quality_knot_count,
            q_hidden,
            1,
            &mut expected,
        );
        if cfg.lf_feature_modulation {
            LFContextFiLM::add_keys("lf_feature_modulation", &mut expected);
        }
        if cfg.enable_ood_head {
            OODHead::add_param_keys("ood_head", &mut expected);
        }
        if cfg.enable_nll_head {
            NLLHead::add_keys("nll_head", &mut expected);
        }
        check_exact_keys(params, &expected, origin, "参数")?;

        if let Some(buf) = f32_buffers {
            let mut exp_buf = BTreeSet::new();
            dwt_buffer_keys(&mut exp_buf);
            moe_threshold_buffer_keys(&mut exp_buf);
            if cfg.enable_ood_head {
                OODHead::add_f32_buffer_keys("ood_head", &mut exp_buf);
            }
            check_exact_keys(buf, &exp_buf, origin, "浮点缓冲")?;
        }
        if let Some(ibuf) = i64_buffers {
            let mut exp_ibuf = BTreeSet::new();
            if cfg.enable_ood_head {
                OODHead::add_i64_buffer_keys("ood_head", &mut exp_ibuf);
            }
            if let Some(missing) = exp_ibuf.iter().find(|k| !ibuf.contains_key(*k)) {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    missing.clone(),
                    origin,
                    "缺少必需整数缓冲键",
                ));
            }
            if let Some(extra) = ibuf.keys().find(|k| !exp_ibuf.contains(*k)) {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    extra.clone(),
                    origin,
                    "存在未登记的整数缓冲键",
                ));
            }
        }

        let revin = if cfg.use_revin {
            Some(RevIN {
                num_features: cfg.n_points,
                eps: 1e-5,
                subtract_last: false,
                affine_weight: Some(require_f32(
                    params,
                    "revin_layer.affine_weight",
                    &[cfg.n_points],
                    origin,
                )?),
                affine_bias: Some(require_f32(
                    params,
                    "revin_layer.affine_bias",
                    &[cfg.n_points],
                    origin,
                )?),
            })
        } else {
            None
        };
        let lf_encoder = if cfg.lf_input_mode == LfInputMode::Sequence {
            Some(LfGru::from_named(
                "lf_encoder",
                cfg.n_lf_features,
                cfg.eff_lf_encoder_hidden_dim(),
                params,
                origin,
            )?)
        } else {
            None
        };
        let (dwt, idwt) = load_dwt_idwt_pair(&cfg.wavelet, cfg.wavelet_j, f32_buffers, origin)
            .map_err(GraphLfWorldError::from)?;
        let graph_constructor = load_graph_constructor(
            params,
            cfg.n_points,
            cfg.node_dim,
            cfg.subgraph_size,
            origin,
        )
        .map_err(GraphLfWorldError::from)?;
        let mut nets = Vec::with_capacity(gp_cfgs.len());
        for (i, gc) in gp_cfgs.into_iter().enumerate() {
            nets.push(load_gp_module(i, gc, params, origin).map_err(GraphLfWorldError::from)?);
        }
        let mamba_block =
            load_wave_mamba_block("mamba_block", cfg.n_points, &m_cfg, params, origin)
                .map_err(GraphLfWorldError::from)?;
        let moe_block = build_moe_block_from_state(
            cfg.n_points,
            cfg.num_experts,
            cfg.gating_top_n,
            params,
            f32_buffers,
            origin,
        )
        .map_err(GraphLfWorldError::from)?;
        let dynamic_modulator = DynamicModulator::from_named(
            "dynamic_modulator",
            lf_ctx_dim,
            cfg.n_points,
            DynamicModulator::DEFAULT_HIDDEN_DIM,
            params,
            origin,
        )?;
        let quality_head = QualityRiskHead::from_named(
            "quality_head",
            cfg.n_points,
            lf_ctx_dim,
            cfg.pred_len,
            cfg.quality_knot_count,
            q_hidden,
            1,
            params,
            origin,
        )?;
        let lf_feature_modulation = if cfg.lf_feature_modulation {
            Some(LFContextFiLM::from_named(
                "lf_feature_modulation",
                lf_ctx_dim,
                cfg.n_points,
                cfg.lf_feature_modulation_hidden_dim,
                params,
                origin,
            )?)
        } else {
            None
        };
        let ood_head = if cfg.enable_ood_head {
            Some(OODHead::from_named(
                "ood_head",
                cfg.n_points,
                lf_ctx_dim,
                cfg.ood_embed_dim,
                cfg.ood_hidden_dim,
                OODHead::DEFAULT_EPSILON,
                cfg.ood_min_support_samples,
                params,
                f32_buffers,
                i64_buffers,
                origin,
            )?)
        } else {
            None
        };
        let nll_head = if cfg.enable_nll_head {
            Some(NLLHead::from_named(
                "nll_head",
                cfg.n_points,
                cfg.pred_len,
                cfg.nll_out_dim,
                cfg.eff_nll_hidden_dim(),
                cfg.nll_sigma_floor,
                params,
                origin,
            )?)
        } else {
            None
        };
        Ok(Self {
            revin,
            lf_encoder,
            dwt,
            idwt,
            graph_constructor,
            nets,
            mamba_block,
            moe_block,
            projection_w: require_f32(
                params,
                "projection.weight",
                &[cfg.c_out, cfg.n_points],
                origin,
            )?,
            projection_b: require_f32(params, "projection.bias", &[cfg.c_out], origin)?,
            dynamic_modulator,
            quality_head,
            lf_feature_modulation,
            ood_head,
            nll_head,
            config: cfg,
        })
    }

    /// 从含 3 路/2 路共享存储别名的原始 PyTorch `state_dict` 严格去重后加载模型。
    pub fn from_pytorch_state_dict(
        cfg: LFCondMambaMoEWorldConfig,
        raw_f32: &NamedTensors,
        raw_i64: Option<&BTreeMap<String, i64>>,
    ) -> Result<Self, GraphLfWorldError> {
        let deduped = dedup_shared_state_dict(raw_f32, LFCOND_MAMBA_MOE_WORLD_ID)?;
        let mut params = NamedTensors::new();
        let mut bufs = NamedTensors::new();
        for (k, v) in deduped {
            if Self::is_f32_buffer_key(&k) {
                bufs.insert(k, v);
            } else {
                params.insert(k, v);
            }
        }
        Self::from_state(cfg, &params, Some(&bufs), raw_i64)
    }

    /// 替换可训练参数并保留当前全部非训练缓冲（DWT/IDWT、MoE 阈值与 OOD Welford 统计）。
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
        encode_glw_safetensors(&params, &bufs, &ibufs, LFCOND_MAMBA_MOE_WORLD_ID)
    }

    pub fn decode_from_safetensors(
        cfg: LFCondMambaMoEWorldConfig,
        bytes: &[u8],
    ) -> Result<Self, GraphLfWorldError> {
        let origin = LFCOND_MAMBA_MOE_WORLD_ID;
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
        Self::from_state(cfg, &params, Some(&f32_bufs), Some(&i64_bufs))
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
            LFCOND_MAMBA_MOE_WORLD_ID,
        )
    }

    pub fn compute_conditioned_adjacency(
        &self,
        lf_context: &Tensor,
    ) -> Result<(Tensor, Tensor), GraphLfWorldError> {
        let origin = LFCOND_MAMBA_MOE_WORLD_ID;
        let idx: Vec<usize> = (0..self.config.n_points).collect();
        let s_t = self
            .graph_constructor
            .forward(&idx)
            .map_err(|e| tensor_err(origin, "graph_constructor", e))?;
        let m_t = self.dynamic_modulator.forward(lf_context, origin)?;
        let raw = s_t
            .unsqueeze(0)
            .and_then(|s| s.broadcast_mul(&m_t))
            .and_then(|t| t.relu())
            .map_err(|e| tensor_err(origin, "conditioned_adj.raw", e))?;
        let a_t = softmax_last_dim_f32(&raw)
            .map_err(|e| tensor_err(origin, "conditioned_adj.softmax", e))?;
        Ok((a_t, m_t))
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
            LFCOND_MAMBA_MOE_WORLD_ID,
        )
    }

    /// 完整步骤 1–11 前向（`training=true` 时更新 `ood_head` 支撑集统计；`x_dec`/`x_mark_*` 不参与计算）。
    pub fn forward_mut(
        &mut self,
        x_fast: &Tensor,
        x_lf: &Tensor,
        training: bool,
        routing_probs: Option<&Tensor>,
    ) -> Result<LFCondMambaOutput, GraphLfWorldError> {
        let origin = LFCOND_MAMBA_MOE_WORLD_ID;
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

        // 1. RevIN 归一化
        let (x_in, stats) = match &self.revin {
            Some(rv) => {
                let (xn, st) = rv
                    .norm(x_fast)
                    .map_err(|e| tensor_err(origin, "revin_norm", e))?;
                (xn, Some(st))
            }
            None => (x_fast.clone(), None),
        };

        // 2. DWT 小波分解
        let in_dwt = x_in
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "in_dwt", e))?;
        let (yl, yhs) = self
            .dwt
            .forward(&in_dwt)
            .map_err(|e| tensor_err(origin, "dwt", e))?;
        let mut coefs = Vec::with_capacity(yhs.len() + 1);
        coefs.push(yl);
        coefs.extend(yhs);
        let dwt_shapes: Vec<Vec<usize>> = coefs.iter().map(|c| c.dims().to_vec()).collect();
        if coefs.len() != self.nets.len() {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "nets",
                origin,
                "小波子带数与图传播模块数不符",
            ));
        }

        // 3. 低频上下文编码与条件动态邻接
        let lf_context = self.encode_lf_context(x_lf, batch)?;
        let (a_t, _m_t) = self.compute_conditioned_adjacency(&lf_context)?;

        // 4–5. 经外部批量邻接 A_t 驱动 GPModule 并拼接原系数与预测增量
        let mut coefs_idwt = Vec::with_capacity(coefs.len());
        for (coef, net) in coefs.iter().zip(self.nets.iter()) {
            let coef_in = coef
                .permute((0, 2, 1))
                .and_then(|t| t.unsqueeze(3))
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(origin, "gp_in", e))?;
            let gp_out = net
                .forward(&coef_in, Some(&a_t), None, &self.graph_constructor)
                .and_then(|t| t.squeeze(3))
                .and_then(|t| t.permute((0, 2, 1)))
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(origin, "gp_out", e))?;
            let combined =
                Tensor::cat(&[coef, &gp_out], 2).map_err(|e| tensor_err(origin, "idwt_cat", e))?;
            coefs_idwt.push(combined);
        }

        // 6. IDWT 重构
        let out = self
            .idwt
            .forward(&coefs_idwt[0], &coefs_idwt[1..])
            .map_err(|e| tensor_err(origin, "idwt", e))?;

        // 7. 截取未来预测窗 + 可选 LFContextFiLM 调制
        let out_t = out
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "idwt_t", e))?;
        let total_l = out_t.dim(1).map_err(|e| tensor_err(origin, "idwt_t", e))?;
        if total_l < self.config.pred_len {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "idwt",
                origin,
                "IDWT 重构长度小于 pred_len",
            ));
        }
        let pred_raw = out_t
            .narrow(1, total_l - self.config.pred_len, self.config.pred_len)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "pred_out", e))?;
        let pred_out = self.apply_lf_feature_modulation(&pred_raw, &lf_context)?;

        // 8. RevIN 反归一化得到 main_part
        let main_part = match (&self.revin, &stats) {
            (Some(rv), Some(st)) => rv
                .denorm(&pred_out, st)
                .map_err(|e| tensor_err(origin, "revin_denorm", e))?,
            _ => pred_out.clone(),
        };

        // 9. OutputProj: Mamba -> SparseMoE -> Linear
        let h_mamba = self
            .mamba_block
            .forward(&pred_out)
            .map_err(|e| tensor_err(origin, "mamba_block", e))?;
        let moe_out = self
            .moe_block
            .forward(&h_mamba, training, routing_probs)
            .map_err(|e| tensor_err(origin, "moe_block", e))?;
        let main_pred = linear_nd_f32(
            &moe_out.outputs,
            &self.projection_w,
            Some(&self.projection_b),
        )
        .map_err(|e| tensor_err(origin, "projection", e))?;

        // 10. QualityRiskHead
        let quality_pred = self.quality_head.forward(&pred_out, &lf_context, origin)?;

        // 11. 可选 OODHead / NLLHead
        let mut aux = LFCondAuxOutputs::default();
        if let Some(ood) = self.ood_head.as_mut() {
            let hist_emb = x_fast
                .mean(1)
                .map_err(|e| tensor_err(origin, "ood.hist_emb", e))?;
            let (z_ood, d_ood) = ood.forward(&hist_emb, &lf_context, training, training, origin)?;
            aux.ood_embedding = Some(z_ood);
            aux.ood_distance = Some(d_ood);
        }
        if let Some(nll) = self.nll_head.as_ref() {
            let (mu, log_sigma_sq) = nll.forward(&pred_out, origin)?;
            aux.nll_mu = Some(mu);
            aux.nll_log_sigma_sq = Some(log_sigma_sq);
        }

        Ok(LFCondMambaOutput {
            main_part,
            main_pred,
            quality_pred,
            conditioned_adj: a_t,
            dwt_shapes,
            moe_out,
            aux,
        })
    }

    /// 评估态不可变前向（不更新 OOD 支撑集缓冲）。
    pub fn forward_eval(
        &self,
        x_fast: &Tensor,
        x_lf: &Tensor,
        routing_probs: Option<&Tensor>,
    ) -> Result<LFCondMambaOutput, GraphLfWorldError> {
        let mut cloned = self.clone();
        cloned.forward_mut(x_fast, x_lf, false, routing_probs)
    }
}

impl GraphLfWorldModel for LFCondMambaMoEWorld {
    fn id(&self) -> &'static str {
        LFCOND_MAMBA_MOE_WORLD_ID
    }

    fn task(&self) -> &str {
        "long_term_forecast"
    }

    fn input_channels(&self) -> usize {
        self.config.n_points
    }

    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        if let Some(rv) = &self.revin {
            if let Some(w) = &rv.affine_weight {
                out.insert("revin_layer.affine_weight".into(), w.clone());
            }
            if let Some(b) = &rv.affine_bias {
                out.insert("revin_layer.affine_bias".into(), b.clone());
            }
        }
        if let Some(gru) = &self.lf_encoder {
            gru.insert_params("lf_encoder", &mut out);
        }
        insert_graph_params(&self.graph_constructor, &mut out);
        for (i, net) in self.nets.iter().enumerate() {
            insert_gp_params(i, net, &mut out);
        }
        insert_wave_mamba_block_params("mamba_block", &self.mamba_block, &mut out);
        insert_moe_block_params(&self.moe_block, &mut out);
        out.insert("projection.weight".into(), self.projection_w.clone());
        out.insert("projection.bias".into(), self.projection_b.clone());
        self.dynamic_modulator
            .insert_params("dynamic_modulator", &mut out);
        self.quality_head.insert_params("quality_head", &mut out);
        if let Some(film) = &self.lf_feature_modulation {
            film.insert_params("lf_feature_modulation", &mut out);
        }
        if let Some(ood) = &self.ood_head {
            ood.insert_params("ood_head", &mut out);
        }
        if let Some(nll) = &self.nll_head {
            nll.insert_params("nll_head", &mut out);
        }
        out
    }

    fn f32_buffers(&self) -> Result<NamedTensors, GraphLfWorldError> {
        let origin = LFCOND_MAMBA_MOE_WORLD_ID;
        let mut out = NamedTensors::new();
        insert_dwt_buffers(&self.dwt, &self.idwt, &mut out, origin)
            .map_err(GraphLfWorldError::from)?;
        insert_moe_threshold_buffers(&self.moe_block, &mut out, origin)
            .map_err(GraphLfWorldError::from)?;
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

    fn config_json(&self) -> Result<Value, GraphLfWorldError> {
        serde_json::to_value(&self.config).map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "config",
                LFCOND_MAMBA_MOE_WORLD_ID,
                "配置序列化失败",
            )
        })
    }
}
