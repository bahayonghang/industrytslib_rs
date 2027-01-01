//! `MTMambaBase`、`MTMambaRevIN`、`MTMambaDWT` 与 `MTMambaMoE` 消融变体实现（#24，方案 A）。

use std::collections::BTreeSet;

use candle_core::Tensor;
use its_nn::frequency::graph::{GpModule, GraphConstructor};
use its_nn::frequency::wavelet::{Dwt1dForward, Dwt1dInverse};
use its_nn::mamba::MambaBlockConfig;
use its_nn::multiscale_mamba::WaveMambaBlock;
use its_nn::revin::RevIN;
use its_nn::st_moe::{MoeOutput, SparseMoEBlock};
use its_nn::tensor_ops::linear_nd_f32;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::frequency::waveform::{
    add_graph_param_keys, gp_configs_for_wavelet, gp_param_specs, insert_gp_params,
    insert_graph_params, load_gp_module, load_graph_constructor,
};
use crate::frequency::wavemoe::build_moe_block_from_state;

use super::{
    InitSpec, MTMAMBA_BASE_ID, MTMAMBA_DWT_ID, MTMAMBA_MOE_ID, MTMAMBA_REVIN_ID,
    MultiscaleMambaError, MultiscaleMambaErrorKind, MultiscaleMambaModel, NamedTensors,
    add_moe_block_keys, add_wave_mamba_block_keys, check_dropout_zero, check_exact_keys,
    dwt_buffer_keys, gp_wavelet_forward, init_gp_params_ms, init_graph_params_ms,
    init_moe_block_params_ms, init_wave_mamba_block_params, insert_dwt_buffers,
    insert_moe_block_params, insert_moe_threshold_buffers, insert_wave_mamba_block_params,
    load_dwt_idwt_pair, load_wave_mamba_block, moe_threshold_buffer_keys, require_f32, tensor_err,
};

fn default_c_out_one() -> usize {
    1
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MtMambaBaseConfig {
    pub seq_len: usize,
    pub pred_len: usize,
    pub n_points: usize,
    pub dropout: f64,
    #[serde(default = "default_c_out_one")]
    pub c_out: usize,
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    #[serde(default = "default_d_state")]
    pub d_state: usize,
    #[serde(default = "default_d_conv")]
    pub d_conv: usize,
    #[serde(default = "default_expand")]
    pub expand: usize,
}

impl MtMambaBaseConfig {
    pub fn validate(&self, origin: &str) -> Result<(), MultiscaleMambaError> {
        check_dropout_zero(self.dropout, origin)?;
        if self.seq_len == 0
            || self.pred_len == 0
            || self.n_points == 0
            || self.c_out == 0
            || self.d_model == 0
            || self.d_state == 0
            || self.d_conv == 0
            || self.expand == 0
        {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                origin,
                "MTMamba 维度参数须为正",
            ));
        }
        Ok(())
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
}

pub type MtMambaRevinConfig = MtMambaBaseConfig;

#[derive(Clone, Debug)]
pub struct MtMambaBase {
    pub config: MtMambaBaseConfig,
    pub mamba_block: WaveMambaBlock,
    pub forecaster_w: Tensor,
    pub forecaster_b: Tensor,
    pub projection_w: Tensor,
    pub projection_b: Tensor,
}

impl MtMambaBase {
    pub fn init(
        cfg: MtMambaBaseConfig,
        spec: &InitSpec,
        seed: u64,
    ) -> Result<Self, MultiscaleMambaError> {
        cfg.validate(MTMAMBA_BASE_ID)?;
        spec.validate(MTMAMBA_BASE_ID)?;
        let mut params = NamedTensors::new();
        init_wave_mamba_block_params(
            spec,
            seed,
            "mamba_block",
            cfg.n_points,
            &cfg.mamba_cfg(),
            &mut params,
            MTMAMBA_BASE_ID,
        )?;
        params.insert(
            "forecaster.weight".into(),
            spec.gen_tensor(
                seed,
                "forecaster.weight",
                &[cfg.pred_len, cfg.seq_len],
                MTMAMBA_BASE_ID,
            )?,
        );
        params.insert(
            "forecaster.bias".into(),
            spec.gen_tensor(seed, "forecaster.bias", &[cfg.pred_len], MTMAMBA_BASE_ID)?,
        );
        params.insert(
            "projection.weight".into(),
            spec.gen_tensor(
                seed,
                "projection.weight",
                &[cfg.c_out, cfg.n_points],
                MTMAMBA_BASE_ID,
            )?,
        );
        params.insert(
            "projection.bias".into(),
            spec.gen_tensor(seed, "projection.bias", &[cfg.c_out], MTMAMBA_BASE_ID)?,
        );
        Self::from_state(cfg, &params)
    }

    pub fn from_state(
        cfg: MtMambaBaseConfig,
        params: &NamedTensors,
    ) -> Result<Self, MultiscaleMambaError> {
        cfg.validate(MTMAMBA_BASE_ID)?;
        let m_cfg = cfg.mamba_cfg();
        let mut expected = BTreeSet::new();
        add_wave_mamba_block_keys("mamba_block", &m_cfg, &mut expected);
        for k in [
            "forecaster.weight",
            "forecaster.bias",
            "projection.weight",
            "projection.bias",
        ] {
            expected.insert(k.into());
        }
        check_exact_keys(params, &expected, MTMAMBA_BASE_ID, "参数")?;
        Ok(Self {
            mamba_block: load_wave_mamba_block(
                "mamba_block",
                cfg.n_points,
                &m_cfg,
                params,
                MTMAMBA_BASE_ID,
            )?,
            forecaster_w: require_f32(
                params,
                "forecaster.weight",
                &[cfg.pred_len, cfg.seq_len],
                MTMAMBA_BASE_ID,
            )?,
            forecaster_b: require_f32(params, "forecaster.bias", &[cfg.pred_len], MTMAMBA_BASE_ID)?,
            projection_w: require_f32(
                params,
                "projection.weight",
                &[cfg.c_out, cfg.n_points],
                MTMAMBA_BASE_ID,
            )?,
            projection_b: require_f32(params, "projection.bias", &[cfg.c_out], MTMAMBA_BASE_ID)?,
            config: cfg,
        })
    }

    pub fn forward(
        &self,
        x_enc: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor), MultiscaleMambaError> {
        let (_b, seq_len, width) = x_enc
            .dims3()
            .map_err(|e| tensor_err(MTMAMBA_BASE_ID, "x_enc", e))?;
        if seq_len != self.config.seq_len || width != self.config.n_points {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidInput,
                "x_enc",
                MTMAMBA_BASE_ID,
                "输入形状与配置不符",
            ));
        }
        let x_model = self
            .mamba_block
            .forward(x_enc)
            .map_err(|e| tensor_err(MTMAMBA_BASE_ID, "mamba_block", e))?;
        let x_t = x_model
            .transpose(1, 2)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(MTMAMBA_BASE_ID, "transpose", e))?;
        let main_part = linear_nd_f32(&x_t, &self.forecaster_w, Some(&self.forecaster_b))
            .and_then(|t| t.transpose(1, 2))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(MTMAMBA_BASE_ID, "forecaster", e))?;
        let extra_out = linear_nd_f32(&main_part, &self.projection_w, Some(&self.projection_b))
            .map_err(|e| tensor_err(MTMAMBA_BASE_ID, "projection", e))?;
        Ok((main_part, extra_out, x_model))
    }
}

impl MultiscaleMambaModel for MtMambaBase {
    fn id(&self) -> &'static str {
        MTMAMBA_BASE_ID
    }
    fn task(&self) -> &str {
        "long_term_forecast"
    }
    fn input_channels(&self) -> usize {
        self.config.n_points
    }
    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        insert_wave_mamba_block_params("mamba_block", &self.mamba_block, &mut out);
        out.insert("forecaster.weight".into(), self.forecaster_w.clone());
        out.insert("forecaster.bias".into(), self.forecaster_b.clone());
        out.insert("projection.weight".into(), self.projection_w.clone());
        out.insert("projection.bias".into(), self.projection_b.clone());
        out
    }
    fn f32_buffers(&self) -> Result<NamedTensors, MultiscaleMambaError> {
        Ok(NamedTensors::new())
    }
    fn config_json(&self) -> Result<Value, MultiscaleMambaError> {
        serde_json::to_value(&self.config).map_err(|_| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                MTMAMBA_BASE_ID,
                "配置序列化失败",
            )
        })
    }
}

#[derive(Clone, Debug)]
pub struct MtMambaRevin {
    pub config: MtMambaRevinConfig,
    pub revin: RevIN,
    pub mamba_block: WaveMambaBlock,
    pub forecaster_w: Tensor,
    pub forecaster_b: Tensor,
    pub projection_w: Tensor,
    pub projection_b: Tensor,
}

impl MtMambaRevin {
    pub fn init(
        cfg: MtMambaRevinConfig,
        spec: &InitSpec,
        seed: u64,
    ) -> Result<Self, MultiscaleMambaError> {
        cfg.validate(MTMAMBA_REVIN_ID)?;
        spec.validate(MTMAMBA_REVIN_ID)?;
        let mut params = NamedTensors::new();
        params.insert(
            "revin_layer.affine_weight".into(),
            spec.gen_tensor(
                seed,
                "revin_layer.affine_weight",
                &[cfg.n_points],
                MTMAMBA_REVIN_ID,
            )?,
        );
        params.insert(
            "revin_layer.affine_bias".into(),
            spec.gen_tensor(
                seed,
                "revin_layer.affine_bias",
                &[cfg.n_points],
                MTMAMBA_REVIN_ID,
            )?,
        );
        init_wave_mamba_block_params(
            spec,
            seed,
            "mamba_block",
            cfg.n_points,
            &cfg.mamba_cfg(),
            &mut params,
            MTMAMBA_REVIN_ID,
        )?;
        params.insert(
            "forecaster.weight".into(),
            spec.gen_tensor(
                seed,
                "forecaster.weight",
                &[cfg.pred_len, cfg.seq_len],
                MTMAMBA_REVIN_ID,
            )?,
        );
        params.insert(
            "forecaster.bias".into(),
            spec.gen_tensor(seed, "forecaster.bias", &[cfg.pred_len], MTMAMBA_REVIN_ID)?,
        );
        params.insert(
            "projection.weight".into(),
            spec.gen_tensor(
                seed,
                "projection.weight",
                &[cfg.c_out, cfg.n_points],
                MTMAMBA_REVIN_ID,
            )?,
        );
        params.insert(
            "projection.bias".into(),
            spec.gen_tensor(seed, "projection.bias", &[cfg.c_out], MTMAMBA_REVIN_ID)?,
        );
        Self::from_state(cfg, &params)
    }

    pub fn from_state(
        cfg: MtMambaRevinConfig,
        params: &NamedTensors,
    ) -> Result<Self, MultiscaleMambaError> {
        cfg.validate(MTMAMBA_REVIN_ID)?;
        let m_cfg = cfg.mamba_cfg();
        let mut expected = BTreeSet::new();
        expected.insert("revin_layer.affine_weight".into());
        expected.insert("revin_layer.affine_bias".into());
        add_wave_mamba_block_keys("mamba_block", &m_cfg, &mut expected);
        for k in [
            "forecaster.weight",
            "forecaster.bias",
            "projection.weight",
            "projection.bias",
        ] {
            expected.insert(k.into());
        }
        check_exact_keys(params, &expected, MTMAMBA_REVIN_ID, "参数")?;
        Ok(Self {
            revin: RevIN {
                num_features: cfg.n_points,
                eps: 1e-5,
                subtract_last: false,
                affine_weight: Some(require_f32(
                    params,
                    "revin_layer.affine_weight",
                    &[cfg.n_points],
                    MTMAMBA_REVIN_ID,
                )?),
                affine_bias: Some(require_f32(
                    params,
                    "revin_layer.affine_bias",
                    &[cfg.n_points],
                    MTMAMBA_REVIN_ID,
                )?),
            },
            mamba_block: load_wave_mamba_block(
                "mamba_block",
                cfg.n_points,
                &m_cfg,
                params,
                MTMAMBA_REVIN_ID,
            )?,
            forecaster_w: require_f32(
                params,
                "forecaster.weight",
                &[cfg.pred_len, cfg.seq_len],
                MTMAMBA_REVIN_ID,
            )?,
            forecaster_b: require_f32(
                params,
                "forecaster.bias",
                &[cfg.pred_len],
                MTMAMBA_REVIN_ID,
            )?,
            projection_w: require_f32(
                params,
                "projection.weight",
                &[cfg.c_out, cfg.n_points],
                MTMAMBA_REVIN_ID,
            )?,
            projection_b: require_f32(params, "projection.bias", &[cfg.c_out], MTMAMBA_REVIN_ID)?,
            config: cfg,
        })
    }

    pub fn forward(
        &self,
        x_enc: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor), MultiscaleMambaError> {
        let (_b, seq_len, width) = x_enc
            .dims3()
            .map_err(|e| tensor_err(MTMAMBA_REVIN_ID, "x_enc", e))?;
        if seq_len != self.config.seq_len || width != self.config.n_points {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidInput,
                "x_enc",
                MTMAMBA_REVIN_ID,
                "输入形状与配置不符",
            ));
        }
        let (x_in, stats) = self
            .revin
            .norm(x_enc)
            .map_err(|e| tensor_err(MTMAMBA_REVIN_ID, "revin_norm", e))?;
        let x_model = self
            .mamba_block
            .forward(&x_in)
            .map_err(|e| tensor_err(MTMAMBA_REVIN_ID, "mamba_block", e))?;
        let x_t = x_model
            .transpose(1, 2)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(MTMAMBA_REVIN_ID, "transpose", e))?;
        let pred = linear_nd_f32(&x_t, &self.forecaster_w, Some(&self.forecaster_b))
            .and_then(|t| t.transpose(1, 2))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(MTMAMBA_REVIN_ID, "forecaster", e))?;
        let main_part = self
            .revin
            .denorm(&pred, &stats)
            .map_err(|e| tensor_err(MTMAMBA_REVIN_ID, "revin_denorm", e))?;
        // 对齐 MTWaveMambaMOE.py:522：extra_out 消费反归一化后的 main_part。
        let extra_out = linear_nd_f32(&main_part, &self.projection_w, Some(&self.projection_b))
            .map_err(|e| tensor_err(MTMAMBA_REVIN_ID, "projection", e))?;
        Ok((main_part, extra_out, x_in))
    }
}

impl MultiscaleMambaModel for MtMambaRevin {
    fn id(&self) -> &'static str {
        MTMAMBA_REVIN_ID
    }
    fn task(&self) -> &str {
        "long_term_forecast"
    }
    fn input_channels(&self) -> usize {
        self.config.n_points
    }
    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        if let Some(w) = &self.revin.affine_weight {
            out.insert("revin_layer.affine_weight".into(), w.clone());
        }
        if let Some(b) = &self.revin.affine_bias {
            out.insert("revin_layer.affine_bias".into(), b.clone());
        }
        insert_wave_mamba_block_params("mamba_block", &self.mamba_block, &mut out);
        out.insert("forecaster.weight".into(), self.forecaster_w.clone());
        out.insert("forecaster.bias".into(), self.forecaster_b.clone());
        out.insert("projection.weight".into(), self.projection_w.clone());
        out.insert("projection.bias".into(), self.projection_b.clone());
        out
    }
    fn f32_buffers(&self) -> Result<NamedTensors, MultiscaleMambaError> {
        Ok(NamedTensors::new())
    }
    fn config_json(&self) -> Result<Value, MultiscaleMambaError> {
        serde_json::to_value(&self.config).map_err(|_| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                MTMAMBA_REVIN_ID,
                "配置序列化失败",
            )
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MtMambaDwtConfig {
    pub seq_len: usize,
    pub pred_len: usize,
    pub n_points: usize,
    pub dropout: f64,
    #[serde(default = "default_c_out_one")]
    pub c_out: usize,
    #[serde(default)]
    pub in_channels: Option<usize>,
    #[serde(default)]
    pub use_revin: bool,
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
}

impl MtMambaDwtConfig {
    pub fn validate(&self) -> Result<(), MultiscaleMambaError> {
        check_dropout_zero(self.dropout, MTMAMBA_DWT_ID)?;
        if self.use_revin {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "use_revin",
                MTMAMBA_DWT_ID,
                "MTMambaDWT 固定关闭 RevIN",
            ));
        }
        if self.seq_len == 0
            || self.pred_len == 0
            || self.n_points == 0
            || self.c_out == 0
            || self.wavelet_j == 0
            || self.subgraph_size == 0
            || self.node_dim == 0
            || self.n_gnn_layer == 0
            || self.d_model == 0
            || self.d_state == 0
            || self.d_conv == 0
            || self.expand == 0
            || self.subgraph_size > self.n_points
        {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                MTMAMBA_DWT_ID,
                "MTMambaDWT 维度与层数参数非法",
            ));
        }
        Ok(())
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
}

#[derive(Clone, Debug)]
pub struct MtMambaDwt {
    pub config: MtMambaDwtConfig,
    pub dwt: Dwt1dForward,
    pub idwt: Dwt1dInverse,
    pub graph_constructor: GraphConstructor,
    pub nets: Vec<GpModule>,
    pub mamba_block: WaveMambaBlock,
    pub projection_w: Tensor,
    pub projection_b: Tensor,
}

impl MtMambaDwt {
    pub fn init(
        cfg: MtMambaDwtConfig,
        spec: &InitSpec,
        seed: u64,
    ) -> Result<Self, MultiscaleMambaError> {
        cfg.validate()?;
        spec.validate(MTMAMBA_DWT_ID)?;
        let (gp_cfgs, _) = gp_configs_for_wavelet(
            cfg.seq_len,
            cfg.pred_len,
            cfg.n_points,
            &cfg.wavelet,
            cfg.wavelet_j,
            cfg.n_gnn_layer,
            true,
            MTMAMBA_DWT_ID,
        )?;
        let mut params = NamedTensors::new();
        init_graph_params_ms(
            spec,
            seed,
            cfg.n_points,
            cfg.node_dim,
            &mut params,
            MTMAMBA_DWT_ID,
        )?;
        init_gp_params_ms(spec, seed, &gp_cfgs, &mut params, MTMAMBA_DWT_ID)?;
        init_wave_mamba_block_params(
            spec,
            seed,
            "mamba_block",
            cfg.n_points,
            &cfg.mamba_cfg(),
            &mut params,
            MTMAMBA_DWT_ID,
        )?;
        params.insert(
            "projection.weight".into(),
            spec.gen_tensor(
                seed,
                "projection.weight",
                &[cfg.c_out, cfg.n_points],
                MTMAMBA_DWT_ID,
            )?,
        );
        params.insert(
            "projection.bias".into(),
            spec.gen_tensor(seed, "projection.bias", &[cfg.c_out], MTMAMBA_DWT_ID)?,
        );
        Self::from_state(cfg, &params, None)
    }

    pub fn from_state(
        cfg: MtMambaDwtConfig,
        params: &NamedTensors,
        buffers: Option<&NamedTensors>,
    ) -> Result<Self, MultiscaleMambaError> {
        cfg.validate()?;
        let (gp_cfgs, _) = gp_configs_for_wavelet(
            cfg.seq_len,
            cfg.pred_len,
            cfg.n_points,
            &cfg.wavelet,
            cfg.wavelet_j,
            cfg.n_gnn_layer,
            true,
            MTMAMBA_DWT_ID,
        )?;
        let m_cfg = cfg.mamba_cfg();
        let mut expected = BTreeSet::new();
        add_graph_param_keys(&mut expected);
        for (i, gc) in gp_cfgs.iter().enumerate() {
            for (k, _) in gp_param_specs(i, gc) {
                expected.insert(k);
            }
        }
        add_wave_mamba_block_keys("mamba_block", &m_cfg, &mut expected);
        expected.insert("projection.weight".into());
        expected.insert("projection.bias".into());
        check_exact_keys(params, &expected, MTMAMBA_DWT_ID, "参数")?;
        if let Some(buf) = buffers {
            let mut exp_buf = BTreeSet::new();
            dwt_buffer_keys(&mut exp_buf);
            check_exact_keys(buf, &exp_buf, MTMAMBA_DWT_ID, "缓冲")?;
        }
        let (dwt, idwt) = load_dwt_idwt_pair(&cfg.wavelet, cfg.wavelet_j, buffers, MTMAMBA_DWT_ID)?;
        let graph_constructor = load_graph_constructor(
            params,
            cfg.n_points,
            cfg.node_dim,
            cfg.subgraph_size,
            MTMAMBA_DWT_ID,
        )?;
        let mut nets = Vec::with_capacity(gp_cfgs.len());
        for (i, gc) in gp_cfgs.into_iter().enumerate() {
            nets.push(load_gp_module(i, gc, params, MTMAMBA_DWT_ID)?);
        }
        let mamba_block =
            load_wave_mamba_block("mamba_block", cfg.n_points, &m_cfg, params, MTMAMBA_DWT_ID)?;
        Ok(Self {
            dwt,
            idwt,
            graph_constructor,
            nets,
            mamba_block,
            projection_w: require_f32(
                params,
                "projection.weight",
                &[cfg.c_out, cfg.n_points],
                MTMAMBA_DWT_ID,
            )?,
            projection_b: require_f32(params, "projection.bias", &[cfg.c_out], MTMAMBA_DWT_ID)?,
            config: cfg,
        })
    }

    pub fn forward(
        &self,
        x_enc: &Tensor,
    ) -> Result<(Tensor, Tensor, Vec<Vec<usize>>), MultiscaleMambaError> {
        let (_b, seq_len, width) = x_enc
            .dims3()
            .map_err(|e| tensor_err(MTMAMBA_DWT_ID, "x_enc", e))?;
        if seq_len != self.config.seq_len || width != self.config.n_points {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidInput,
                "x_enc",
                MTMAMBA_DWT_ID,
                "输入形状与配置不符",
            ));
        }
        let (pred_out, shapes) = gp_wavelet_forward(
            x_enc,
            &self.dwt,
            &self.idwt,
            &self.graph_constructor,
            &self.nets,
            self.config.pred_len,
            MTMAMBA_DWT_ID,
        )?;
        let main_part = self
            .mamba_block
            .forward(&pred_out)
            .map_err(|e| tensor_err(MTMAMBA_DWT_ID, "mamba_block", e))?;
        let extra_out = linear_nd_f32(&main_part, &self.projection_w, Some(&self.projection_b))
            .map_err(|e| tensor_err(MTMAMBA_DWT_ID, "projection", e))?;
        Ok((main_part, extra_out, shapes))
    }
}

impl MultiscaleMambaModel for MtMambaDwt {
    fn id(&self) -> &'static str {
        MTMAMBA_DWT_ID
    }
    fn task(&self) -> &str {
        "long_term_forecast"
    }
    fn input_channels(&self) -> usize {
        self.config.n_points
    }
    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        insert_graph_params(&self.graph_constructor, &mut out);
        for (i, net) in self.nets.iter().enumerate() {
            insert_gp_params(i, net, &mut out);
        }
        insert_wave_mamba_block_params("mamba_block", &self.mamba_block, &mut out);
        out.insert("projection.weight".into(), self.projection_w.clone());
        out.insert("projection.bias".into(), self.projection_b.clone());
        out
    }
    fn f32_buffers(&self) -> Result<NamedTensors, MultiscaleMambaError> {
        let mut out = NamedTensors::new();
        insert_dwt_buffers(&self.dwt, &self.idwt, &mut out, MTMAMBA_DWT_ID)?;
        Ok(out)
    }
    fn config_json(&self) -> Result<Value, MultiscaleMambaError> {
        serde_json::to_value(&self.config).map_err(|_| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                MTMAMBA_DWT_ID,
                "配置序列化失败",
            )
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MtMambaMoeConfig {
    pub seq_len: usize,
    pub pred_len: usize,
    pub n_points: usize,
    pub dropout: f64,
    #[serde(default = "default_c_out_one")]
    pub c_out: usize,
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
}

impl MtMambaMoeConfig {
    pub fn validate(&self) -> Result<(), MultiscaleMambaError> {
        check_dropout_zero(self.dropout, MTMAMBA_MOE_ID)?;
        if self.seq_len == 0
            || self.pred_len == 0
            || self.n_points == 0
            || self.c_out == 0
            || self.d_model == 0
            || self.d_state == 0
            || self.d_conv == 0
            || self.expand == 0
            || self.num_experts == 0
        {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                MTMAMBA_MOE_ID,
                "MTMambaMoE 维度参数须为正",
            ));
        }
        if self.gating_top_n < 2 || self.gating_top_n > self.num_experts {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "gating_top_n",
                MTMAMBA_MOE_ID,
                "gating_top_n 须满足 2 <= gating_top_n <= num_experts",
            ));
        }
        Ok(())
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
}

#[derive(Clone, Debug)]
pub struct MtMambaMoe {
    pub config: MtMambaMoeConfig,
    pub mamba_block: WaveMambaBlock,
    pub moe_block: SparseMoEBlock,
    pub forecaster_w: Tensor,
    pub forecaster_b: Tensor,
    pub projection_w: Tensor,
    pub projection_b: Tensor,
}

impl MtMambaMoe {
    pub fn init(
        cfg: MtMambaMoeConfig,
        spec: &InitSpec,
        seed: u64,
    ) -> Result<Self, MultiscaleMambaError> {
        cfg.validate()?;
        spec.validate(MTMAMBA_MOE_ID)?;
        let mut params = NamedTensors::new();
        init_wave_mamba_block_params(
            spec,
            seed,
            "mamba_block",
            cfg.n_points,
            &cfg.mamba_cfg(),
            &mut params,
            MTMAMBA_MOE_ID,
        )?;
        init_moe_block_params_ms(
            spec,
            seed,
            cfg.n_points,
            cfg.num_experts,
            &mut params,
            MTMAMBA_MOE_ID,
        )?;
        params.insert(
            "forecaster.weight".into(),
            spec.gen_tensor(
                seed,
                "forecaster.weight",
                &[cfg.pred_len, cfg.seq_len],
                MTMAMBA_MOE_ID,
            )?,
        );
        params.insert(
            "forecaster.bias".into(),
            spec.gen_tensor(seed, "forecaster.bias", &[cfg.pred_len], MTMAMBA_MOE_ID)?,
        );
        params.insert(
            "projection.weight".into(),
            spec.gen_tensor(
                seed,
                "projection.weight",
                &[cfg.c_out, cfg.n_points],
                MTMAMBA_MOE_ID,
            )?,
        );
        params.insert(
            "projection.bias".into(),
            spec.gen_tensor(seed, "projection.bias", &[cfg.c_out], MTMAMBA_MOE_ID)?,
        );
        Self::from_state(cfg, &params, None)
    }

    pub fn from_state(
        cfg: MtMambaMoeConfig,
        params: &NamedTensors,
        buffers: Option<&NamedTensors>,
    ) -> Result<Self, MultiscaleMambaError> {
        cfg.validate()?;
        let m_cfg = cfg.mamba_cfg();
        let mut expected = BTreeSet::new();
        add_wave_mamba_block_keys("mamba_block", &m_cfg, &mut expected);
        add_moe_block_keys(cfg.n_points, cfg.num_experts, &mut expected);
        for k in [
            "forecaster.weight",
            "forecaster.bias",
            "projection.weight",
            "projection.bias",
        ] {
            expected.insert(k.into());
        }
        check_exact_keys(params, &expected, MTMAMBA_MOE_ID, "参数")?;
        if let Some(buf) = buffers {
            let mut exp_buf = BTreeSet::new();
            moe_threshold_buffer_keys(&mut exp_buf);
            check_exact_keys(buf, &exp_buf, MTMAMBA_MOE_ID, "缓冲")?;
        }
        let mamba_block =
            load_wave_mamba_block("mamba_block", cfg.n_points, &m_cfg, params, MTMAMBA_MOE_ID)?;
        let moe_block = build_moe_block_from_state(
            cfg.n_points,
            cfg.num_experts,
            cfg.gating_top_n,
            params,
            buffers,
            MTMAMBA_MOE_ID,
        )?;
        Ok(Self {
            mamba_block,
            moe_block,
            forecaster_w: require_f32(
                params,
                "forecaster.weight",
                &[cfg.pred_len, cfg.seq_len],
                MTMAMBA_MOE_ID,
            )?,
            forecaster_b: require_f32(params, "forecaster.bias", &[cfg.pred_len], MTMAMBA_MOE_ID)?,
            projection_w: require_f32(
                params,
                "projection.weight",
                &[cfg.c_out, cfg.n_points],
                MTMAMBA_MOE_ID,
            )?,
            projection_b: require_f32(params, "projection.bias", &[cfg.c_out], MTMAMBA_MOE_ID)?,
            config: cfg,
        })
    }

    pub fn forward(
        &self,
        x_enc: &Tensor,
        training: bool,
        routing_probs: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor, MoeOutput), MultiscaleMambaError> {
        let (_b, seq_len, width) = x_enc
            .dims3()
            .map_err(|e| tensor_err(MTMAMBA_MOE_ID, "x_enc", e))?;
        if seq_len != self.config.seq_len || width != self.config.n_points {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidInput,
                "x_enc",
                MTMAMBA_MOE_ID,
                "输入形状与配置不符",
            ));
        }
        let x_model = self
            .mamba_block
            .forward(x_enc)
            .map_err(|e| tensor_err(MTMAMBA_MOE_ID, "mamba_block", e))?;
        let x_t = x_model
            .transpose(1, 2)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(MTMAMBA_MOE_ID, "transpose", e))?;
        let main_part = linear_nd_f32(&x_t, &self.forecaster_w, Some(&self.forecaster_b))
            .and_then(|t| t.transpose(1, 2))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(MTMAMBA_MOE_ID, "forecaster", e))?;
        let moe_out = self
            .moe_block
            .forward(&main_part, training, routing_probs)
            .map_err(|e| tensor_err(MTMAMBA_MOE_ID, "moe_block", e))?;
        let extra_out = linear_nd_f32(
            &moe_out.outputs,
            &self.projection_w,
            Some(&self.projection_b),
        )
        .map_err(|e| tensor_err(MTMAMBA_MOE_ID, "projection", e))?;
        Ok((main_part, extra_out, moe_out))
    }
}

impl MultiscaleMambaModel for MtMambaMoe {
    fn id(&self) -> &'static str {
        MTMAMBA_MOE_ID
    }
    fn task(&self) -> &str {
        "long_term_forecast"
    }
    fn input_channels(&self) -> usize {
        self.config.n_points
    }
    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        insert_wave_mamba_block_params("mamba_block", &self.mamba_block, &mut out);
        insert_moe_block_params(&self.moe_block, &mut out);
        out.insert("forecaster.weight".into(), self.forecaster_w.clone());
        out.insert("forecaster.bias".into(), self.forecaster_b.clone());
        out.insert("projection.weight".into(), self.projection_w.clone());
        out.insert("projection.bias".into(), self.projection_b.clone());
        out
    }
    fn f32_buffers(&self) -> Result<NamedTensors, MultiscaleMambaError> {
        let mut out = NamedTensors::new();
        insert_moe_threshold_buffers(&self.moe_block, &mut out, MTMAMBA_MOE_ID)?;
        Ok(out)
    }
    fn config_json(&self) -> Result<Value, MultiscaleMambaError> {
        serde_json::to_value(&self.config).map_err(|_| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                MTMAMBA_MOE_ID,
                "配置序列化失败",
            )
        })
    }
}
