//! `WaveMamba`、`MTWaveMamba` 与 `MTWaveMambaMOE` 实现（#24，方案 A）。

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
    InitSpec, MTWAVEMAMBA_ID, MTWAVEMAMBA_MOE_ID, MultiscaleMambaError, MultiscaleMambaErrorKind,
    MultiscaleMambaModel, NamedTensors, WAVEMAMBA_ID, add_moe_block_keys,
    add_wave_mamba_block_keys, check_dropout_zero, check_exact_keys, dwt_buffer_keys,
    gp_wavelet_forward, init_gp_params_ms, init_graph_params_ms, init_moe_block_params_ms,
    init_wave_mamba_block_params, insert_dwt_buffers, insert_moe_block_params,
    insert_moe_threshold_buffers, insert_wave_mamba_block_params, load_dwt_idwt_pair,
    load_wave_mamba_block, moe_threshold_buffer_keys, require_f32, tensor_err,
};

fn default_true() -> bool {
    true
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

fn default_c_out_one() -> usize {
    1
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaveMambaConfig {
    pub seq_len: usize,
    pub pred_len: usize,
    pub n_points: usize,
    pub dropout: f64,
    #[serde(default)]
    pub c_out: Option<usize>,
    #[serde(default)]
    pub in_channels: Option<usize>,
    #[serde(default = "default_true")]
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

impl WaveMambaConfig {
    pub fn eff_c_out(&self) -> usize {
        self.c_out.unwrap_or(self.n_points)
    }

    pub fn eff_in_channels(&self) -> usize {
        self.in_channels.unwrap_or(self.n_points)
    }

    pub fn dim_var(&self) -> usize {
        self.eff_in_channels().abs_diff(self.eff_c_out())
    }

    pub fn validate(&self) -> Result<(), MultiscaleMambaError> {
        check_dropout_zero(self.dropout, WAVEMAMBA_ID)?;
        if self.seq_len == 0
            || self.pred_len == 0
            || self.n_points == 0
            || self.eff_c_out() == 0
            || self.eff_in_channels() == 0
            || self.wavelet_j == 0
            || self.subgraph_size == 0
            || self.node_dim == 0
            || self.n_gnn_layer == 0
            || self.d_state == 0
            || self.d_conv == 0
            || self.expand == 0
        {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                WAVEMAMBA_ID,
                "WaveMamba 维度与层数参数须为正",
            ));
        }
        if self.subgraph_size > self.n_points {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "subgraph_size",
                WAVEMAMBA_ID,
                "subgraph_size 不能超过 n_points",
            ));
        }
        if self.eff_in_channels() != self.n_points {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "in_channels",
                WAVEMAMBA_ID,
                "WaveMamba 要求 in_channels == n_points",
            ));
        }
        Ok(())
    }

    /// 精确匹配上游 `WaveMamba.py:255-261`：忽略配置 `d_model`，固定使用 `n_points`。
    pub fn mamba_cfg(&self) -> MambaBlockConfig {
        MambaBlockConfig {
            d_model: self.n_points,
            d_state: self.d_state,
            d_conv: self.d_conv,
            expand: self.expand,
            dt_rank: self.n_points.div_ceil(16),
            conv_bias: true,
            bias: false,
        }
    }
}

pub enum WaveMambaOutput {
    Single(Tensor),
    Dual {
        main_part: Tensor,
        extra_out: Tensor,
    },
}

#[derive(Clone, Debug)]
pub struct WaveMamba {
    pub config: WaveMambaConfig,
    pub revin: Option<RevIN>,
    pub dwt: Dwt1dForward,
    pub idwt: Dwt1dInverse,
    pub graph_constructor: GraphConstructor,
    pub nets: Vec<GpModule>,
    pub mamba_block: WaveMambaBlock,
    /// 与上游 `state_dict` 对齐但 `forward` 不调用的投影参数。
    pub projection_w: Tensor,
    pub projection_b: Tensor,
    pub output_proj_w: Option<Tensor>,
    pub output_proj_b: Option<Tensor>,
}

impl WaveMamba {
    pub fn init(
        cfg: WaveMambaConfig,
        spec: &InitSpec,
        seed: u64,
    ) -> Result<Self, MultiscaleMambaError> {
        cfg.validate()?;
        spec.validate(WAVEMAMBA_ID)?;
        let (gp_cfgs, _) = gp_configs_for_wavelet(
            cfg.seq_len,
            cfg.pred_len,
            cfg.n_points,
            &cfg.wavelet,
            cfg.wavelet_j,
            cfg.n_gnn_layer,
            true,
            WAVEMAMBA_ID,
        )?;
        let mut params = NamedTensors::new();
        if cfg.use_revin {
            let ch = cfg.eff_in_channels();
            params.insert(
                "revin_layer.affine_weight".into(),
                spec.gen_tensor(seed, "revin_layer.affine_weight", &[ch], WAVEMAMBA_ID)?,
            );
            params.insert(
                "revin_layer.affine_bias".into(),
                spec.gen_tensor(seed, "revin_layer.affine_bias", &[ch], WAVEMAMBA_ID)?,
            );
        }
        init_graph_params_ms(
            spec,
            seed,
            cfg.n_points,
            cfg.node_dim,
            &mut params,
            WAVEMAMBA_ID,
        )?;
        init_gp_params_ms(spec, seed, &gp_cfgs, &mut params, WAVEMAMBA_ID)?;
        init_wave_mamba_block_params(
            spec,
            seed,
            "mamba_block",
            cfg.n_points,
            &cfg.mamba_cfg(),
            &mut params,
            WAVEMAMBA_ID,
        )?;
        params.insert(
            "projection.weight".into(),
            spec.gen_tensor(
                seed,
                "projection.weight",
                &[cfg.eff_c_out(), cfg.n_points],
                WAVEMAMBA_ID,
            )?,
        );
        params.insert(
            "projection.bias".into(),
            spec.gen_tensor(seed, "projection.bias", &[cfg.eff_c_out()], WAVEMAMBA_ID)?,
        );
        let dv = cfg.dim_var();
        if dv > 0 {
            params.insert(
                "output_proj.weight".into(),
                spec.gen_tensor(
                    seed,
                    "output_proj.weight",
                    &[dv, cfg.n_points],
                    WAVEMAMBA_ID,
                )?,
            );
            params.insert(
                "output_proj.bias".into(),
                spec.gen_tensor(seed, "output_proj.bias", &[dv], WAVEMAMBA_ID)?,
            );
        }
        Self::from_state(cfg, &params, None)
    }

    pub fn from_state(
        cfg: WaveMambaConfig,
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
            WAVEMAMBA_ID,
        )?;
        let m_cfg = cfg.mamba_cfg();
        let mut expected = BTreeSet::new();
        if cfg.use_revin {
            expected.insert("revin_layer.affine_weight".into());
            expected.insert("revin_layer.affine_bias".into());
        }
        add_graph_param_keys(&mut expected);
        for (i, gc) in gp_cfgs.iter().enumerate() {
            for (k, _) in gp_param_specs(i, gc) {
                expected.insert(k);
            }
        }
        add_wave_mamba_block_keys("mamba_block", &m_cfg, &mut expected);
        expected.insert("projection.weight".into());
        expected.insert("projection.bias".into());
        let dv = cfg.dim_var();
        if dv > 0 {
            expected.insert("output_proj.weight".into());
            expected.insert("output_proj.bias".into());
        }
        check_exact_keys(params, &expected, WAVEMAMBA_ID, "参数")?;
        if let Some(buf) = buffers {
            let mut exp_buf = BTreeSet::new();
            dwt_buffer_keys(&mut exp_buf);
            check_exact_keys(buf, &exp_buf, WAVEMAMBA_ID, "缓冲")?;
        }

        let revin = if cfg.use_revin {
            let ch = cfg.eff_in_channels();
            Some(RevIN {
                num_features: ch,
                eps: 1e-5,
                subtract_last: false,
                affine_weight: Some(require_f32(
                    params,
                    "revin_layer.affine_weight",
                    &[ch],
                    WAVEMAMBA_ID,
                )?),
                affine_bias: Some(require_f32(
                    params,
                    "revin_layer.affine_bias",
                    &[ch],
                    WAVEMAMBA_ID,
                )?),
            })
        } else {
            None
        };
        let (dwt, idwt) = load_dwt_idwt_pair(&cfg.wavelet, cfg.wavelet_j, buffers, WAVEMAMBA_ID)?;
        let graph_constructor = load_graph_constructor(
            params,
            cfg.n_points,
            cfg.node_dim,
            cfg.subgraph_size,
            WAVEMAMBA_ID,
        )?;
        let mut nets = Vec::with_capacity(gp_cfgs.len());
        for (i, gc) in gp_cfgs.into_iter().enumerate() {
            nets.push(load_gp_module(i, gc, params, WAVEMAMBA_ID)?);
        }
        let mamba_block =
            load_wave_mamba_block("mamba_block", cfg.n_points, &m_cfg, params, WAVEMAMBA_ID)?;
        let (output_proj_w, output_proj_b) = if dv > 0 {
            (
                Some(require_f32(
                    params,
                    "output_proj.weight",
                    &[dv, cfg.n_points],
                    WAVEMAMBA_ID,
                )?),
                Some(require_f32(
                    params,
                    "output_proj.bias",
                    &[dv],
                    WAVEMAMBA_ID,
                )?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            revin,
            dwt,
            idwt,
            graph_constructor,
            nets,
            mamba_block,
            projection_w: require_f32(
                params,
                "projection.weight",
                &[cfg.eff_c_out(), cfg.n_points],
                WAVEMAMBA_ID,
            )?,
            projection_b: require_f32(params, "projection.bias", &[cfg.eff_c_out()], WAVEMAMBA_ID)?,
            output_proj_w,
            output_proj_b,
            config: cfg,
        })
    }

    pub fn forward(
        &self,
        x_enc: &Tensor,
    ) -> Result<(WaveMambaOutput, Vec<Vec<usize>>), MultiscaleMambaError> {
        let (_b, seq_len, width) = x_enc
            .dims3()
            .map_err(|e| tensor_err(WAVEMAMBA_ID, "x_enc", e))?;
        if seq_len != self.config.seq_len || width != self.config.n_points {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidInput,
                "x_enc",
                WAVEMAMBA_ID,
                "输入形状与配置不符",
            ));
        }
        let (x_in, stats) = match &self.revin {
            Some(rv) => {
                let (xn, st) = rv
                    .norm(x_enc)
                    .map_err(|e| tensor_err(WAVEMAMBA_ID, "revin", e))?;
                (xn, Some(st))
            }
            None => (x_enc.clone(), None),
        };
        let (pred_out, shapes) = gp_wavelet_forward(
            &x_in,
            &self.dwt,
            &self.idwt,
            &self.graph_constructor,
            &self.nets,
            self.config.pred_len,
            WAVEMAMBA_ID,
        )?;
        let pred_out = self
            .mamba_block
            .forward(&pred_out)
            .map_err(|e| tensor_err(WAVEMAMBA_ID, "mamba_block", e))?;
        let main_part = match (&self.revin, &stats) {
            (Some(rv), Some(st)) => rv
                .denorm(&pred_out, st)
                .map_err(|e| tensor_err(WAVEMAMBA_ID, "revin_denorm", e))?,
            _ => pred_out.clone(),
        };
        if let (Some(w), Some(b)) = (&self.output_proj_w, &self.output_proj_b) {
            let extra_out = linear_nd_f32(&pred_out, w, Some(b))
                .map_err(|e| tensor_err(WAVEMAMBA_ID, "output_proj", e))?;
            Ok((
                WaveMambaOutput::Dual {
                    main_part,
                    extra_out,
                },
                shapes,
            ))
        } else {
            Ok((WaveMambaOutput::Single(main_part), shapes))
        }
    }
}

impl MultiscaleMambaModel for WaveMamba {
    fn id(&self) -> &'static str {
        WAVEMAMBA_ID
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
        insert_graph_params(&self.graph_constructor, &mut out);
        for (i, net) in self.nets.iter().enumerate() {
            insert_gp_params(i, net, &mut out);
        }
        insert_wave_mamba_block_params("mamba_block", &self.mamba_block, &mut out);
        out.insert("projection.weight".into(), self.projection_w.clone());
        out.insert("projection.bias".into(), self.projection_b.clone());
        if let (Some(w), Some(b)) = (&self.output_proj_w, &self.output_proj_b) {
            out.insert("output_proj.weight".into(), w.clone());
            out.insert("output_proj.bias".into(), b.clone());
        }
        out
    }
    fn f32_buffers(&self) -> Result<NamedTensors, MultiscaleMambaError> {
        let mut out = NamedTensors::new();
        insert_dwt_buffers(&self.dwt, &self.idwt, &mut out, WAVEMAMBA_ID)?;
        Ok(out)
    }
    fn config_json(&self) -> Result<Value, MultiscaleMambaError> {
        serde_json::to_value(&self.config).map_err(|_| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                WAVEMAMBA_ID,
                "配置序列化失败",
            )
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MTWaveMambaConfig {
    pub seq_len: usize,
    pub pred_len: usize,
    pub n_points: usize,
    pub dropout: f64,
    #[serde(default = "default_c_out_one")]
    pub c_out: usize,
    #[serde(default)]
    pub in_channels: Option<usize>,
    #[serde(default = "default_true")]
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

impl MTWaveMambaConfig {
    pub fn eff_in_channels(&self) -> usize {
        self.in_channels.unwrap_or(self.n_points)
    }

    pub fn validate(&self) -> Result<(), MultiscaleMambaError> {
        check_dropout_zero(self.dropout, MTWAVEMAMBA_ID)?;
        if self.seq_len == 0
            || self.pred_len == 0
            || self.n_points == 0
            || self.c_out == 0
            || self.eff_in_channels() == 0
            || self.wavelet_j == 0
            || self.subgraph_size == 0
            || self.node_dim == 0
            || self.n_gnn_layer == 0
            || self.d_model == 0
            || self.d_state == 0
            || self.d_conv == 0
            || self.expand == 0
        {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                MTWAVEMAMBA_ID,
                "MTWaveMamba 维度与层数参数须为正",
            ));
        }
        if self.subgraph_size > self.n_points || self.eff_in_channels() != self.n_points {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                MTWAVEMAMBA_ID,
                "MTWaveMamba 子图大小或输入通道非法",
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
pub struct MTWaveMamba {
    pub config: MTWaveMambaConfig,
    pub revin: Option<RevIN>,
    pub dwt: Dwt1dForward,
    pub idwt: Dwt1dInverse,
    pub graph_constructor: GraphConstructor,
    pub nets: Vec<GpModule>,
    pub mamba_block: WaveMambaBlock,
    pub output_proj_w: Tensor,
    pub output_proj_b: Tensor,
}

impl MTWaveMamba {
    pub fn init(
        cfg: MTWaveMambaConfig,
        spec: &InitSpec,
        seed: u64,
    ) -> Result<Self, MultiscaleMambaError> {
        cfg.validate()?;
        spec.validate(MTWAVEMAMBA_ID)?;
        let (gp_cfgs, _) = gp_configs_for_wavelet(
            cfg.seq_len,
            cfg.pred_len,
            cfg.n_points,
            &cfg.wavelet,
            cfg.wavelet_j,
            cfg.n_gnn_layer,
            true,
            MTWAVEMAMBA_ID,
        )?;
        let mut params = NamedTensors::new();
        if cfg.use_revin {
            let ch = cfg.eff_in_channels();
            params.insert(
                "revin_layer.affine_weight".into(),
                spec.gen_tensor(seed, "revin_layer.affine_weight", &[ch], MTWAVEMAMBA_ID)?,
            );
            params.insert(
                "revin_layer.affine_bias".into(),
                spec.gen_tensor(seed, "revin_layer.affine_bias", &[ch], MTWAVEMAMBA_ID)?,
            );
        }
        init_graph_params_ms(
            spec,
            seed,
            cfg.n_points,
            cfg.node_dim,
            &mut params,
            MTWAVEMAMBA_ID,
        )?;
        init_gp_params_ms(spec, seed, &gp_cfgs, &mut params, MTWAVEMAMBA_ID)?;
        init_wave_mamba_block_params(
            spec,
            seed,
            "mamba_block",
            cfg.n_points,
            &cfg.mamba_cfg(),
            &mut params,
            MTWAVEMAMBA_ID,
        )?;
        params.insert(
            "output_proj.weight".into(),
            spec.gen_tensor(
                seed,
                "output_proj.weight",
                &[cfg.c_out, cfg.n_points],
                MTWAVEMAMBA_ID,
            )?,
        );
        params.insert(
            "output_proj.bias".into(),
            spec.gen_tensor(seed, "output_proj.bias", &[cfg.c_out], MTWAVEMAMBA_ID)?,
        );
        Self::from_state(cfg, &params, None)
    }

    pub fn from_state(
        cfg: MTWaveMambaConfig,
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
            MTWAVEMAMBA_ID,
        )?;
        let m_cfg = cfg.mamba_cfg();
        let mut expected = BTreeSet::new();
        if cfg.use_revin {
            expected.insert("revin_layer.affine_weight".into());
            expected.insert("revin_layer.affine_bias".into());
        }
        add_graph_param_keys(&mut expected);
        for (i, gc) in gp_cfgs.iter().enumerate() {
            for (k, _) in gp_param_specs(i, gc) {
                expected.insert(k);
            }
        }
        add_wave_mamba_block_keys("mamba_block", &m_cfg, &mut expected);
        expected.insert("output_proj.weight".into());
        expected.insert("output_proj.bias".into());
        check_exact_keys(params, &expected, MTWAVEMAMBA_ID, "参数")?;
        if let Some(buf) = buffers {
            let mut exp_buf = BTreeSet::new();
            dwt_buffer_keys(&mut exp_buf);
            check_exact_keys(buf, &exp_buf, MTWAVEMAMBA_ID, "缓冲")?;
        }
        let revin = if cfg.use_revin {
            let ch = cfg.eff_in_channels();
            Some(RevIN {
                num_features: ch,
                eps: 1e-5,
                subtract_last: false,
                affine_weight: Some(require_f32(
                    params,
                    "revin_layer.affine_weight",
                    &[ch],
                    MTWAVEMAMBA_ID,
                )?),
                affine_bias: Some(require_f32(
                    params,
                    "revin_layer.affine_bias",
                    &[ch],
                    MTWAVEMAMBA_ID,
                )?),
            })
        } else {
            None
        };
        let (dwt, idwt) = load_dwt_idwt_pair(&cfg.wavelet, cfg.wavelet_j, buffers, MTWAVEMAMBA_ID)?;
        let graph_constructor = load_graph_constructor(
            params,
            cfg.n_points,
            cfg.node_dim,
            cfg.subgraph_size,
            MTWAVEMAMBA_ID,
        )?;
        let mut nets = Vec::with_capacity(gp_cfgs.len());
        for (i, gc) in gp_cfgs.into_iter().enumerate() {
            nets.push(load_gp_module(i, gc, params, MTWAVEMAMBA_ID)?);
        }
        let mamba_block =
            load_wave_mamba_block("mamba_block", cfg.n_points, &m_cfg, params, MTWAVEMAMBA_ID)?;
        Ok(Self {
            revin,
            dwt,
            idwt,
            graph_constructor,
            nets,
            mamba_block,
            output_proj_w: require_f32(
                params,
                "output_proj.weight",
                &[cfg.c_out, cfg.n_points],
                MTWAVEMAMBA_ID,
            )?,
            output_proj_b: require_f32(params, "output_proj.bias", &[cfg.c_out], MTWAVEMAMBA_ID)?,
            config: cfg,
        })
    }

    pub fn forward(
        &self,
        x_enc: &Tensor,
    ) -> Result<(Tensor, Tensor, Vec<Vec<usize>>), MultiscaleMambaError> {
        let (_b, seq_len, width) = x_enc
            .dims3()
            .map_err(|e| tensor_err(MTWAVEMAMBA_ID, "x_enc", e))?;
        if seq_len != self.config.seq_len || width != self.config.n_points {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidInput,
                "x_enc",
                MTWAVEMAMBA_ID,
                "输入形状与配置不符",
            ));
        }
        let (x_in, stats) = match &self.revin {
            Some(rv) => {
                let (xn, st) = rv
                    .norm(x_enc)
                    .map_err(|e| tensor_err(MTWAVEMAMBA_ID, "revin", e))?;
                (xn, Some(st))
            }
            None => (x_enc.clone(), None),
        };
        let (pred_out, shapes) = gp_wavelet_forward(
            &x_in,
            &self.dwt,
            &self.idwt,
            &self.graph_constructor,
            &self.nets,
            self.config.pred_len,
            MTWAVEMAMBA_ID,
        )?;
        let pred_out = self
            .mamba_block
            .forward(&pred_out)
            .map_err(|e| tensor_err(MTWAVEMAMBA_ID, "mamba_block", e))?;
        let main_part = match (&self.revin, &stats) {
            (Some(rv), Some(st)) => rv
                .denorm(&pred_out, st)
                .map_err(|e| tensor_err(MTWAVEMAMBA_ID, "revin_denorm", e))?,
            _ => pred_out.clone(),
        };
        let extra_out = linear_nd_f32(&pred_out, &self.output_proj_w, Some(&self.output_proj_b))
            .map_err(|e| tensor_err(MTWAVEMAMBA_ID, "output_proj", e))?;
        Ok((main_part, extra_out, shapes))
    }
}

impl MultiscaleMambaModel for MTWaveMamba {
    fn id(&self) -> &'static str {
        MTWAVEMAMBA_ID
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
        insert_graph_params(&self.graph_constructor, &mut out);
        for (i, net) in self.nets.iter().enumerate() {
            insert_gp_params(i, net, &mut out);
        }
        insert_wave_mamba_block_params("mamba_block", &self.mamba_block, &mut out);
        out.insert("output_proj.weight".into(), self.output_proj_w.clone());
        out.insert("output_proj.bias".into(), self.output_proj_b.clone());
        out
    }
    fn f32_buffers(&self) -> Result<NamedTensors, MultiscaleMambaError> {
        let mut out = NamedTensors::new();
        insert_dwt_buffers(&self.dwt, &self.idwt, &mut out, MTWAVEMAMBA_ID)?;
        Ok(out)
    }
    fn config_json(&self) -> Result<Value, MultiscaleMambaError> {
        serde_json::to_value(&self.config).map_err(|_| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                MTWAVEMAMBA_ID,
                "配置序列化失败",
            )
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MTWaveMambaMoeConfig {
    pub seq_len: usize,
    pub pred_len: usize,
    pub n_points: usize,
    pub dropout: f64,
    #[serde(default = "default_c_out_one")]
    pub c_out: usize,
    #[serde(default)]
    pub in_channels: Option<usize>,
    #[serde(default = "default_true")]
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
    #[serde(default = "default_num_experts")]
    pub num_experts: usize,
    #[serde(default = "default_gating_top_n")]
    pub gating_top_n: usize,
}

impl MTWaveMambaMoeConfig {
    pub fn eff_in_channels(&self) -> usize {
        self.in_channels.unwrap_or(self.n_points)
    }

    pub fn validate(&self) -> Result<(), MultiscaleMambaError> {
        check_dropout_zero(self.dropout, MTWAVEMAMBA_MOE_ID)?;
        if self.seq_len == 0
            || self.pred_len == 0
            || self.n_points == 0
            || self.c_out == 0
            || self.eff_in_channels() == 0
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
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                MTWAVEMAMBA_MOE_ID,
                "MTWaveMambaMOE 维度与层数参数须为正",
            ));
        }
        if self.gating_top_n < 2 || self.gating_top_n > self.num_experts {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "gating_top_n",
                MTWAVEMAMBA_MOE_ID,
                "gating_top_n 须满足 2 <= gating_top_n <= num_experts",
            ));
        }
        if self.subgraph_size > self.n_points || self.eff_in_channels() != self.n_points {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                MTWAVEMAMBA_MOE_ID,
                "MTWaveMambaMOE 子图大小或输入通道非法",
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
pub struct MTWaveMambaMoe {
    pub config: MTWaveMambaMoeConfig,
    pub revin: Option<RevIN>,
    pub dwt: Dwt1dForward,
    pub idwt: Dwt1dInverse,
    pub graph_constructor: GraphConstructor,
    pub nets: Vec<GpModule>,
    pub mamba_block: WaveMambaBlock,
    pub moe_block: SparseMoEBlock,
    pub projection_w: Tensor,
    pub projection_b: Tensor,
}

impl MTWaveMambaMoe {
    pub fn init(
        cfg: MTWaveMambaMoeConfig,
        spec: &InitSpec,
        seed: u64,
    ) -> Result<Self, MultiscaleMambaError> {
        cfg.validate()?;
        spec.validate(MTWAVEMAMBA_MOE_ID)?;
        let (gp_cfgs, _) = gp_configs_for_wavelet(
            cfg.seq_len,
            cfg.pred_len,
            cfg.n_points,
            &cfg.wavelet,
            cfg.wavelet_j,
            cfg.n_gnn_layer,
            true,
            MTWAVEMAMBA_MOE_ID,
        )?;
        let mut params = NamedTensors::new();
        if cfg.use_revin {
            let ch = cfg.eff_in_channels();
            params.insert(
                "revin_layer.affine_weight".into(),
                spec.gen_tensor(seed, "revin_layer.affine_weight", &[ch], MTWAVEMAMBA_MOE_ID)?,
            );
            params.insert(
                "revin_layer.affine_bias".into(),
                spec.gen_tensor(seed, "revin_layer.affine_bias", &[ch], MTWAVEMAMBA_MOE_ID)?,
            );
        }
        init_graph_params_ms(
            spec,
            seed,
            cfg.n_points,
            cfg.node_dim,
            &mut params,
            MTWAVEMAMBA_MOE_ID,
        )?;
        init_gp_params_ms(spec, seed, &gp_cfgs, &mut params, MTWAVEMAMBA_MOE_ID)?;
        init_wave_mamba_block_params(
            spec,
            seed,
            "mamba_block",
            cfg.n_points,
            &cfg.mamba_cfg(),
            &mut params,
            MTWAVEMAMBA_MOE_ID,
        )?;
        init_moe_block_params_ms(
            spec,
            seed,
            cfg.n_points,
            cfg.num_experts,
            &mut params,
            MTWAVEMAMBA_MOE_ID,
        )?;
        params.insert(
            "projection.weight".into(),
            spec.gen_tensor(
                seed,
                "projection.weight",
                &[cfg.c_out, cfg.n_points],
                MTWAVEMAMBA_MOE_ID,
            )?,
        );
        params.insert(
            "projection.bias".into(),
            spec.gen_tensor(seed, "projection.bias", &[cfg.c_out], MTWAVEMAMBA_MOE_ID)?,
        );
        Self::from_state(cfg, &params, None)
    }

    pub fn from_state(
        cfg: MTWaveMambaMoeConfig,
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
            MTWAVEMAMBA_MOE_ID,
        )?;
        let m_cfg = cfg.mamba_cfg();
        let mut expected = BTreeSet::new();
        if cfg.use_revin {
            expected.insert("revin_layer.affine_weight".into());
            expected.insert("revin_layer.affine_bias".into());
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
        check_exact_keys(params, &expected, MTWAVEMAMBA_MOE_ID, "参数")?;
        if let Some(buf) = buffers {
            let mut exp_buf = BTreeSet::new();
            dwt_buffer_keys(&mut exp_buf);
            moe_threshold_buffer_keys(&mut exp_buf);
            check_exact_keys(buf, &exp_buf, MTWAVEMAMBA_MOE_ID, "缓冲")?;
        }
        let revin = if cfg.use_revin {
            let ch = cfg.eff_in_channels();
            Some(RevIN {
                num_features: ch,
                eps: 1e-5,
                subtract_last: false,
                affine_weight: Some(require_f32(
                    params,
                    "revin_layer.affine_weight",
                    &[ch],
                    MTWAVEMAMBA_MOE_ID,
                )?),
                affine_bias: Some(require_f32(
                    params,
                    "revin_layer.affine_bias",
                    &[ch],
                    MTWAVEMAMBA_MOE_ID,
                )?),
            })
        } else {
            None
        };
        let (dwt, idwt) =
            load_dwt_idwt_pair(&cfg.wavelet, cfg.wavelet_j, buffers, MTWAVEMAMBA_MOE_ID)?;
        let graph_constructor = load_graph_constructor(
            params,
            cfg.n_points,
            cfg.node_dim,
            cfg.subgraph_size,
            MTWAVEMAMBA_MOE_ID,
        )?;
        let mut nets = Vec::with_capacity(gp_cfgs.len());
        for (i, gc) in gp_cfgs.into_iter().enumerate() {
            nets.push(load_gp_module(i, gc, params, MTWAVEMAMBA_MOE_ID)?);
        }
        let mamba_block = load_wave_mamba_block(
            "mamba_block",
            cfg.n_points,
            &m_cfg,
            params,
            MTWAVEMAMBA_MOE_ID,
        )?;
        let moe_block = build_moe_block_from_state(
            cfg.n_points,
            cfg.num_experts,
            cfg.gating_top_n,
            params,
            buffers,
            MTWAVEMAMBA_MOE_ID,
        )?;
        Ok(Self {
            revin,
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
                MTWAVEMAMBA_MOE_ID,
            )?,
            projection_b: require_f32(params, "projection.bias", &[cfg.c_out], MTWAVEMAMBA_MOE_ID)?,
            config: cfg,
        })
    }

    /// 对齐上游 `MTWaveMambaMOE.py:398-416`：`main_part` 绕过 `mamba_block`，仅 `extra_out` 经 `mamba_block -> moe_block -> projection`。
    pub fn forward(
        &self,
        x_enc: &Tensor,
        training: bool,
        routing_probs: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor, MoeOutput, Tensor, Vec<Vec<usize>>), MultiscaleMambaError> {
        let (_b, seq_len, width) = x_enc
            .dims3()
            .map_err(|e| tensor_err(MTWAVEMAMBA_MOE_ID, "x_enc", e))?;
        if seq_len != self.config.seq_len || width != self.config.n_points {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidInput,
                "x_enc",
                MTWAVEMAMBA_MOE_ID,
                "输入形状与配置不符",
            ));
        }
        let (x_in, stats) = match &self.revin {
            Some(rv) => {
                let (xn, st) = rv
                    .norm(x_enc)
                    .map_err(|e| tensor_err(MTWAVEMAMBA_MOE_ID, "revin", e))?;
                (xn, Some(st))
            }
            None => (x_enc.clone(), None),
        };
        let (pred_out, shapes) = gp_wavelet_forward(
            &x_in,
            &self.dwt,
            &self.idwt,
            &self.graph_constructor,
            &self.nets,
            self.config.pred_len,
            MTWAVEMAMBA_MOE_ID,
        )?;
        let main_part = match (&self.revin, &stats) {
            (Some(rv), Some(st)) => rv
                .denorm(&pred_out, st)
                .map_err(|e| tensor_err(MTWAVEMAMBA_MOE_ID, "revin_denorm", e))?,
            _ => pred_out.clone(),
        };
        let moe_feat = self
            .mamba_block
            .forward(&pred_out)
            .map_err(|e| tensor_err(MTWAVEMAMBA_MOE_ID, "mamba_block", e))?;
        let moe_out = self
            .moe_block
            .forward(&moe_feat, training, routing_probs)
            .map_err(|e| tensor_err(MTWAVEMAMBA_MOE_ID, "moe_block", e))?;
        let extra_out = linear_nd_f32(
            &moe_out.outputs,
            &self.projection_w,
            Some(&self.projection_b),
        )
        .map_err(|e| tensor_err(MTWAVEMAMBA_MOE_ID, "projection", e))?;
        Ok((main_part, extra_out, moe_out, moe_feat, shapes))
    }
}

impl MultiscaleMambaModel for MTWaveMambaMoe {
    fn id(&self) -> &'static str {
        MTWAVEMAMBA_MOE_ID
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
        insert_graph_params(&self.graph_constructor, &mut out);
        for (i, net) in self.nets.iter().enumerate() {
            insert_gp_params(i, net, &mut out);
        }
        insert_wave_mamba_block_params("mamba_block", &self.mamba_block, &mut out);
        insert_moe_block_params(&self.moe_block, &mut out);
        out.insert("projection.weight".into(), self.projection_w.clone());
        out.insert("projection.bias".into(), self.projection_b.clone());
        out
    }
    fn f32_buffers(&self) -> Result<NamedTensors, MultiscaleMambaError> {
        let mut out = NamedTensors::new();
        insert_dwt_buffers(&self.dwt, &self.idwt, &mut out, MTWAVEMAMBA_MOE_ID)?;
        insert_moe_threshold_buffers(&self.moe_block, &mut out, MTWAVEMAMBA_MOE_ID)?;
        Ok(out)
    }
    fn config_json(&self) -> Result<Value, MultiscaleMambaError> {
        serde_json::to_value(&self.config).map_err(|_| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                MTWAVEMAMBA_MOE_ID,
                "配置序列化失败",
            )
        })
    }
}
