//! `time_series:forecasting:QCMTWaveSME` 实现（#24，方案 A，支持 `ssm` / `torch` 双后端与消融/质量门控）。

use std::collections::BTreeSet;

use candle_core::{DType, Device, Tensor};
use its_nn::frequency::wavelet::{Dwt1dForward, Dwt1dInverse};
use its_nn::mamba::{LayerNorm, MambaBlock, MambaBlockConfig};
use its_nn::multiscale_mamba::{
    LowFreqGraphModulator, MambaExpert, SrSme, SrSmeAux, SubbandGraphProp,
};
use its_nn::revin::RevIN;
use its_nn::tensor_ops::linear_nd_f32;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    InitSpec, MultiscaleMambaError, MultiscaleMambaErrorKind, MultiscaleMambaModel, NamedTensors,
    QC_MTWAVE_SME_ID, check_dropout_zero, check_exact_keys, dwt_buffer_keys, insert_dwt_buffers,
    load_dwt_idwt_pair, require_f32, tensor_err,
};

fn default_seq_len() -> usize {
    120
}
fn default_pred_len() -> usize {
    60
}
fn default_label_len() -> usize {
    60
}
fn default_d_lf() -> usize {
    3
}
fn default_dropout() -> f64 {
    0.0
}
fn default_true() -> bool {
    true
}
fn default_wavelet() -> String {
    "db4".into()
}
fn default_wavelet_levels() -> usize {
    2
}
fn default_graph_rank() -> usize {
    8
}
fn default_graph_adj_mode() -> String {
    "dynamic_lf".into()
}
fn default_main_output_mode() -> String {
    "direct".into()
}
fn default_one_f64() -> f64 {
    1.0
}
fn default_head_init() -> String {
    "default".into()
}
fn default_d_model() -> usize {
    64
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
fn default_n_experts() -> usize {
    4
}
fn default_top_k() -> usize {
    2
}
fn default_backend() -> String {
    "ssm".into()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QcMtWaveSmeConfig {
    #[serde(default = "default_seq_len")]
    pub seq_len: usize,
    #[serde(default = "default_pred_len")]
    pub pred_len: usize,
    #[serde(default = "default_label_len")]
    pub label_len: usize,
    #[serde(default)]
    pub enc_in: Option<usize>,
    #[serde(default)]
    pub c_out: Option<usize>,
    #[serde(default)]
    pub n_points: Option<usize>,
    #[serde(default = "default_d_lf")]
    pub d_lf: usize,
    #[serde(default = "default_dropout")]
    pub dropout: f64,
    #[serde(default = "default_true")]
    pub use_revin: bool,
    #[serde(default = "default_true")]
    pub use_dwt: bool,
    #[serde(default)]
    pub use_graph_propagation: Option<bool>,
    #[serde(default = "default_graph_adj_mode")]
    pub graph_adjacency_mode: String,
    #[serde(default = "default_true")]
    pub use_srsme: bool,
    #[serde(default = "default_true")]
    pub quality_task_enabled: bool,
    #[serde(default)]
    pub world_model_stage: String,
    #[serde(default = "default_main_output_mode")]
    pub main_output_mode: String,
    #[serde(default = "default_one_f64")]
    pub main_residual_scale: f64,
    #[serde(default = "default_head_init")]
    pub residual_head_init: String,
    #[serde(default = "default_wavelet")]
    pub wavelet: String,
    #[serde(default = "default_wavelet_levels")]
    pub wavelet_levels: usize,
    #[serde(default = "default_graph_rank")]
    pub graph_rank: usize,
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    #[serde(default = "default_d_state")]
    pub d_state: usize,
    #[serde(default = "default_d_conv")]
    pub d_conv: usize,
    #[serde(default = "default_expand")]
    pub expand: usize,
    #[serde(default = "default_n_experts")]
    pub n_experts: usize,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_backend")]
    pub mamba_backend: String,
}

impl QcMtWaveSmeConfig {
    pub fn n_vars(&self) -> usize {
        self.enc_in.or(self.c_out).or(self.n_points).unwrap_or(33)
    }

    pub fn out_len(&self) -> usize {
        self.label_len + self.pred_len
    }

    pub fn eff_use_graph(&self) -> bool {
        self.use_graph_propagation.unwrap_or(self.use_dwt)
    }

    pub fn is_process_pretrain(&self) -> bool {
        self.world_model_stage
            .trim()
            .eq_ignore_ascii_case("process_pretrain")
    }

    pub fn is_torch_backend(&self) -> bool {
        self.mamba_backend == "torch"
    }

    pub fn mamba_cfg(&self) -> MambaBlockConfig {
        let dt_rank = if self.is_torch_backend() {
            (self.d_model / 16).max(1)
        } else {
            self.d_model.div_ceil(16)
        };
        MambaBlockConfig {
            d_model: self.d_model,
            d_state: self.d_state,
            d_conv: self.d_conv,
            expand: self.expand,
            dt_rank,
            conv_bias: true,
            bias: false,
        }
    }

    pub fn validate(&self) -> Result<(), MultiscaleMambaError> {
        check_dropout_zero(self.dropout, QC_MTWAVE_SME_ID)?;
        if self.seq_len == 0
            || self.pred_len == 0
            || self.n_vars() == 0
            || self.d_lf == 0
            || self.d_model == 0
            || self.d_state == 0
            || self.d_conv == 0
            || self.expand == 0
            || self.n_experts == 0
            || self.top_k == 0
            || self.graph_rank == 0
        {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                QC_MTWAVE_SME_ID,
                "QCMTWaveSME 维度参数须为正",
            ));
        }
        if self.use_dwt && self.wavelet_levels == 0 {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "wavelet_levels",
                QC_MTWAVE_SME_ID,
                "启用 DWT 时 wavelet_levels 须为正",
            ));
        }
        if self.mamba_backend != "ssm" && self.mamba_backend != "torch" {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "mamba_backend",
                QC_MTWAVE_SME_ID,
                "mamba_backend 仅支持 ssm 或 torch",
            ));
        }
        if self.graph_adjacency_mode != "dynamic_lf"
            && self.graph_adjacency_mode != "static_identity"
        {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "graph_adjacency_mode",
                QC_MTWAVE_SME_ID,
                "graph_adjacency_mode 仅支持 dynamic_lf 或 static_identity",
            ));
        }
        if !self.eff_use_graph() && self.graph_adjacency_mode != "dynamic_lf" {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "graph_adjacency_mode",
                QC_MTWAVE_SME_ID,
                "禁用图传播时 graph_adjacency_mode 无意义",
            ));
        }
        if self.main_output_mode != "direct" && self.main_output_mode != "residual" {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "main_output_mode",
                QC_MTWAVE_SME_ID,
                "main_output_mode 仅支持 direct 或 residual",
            ));
        }
        if !self.main_residual_scale.is_finite() || self.main_residual_scale < 0.0 {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "main_residual_scale",
                QC_MTWAVE_SME_ID,
                "main_residual_scale 须为非负有限值",
            ));
        }
        if self.residual_head_init != "default" && self.residual_head_init != "zero" {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "residual_head_init",
                QC_MTWAVE_SME_ID,
                "residual_head_init 仅支持 default 或 zero",
            ));
        }
        if self.is_process_pretrain() && !self.quality_task_enabled {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "quality_task_enabled",
                QC_MTWAVE_SME_ID,
                "process_pretrain 模式要求 quality_task_enabled=true",
            ));
        }
        let _out_len = self.label_len.checked_add(self.pred_len).ok_or_else(|| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "out_len",
                QC_MTWAVE_SME_ID,
                "label_len + pred_len 溢出",
            )
        })?;
        let _graph_out = self.n_vars().checked_mul(self.graph_rank).ok_or_else(|| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "graph_rank",
                QC_MTWAVE_SME_ID,
                "n_vars * graph_rank 溢出",
            )
        })?;
        let m_cfg = self.mamba_cfg();
        let _ = mamba_proj_dims(&m_cfg, QC_MTWAVE_SME_ID)?;
        Ok(())
    }
}

fn mamba_proj_dims(
    m_cfg: &MambaBlockConfig,
    prefix: &str,
) -> Result<(usize, usize, usize), MultiscaleMambaError> {
    let di = m_cfg
        .d_inner()
        .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, prefix, e))?;
    let di_2 = di.checked_mul(2).ok_or_else(|| {
        MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidConfig,
            prefix,
            QC_MTWAVE_SME_ID,
            "Mamba in_proj 维度溢出",
        )
    })?;
    let x_proj_out = m_cfg
        .d_state
        .checked_mul(2)
        .and_then(|v| m_cfg.dt_rank.checked_add(v))
        .ok_or_else(|| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                prefix,
                QC_MTWAVE_SME_ID,
                "Mamba x_proj 维度溢出",
            )
        })?;
    Ok((di, di_2, x_proj_out))
}

fn checked_graph_out(n_vars: usize, graph_rank: usize) -> Result<usize, MultiscaleMambaError> {
    n_vars.checked_mul(graph_rank).ok_or_else(|| {
        MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidConfig,
            "graph_rank",
            QC_MTWAVE_SME_ID,
            "n_vars * graph_rank 溢出",
        )
    })
}

pub struct QcMtWaveSmeOutput {
    pub main_output: Tensor,
    pub quality_pred: Option<Tensor>,
    pub srsme_aux: Option<SrSmeAux>,
    pub adj_matrix: Option<Tensor>,
}

fn expert_core_keys(prefix: &str, is_torch: bool, expected: &mut BTreeSet<String>) {
    expected.insert(format!("{prefix}.in_proj.weight"));
    expected.insert(format!("{prefix}.conv1d.weight"));
    expected.insert(format!("{prefix}.conv1d.bias"));
    expected.insert(format!("{prefix}.x_proj.weight"));
    expected.insert(format!("{prefix}.dt_proj.weight"));
    expected.insert(format!("{prefix}.dt_proj.bias"));
    if is_torch {
        expected.insert(format!("{prefix}.a_log"));
        expected.insert(format!("{prefix}.d_skip"));
    } else {
        expected.insert(format!("{prefix}.A_log"));
        expected.insert(format!("{prefix}.D"));
    }
    expected.insert(format!("{prefix}.out_proj.weight"));
}

fn init_expert_core(
    spec: &InitSpec,
    seed: u64,
    prefix: &str,
    m_cfg: &MambaBlockConfig,
    is_torch: bool,
    out: &mut NamedTensors,
) -> Result<(), MultiscaleMambaError> {
    let (di, di_2, x_proj_out) = mamba_proj_dims(m_cfg, prefix)?;
    let mut put = |suffix: &str, shape: &[usize]| -> Result<(), MultiscaleMambaError> {
        let k = format!("{prefix}.{suffix}");
        out.insert(
            k.clone(),
            spec.gen_tensor(seed, &k, shape, QC_MTWAVE_SME_ID)?,
        );
        Ok(())
    };
    put("in_proj.weight", &[di_2, m_cfg.d_model])?;
    put("conv1d.weight", &[di, 1, m_cfg.d_conv])?;
    put("conv1d.bias", &[di])?;
    put("x_proj.weight", &[x_proj_out, di])?;
    put("dt_proj.weight", &[di, m_cfg.dt_rank])?;
    put("dt_proj.bias", &[di])?;
    if is_torch {
        put("a_log", &[di, m_cfg.d_state])?;
        put("d_skip", &[di])?;
    } else {
        put("A_log", &[di, m_cfg.d_state])?;
        put("D", &[di])?;
    }
    put("out_proj.weight", &[m_cfg.d_model, di])?;
    Ok(())
}

fn load_expert_core(
    prefix: &str,
    m_cfg: &MambaBlockConfig,
    is_torch: bool,
    params: &NamedTensors,
) -> Result<MambaBlock, MultiscaleMambaError> {
    let (di, di_2, x_proj_out) = mamba_proj_dims(m_cfg, prefix)?;
    let (a_key, d_key) = if is_torch {
        (format!("{prefix}.a_log"), format!("{prefix}.d_skip"))
    } else {
        (format!("{prefix}.A_log"), format!("{prefix}.D"))
    };
    Ok(MambaBlock {
        cfg: m_cfg.clone(),
        in_proj_weight: require_f32(
            params,
            &format!("{prefix}.in_proj.weight"),
            &[di_2, m_cfg.d_model],
            QC_MTWAVE_SME_ID,
        )?,
        in_proj_bias: None,
        conv1d_weight: require_f32(
            params,
            &format!("{prefix}.conv1d.weight"),
            &[di, 1, m_cfg.d_conv],
            QC_MTWAVE_SME_ID,
        )?,
        conv1d_bias: Some(require_f32(
            params,
            &format!("{prefix}.conv1d.bias"),
            &[di],
            QC_MTWAVE_SME_ID,
        )?),
        x_proj_weight: require_f32(
            params,
            &format!("{prefix}.x_proj.weight"),
            &[x_proj_out, di],
            QC_MTWAVE_SME_ID,
        )?,
        dt_proj_weight: require_f32(
            params,
            &format!("{prefix}.dt_proj.weight"),
            &[di, m_cfg.dt_rank],
            QC_MTWAVE_SME_ID,
        )?,
        dt_proj_bias: require_f32(
            params,
            &format!("{prefix}.dt_proj.bias"),
            &[di],
            QC_MTWAVE_SME_ID,
        )?,
        a_log: require_f32(params, &a_key, &[di, m_cfg.d_state], QC_MTWAVE_SME_ID)?,
        d_skip: require_f32(params, &d_key, &[di], QC_MTWAVE_SME_ID)?,
        out_proj_weight: require_f32(
            params,
            &format!("{prefix}.out_proj.weight"),
            &[m_cfg.d_model, di],
            QC_MTWAVE_SME_ID,
        )?,
        out_proj_bias: None,
    })
}

fn insert_expert_core(prefix: &str, core: &MambaBlock, is_torch: bool, out: &mut NamedTensors) {
    out.insert(
        format!("{prefix}.in_proj.weight"),
        core.in_proj_weight.clone(),
    );
    out.insert(
        format!("{prefix}.conv1d.weight"),
        core.conv1d_weight.clone(),
    );
    if let Some(b) = &core.conv1d_bias {
        out.insert(format!("{prefix}.conv1d.bias"), b.clone());
    }
    out.insert(
        format!("{prefix}.x_proj.weight"),
        core.x_proj_weight.clone(),
    );
    out.insert(
        format!("{prefix}.dt_proj.weight"),
        core.dt_proj_weight.clone(),
    );
    out.insert(format!("{prefix}.dt_proj.bias"), core.dt_proj_bias.clone());
    if is_torch {
        out.insert(format!("{prefix}.a_log"), core.a_log.clone());
        out.insert(format!("{prefix}.d_skip"), core.d_skip.clone());
    } else {
        out.insert(format!("{prefix}.A_log"), core.a_log.clone());
        out.insert(format!("{prefix}.D"), core.d_skip.clone());
    }
    out.insert(
        format!("{prefix}.out_proj.weight"),
        core.out_proj_weight.clone(),
    );
}

#[derive(Clone, Debug)]
pub struct QcMtWaveSme {
    pub config: QcMtWaveSmeConfig,
    pub revin: Option<RevIN>,
    pub time_proj_w: Tensor,
    pub time_proj_b: Tensor,
    pub dwt: Option<(Dwt1dForward, Dwt1dInverse)>,
    pub graph_modulator: Option<LowFreqGraphModulator>,
    pub subband_prop: Option<SubbandGraphProp>,
    pub srsme: Option<SrSme>,
    pub quality_head: Option<(Tensor, Tensor)>,
}

impl QcMtWaveSme {
    pub fn init(
        cfg: QcMtWaveSmeConfig,
        spec: &InitSpec,
        seed: u64,
    ) -> Result<Self, MultiscaleMambaError> {
        cfg.validate()?;
        spec.validate(QC_MTWAVE_SME_ID)?;
        let n_vars = cfg.n_vars();
        let out_len = cfg.out_len();
        let m_cfg = cfg.mamba_cfg();
        let is_torch = cfg.is_torch_backend();
        let mut params = NamedTensors::new();
        if cfg.use_revin {
            params.insert(
                "revin_layer.affine_weight".into(),
                spec.gen_tensor(
                    seed,
                    "revin_layer.affine_weight",
                    &[n_vars],
                    QC_MTWAVE_SME_ID,
                )?,
            );
            params.insert(
                "revin_layer.affine_bias".into(),
                spec.gen_tensor(seed, "revin_layer.affine_bias", &[n_vars], QC_MTWAVE_SME_ID)?,
            );
        }
        params.insert(
            "time_proj.weight".into(),
            spec.gen_tensor(
                seed,
                "time_proj.weight",
                &[out_len, cfg.seq_len],
                QC_MTWAVE_SME_ID,
            )?,
        );
        params.insert(
            "time_proj.bias".into(),
            spec.gen_tensor(seed, "time_proj.bias", &[out_len], QC_MTWAVE_SME_ID)?,
        );
        if cfg.eff_use_graph() {
            if cfg.graph_adjacency_mode == "dynamic_lf" {
                let hidden = 64usize;
                params.insert(
                    "graph_modulator.mlp_mod.0.weight".into(),
                    spec.gen_tensor(
                        seed,
                        "graph_modulator.mlp_mod.0.weight",
                        &[hidden, cfg.d_lf],
                        QC_MTWAVE_SME_ID,
                    )?,
                );
                params.insert(
                    "graph_modulator.mlp_mod.0.bias".into(),
                    spec.gen_tensor(
                        seed,
                        "graph_modulator.mlp_mod.0.bias",
                        &[hidden],
                        QC_MTWAVE_SME_ID,
                    )?,
                );
                let graph_out = checked_graph_out(n_vars, cfg.graph_rank)?;
                params.insert(
                    "graph_modulator.proj_p.weight".into(),
                    spec.gen_tensor(
                        seed,
                        "graph_modulator.proj_p.weight",
                        &[graph_out, hidden],
                        QC_MTWAVE_SME_ID,
                    )?,
                );
                params.insert(
                    "graph_modulator.proj_p.bias".into(),
                    spec.gen_tensor(
                        seed,
                        "graph_modulator.proj_p.bias",
                        &[graph_out],
                        QC_MTWAVE_SME_ID,
                    )?,
                );
                params.insert(
                    "graph_modulator.proj_q.weight".into(),
                    spec.gen_tensor(
                        seed,
                        "graph_modulator.proj_q.weight",
                        &[graph_out, hidden],
                        QC_MTWAVE_SME_ID,
                    )?,
                );
                params.insert(
                    "graph_modulator.proj_q.bias".into(),
                    spec.gen_tensor(
                        seed,
                        "graph_modulator.proj_q.bias",
                        &[graph_out],
                        QC_MTWAVE_SME_ID,
                    )?,
                );
            }
            params.insert(
                "subband_prop.node_mix.weight".into(),
                spec.gen_tensor(
                    seed,
                    "subband_prop.node_mix.weight",
                    &[n_vars, n_vars],
                    QC_MTWAVE_SME_ID,
                )?,
            );
            params.insert(
                "subband_prop.node_mix.bias".into(),
                spec.gen_tensor(
                    seed,
                    "subband_prop.node_mix.bias",
                    &[n_vars],
                    QC_MTWAVE_SME_ID,
                )?,
            );
        }
        if cfg.quality_task_enabled {
            if cfg.use_srsme {
                params.insert(
                    "srsme.gate.weight".into(),
                    spec.gen_tensor(
                        seed,
                        "srsme.gate.weight",
                        &[cfg.n_experts, n_vars],
                        QC_MTWAVE_SME_ID,
                    )?,
                );
                params.insert(
                    "srsme.gate.bias".into(),
                    spec.gen_tensor(seed, "srsme.gate.bias", &[cfg.n_experts], QC_MTWAVE_SME_ID)?,
                );
                for ei in 0..cfg.n_experts {
                    let ep = format!("srsme.experts.{ei}");
                    params.insert(
                        format!("{ep}.norm.weight"),
                        spec.gen_tensor(
                            seed,
                            &format!("{ep}.norm.weight"),
                            &[n_vars],
                            QC_MTWAVE_SME_ID,
                        )?,
                    );
                    params.insert(
                        format!("{ep}.norm.bias"),
                        spec.gen_tensor(
                            seed,
                            &format!("{ep}.norm.bias"),
                            &[n_vars],
                            QC_MTWAVE_SME_ID,
                        )?,
                    );
                    params.insert(
                        format!("{ep}.in_proj.weight"),
                        spec.gen_tensor(
                            seed,
                            &format!("{ep}.in_proj.weight"),
                            &[cfg.d_model, n_vars],
                            QC_MTWAVE_SME_ID,
                        )?,
                    );
                    params.insert(
                        format!("{ep}.in_proj.bias"),
                        spec.gen_tensor(
                            seed,
                            &format!("{ep}.in_proj.bias"),
                            &[cfg.d_model],
                            QC_MTWAVE_SME_ID,
                        )?,
                    );
                    init_expert_core(
                        spec,
                        seed,
                        &format!("{ep}.core"),
                        &m_cfg,
                        is_torch,
                        &mut params,
                    )?;
                    params.insert(
                        format!("{ep}.out_proj.weight"),
                        spec.gen_tensor(
                            seed,
                            &format!("{ep}.out_proj.weight"),
                            &[n_vars, cfg.d_model],
                            QC_MTWAVE_SME_ID,
                        )?,
                    );
                    params.insert(
                        format!("{ep}.out_proj.bias"),
                        spec.gen_tensor(
                            seed,
                            &format!("{ep}.out_proj.bias"),
                            &[n_vars],
                            QC_MTWAVE_SME_ID,
                        )?,
                    );
                }
                params.insert(
                    "srsme.quality_head.weight".into(),
                    spec.gen_tensor(
                        seed,
                        "srsme.quality_head.weight",
                        &[1, n_vars],
                        QC_MTWAVE_SME_ID,
                    )?,
                );
                params.insert(
                    "srsme.quality_head.bias".into(),
                    spec.gen_tensor(seed, "srsme.quality_head.bias", &[1], QC_MTWAVE_SME_ID)?,
                );
            } else {
                params.insert(
                    "quality_head.weight".into(),
                    spec.gen_tensor(seed, "quality_head.weight", &[1, n_vars], QC_MTWAVE_SME_ID)?,
                );
                params.insert(
                    "quality_head.bias".into(),
                    spec.gen_tensor(seed, "quality_head.bias", &[1], QC_MTWAVE_SME_ID)?,
                );
            }
        }
        let mut model = Self::from_state(cfg, &params, None)?;
        if model.config.main_output_mode == "residual" && model.config.residual_head_init == "zero"
        {
            model.zero_init_residual()?;
        }
        Ok(model)
    }

    pub fn from_state(
        cfg: QcMtWaveSmeConfig,
        params: &NamedTensors,
        buffers: Option<&NamedTensors>,
    ) -> Result<Self, MultiscaleMambaError> {
        cfg.validate()?;
        let n_vars = cfg.n_vars();
        let out_len = cfg.out_len();
        let m_cfg = cfg.mamba_cfg();
        let is_torch = cfg.is_torch_backend();
        let mut expected = BTreeSet::new();
        if cfg.use_revin {
            expected.insert("revin_layer.affine_weight".into());
            expected.insert("revin_layer.affine_bias".into());
        }
        expected.insert("time_proj.weight".into());
        expected.insert("time_proj.bias".into());
        if cfg.eff_use_graph() {
            if cfg.graph_adjacency_mode == "dynamic_lf" {
                for k in [
                    "graph_modulator.mlp_mod.0.weight",
                    "graph_modulator.mlp_mod.0.bias",
                    "graph_modulator.proj_p.weight",
                    "graph_modulator.proj_p.bias",
                    "graph_modulator.proj_q.weight",
                    "graph_modulator.proj_q.bias",
                ] {
                    expected.insert(k.into());
                }
            }
            expected.insert("subband_prop.node_mix.weight".into());
            expected.insert("subband_prop.node_mix.bias".into());
        }
        if cfg.quality_task_enabled {
            if cfg.use_srsme {
                expected.insert("srsme.gate.weight".into());
                expected.insert("srsme.gate.bias".into());
                for ei in 0..cfg.n_experts {
                    let ep = format!("srsme.experts.{ei}");
                    expected.insert(format!("{ep}.norm.weight"));
                    expected.insert(format!("{ep}.norm.bias"));
                    expected.insert(format!("{ep}.in_proj.weight"));
                    expected.insert(format!("{ep}.in_proj.bias"));
                    expert_core_keys(&format!("{ep}.core"), is_torch, &mut expected);
                    expected.insert(format!("{ep}.out_proj.weight"));
                    expected.insert(format!("{ep}.out_proj.bias"));
                }
                expected.insert("srsme.quality_head.weight".into());
                expected.insert("srsme.quality_head.bias".into());
            } else {
                expected.insert("quality_head.weight".into());
                expected.insert("quality_head.bias".into());
            }
        }
        check_exact_keys(params, &expected, QC_MTWAVE_SME_ID, "参数")?;
        if let Some(buf) = buffers {
            let mut exp_buf = BTreeSet::new();
            if cfg.use_dwt {
                dwt_buffer_keys(&mut exp_buf);
            }
            check_exact_keys(buf, &exp_buf, QC_MTWAVE_SME_ID, "缓冲")?;
        }
        let revin = if cfg.use_revin {
            Some(RevIN {
                num_features: n_vars,
                eps: 1e-5,
                subtract_last: false,
                affine_weight: Some(require_f32(
                    params,
                    "revin_layer.affine_weight",
                    &[n_vars],
                    QC_MTWAVE_SME_ID,
                )?),
                affine_bias: Some(require_f32(
                    params,
                    "revin_layer.affine_bias",
                    &[n_vars],
                    QC_MTWAVE_SME_ID,
                )?),
            })
        } else {
            None
        };
        let dwt = if cfg.use_dwt {
            Some(load_dwt_idwt_pair(
                &cfg.wavelet,
                cfg.wavelet_levels,
                buffers,
                QC_MTWAVE_SME_ID,
            )?)
        } else {
            None
        };
        let (graph_modulator, subband_prop) = if cfg.eff_use_graph() {
            let hidden = 64usize;
            let gm = if cfg.graph_adjacency_mode == "dynamic_lf" {
                Some(LowFreqGraphModulator {
                    n_nodes: n_vars,
                    rank: cfg.graph_rank,
                    mlp_w: require_f32(
                        params,
                        "graph_modulator.mlp_mod.0.weight",
                        &[hidden, cfg.d_lf],
                        QC_MTWAVE_SME_ID,
                    )?,
                    mlp_b: require_f32(
                        params,
                        "graph_modulator.mlp_mod.0.bias",
                        &[hidden],
                        QC_MTWAVE_SME_ID,
                    )?,
                    proj_p_w: require_f32(
                        params,
                        "graph_modulator.proj_p.weight",
                        &[checked_graph_out(n_vars, cfg.graph_rank)?, hidden],
                        QC_MTWAVE_SME_ID,
                    )?,
                    proj_p_b: require_f32(
                        params,
                        "graph_modulator.proj_p.bias",
                        &[checked_graph_out(n_vars, cfg.graph_rank)?],
                        QC_MTWAVE_SME_ID,
                    )?,
                    proj_q_w: require_f32(
                        params,
                        "graph_modulator.proj_q.weight",
                        &[checked_graph_out(n_vars, cfg.graph_rank)?, hidden],
                        QC_MTWAVE_SME_ID,
                    )?,
                    proj_q_b: require_f32(
                        params,
                        "graph_modulator.proj_q.bias",
                        &[checked_graph_out(n_vars, cfg.graph_rank)?],
                        QC_MTWAVE_SME_ID,
                    )?,
                })
            } else {
                None
            };
            let sp = Some(SubbandGraphProp {
                n_nodes: n_vars,
                node_mix_w: require_f32(
                    params,
                    "subband_prop.node_mix.weight",
                    &[n_vars, n_vars],
                    QC_MTWAVE_SME_ID,
                )?,
                node_mix_b: require_f32(
                    params,
                    "subband_prop.node_mix.bias",
                    &[n_vars],
                    QC_MTWAVE_SME_ID,
                )?,
            });
            (gm, sp)
        } else {
            (None, None)
        };
        let (srsme, quality_head) = if cfg.quality_task_enabled {
            if cfg.use_srsme {
                let mut experts = Vec::with_capacity(cfg.n_experts);
                for ei in 0..cfg.n_experts {
                    let ep = format!("srsme.experts.{ei}");
                    experts.push(MambaExpert {
                        in_channels: n_vars,
                        norm: LayerNorm {
                            weight: require_f32(
                                params,
                                &format!("{ep}.norm.weight"),
                                &[n_vars],
                                QC_MTWAVE_SME_ID,
                            )?,
                            bias: require_f32(
                                params,
                                &format!("{ep}.norm.bias"),
                                &[n_vars],
                                QC_MTWAVE_SME_ID,
                            )?,
                            eps: 1e-5,
                        },
                        in_proj_w: require_f32(
                            params,
                            &format!("{ep}.in_proj.weight"),
                            &[cfg.d_model, n_vars],
                            QC_MTWAVE_SME_ID,
                        )?,
                        in_proj_b: require_f32(
                            params,
                            &format!("{ep}.in_proj.bias"),
                            &[cfg.d_model],
                            QC_MTWAVE_SME_ID,
                        )?,
                        core: load_expert_core(&format!("{ep}.core"), &m_cfg, is_torch, params)?,
                        out_proj_w: require_f32(
                            params,
                            &format!("{ep}.out_proj.weight"),
                            &[n_vars, cfg.d_model],
                            QC_MTWAVE_SME_ID,
                        )?,
                        out_proj_b: require_f32(
                            params,
                            &format!("{ep}.out_proj.bias"),
                            &[n_vars],
                            QC_MTWAVE_SME_ID,
                        )?,
                    });
                }
                (
                    Some(SrSme {
                        n_nodes: n_vars,
                        n_experts: cfg.n_experts,
                        top_k: cfg.top_k,
                        out_dim: 1,
                        gate_w: require_f32(
                            params,
                            "srsme.gate.weight",
                            &[cfg.n_experts, n_vars],
                            QC_MTWAVE_SME_ID,
                        )?,
                        gate_b: require_f32(
                            params,
                            "srsme.gate.bias",
                            &[cfg.n_experts],
                            QC_MTWAVE_SME_ID,
                        )?,
                        experts,
                        quality_head_w: require_f32(
                            params,
                            "srsme.quality_head.weight",
                            &[1, n_vars],
                            QC_MTWAVE_SME_ID,
                        )?,
                        quality_head_b: require_f32(
                            params,
                            "srsme.quality_head.bias",
                            &[1],
                            QC_MTWAVE_SME_ID,
                        )?,
                    }),
                    None,
                )
            } else {
                (
                    None,
                    Some((
                        require_f32(
                            params,
                            "quality_head.weight",
                            &[1, n_vars],
                            QC_MTWAVE_SME_ID,
                        )?,
                        require_f32(params, "quality_head.bias", &[1], QC_MTWAVE_SME_ID)?,
                    )),
                )
            }
        } else {
            (None, None)
        };
        Ok(Self {
            revin,
            time_proj_w: require_f32(
                params,
                "time_proj.weight",
                &[out_len, cfg.seq_len],
                QC_MTWAVE_SME_ID,
            )?,
            time_proj_b: require_f32(params, "time_proj.bias", &[out_len], QC_MTWAVE_SME_ID)?,
            dwt,
            graph_modulator,
            subband_prop,
            srsme,
            quality_head,
            config: cfg,
        })
    }

    /// 精确对齐上游 `QCMTWaveSME._initialize_main_residual_projection()` 与 `RevIN._init_params()`。
    pub fn zero_init_residual(&mut self) -> Result<(), MultiscaleMambaError> {
        let dev = &Device::Cpu;
        self.time_proj_w = Tensor::zeros(self.time_proj_w.dims(), DType::F32, dev)
            .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "time_proj.weight", e))?;
        self.time_proj_b = Tensor::zeros(self.time_proj_b.dims(), DType::F32, dev)
            .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "time_proj.bias", e))?;
        if let Some(sp) = &mut self.subband_prop {
            sp.node_mix_b = Tensor::zeros(sp.node_mix_b.dims(), DType::F32, dev)
                .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "subband_prop.node_mix.bias", e))?;
        }
        if let Some(rv) = &mut self.revin {
            rv.affine_bias = Some(
                Tensor::zeros(rv.num_features, DType::F32, dev)
                    .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "revin_layer.affine_bias", e))?,
            );
        }
        Ok(())
    }

    pub fn forward(
        &self,
        x_fast: &Tensor,
        x_lf: &Tensor,
    ) -> Result<QcMtWaveSmeOutput, MultiscaleMambaError> {
        let (batch, seq_len, width) = x_fast
            .dims3()
            .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "x_fast", e))?;
        let n_vars = self.config.n_vars();
        if seq_len != self.config.seq_len || width != n_vars {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidInput,
                "x_fast",
                QC_MTWAVE_SME_ID,
                "x_fast 形状与配置不符",
            ));
        }
        let r_bar = match x_lf.rank() {
            2 => {
                let (lb, ld) = x_lf
                    .dims2()
                    .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "x_lf", e))?;
                if lb != batch || ld != self.config.d_lf {
                    return Err(MultiscaleMambaError::new(
                        MultiscaleMambaErrorKind::InvalidInput,
                        "x_lf",
                        QC_MTWAVE_SME_ID,
                        "2D x_lf 形状不符",
                    ));
                }
                x_lf.clone()
            }
            3 => {
                let (lb, _lt, ld) = x_lf
                    .dims3()
                    .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "x_lf", e))?;
                if lb != batch || ld != self.config.d_lf {
                    return Err(MultiscaleMambaError::new(
                        MultiscaleMambaErrorKind::InvalidInput,
                        "x_lf",
                        QC_MTWAVE_SME_ID,
                        "3D x_lf 形状不符",
                    ));
                }
                x_lf.mean(1)
                    .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "x_lf", e))?
            }
            _ => {
                return Err(MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::InvalidInput,
                    "x_lf",
                    QC_MTWAVE_SME_ID,
                    "x_lf 仅支持 2D 或 3D 张量",
                ));
            }
        };

        let (x_norm, stats) = match &self.revin {
            Some(rv) => {
                let (xn, st) = rv
                    .norm(x_fast)
                    .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "revin_norm", e))?;
                (xn, Some(st))
            }
            None => (x_fast.clone(), None),
        };

        let adj = if self.config.eff_use_graph() {
            match &self.graph_modulator {
                Some(gm) => Some(
                    gm.forward(&r_bar)
                        .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "graph_modulator", e))?,
                ),
                None => Some(
                    Tensor::eye(n_vars, DType::F32, x_fast.device())
                        .and_then(|e| e.unsqueeze(0))
                        .and_then(|e| e.broadcast_as((batch, n_vars, n_vars)))
                        .and_then(|e| e.contiguous())
                        .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "static_eye", e))?,
                ),
            }
        } else {
            None
        };

        let x_ext = linear_nd_f32(
            &x_norm
                .transpose(1, 2)
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "x_norm_t", e))?,
            &self.time_proj_w,
            Some(&self.time_proj_b),
        )
        .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "time_proj", e))?;

        let mut coefs = if let Some((fwd, _)) = &self.dwt {
            let (yl, yhs) = fwd
                .forward(&x_ext)
                .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "dwt", e))?;
            let mut list = Vec::with_capacity(yhs.len() + 1);
            list.push(yl);
            list.extend(yhs);
            list
        } else {
            vec![x_ext]
        };

        if let (Some(sp), Some(a_t)) = (&self.subband_prop, &adj) {
            let mut next = Vec::with_capacity(coefs.len());
            for z in &coefs {
                next.push(
                    sp.forward(z, a_t)
                        .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "subband_prop", e))?,
                );
            }
            coefs = next;
        }

        let out_len = self.config.out_len();
        let z0_bnl = if let Some((_, inv)) = &self.dwt {
            let rec = inv
                .forward(&coefs[0], &coefs[1..])
                .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "idwt", e))?;
            let rl = rec
                .dim(2)
                .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "idwt", e))?;
            if rl < out_len {
                return Err(MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::InvalidInput,
                    "idwt",
                    QC_MTWAVE_SME_ID,
                    "IDWT 重构长度小于 out_len",
                ));
            }
            rec.narrow(2, 0, out_len)
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "idwt_crop", e))?
        } else {
            coefs.remove(0)
        };
        let z0 = z0_bnl
            .transpose(1, 2)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "z0", e))?;

        let main_output = if self.config.main_output_mode == "direct" {
            match (&self.revin, &stats) {
                (Some(rv), Some(st)) => rv
                    .denorm(&z0, st)
                    .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "revin_denorm", e))?,
                _ => z0.clone(),
            }
        } else {
            let delta = match (&self.revin, &stats) {
                (Some(rv), Some(st)) => rv
                    .denorm_delta(&z0, st)
                    .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "revin_denorm_delta", e))?,
                _ => z0.clone(),
            };
            let baseline = x_fast
                .narrow(1, seq_len - 1, 1)
                .and_then(|t| t.repeat((1, out_len, 1)))
                .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "baseline", e))?;
            baseline
                .add(
                    &delta
                        .affine(self.config.main_residual_scale, 0.0)
                        .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "delta_scale", e))?,
                )
                .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "residual_add", e))?
        };

        if !self.config.quality_task_enabled {
            return Ok(QcMtWaveSmeOutput {
                main_output,
                quality_pred: None,
                srsme_aux: None,
                adj_matrix: adj,
            });
        }

        let pred_len = self.config.pred_len;
        let feat = z0
            .narrow(1, out_len - pred_len, pred_len)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "feat", e))?;
        if self.config.is_process_pretrain() {
            let feat_d = feat.detach();
            let q = if let Some(srsme) = &self.srsme {
                srsme
                    .forward(&feat_d)
                    .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "srsme", e))?
                    .0
                    .detach()
            } else if let Some((qw, qb)) = &self.quality_head {
                linear_nd_f32(&feat_d, qw, Some(qb))
                    .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "quality_head", e))?
                    .detach()
            } else {
                return Err(MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::InvalidConfig,
                    "quality",
                    QC_MTWAVE_SME_ID,
                    "缺失质量头模块",
                ));
            };
            return Ok(QcMtWaveSmeOutput {
                main_output,
                quality_pred: Some(q),
                srsme_aux: None,
                adj_matrix: adj,
            });
        }
        if let Some(srsme) = &self.srsme {
            let (q, aux) = srsme
                .forward(&feat)
                .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "srsme", e))?;
            Ok(QcMtWaveSmeOutput {
                main_output,
                quality_pred: Some(q),
                srsme_aux: Some(aux),
                adj_matrix: adj,
            })
        } else if let Some((qw, qb)) = &self.quality_head {
            let q = linear_nd_f32(&feat, qw, Some(qb))
                .map_err(|e| tensor_err(QC_MTWAVE_SME_ID, "quality_head", e))?;
            Ok(QcMtWaveSmeOutput {
                main_output,
                quality_pred: Some(q),
                srsme_aux: None,
                adj_matrix: adj,
            })
        } else {
            Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "quality",
                QC_MTWAVE_SME_ID,
                "缺失质量头模块",
            ))
        }
    }
}

impl MultiscaleMambaModel for QcMtWaveSme {
    fn id(&self) -> &'static str {
        QC_MTWAVE_SME_ID
    }
    fn task(&self) -> &str {
        "long_term_forecast"
    }
    fn input_channels(&self) -> usize {
        self.config.n_vars()
    }
    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        let is_torch = self.config.is_torch_backend();
        if let Some(rv) = &self.revin {
            if let Some(w) = &rv.affine_weight {
                out.insert("revin_layer.affine_weight".into(), w.clone());
            }
            if let Some(b) = &rv.affine_bias {
                out.insert("revin_layer.affine_bias".into(), b.clone());
            }
        }
        out.insert("time_proj.weight".into(), self.time_proj_w.clone());
        out.insert("time_proj.bias".into(), self.time_proj_b.clone());
        if let Some(gm) = &self.graph_modulator {
            out.insert("graph_modulator.mlp_mod.0.weight".into(), gm.mlp_w.clone());
            out.insert("graph_modulator.mlp_mod.0.bias".into(), gm.mlp_b.clone());
            out.insert("graph_modulator.proj_p.weight".into(), gm.proj_p_w.clone());
            out.insert("graph_modulator.proj_p.bias".into(), gm.proj_p_b.clone());
            out.insert("graph_modulator.proj_q.weight".into(), gm.proj_q_w.clone());
            out.insert("graph_modulator.proj_q.bias".into(), gm.proj_q_b.clone());
        }
        if let Some(sp) = &self.subband_prop {
            out.insert("subband_prop.node_mix.weight".into(), sp.node_mix_w.clone());
            out.insert("subband_prop.node_mix.bias".into(), sp.node_mix_b.clone());
        }
        if let Some(srsme) = &self.srsme {
            out.insert("srsme.gate.weight".into(), srsme.gate_w.clone());
            out.insert("srsme.gate.bias".into(), srsme.gate_b.clone());
            for (ei, exp) in srsme.experts.iter().enumerate() {
                let ep = format!("srsme.experts.{ei}");
                out.insert(format!("{ep}.norm.weight"), exp.norm.weight.clone());
                out.insert(format!("{ep}.norm.bias"), exp.norm.bias.clone());
                out.insert(format!("{ep}.in_proj.weight"), exp.in_proj_w.clone());
                out.insert(format!("{ep}.in_proj.bias"), exp.in_proj_b.clone());
                insert_expert_core(&format!("{ep}.core"), &exp.core, is_torch, &mut out);
                out.insert(format!("{ep}.out_proj.weight"), exp.out_proj_w.clone());
                out.insert(format!("{ep}.out_proj.bias"), exp.out_proj_b.clone());
            }
            out.insert(
                "srsme.quality_head.weight".into(),
                srsme.quality_head_w.clone(),
            );
            out.insert(
                "srsme.quality_head.bias".into(),
                srsme.quality_head_b.clone(),
            );
        }
        if let Some((qw, qb)) = &self.quality_head {
            out.insert("quality_head.weight".into(), qw.clone());
            out.insert("quality_head.bias".into(), qb.clone());
        }
        out
    }
    fn f32_buffers(&self) -> Result<NamedTensors, MultiscaleMambaError> {
        let mut out = NamedTensors::new();
        if let Some((fwd, inv)) = &self.dwt {
            insert_dwt_buffers(fwd, inv, &mut out, QC_MTWAVE_SME_ID)?;
        }
        Ok(out)
    }
    fn config_json(&self) -> Result<Value, MultiscaleMambaError> {
        serde_json::to_value(&self.config).map_err(|_| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                QC_MTWAVE_SME_ID,
                "配置序列化失败",
            )
        })
    }
}
