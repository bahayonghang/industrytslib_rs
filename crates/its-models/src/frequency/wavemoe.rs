//! `time_series:forecasting:WaveMOE` 与 `MTWaveMOE`（含 `RevIN` 与 `SparseMoEBlock`）。

use std::collections::BTreeSet;

use candle_core::{DType, Device, Tensor};
use its_nn::frequency::graph::{GpModule, GraphConstructor};
use its_nn::frequency::linear_nd_f32;
use its_nn::frequency::moe::{Expert, Geglu, Moe, MoeOutput, RmsNorm, SparseMoEBlock, TopNGating};
use its_nn::frequency::revin::RevIN;
use its_nn::frequency::wavelet::{Dwt1dForward, Dwt1dInverse, WaveletMode};
use serde::{Deserialize, Serialize};

use super::waveform::{
    add_graph_param_keys, gp_configs_for_wavelet, gp_param_specs, init_graph_params,
    insert_gp_params, insert_graph_params, load_gp_module, load_graph_constructor,
};
use super::{
    FrequencyError, FrequencyErrorKind, InitSpec, MTWAVEMOE_ID, NamedTensors, WAVEMOE_ID,
    check_exact_keys, init_param_tensor, require_f32, tensor_err,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaveMoeConfig {
    pub seq_len: usize,
    pub pred_len: usize,
    pub n_points: usize,
    pub in_channels: usize,
    pub c_out: usize,
    pub dropout: f64,
    pub wavelet_j: usize,
    pub wavelet: String,
    pub subgraph_size: usize,
    pub node_dim: usize,
    pub n_gnn_layer: usize,
    pub num_experts: usize,
    pub gating_top_n: usize,
    pub use_revin: bool,
    #[serde(skip)]
    pub is_mt: bool,
}

impl WaveMoeConfig {
    pub fn validate(&self) -> Result<(), FrequencyError> {
        let origin = self.model_id();
        if self.seq_len == 0
            || self.pred_len == 0
            || self.n_points == 0
            || self.in_channels == 0
            || self.c_out == 0
            || self.wavelet_j == 0
            || self.subgraph_size == 0
            || self.node_dim == 0
            || self.n_gnn_layer == 0
            || self.num_experts == 0
        {
            return Err(FrequencyError::new(
                FrequencyErrorKind::InvalidConfig,
                "config",
                origin,
                "WaveMOE 维度与层数参数须为正",
            ));
        }
        if self.gating_top_n < 2 || self.gating_top_n > self.num_experts {
            return Err(FrequencyError::new(
                FrequencyErrorKind::InvalidConfig,
                "gating_top_n",
                origin,
                "gating_top_n 须满足 2 <= gating_top_n <= num_experts",
            ));
        }
        if self.subgraph_size > self.n_points {
            return Err(FrequencyError::new(
                FrequencyErrorKind::InvalidConfig,
                "subgraph_size",
                origin,
                "subgraph_size 不能超过 n_points",
            ));
        }
        Ok(())
    }

    pub fn model_id(&self) -> &'static str {
        if self.is_mt { MTWAVEMOE_ID } else { WAVEMOE_ID }
    }

    pub fn dim_var(&self) -> usize {
        self.in_channels.abs_diff(self.c_out)
    }
}

pub enum WaveMoeOutput {
    Single(Tensor),
    Dual {
        main_part: Tensor,
        extra_out: Tensor,
        moe_aux: MoeOutput,
    },
}

pub(crate) fn expert_param_specs(
    prefix: &str,
    dim: usize,
    prenorm: bool,
) -> Vec<(String, Vec<usize>)> {
    let hidden = (dim * 4 * 2) / 3;
    let mut specs = Vec::new();
    let (l1, g, l2) = if prenorm {
        specs.push((format!("{prefix}.net.0.gamma"), vec![dim]));
        (1, 2, 3)
    } else {
        (0, 1, 2)
    };
    specs.push((format!("{prefix}.net.{l1}.weight"), vec![hidden * 2, dim]));
    specs.push((format!("{prefix}.net.{l1}.bias"), vec![hidden * 2]));
    specs.push((format!("{prefix}.net.{g}.mult_bias"), vec![hidden]));
    specs.push((format!("{prefix}.net.{l2}.weight"), vec![dim, hidden]));
    specs.push((format!("{prefix}.net.{l2}.bias"), vec![dim]));
    specs
}

pub fn load_expert(
    prefix: &str,
    dim: usize,
    prenorm: bool,
    state: &NamedTensors,
    origin: &str,
) -> Result<Expert, FrequencyError> {
    let hidden = (dim * 4 * 2) / 3;
    let (pn, l1, g, l2) = if prenorm {
        (
            Some(RmsNorm {
                dim,
                gamma: require_f32(state, &format!("{prefix}.net.0.gamma"), &[dim], origin)?,
            }),
            1,
            2,
            3,
        )
    } else {
        (None, 0, 1, 2)
    };
    Ok(Expert {
        prenorm: pn,
        w1: require_f32(
            state,
            &format!("{prefix}.net.{l1}.weight"),
            &[hidden * 2, dim],
            origin,
        )?,
        b1: require_f32(
            state,
            &format!("{prefix}.net.{l1}.bias"),
            &[hidden * 2],
            origin,
        )?,
        geglu: Geglu {
            mult_bias: require_f32(
                state,
                &format!("{prefix}.net.{g}.mult_bias"),
                &[hidden],
                origin,
            )?,
        },
        w2: require_f32(
            state,
            &format!("{prefix}.net.{l2}.weight"),
            &[dim, hidden],
            origin,
        )?,
        b2: require_f32(state, &format!("{prefix}.net.{l2}.bias"), &[dim], origin)?,
    })
}

pub(crate) fn insert_expert_params(prefix: &str, expert: &Expert, out: &mut NamedTensors) {
    let (l1, g, l2) = if let Some(pn) = &expert.prenorm {
        out.insert(format!("{prefix}.net.0.gamma"), pn.gamma.clone());
        (1, 2, 3)
    } else {
        (0, 1, 2)
    };
    out.insert(format!("{prefix}.net.{l1}.weight"), expert.w1.clone());
    out.insert(format!("{prefix}.net.{l1}.bias"), expert.b1.clone());
    out.insert(
        format!("{prefix}.net.{g}.mult_bias"),
        expert.geglu.mult_bias.clone(),
    );
    out.insert(format!("{prefix}.net.{l2}.weight"), expert.w2.clone());
    out.insert(format!("{prefix}.net.{l2}.bias"), expert.b2.clone());
}

fn require_threshold_buffer(
    buffers: &NamedTensors,
    key: &str,
    gating_top_n: usize,
    origin: &str,
) -> Result<Vec<f32>, FrequencyError> {
    let t = buffers.get(key).ok_or_else(|| {
        FrequencyError::new(
            FrequencyErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            format!("缺少 {key}"),
        )
    })?;
    if t.dtype() != DType::F32 || t.dims() != [gating_top_n] {
        return Err(FrequencyError::new(
            FrequencyErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            format!(
                "{key} 类型或形状不符：期望 F32 [{gating_top_n}]，实际 {:?} {:?}",
                t.dtype(),
                t.dims()
            ),
        ));
    }
    let vals = t.to_vec1::<f32>().map_err(|e| tensor_err(origin, key, e))?;
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(FrequencyError::new(
            FrequencyErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            format!("{key} 含非有限值"),
        ));
    }
    Ok(vals)
}

pub fn build_moe_block_from_state(
    dim: usize,
    num_experts: usize,
    gating_top_n: usize,
    state: &NamedTensors,
    buffers: Option<&NamedTensors>,
    origin: &str,
) -> Result<SparseMoEBlock, FrequencyError> {
    let (thr_train, thr_eval) = match buffers {
        Some(buf) => (
            require_threshold_buffer(buf, "moe.gate.threshold_train", gating_top_n, origin)?,
            require_threshold_buffer(buf, "moe.gate.threshold_eval", gating_top_n, origin)?,
        ),
        None => {
            let mut defaults = vec![1e-9_f32];
            defaults.extend(std::iter::repeat_n(0.2_f32, gating_top_n - 1));
            (defaults.clone(), defaults)
        }
    };
    let gate = TopNGating {
        dim,
        num_gates: num_experts,
        top_n: gating_top_n,
        eps: 1e-9,
        to_gates_weight: require_f32(
            state,
            "moe.gate.to_gates.weight",
            &[num_experts, dim],
            origin,
        )?,
        threshold_train: thr_train,
        threshold_eval: thr_eval,
        capacity_factor_train: 1.25,
        capacity_factor_eval: 2.0,
    };
    let mut experts = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        experts.push(load_expert(
            &format!("moe.experts.experts.{e}"),
            dim,
            false,
            state,
            origin,
        )?);
    }
    let moe = Moe {
        dim,
        num_experts,
        gate,
        experts,
        balance_loss_coef: 1e-2,
        router_z_loss_coef: 1e-3,
    };
    Ok(SparseMoEBlock {
        moe,
        moe_prenorm: RmsNorm {
            dim,
            gamma: require_f32(state, "moe_block.moe_prenorm.gamma", &[dim], origin)?,
        },
        ff_before: Some(load_expert(
            "moe_block.ff_before",
            dim,
            true,
            state,
            origin,
        )?),
        ff_after: Some(load_expert("moe_block.ff_after", dim, true, state, origin)?),
    })
}

pub fn init_moe_block_params(
    spec: &InitSpec,
    seed: u64,
    dim: usize,
    num_experts: usize,
    params: &mut NamedTensors,
    origin: &str,
) -> Result<(), FrequencyError> {
    params.insert(
        "moe.gate.to_gates.weight".into(),
        init_param_tensor(
            spec,
            seed,
            "moe.gate.to_gates.weight",
            &[num_experts, dim],
            false,
            "moe.gate.to_gates.weight",
            origin,
        )?,
    );
    for e in 0..num_experts {
        for (k, shape) in expert_param_specs(&format!("moe.experts.experts.{e}"), dim, false) {
            params.insert(
                k.clone(),
                init_param_tensor(spec, seed, &k, &shape, false, &k, origin)?,
            );
        }
    }
    params.insert(
        "moe_block.moe_prenorm.gamma".into(),
        init_param_tensor(
            spec,
            seed,
            "moe_block.moe_prenorm.gamma",
            &[dim],
            false,
            "moe_block.moe_prenorm.gamma",
            origin,
        )?,
    );
    for ff in ["moe_block.ff_before", "moe_block.ff_after"] {
        for (k, shape) in expert_param_specs(ff, dim, true) {
            params.insert(
                k.clone(),
                init_param_tensor(spec, seed, &k, &shape, false, &k, origin)?,
            );
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct WaveMoe {
    pub config: WaveMoeConfig,
    pub revin: Option<RevIN>,
    pub dwt: Dwt1dForward,
    pub idwt: Dwt1dInverse,
    pub graph_constructor: GraphConstructor,
    pub nets: Vec<GpModule>,
    pub moe_block: SparseMoEBlock,
    /// 保留与上游 `state_dict` 对齐的未用参数（`forward` 不调用 `projection`）。
    pub projection_w: Tensor,
    pub projection_b: Tensor,
    pub output_proj_w: Option<Tensor>,
    pub output_proj_b: Option<Tensor>,
}

impl WaveMoe {
    pub fn from_init_seed(cfg: WaveMoeConfig, seed: u64) -> Result<Self, FrequencyError> {
        Self::from_init_spec(cfg, seed, &InitSpec::default())
    }

    pub fn from_init_spec(
        cfg: WaveMoeConfig,
        seed: u64,
        spec: &InitSpec,
    ) -> Result<Self, FrequencyError> {
        cfg.validate()?;
        let origin = cfg.model_id();
        spec.validate(origin)?;
        let (gp_cfgs, _) = gp_configs_for_wavelet(
            cfg.seq_len,
            cfg.pred_len,
            cfg.n_points,
            &cfg.wavelet,
            cfg.wavelet_j,
            cfg.n_gnn_layer,
            true,
            origin,
        )?;
        let mut params = NamedTensors::new();
        if cfg.use_revin {
            params.insert(
                "revin_layer.affine_weight".into(),
                init_param_tensor(
                    spec,
                    seed,
                    "revin_layer.affine_weight",
                    &[cfg.in_channels],
                    false,
                    "revin_layer.affine_weight",
                    origin,
                )?,
            );
            params.insert(
                "revin_layer.affine_bias".into(),
                init_param_tensor(
                    spec,
                    seed,
                    "revin_layer.affine_bias",
                    &[cfg.in_channels],
                    false,
                    "revin_layer.affine_bias",
                    origin,
                )?,
            );
        }
        init_graph_params(spec, seed, cfg.n_points, cfg.node_dim, &mut params, origin)?;
        for (i, gc) in gp_cfgs.iter().enumerate() {
            for (k, shape) in gp_param_specs(i, gc) {
                params.insert(
                    k.clone(),
                    init_param_tensor(spec, seed, &k, &shape, false, &k, origin)?,
                );
            }
        }
        init_moe_block_params(
            spec,
            seed,
            cfg.n_points,
            cfg.num_experts,
            &mut params,
            origin,
        )?;
        params.insert(
            "projection.weight".into(),
            init_param_tensor(
                spec,
                seed,
                "projection.weight",
                &[cfg.c_out, cfg.n_points],
                false,
                "projection.weight",
                origin,
            )?,
        );
        params.insert(
            "projection.bias".into(),
            init_param_tensor(
                spec,
                seed,
                "projection.bias",
                &[cfg.c_out],
                false,
                "projection.bias",
                origin,
            )?,
        );
        let dim_var = cfg.dim_var();
        if dim_var > 0 {
            params.insert(
                "output_proj.weight".into(),
                init_param_tensor(
                    spec,
                    seed,
                    "output_proj.weight",
                    &[dim_var, cfg.n_points],
                    false,
                    "output_proj.weight",
                    origin,
                )?,
            );
            params.insert(
                "output_proj.bias".into(),
                init_param_tensor(
                    spec,
                    seed,
                    "output_proj.bias",
                    &[dim_var],
                    false,
                    "output_proj.bias",
                    origin,
                )?,
            );
        }
        Self::from_state(cfg, &params, None)
    }

    pub fn from_state(
        cfg: WaveMoeConfig,
        params: &NamedTensors,
        buffers: Option<&NamedTensors>,
    ) -> Result<Self, FrequencyError> {
        cfg.validate()?;
        let origin = cfg.model_id();
        let (gp_cfgs, _) = gp_configs_for_wavelet(
            cfg.seq_len,
            cfg.pred_len,
            cfg.n_points,
            &cfg.wavelet,
            cfg.wavelet_j,
            cfg.n_gnn_layer,
            true,
            origin,
        )?;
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
        expected.insert("moe.gate.to_gates.weight".into());
        for e in 0..cfg.num_experts {
            for (k, _) in
                expert_param_specs(&format!("moe.experts.experts.{e}"), cfg.n_points, false)
            {
                expected.insert(k);
            }
        }
        expected.insert("moe_block.moe_prenorm.gamma".into());
        for ff in ["moe_block.ff_before", "moe_block.ff_after"] {
            for (k, _) in expert_param_specs(ff, cfg.n_points, true) {
                expected.insert(k);
            }
        }
        expected.insert("projection.weight".into());
        expected.insert("projection.bias".into());
        let dim_var = cfg.dim_var();
        if dim_var > 0 {
            expected.insert("output_proj.weight".into());
            expected.insert("output_proj.bias".into());
        }
        check_exact_keys(params, &expected, origin)?;

        let revin = if cfg.use_revin {
            Some(RevIN {
                num_features: cfg.in_channels,
                eps: 1e-5,
                subtract_last: false,
                affine_weight: Some(require_f32(
                    params,
                    "revin_layer.affine_weight",
                    &[cfg.in_channels],
                    origin,
                )?),
                affine_bias: Some(require_f32(
                    params,
                    "revin_layer.affine_bias",
                    &[cfg.in_channels],
                    origin,
                )?),
            })
        } else {
            None
        };
        let (dwt, idwt) = match buffers {
            Some(buf) => {
                let h0 = buf
                    .get("dwt.h0")
                    .ok_or_else(|| {
                        FrequencyError::new(
                            FrequencyErrorKind::IncompatibleCheckpoint,
                            "dwt.h0",
                            origin,
                            "缺少 dwt.h0",
                        )
                    })?
                    .flatten_all()
                    .and_then(|t| t.to_vec1::<f32>())
                    .map_err(|e| tensor_err(origin, "dwt.h0", e))?;
                let h1 = buf
                    .get("dwt.h1")
                    .ok_or_else(|| {
                        FrequencyError::new(
                            FrequencyErrorKind::IncompatibleCheckpoint,
                            "dwt.h1",
                            origin,
                            "缺少 dwt.h1",
                        )
                    })?
                    .flatten_all()
                    .and_then(|t| t.to_vec1::<f32>())
                    .map_err(|e| tensor_err(origin, "dwt.h1", e))?;
                let g0 = buf
                    .get("idwt.g0")
                    .ok_or_else(|| {
                        FrequencyError::new(
                            FrequencyErrorKind::IncompatibleCheckpoint,
                            "idwt.g0",
                            origin,
                            "缺少 idwt.g0",
                        )
                    })?
                    .flatten_all()
                    .and_then(|t| t.to_vec1::<f32>())
                    .map_err(|e| tensor_err(origin, "idwt.g0", e))?;
                let g1 = buf
                    .get("idwt.g1")
                    .ok_or_else(|| {
                        FrequencyError::new(
                            FrequencyErrorKind::IncompatibleCheckpoint,
                            "idwt.g1",
                            origin,
                            "缺少 idwt.g1",
                        )
                    })?
                    .flatten_all()
                    .and_then(|t| t.to_vec1::<f32>())
                    .map_err(|e| tensor_err(origin, "idwt.g1", e))?;
                (
                    Dwt1dForward::from_buffers(h0, h1, cfg.wavelet_j, WaveletMode::Symmetric)
                        .map_err(|e| tensor_err(origin, "dwt", e))?,
                    Dwt1dInverse::from_buffers(g0, g1, WaveletMode::Zero)
                        .map_err(|e| tensor_err(origin, "idwt", e))?,
                )
            }
            None => (
                Dwt1dForward::from_name(&cfg.wavelet, cfg.wavelet_j, WaveletMode::Symmetric)
                    .map_err(|e| tensor_err(origin, "dwt", e))?,
                Dwt1dInverse::from_name(&cfg.wavelet, WaveletMode::Zero)
                    .map_err(|e| tensor_err(origin, "idwt", e))?,
            ),
        };
        let gc = load_graph_constructor(
            params,
            cfg.n_points,
            cfg.node_dim,
            cfg.subgraph_size,
            origin,
        )?;
        let mut nets = Vec::with_capacity(gp_cfgs.len());
        for (i, gcfg) in gp_cfgs.into_iter().enumerate() {
            nets.push(load_gp_module(i, gcfg, params, origin)?);
        }
        let moe_block = build_moe_block_from_state(
            cfg.n_points,
            cfg.num_experts,
            cfg.gating_top_n,
            params,
            buffers,
            origin,
        )?;
        let (output_proj_w, output_proj_b) = if dim_var > 0 {
            (
                Some(require_f32(
                    params,
                    "output_proj.weight",
                    &[dim_var, cfg.n_points],
                    origin,
                )?),
                Some(require_f32(params, "output_proj.bias", &[dim_var], origin)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            revin,
            dwt,
            idwt,
            graph_constructor: gc,
            nets,
            moe_block,
            projection_w: require_f32(
                params,
                "projection.weight",
                &[cfg.c_out, cfg.n_points],
                origin,
            )?,
            projection_b: require_f32(params, "projection.bias", &[cfg.c_out], origin)?,
            output_proj_w,
            output_proj_b,
            config: cfg,
        })
    }

    pub fn named_parameters(&self) -> NamedTensors {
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
        out.insert(
            "moe.gate.to_gates.weight".into(),
            self.moe_block.moe.gate.to_gates_weight.clone(),
        );
        for (e, exp) in self.moe_block.moe.experts.iter().enumerate() {
            insert_expert_params(&format!("moe.experts.experts.{e}"), exp, &mut out);
        }
        out.insert(
            "moe_block.moe_prenorm.gamma".into(),
            self.moe_block.moe_prenorm.gamma.clone(),
        );
        if let Some(ff) = &self.moe_block.ff_before {
            insert_expert_params("moe_block.ff_before", ff, &mut out);
        }
        if let Some(ff) = &self.moe_block.ff_after {
            insert_expert_params("moe_block.ff_after", ff, &mut out);
        }
        out.insert("projection.weight".into(), self.projection_w.clone());
        out.insert("projection.bias".into(), self.projection_b.clone());
        if let (Some(w), Some(b)) = (&self.output_proj_w, &self.output_proj_b) {
            out.insert("output_proj.weight".into(), w.clone());
            out.insert("output_proj.bias".into(), b.clone());
        }
        out
    }

    pub fn f32_buffers(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        let dev = &Device::Cpu;
        for (k, v) in [
            ("dwt.h0", &self.dwt.h0),
            ("dwt.h1", &self.dwt.h1),
            ("idwt.g0", &self.idwt.g0),
            ("idwt.g1", &self.idwt.g1),
        ] {
            out.insert(
                k.into(),
                Tensor::from_vec(v.clone(), (1, 1, v.len()), dev).expect("buffer tensor"),
            );
        }
        out.insert(
            "moe.gate.threshold_train".into(),
            Tensor::from_vec(
                self.moe_block.moe.gate.threshold_train.clone(),
                self.moe_block.moe.gate.threshold_train.len(),
                dev,
            )
            .expect("thr_train"),
        );
        out.insert(
            "moe.gate.threshold_eval".into(),
            Tensor::from_vec(
                self.moe_block.moe.gate.threshold_eval.clone(),
                self.moe_block.moe.gate.threshold_eval.len(),
                dev,
            )
            .expect("thr_eval"),
        );
        out
    }

    pub fn dwt_shapes(&self, x_enc: &Tensor) -> Result<Vec<Vec<usize>>, FrequencyError> {
        let origin = self.config.model_id();
        let x_in = if self.config.is_mt && self.config.use_revin {
            x_enc
                .narrow(2, 0, self.config.in_channels)
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(origin, "slice", e))?
        } else {
            x_enc.clone()
        };
        let in_dwt = x_in
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "in_dwt", e))?;
        let (yl, yhs) = self
            .dwt
            .forward(&in_dwt)
            .map_err(|e| tensor_err(origin, "dwt", e))?;
        let mut shapes = Vec::with_capacity(yhs.len() + 1);
        shapes.push(yl.dims().to_vec());
        for h in yhs {
            shapes.push(h.dims().to_vec());
        }
        Ok(shapes)
    }

    pub fn forward(
        &self,
        x_enc: &Tensor,
        training: bool,
        routing_probs: Option<&Tensor>,
    ) -> Result<WaveMoeOutput, FrequencyError> {
        let origin = self.config.model_id();
        let (_batch, seq_len, width) = x_enc.dims3().map_err(|e| tensor_err(origin, "x_enc", e))?;
        if seq_len != self.config.seq_len {
            return Err(FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "x_enc",
                origin,
                format!("seq_len 不符：期望 {}，实际 {seq_len}", self.config.seq_len),
            ));
        }
        let (x_in, stats) = if self.config.use_revin {
            let sliced = if self.config.is_mt {
                if width < self.config.in_channels {
                    return Err(FrequencyError::new(
                        FrequencyErrorKind::ExtraColumn,
                        "x_enc",
                        origin,
                        format!(
                            "MTWaveMOE 输入列数 {width} 小于 in_channels {}",
                            self.config.in_channels
                        ),
                    ));
                }
                x_enc
                    .narrow(2, 0, self.config.in_channels)
                    .and_then(|t| t.contiguous())
                    .map_err(|e| tensor_err(origin, "slice", e))?
            } else {
                if width != self.config.in_channels {
                    return Err(FrequencyError::new(
                        FrequencyErrorKind::ExtraColumn,
                        "x_enc",
                        origin,
                        format!(
                            "WaveMOE 不切片额外列：期望 {}，实际 {width}",
                            self.config.in_channels
                        ),
                    ));
                }
                x_enc.clone()
            };
            let rv = self.revin.as_ref().expect("revin present");
            let (normed, st) = rv
                .norm(&sliced)
                .map_err(|e| tensor_err(origin, "revin_norm", e))?;
            (normed, Some(st))
        } else {
            if width != self.config.n_points {
                return Err(FrequencyError::new(
                    FrequencyErrorKind::ExtraColumn,
                    "x_enc",
                    origin,
                    format!(
                        "无 RevIN 分支不切片：期望 {}，实际 {width}",
                        self.config.n_points
                    ),
                ));
            }
            (x_enc.clone(), None)
        };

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
        let mut coefs_idwt = Vec::with_capacity(coefs.len());
        for (coef, net) in coefs.iter().zip(self.nets.iter()) {
            let ctx = coef
                .permute((0, 2, 1))
                .and_then(|t| t.unsqueeze(3))
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(origin, "coef_ctx", e))?;
            let new_c = net
                .forward(&ctx, None, None, &self.graph_constructor)
                .map_err(|e| tensor_err(origin, "gp_module", e))?
                .squeeze(3)
                .and_then(|t| t.permute((0, 2, 1)))
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(origin, "coef_new", e))?;
            let cat = if new_c.dim(2).map_err(|e| tensor_err(origin, "new_c", e))? == 0 {
                coef.clone()
            } else {
                Tensor::cat(&[coef, &new_c], 2).map_err(|e| tensor_err(origin, "coef_cat", e))?
            };
            coefs_idwt.push(cat);
        }
        let out = self
            .idwt
            .forward(&coefs_idwt[0], &coefs_idwt[1..])
            .map_err(|e| tensor_err(origin, "idwt", e))?;
        let out_t = out
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "idwt_t", e))?;
        let out_len = out_t.dim(1).map_err(|e| tensor_err(origin, "out_len", e))?;
        let pred_out = out_t
            .narrow(1, out_len - self.config.pred_len, self.config.pred_len)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "pred_out", e))?;

        if self.config.dim_var() == 0 {
            let single = match (&self.revin, &stats) {
                (Some(rv), Some(st)) => rv
                    .denorm(&pred_out, st)
                    .map_err(|e| tensor_err(origin, "revin_denorm", e))?,
                _ => pred_out,
            };
            Ok(WaveMoeOutput::Single(single))
        } else {
            let main_part = match (&self.revin, &stats) {
                (Some(rv), Some(st)) => rv
                    .denorm(&pred_out, st)
                    .map_err(|e| tensor_err(origin, "revin_denorm", e))?,
                _ => pred_out.clone(),
            };
            let moe_aux = self
                .moe_block
                .forward(&pred_out, training, routing_probs)
                .map_err(|e| tensor_err(origin, "moe_block", e))?;
            let extra_w = self.output_proj_w.as_ref().expect("output_proj_w");
            let extra_b = self.output_proj_b.as_ref().expect("output_proj_b");
            let extra_out = linear_nd_f32(&moe_aux.outputs, extra_w, Some(extra_b))
                .and_then(|t| t.narrow(2, 0, self.config.dim_var()))
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(origin, "output_proj", e))?;
            Ok(WaveMoeOutput::Dual {
                main_part,
                extra_out,
                moe_aux,
            })
        }
    }
}
