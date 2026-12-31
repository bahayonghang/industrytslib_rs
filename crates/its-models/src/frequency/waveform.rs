//! `time_series:forecasting:WaveForM` 与 `WaveForMSharedAdjacency`（别名 `WaveForMOptimized`）。

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};

use candle_core::{DType, Device, Tensor};
use its_nn::frequency::graph::{
    Conv2dParams, DilatedInception, GpLayerNorm, GpModule, GpModuleConfig, GpModuleLayer,
    GraphConstructor, MixProp,
};
use its_nn::frequency::linear_nd_f32;
use its_nn::frequency::wavelet::{
    Dwt1dForward, Dwt1dInverse, WaveletMode, dwt_coeff_len, wavelet_filters,
};
use serde::{Deserialize, Serialize};

use super::{
    FrequencyError, FrequencyErrorKind, InitSpec, NamedTensors, WAVEFORM_ID, WAVEFORM_SHARED_ID,
    check_exact_keys, init_param_tensor, require_f32, tensor_err,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaveForMConfig {
    pub seq_len: usize,
    pub pred_len: usize,
    pub n_points: usize,
    pub dropout: f64,
    pub c_out: usize,
    pub wavelet_j: usize,
    pub wavelet: String,
    pub subgraph_size: usize,
    pub node_dim: usize,
    pub n_gnn_layer: usize,
    #[serde(skip)]
    pub shared_adjacency: bool,
}

impl WaveForMConfig {
    pub fn validate(&self) -> Result<(), FrequencyError> {
        if self.seq_len == 0
            || self.pred_len == 0
            || self.n_points == 0
            || self.c_out == 0
            || self.wavelet_j == 0
            || self.subgraph_size == 0
            || self.node_dim == 0
            || self.n_gnn_layer == 0
        {
            return Err(FrequencyError::new(
                FrequencyErrorKind::InvalidConfig,
                "config",
                WAVEFORM_ID,
                "WaveForM 维度与层数参数须为正",
            ));
        }
        if self.subgraph_size > self.n_points {
            return Err(FrequencyError::new(
                FrequencyErrorKind::InvalidConfig,
                "subgraph_size",
                WAVEFORM_ID,
                "subgraph_size 不能超过 n_points",
            ));
        }
        Ok(())
    }

    pub fn model_id(&self) -> &'static str {
        if self.shared_adjacency {
            WAVEFORM_SHARED_ID
        } else {
            WAVEFORM_ID
        }
    }
}

pub(crate) fn compute_dwt_lengths(
    len: usize,
    wavelet: &str,
    levels: usize,
    mode: WaveletMode,
    origin: &str,
) -> Result<Vec<usize>, FrequencyError> {
    let f = wavelet_filters(wavelet).map_err(|e| tensor_err(origin, "wavelet", e))?;
    let fl = f.dec_lo.len();
    let mut cur = len;
    let mut highs = Vec::with_capacity(levels);
    for _ in 0..levels {
        cur = dwt_coeff_len(cur, fl, mode);
        highs.push(cur);
    }
    let mut all = Vec::with_capacity(levels + 1);
    all.push(cur);
    all.extend(highs);
    Ok(all)
}

pub(crate) fn add_graph_param_keys(keys: &mut BTreeSet<String>) {
    for k in [
        "_graph_constructor._embedding1.weight",
        "_graph_constructor._embedding2.weight",
        "_graph_constructor._linear1.weight",
        "_graph_constructor._linear1.bias",
        "_graph_constructor._linear2.weight",
        "_graph_constructor._linear2.bias",
    ] {
        keys.insert(k.into());
    }
}

pub(crate) fn init_graph_params(
    spec: &InitSpec,
    seed: u64,
    n_points: usize,
    node_dim: usize,
    params: &mut NamedTensors,
    origin: &str,
) -> Result<(), FrequencyError> {
    for (k, shape) in [
        (
            "_graph_constructor._embedding1.weight",
            [n_points, node_dim],
        ),
        (
            "_graph_constructor._embedding2.weight",
            [n_points, node_dim],
        ),
        ("_graph_constructor._linear1.weight", [node_dim, node_dim]),
        ("_graph_constructor._linear2.weight", [node_dim, node_dim]),
    ] {
        params.insert(
            k.into(),
            init_param_tensor(spec, seed, k, &shape, false, k, origin)?,
        );
    }
    for k in [
        "_graph_constructor._linear1.bias",
        "_graph_constructor._linear2.bias",
    ] {
        params.insert(
            k.into(),
            init_param_tensor(spec, seed, k, &[node_dim], false, k, origin)?,
        );
    }
    Ok(())
}

pub(crate) fn load_graph_constructor(
    state: &NamedTensors,
    n_points: usize,
    node_dim: usize,
    subgraph_size: usize,
    origin: &str,
) -> Result<GraphConstructor, FrequencyError> {
    Ok(GraphConstructor {
        embedding1: require_f32(
            state,
            "_graph_constructor._embedding1.weight",
            &[n_points, node_dim],
            origin,
        )?,
        embedding2: require_f32(
            state,
            "_graph_constructor._embedding2.weight",
            &[n_points, node_dim],
            origin,
        )?,
        linear1_w: require_f32(
            state,
            "_graph_constructor._linear1.weight",
            &[node_dim, node_dim],
            origin,
        )?,
        linear1_b: require_f32(
            state,
            "_graph_constructor._linear1.bias",
            &[node_dim],
            origin,
        )?,
        linear2_w: require_f32(
            state,
            "_graph_constructor._linear2.weight",
            &[node_dim, node_dim],
            origin,
        )?,
        linear2_b: require_f32(
            state,
            "_graph_constructor._linear2.bias",
            &[node_dim],
            origin,
        )?,
        k: subgraph_size,
        alpha: 3.0,
    })
}

pub(crate) fn insert_graph_params(gc: &GraphConstructor, out: &mut NamedTensors) {
    out.insert(
        "_graph_constructor._embedding1.weight".into(),
        gc.embedding1.clone(),
    );
    out.insert(
        "_graph_constructor._embedding2.weight".into(),
        gc.embedding2.clone(),
    );
    out.insert(
        "_graph_constructor._linear1.weight".into(),
        gc.linear1_w.clone(),
    );
    out.insert(
        "_graph_constructor._linear1.bias".into(),
        gc.linear1_b.clone(),
    );
    out.insert(
        "_graph_constructor._linear2.weight".into(),
        gc.linear2_w.clone(),
    );
    out.insert(
        "_graph_constructor._linear2.bias".into(),
        gc.linear2_b.clone(),
    );
}

pub(crate) fn gp_param_specs(net_idx: usize, cfg: &GpModuleConfig) -> Vec<(String, Vec<usize>)> {
    let mut specs = Vec::new();
    let rf = cfg.receptive_field();
    let c_per_k = cfg.conv_channels / cfg.kernel_set.len();
    for j in 1..=cfg.layers {
        let li = j - 1;
        let rf_j = if cfg.dilation_exponential > 1 {
            1 + (cfg.kernel_size - 1) * (cfg.dilation_exponential.pow(j as u32) - 1)
                / (cfg.dilation_exponential - 1)
        } else {
            1 + j * (cfg.kernel_size - 1)
        };
        let span = if cfg.seq_length > rf {
            cfg.seq_length - rf_j + 1
        } else {
            rf - rf_j + 1
        };
        for conv_name in ["_filter_conv", "_gate_conv"] {
            for (ki, &k) in cfg.kernel_set.iter().enumerate() {
                specs.push((
                    format!("nets.{net_idx}._gp_layers.{li}.{conv_name}._time_conv.{ki}.weight"),
                    vec![c_per_k, cfg.residual_channels, 1, k],
                ));
                specs.push((
                    format!("nets.{net_idx}._gp_layers.{li}.{conv_name}._time_conv.{ki}.bias"),
                    vec![c_per_k],
                ));
            }
        }
        specs.push((
            format!("nets.{net_idx}._gp_layers.{li}._residual_conv.weight"),
            vec![cfg.residual_channels, cfg.conv_channels, 1, 1],
        ));
        specs.push((
            format!("nets.{net_idx}._gp_layers.{li}._residual_conv.bias"),
            vec![cfg.residual_channels],
        ));
        specs.push((
            format!("nets.{net_idx}._gp_layers.{li}._skip_conv.weight"),
            vec![cfg.skip_channels, cfg.conv_channels, 1, span],
        ));
        specs.push((
            format!("nets.{net_idx}._gp_layers.{li}._skip_conv.bias"),
            vec![cfg.skip_channels],
        ));
        for mp in ["_mixprop_conv1", "_mixprop_conv2"] {
            specs.push((
                format!("nets.{net_idx}._gp_layers.{li}.{mp}._mlp._mlp.weight"),
                vec![
                    cfg.residual_channels,
                    (cfg.gcn_depth + 1) * cfg.conv_channels,
                    1,
                    1,
                ],
            ));
            specs.push((
                format!("nets.{net_idx}._gp_layers.{li}.{mp}._mlp._mlp.bias"),
                vec![cfg.residual_channels],
            ));
        }
        specs.push((
            format!("nets.{net_idx}._gp_layers.{li}._normalization._weight"),
            vec![cfg.residual_channels, cfg.num_nodes, span],
        ));
        specs.push((
            format!("nets.{net_idx}._gp_layers.{li}._normalization._bias"),
            vec![cfg.residual_channels, cfg.num_nodes, span],
        ));
    }
    let (skip0_k, skipe_k) = if cfg.seq_length > rf {
        (cfg.seq_length, cfg.seq_length - rf + 1)
    } else {
        (rf, 1)
    };
    specs.push((
        format!("nets.{net_idx}._start_conv.weight"),
        vec![cfg.residual_channels, cfg.in_dim, 1, 1],
    ));
    specs.push((
        format!("nets.{net_idx}._start_conv.bias"),
        vec![cfg.residual_channels],
    ));
    specs.push((
        format!("nets.{net_idx}._skip_conv_0.weight"),
        vec![cfg.skip_channels, cfg.in_dim, 1, skip0_k],
    ));
    specs.push((
        format!("nets.{net_idx}._skip_conv_0.bias"),
        vec![cfg.skip_channels],
    ));
    specs.push((
        format!("nets.{net_idx}._skip_conv_E.weight"),
        vec![cfg.skip_channels, cfg.residual_channels, 1, skipe_k],
    ));
    specs.push((
        format!("nets.{net_idx}._skip_conv_E.bias"),
        vec![cfg.skip_channels],
    ));
    specs.push((
        format!("nets.{net_idx}._end_conv_1.weight"),
        vec![cfg.end_channels, cfg.skip_channels, 1, 1],
    ));
    specs.push((
        format!("nets.{net_idx}._end_conv_1.bias"),
        vec![cfg.end_channels],
    ));
    if cfg.out_dim > 0 {
        specs.push((
            format!("nets.{net_idx}._end_conv_2.weight"),
            vec![cfg.out_dim, cfg.end_channels, 1, 1],
        ));
        specs.push((
            format!("nets.{net_idx}._end_conv_2.bias"),
            vec![cfg.out_dim],
        ));
    }
    specs
}

pub(crate) fn load_gp_module(
    net_idx: usize,
    cfg: GpModuleConfig,
    state: &NamedTensors,
    origin: &str,
) -> Result<GpModule, FrequencyError> {
    let rf = cfg.receptive_field();
    let c_per_k = cfg.conv_channels / cfg.kernel_set.len();
    let mut gp_layers = Vec::with_capacity(cfg.layers);
    let mut dilation = 1usize;
    for j in 1..=cfg.layers {
        let li = j - 1;
        let rf_j = if cfg.dilation_exponential > 1 {
            1 + (cfg.kernel_size - 1) * (cfg.dilation_exponential.pow(j as u32) - 1)
                / (cfg.dilation_exponential - 1)
        } else {
            1 + j * (cfg.kernel_size - 1)
        };
        let span = if cfg.seq_length > rf {
            cfg.seq_length - rf_j + 1
        } else {
            rf - rf_j + 1
        };
        let load_inc = |name: &str| -> Result<DilatedInception, FrequencyError> {
            let mut convs = Vec::with_capacity(cfg.kernel_set.len());
            for (ki, &k) in cfg.kernel_set.iter().enumerate() {
                convs.push(Conv2dParams {
                    weight: require_f32(
                        state,
                        &format!("nets.{net_idx}._gp_layers.{li}.{name}._time_conv.{ki}.weight"),
                        &[c_per_k, cfg.residual_channels, 1, k],
                        origin,
                    )?,
                    bias: require_f32(
                        state,
                        &format!("nets.{net_idx}._gp_layers.{li}.{name}._time_conv.{ki}.bias"),
                        &[c_per_k],
                        origin,
                    )?,
                });
            }
            Ok(DilatedInception { convs, dilation })
        };
        gp_layers.push(GpModuleLayer {
            filter_conv: load_inc("_filter_conv")?,
            gate_conv: load_inc("_gate_conv")?,
            residual_conv: Conv2dParams {
                weight: require_f32(
                    state,
                    &format!("nets.{net_idx}._gp_layers.{li}._residual_conv.weight"),
                    &[cfg.residual_channels, cfg.conv_channels, 1, 1],
                    origin,
                )?,
                bias: require_f32(
                    state,
                    &format!("nets.{net_idx}._gp_layers.{li}._residual_conv.bias"),
                    &[cfg.residual_channels],
                    origin,
                )?,
            },
            skip_conv: Conv2dParams {
                weight: require_f32(
                    state,
                    &format!("nets.{net_idx}._gp_layers.{li}._skip_conv.weight"),
                    &[cfg.skip_channels, cfg.conv_channels, 1, span],
                    origin,
                )?,
                bias: require_f32(
                    state,
                    &format!("nets.{net_idx}._gp_layers.{li}._skip_conv.bias"),
                    &[cfg.skip_channels],
                    origin,
                )?,
            },
            mixprop_conv1: MixProp {
                gdep: cfg.gcn_depth,
                alpha: cfg.propalpha,
                weight: require_f32(
                    state,
                    &format!("nets.{net_idx}._gp_layers.{li}._mixprop_conv1._mlp._mlp.weight"),
                    &[
                        cfg.residual_channels,
                        (cfg.gcn_depth + 1) * cfg.conv_channels,
                        1,
                        1,
                    ],
                    origin,
                )?,
                bias: require_f32(
                    state,
                    &format!("nets.{net_idx}._gp_layers.{li}._mixprop_conv1._mlp._mlp.bias"),
                    &[cfg.residual_channels],
                    origin,
                )?,
            },
            mixprop_conv2: MixProp {
                gdep: cfg.gcn_depth,
                alpha: cfg.propalpha,
                weight: require_f32(
                    state,
                    &format!("nets.{net_idx}._gp_layers.{li}._mixprop_conv2._mlp._mlp.weight"),
                    &[
                        cfg.residual_channels,
                        (cfg.gcn_depth + 1) * cfg.conv_channels,
                        1,
                        1,
                    ],
                    origin,
                )?,
                bias: require_f32(
                    state,
                    &format!("nets.{net_idx}._gp_layers.{li}._mixprop_conv2._mlp._mlp.bias"),
                    &[cfg.residual_channels],
                    origin,
                )?,
            },
            norm: GpLayerNorm {
                weight: require_f32(
                    state,
                    &format!("nets.{net_idx}._gp_layers.{li}._normalization._weight"),
                    &[cfg.residual_channels, cfg.num_nodes, span],
                    origin,
                )?,
                bias: require_f32(
                    state,
                    &format!("nets.{net_idx}._gp_layers.{li}._normalization._bias"),
                    &[cfg.residual_channels, cfg.num_nodes, span],
                    origin,
                )?,
                eps: 1e-5,
            },
        });
        dilation *= cfg.dilation_exponential;
    }
    let (skip0_k, skipe_k) = if cfg.seq_length > rf {
        (cfg.seq_length, cfg.seq_length - rf + 1)
    } else {
        (rf, 1)
    };
    let end_conv_2 = if cfg.out_dim > 0 {
        Some(Conv2dParams {
            weight: require_f32(
                state,
                &format!("nets.{net_idx}._end_conv_2.weight"),
                &[cfg.out_dim, cfg.end_channels, 1, 1],
                origin,
            )?,
            bias: require_f32(
                state,
                &format!("nets.{net_idx}._end_conv_2.bias"),
                &[cfg.out_dim],
                origin,
            )?,
        })
    } else {
        None
    };
    Ok(GpModule {
        start_conv: Conv2dParams {
            weight: require_f32(
                state,
                &format!("nets.{net_idx}._start_conv.weight"),
                &[cfg.residual_channels, cfg.in_dim, 1, 1],
                origin,
            )?,
            bias: require_f32(
                state,
                &format!("nets.{net_idx}._start_conv.bias"),
                &[cfg.residual_channels],
                origin,
            )?,
        },
        skip_conv_0: Conv2dParams {
            weight: require_f32(
                state,
                &format!("nets.{net_idx}._skip_conv_0.weight"),
                &[cfg.skip_channels, cfg.in_dim, 1, skip0_k],
                origin,
            )?,
            bias: require_f32(
                state,
                &format!("nets.{net_idx}._skip_conv_0.bias"),
                &[cfg.skip_channels],
                origin,
            )?,
        },
        skip_conv_e: Conv2dParams {
            weight: require_f32(
                state,
                &format!("nets.{net_idx}._skip_conv_E.weight"),
                &[cfg.skip_channels, cfg.residual_channels, 1, skipe_k],
                origin,
            )?,
            bias: require_f32(
                state,
                &format!("nets.{net_idx}._skip_conv_E.bias"),
                &[cfg.skip_channels],
                origin,
            )?,
        },
        end_conv_1: Conv2dParams {
            weight: require_f32(
                state,
                &format!("nets.{net_idx}._end_conv_1.weight"),
                &[cfg.end_channels, cfg.skip_channels, 1, 1],
                origin,
            )?,
            bias: require_f32(
                state,
                &format!("nets.{net_idx}._end_conv_1.bias"),
                &[cfg.end_channels],
                origin,
            )?,
        },
        end_conv_2,
        gp_layers,
        receptive_field: rf,
        config: cfg,
    })
}

pub(crate) fn insert_gp_params(net_idx: usize, gp: &GpModule, out: &mut NamedTensors) {
    for (li, layer) in gp.gp_layers.iter().enumerate() {
        for (name, inc) in [
            ("_filter_conv", &layer.filter_conv),
            ("_gate_conv", &layer.gate_conv),
        ] {
            for (ki, c) in inc.convs.iter().enumerate() {
                out.insert(
                    format!("nets.{net_idx}._gp_layers.{li}.{name}._time_conv.{ki}.weight"),
                    c.weight.clone(),
                );
                out.insert(
                    format!("nets.{net_idx}._gp_layers.{li}.{name}._time_conv.{ki}.bias"),
                    c.bias.clone(),
                );
            }
        }
        out.insert(
            format!("nets.{net_idx}._gp_layers.{li}._residual_conv.weight"),
            layer.residual_conv.weight.clone(),
        );
        out.insert(
            format!("nets.{net_idx}._gp_layers.{li}._residual_conv.bias"),
            layer.residual_conv.bias.clone(),
        );
        out.insert(
            format!("nets.{net_idx}._gp_layers.{li}._skip_conv.weight"),
            layer.skip_conv.weight.clone(),
        );
        out.insert(
            format!("nets.{net_idx}._gp_layers.{li}._skip_conv.bias"),
            layer.skip_conv.bias.clone(),
        );
        out.insert(
            format!("nets.{net_idx}._gp_layers.{li}._mixprop_conv1._mlp._mlp.weight"),
            layer.mixprop_conv1.weight.clone(),
        );
        out.insert(
            format!("nets.{net_idx}._gp_layers.{li}._mixprop_conv1._mlp._mlp.bias"),
            layer.mixprop_conv1.bias.clone(),
        );
        out.insert(
            format!("nets.{net_idx}._gp_layers.{li}._mixprop_conv2._mlp._mlp.weight"),
            layer.mixprop_conv2.weight.clone(),
        );
        out.insert(
            format!("nets.{net_idx}._gp_layers.{li}._mixprop_conv2._mlp._mlp.bias"),
            layer.mixprop_conv2.bias.clone(),
        );
        out.insert(
            format!("nets.{net_idx}._gp_layers.{li}._normalization._weight"),
            layer.norm.weight.clone(),
        );
        out.insert(
            format!("nets.{net_idx}._gp_layers.{li}._normalization._bias"),
            layer.norm.bias.clone(),
        );
    }
    out.insert(
        format!("nets.{net_idx}._start_conv.weight"),
        gp.start_conv.weight.clone(),
    );
    out.insert(
        format!("nets.{net_idx}._start_conv.bias"),
        gp.start_conv.bias.clone(),
    );
    out.insert(
        format!("nets.{net_idx}._skip_conv_0.weight"),
        gp.skip_conv_0.weight.clone(),
    );
    out.insert(
        format!("nets.{net_idx}._skip_conv_0.bias"),
        gp.skip_conv_0.bias.clone(),
    );
    out.insert(
        format!("nets.{net_idx}._skip_conv_E.weight"),
        gp.skip_conv_e.weight.clone(),
    );
    out.insert(
        format!("nets.{net_idx}._skip_conv_E.bias"),
        gp.skip_conv_e.bias.clone(),
    );
    out.insert(
        format!("nets.{net_idx}._end_conv_1.weight"),
        gp.end_conv_1.weight.clone(),
    );
    out.insert(
        format!("nets.{net_idx}._end_conv_1.bias"),
        gp.end_conv_1.bias.clone(),
    );
    if let Some(c2) = &gp.end_conv_2 {
        out.insert(
            format!("nets.{net_idx}._end_conv_2.weight"),
            c2.weight.clone(),
        );
        out.insert(format!("nets.{net_idx}._end_conv_2.bias"), c2.bias.clone());
    }
}

pub(crate) fn gp_configs_for_wavelet(
    seq_len: usize,
    pred_len: usize,
    n_points: usize,
    wavelet: &str,
    wavelet_j: usize,
    n_gnn_layer: usize,
    build_adj: bool,
    origin: &str,
) -> Result<(Vec<GpModuleConfig>, Vec<usize>), FrequencyError> {
    let l1 = compute_dwt_lengths(seq_len, wavelet, wavelet_j, WaveletMode::Symmetric, origin)?;
    let l2 = compute_dwt_lengths(
        seq_len + pred_len,
        wavelet,
        wavelet_j,
        WaveletMode::Symmetric,
        origin,
    )?;
    let mut configs = Vec::with_capacity(wavelet_j + 1);
    let mut out_dims = Vec::with_capacity(wavelet_j + 1);
    for i in 0..=wavelet_j {
        let out_dim = l2[i].checked_sub(l1[i]).ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::InvalidConfig,
                "pred_len",
                origin,
                "小波输出系数长度小于输入长度",
            )
        })?;
        out_dims.push(out_dim);
        configs.push(GpModuleConfig {
            num_nodes: n_points,
            seq_length: l1[i],
            out_dim,
            layers: n_gnn_layer,
            kernel_set: vec![2, 3, 6, 7],
            kernel_size: 7,
            dilation_exponential: 2,
            conv_channels: 32,
            residual_channels: 32,
            skip_channels: 64,
            end_channels: 128,
            in_dim: 1,
            gcn_depth: 2,
            propalpha: 0.05,
            build_adj,
        });
    }
    Ok((configs, out_dims))
}

#[derive(Debug)]
pub struct WaveForM {
    pub config: WaveForMConfig,
    pub dwt: Dwt1dForward,
    pub idwt: Dwt1dInverse,
    pub graph_constructor: GraphConstructor,
    pub nets: Vec<GpModule>,
    pub out_dims: Vec<usize>,
    pub projection_w: Tensor,
    pub projection_b: Tensor,
    last_adj_build_calls: AtomicUsize,
}

impl Clone for WaveForM {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            dwt: self.dwt.clone(),
            idwt: self.idwt.clone(),
            graph_constructor: self.graph_constructor.clone(),
            nets: self.nets.clone(),
            out_dims: self.out_dims.clone(),
            projection_w: self.projection_w.clone(),
            projection_b: self.projection_b.clone(),
            last_adj_build_calls: AtomicUsize::new(
                self.last_adj_build_calls.load(Ordering::Relaxed),
            ),
        }
    }
}

impl WaveForM {
    pub fn last_adj_build_calls(&self) -> usize {
        self.last_adj_build_calls.load(Ordering::Relaxed)
    }

    pub fn from_init_seed(cfg: WaveForMConfig, seed: u64) -> Result<Self, FrequencyError> {
        Self::from_init_spec(cfg, seed, &InitSpec::default())
    }

    pub fn from_init_spec(
        cfg: WaveForMConfig,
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
            !cfg.shared_adjacency,
            origin,
        )?;
        let mut params = NamedTensors::new();
        init_graph_params(spec, seed, cfg.n_points, cfg.node_dim, &mut params, origin)?;
        for (i, gc) in gp_cfgs.iter().enumerate() {
            for (k, shape) in gp_param_specs(i, gc) {
                params.insert(
                    k.clone(),
                    init_param_tensor(spec, seed, &k, &shape, false, &k, origin)?,
                );
            }
        }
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
        Self::from_state(cfg, &params, None)
    }

    pub fn from_state(
        cfg: WaveForMConfig,
        params: &NamedTensors,
        buffers: Option<&NamedTensors>,
    ) -> Result<Self, FrequencyError> {
        cfg.validate()?;
        let origin = cfg.model_id();
        let (gp_cfgs, out_dims) = gp_configs_for_wavelet(
            cfg.seq_len,
            cfg.pred_len,
            cfg.n_points,
            &cfg.wavelet,
            cfg.wavelet_j,
            cfg.n_gnn_layer,
            !cfg.shared_adjacency,
            origin,
        )?;
        let mut expected = BTreeSet::new();
        add_graph_param_keys(&mut expected);
        for (i, gc) in gp_cfgs.iter().enumerate() {
            for (k, _) in gp_param_specs(i, gc) {
                expected.insert(k);
            }
        }
        expected.insert("projection.weight".into());
        expected.insert("projection.bias".into());
        check_exact_keys(params, &expected, origin)?;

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
        Ok(Self {
            projection_w: require_f32(
                params,
                "projection.weight",
                &[cfg.c_out, cfg.n_points],
                origin,
            )?,
            projection_b: require_f32(params, "projection.bias", &[cfg.c_out], origin)?,
            config: cfg,
            dwt,
            idwt,
            graph_constructor: gc,
            nets,
            out_dims,
            last_adj_build_calls: AtomicUsize::new(0),
        })
    }

    pub fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        insert_graph_params(&self.graph_constructor, &mut out);
        for (i, net) in self.nets.iter().enumerate() {
            insert_gp_params(i, net, &mut out);
        }
        out.insert("projection.weight".into(), self.projection_w.clone());
        out.insert("projection.bias".into(), self.projection_b.clone());
        out
    }

    pub fn f32_buffers(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        let dev = &Device::Cpu;
        let origin = self.config.model_id();
        for (k, v) in [
            ("dwt.h0", &self.dwt.h0),
            ("dwt.h1", &self.dwt.h1),
            ("idwt.g0", &self.idwt.g0),
            ("idwt.g1", &self.idwt.g1),
        ] {
            if let Ok(t) = Tensor::from_vec(v.clone(), (1, 1, v.len()), dev) {
                out.insert(k.into(), t);
            } else {
                let _ = origin;
            }
        }
        out
    }

    pub fn graph_adj(&self, idx: &[usize]) -> Result<Tensor, FrequencyError> {
        self.graph_constructor
            .forward(idx)
            .map_err(|e| tensor_err(self.config.model_id(), "adj", e))
    }

    pub fn dwt_shapes(&self, x_enc: &Tensor) -> Result<Vec<Vec<usize>>, FrequencyError> {
        let in_dwt = x_enc
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(self.config.model_id(), "in_dwt", e))?;
        let (yl, yhs) = self
            .dwt
            .forward(&in_dwt)
            .map_err(|e| tensor_err(self.config.model_id(), "dwt", e))?;
        let mut shapes = Vec::with_capacity(yhs.len() + 1);
        shapes.push(yl.dims().to_vec());
        for h in yhs {
            shapes.push(h.dims().to_vec());
        }
        Ok(shapes)
    }

    pub fn mixprop_probe(&self, x: &Tensor, adj: &Tensor) -> Result<Tensor, FrequencyError> {
        self.nets[0].gp_layers[0]
            .mixprop_conv1
            .forward(x, adj)
            .map_err(|e| tensor_err(self.config.model_id(), "mixprop", e))
    }

    pub fn forward(&self, x_enc: &Tensor) -> Result<Tensor, FrequencyError> {
        let origin = self.config.model_id();
        let (batch, seq_len, nodes) = x_enc.dims3().map_err(|e| tensor_err(origin, "x_enc", e))?;
        if seq_len != self.config.seq_len || nodes != self.config.n_points {
            return Err(FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "x_enc",
                origin,
                format!(
                    "WaveForM 输入形状不符：期望 [B, {}, {}]，实际 [{batch}, {seq_len}, {nodes}]",
                    self.config.seq_len, self.config.n_points
                ),
            ));
        }
        let in_dwt = x_enc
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

        let idx: Vec<usize> = (0..self.config.n_points).collect();
        let shared_adj = if self.config.shared_adjacency {
            let a = self.graph_adj(&idx)?;
            self.last_adj_build_calls.store(1, Ordering::Relaxed);
            Some(a)
        } else {
            self.last_adj_build_calls
                .store(self.nets.len(), Ordering::Relaxed);
            None
        };

        let mut coefs_idwt = Vec::with_capacity(coefs.len());
        for (coef, net) in coefs.iter().zip(self.nets.iter()) {
            let ctx = coef
                .permute((0, 2, 1))
                .and_then(|t| t.unsqueeze(3))
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(origin, "coef_ctx", e))?;
            let new_c = net
                .forward(
                    &ctx,
                    shared_adj.as_ref(),
                    if self.config.shared_adjacency {
                        Some(&idx)
                    } else {
                        None
                    },
                    &self.graph_constructor,
                    !self.config.shared_adjacency,
                )
                .map_err(|e| tensor_err(origin, "gp_module", e))?;
            let new_c = new_c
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
        if out_len < self.config.pred_len {
            return Err(FrequencyError::new(
                FrequencyErrorKind::Tensor,
                "idwt",
                origin,
                format!(
                    "IDWT 输出长度 {out_len} 小于 pred_len {}",
                    self.config.pred_len
                ),
            ));
        }
        let tail = out_t
            .narrow(1, out_len - self.config.pred_len, self.config.pred_len)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "tail", e))?;
        linear_nd_f32(&tail, &self.projection_w, Some(&self.projection_b))
            .map_err(|e| tensor_err(origin, "projection", e))
    }
}

pub fn new_zero_dwt_check(wavelet: &str) -> Result<DType, FrequencyError> {
    let _ = wavelet_filters(wavelet).map_err(|e| tensor_err(WAVEFORM_ID, "wavelet", e))?;
    Ok(DType::F32)
}
