//! `WaFiNet` 与 `WaFiNetControlOnly` 模型实现，并导出供 `WaFiNetV2` 复用的共享子模块。

use std::collections::{BTreeMap, BTreeSet};

use candle_core::{D, Device, Tensor};
use its_nn::fusion::{
    BatchNorm1d, BatchNormState, Dwt1d, Dwt1dMode, FiLM, GroupNorm, LayerNorm,
    adaptive_avg_pool1d_1, adaptive_max_pool1d_1, conv1d_f32, conv1d_k1_f32, linear_nd_f32,
    softmax_last_dim, wafinet_v2_groups,
};
use its_nn::wavelet_filters::wavelet_filters;
use serde::{Deserialize, Serialize};

use super::{
    FusionError, FusionErrorKind, InitSpec, NamedTensors, WAFINET_CTRL_ID, WAFINET_ID,
    check_exact_i64_keys, check_exact_keys, init_param_tensor, require_f32, require_i64,
    tensor_err,
};

fn default_wavelet() -> String {
    "db4".into()
}
fn default_wavelet_mode() -> String {
    "symmetric".into()
}
fn default_tcn_layers() -> usize {
    2
}
fn default_kernel_sizes() -> Vec<usize> {
    vec![3, 5, 7]
}
fn default_mlp_layers() -> usize {
    2
}
fn default_pred_len() -> usize {
    1
}
fn default_output_features() -> usize {
    1
}
fn default_dropout() -> f64 {
    0.1
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaFiNetConfig {
    pub time_input_size: usize,
    pub quality_input_size: usize,
    #[serde(default = "default_output_features")]
    pub output_features: usize,
    pub hidden_size: usize,
    #[serde(default = "default_pred_len")]
    pub pred_len: usize,
    #[serde(default = "default_wavelet")]
    pub wavelet: String,
    #[serde(default = "default_wavelet_mode")]
    pub wavelet_mode: String,
    #[serde(default = "default_tcn_layers")]
    pub tcn_layers: usize,
    #[serde(default = "default_kernel_sizes")]
    pub kernel_sizes: Vec<usize>,
    #[serde(default = "default_mlp_layers")]
    pub mlp_layers: usize,
    #[serde(default = "default_dropout")]
    pub dropout: f64,
}

impl WaFiNetConfig {
    pub fn validate(&self, origin: &str) -> Result<(), FusionError> {
        validate_common_wafinet(
            self.time_input_size,
            self.quality_input_size,
            self.output_features,
            self.hidden_size,
            self.pred_len,
            &self.wavelet,
            &self.wavelet_mode,
            self.tcn_layers,
            &self.kernel_sizes,
            self.dropout,
            origin,
        )?;
        if self.mlp_layers == 0 {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "mlp_layers",
                origin,
                "mlp_layers 必须大于 0",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaFiNetControlOnlyConfig {
    pub time_input_size: usize,
    pub quality_input_size: usize,
    #[serde(default = "default_output_features")]
    pub output_features: usize,
    pub hidden_size: usize,
    #[serde(default = "default_pred_len")]
    pub pred_len: usize,
    #[serde(default = "default_wavelet")]
    pub wavelet: String,
    #[serde(default = "default_wavelet_mode")]
    pub wavelet_mode: String,
    #[serde(default = "default_tcn_layers")]
    pub tcn_layers: usize,
    #[serde(default = "default_kernel_sizes")]
    pub kernel_sizes: Vec<usize>,
    #[serde(default = "default_dropout")]
    pub dropout: f64,
}

impl WaFiNetControlOnlyConfig {
    pub fn validate(&self, origin: &str) -> Result<(), FusionError> {
        validate_common_wafinet(
            self.time_input_size,
            self.quality_input_size,
            self.output_features,
            self.hidden_size,
            self.pred_len,
            &self.wavelet,
            &self.wavelet_mode,
            self.tcn_layers,
            &self.kernel_sizes,
            self.dropout,
            origin,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_common_wafinet(
    time_input_size: usize,
    quality_input_size: usize,
    output_features: usize,
    hidden_size: usize,
    pred_len: usize,
    wavelet: &str,
    wavelet_mode: &str,
    tcn_layers: usize,
    kernel_sizes: &[usize],
    dropout: f64,
    origin: &str,
) -> Result<(), FusionError> {
    if time_input_size == 0
        || quality_input_size == 0
        || output_features == 0
        || hidden_size < 4
        || pred_len == 0
        || tcn_layers == 0
        || kernel_sizes.is_empty()
    {
        return Err(FusionError::new(
            FusionErrorKind::InvalidConfig,
            "config",
            origin,
            "维度、层数与卷积核列表须为正（hidden_size >= 4）",
        ));
    }
    if kernel_sizes.contains(&0) {
        return Err(FusionError::new(
            FusionErrorKind::InvalidConfig,
            "kernel_sizes",
            origin,
            "卷积核尺寸须为正",
        ));
    }
    if hidden_size / kernel_sizes.len() == 0 {
        return Err(FusionError::new(
            FusionErrorKind::InvalidConfig,
            "hidden_size",
            origin,
            "hidden_size 须至少等于分支数",
        ));
    }
    if !dropout.is_finite() || !(0.0..1.0).contains(&dropout) {
        return Err(FusionError::new(
            FusionErrorKind::InvalidConfig,
            "dropout",
            origin,
            "dropout 须在 [0, 1) 内",
        ));
    }
    if dropout > 0.0 {
        return Err(FusionError::new(
            FusionErrorKind::InvalidConfig,
            "dropout",
            origin,
            "当前 CPU 确定性实现仅支持 dropout == 0.0",
        ));
    }
    wavelet_filters(wavelet).map_err(|e| {
        FusionError::new(
            FusionErrorKind::InvalidConfig,
            "wavelet",
            origin,
            e.to_string(),
        )
    })?;
    Dwt1dMode::parse(wavelet_mode).map_err(|e| {
        FusionError::new(
            FusionErrorKind::InvalidConfig,
            "wavelet_mode",
            origin,
            e.to_string(),
        )
    })?;
    Ok(())
}

// ============================================================
// 共用子模块（供 WaFiNet、WaFiNetControlOnly、WaFiNetV2 复用）
// ============================================================

#[derive(Clone, Debug)]
pub(crate) struct WaveletEncoder1D {
    pub dwt: Dwt1d,
    pub proj_w: Tensor,
    pub proj_b: Tensor,
    pub layer_norm: LayerNorm,
}

impl WaveletEncoder1D {
    pub fn init(
        input_dim: usize,
        hidden_dim: usize,
        wavelet: &str,
        mode: Dwt1dMode,
        seed: u64,
        spec: &InitSpec,
        origin: &str,
    ) -> Result<Self, FusionError> {
        let dwt = Dwt1d::from_wavelet(wavelet, mode).map_err(|e| tensor_err(origin, "dwt", e))?;
        Ok(Self {
            dwt,
            proj_w: init_param_tensor(
                spec,
                seed,
                "wavelet_encoder.projection.weight",
                &[hidden_dim, input_dim * 2, 1],
                origin,
            )?,
            proj_b: init_param_tensor(
                spec,
                seed,
                "wavelet_encoder.projection.bias",
                &[hidden_dim],
                origin,
            )?,
            layer_norm: LayerNorm {
                weight: init_param_tensor(
                    spec,
                    seed,
                    "wavelet_encoder.layer_norm.weight",
                    &[hidden_dim],
                    origin,
                )?,
                bias: init_param_tensor(
                    spec,
                    seed,
                    "wavelet_encoder.layer_norm.bias",
                    &[hidden_dim],
                    origin,
                )?,
                eps: 1e-5,
            },
        })
    }

    pub fn from_state(
        input_dim: usize,
        hidden_dim: usize,
        wavelet: &str,
        mode: Dwt1dMode,
        params: &NamedTensors,
        f32_buf: &NamedTensors,
        origin: &str,
    ) -> Result<Self, FusionError> {
        let expected_flen = wavelet_filters(wavelet)
            .map_err(|e| {
                FusionError::new(
                    FusionErrorKind::InvalidConfig,
                    "wavelet",
                    origin,
                    e.to_string(),
                )
            })?
            .dec_lo
            .len();
        let lo_d = require_f32(
            f32_buf,
            "wavelet_encoder.dwt.lo_d",
            &[expected_flen],
            origin,
        )?;
        let hi_d = require_f32(
            f32_buf,
            "wavelet_encoder.dwt.hi_d",
            &[expected_flen],
            origin,
        )?;
        let dwt = Dwt1d::from_buffers(lo_d, hi_d, mode).map_err(|e| {
            FusionError::new(
                FusionErrorKind::IncompatibleCheckpoint,
                "wavelet_encoder.dwt",
                origin,
                e.to_string(),
            )
        })?;
        Ok(Self {
            dwt,
            proj_w: require_f32(
                params,
                "wavelet_encoder.projection.weight",
                &[hidden_dim, input_dim * 2, 1],
                origin,
            )?,
            proj_b: require_f32(
                params,
                "wavelet_encoder.projection.bias",
                &[hidden_dim],
                origin,
            )?,
            layer_norm: LayerNorm {
                weight: require_f32(
                    params,
                    "wavelet_encoder.layer_norm.weight",
                    &[hidden_dim],
                    origin,
                )?,
                bias: require_f32(
                    params,
                    "wavelet_encoder.layer_norm.bias",
                    &[hidden_dim],
                    origin,
                )?,
                eps: 1e-5,
            },
        })
    }

    pub fn collect_params(&self, out: &mut NamedTensors) {
        out.insert(
            "wavelet_encoder.projection.weight".into(),
            self.proj_w.clone(),
        );
        out.insert(
            "wavelet_encoder.projection.bias".into(),
            self.proj_b.clone(),
        );
        out.insert(
            "wavelet_encoder.layer_norm.weight".into(),
            self.layer_norm.weight.clone(),
        );
        out.insert(
            "wavelet_encoder.layer_norm.bias".into(),
            self.layer_norm.bias.clone(),
        );
    }

    pub fn collect_buffers(&self, out: &mut NamedTensors) {
        out.insert("wavelet_encoder.dwt.lo_d".into(), self.dwt.lo_d.clone());
        out.insert("wavelet_encoder.dwt.hi_d".into(), self.dwt.hi_d.clone());
    }

    pub fn forward(&self, x: &Tensor, origin: &str) -> Result<Tensor, FusionError> {
        let xt = x
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "wavelet_perm", e))?;
        let (x_low, x_high) = self
            .dwt
            .forward(&xt)
            .map_err(|e| tensor_err(origin, "dwt", e))?;
        let x_cat =
            Tensor::cat(&[&x_low, &x_high], 1).map_err(|e| tensor_err(origin, "wavelet_cat", e))?;
        let x_proj = conv1d_k1_f32(&x_cat, &self.proj_w, Some(&self.proj_b))
            .map_err(|e| tensor_err(origin, "wavelet_proj", e))?;
        let x_out = x_proj
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "wavelet_perm_out", e))?;
        self.layer_norm
            .forward(&x_out)
            .map_err(|e| tensor_err(origin, "wavelet_ln", e))
    }
}

#[derive(Clone, Debug)]
pub(crate) enum TcnNorm {
    Batch(BatchNorm1d),
    Group(GroupNorm),
}

#[derive(Clone, Debug)]
pub(crate) struct TcnStage {
    pub conv_key: String,
    pub norm_key: String,
    pub conv_w: Tensor,
    pub conv_b: Tensor,
    pub norm: TcnNorm,
    pub padding: usize,
    pub dilation: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct MultiScaleTcn {
    pub branches: Vec<Vec<TcnStage>>,
    pub fusion_w: Tensor,
    pub fusion_b: Tensor,
}

impl MultiScaleTcn {
    #[allow(clippy::too_many_arguments)]
    pub fn init(
        input_dim: usize,
        hidden_dim: usize,
        kernel_sizes: &[usize],
        num_layers: usize,
        norm_type: &str,
        seed: u64,
        spec: &InitSpec,
        origin: &str,
    ) -> Result<Self, FusionError> {
        let num_branches = kernel_sizes.len();
        let out_ch = hidden_dim / num_branches;
        let mut branches = Vec::with_capacity(num_branches);
        for (bi, &k) in kernel_sizes.iter().enumerate() {
            let mut stages = Vec::with_capacity(num_layers);
            let mut in_ch = input_dim;
            for i in 0..num_layers {
                let dilation = 1usize << i;
                let padding = (k - 1) * dilation / 2;
                let conv_idx = i * 4;
                let norm_idx = i * 4 + 1;
                let conv_key = format!("tcn.branches.{bi}.{conv_idx}");
                let norm_key = format!("tcn.branches.{bi}.{norm_idx}");
                let conv_w = init_param_tensor(
                    spec,
                    seed,
                    &format!("{conv_key}.weight"),
                    &[out_ch, in_ch, k],
                    origin,
                )?;
                let conv_b =
                    init_param_tensor(spec, seed, &format!("{conv_key}.bias"), &[out_ch], origin)?;
                let nw = init_param_tensor(
                    spec,
                    seed,
                    &format!("{norm_key}.weight"),
                    &[out_ch],
                    origin,
                )?;
                let nb =
                    init_param_tensor(spec, seed, &format!("{norm_key}.bias"), &[out_ch], origin)?;
                let norm = if norm_type == "batch" {
                    let rm = Tensor::zeros(out_ch, candle_core::DType::F32, &Device::Cpu)
                        .map_err(|e| tensor_err(origin, &norm_key, e))?;
                    let rv = Tensor::ones(out_ch, candle_core::DType::F32, &Device::Cpu)
                        .map_err(|e| tensor_err(origin, &norm_key, e))?;
                    TcnNorm::Batch(BatchNorm1d {
                        weight: nw,
                        bias: nb,
                        state: BatchNormState {
                            running_mean: rm,
                            running_var: rv,
                            num_batches_tracked: 0,
                        },
                        eps: 1e-5,
                        momentum: 0.1,
                    })
                } else {
                    let groups = wafinet_v2_groups(norm_type, out_ch).map_err(|e| {
                        FusionError::new(
                            FusionErrorKind::InvalidConfig,
                            "norm_type",
                            origin,
                            e.to_string(),
                        )
                    })?;
                    TcnNorm::Group(GroupNorm {
                        num_groups: groups,
                        num_channels: out_ch,
                        weight: nw,
                        bias: nb,
                        eps: 1e-5,
                    })
                };
                stages.push(TcnStage {
                    conv_key,
                    norm_key,
                    conv_w,
                    conv_b,
                    norm,
                    padding,
                    dilation,
                });
                in_ch = out_ch;
            }
            branches.push(stages);
        }
        let fusion_w = init_param_tensor(
            spec,
            seed,
            "tcn.fusion.weight",
            &[hidden_dim, out_ch * num_branches, 1],
            origin,
        )?;
        let fusion_b = init_param_tensor(spec, seed, "tcn.fusion.bias", &[hidden_dim], origin)?;
        Ok(Self {
            branches,
            fusion_w,
            fusion_b,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_state(
        input_dim: usize,
        hidden_dim: usize,
        kernel_sizes: &[usize],
        num_layers: usize,
        norm_type: &str,
        params: &NamedTensors,
        f32_buf: &NamedTensors,
        i64_buf: &BTreeMap<String, i64>,
        origin: &str,
    ) -> Result<Self, FusionError> {
        let num_branches = kernel_sizes.len();
        let out_ch = hidden_dim / num_branches;
        let mut branches = Vec::with_capacity(num_branches);
        for (bi, &k) in kernel_sizes.iter().enumerate() {
            let mut stages = Vec::with_capacity(num_layers);
            let mut in_ch = input_dim;
            for i in 0..num_layers {
                let dilation = 1usize << i;
                let padding = (k - 1) * dilation / 2;
                let conv_idx = i * 4;
                let norm_idx = i * 4 + 1;
                let conv_key = format!("tcn.branches.{bi}.{conv_idx}");
                let norm_key = format!("tcn.branches.{bi}.{norm_idx}");
                let conv_w = require_f32(
                    params,
                    &format!("{conv_key}.weight"),
                    &[out_ch, in_ch, k],
                    origin,
                )?;
                let conv_b = require_f32(params, &format!("{conv_key}.bias"), &[out_ch], origin)?;
                let nw = require_f32(params, &format!("{norm_key}.weight"), &[out_ch], origin)?;
                let nb = require_f32(params, &format!("{norm_key}.bias"), &[out_ch], origin)?;
                let norm = if norm_type == "batch" {
                    let rm = require_f32(
                        f32_buf,
                        &format!("{norm_key}.running_mean"),
                        &[out_ch],
                        origin,
                    )?;
                    let rv = require_f32(
                        f32_buf,
                        &format!("{norm_key}.running_var"),
                        &[out_ch],
                        origin,
                    )?;
                    let nbt =
                        require_i64(i64_buf, &format!("{norm_key}.num_batches_tracked"), origin)?;
                    TcnNorm::Batch(BatchNorm1d {
                        weight: nw,
                        bias: nb,
                        state: BatchNormState {
                            running_mean: rm,
                            running_var: rv,
                            num_batches_tracked: nbt,
                        },
                        eps: 1e-5,
                        momentum: 0.1,
                    })
                } else {
                    let groups = wafinet_v2_groups(norm_type, out_ch).map_err(|e| {
                        FusionError::new(
                            FusionErrorKind::InvalidConfig,
                            "norm_type",
                            origin,
                            e.to_string(),
                        )
                    })?;
                    TcnNorm::Group(GroupNorm {
                        num_groups: groups,
                        num_channels: out_ch,
                        weight: nw,
                        bias: nb,
                        eps: 1e-5,
                    })
                };
                stages.push(TcnStage {
                    conv_key,
                    norm_key,
                    conv_w,
                    conv_b,
                    norm,
                    padding,
                    dilation,
                });
                in_ch = out_ch;
            }
            branches.push(stages);
        }
        let fusion_w = require_f32(
            params,
            "tcn.fusion.weight",
            &[hidden_dim, out_ch * num_branches, 1],
            origin,
        )?;
        let fusion_b = require_f32(params, "tcn.fusion.bias", &[hidden_dim], origin)?;
        Ok(Self {
            branches,
            fusion_w,
            fusion_b,
        })
    }

    pub fn collect_params(&self, out: &mut NamedTensors) {
        for branch in &self.branches {
            for stage in branch {
                out.insert(format!("{}.weight", stage.conv_key), stage.conv_w.clone());
                out.insert(format!("{}.bias", stage.conv_key), stage.conv_b.clone());
                match &stage.norm {
                    TcnNorm::Batch(bn) => {
                        out.insert(format!("{}.weight", stage.norm_key), bn.weight.clone());
                        out.insert(format!("{}.bias", stage.norm_key), bn.bias.clone());
                    }
                    TcnNorm::Group(gn) => {
                        out.insert(format!("{}.weight", stage.norm_key), gn.weight.clone());
                        out.insert(format!("{}.bias", stage.norm_key), gn.bias.clone());
                    }
                }
            }
        }
        out.insert("tcn.fusion.weight".into(), self.fusion_w.clone());
        out.insert("tcn.fusion.bias".into(), self.fusion_b.clone());
    }

    pub fn collect_buffers(&self, f32_out: &mut NamedTensors, i64_out: &mut BTreeMap<String, i64>) {
        for branch in &self.branches {
            for stage in branch {
                if let TcnNorm::Batch(bn) = &stage.norm {
                    f32_out.insert(
                        format!("{}.running_mean", stage.norm_key),
                        bn.state.running_mean.clone(),
                    );
                    f32_out.insert(
                        format!("{}.running_var", stage.norm_key),
                        bn.state.running_var.clone(),
                    );
                    i64_out.insert(
                        format!("{}.num_batches_tracked", stage.norm_key),
                        bn.state.num_batches_tracked,
                    );
                }
            }
        }
    }

    pub fn forward(
        &mut self,
        x: &Tensor,
        train: bool,
        origin: &str,
    ) -> Result<Tensor, FusionError> {
        let xt = x
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "tcn_perm", e))?;
        let mut branch_outs = Vec::with_capacity(self.branches.len());
        for branch in &mut self.branches {
            let mut h = xt.clone();
            for stage in branch.iter_mut() {
                h = conv1d_f32(
                    &h,
                    &stage.conv_w,
                    Some(&stage.conv_b),
                    stage.padding,
                    stage.dilation,
                    1,
                )
                .map_err(|e| tensor_err(origin, &stage.conv_key, e))?;
                h = match &mut stage.norm {
                    TcnNorm::Batch(bn) => bn
                        .forward(&h, train)
                        .map_err(|e| tensor_err(origin, &stage.norm_key, e))?,
                    TcnNorm::Group(gn) => gn
                        .forward(&h)
                        .map_err(|e| tensor_err(origin, &stage.norm_key, e))?,
                };
                h = h.relu().map_err(|e| tensor_err(origin, "tcn_relu", e))?;
            }
            branch_outs.push(h);
        }
        let refs: Vec<&Tensor> = branch_outs.iter().collect();
        let cat = Tensor::cat(&refs, 1).map_err(|e| tensor_err(origin, "tcn_cat", e))?;
        let fused = conv1d_k1_f32(&cat, &self.fusion_w, Some(&self.fusion_b))
            .map_err(|e| tensor_err(origin, "tcn_fusion", e))?;
        fused
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "tcn_perm_out", e))
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ChannelAttention {
    pub w0: Tensor,
    pub b0: Tensor,
    pub w2: Tensor,
    pub b2: Tensor,
}

impl ChannelAttention {
    pub fn init(
        hidden_dim: usize,
        seed: u64,
        spec: &InitSpec,
        origin: &str,
    ) -> Result<Self, FusionError> {
        let reduced = (hidden_dim / 4).max(8);
        Ok(Self {
            w0: init_param_tensor(
                spec,
                seed,
                "channel_attention.fc.0.weight",
                &[reduced, hidden_dim * 2],
                origin,
            )?,
            b0: init_param_tensor(
                spec,
                seed,
                "channel_attention.fc.0.bias",
                &[reduced],
                origin,
            )?,
            w2: init_param_tensor(
                spec,
                seed,
                "channel_attention.fc.2.weight",
                &[hidden_dim, reduced],
                origin,
            )?,
            b2: init_param_tensor(
                spec,
                seed,
                "channel_attention.fc.2.bias",
                &[hidden_dim],
                origin,
            )?,
        })
    }

    pub fn from_state(
        hidden_dim: usize,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, FusionError> {
        let reduced = (hidden_dim / 4).max(8);
        Ok(Self {
            w0: require_f32(
                params,
                "channel_attention.fc.0.weight",
                &[reduced, hidden_dim * 2],
                origin,
            )?,
            b0: require_f32(params, "channel_attention.fc.0.bias", &[reduced], origin)?,
            w2: require_f32(
                params,
                "channel_attention.fc.2.weight",
                &[hidden_dim, reduced],
                origin,
            )?,
            b2: require_f32(params, "channel_attention.fc.2.bias", &[hidden_dim], origin)?,
        })
    }

    pub fn collect_params(&self, out: &mut NamedTensors) {
        out.insert("channel_attention.fc.0.weight".into(), self.w0.clone());
        out.insert("channel_attention.fc.0.bias".into(), self.b0.clone());
        out.insert("channel_attention.fc.2.weight".into(), self.w2.clone());
        out.insert("channel_attention.fc.2.bias".into(), self.b2.clone());
    }

    pub fn forward(&self, x: &Tensor, origin: &str) -> Result<(Tensor, Tensor), FusionError> {
        let xt = x
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(origin, "ca_perm", e))?;
        let avg = adaptive_avg_pool1d_1(&xt)
            .and_then(|t| t.squeeze(2))
            .map_err(|e| tensor_err(origin, "ca_avg", e))?;
        let max = adaptive_max_pool1d_1(&xt)
            .and_then(|t| t.squeeze(2))
            .map_err(|e| tensor_err(origin, "ca_max", e))?;
        let pooled = Tensor::cat(&[&avg, &max], 1).map_err(|e| tensor_err(origin, "ca_cat", e))?;
        let h = linear_nd_f32(&pooled, &self.w0, Some(&self.b0))
            .and_then(|t| t.relu())
            .and_then(|t| linear_nd_f32(&t, &self.w2, Some(&self.b2)))
            .map_err(|e| tensor_err(origin, "ca_fc", e))?;
        let weights =
            its_nn::fusion::sigmoid_f32(&h).map_err(|e| tensor_err(origin, "ca_sigmoid", e))?;
        let weighted = x
            .broadcast_mul(
                &weights
                    .unsqueeze(1)
                    .map_err(|e| tensor_err(origin, "ca_unsq", e))?,
            )
            .map_err(|e| tensor_err(origin, "ca_mul", e))?;
        Ok((weighted, weights))
    }
}

#[derive(Clone, Debug)]
pub(crate) struct MlpEncoder {
    pub layers: Vec<(String, Tensor, Tensor)>,
    pub layer_norm: LayerNorm,
}

impl MlpEncoder {
    pub fn init(
        input_dim: usize,
        hidden_dim: usize,
        num_layers: usize,
        seed: u64,
        spec: &InitSpec,
        origin: &str,
    ) -> Result<Self, FusionError> {
        let mut layers = Vec::with_capacity(num_layers);
        let mut in_dim = input_dim;
        for i in 0..num_layers {
            let prefix = format!("quality_encoder.mlp.{}", i * 3);
            let w = init_param_tensor(
                spec,
                seed,
                &format!("{prefix}.weight"),
                &[hidden_dim, in_dim],
                origin,
            )?;
            let b =
                init_param_tensor(spec, seed, &format!("{prefix}.bias"), &[hidden_dim], origin)?;
            layers.push((prefix, w, b));
            in_dim = hidden_dim;
        }
        Ok(Self {
            layers,
            layer_norm: LayerNorm {
                weight: init_param_tensor(
                    spec,
                    seed,
                    "quality_encoder.layer_norm.weight",
                    &[hidden_dim],
                    origin,
                )?,
                bias: init_param_tensor(
                    spec,
                    seed,
                    "quality_encoder.layer_norm.bias",
                    &[hidden_dim],
                    origin,
                )?,
                eps: 1e-5,
            },
        })
    }

    pub fn from_state(
        input_dim: usize,
        hidden_dim: usize,
        num_layers: usize,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, FusionError> {
        let mut layers = Vec::with_capacity(num_layers);
        let mut in_dim = input_dim;
        for i in 0..num_layers {
            let prefix = format!("quality_encoder.mlp.{}", i * 3);
            let w = require_f32(
                params,
                &format!("{prefix}.weight"),
                &[hidden_dim, in_dim],
                origin,
            )?;
            let b = require_f32(params, &format!("{prefix}.bias"), &[hidden_dim], origin)?;
            layers.push((prefix, w, b));
            in_dim = hidden_dim;
        }
        Ok(Self {
            layers,
            layer_norm: LayerNorm {
                weight: require_f32(
                    params,
                    "quality_encoder.layer_norm.weight",
                    &[hidden_dim],
                    origin,
                )?,
                bias: require_f32(
                    params,
                    "quality_encoder.layer_norm.bias",
                    &[hidden_dim],
                    origin,
                )?,
                eps: 1e-5,
            },
        })
    }

    pub fn collect_params(&self, out: &mut NamedTensors) {
        for (prefix, w, b) in &self.layers {
            out.insert(format!("{prefix}.weight"), w.clone());
            out.insert(format!("{prefix}.bias"), b.clone());
        }
        out.insert(
            "quality_encoder.layer_norm.weight".into(),
            self.layer_norm.weight.clone(),
        );
        out.insert(
            "quality_encoder.layer_norm.bias".into(),
            self.layer_norm.bias.clone(),
        );
    }

    pub fn forward(&self, x: &Tensor, origin: &str) -> Result<Tensor, FusionError> {
        let mut h = x.clone();
        for (prefix, w, b) in &self.layers {
            h = linear_nd_f32(&h, w, Some(b))
                .and_then(|t| t.relu())
                .map_err(|e| tensor_err(origin, prefix, e))?;
        }
        self.layer_norm
            .forward(&h)
            .map_err(|e| tensor_err(origin, "quality_encoder.layer_norm", e))
    }
}

pub(crate) fn init_film(
    cond_dim: usize,
    hidden_dim: usize,
    seed: u64,
    spec: &InitSpec,
    origin: &str,
) -> Result<FiLM, FusionError> {
    Ok(FiLM {
        cond_w0: init_param_tensor(
            spec,
            seed,
            "film_fusion.cond_mlp.0.weight",
            &[hidden_dim, cond_dim],
            origin,
        )?,
        cond_b0: init_param_tensor(
            spec,
            seed,
            "film_fusion.cond_mlp.0.bias",
            &[hidden_dim],
            origin,
        )?,
        cond_w3: init_param_tensor(
            spec,
            seed,
            "film_fusion.cond_mlp.3.weight",
            &[hidden_dim, hidden_dim],
            origin,
        )?,
        cond_b3: init_param_tensor(
            spec,
            seed,
            "film_fusion.cond_mlp.3.bias",
            &[hidden_dim],
            origin,
        )?,
        gamma_w: init_param_tensor(
            spec,
            seed,
            "film_fusion.gamma_proj.weight",
            &[hidden_dim, hidden_dim],
            origin,
        )?,
        gamma_b: init_param_tensor(
            spec,
            seed,
            "film_fusion.gamma_proj.bias",
            &[hidden_dim],
            origin,
        )?,
        beta_w: init_param_tensor(
            spec,
            seed,
            "film_fusion.beta_proj.weight",
            &[hidden_dim, hidden_dim],
            origin,
        )?,
        beta_b: init_param_tensor(
            spec,
            seed,
            "film_fusion.beta_proj.bias",
            &[hidden_dim],
            origin,
        )?,
        layer_norm: LayerNorm {
            weight: init_param_tensor(
                spec,
                seed,
                "film_fusion.layer_norm.weight",
                &[hidden_dim],
                origin,
            )?,
            bias: init_param_tensor(
                spec,
                seed,
                "film_fusion.layer_norm.bias",
                &[hidden_dim],
                origin,
            )?,
            eps: 1e-5,
        },
        use_residual: true,
    })
}

pub(crate) fn film_from_state(
    cond_dim: usize,
    hidden_dim: usize,
    params: &NamedTensors,
    origin: &str,
) -> Result<FiLM, FusionError> {
    Ok(FiLM {
        cond_w0: require_f32(
            params,
            "film_fusion.cond_mlp.0.weight",
            &[hidden_dim, cond_dim],
            origin,
        )?,
        cond_b0: require_f32(params, "film_fusion.cond_mlp.0.bias", &[hidden_dim], origin)?,
        cond_w3: require_f32(
            params,
            "film_fusion.cond_mlp.3.weight",
            &[hidden_dim, hidden_dim],
            origin,
        )?,
        cond_b3: require_f32(params, "film_fusion.cond_mlp.3.bias", &[hidden_dim], origin)?,
        gamma_w: require_f32(
            params,
            "film_fusion.gamma_proj.weight",
            &[hidden_dim, hidden_dim],
            origin,
        )?,
        gamma_b: require_f32(params, "film_fusion.gamma_proj.bias", &[hidden_dim], origin)?,
        beta_w: require_f32(
            params,
            "film_fusion.beta_proj.weight",
            &[hidden_dim, hidden_dim],
            origin,
        )?,
        beta_b: require_f32(params, "film_fusion.beta_proj.bias", &[hidden_dim], origin)?,
        layer_norm: LayerNorm {
            weight: require_f32(
                params,
                "film_fusion.layer_norm.weight",
                &[hidden_dim],
                origin,
            )?,
            bias: require_f32(params, "film_fusion.layer_norm.bias", &[hidden_dim], origin)?,
            eps: 1e-5,
        },
        use_residual: true,
    })
}

pub(crate) fn collect_film_params(film: &FiLM, out: &mut NamedTensors) {
    out.insert("film_fusion.cond_mlp.0.weight".into(), film.cond_w0.clone());
    out.insert("film_fusion.cond_mlp.0.bias".into(), film.cond_b0.clone());
    out.insert("film_fusion.cond_mlp.3.weight".into(), film.cond_w3.clone());
    out.insert("film_fusion.cond_mlp.3.bias".into(), film.cond_b3.clone());
    out.insert("film_fusion.gamma_proj.weight".into(), film.gamma_w.clone());
    out.insert("film_fusion.gamma_proj.bias".into(), film.gamma_b.clone());
    out.insert("film_fusion.beta_proj.weight".into(), film.beta_w.clone());
    out.insert("film_fusion.beta_proj.bias".into(), film.beta_b.clone());
    out.insert(
        "film_fusion.layer_norm.weight".into(),
        film.layer_norm.weight.clone(),
    );
    out.insert(
        "film_fusion.layer_norm.bias".into(),
        film.layer_norm.bias.clone(),
    );
}

#[derive(Clone, Debug)]
pub(crate) struct TemporalAttentionPooling {
    pub score_w: Tensor,
    pub score_b: Tensor,
    pub context_vector: Tensor,
}

impl TemporalAttentionPooling {
    pub fn init(
        hidden_dim: usize,
        seed: u64,
        spec: &InitSpec,
        origin: &str,
    ) -> Result<Self, FusionError> {
        Ok(Self {
            score_w: init_param_tensor(
                spec,
                seed,
                "temporal_pool.score_proj.weight",
                &[hidden_dim, hidden_dim],
                origin,
            )?,
            score_b: init_param_tensor(
                spec,
                seed,
                "temporal_pool.score_proj.bias",
                &[hidden_dim],
                origin,
            )?,
            context_vector: init_param_tensor(
                spec,
                seed,
                "temporal_pool.context_vector",
                &[hidden_dim],
                origin,
            )?,
        })
    }

    pub fn from_state(
        hidden_dim: usize,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, FusionError> {
        Ok(Self {
            score_w: require_f32(
                params,
                "temporal_pool.score_proj.weight",
                &[hidden_dim, hidden_dim],
                origin,
            )?,
            score_b: require_f32(
                params,
                "temporal_pool.score_proj.bias",
                &[hidden_dim],
                origin,
            )?,
            context_vector: require_f32(
                params,
                "temporal_pool.context_vector",
                &[hidden_dim],
                origin,
            )?,
        })
    }

    pub fn collect_params(&self, out: &mut NamedTensors) {
        out.insert(
            "temporal_pool.score_proj.weight".into(),
            self.score_w.clone(),
        );
        out.insert("temporal_pool.score_proj.bias".into(), self.score_b.clone());
        out.insert(
            "temporal_pool.context_vector".into(),
            self.context_vector.clone(),
        );
    }

    pub fn forward(&self, x: &Tensor, origin: &str) -> Result<(Tensor, Tensor), FusionError> {
        let scores = linear_nd_f32(x, &self.score_w, Some(&self.score_b))
            .and_then(|t| t.tanh())
            .map_err(|e| tensor_err(origin, "tp_scores", e))?;
        let (batch, seq_len, hidden_dim) = scores
            .dims3()
            .map_err(|e| tensor_err(origin, "tp_dims", e))?;
        let attn_scores = scores
            .reshape((batch * seq_len, hidden_dim))
            .and_then(|t| t.matmul(&self.context_vector.reshape((hidden_dim, 1))?))
            .and_then(|t| t.reshape((batch, seq_len)))
            .map_err(|e| tensor_err(origin, "tp_matmul", e))?;
        let attn_weights =
            softmax_last_dim(&attn_scores).map_err(|e| tensor_err(origin, "tp_softmax", e))?;
        let pooled = x
            .broadcast_mul(
                &attn_weights
                    .unsqueeze(2)
                    .map_err(|e| tensor_err(origin, "tp_unsq", e))?,
            )
            .and_then(|t| t.sum(1))
            .map_err(|e| tensor_err(origin, "tp_pool", e))?;
        Ok((pooled, attn_weights))
    }
}

#[derive(Clone, Debug)]
pub(crate) struct RegressionHead {
    pub pred_len: usize,
    pub output_features: usize,
    pub w0: Tensor,
    pub b0: Tensor,
    pub w3: Tensor,
    pub b3: Tensor,
    pub w6: Tensor,
    pub b6: Tensor,
}

impl RegressionHead {
    pub fn init(
        hidden_dim: usize,
        pred_len: usize,
        output_features: usize,
        seed: u64,
        spec: &InitSpec,
        origin: &str,
    ) -> Result<Self, FusionError> {
        let h1 = hidden_dim / 2;
        let h2 = hidden_dim / 4;
        let out_dim = pred_len * output_features;
        Ok(Self {
            pred_len,
            output_features,
            w0: init_param_tensor(
                spec,
                seed,
                "regression_head.fc.0.weight",
                &[h1, hidden_dim],
                origin,
            )?,
            b0: init_param_tensor(spec, seed, "regression_head.fc.0.bias", &[h1], origin)?,
            w3: init_param_tensor(spec, seed, "regression_head.fc.3.weight", &[h2, h1], origin)?,
            b3: init_param_tensor(spec, seed, "regression_head.fc.3.bias", &[h2], origin)?,
            w6: init_param_tensor(
                spec,
                seed,
                "regression_head.fc.6.weight",
                &[out_dim, h2],
                origin,
            )?,
            b6: init_param_tensor(spec, seed, "regression_head.fc.6.bias", &[out_dim], origin)?,
        })
    }

    pub fn from_state(
        hidden_dim: usize,
        pred_len: usize,
        output_features: usize,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Self, FusionError> {
        let h1 = hidden_dim / 2;
        let h2 = hidden_dim / 4;
        let out_dim = pred_len * output_features;
        Ok(Self {
            pred_len,
            output_features,
            w0: require_f32(
                params,
                "regression_head.fc.0.weight",
                &[h1, hidden_dim],
                origin,
            )?,
            b0: require_f32(params, "regression_head.fc.0.bias", &[h1], origin)?,
            w3: require_f32(params, "regression_head.fc.3.weight", &[h2, h1], origin)?,
            b3: require_f32(params, "regression_head.fc.3.bias", &[h2], origin)?,
            w6: require_f32(
                params,
                "regression_head.fc.6.weight",
                &[out_dim, h2],
                origin,
            )?,
            b6: require_f32(params, "regression_head.fc.6.bias", &[out_dim], origin)?,
        })
    }

    pub fn collect_params(&self, out: &mut NamedTensors) {
        out.insert("regression_head.fc.0.weight".into(), self.w0.clone());
        out.insert("regression_head.fc.0.bias".into(), self.b0.clone());
        out.insert("regression_head.fc.3.weight".into(), self.w3.clone());
        out.insert("regression_head.fc.3.bias".into(), self.b3.clone());
        out.insert("regression_head.fc.6.weight".into(), self.w6.clone());
        out.insert("regression_head.fc.6.bias".into(), self.b6.clone());
    }

    pub fn forward(&self, x: &Tensor, origin: &str) -> Result<Tensor, FusionError> {
        let h = linear_nd_f32(x, &self.w0, Some(&self.b0))
            .and_then(|t| t.relu())
            .and_then(|t| linear_nd_f32(&t, &self.w3, Some(&self.b3)))
            .and_then(|t| t.relu())
            .and_then(|t| linear_nd_f32(&t, &self.w6, Some(&self.b6)))
            .map_err(|e| tensor_err(origin, "regression_head", e))?;
        let batch = h.dim(0).map_err(|e| tensor_err(origin, "rh_b", e))?;
        h.reshape((batch, self.pred_len, self.output_features))
            .map_err(|e| tensor_err(origin, "rh_reshape", e))
    }
}

pub(crate) fn validate_wafinet_inputs(
    x_time: &Tensor,
    x_quality: Option<&Tensor>,
    time_input_size: usize,
    quality_input_size: usize,
    origin: &str,
) -> Result<usize, FusionError> {
    let (batch, seq_len, feat) = x_time.dims3().map_err(|_| {
        FusionError::new(
            FusionErrorKind::InvalidInput,
            "x_time",
            origin,
            "x_time 须为三维 [B, T, D_c]",
        )
    })?;
    if batch == 0 || seq_len == 0 || feat != time_input_size {
        return Err(FusionError::new(
            FusionErrorKind::InvalidInput,
            "x_time",
            origin,
            format!(
                "x_time 形状不符：期望 [B>0, T>0, {time_input_size}]，实际 {:?}",
                x_time.dims()
            ),
        ));
    }
    if let Some(q) = x_quality {
        let (qb, qd) = q.dims2().map_err(|_| {
            FusionError::new(
                FusionErrorKind::InvalidInput,
                "x_quality",
                origin,
                "x_quality 须为二维 [B, D_q]",
            )
        })?;
        if qb != batch || qd != quality_input_size {
            return Err(FusionError::new(
                FusionErrorKind::InvalidInput,
                "x_quality",
                origin,
                format!(
                    "x_quality 形状不符：期望 [{batch}, {quality_input_size}]，实际 {:?}",
                    q.dims()
                ),
            ));
        }
    }
    let _ = D::Minus1;
    Ok(batch)
}

// ============================================================
// WaFiNet
// ============================================================

#[derive(Clone, Debug)]
pub struct WaFiNet {
    pub config: WaFiNetConfig,
    wavelet_encoder: WaveletEncoder1D,
    tcn: MultiScaleTcn,
    channel_attention: ChannelAttention,
    quality_encoder: MlpEncoder,
    film_fusion: FiLM,
    temporal_pool: TemporalAttentionPooling,
    regression_head: RegressionHead,
}

impl WaFiNet {
    pub fn from_init_spec(
        config: WaFiNetConfig,
        seed: u64,
        spec: &InitSpec,
    ) -> Result<Self, FusionError> {
        config.validate(WAFINET_ID)?;
        let mode = Dwt1dMode::parse(&config.wavelet_mode).map_err(|e| {
            FusionError::new(
                FusionErrorKind::InvalidConfig,
                "wavelet_mode",
                WAFINET_ID,
                e.to_string(),
            )
        })?;
        Ok(Self {
            wavelet_encoder: WaveletEncoder1D::init(
                config.time_input_size,
                config.hidden_size,
                &config.wavelet,
                mode,
                seed,
                spec,
                WAFINET_ID,
            )?,
            tcn: MultiScaleTcn::init(
                config.hidden_size,
                config.hidden_size,
                &config.kernel_sizes,
                config.tcn_layers,
                "batch",
                seed,
                spec,
                WAFINET_ID,
            )?,
            channel_attention: ChannelAttention::init(config.hidden_size, seed, spec, WAFINET_ID)?,
            quality_encoder: MlpEncoder::init(
                config.quality_input_size,
                config.hidden_size,
                config.mlp_layers,
                seed,
                spec,
                WAFINET_ID,
            )?,
            film_fusion: init_film(
                config.hidden_size,
                config.hidden_size,
                seed,
                spec,
                WAFINET_ID,
            )?,
            temporal_pool: TemporalAttentionPooling::init(
                config.hidden_size,
                seed,
                spec,
                WAFINET_ID,
            )?,
            regression_head: RegressionHead::init(
                config.hidden_size,
                config.pred_len,
                config.output_features,
                seed,
                spec,
                WAFINET_ID,
            )?,
            config,
        })
    }

    pub fn from_state(
        config: WaFiNetConfig,
        params: &NamedTensors,
        f32_buf: &NamedTensors,
        i64_buf: &BTreeMap<String, i64>,
    ) -> Result<Self, FusionError> {
        config.validate(WAFINET_ID)?;
        let mode = Dwt1dMode::parse(&config.wavelet_mode).map_err(|e| {
            FusionError::new(
                FusionErrorKind::InvalidConfig,
                "wavelet_mode",
                WAFINET_ID,
                e.to_string(),
            )
        })?;
        let model = Self {
            wavelet_encoder: WaveletEncoder1D::from_state(
                config.time_input_size,
                config.hidden_size,
                &config.wavelet,
                mode,
                params,
                f32_buf,
                WAFINET_ID,
            )?,
            tcn: MultiScaleTcn::from_state(
                config.hidden_size,
                config.hidden_size,
                &config.kernel_sizes,
                config.tcn_layers,
                "batch",
                params,
                f32_buf,
                i64_buf,
                WAFINET_ID,
            )?,
            channel_attention: ChannelAttention::from_state(
                config.hidden_size,
                params,
                WAFINET_ID,
            )?,
            quality_encoder: MlpEncoder::from_state(
                config.quality_input_size,
                config.hidden_size,
                config.mlp_layers,
                params,
                WAFINET_ID,
            )?,
            film_fusion: film_from_state(
                config.hidden_size,
                config.hidden_size,
                params,
                WAFINET_ID,
            )?,
            temporal_pool: TemporalAttentionPooling::from_state(
                config.hidden_size,
                params,
                WAFINET_ID,
            )?,
            regression_head: RegressionHead::from_state(
                config.hidden_size,
                config.pred_len,
                config.output_features,
                params,
                WAFINET_ID,
            )?,
            config,
        };
        let exp_p: BTreeSet<String> = model.named_parameters().into_keys().collect();
        let exp_fb: BTreeSet<String> = model.f32_buffers().into_keys().collect();
        let exp_ib: BTreeSet<String> = model.i64_buffers().into_keys().collect();
        check_exact_keys(params, &exp_p, WAFINET_ID)?;
        check_exact_keys(f32_buf, &exp_fb, WAFINET_ID)?;
        check_exact_i64_keys(i64_buf, &exp_ib, WAFINET_ID)?;
        Ok(model)
    }

    pub fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        self.wavelet_encoder.collect_params(&mut out);
        self.tcn.collect_params(&mut out);
        self.channel_attention.collect_params(&mut out);
        self.quality_encoder.collect_params(&mut out);
        collect_film_params(&self.film_fusion, &mut out);
        self.temporal_pool.collect_params(&mut out);
        self.regression_head.collect_params(&mut out);
        out
    }

    pub fn f32_buffers(&self) -> NamedTensors {
        let mut f32_out = NamedTensors::new();
        let mut i64_out = BTreeMap::new();
        self.wavelet_encoder.collect_buffers(&mut f32_out);
        self.tcn.collect_buffers(&mut f32_out, &mut i64_out);
        f32_out
    }

    pub fn i64_buffers(&self) -> BTreeMap<String, i64> {
        let mut f32_out = NamedTensors::new();
        let mut i64_out = BTreeMap::new();
        self.tcn.collect_buffers(&mut f32_out, &mut i64_out);
        i64_out
    }

    pub fn modulation_params(&self, x_quality: &Tensor) -> Result<(Tensor, Tensor), FusionError> {
        let eq = self.quality_encoder.forward(x_quality, WAFINET_ID)?;
        self.film_fusion
            .modulation_params(&eq)
            .map_err(|e| tensor_err(WAFINET_ID, "film_fusion", e))
    }

    pub fn forward_with_attn(
        &mut self,
        x_time: &Tensor,
        x_quality: &Tensor,
        train: bool,
    ) -> Result<(Tensor, Tensor, Tensor), FusionError> {
        validate_wafinet_inputs(
            x_time,
            Some(x_quality),
            self.config.time_input_size,
            self.config.quality_input_size,
            WAFINET_ID,
        )?;
        let x_w = self.wavelet_encoder.forward(x_time, WAFINET_ID)?;
        let x_t = self.tcn.forward(&x_w, train, WAFINET_ID)?;
        let (x_c, ch_attn) = self.channel_attention.forward(&x_t, WAFINET_ID)?;
        let e_q = self.quality_encoder.forward(x_quality, WAFINET_ID)?;
        let x_f = self
            .film_fusion
            .forward(&x_c, &e_q)
            .map_err(|e| tensor_err(WAFINET_ID, "film_fusion", e))?;
        let (z, t_attn) = self.temporal_pool.forward(&x_f, WAFINET_ID)?;
        let pred = self.regression_head.forward(&z, WAFINET_ID)?;
        Ok((pred, t_attn, ch_attn))
    }

    pub fn forward(
        &mut self,
        x_time: &Tensor,
        x_quality: &Tensor,
        train: bool,
    ) -> Result<Tensor, FusionError> {
        Ok(self.forward_with_attn(x_time, x_quality, train)?.0)
    }
}

// ============================================================
// WaFiNetControlOnly
// ============================================================

#[derive(Clone, Debug)]
pub struct WaFiNetControlOnly {
    pub config: WaFiNetControlOnlyConfig,
    wavelet_encoder: WaveletEncoder1D,
    tcn: MultiScaleTcn,
    channel_attention: ChannelAttention,
    temporal_pool: TemporalAttentionPooling,
    regression_head: RegressionHead,
}

impl WaFiNetControlOnly {
    pub fn from_init_spec(
        config: WaFiNetControlOnlyConfig,
        seed: u64,
        spec: &InitSpec,
    ) -> Result<Self, FusionError> {
        config.validate(WAFINET_CTRL_ID)?;
        let mode = Dwt1dMode::parse(&config.wavelet_mode).map_err(|e| {
            FusionError::new(
                FusionErrorKind::InvalidConfig,
                "wavelet_mode",
                WAFINET_CTRL_ID,
                e.to_string(),
            )
        })?;
        Ok(Self {
            wavelet_encoder: WaveletEncoder1D::init(
                config.time_input_size,
                config.hidden_size,
                &config.wavelet,
                mode,
                seed,
                spec,
                WAFINET_CTRL_ID,
            )?,
            tcn: MultiScaleTcn::init(
                config.hidden_size,
                config.hidden_size,
                &config.kernel_sizes,
                config.tcn_layers,
                "batch",
                seed,
                spec,
                WAFINET_CTRL_ID,
            )?,
            channel_attention: ChannelAttention::init(
                config.hidden_size,
                seed,
                spec,
                WAFINET_CTRL_ID,
            )?,
            temporal_pool: TemporalAttentionPooling::init(
                config.hidden_size,
                seed,
                spec,
                WAFINET_CTRL_ID,
            )?,
            regression_head: RegressionHead::init(
                config.hidden_size,
                config.pred_len,
                config.output_features,
                seed,
                spec,
                WAFINET_CTRL_ID,
            )?,
            config,
        })
    }

    pub fn from_state(
        config: WaFiNetControlOnlyConfig,
        params: &NamedTensors,
        f32_buf: &NamedTensors,
        i64_buf: &BTreeMap<String, i64>,
    ) -> Result<Self, FusionError> {
        config.validate(WAFINET_CTRL_ID)?;
        let mode = Dwt1dMode::parse(&config.wavelet_mode).map_err(|e| {
            FusionError::new(
                FusionErrorKind::InvalidConfig,
                "wavelet_mode",
                WAFINET_CTRL_ID,
                e.to_string(),
            )
        })?;
        let model = Self {
            wavelet_encoder: WaveletEncoder1D::from_state(
                config.time_input_size,
                config.hidden_size,
                &config.wavelet,
                mode,
                params,
                f32_buf,
                WAFINET_CTRL_ID,
            )?,
            tcn: MultiScaleTcn::from_state(
                config.hidden_size,
                config.hidden_size,
                &config.kernel_sizes,
                config.tcn_layers,
                "batch",
                params,
                f32_buf,
                i64_buf,
                WAFINET_CTRL_ID,
            )?,
            channel_attention: ChannelAttention::from_state(
                config.hidden_size,
                params,
                WAFINET_CTRL_ID,
            )?,
            temporal_pool: TemporalAttentionPooling::from_state(
                config.hidden_size,
                params,
                WAFINET_CTRL_ID,
            )?,
            regression_head: RegressionHead::from_state(
                config.hidden_size,
                config.pred_len,
                config.output_features,
                params,
                WAFINET_CTRL_ID,
            )?,
            config,
        };
        let exp_p: BTreeSet<String> = model.named_parameters().into_keys().collect();
        let exp_fb: BTreeSet<String> = model.f32_buffers().into_keys().collect();
        let exp_ib: BTreeSet<String> = model.i64_buffers().into_keys().collect();
        check_exact_keys(params, &exp_p, WAFINET_CTRL_ID)?;
        check_exact_keys(f32_buf, &exp_fb, WAFINET_CTRL_ID)?;
        check_exact_i64_keys(i64_buf, &exp_ib, WAFINET_CTRL_ID)?;
        Ok(model)
    }

    pub fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        self.wavelet_encoder.collect_params(&mut out);
        self.tcn.collect_params(&mut out);
        self.channel_attention.collect_params(&mut out);
        self.temporal_pool.collect_params(&mut out);
        self.regression_head.collect_params(&mut out);
        out
    }

    pub fn f32_buffers(&self) -> NamedTensors {
        let mut f32_out = NamedTensors::new();
        let mut i64_out = BTreeMap::new();
        self.wavelet_encoder.collect_buffers(&mut f32_out);
        self.tcn.collect_buffers(&mut f32_out, &mut i64_out);
        f32_out
    }

    pub fn i64_buffers(&self) -> BTreeMap<String, i64> {
        let mut f32_out = NamedTensors::new();
        let mut i64_out = BTreeMap::new();
        self.tcn.collect_buffers(&mut f32_out, &mut i64_out);
        i64_out
    }

    /// 显式忽略 `x_quality` 占位输入，仅使用 `x_time` 执行控制分支预测。
    pub fn forward(
        &mut self,
        x_time: &Tensor,
        _x_quality: Option<&Tensor>,
        train: bool,
    ) -> Result<Tensor, FusionError> {
        validate_wafinet_inputs(
            x_time,
            None,
            self.config.time_input_size,
            self.config.quality_input_size,
            WAFINET_CTRL_ID,
        )?;
        let x_w = self.wavelet_encoder.forward(x_time, WAFINET_CTRL_ID)?;
        let x_t = self.tcn.forward(&x_w, train, WAFINET_CTRL_ID)?;
        let (x_c, _) = self.channel_attention.forward(&x_t, WAFINET_CTRL_ID)?;
        let (z, _) = self.temporal_pool.forward(&x_c, WAFINET_CTRL_ID)?;
        self.regression_head.forward(&z, WAFINET_CTRL_ID)
    }
}
