//! `WaFiNetV2` 模型实现（B1 归一化替换、B2 质量残差锚、B3 窗口级 RevIN 去漂移）。

use std::collections::{BTreeMap, BTreeSet};

use candle_core::Tensor;
use its_nn::fusion::{Dwt1dMode, FiLM, LayerNorm, linear_nd_f32};
use serde::{Deserialize, Serialize};

use super::wafinet::{
    ChannelAttention, MlpEncoder, MultiScaleTcn, RegressionHead, TemporalAttentionPooling,
    WaveletEncoder1D, collect_film_params, film_from_state, init_film, validate_common_wafinet,
    validate_wafinet_inputs,
};
use super::{
    FusionError, FusionErrorKind, InitSpec, NamedTensors, WAFINET_V2_ID, check_exact_i64_keys,
    check_exact_keys, init_param_tensor, require_f32, tensor_err,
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
fn default_norm_type() -> String {
    "group".into()
}
fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaFiNetV2Config {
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
    #[serde(default = "default_norm_type")]
    pub norm_type: String,
    #[serde(default = "default_true")]
    pub use_quality_anchor: bool,
    #[serde(default = "default_true")]
    pub use_window_revin: bool,
}

impl WaFiNetV2Config {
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
        if !matches!(self.norm_type.as_str(), "batch" | "group" | "layer") {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "norm_type",
                origin,
                format!(
                    "未知 norm_type: {:?}, 可选 batch/group/layer",
                    self.norm_type
                ),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct WaFiNetV2 {
    pub config: WaFiNetV2Config,
    wavelet_encoder: WaveletEncoder1D,
    tcn: MultiScaleTcn,
    channel_attention: ChannelAttention,
    stats_proj: Option<(Tensor, Tensor)>,
    quality_encoder: MlpEncoder,
    film_fusion: FiLM,
    temporal_pool: TemporalAttentionPooling,
    anchor: Option<(Tensor, Tensor, LayerNorm)>,
    regression_head: RegressionHead,
}

impl WaFiNetV2 {
    const REVIN_EPS: f64 = 1e-5;

    pub fn from_init_spec(
        config: WaFiNetV2Config,
        seed: u64,
        spec: &InitSpec,
    ) -> Result<Self, FusionError> {
        config.validate(WAFINET_V2_ID)?;
        let mode = Dwt1dMode::parse(&config.wavelet_mode).map_err(|e| {
            FusionError::new(
                FusionErrorKind::InvalidConfig,
                "wavelet_mode",
                WAFINET_V2_ID,
                e.to_string(),
            )
        })?;
        let mut quality_in_dim = config.quality_input_size;
        let stats_proj = if config.use_window_revin {
            let stats_dim = config.hidden_size / 2;
            quality_in_dim += stats_dim;
            Some((
                init_param_tensor(
                    spec,
                    seed,
                    "stats_proj.weight",
                    &[stats_dim, 2 * config.time_input_size],
                    WAFINET_V2_ID,
                )?,
                init_param_tensor(spec, seed, "stats_proj.bias", &[stats_dim], WAFINET_V2_ID)?,
            ))
        } else {
            None
        };
        let anchor = if config.use_quality_anchor {
            Some((
                init_param_tensor(
                    spec,
                    seed,
                    "anchor_proj.weight",
                    &[config.hidden_size, 2 * config.hidden_size],
                    WAFINET_V2_ID,
                )?,
                init_param_tensor(
                    spec,
                    seed,
                    "anchor_proj.bias",
                    &[config.hidden_size],
                    WAFINET_V2_ID,
                )?,
                LayerNorm {
                    weight: init_param_tensor(
                        spec,
                        seed,
                        "anchor_norm.weight",
                        &[config.hidden_size],
                        WAFINET_V2_ID,
                    )?,
                    bias: init_param_tensor(
                        spec,
                        seed,
                        "anchor_norm.bias",
                        &[config.hidden_size],
                        WAFINET_V2_ID,
                    )?,
                    eps: 1e-5,
                },
            ))
        } else {
            None
        };
        Ok(Self {
            wavelet_encoder: WaveletEncoder1D::init(
                config.time_input_size,
                config.hidden_size,
                &config.wavelet,
                mode,
                seed,
                spec,
                WAFINET_V2_ID,
            )?,
            tcn: MultiScaleTcn::init(
                config.hidden_size,
                config.hidden_size,
                &config.kernel_sizes,
                config.tcn_layers,
                &config.norm_type,
                seed,
                spec,
                WAFINET_V2_ID,
            )?,
            channel_attention: ChannelAttention::init(
                config.hidden_size,
                seed,
                spec,
                WAFINET_V2_ID,
            )?,
            stats_proj,
            quality_encoder: MlpEncoder::init(
                quality_in_dim,
                config.hidden_size,
                config.mlp_layers,
                seed,
                spec,
                WAFINET_V2_ID,
            )?,
            film_fusion: init_film(
                config.hidden_size,
                config.hidden_size,
                seed,
                spec,
                WAFINET_V2_ID,
            )?,
            temporal_pool: TemporalAttentionPooling::init(
                config.hidden_size,
                seed,
                spec,
                WAFINET_V2_ID,
            )?,
            anchor,
            regression_head: RegressionHead::init(
                config.hidden_size,
                config.pred_len,
                config.output_features,
                seed,
                spec,
                WAFINET_V2_ID,
            )?,
            config,
        })
    }

    pub fn from_state(
        config: WaFiNetV2Config,
        params: &NamedTensors,
        f32_buf: &NamedTensors,
        i64_buf: &BTreeMap<String, i64>,
    ) -> Result<Self, FusionError> {
        config.validate(WAFINET_V2_ID)?;
        let mode = Dwt1dMode::parse(&config.wavelet_mode).map_err(|e| {
            FusionError::new(
                FusionErrorKind::InvalidConfig,
                "wavelet_mode",
                WAFINET_V2_ID,
                e.to_string(),
            )
        })?;
        let mut quality_in_dim = config.quality_input_size;
        let stats_proj = if config.use_window_revin {
            let stats_dim = config.hidden_size / 2;
            quality_in_dim += stats_dim;
            Some((
                require_f32(
                    params,
                    "stats_proj.weight",
                    &[stats_dim, 2 * config.time_input_size],
                    WAFINET_V2_ID,
                )?,
                require_f32(params, "stats_proj.bias", &[stats_dim], WAFINET_V2_ID)?,
            ))
        } else {
            None
        };
        let anchor = if config.use_quality_anchor {
            Some((
                require_f32(
                    params,
                    "anchor_proj.weight",
                    &[config.hidden_size, 2 * config.hidden_size],
                    WAFINET_V2_ID,
                )?,
                require_f32(
                    params,
                    "anchor_proj.bias",
                    &[config.hidden_size],
                    WAFINET_V2_ID,
                )?,
                LayerNorm {
                    weight: require_f32(
                        params,
                        "anchor_norm.weight",
                        &[config.hidden_size],
                        WAFINET_V2_ID,
                    )?,
                    bias: require_f32(
                        params,
                        "anchor_norm.bias",
                        &[config.hidden_size],
                        WAFINET_V2_ID,
                    )?,
                    eps: 1e-5,
                },
            ))
        } else {
            None
        };
        let model = Self {
            wavelet_encoder: WaveletEncoder1D::from_state(
                config.time_input_size,
                config.hidden_size,
                &config.wavelet,
                mode,
                params,
                f32_buf,
                WAFINET_V2_ID,
            )?,
            tcn: MultiScaleTcn::from_state(
                config.hidden_size,
                config.hidden_size,
                &config.kernel_sizes,
                config.tcn_layers,
                &config.norm_type,
                params,
                f32_buf,
                i64_buf,
                WAFINET_V2_ID,
            )?,
            channel_attention: ChannelAttention::from_state(
                config.hidden_size,
                params,
                WAFINET_V2_ID,
            )?,
            stats_proj,
            quality_encoder: MlpEncoder::from_state(
                quality_in_dim,
                config.hidden_size,
                config.mlp_layers,
                params,
                WAFINET_V2_ID,
            )?,
            film_fusion: film_from_state(
                config.hidden_size,
                config.hidden_size,
                params,
                WAFINET_V2_ID,
            )?,
            temporal_pool: TemporalAttentionPooling::from_state(
                config.hidden_size,
                params,
                WAFINET_V2_ID,
            )?,
            anchor,
            regression_head: RegressionHead::from_state(
                config.hidden_size,
                config.pred_len,
                config.output_features,
                params,
                WAFINET_V2_ID,
            )?,
            config,
        };
        let exp_p: BTreeSet<String> = model.named_parameters().into_keys().collect();
        let exp_fb: BTreeSet<String> = model.f32_buffers().into_keys().collect();
        let exp_ib: BTreeSet<String> = model.i64_buffers().into_keys().collect();
        check_exact_keys(params, &exp_p, WAFINET_V2_ID)?;
        check_exact_keys(f32_buf, &exp_fb, WAFINET_V2_ID)?;
        check_exact_i64_keys(i64_buf, &exp_ib, WAFINET_V2_ID)?;
        Ok(model)
    }

    pub fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        self.wavelet_encoder.collect_params(&mut out);
        self.tcn.collect_params(&mut out);
        self.channel_attention.collect_params(&mut out);
        if let Some((w, b)) = &self.stats_proj {
            out.insert("stats_proj.weight".into(), w.clone());
            out.insert("stats_proj.bias".into(), b.clone());
        }
        self.quality_encoder.collect_params(&mut out);
        collect_film_params(&self.film_fusion, &mut out);
        self.temporal_pool.collect_params(&mut out);
        if let Some((aw, ab, aln)) = &self.anchor {
            out.insert("anchor_proj.weight".into(), aw.clone());
            out.insert("anchor_proj.bias".into(), ab.clone());
            out.insert("anchor_norm.weight".into(), aln.weight.clone());
            out.insert("anchor_norm.bias".into(), aln.bias.clone());
        }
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
            WAFINET_V2_ID,
        )?;
        let (x_time_in, x_qual_in) = if let Some((sw, sb)) = &self.stats_proj {
            let mu = x_time
                .mean_keepdim(1)
                .map_err(|e| tensor_err(WAFINET_V2_ID, "revin_mu", e))?;
            let diff = x_time
                .broadcast_sub(&mu)
                .map_err(|e| tensor_err(WAFINET_V2_ID, "revin_diff", e))?;
            let var = diff
                .sqr()
                .and_then(|t| t.mean_keepdim(1))
                .map_err(|e| tensor_err(WAFINET_V2_ID, "revin_var", e))?;
            let sigma = var
                .sqrt()
                .map_err(|e| tensor_err(WAFINET_V2_ID, "revin_sigma", e))?;
            let x_norm = diff
                .broadcast_div(
                    &sigma
                        .affine(1.0, Self::REVIN_EPS)
                        .map_err(|e| tensor_err(WAFINET_V2_ID, "revin_denom", e))?,
                )
                .map_err(|e| tensor_err(WAFINET_V2_ID, "revin_div", e))?;
            let mu_sq = mu
                .squeeze(1)
                .map_err(|e| tensor_err(WAFINET_V2_ID, "revin_mu_sq", e))?;
            let sig_sq = sigma
                .squeeze(1)
                .map_err(|e| tensor_err(WAFINET_V2_ID, "revin_sig_sq", e))?;
            let stats = Tensor::cat(&[&mu_sq, &sig_sq], 1)
                .map_err(|e| tensor_err(WAFINET_V2_ID, "revin_stats", e))?;
            let stats_emb = linear_nd_f32(&stats, sw, Some(sb))
                .map_err(|e| tensor_err(WAFINET_V2_ID, "stats_proj", e))?;
            let q_cat = Tensor::cat(&[x_quality, &stats_emb], 1)
                .map_err(|e| tensor_err(WAFINET_V2_ID, "revin_q_cat", e))?;
            (x_norm, q_cat)
        } else {
            (x_time.clone(), x_quality.clone())
        };

        let x_w = self.wavelet_encoder.forward(&x_time_in, WAFINET_V2_ID)?;
        let x_t = self.tcn.forward(&x_w, train, WAFINET_V2_ID)?;
        let (x_c, ch_attn) = self.channel_attention.forward(&x_t, WAFINET_V2_ID)?;
        let e_q = self.quality_encoder.forward(&x_qual_in, WAFINET_V2_ID)?;
        let x_f = self
            .film_fusion
            .forward(&x_c, &e_q)
            .map_err(|e| tensor_err(WAFINET_V2_ID, "film_fusion", e))?;
        let (mut z, t_attn) = self.temporal_pool.forward(&x_f, WAFINET_V2_ID)?;
        if let Some((aw, ab, aln)) = &self.anchor {
            let zq = Tensor::cat(&[&z, &e_q], 1)
                .map_err(|e| tensor_err(WAFINET_V2_ID, "anchor_cat", e))?;
            let proj = linear_nd_f32(&zq, aw, Some(ab))
                .and_then(|t| t.add(&e_q))
                .map_err(|e| tensor_err(WAFINET_V2_ID, "anchor_proj", e))?;
            z = aln
                .forward(&proj)
                .map_err(|e| tensor_err(WAFINET_V2_ID, "anchor_norm", e))?;
        }
        let pred = self.regression_head.forward(&z, WAFINET_V2_ID)?;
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
