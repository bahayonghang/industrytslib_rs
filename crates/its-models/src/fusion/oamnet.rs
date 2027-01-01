//! `time_series:fusion:OAMNet` 模型实现（精确匹配上游 `fusionmodel/OAMNet.py`）。

use std::collections::BTreeSet;

use candle_core::{D, DType, Tensor};
use its_nn::fusion::{
    GroupNorm, LayerNorm, MultiheadSelfAttention, conv1d_f32, conv1d_k1_f32, l2_normalize_last_dim,
    linear_nd_f32, sigmoid_f32, softplus_f32,
};
use serde::{Deserialize, Serialize};

use super::{
    FusionError, FusionErrorKind, InitSpec, NamedTensors, OAMNET_ID, check_exact_keys,
    init_param_tensor, require_f32, tensor_err,
};

fn default_d_model() -> usize {
    64
}
fn default_n_heads() -> usize {
    4
}
fn default_d_ff() -> usize {
    128
}
fn default_encoder_layers() -> usize {
    1
}
fn default_dropout() -> f64 {
    0.1
}
fn default_max_age() -> f64 {
    180.0
}
fn default_fusion_strategy() -> String {
    "oam".into()
}
fn default_true() -> bool {
    true
}
fn default_bilinear_rank() -> usize {
    16
}
fn default_shortcut() -> String {
    "none".into()
}
fn default_head_strategy() -> String {
    "residual".into()
}
fn default_temporal_mixer() -> String {
    "none".into()
}
fn default_temporal_hidden_dim() -> usize {
    32
}
fn default_temporal_heads() -> usize {
    4
}
fn default_overlap_source() -> String {
    "fused".into()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OAMNetConfig {
    pub seq_len: usize,
    pub control_dim: usize,
    pub quality_dim: usize,
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    #[serde(default = "default_n_heads")]
    pub n_heads: usize,
    #[serde(default = "default_d_ff")]
    pub d_ff: usize,
    #[serde(default = "default_encoder_layers")]
    pub encoder_layers: usize,
    #[serde(default = "default_dropout")]
    pub dropout: f64,
    #[serde(default = "default_max_age")]
    pub max_quality_age_minutes: f64,
    #[serde(default = "default_fusion_strategy")]
    pub fusion_strategy: String,
    #[serde(default = "default_true")]
    pub reliability_weighting: bool,
    #[serde(default = "default_bilinear_rank")]
    pub bilinear_rank: usize,
    #[serde(default = "default_shortcut")]
    pub quality_residual_shortcut: String,
    #[serde(default = "default_head_strategy")]
    pub prediction_head_strategy: String,
    #[serde(default = "default_temporal_mixer")]
    pub temporal_mixer: String,
    #[serde(default = "default_temporal_hidden_dim")]
    pub temporal_hidden_dim: usize,
    #[serde(default = "default_temporal_heads")]
    pub temporal_heads: usize,
    #[serde(default)]
    pub window_level_shape: bool,
    #[serde(default)]
    pub target_history_quality_index: Option<usize>,
    #[serde(default = "default_overlap_source")]
    pub state_overlap_projection_source: String,
}

impl OAMNetConfig {
    pub fn resolved_history_idx(&self) -> usize {
        self.target_history_quality_index
            .unwrap_or_else(|| self.quality_dim.saturating_sub(1))
    }

    pub fn validate(&self, origin: &str) -> Result<(), FusionError> {
        if self.seq_len == 0 || self.control_dim == 0 || self.quality_dim == 0 {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "config",
                origin,
                "seq_len, control_dim, and quality_dim must be positive",
            ));
        }
        if self.d_model == 0 || self.n_heads == 0 || self.d_model % self.n_heads != 0 {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "d_model",
                origin,
                "d_model must be positive and divisible by n_heads",
            ));
        }
        if self.d_ff == 0 {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "d_ff",
                origin,
                "d_ff must be positive",
            ));
        }
        if self.encoder_layers != 1 && self.encoder_layers != 2 {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "encoder_layers",
                origin,
                "encoder_layers must be 1 or 2",
            ));
        }
        if !self.max_quality_age_minutes.is_finite()
            || self.max_quality_age_minutes <= 0.0
            || !(self.max_quality_age_minutes as f32).is_finite()
            || (self.max_quality_age_minutes as f32) <= 0.0
        {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "max_quality_age_minutes",
                origin,
                "max_quality_age_minutes must be positive and representable as f32",
            ));
        }
        if !self.dropout.is_finite() || self.dropout != 0.0 {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "dropout",
                origin,
                "当前 CPU 确定性实现仅支持 dropout == 0.0",
            ));
        }
        let fs = self.fusion_strategy.to_ascii_lowercase();
        if !matches!(
            fs.as_str(),
            "control_only"
                | "concat"
                | "additive_gate"
                | "film"
                | "cross_attention"
                | "low_rank_bilinear"
                | "oam"
        ) {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "fusion_strategy",
                origin,
                format!("Unsupported fusion_strategy={fs:?}"),
            ));
        }
        if fs == "low_rank_bilinear" && self.bilinear_rank == 0 {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "bilinear_rank",
                origin,
                "bilinear_rank must be positive",
            ));
        }
        let sc = self.quality_residual_shortcut.to_ascii_lowercase();
        if !matches!(sc.as_str(), "none" | "linear" | "mlp") {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "quality_residual_shortcut",
                origin,
                format!("Unsupported quality_residual_shortcut={sc:?}"),
            ));
        }
        let ph = self.prediction_head_strategy.to_ascii_lowercase();
        if !matches!(ph.as_str(), "residual" | "hybrid") {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "prediction_head_strategy",
                origin,
                format!("Unsupported prediction_head_strategy={ph:?}"),
            ));
        }
        let tm = self.temporal_mixer.to_ascii_lowercase();
        if !matches!(tm.as_str(), "none" | "tcn" | "delta") {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "temporal_mixer",
                origin,
                format!("Unsupported temporal_mixer={tm:?}"),
            ));
        }
        if self.temporal_hidden_dim == 0 || self.temporal_heads == 0 {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "temporal_hidden_dim",
                origin,
                "temporal_hidden_dim and temporal_heads must be positive",
            ));
        }
        if tm == "delta" && self.temporal_hidden_dim % self.temporal_heads != 0 {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "temporal_heads",
                origin,
                "temporal_hidden_dim must be divisible by temporal_heads",
            ));
        }
        if self.resolved_history_idx() >= self.quality_dim {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "target_history_quality_index",
                origin,
                "target_history_quality_index is outside the quality feature dimension",
            ));
        }
        let ov = self.state_overlap_projection_source.to_ascii_lowercase();
        if !matches!(ov.as_str(), "fused" | "delta_z") {
            return Err(FusionError::new(
                FusionErrorKind::InvalidConfig,
                "state_overlap_projection_source",
                origin,
                "state_overlap_projection_source must be 'fused' or 'delta_z'",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct OAMNetOutput {
    pub mean: Tensor,
    pub log_variance: Tensor,
    pub state_overlap_embedding: Tensor,
    pub attention_weights: Tensor,
    pub reliability: Tensor,
    pub z_control: Tensor,
    pub delta_z: Tensor,
    pub fused_representation: Tensor,
    pub direct_mean: Option<Tensor>,
    pub history_gate: Option<Tensor>,
}

#[derive(Clone, Debug)]
struct EncoderLayer {
    idx: usize,
    attn_norm: LayerNorm,
    attn: MultiheadSelfAttention,
    ff_norm: LayerNorm,
    ff0_w: Tensor,
    ff0_b: Tensor,
    ff3_w: Tensor,
    ff3_b: Tensor,
}

impl EncoderLayer {
    fn init(
        idx: usize,
        d_model: usize,
        n_heads: usize,
        d_ff: usize,
        seed: u64,
        spec: &InitSpec,
    ) -> Result<Self, FusionError> {
        let p = format!("encoder.{idx}");
        Ok(Self {
            idx,
            attn_norm: LayerNorm {
                weight: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.attention_norm.weight"),
                    &[d_model],
                    OAMNET_ID,
                )?,
                bias: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.attention_norm.bias"),
                    &[d_model],
                    OAMNET_ID,
                )?,
                eps: 1e-5,
            },
            attn: MultiheadSelfAttention {
                in_proj_weight: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.attention.in_proj_weight"),
                    &[3 * d_model, d_model],
                    OAMNET_ID,
                )?,
                in_proj_bias: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.attention.in_proj_bias"),
                    &[3 * d_model],
                    OAMNET_ID,
                )?,
                out_proj_weight: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.attention.out_proj.weight"),
                    &[d_model, d_model],
                    OAMNET_ID,
                )?,
                out_proj_bias: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.attention.out_proj.bias"),
                    &[d_model],
                    OAMNET_ID,
                )?,
                n_heads,
            },
            ff_norm: LayerNorm {
                weight: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.feed_forward_norm.weight"),
                    &[d_model],
                    OAMNET_ID,
                )?,
                bias: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.feed_forward_norm.bias"),
                    &[d_model],
                    OAMNET_ID,
                )?,
                eps: 1e-5,
            },
            ff0_w: init_param_tensor(
                spec,
                seed,
                &format!("{p}.feed_forward.0.weight"),
                &[d_ff, d_model],
                OAMNET_ID,
            )?,
            ff0_b: init_param_tensor(
                spec,
                seed,
                &format!("{p}.feed_forward.0.bias"),
                &[d_ff],
                OAMNET_ID,
            )?,
            ff3_w: init_param_tensor(
                spec,
                seed,
                &format!("{p}.feed_forward.3.weight"),
                &[d_model, d_ff],
                OAMNET_ID,
            )?,
            ff3_b: init_param_tensor(
                spec,
                seed,
                &format!("{p}.feed_forward.3.bias"),
                &[d_model],
                OAMNET_ID,
            )?,
        })
    }

    fn from_state(
        idx: usize,
        d_model: usize,
        n_heads: usize,
        d_ff: usize,
        params: &NamedTensors,
    ) -> Result<Self, FusionError> {
        let p = format!("encoder.{idx}");
        Ok(Self {
            idx,
            attn_norm: LayerNorm {
                weight: require_f32(
                    params,
                    &format!("{p}.attention_norm.weight"),
                    &[d_model],
                    OAMNET_ID,
                )?,
                bias: require_f32(
                    params,
                    &format!("{p}.attention_norm.bias"),
                    &[d_model],
                    OAMNET_ID,
                )?,
                eps: 1e-5,
            },
            attn: MultiheadSelfAttention {
                in_proj_weight: require_f32(
                    params,
                    &format!("{p}.attention.in_proj_weight"),
                    &[3 * d_model, d_model],
                    OAMNET_ID,
                )?,
                in_proj_bias: require_f32(
                    params,
                    &format!("{p}.attention.in_proj_bias"),
                    &[3 * d_model],
                    OAMNET_ID,
                )?,
                out_proj_weight: require_f32(
                    params,
                    &format!("{p}.attention.out_proj.weight"),
                    &[d_model, d_model],
                    OAMNET_ID,
                )?,
                out_proj_bias: require_f32(
                    params,
                    &format!("{p}.attention.out_proj.bias"),
                    &[d_model],
                    OAMNET_ID,
                )?,
                n_heads,
            },
            ff_norm: LayerNorm {
                weight: require_f32(
                    params,
                    &format!("{p}.feed_forward_norm.weight"),
                    &[d_model],
                    OAMNET_ID,
                )?,
                bias: require_f32(
                    params,
                    &format!("{p}.feed_forward_norm.bias"),
                    &[d_model],
                    OAMNET_ID,
                )?,
                eps: 1e-5,
            },
            ff0_w: require_f32(
                params,
                &format!("{p}.feed_forward.0.weight"),
                &[d_ff, d_model],
                OAMNET_ID,
            )?,
            ff0_b: require_f32(
                params,
                &format!("{p}.feed_forward.0.bias"),
                &[d_ff],
                OAMNET_ID,
            )?,
            ff3_w: require_f32(
                params,
                &format!("{p}.feed_forward.3.weight"),
                &[d_model, d_ff],
                OAMNET_ID,
            )?,
            ff3_b: require_f32(
                params,
                &format!("{p}.feed_forward.3.bias"),
                &[d_model],
                OAMNET_ID,
            )?,
        })
    }

    fn collect_params(&self, out: &mut NamedTensors) {
        let p = format!("encoder.{}", self.idx);
        out.insert(
            format!("{p}.attention_norm.weight"),
            self.attn_norm.weight.clone(),
        );
        out.insert(
            format!("{p}.attention_norm.bias"),
            self.attn_norm.bias.clone(),
        );
        out.insert(
            format!("{p}.attention.in_proj_weight"),
            self.attn.in_proj_weight.clone(),
        );
        out.insert(
            format!("{p}.attention.in_proj_bias"),
            self.attn.in_proj_bias.clone(),
        );
        out.insert(
            format!("{p}.attention.out_proj.weight"),
            self.attn.out_proj_weight.clone(),
        );
        out.insert(
            format!("{p}.attention.out_proj.bias"),
            self.attn.out_proj_bias.clone(),
        );
        out.insert(
            format!("{p}.feed_forward_norm.weight"),
            self.ff_norm.weight.clone(),
        );
        out.insert(
            format!("{p}.feed_forward_norm.bias"),
            self.ff_norm.bias.clone(),
        );
        out.insert(format!("{p}.feed_forward.0.weight"), self.ff0_w.clone());
        out.insert(format!("{p}.feed_forward.0.bias"), self.ff0_b.clone());
        out.insert(format!("{p}.feed_forward.3.weight"), self.ff3_w.clone());
        out.insert(format!("{p}.feed_forward.3.bias"), self.ff3_b.clone());
    }

    fn forward(&self, tokens: &Tensor) -> Result<Tensor, FusionError> {
        let norm_a = self
            .attn_norm
            .forward(tokens)
            .map_err(|e| tensor_err(OAMNET_ID, "enc_attn_norm", e))?;
        let attn_out = self
            .attn
            .forward(&norm_a)
            .map_err(|e| tensor_err(OAMNET_ID, "enc_attn", e))?;
        let tokens = tokens
            .add(&attn_out)
            .map_err(|e| tensor_err(OAMNET_ID, "enc_res1", e))?;
        let norm_f = self
            .ff_norm
            .forward(&tokens)
            .map_err(|e| tensor_err(OAMNET_ID, "enc_ff_norm", e))?;
        let ff = linear_nd_f32(&norm_f, &self.ff0_w, Some(&self.ff0_b))
            .and_then(|t| t.gelu_erf())
            .and_then(|t| linear_nd_f32(&t, &self.ff3_w, Some(&self.ff3_b)))
            .map_err(|e| tensor_err(OAMNET_ID, "enc_ff", e))?;
        tokens
            .add(&ff)
            .map_err(|e| tensor_err(OAMNET_ID, "enc_res2", e))
    }
}

#[derive(Clone, Debug)]
struct ReliabilityCrossAttention {
    n_heads: usize,
    head_dim: usize,
    q_norm: LayerNorm,
    c_norm: LayerNorm,
    q_w: Tensor,
    q_b: Tensor,
    k_w: Tensor,
    k_b: Tensor,
    v_w: Tensor,
    v_b: Tensor,
    out_w: Tensor,
}

impl ReliabilityCrossAttention {
    fn init(
        d_model: usize,
        n_heads: usize,
        seed: u64,
        spec: &InitSpec,
    ) -> Result<Self, FusionError> {
        let p = "cross_attention";
        Ok(Self {
            n_heads,
            head_dim: d_model / n_heads,
            q_norm: LayerNorm {
                weight: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.query_norm.weight"),
                    &[d_model],
                    OAMNET_ID,
                )?,
                bias: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.query_norm.bias"),
                    &[d_model],
                    OAMNET_ID,
                )?,
                eps: 1e-5,
            },
            c_norm: LayerNorm {
                weight: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.context_norm.weight"),
                    &[d_model],
                    OAMNET_ID,
                )?,
                bias: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.context_norm.bias"),
                    &[d_model],
                    OAMNET_ID,
                )?,
                eps: 1e-5,
            },
            q_w: init_param_tensor(
                spec,
                seed,
                &format!("{p}.query_projection.weight"),
                &[d_model, d_model],
                OAMNET_ID,
            )?,
            q_b: init_param_tensor(
                spec,
                seed,
                &format!("{p}.query_projection.bias"),
                &[d_model],
                OAMNET_ID,
            )?,
            k_w: init_param_tensor(
                spec,
                seed,
                &format!("{p}.key_projection.weight"),
                &[d_model, d_model],
                OAMNET_ID,
            )?,
            k_b: init_param_tensor(
                spec,
                seed,
                &format!("{p}.key_projection.bias"),
                &[d_model],
                OAMNET_ID,
            )?,
            v_w: init_param_tensor(
                spec,
                seed,
                &format!("{p}.value_projection.weight"),
                &[d_model, d_model],
                OAMNET_ID,
            )?,
            v_b: init_param_tensor(
                spec,
                seed,
                &format!("{p}.value_projection.bias"),
                &[d_model],
                OAMNET_ID,
            )?,
            out_w: init_param_tensor(
                spec,
                seed,
                &format!("{p}.output_projection.weight"),
                &[d_model, d_model],
                OAMNET_ID,
            )?,
        })
    }

    fn from_state(
        d_model: usize,
        n_heads: usize,
        params: &NamedTensors,
    ) -> Result<Self, FusionError> {
        let p = "cross_attention";
        Ok(Self {
            n_heads,
            head_dim: d_model / n_heads,
            q_norm: LayerNorm {
                weight: require_f32(
                    params,
                    &format!("{p}.query_norm.weight"),
                    &[d_model],
                    OAMNET_ID,
                )?,
                bias: require_f32(
                    params,
                    &format!("{p}.query_norm.bias"),
                    &[d_model],
                    OAMNET_ID,
                )?,
                eps: 1e-5,
            },
            c_norm: LayerNorm {
                weight: require_f32(
                    params,
                    &format!("{p}.context_norm.weight"),
                    &[d_model],
                    OAMNET_ID,
                )?,
                bias: require_f32(
                    params,
                    &format!("{p}.context_norm.bias"),
                    &[d_model],
                    OAMNET_ID,
                )?,
                eps: 1e-5,
            },
            q_w: require_f32(
                params,
                &format!("{p}.query_projection.weight"),
                &[d_model, d_model],
                OAMNET_ID,
            )?,
            q_b: require_f32(
                params,
                &format!("{p}.query_projection.bias"),
                &[d_model],
                OAMNET_ID,
            )?,
            k_w: require_f32(
                params,
                &format!("{p}.key_projection.weight"),
                &[d_model, d_model],
                OAMNET_ID,
            )?,
            k_b: require_f32(
                params,
                &format!("{p}.key_projection.bias"),
                &[d_model],
                OAMNET_ID,
            )?,
            v_w: require_f32(
                params,
                &format!("{p}.value_projection.weight"),
                &[d_model, d_model],
                OAMNET_ID,
            )?,
            v_b: require_f32(
                params,
                &format!("{p}.value_projection.bias"),
                &[d_model],
                OAMNET_ID,
            )?,
            out_w: require_f32(
                params,
                &format!("{p}.output_projection.weight"),
                &[d_model, d_model],
                OAMNET_ID,
            )?,
        })
    }

    fn collect_params(&self, out: &mut NamedTensors) {
        let p = "cross_attention";
        out.insert(format!("{p}.query_norm.weight"), self.q_norm.weight.clone());
        out.insert(format!("{p}.query_norm.bias"), self.q_norm.bias.clone());
        out.insert(
            format!("{p}.context_norm.weight"),
            self.c_norm.weight.clone(),
        );
        out.insert(format!("{p}.context_norm.bias"), self.c_norm.bias.clone());
        out.insert(format!("{p}.query_projection.weight"), self.q_w.clone());
        out.insert(format!("{p}.query_projection.bias"), self.q_b.clone());
        out.insert(format!("{p}.key_projection.weight"), self.k_w.clone());
        out.insert(format!("{p}.key_projection.bias"), self.k_b.clone());
        out.insert(format!("{p}.value_projection.weight"), self.v_w.clone());
        out.insert(format!("{p}.value_projection.bias"), self.v_b.clone());
        out.insert(format!("{p}.output_projection.weight"), self.out_w.clone());
    }

    fn forward(
        &self,
        query: &Tensor,
        context: &Tensor,
        reliability: &Tensor,
    ) -> Result<(Tensor, Tensor), FusionError> {
        let (batch, q_count, d_model) = context
            .dims3()
            .map_err(|e| tensor_err(OAMNET_ID, "ca_ctx_dims", e))?;
        let qn = self
            .q_norm
            .forward(query)
            .map_err(|e| tensor_err(OAMNET_ID, "ca_qn", e))?;
        let cn = self
            .c_norm
            .forward(context)
            .map_err(|e| tensor_err(OAMNET_ID, "ca_cn", e))?;
        let qh = linear_nd_f32(&qn, &self.q_w, Some(&self.q_b))
            .and_then(|t| t.reshape((batch, 1, self.n_heads, self.head_dim)))
            .and_then(|t| t.transpose(1, 2))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(OAMNET_ID, "ca_q", e))?;
        let kh = linear_nd_f32(&cn, &self.k_w, Some(&self.k_b))
            .and_then(|t| t.reshape((batch, q_count, self.n_heads, self.head_dim)))
            .and_then(|t| t.permute((0, 2, 1, 3)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(OAMNET_ID, "ca_k", e))?;
        let vh = linear_nd_f32(&cn, &self.v_w, Some(&self.v_b))
            .and_then(|t| t.reshape((batch, q_count, self.n_heads, self.head_dim)))
            .and_then(|t| t.permute((0, 2, 1, 3)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(OAMNET_ID, "ca_v", e))?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let logits = qh
            .matmul(
                &kh.transpose(2, 3)
                    .and_then(|t| t.contiguous())
                    .map_err(|e| tensor_err(OAMNET_ID, "ca_kt", e))?,
            )
            .and_then(|t| t.squeeze(2))
            .and_then(|t| t.affine(scale, 0.0))
            .map_err(|e| tensor_err(OAMNET_ID, "ca_logits", e))?;
        let max_l = logits
            .max_keepdim(D::Minus1)
            .and_then(|t| Ok(t.detach()))
            .map_err(|e| tensor_err(OAMNET_ID, "ca_max", e))?;
        let rel_mass = reliability
            .unsqueeze(1)
            .map_err(|e| tensor_err(OAMNET_ID, "ca_rel_unsq", e))?;
        let unnorm = logits
            .broadcast_sub(&max_l)
            .and_then(|t| t.exp())
            .and_then(|t| t.broadcast_mul(&rel_mass))
            .map_err(|e| tensor_err(OAMNET_ID, "ca_unnorm", e))?;
        let denom = unnorm
            .sum_keepdim(D::Minus1)
            .map_err(|e| tensor_err(OAMNET_ID, "ca_denom", e))?;
        let tiny = Tensor::new(f32::MIN_POSITIVE, denom.device())
            .map_err(|e| tensor_err(OAMNET_ID, "ca_tiny", e))?;
        let safe_denom = denom
            .broadcast_maximum(&tiny)
            .map_err(|e| tensor_err(OAMNET_ID, "ca_sdenom", e))?;
        let zeros = unnorm
            .zeros_like()
            .map_err(|e| tensor_err(OAMNET_ID, "ca_zeros", e))?;
        let pos = denom
            .gt(&denom
                .zeros_like()
                .map_err(|e| tensor_err(OAMNET_ID, "ca_dz", e))?)
            .and_then(|t| t.broadcast_as(unnorm.dims()))
            .map_err(|e| tensor_err(OAMNET_ID, "ca_pos", e))?;
        let raw_attn = unnorm
            .broadcast_div(&safe_denom)
            .map_err(|e| tensor_err(OAMNET_ID, "ca_div", e))?;
        let attn = pos
            .where_cond(&raw_attn, &zeros)
            .map_err(|e| tensor_err(OAMNET_ID, "ca_where", e))?;
        let attended = attn
            .unsqueeze(D::Minus1)
            .and_then(|a| a.broadcast_mul(&vh))
            .and_then(|t| t.sum(2))
            .and_then(|t| t.reshape((batch, 1, d_model)))
            .map_err(|e| tensor_err(OAMNET_ID, "ca_attend", e))?;
        let out = linear_nd_f32(&attended, &self.out_w, None)
            .map_err(|e| tensor_err(OAMNET_ID, "ca_out", e))?;
        Ok((out, attn))
    }
}

#[derive(Clone, Debug)]
struct TcnTemporalEncoder {
    in_w: Tensor,
    in_b: Tensor,
    in_gn: GroupNorm,
    branches: Vec<(usize, Tensor, Tensor, GroupNorm)>,
    out_w: Tensor,
    out_b: Tensor,
    out_norm: LayerNorm,
}

impl TcnTemporalEncoder {
    fn init(
        input_dim: usize,
        hidden_dim: usize,
        output_dim: usize,
        seed: u64,
        spec: &InitSpec,
    ) -> Result<Self, FusionError> {
        let groups = if hidden_dim % 8 == 0 { 8 } else { 1 };
        let p = "temporal_encoder";
        let mut branches = Vec::with_capacity(3);
        for (bi, &k) in [3usize, 5, 9].iter().enumerate() {
            branches.push((
                k,
                init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.branches.{bi}.0.weight"),
                    &[hidden_dim, 1, k],
                    OAMNET_ID,
                )?,
                init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.branches.{bi}.0.bias"),
                    &[hidden_dim],
                    OAMNET_ID,
                )?,
                GroupNorm {
                    num_groups: groups,
                    num_channels: hidden_dim,
                    weight: init_param_tensor(
                        spec,
                        seed,
                        &format!("{p}.branches.{bi}.1.weight"),
                        &[hidden_dim],
                        OAMNET_ID,
                    )?,
                    bias: init_param_tensor(
                        spec,
                        seed,
                        &format!("{p}.branches.{bi}.1.bias"),
                        &[hidden_dim],
                        OAMNET_ID,
                    )?,
                    eps: 1e-5,
                },
            ));
        }
        Ok(Self {
            in_w: init_param_tensor(
                spec,
                seed,
                &format!("{p}.input_projection.0.weight"),
                &[hidden_dim, input_dim, 3],
                OAMNET_ID,
            )?,
            in_b: init_param_tensor(
                spec,
                seed,
                &format!("{p}.input_projection.0.bias"),
                &[hidden_dim],
                OAMNET_ID,
            )?,
            in_gn: GroupNorm {
                num_groups: groups,
                num_channels: hidden_dim,
                weight: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.input_projection.1.weight"),
                    &[hidden_dim],
                    OAMNET_ID,
                )?,
                bias: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.input_projection.1.bias"),
                    &[hidden_dim],
                    OAMNET_ID,
                )?,
                eps: 1e-5,
            },
            branches,
            out_w: init_param_tensor(
                spec,
                seed,
                &format!("{p}.output_projection.weight"),
                &[output_dim, hidden_dim * 3, 1],
                OAMNET_ID,
            )?,
            out_b: init_param_tensor(
                spec,
                seed,
                &format!("{p}.output_projection.bias"),
                &[output_dim],
                OAMNET_ID,
            )?,
            out_norm: LayerNorm {
                weight: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.output_norm.weight"),
                    &[output_dim],
                    OAMNET_ID,
                )?,
                bias: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.output_norm.bias"),
                    &[output_dim],
                    OAMNET_ID,
                )?,
                eps: 1e-5,
            },
        })
    }

    fn from_state(
        input_dim: usize,
        hidden_dim: usize,
        output_dim: usize,
        params: &NamedTensors,
    ) -> Result<Self, FusionError> {
        let groups = if hidden_dim % 8 == 0 { 8 } else { 1 };
        let p = "temporal_encoder";
        let mut branches = Vec::with_capacity(3);
        for (bi, &k) in [3usize, 5, 9].iter().enumerate() {
            branches.push((
                k,
                require_f32(
                    params,
                    &format!("{p}.branches.{bi}.0.weight"),
                    &[hidden_dim, 1, k],
                    OAMNET_ID,
                )?,
                require_f32(
                    params,
                    &format!("{p}.branches.{bi}.0.bias"),
                    &[hidden_dim],
                    OAMNET_ID,
                )?,
                GroupNorm {
                    num_groups: groups,
                    num_channels: hidden_dim,
                    weight: require_f32(
                        params,
                        &format!("{p}.branches.{bi}.1.weight"),
                        &[hidden_dim],
                        OAMNET_ID,
                    )?,
                    bias: require_f32(
                        params,
                        &format!("{p}.branches.{bi}.1.bias"),
                        &[hidden_dim],
                        OAMNET_ID,
                    )?,
                    eps: 1e-5,
                },
            ));
        }
        Ok(Self {
            in_w: require_f32(
                params,
                &format!("{p}.input_projection.0.weight"),
                &[hidden_dim, input_dim, 3],
                OAMNET_ID,
            )?,
            in_b: require_f32(
                params,
                &format!("{p}.input_projection.0.bias"),
                &[hidden_dim],
                OAMNET_ID,
            )?,
            in_gn: GroupNorm {
                num_groups: groups,
                num_channels: hidden_dim,
                weight: require_f32(
                    params,
                    &format!("{p}.input_projection.1.weight"),
                    &[hidden_dim],
                    OAMNET_ID,
                )?,
                bias: require_f32(
                    params,
                    &format!("{p}.input_projection.1.bias"),
                    &[hidden_dim],
                    OAMNET_ID,
                )?,
                eps: 1e-5,
            },
            branches,
            out_w: require_f32(
                params,
                &format!("{p}.output_projection.weight"),
                &[output_dim, hidden_dim * 3, 1],
                OAMNET_ID,
            )?,
            out_b: require_f32(
                params,
                &format!("{p}.output_projection.bias"),
                &[output_dim],
                OAMNET_ID,
            )?,
            out_norm: LayerNorm {
                weight: require_f32(
                    params,
                    &format!("{p}.output_norm.weight"),
                    &[output_dim],
                    OAMNET_ID,
                )?,
                bias: require_f32(
                    params,
                    &format!("{p}.output_norm.bias"),
                    &[output_dim],
                    OAMNET_ID,
                )?,
                eps: 1e-5,
            },
        })
    }

    fn collect_params(&self, out: &mut NamedTensors) {
        let p = "temporal_encoder";
        out.insert(format!("{p}.input_projection.0.weight"), self.in_w.clone());
        out.insert(format!("{p}.input_projection.0.bias"), self.in_b.clone());
        out.insert(
            format!("{p}.input_projection.1.weight"),
            self.in_gn.weight.clone(),
        );
        out.insert(
            format!("{p}.input_projection.1.bias"),
            self.in_gn.bias.clone(),
        );
        for (bi, (_, w, b, gn)) in self.branches.iter().enumerate() {
            out.insert(format!("{p}.branches.{bi}.0.weight"), w.clone());
            out.insert(format!("{p}.branches.{bi}.0.bias"), b.clone());
            out.insert(format!("{p}.branches.{bi}.1.weight"), gn.weight.clone());
            out.insert(format!("{p}.branches.{bi}.1.bias"), gn.bias.clone());
        }
        out.insert(format!("{p}.output_projection.weight"), self.out_w.clone());
        out.insert(format!("{p}.output_projection.bias"), self.out_b.clone());
        out.insert(
            format!("{p}.output_norm.weight"),
            self.out_norm.weight.clone(),
        );
        out.insert(format!("{p}.output_norm.bias"), self.out_norm.bias.clone());
    }

    fn forward(&self, x_control: &Tensor) -> Result<Tensor, FusionError> {
        let xt = x_control
            .transpose(1, 2)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(OAMNET_ID, "tcn_enc_t", e))?;
        let proj = conv1d_f32(&xt, &self.in_w, Some(&self.in_b), 1, 1, 1)
            .and_then(|t| self.in_gn.forward(&t))
            .and_then(|t| t.gelu_erf())
            .map_err(|e| tensor_err(OAMNET_ID, "tcn_enc_in", e))?;
        let h_dim = proj
            .dim(1)
            .map_err(|e| tensor_err(OAMNET_ID, "tcn_enc_hdim", e))?;
        let mut outs = Vec::with_capacity(self.branches.len());
        for (k, w, b, gn) in &self.branches {
            let y = conv1d_f32(&proj, w, Some(b), k / 2, 1, h_dim)
                .and_then(|t| gn.forward(&t))
                .and_then(|t| t.gelu_erf())
                .map_err(|e| tensor_err(OAMNET_ID, "tcn_enc_br", e))?;
            outs.push(y);
        }
        let refs: Vec<&Tensor> = outs.iter().collect();
        let ms = Tensor::cat(&refs, 1)
            .and_then(|t| conv1d_k1_f32(&t, &self.out_w, Some(&self.out_b)))
            .map_err(|e| tensor_err(OAMNET_ID, "tcn_enc_out", e))?;
        let seq_len = ms
            .dim(2)
            .map_err(|e| tensor_err(OAMNET_ID, "tcn_enc_len", e))?;
        let mean = ms
            .mean(2)
            .map_err(|e| tensor_err(OAMNET_ID, "tcn_enc_mean", e))?;
        let last = ms
            .narrow(2, seq_len - 1, 1)
            .and_then(|t| t.squeeze(2))
            .map_err(|e| tensor_err(OAMNET_ID, "tcn_enc_last", e))?;
        let pooled = mean
            .add(&last)
            .and_then(|t| t.affine(0.5, 0.0))
            .map_err(|e| tensor_err(OAMNET_ID, "tcn_enc_pool", e))?;
        self.out_norm
            .forward(&pooled)
            .map_err(|e| tensor_err(OAMNET_ID, "tcn_enc_norm", e))
    }
}

#[derive(Clone, Debug)]
struct DeltaTemporalEncoder {
    n_heads: usize,
    head_dim: usize,
    in_norm: LayerNorm,
    k_w: Tensor,
    v_w: Tensor,
    beta_w: Tensor,
    beta_b: Tensor,
    decay_w: Tensor,
    decay_b: Tensor,
    out_w: Tensor,
    out_norm: LayerNorm,
}

impl DeltaTemporalEncoder {
    fn init(
        input_dim: usize,
        hidden_dim: usize,
        output_dim: usize,
        n_heads: usize,
        seed: u64,
        spec: &InitSpec,
    ) -> Result<Self, FusionError> {
        let p = "temporal_encoder";
        Ok(Self {
            n_heads,
            head_dim: hidden_dim / n_heads,
            in_norm: LayerNorm {
                weight: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.input_norm.weight"),
                    &[input_dim],
                    OAMNET_ID,
                )?,
                bias: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.input_norm.bias"),
                    &[input_dim],
                    OAMNET_ID,
                )?,
                eps: 1e-5,
            },
            k_w: init_param_tensor(
                spec,
                seed,
                &format!("{p}.key_projection.weight"),
                &[hidden_dim, input_dim],
                OAMNET_ID,
            )?,
            v_w: init_param_tensor(
                spec,
                seed,
                &format!("{p}.value_projection.weight"),
                &[hidden_dim, input_dim],
                OAMNET_ID,
            )?,
            beta_w: init_param_tensor(
                spec,
                seed,
                &format!("{p}.beta_projection.weight"),
                &[n_heads, input_dim],
                OAMNET_ID,
            )?,
            beta_b: init_param_tensor(
                spec,
                seed,
                &format!("{p}.beta_projection.bias"),
                &[n_heads],
                OAMNET_ID,
            )?,
            decay_w: init_param_tensor(
                spec,
                seed,
                &format!("{p}.decay_projection.weight"),
                &[hidden_dim, input_dim],
                OAMNET_ID,
            )?,
            decay_b: init_param_tensor(
                spec,
                seed,
                &format!("{p}.decay_projection.bias"),
                &[hidden_dim],
                OAMNET_ID,
            )?,
            out_w: init_param_tensor(
                spec,
                seed,
                &format!("{p}.output_projection.weight"),
                &[output_dim, hidden_dim],
                OAMNET_ID,
            )?,
            out_norm: LayerNorm {
                weight: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.output_norm.weight"),
                    &[output_dim],
                    OAMNET_ID,
                )?,
                bias: init_param_tensor(
                    spec,
                    seed,
                    &format!("{p}.output_norm.bias"),
                    &[output_dim],
                    OAMNET_ID,
                )?,
                eps: 1e-5,
            },
        })
    }

    fn from_state(
        input_dim: usize,
        hidden_dim: usize,
        output_dim: usize,
        n_heads: usize,
        params: &NamedTensors,
    ) -> Result<Self, FusionError> {
        let p = "temporal_encoder";
        Ok(Self {
            n_heads,
            head_dim: hidden_dim / n_heads,
            in_norm: LayerNorm {
                weight: require_f32(
                    params,
                    &format!("{p}.input_norm.weight"),
                    &[input_dim],
                    OAMNET_ID,
                )?,
                bias: require_f32(
                    params,
                    &format!("{p}.input_norm.bias"),
                    &[input_dim],
                    OAMNET_ID,
                )?,
                eps: 1e-5,
            },
            k_w: require_f32(
                params,
                &format!("{p}.key_projection.weight"),
                &[hidden_dim, input_dim],
                OAMNET_ID,
            )?,
            v_w: require_f32(
                params,
                &format!("{p}.value_projection.weight"),
                &[hidden_dim, input_dim],
                OAMNET_ID,
            )?,
            beta_w: require_f32(
                params,
                &format!("{p}.beta_projection.weight"),
                &[n_heads, input_dim],
                OAMNET_ID,
            )?,
            beta_b: require_f32(
                params,
                &format!("{p}.beta_projection.bias"),
                &[n_heads],
                OAMNET_ID,
            )?,
            decay_w: require_f32(
                params,
                &format!("{p}.decay_projection.weight"),
                &[hidden_dim, input_dim],
                OAMNET_ID,
            )?,
            decay_b: require_f32(
                params,
                &format!("{p}.decay_projection.bias"),
                &[hidden_dim],
                OAMNET_ID,
            )?,
            out_w: require_f32(
                params,
                &format!("{p}.output_projection.weight"),
                &[output_dim, hidden_dim],
                OAMNET_ID,
            )?,
            out_norm: LayerNorm {
                weight: require_f32(
                    params,
                    &format!("{p}.output_norm.weight"),
                    &[output_dim],
                    OAMNET_ID,
                )?,
                bias: require_f32(
                    params,
                    &format!("{p}.output_norm.bias"),
                    &[output_dim],
                    OAMNET_ID,
                )?,
                eps: 1e-5,
            },
        })
    }

    fn collect_params(&self, out: &mut NamedTensors) {
        let p = "temporal_encoder";
        out.insert(
            format!("{p}.input_norm.weight"),
            self.in_norm.weight.clone(),
        );
        out.insert(format!("{p}.input_norm.bias"), self.in_norm.bias.clone());
        out.insert(format!("{p}.key_projection.weight"), self.k_w.clone());
        out.insert(format!("{p}.value_projection.weight"), self.v_w.clone());
        out.insert(format!("{p}.beta_projection.weight"), self.beta_w.clone());
        out.insert(format!("{p}.beta_projection.bias"), self.beta_b.clone());
        out.insert(format!("{p}.decay_projection.weight"), self.decay_w.clone());
        out.insert(format!("{p}.decay_projection.bias"), self.decay_b.clone());
        out.insert(format!("{p}.output_projection.weight"), self.out_w.clone());
        out.insert(
            format!("{p}.output_norm.weight"),
            self.out_norm.weight.clone(),
        );
        out.insert(format!("{p}.output_norm.bias"), self.out_norm.bias.clone());
    }

    fn forward(&self, x_control: &Tensor) -> Result<Tensor, FusionError> {
        let norm = self
            .in_norm
            .forward(x_control)
            .map_err(|e| tensor_err(OAMNET_ID, "delta_norm", e))?;
        let (batch, seq_len, _) = norm
            .dims3()
            .map_err(|e| tensor_err(OAMNET_ID, "delta_dims", e))?;
        let h = self.n_heads;
        let d = self.head_dim;
        let keys = linear_nd_f32(&norm, &self.k_w, None)
            .and_then(|t| t.reshape((batch, seq_len, h, d)))
            .and_then(|t| l2_normalize_last_dim(&t, 1e-12))
            .map_err(|e| tensor_err(OAMNET_ID, "delta_keys", e))?;
        let values = linear_nd_f32(&norm, &self.v_w, None)
            .and_then(|t| t.reshape((batch, seq_len, h, d)))
            .map_err(|e| tensor_err(OAMNET_ID, "delta_values", e))?;
        let beta = linear_nd_f32(&norm, &self.beta_w, Some(&self.beta_b))
            .and_then(|t| sigmoid_f32(&t))
            .and_then(|t| t.unsqueeze(D::Minus1))
            .map_err(|e| tensor_err(OAMNET_ID, "delta_beta", e))?;
        let decay = linear_nd_f32(&norm, &self.decay_w, Some(&self.decay_b))
            .and_then(|t| softplus_f32(&t))
            .and_then(|t| t.neg())
            .and_then(|t| t.exp())
            .and_then(|t| t.reshape((batch, seq_len, h, d)))
            .map_err(|e| tensor_err(OAMNET_ID, "delta_decay", e))?;

        let mut state = Tensor::zeros((batch, h, d, d), DType::F32, norm.device())
            .map_err(|e| tensor_err(OAMNET_ID, "delta_state0", e))?;
        for step in 0..seq_len {
            let key = keys
                .narrow(1, step, 1)
                .and_then(|t| t.squeeze(1))
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(OAMNET_ID, "delta_k_step", e))?;
            let val = values
                .narrow(1, step, 1)
                .and_then(|t| t.squeeze(1))
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(OAMNET_ID, "delta_v_step", e))?;
            let b_step = beta
                .narrow(1, step, 1)
                .and_then(|t| t.squeeze(1))
                .and_then(|t| t.unsqueeze(D::Minus1))
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(OAMNET_ID, "delta_b_step", e))?;
            let dec_step = decay
                .narrow(1, step, 1)
                .and_then(|t| t.squeeze(1))
                .and_then(|t| t.unsqueeze(D::Minus1))
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(OAMNET_ID, "delta_d_step", e))?;
            // read = einsum("bhd,bhdv->bhv", key, state)
            let read = key
                .unsqueeze(2)
                .and_then(|k| k.matmul(&state))
                .and_then(|r| r.squeeze(2))
                .map_err(|e| tensor_err(OAMNET_ID, "delta_read", e))?;
            let err = val
                .sub(&read)
                .and_then(|t| t.contiguous())
                .map_err(|e| tensor_err(OAMNET_ID, "delta_err", e))?;
            // update = einsum("bhd,bhv->bhdv", key, err)
            let update = key
                .unsqueeze(D::Minus1)
                .and_then(|k| k.matmul(&err.unsqueeze(2)?))
                .map_err(|e| tensor_err(OAMNET_ID, "delta_upd", e))?;
            state = state
                .broadcast_mul(&dec_step)
                .and_then(|s| s.add(&update.broadcast_mul(&b_step)?))
                .map_err(|e| tensor_err(OAMNET_ID, "delta_state", e))?;
        }
        let final_key = keys
            .narrow(1, seq_len - 1, 1)
            .and_then(|t| t.squeeze(1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(OAMNET_ID, "delta_fk", e))?;
        let final_read = final_key
            .unsqueeze(2)
            .and_then(|k| k.matmul(&state))
            .and_then(|r| r.squeeze(2))
            .and_then(|r| r.reshape((batch, h * d)))
            .map_err(|e| tensor_err(OAMNET_ID, "delta_fread", e))?;
        let out = linear_nd_f32(&final_read, &self.out_w, None)
            .map_err(|e| tensor_err(OAMNET_ID, "delta_out", e))?;
        self.out_norm
            .forward(&out)
            .map_err(|e| tensor_err(OAMNET_ID, "delta_out_norm", e))
    }
}

#[derive(Clone, Debug)]
enum TemporalEncoder {
    Tcn(TcnTemporalEncoder),
    Delta(DeltaTemporalEncoder),
}

#[derive(Clone, Debug)]
enum FusionModule {
    ControlOnly,
    CrossAttention(ReliabilityCrossAttention),
    Concat {
        w: Tensor,
        b: Tensor,
    },
    AdditiveGate {
        qw: Tensor,
        qb: Tensor,
        gw: Tensor,
        gb: Tensor,
    },
    Film {
        w: Tensor,
        b: Tensor,
    },
    LowRankBilinear {
        cw: Tensor,
        cb: Tensor,
        qw: Tensor,
        qb: Tensor,
        ow: Tensor,
        ob: Tensor,
    },
}

#[derive(Clone, Debug)]
struct LevelShapeProj {
    ln: LayerNorm,
    w: Tensor,
    b: Tensor,
}

#[derive(Clone, Debug)]
enum QualityShortcut {
    None,
    Linear(Tensor),
    Mlp {
        ln: LayerNorm,
        w1: Tensor,
        b1: Tensor,
        w4: Tensor,
        b4: Tensor,
    },
}

#[derive(Clone, Debug)]
struct TwoLayerHead {
    prefix: &'static str,
    w0: Tensor,
    b0: Tensor,
    w2: Tensor,
    b2: Tensor,
}

impl TwoLayerHead {
    fn init(
        prefix: &'static str,
        in_dim: usize,
        hidden: usize,
        out_dim: usize,
        seed: u64,
        spec: &InitSpec,
    ) -> Result<Self, FusionError> {
        Ok(Self {
            prefix,
            w0: init_param_tensor(
                spec,
                seed,
                &format!("{prefix}.0.weight"),
                &[hidden, in_dim],
                OAMNET_ID,
            )?,
            b0: init_param_tensor(
                spec,
                seed,
                &format!("{prefix}.0.bias"),
                &[hidden],
                OAMNET_ID,
            )?,
            w2: init_param_tensor(
                spec,
                seed,
                &format!("{prefix}.2.weight"),
                &[out_dim, hidden],
                OAMNET_ID,
            )?,
            b2: init_param_tensor(
                spec,
                seed,
                &format!("{prefix}.2.bias"),
                &[out_dim],
                OAMNET_ID,
            )?,
        })
    }

    fn from_state(
        prefix: &'static str,
        in_dim: usize,
        hidden: usize,
        out_dim: usize,
        params: &NamedTensors,
    ) -> Result<Self, FusionError> {
        Ok(Self {
            prefix,
            w0: require_f32(
                params,
                &format!("{prefix}.0.weight"),
                &[hidden, in_dim],
                OAMNET_ID,
            )?,
            b0: require_f32(params, &format!("{prefix}.0.bias"), &[hidden], OAMNET_ID)?,
            w2: require_f32(
                params,
                &format!("{prefix}.2.weight"),
                &[out_dim, hidden],
                OAMNET_ID,
            )?,
            b2: require_f32(params, &format!("{prefix}.2.bias"), &[out_dim], OAMNET_ID)?,
        })
    }

    fn collect_params(&self, out: &mut NamedTensors) {
        out.insert(format!("{}.0.weight", self.prefix), self.w0.clone());
        out.insert(format!("{}.0.bias", self.prefix), self.b0.clone());
        out.insert(format!("{}.2.weight", self.prefix), self.w2.clone());
        out.insert(format!("{}.2.bias", self.prefix), self.b2.clone());
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, FusionError> {
        linear_nd_f32(x, &self.w0, Some(&self.b0))
            .and_then(|t| t.gelu_erf())
            .and_then(|t| linear_nd_f32(&t, &self.w2, Some(&self.b2)))
            .map_err(|e| tensor_err(OAMNET_ID, self.prefix, e))
    }
}

#[derive(Clone, Debug)]
pub struct OAMNet {
    pub config: OAMNetConfig,
    time_proj_w: Tensor,
    time_proj_b: Tensor,
    control_ids: Tensor,
    reg_token: Tensor,
    encoder: Vec<EncoderLayer>,
    temporal: Option<(TemporalEncoder, Tensor, Tensor)>,
    level_shape: Option<LevelShapeProj>,
    quality_encoder: TwoLayerHead,
    quality_ids: Tensor,
    fusion: FusionModule,
    mean_head: TwoLayerHead,
    log_variance_head: TwoLayerHead,
    overlap_head: TwoLayerHead,
    shortcut: QualityShortcut,
    hybrid: Option<(TwoLayerHead, TwoLayerHead)>,
}

impl OAMNet {
    pub fn from_init_spec(
        config: OAMNetConfig,
        seed: u64,
        spec: &InitSpec,
    ) -> Result<Self, FusionError> {
        config.validate(OAMNET_ID)?;
        let d = config.d_model;
        let encoder = (0..config.encoder_layers)
            .map(|i| EncoderLayer::init(i, d, config.n_heads, config.d_ff, seed, spec))
            .collect::<Result<Vec<_>, _>>()?;
        let tm = config.temporal_mixer.to_ascii_lowercase();
        let temporal = match tm.as_str() {
            "none" => None,
            "tcn" => Some((
                TemporalEncoder::Tcn(TcnTemporalEncoder::init(
                    config.control_dim,
                    config.temporal_hidden_dim,
                    d,
                    seed,
                    spec,
                )?),
                init_param_tensor(
                    spec,
                    seed,
                    "temporal_fusion_gate.weight",
                    &[d, 2 * d],
                    OAMNET_ID,
                )?,
                init_param_tensor(spec, seed, "temporal_fusion_gate.bias", &[d], OAMNET_ID)?,
            )),
            "delta" => Some((
                TemporalEncoder::Delta(DeltaTemporalEncoder::init(
                    config.control_dim,
                    config.temporal_hidden_dim,
                    d,
                    config.temporal_heads,
                    seed,
                    spec,
                )?),
                init_param_tensor(
                    spec,
                    seed,
                    "temporal_fusion_gate.weight",
                    &[d, 2 * d],
                    OAMNET_ID,
                )?,
                init_param_tensor(spec, seed, "temporal_fusion_gate.bias", &[d], OAMNET_ID)?,
            )),
            _ => unreachable!("validated"),
        };
        let level_shape = if config.window_level_shape {
            let ldim = config.control_dim * 4;
            Some(LevelShapeProj {
                ln: LayerNorm {
                    weight: init_param_tensor(
                        spec,
                        seed,
                        "level_shape_projection.0.weight",
                        &[ldim],
                        OAMNET_ID,
                    )?,
                    bias: init_param_tensor(
                        spec,
                        seed,
                        "level_shape_projection.0.bias",
                        &[ldim],
                        OAMNET_ID,
                    )?,
                    eps: 1e-5,
                },
                w: init_param_tensor(
                    spec,
                    seed,
                    "level_shape_projection.1.weight",
                    &[d, ldim],
                    OAMNET_ID,
                )?,
                b: init_param_tensor(spec, seed, "level_shape_projection.1.bias", &[d], OAMNET_ID)?,
            })
        } else {
            None
        };
        let fs = config.fusion_strategy.to_ascii_lowercase();
        let fusion = match fs.as_str() {
            "control_only" => FusionModule::ControlOnly,
            "oam" | "cross_attention" => FusionModule::CrossAttention(
                ReliabilityCrossAttention::init(d, config.n_heads, seed, spec)?,
            ),
            "concat" => FusionModule::Concat {
                w: init_param_tensor(
                    spec,
                    seed,
                    "concat_projection.weight",
                    &[d, 2 * d],
                    OAMNET_ID,
                )?,
                b: init_param_tensor(spec, seed, "concat_projection.bias", &[d], OAMNET_ID)?,
            },
            "additive_gate" => FusionModule::AdditiveGate {
                qw: init_param_tensor(spec, seed, "quality_projection.weight", &[d, d], OAMNET_ID)?,
                qb: init_param_tensor(spec, seed, "quality_projection.bias", &[d], OAMNET_ID)?,
                gw: init_param_tensor(
                    spec,
                    seed,
                    "gate_projection.weight",
                    &[d, 2 * d],
                    OAMNET_ID,
                )?,
                gb: init_param_tensor(spec, seed, "gate_projection.bias", &[d], OAMNET_ID)?,
            },
            "film" => FusionModule::Film {
                w: init_param_tensor(spec, seed, "film_projection.weight", &[2 * d, d], OAMNET_ID)?,
                b: init_param_tensor(spec, seed, "film_projection.bias", &[2 * d], OAMNET_ID)?,
            },
            "low_rank_bilinear" => {
                let r = config.bilinear_rank;
                FusionModule::LowRankBilinear {
                    cw: init_param_tensor(
                        spec,
                        seed,
                        "bilinear_control.weight",
                        &[r, d],
                        OAMNET_ID,
                    )?,
                    cb: init_param_tensor(spec, seed, "bilinear_control.bias", &[r], OAMNET_ID)?,
                    qw: init_param_tensor(
                        spec,
                        seed,
                        "bilinear_quality.weight",
                        &[r, d],
                        OAMNET_ID,
                    )?,
                    qb: init_param_tensor(spec, seed, "bilinear_quality.bias", &[r], OAMNET_ID)?,
                    ow: init_param_tensor(
                        spec,
                        seed,
                        "bilinear_output.weight",
                        &[d, r],
                        OAMNET_ID,
                    )?,
                    ob: init_param_tensor(spec, seed, "bilinear_output.bias", &[d], OAMNET_ID)?,
                }
            }
            _ => unreachable!("validated"),
        };
        let sc_dim = config.quality_dim * 3;
        let shortcut = match config
            .quality_residual_shortcut
            .to_ascii_lowercase()
            .as_str()
        {
            "none" => QualityShortcut::None,
            "linear" => QualityShortcut::Linear(init_param_tensor(
                spec,
                seed,
                "quality_residual_head.weight",
                &[1, sc_dim],
                OAMNET_ID,
            )?),
            "mlp" => QualityShortcut::Mlp {
                ln: LayerNorm {
                    weight: init_param_tensor(
                        spec,
                        seed,
                        "quality_residual_head.0.weight",
                        &[sc_dim],
                        OAMNET_ID,
                    )?,
                    bias: init_param_tensor(
                        spec,
                        seed,
                        "quality_residual_head.0.bias",
                        &[sc_dim],
                        OAMNET_ID,
                    )?,
                    eps: 1e-5,
                },
                w1: init_param_tensor(
                    spec,
                    seed,
                    "quality_residual_head.1.weight",
                    &[32, sc_dim],
                    OAMNET_ID,
                )?,
                b1: init_param_tensor(
                    spec,
                    seed,
                    "quality_residual_head.1.bias",
                    &[32],
                    OAMNET_ID,
                )?,
                w4: init_param_tensor(
                    spec,
                    seed,
                    "quality_residual_head.4.weight",
                    &[1, 32],
                    OAMNET_ID,
                )?,
                b4: init_param_tensor(spec, seed, "quality_residual_head.4.bias", &[1], OAMNET_ID)?,
            },
            _ => unreachable!("validated"),
        };
        let hybrid = if config
            .prediction_head_strategy
            .eq_ignore_ascii_case("hybrid")
        {
            Some((
                TwoLayerHead::init("direct_mean_head", d, 32, 1, seed, spec)?,
                TwoLayerHead::init("history_gate_head", d + 3, 32, 1, seed, spec)?,
            ))
        } else {
            None
        };
        Ok(Self {
            time_proj_w: init_param_tensor(
                spec,
                seed,
                "time_projection.weight",
                &[d, config.seq_len],
                OAMNET_ID,
            )?,
            time_proj_b: init_param_tensor(spec, seed, "time_projection.bias", &[d], OAMNET_ID)?,
            control_ids: init_param_tensor(
                spec,
                seed,
                "control_ids",
                &[config.control_dim, d],
                OAMNET_ID,
            )?,
            reg_token: init_param_tensor(spec, seed, "reg_token", &[1, 1, d], OAMNET_ID)?,
            encoder,
            temporal,
            level_shape,
            quality_encoder: TwoLayerHead::init("quality_encoder", 3, 32, d, seed, spec)?,
            quality_ids: init_param_tensor(
                spec,
                seed,
                "quality_ids",
                &[config.quality_dim, d],
                OAMNET_ID,
            )?,
            fusion,
            mean_head: TwoLayerHead::init("mean_head", d, 32, 1, seed, spec)?,
            log_variance_head: TwoLayerHead::init("log_variance_head", d, 32, 1, seed, spec)?,
            overlap_head: TwoLayerHead::init("overlap_head", d, 32, 16, seed, spec)?,
            shortcut,
            hybrid,
            config,
        })
    }

    pub fn from_state(config: OAMNetConfig, params: &NamedTensors) -> Result<Self, FusionError> {
        config.validate(OAMNET_ID)?;
        let d = config.d_model;
        let encoder = (0..config.encoder_layers)
            .map(|i| EncoderLayer::from_state(i, d, config.n_heads, config.d_ff, params))
            .collect::<Result<Vec<_>, _>>()?;
        let temporal = match config.temporal_mixer.to_ascii_lowercase().as_str() {
            "none" => None,
            "tcn" => Some((
                TemporalEncoder::Tcn(TcnTemporalEncoder::from_state(
                    config.control_dim,
                    config.temporal_hidden_dim,
                    d,
                    params,
                )?),
                require_f32(
                    params,
                    "temporal_fusion_gate.weight",
                    &[d, 2 * d],
                    OAMNET_ID,
                )?,
                require_f32(params, "temporal_fusion_gate.bias", &[d], OAMNET_ID)?,
            )),
            "delta" => Some((
                TemporalEncoder::Delta(DeltaTemporalEncoder::from_state(
                    config.control_dim,
                    config.temporal_hidden_dim,
                    d,
                    config.temporal_heads,
                    params,
                )?),
                require_f32(
                    params,
                    "temporal_fusion_gate.weight",
                    &[d, 2 * d],
                    OAMNET_ID,
                )?,
                require_f32(params, "temporal_fusion_gate.bias", &[d], OAMNET_ID)?,
            )),
            _ => unreachable!("validated"),
        };
        let level_shape = if config.window_level_shape {
            let ldim = config.control_dim * 4;
            Some(LevelShapeProj {
                ln: LayerNorm {
                    weight: require_f32(
                        params,
                        "level_shape_projection.0.weight",
                        &[ldim],
                        OAMNET_ID,
                    )?,
                    bias: require_f32(params, "level_shape_projection.0.bias", &[ldim], OAMNET_ID)?,
                    eps: 1e-5,
                },
                w: require_f32(
                    params,
                    "level_shape_projection.1.weight",
                    &[d, ldim],
                    OAMNET_ID,
                )?,
                b: require_f32(params, "level_shape_projection.1.bias", &[d], OAMNET_ID)?,
            })
        } else {
            None
        };
        let fusion = match config.fusion_strategy.to_ascii_lowercase().as_str() {
            "control_only" => FusionModule::ControlOnly,
            "oam" | "cross_attention" => FusionModule::CrossAttention(
                ReliabilityCrossAttention::from_state(d, config.n_heads, params)?,
            ),
            "concat" => FusionModule::Concat {
                w: require_f32(params, "concat_projection.weight", &[d, 2 * d], OAMNET_ID)?,
                b: require_f32(params, "concat_projection.bias", &[d], OAMNET_ID)?,
            },
            "additive_gate" => FusionModule::AdditiveGate {
                qw: require_f32(params, "quality_projection.weight", &[d, d], OAMNET_ID)?,
                qb: require_f32(params, "quality_projection.bias", &[d], OAMNET_ID)?,
                gw: require_f32(params, "gate_projection.weight", &[d, 2 * d], OAMNET_ID)?,
                gb: require_f32(params, "gate_projection.bias", &[d], OAMNET_ID)?,
            },
            "film" => FusionModule::Film {
                w: require_f32(params, "film_projection.weight", &[2 * d, d], OAMNET_ID)?,
                b: require_f32(params, "film_projection.bias", &[2 * d], OAMNET_ID)?,
            },
            "low_rank_bilinear" => {
                let r = config.bilinear_rank;
                FusionModule::LowRankBilinear {
                    cw: require_f32(params, "bilinear_control.weight", &[r, d], OAMNET_ID)?,
                    cb: require_f32(params, "bilinear_control.bias", &[r], OAMNET_ID)?,
                    qw: require_f32(params, "bilinear_quality.weight", &[r, d], OAMNET_ID)?,
                    qb: require_f32(params, "bilinear_quality.bias", &[r], OAMNET_ID)?,
                    ow: require_f32(params, "bilinear_output.weight", &[d, r], OAMNET_ID)?,
                    ob: require_f32(params, "bilinear_output.bias", &[d], OAMNET_ID)?,
                }
            }
            _ => unreachable!("validated"),
        };
        let sc_dim = config.quality_dim * 3;
        let shortcut = match config
            .quality_residual_shortcut
            .to_ascii_lowercase()
            .as_str()
        {
            "none" => QualityShortcut::None,
            "linear" => QualityShortcut::Linear(require_f32(
                params,
                "quality_residual_head.weight",
                &[1, sc_dim],
                OAMNET_ID,
            )?),
            "mlp" => QualityShortcut::Mlp {
                ln: LayerNorm {
                    weight: require_f32(
                        params,
                        "quality_residual_head.0.weight",
                        &[sc_dim],
                        OAMNET_ID,
                    )?,
                    bias: require_f32(
                        params,
                        "quality_residual_head.0.bias",
                        &[sc_dim],
                        OAMNET_ID,
                    )?,
                    eps: 1e-5,
                },
                w1: require_f32(
                    params,
                    "quality_residual_head.1.weight",
                    &[32, sc_dim],
                    OAMNET_ID,
                )?,
                b1: require_f32(params, "quality_residual_head.1.bias", &[32], OAMNET_ID)?,
                w4: require_f32(
                    params,
                    "quality_residual_head.4.weight",
                    &[1, 32],
                    OAMNET_ID,
                )?,
                b4: require_f32(params, "quality_residual_head.4.bias", &[1], OAMNET_ID)?,
            },
            _ => unreachable!("validated"),
        };
        let hybrid = if config
            .prediction_head_strategy
            .eq_ignore_ascii_case("hybrid")
        {
            Some((
                TwoLayerHead::from_state("direct_mean_head", d, 32, 1, params)?,
                TwoLayerHead::from_state("history_gate_head", d + 3, 32, 1, params)?,
            ))
        } else {
            None
        };
        let model = Self {
            time_proj_w: require_f32(
                params,
                "time_projection.weight",
                &[d, config.seq_len],
                OAMNET_ID,
            )?,
            time_proj_b: require_f32(params, "time_projection.bias", &[d], OAMNET_ID)?,
            control_ids: require_f32(params, "control_ids", &[config.control_dim, d], OAMNET_ID)?,
            reg_token: require_f32(params, "reg_token", &[1, 1, d], OAMNET_ID)?,
            encoder,
            temporal,
            level_shape,
            quality_encoder: TwoLayerHead::from_state("quality_encoder", 3, 32, d, params)?,
            quality_ids: require_f32(params, "quality_ids", &[config.quality_dim, d], OAMNET_ID)?,
            fusion,
            mean_head: TwoLayerHead::from_state("mean_head", d, 32, 1, params)?,
            log_variance_head: TwoLayerHead::from_state("log_variance_head", d, 32, 1, params)?,
            overlap_head: TwoLayerHead::from_state("overlap_head", d, 32, 16, params)?,
            shortcut,
            hybrid,
            config,
        };
        let expected: BTreeSet<String> = model.named_parameters().into_keys().collect();
        check_exact_keys(params, &expected, OAMNET_ID)?;
        Ok(model)
    }

    pub fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        out.insert("time_projection.weight".into(), self.time_proj_w.clone());
        out.insert("time_projection.bias".into(), self.time_proj_b.clone());
        out.insert("control_ids".into(), self.control_ids.clone());
        out.insert("reg_token".into(), self.reg_token.clone());
        for layer in &self.encoder {
            layer.collect_params(&mut out);
        }
        if let Some((enc, gw, gb)) = &self.temporal {
            match enc {
                TemporalEncoder::Tcn(m) => m.collect_params(&mut out),
                TemporalEncoder::Delta(m) => m.collect_params(&mut out),
            }
            out.insert("temporal_fusion_gate.weight".into(), gw.clone());
            out.insert("temporal_fusion_gate.bias".into(), gb.clone());
        }
        if let Some(ls) = &self.level_shape {
            out.insert(
                "level_shape_projection.0.weight".into(),
                ls.ln.weight.clone(),
            );
            out.insert("level_shape_projection.0.bias".into(), ls.ln.bias.clone());
            out.insert("level_shape_projection.1.weight".into(), ls.w.clone());
            out.insert("level_shape_projection.1.bias".into(), ls.b.clone());
        }
        self.quality_encoder.collect_params(&mut out);
        out.insert("quality_ids".into(), self.quality_ids.clone());
        match &self.fusion {
            FusionModule::ControlOnly => {}
            FusionModule::CrossAttention(ca) => ca.collect_params(&mut out),
            FusionModule::Concat { w, b } => {
                out.insert("concat_projection.weight".into(), w.clone());
                out.insert("concat_projection.bias".into(), b.clone());
            }
            FusionModule::AdditiveGate { qw, qb, gw, gb } => {
                out.insert("quality_projection.weight".into(), qw.clone());
                out.insert("quality_projection.bias".into(), qb.clone());
                out.insert("gate_projection.weight".into(), gw.clone());
                out.insert("gate_projection.bias".into(), gb.clone());
            }
            FusionModule::Film { w, b } => {
                out.insert("film_projection.weight".into(), w.clone());
                out.insert("film_projection.bias".into(), b.clone());
            }
            FusionModule::LowRankBilinear {
                cw,
                cb,
                qw,
                qb,
                ow,
                ob,
            } => {
                out.insert("bilinear_control.weight".into(), cw.clone());
                out.insert("bilinear_control.bias".into(), cb.clone());
                out.insert("bilinear_quality.weight".into(), qw.clone());
                out.insert("bilinear_quality.bias".into(), qb.clone());
                out.insert("bilinear_output.weight".into(), ow.clone());
                out.insert("bilinear_output.bias".into(), ob.clone());
            }
        }
        self.mean_head.collect_params(&mut out);
        self.log_variance_head.collect_params(&mut out);
        self.overlap_head.collect_params(&mut out);
        match &self.shortcut {
            QualityShortcut::None => {}
            QualityShortcut::Linear(w) => {
                out.insert("quality_residual_head.weight".into(), w.clone());
            }
            QualityShortcut::Mlp { ln, w1, b1, w4, b4 } => {
                out.insert("quality_residual_head.0.weight".into(), ln.weight.clone());
                out.insert("quality_residual_head.0.bias".into(), ln.bias.clone());
                out.insert("quality_residual_head.1.weight".into(), w1.clone());
                out.insert("quality_residual_head.1.bias".into(), b1.clone());
                out.insert("quality_residual_head.4.weight".into(), w4.clone());
                out.insert("quality_residual_head.4.bias".into(), b4.clone());
            }
        }
        if let Some((dm, hg)) = &self.hybrid {
            dm.collect_params(&mut out);
            hg.collect_params(&mut out);
        }
        out
    }

    fn validate_control(&self, x_control: &Tensor) -> Result<usize, FusionError> {
        let (batch, seq_len, ctrl_dim) = x_control.dims3().map_err(|_| {
            FusionError::new(
                FusionErrorKind::InvalidInput,
                "x_control",
                OAMNET_ID,
                "x_control must be 3D [B, seq_len, control_dim]",
            )
        })?;
        if batch == 0 || seq_len != self.config.seq_len || ctrl_dim != self.config.control_dim {
            return Err(FusionError::new(
                FusionErrorKind::InvalidInput,
                "x_control",
                OAMNET_ID,
                format!(
                    "x_control must have shape [B, {}, {}], got {:?}",
                    self.config.seq_len,
                    self.config.control_dim,
                    x_control.dims()
                ),
            ));
        }
        Ok(batch)
    }

    fn validate_quality(&self, batch: usize, name: &str, t: &Tensor) -> Result<(), FusionError> {
        let (b, q) = t.dims2().map_err(|_| {
            FusionError::new(
                FusionErrorKind::InvalidInput,
                name,
                OAMNET_ID,
                format!(
                    "{name} must have shape ({batch}, {})",
                    self.config.quality_dim
                ),
            )
        })?;
        if b != batch || q != self.config.quality_dim {
            return Err(FusionError::new(
                FusionErrorKind::InvalidInput,
                name,
                OAMNET_ID,
                format!(
                    "{name} must have shape ({batch}, {}), got {:?}",
                    self.config.quality_dim,
                    t.dims()
                ),
            ));
        }
        Ok(())
    }

    fn prepare_control(&self, x_control: &Tensor) -> Result<(Tensor, Option<Tensor>), FusionError> {
        if !self.config.window_level_shape {
            return Ok((x_control.clone(), None));
        }
        let batch = x_control
            .dim(0)
            .map_err(|e| tensor_err(OAMNET_ID, "prep_b", e))?;
        let mean = x_control
            .mean(1)
            .map_err(|e| tensor_err(OAMNET_ID, "prep_mean", e))?;
        let mean_k = mean
            .unsqueeze(1)
            .map_err(|e| tensor_err(OAMNET_ID, "prep_meank", e))?;
        let diff = x_control
            .broadcast_sub(&mean_k)
            .map_err(|e| tensor_err(OAMNET_ID, "prep_diff", e))?;
        let min_std = Tensor::new(1e-4_f32, x_control.device())
            .map_err(|e| tensor_err(OAMNET_ID, "prep_min_std", e))?;
        let std = diff
            .sqr()
            .and_then(|t| t.mean(1))
            .and_then(|t| t.sqrt())
            .and_then(|t| t.broadcast_maximum(&min_std))
            .map_err(|e| tensor_err(OAMNET_ID, "prep_std", e))?;
        let normalized = diff
            .broadcast_div(
                &std.unsqueeze(1)
                    .map_err(|e| tensor_err(OAMNET_ID, "prep_stdk", e))?,
            )
            .map_err(|e| tensor_err(OAMNET_ID, "prep_norm", e))?;
        let span = self.config.seq_len.min(10);
        let recent = x_control
            .narrow(1, self.config.seq_len - span, span)
            .and_then(|t| t.mean(1))
            .map_err(|e| tensor_err(OAMNET_ID, "prep_recent", e))?;
        let early = x_control
            .narrow(1, 0, span)
            .and_then(|t| t.mean(1))
            .map_err(|e| tensor_err(OAMNET_ID, "prep_early", e))?;
        let last = x_control
            .narrow(1, self.config.seq_len - 1, 1)
            .and_then(|t| t.squeeze(1))
            .map_err(|e| tensor_err(OAMNET_ID, "prep_last", e))?;
        let trend = recent
            .sub(&early)
            .map_err(|e| tensor_err(OAMNET_ID, "prep_trend", e))?;
        let level_shape = Tensor::stack(&[&mean, &std, &last, &trend], 2)
            .and_then(|t| t.reshape((batch, self.config.control_dim * 4)))
            .map_err(|e| tensor_err(OAMNET_ID, "prep_ls", e))?;
        Ok((normalized, Some(level_shape)))
    }

    fn encode_control_sequence(
        &self,
        x_control: &Tensor,
    ) -> Result<(Tensor, Tensor, Option<Tensor>), FusionError> {
        let batch = self.validate_control(x_control)?;
        let (prepared, level_shape) = self.prepare_control(x_control)?;
        let control_tokens = prepared
            .transpose(1, 2)
            .and_then(|t| linear_nd_f32(&t, &self.time_proj_w, Some(&self.time_proj_b)))
            .and_then(|t| t.broadcast_add(&self.control_ids.unsqueeze(0)?))
            .map_err(|e| tensor_err(OAMNET_ID, "ctrl_tokens", e))?;
        let reg = self
            .reg_token
            .broadcast_as((batch, 1, self.config.d_model))
            .map_err(|e| tensor_err(OAMNET_ID, "reg_expand", e))?;
        let mut tokens = Tensor::cat(&[&reg, &control_tokens], 1)
            .map_err(|e| tensor_err(OAMNET_ID, "tokens_cat", e))?;
        for layer in &self.encoder {
            tokens = layer.forward(&tokens)?;
        }
        Ok((tokens, prepared, level_shape))
    }

    pub fn encode_control_tokens(&self, x_control: &Tensor) -> Result<Tensor, FusionError> {
        let (tokens, _, _) = self.encode_control_sequence(x_control)?;
        tokens
            .narrow(1, 1, self.config.control_dim)
            .map_err(|e| tensor_err(OAMNET_ID, "ctrl_tokens_slice", e))
    }

    fn encode_quality(
        &self,
        q_value: &Tensor,
        q_mask: &Tensor,
        q_age_minutes: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor), FusionError> {
        let max_age = self.config.max_quality_age_minutes as f32;
        let mask_vals: Vec<f32> = q_mask
            .detach()
            .contiguous()
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| tensor_err(OAMNET_ID, "q_mask", e))?
            .into_iter()
            .map(|v| {
                if v.is_nan() {
                    0.0
                } else if v == f32::INFINITY {
                    1.0
                } else if v == f32::NEG_INFINITY {
                    0.0
                } else {
                    v.clamp(0.0, 1.0)
                }
            })
            .collect();
        let mask = Tensor::from_vec(mask_vals.clone(), q_mask.dims(), q_mask.device())
            .map_err(|e| tensor_err(OAMNET_ID, "q_mask_clean", e))?;

        let age_vals: Vec<f32> = q_age_minutes
            .detach()
            .contiguous()
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| tensor_err(OAMNET_ID, "q_age", e))?
            .into_iter()
            .map(|v| {
                if v.is_nan() || v == f32::INFINITY {
                    max_age
                } else if v == f32::NEG_INFINITY {
                    0.0
                } else {
                    v.max(0.0)
                }
            })
            .collect();
        let age_ratio_vals: Vec<f32> = age_vals
            .iter()
            .map(|&a| (a / max_age).clamp(0.0, 1.0))
            .collect();
        let rel_vals: Vec<f32> = mask_vals
            .iter()
            .zip(age_ratio_vals.iter())
            .map(|(&m, &ar)| m * (1.0 - ar).max(0.0))
            .collect();
        let sc_mask_vals: Vec<f32> = rel_vals
            .iter()
            .map(|&r| if r > 0.0 { 1.0 } else { 0.0 })
            .collect();
        let age_ratio =
            Tensor::from_vec(age_ratio_vals, q_age_minutes.dims(), q_age_minutes.device())
                .map_err(|e| tensor_err(OAMNET_ID, "age_ratio", e))?;
        let reliability = Tensor::from_vec(rel_vals, q_mask.dims(), q_mask.device())
            .map_err(|e| tensor_err(OAMNET_ID, "reliability", e))?;
        let shortcut_mask = Tensor::from_vec(sc_mask_vals, q_mask.dims(), q_mask.device())
            .map_err(|e| tensor_err(OAMNET_ID, "sc_mask", e))?;

        let raw_q = q_value
            .detach()
            .contiguous()
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| tensor_err(OAMNET_ID, "q_val_chk", e))?;
        let values_clean = if raw_q.iter().all(|v| v.is_finite()) {
            q_value.mul(&mask)
        } else {
            let finite_vals: Vec<f32> = raw_q
                .into_iter()
                .zip(mask_vals.iter())
                .map(|(v, &m)| if v.is_finite() { v * m } else { 0.0 })
                .collect();
            Tensor::from_vec(finite_vals, q_value.dims(), q_value.device())
        }
        .map_err(|e| tensor_err(OAMNET_ID, "q_clean", e))?;

        let q_feats = Tensor::stack(&[&values_clean, &mask, &age_ratio], 2)
            .map_err(|e| tensor_err(OAMNET_ID, "q_feats", e))?;
        let q_tokens = self
            .quality_encoder
            .forward(&q_feats)?
            .broadcast_add(
                &self
                    .quality_ids
                    .unsqueeze(0)
                    .map_err(|e| tensor_err(OAMNET_ID, "qid_unsq", e))?,
            )
            .map_err(|e| tensor_err(OAMNET_ID, "q_tokens", e))?;
        let sc_v = values_clean
            .mul(&shortcut_mask)
            .map_err(|e| tensor_err(OAMNET_ID, "sc_v", e))?;
        let sc_a = age_ratio
            .mul(&shortcut_mask)
            .map_err(|e| tensor_err(OAMNET_ID, "sc_a", e))?;
        let shortcut_features = Tensor::stack(&[&sc_v, &shortcut_mask, &sc_a], 2)
            .map_err(|e| tensor_err(OAMNET_ID, "sc_feats", e))?;
        Ok((q_tokens, reliability, mask, shortcut_features))
    }

    fn quality_pool(
        quality_tokens: &Tensor,
        mass: &Tensor,
    ) -> Result<(Tensor, Tensor), FusionError> {
        let denom = mass
            .sum_keepdim(D::Minus1)
            .map_err(|e| tensor_err(OAMNET_ID, "qp_denom", e))?;
        let tiny = Tensor::new(f32::MIN_POSITIVE, denom.device())
            .map_err(|e| tensor_err(OAMNET_ID, "qp_tiny", e))?;
        let safe_denom = denom
            .broadcast_maximum(&tiny)
            .map_err(|e| tensor_err(OAMNET_ID, "qp_sdenom", e))?;
        let pos = denom
            .gt(&denom
                .zeros_like()
                .map_err(|e| tensor_err(OAMNET_ID, "qp_dz", e))?)
            .and_then(|t| t.broadcast_as(mass.dims()))
            .map_err(|e| tensor_err(OAMNET_ID, "qp_pos", e))?;
        let zeros = mass
            .zeros_like()
            .map_err(|e| tensor_err(OAMNET_ID, "qp_zeros", e))?;
        let weights = mass
            .broadcast_div(&safe_denom)
            .and_then(|raw| pos.where_cond(&raw, &zeros))
            .map_err(|e| tensor_err(OAMNET_ID, "qp_w", e))?;
        let pooled = quality_tokens
            .broadcast_mul(
                &weights
                    .unsqueeze(D::Minus1)
                    .map_err(|e| tensor_err(OAMNET_ID, "qp_wu", e))?,
            )
            .and_then(|t| t.sum_keepdim(1))
            .map_err(|e| tensor_err(OAMNET_ID, "qp_sum", e))?;
        Ok((pooled, weights))
    }

    pub fn forward(
        &self,
        x_control: &Tensor,
        q_value: &Tensor,
        q_mask: &Tensor,
        q_age_minutes: &Tensor,
    ) -> Result<OAMNetOutput, FusionError> {
        let batch = self.validate_control(x_control)?;
        self.validate_quality(batch, "q_value", q_value)?;
        self.validate_quality(batch, "q_mask", q_mask)?;
        self.validate_quality(batch, "q_age_minutes", q_age_minutes)?;

        let (tokens, prepared, level_shape) = self.encode_control_sequence(x_control)?;
        let mut z_control = tokens
            .narrow(1, 0, 1)
            .map_err(|e| tensor_err(OAMNET_ID, "zc_slice", e))?;
        if let Some(ls) = &self.level_shape {
            let ls_feat = level_shape.as_ref().ok_or_else(|| {
                FusionError::new(
                    FusionErrorKind::Core,
                    "level_shape",
                    OAMNET_ID,
                    "level-shape features are unavailable",
                )
            })?;
            let ls_emb = ls
                .ln
                .forward(ls_feat)
                .and_then(|t| linear_nd_f32(&t, &ls.w, Some(&ls.b)))
                .and_then(|t| t.gelu_erf())
                .and_then(|t| t.unsqueeze(1))
                .map_err(|e| tensor_err(OAMNET_ID, "ls_proj", e))?;
            z_control = z_control
                .add(&ls_emb)
                .map_err(|e| tensor_err(OAMNET_ID, "zc_ls", e))?;
        }
        if let Some((enc, gw, gb)) = &self.temporal {
            let temp = match enc {
                TemporalEncoder::Tcn(m) => m.forward(&prepared)?,
                TemporalEncoder::Delta(m) => m.forward(&prepared)?,
            }
            .unsqueeze(1)
            .map_err(|e| tensor_err(OAMNET_ID, "temp_unsq", e))?;
            let cat = Tensor::cat(&[&z_control, &temp], 2)
                .map_err(|e| tensor_err(OAMNET_ID, "temp_cat", e))?;
            let gate = linear_nd_f32(&cat, gw, Some(gb))
                .and_then(|t| sigmoid_f32(&t))
                .map_err(|e| tensor_err(OAMNET_ID, "temp_gate", e))?;
            z_control = z_control
                .add(
                    &gate
                        .mul(&temp)
                        .map_err(|e| tensor_err(OAMNET_ID, "temp_mul", e))?,
                )
                .map_err(|e| tensor_err(OAMNET_ID, "zc_temp", e))?;
        }

        let (q_tokens, reliability, mask, shortcut_features) =
            self.encode_quality(q_value, q_mask, q_age_minutes)?;
        let fs = self.config.fusion_strategy.to_ascii_lowercase();
        let attention_mass = if self.config.reliability_weighting {
            &reliability
        } else {
            &mask
        };

        let (fused, delta_z, attention) = match &self.fusion {
            FusionModule::ControlOnly => {
                let dz = z_control
                    .zeros_like()
                    .map_err(|e| tensor_err(OAMNET_ID, "ctrl_dz", e))?;
                let attn = Tensor::zeros(
                    (batch, self.config.n_heads, self.config.quality_dim),
                    DType::F32,
                    z_control.device(),
                )
                .map_err(|e| tensor_err(OAMNET_ID, "ctrl_attn", e))?;
                (z_control.clone(), dz, attn)
            }
            FusionModule::CrossAttention(ca) => {
                // 上游 OAMNet.py:487：cross_attention 始终使用 mask，仅 oam 且开启 reliability_weighting 时使用 reliability。
                let cross_mass = if fs == "oam" && self.config.reliability_weighting {
                    &reliability
                } else {
                    &mask
                };
                let (dz, attn) = ca.forward(&z_control, &q_tokens, cross_mass)?;
                let f = z_control
                    .add(&dz)
                    .map_err(|e| tensor_err(OAMNET_ID, "oam_add", e))?;
                (f, dz, attn)
            }
            other => {
                let (pooled, weights) = Self::quality_pool(&q_tokens, attention_mass)?;
                let f = match other {
                    FusionModule::Concat { w, b } => Tensor::cat(&[&z_control, &pooled], 2)
                        .and_then(|c| linear_nd_f32(&c, w, Some(b)))
                        .map_err(|e| tensor_err(OAMNET_ID, "concat", e))?,
                    FusionModule::AdditiveGate { qw, qb, gw, gb } => {
                        let gate = Tensor::cat(&[&z_control, &pooled], 2)
                            .and_then(|c| linear_nd_f32(&c, gw, Some(gb)))
                            .and_then(|t| sigmoid_f32(&t))
                            .map_err(|e| tensor_err(OAMNET_ID, "ag_gate", e))?;
                        let qp = linear_nd_f32(&pooled, qw, Some(qb))
                            .map_err(|e| tensor_err(OAMNET_ID, "ag_qp", e))?;
                        z_control
                            .add(
                                &gate
                                    .mul(&qp)
                                    .map_err(|e| tensor_err(OAMNET_ID, "ag_mul", e))?,
                            )
                            .map_err(|e| tensor_err(OAMNET_ID, "ag_add", e))?
                    }
                    FusionModule::Film { w, b } => {
                        let gb = linear_nd_f32(&pooled, w, Some(b))
                            .map_err(|e| tensor_err(OAMNET_ID, "film_proj", e))?;
                        let d = self.config.d_model;
                        let gamma = gb
                            .narrow(2, 0, d)
                            .map_err(|e| tensor_err(OAMNET_ID, "film_g", e))?;
                        let beta = gb
                            .narrow(2, d, d)
                            .map_err(|e| tensor_err(OAMNET_ID, "film_b", e))?;
                        z_control
                            .mul(
                                &gamma
                                    .affine(1.0, 1.0)
                                    .map_err(|e| tensor_err(OAMNET_ID, "film_1g", e))?,
                            )
                            .and_then(|t| t.add(&beta))
                            .map_err(|e| tensor_err(OAMNET_ID, "film_out", e))?
                    }
                    FusionModule::LowRankBilinear {
                        cw,
                        cb,
                        qw,
                        qb,
                        ow,
                        ob,
                    } => {
                        let c = linear_nd_f32(&z_control, cw, Some(cb))
                            .map_err(|e| tensor_err(OAMNET_ID, "bl_c", e))?;
                        let q = linear_nd_f32(&pooled, qw, Some(qb))
                            .map_err(|e| tensor_err(OAMNET_ID, "bl_q", e))?;
                        let inter = c.mul(&q).map_err(|e| tensor_err(OAMNET_ID, "bl_mul", e))?;
                        let out = linear_nd_f32(&inter, ow, Some(ob))
                            .map_err(|e| tensor_err(OAMNET_ID, "bl_out", e))?;
                        z_control
                            .add(&out)
                            .map_err(|e| tensor_err(OAMNET_ID, "bl_add", e))?
                    }
                    FusionModule::ControlOnly | FusionModule::CrossAttention(_) => unreachable!(),
                };
                let dz = f
                    .sub(&z_control)
                    .map_err(|e| tensor_err(OAMNET_ID, "fuse_dz", e))?;
                let attn = weights
                    .unsqueeze(1)
                    .and_then(|t| {
                        t.broadcast_as((batch, self.config.n_heads, self.config.quality_dim))
                    })
                    .and_then(|t| t.contiguous())
                    .map_err(|e| tensor_err(OAMNET_ID, "fuse_attn", e))?;
                (f, dz, attn)
            }
        };

        let fused_flat = fused
            .squeeze(1)
            .map_err(|e| tensor_err(OAMNET_ID, "fused_flat", e))?;
        let delta_z_flat = delta_z
            .squeeze(1)
            .map_err(|e| tensor_err(OAMNET_ID, "dz_flat", e))?;
        let z_ctrl_flat = z_control
            .squeeze(1)
            .map_err(|e| tensor_err(OAMNET_ID, "zc_flat", e))?;

        let mut mean = self.mean_head.forward(&fused_flat)?;
        if !matches!(self.shortcut, QualityShortcut::None) {
            let flat_sc = shortcut_features
                .reshape((batch, self.config.quality_dim * 3))
                .map_err(|e| tensor_err(OAMNET_ID, "sc_flat", e))?;
            let res = match &self.shortcut {
                QualityShortcut::None => unreachable!(),
                QualityShortcut::Linear(w) => linear_nd_f32(&flat_sc, w, None)
                    .map_err(|e| tensor_err(OAMNET_ID, "sc_lin", e))?,
                QualityShortcut::Mlp { ln, w1, b1, w4, b4 } => ln
                    .forward(&flat_sc)
                    .and_then(|t| linear_nd_f32(&t, w1, Some(b1)))
                    .and_then(|t| t.gelu_erf())
                    .and_then(|t| linear_nd_f32(&t, w4, Some(b4)))
                    .map_err(|e| tensor_err(OAMNET_ID, "sc_mlp", e))?,
            };
            let rel_sum = reliability
                .sum_keepdim(D::Minus1)
                .map_err(|e| tensor_err(OAMNET_ID, "sc_rsum", e))?;
            let any_avail = rel_sum
                .gt(&rel_sum
                    .zeros_like()
                    .map_err(|e| tensor_err(OAMNET_ID, "sc_z", e))?)
                .and_then(|t| t.to_dtype(DType::F32))
                .map_err(|e| tensor_err(OAMNET_ID, "sc_avail", e))?;
            mean = mean
                .add(
                    &res.mul(&any_avail)
                        .map_err(|e| tensor_err(OAMNET_ID, "sc_mul", e))?,
                )
                .map_err(|e| tensor_err(OAMNET_ID, "sc_add", e))?;
        }

        let overlap_source = if self
            .config
            .state_overlap_projection_source
            .eq_ignore_ascii_case("delta_z")
        {
            &delta_z_flat
        } else {
            &fused_flat
        };
        let overlap_raw = self.overlap_head.forward(overlap_source)?;
        let overlap = l2_normalize_last_dim(&overlap_raw, 1e-12)
            .map_err(|e| tensor_err(OAMNET_ID, "overlap_norm", e))?;
        let log_variance = self.log_variance_head.forward(&fused_flat)?;

        let (direct_mean, history_gate) = if let Some((dm_head, hg_head)) = &self.hybrid {
            let idx = self.config.resolved_history_idx();
            let hist_rel = reliability
                .narrow(1, idx, 1)
                .map_err(|e| tensor_err(OAMNET_ID, "hyb_hrel", e))?;
            let hist_feat = shortcut_features
                .narrow(1, idx, 1)
                .and_then(|t| t.squeeze(1))
                .and_then(|t| t.narrow(1, 1, 2))
                .map_err(|e| tensor_err(OAMNET_ID, "hyb_hfeat", e))?;
            let gate_in = Tensor::cat(&[&fused_flat, &hist_rel, &hist_feat], 1)
                .map_err(|e| tensor_err(OAMNET_ID, "hyb_in", e))?;
            let gate_logits = hg_head.forward(&gate_in)?;
            let gate_raw =
                sigmoid_f32(&gate_logits).map_err(|e| tensor_err(OAMNET_ID, "hyb_gate", e))?;
            let hist_avail = hist_rel
                .gt(&hist_rel
                    .zeros_like()
                    .map_err(|e| tensor_err(OAMNET_ID, "hyb_hz", e))?)
                .and_then(|t| t.to_dtype(DType::F32))
                .map_err(|e| tensor_err(OAMNET_ID, "hyb_avail", e))?;
            let gate = gate_raw
                .mul(&hist_avail)
                .map_err(|e| tensor_err(OAMNET_ID, "hyb_gmul", e))?;
            (Some(dm_head.forward(&fused_flat)?), Some(gate))
        } else {
            (None, None)
        };

        Ok(OAMNetOutput {
            mean,
            log_variance,
            state_overlap_embedding: overlap,
            attention_weights: attention,
            reliability,
            z_control: z_ctrl_flat,
            delta_z: delta_z_flat,
            fused_representation: fused_flat,
            direct_mean,
            history_gate,
        })
    }
}
