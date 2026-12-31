//! 候选响应模型、预测基线适配器与独立质量头（Issue #20）。

use std::collections::BTreeMap;
use std::fmt;

use candle_core::{DType, Device, Result, Tensor, Var};
use its_core::Error as CoreError;
pub use its_nn::attention::{ForwardOptions, LayerNorm, LinearParams, check_finite, sinusoidal_pe};
use its_nn::recurrent::{GruConfig, GruLayer};
use serde::{Deserialize, Serialize};

pub use crate::attention::{Buffers, Config as AttentionConfig, Named, PatchKwargs, PositionSpec};
use crate::attention::{ITransformer, PatchTST};

pub mod package;
pub mod quality_head;

pub use quality_head::{
    IndependentQualityHead, QUALITY_HEAD_KEYS, QUALITY_HEAD_PREFIX, WorldModelStage,
    inject_legacy_quality_head, resolve_quality_context_dim,
};

pub const FUTURE_CV_GRU_ENC_DEC_ID: &str = "time_series:forecasting:FutureCVGRUEncDec";
pub const FUTURE_CV_GRU_CONCAT_ID: &str = "time_series:forecasting:FutureCVGRUFutureCVConcat";
pub const FUTURE_CV_ADAPTER_ITRANSFORMER_ID: &str =
    "time_series:forecasting:FutureCVAdapterIRTransformer";
pub const FUTURE_CV_ADAPTER_PATCHTST_ID: &str = "time_series:forecasting:FutureCVAdapterPatchTST";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FutureCvErrorKind {
    InvalidConfig,
    InvalidInput,
    IncompatibleCheckpoint,
    UnsupportedCapability,
    Tensor,
    Io,
    Core,
}

#[derive(Debug, Clone)]
pub struct FutureCvError {
    pub kind: FutureCvErrorKind,
    pub field: String,
    pub origin: String,
    pub reason: String,
    pub core_code: Option<&'static str>,
}

impl FutureCvError {
    pub fn new(
        kind: FutureCvErrorKind,
        field: impl Into<String>,
        origin: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            field: field.into(),
            origin: origin.into(),
            reason: reason.into(),
            core_code: None,
        }
    }

    pub fn kind_str(&self) -> &'static str {
        match self.kind {
            FutureCvErrorKind::InvalidConfig => "invalid_config",
            FutureCvErrorKind::InvalidInput => "invalid_input",
            FutureCvErrorKind::IncompatibleCheckpoint => "incompatible_checkpoint",
            FutureCvErrorKind::UnsupportedCapability => "unsupported_capability",
            FutureCvErrorKind::Tensor => "tensor",
            FutureCvErrorKind::Io => "io",
            FutureCvErrorKind::Core => "core",
        }
    }
}

impl fmt::Display for FutureCvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({} @ {}): {}",
            self.kind_str(),
            self.field,
            self.origin,
            self.reason
        )
    }
}

impl std::error::Error for FutureCvError {}

impl From<CoreError> for FutureCvError {
    fn from(err: CoreError) -> Self {
        let mut out = Self::new(FutureCvErrorKind::Core, err.field, err.origin, err.reason);
        out.core_code = Some(err.code);
        out
    }
}

fn c_err(
    kind: FutureCvErrorKind,
    field: &str,
    origin: &str,
    err: candle_core::Error,
) -> FutureCvError {
    FutureCvError::new(kind, field, origin, err.to_string())
}

fn default_label_len() -> usize {
    3
}
fn default_d_model() -> usize {
    64
}
fn default_n_heads() -> usize {
    4
}
fn default_e_layers() -> usize {
    2
}
fn default_d_layers() -> usize {
    1
}
fn default_d_ff() -> usize {
    128
}
fn default_dropout() -> f64 {
    0.1
}
fn default_task_name() -> String {
    "long_term_forecast".to_owned()
}
fn default_embed() -> String {
    "fixed".to_owned()
}
fn default_freq() -> String {
    "t".to_owned()
}
fn default_activation() -> String {
    "gelu".to_owned()
}
fn default_moving_avg() -> usize {
    25
}
fn default_factor() -> usize {
    3
}
fn default_distil() -> bool {
    true
}
fn default_patch_len() -> usize {
    16
}
fn default_stride() -> usize {
    8
}
fn default_stage() -> String {
    "joint".to_owned()
}
fn default_residual_scale() -> f64 {
    1.0
}

/// 候选响应模型配置（严格拒绝未知字段）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FutureCvConfig {
    pub seq_len: usize,
    #[serde(default = "default_label_len")]
    pub label_len: usize,
    pub pred_len: usize,
    pub n_hist_features: usize,
    pub n_future_cv_features: usize,
    #[serde(default)]
    pub n_quality_features: Option<usize>,
    #[serde(default)]
    pub n_process_context_features: Option<usize>,
    pub c_out: usize,
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    #[serde(default = "default_n_heads")]
    pub n_heads: usize,
    #[serde(default = "default_e_layers")]
    pub e_layers: usize,
    #[serde(default = "default_d_layers")]
    pub d_layers: usize,
    #[serde(default = "default_d_ff")]
    pub d_ff: usize,
    #[serde(default = "default_dropout")]
    pub dropout: f64,
    #[serde(default = "default_task_name")]
    pub task_name: String,
    #[serde(default = "default_embed")]
    pub embed: String,
    #[serde(default = "default_freq")]
    pub freq: String,
    #[serde(default = "default_activation")]
    pub activation: String,
    #[serde(default = "default_moving_avg")]
    pub moving_avg: usize,
    #[serde(default = "default_factor")]
    pub factor: usize,
    #[serde(default = "default_distil")]
    pub distil: bool,
    #[serde(default = "default_patch_len")]
    pub patch_len: usize,
    #[serde(default = "default_stride")]
    pub stride: usize,
    #[serde(default = "default_stage")]
    pub world_model_stage: String,
    #[serde(default)]
    pub gru_future_cv_residual_baseline_enabled: bool,
    #[serde(default = "default_residual_scale")]
    pub main_residual_scale: f64,
}

impl FutureCvConfig {
    pub fn stage(&self) -> std::result::Result<WorldModelStage, FutureCvError> {
        WorldModelStage::parse(&self.world_model_stage)
    }

    pub fn quality_dim(&self, origin: &str) -> std::result::Result<usize, FutureCvError> {
        resolve_quality_context_dim(
            self.n_quality_features,
            self.n_process_context_features,
            origin,
        )
    }

    pub fn combined_in_dim(&self) -> usize {
        self.n_hist_features + self.n_future_cv_features
    }

    pub fn validate(&self, origin: &str) -> std::result::Result<(), FutureCvError> {
        let bad =
            |f: &str, m: &str| FutureCvError::new(FutureCvErrorKind::InvalidConfig, f, origin, m);
        WorldModelStage::parse(&self.world_model_stage)?;
        if !matches!(
            self.task_name.as_str(),
            "long_term_forecast" | "short_term_forecast"
        ) {
            return Err(bad("task_name", "不支持的预测任务"));
        }
        if !matches!(self.embed.as_str(), "fixed" | "timeF") {
            return Err(bad("embed", "仅支持 fixed 或 timeF 时间嵌入"));
        }
        if !matches!(self.activation.as_str(), "gelu" | "relu") {
            return Err(bad("activation", "仅支持 gelu 或 relu 激活函数"));
        }
        if self.seq_len == 0 || self.pred_len == 0 {
            return Err(bad("seq_len", "seq_len 与 pred_len 必须为正整数"));
        }
        if self.n_hist_features == 0 || self.n_future_cv_features == 0 || self.c_out == 0 {
            return Err(bad("channels", "特征与输出维度必须为正整数"));
        }
        if self.d_model == 0 || self.e_layers == 0 {
            return Err(bad("d_model", "d_model 与 e_layers 必须为正整数"));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(bad("dropout", "dropout 必须位于 [0, 1)"));
        }
        if !self.main_residual_scale.is_finite() {
            return Err(bad("main_residual_scale", "main_residual_scale 必须有限"));
        }
        Ok(())
    }

    pub fn inner_attention_config(&self) -> AttentionConfig {
        let combined = self.combined_in_dim();
        AttentionConfig {
            task_name: self.task_name.clone(),
            seq_len: self.seq_len,
            pred_len: self.pred_len,
            label_len: self.label_len,
            enc_in: combined,
            dec_in: combined,
            in_channels: combined,
            c_out: combined,
            features: "M".to_owned(),
            d_model: self.d_model,
            n_heads: self.n_heads,
            d_ff: self.d_ff,
            e_layers: self.e_layers,
            d_layers: self.d_layers,
            num_class: 1,
            dropout: self.dropout,
            embed: self.embed.clone(),
            freq: self.freq.clone(),
            factor: self.factor,
            activation: self.activation.clone(),
        }
    }
}

#[derive(Clone, Copy)]
pub struct FutureCvInputs<'a> {
    pub x_hist: &'a Tensor,
    pub quality_ctx: &'a Tensor,
    pub future_cv: &'a Tensor,
    pub y_baseline: Option<&'a Tensor>,
    pub y_history: Option<&'a Tensor>,
}

impl<'a> FutureCvInputs<'a> {
    pub fn new(
        x_hist: &'a Tensor,
        quality_ctx: &'a Tensor,
        future_cv: &'a Tensor,
        y_baseline: Option<&'a Tensor>,
        y_history: Option<&'a Tensor>,
    ) -> Self {
        Self {
            x_hist,
            quality_ctx,
            future_cv,
            y_baseline,
            y_history,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FutureCvAux {
    pub main_delta_output: Tensor,
    pub main_direct_output: Tensor,
}

#[derive(Debug, Clone)]
pub enum FutureCvOutput {
    ProcessOnly {
        y_main: Tensor,
        aux: Option<FutureCvAux>,
    },
    Joint {
        y_main: Tensor,
        y_quality: Tensor,
        aux: Option<FutureCvAux>,
    },
}

impl FutureCvOutput {
    pub fn y_main(&self) -> &Tensor {
        match self {
            Self::ProcessOnly { y_main, .. } | Self::Joint { y_main, .. } => y_main,
        }
    }

    pub fn y_quality(&self) -> Option<&Tensor> {
        match self {
            Self::ProcessOnly { .. } => None,
            Self::Joint { y_quality, .. } => Some(y_quality),
        }
    }

    pub fn aux(&self) -> Option<&FutureCvAux> {
        match self {
            Self::ProcessOnly { aux, .. } | Self::Joint { aux, .. } => aux.as_ref(),
        }
    }
}

/// 仅经过敏感性证实且接入 `future_cv` 通道的模型实现此能力契约。
pub trait Respond {
    fn respond_forward(
        &self,
        inputs: &FutureCvInputs<'_>,
    ) -> std::result::Result<FutureCvOutput, FutureCvError>;
}

pub(crate) fn take_var(params: &Named, name: &str, expected_shape: &[usize]) -> Result<Tensor> {
    let Some(t) = params.get(name) else {
        candle_core::bail!("缺少参数 {name}")
    };
    if t.dtype() != DType::F32 || !t.device().is_cpu() {
        candle_core::bail!("参数 {name} 必须是 CPU float32")
    }
    if t.dims() != expected_shape {
        candle_core::bail!(
            "参数 {name} 形状不符：期望 {expected_shape:?}，实际 {:?}",
            t.dims()
        )
    }
    check_finite(t, name)?;
    Ok(t.clone())
}

fn wrap_vars(raw: Named, origin: &str) -> std::result::Result<Named, FutureCvError> {
    let mut out = Named::new();
    for (k, v) in raw {
        if v.dtype() != DType::F32 || !v.device().is_cpu() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::IncompatibleCheckpoint,
                k,
                origin,
                "参数须为 CPU float32",
            ));
        }
        check_finite(&v, &k).map_err(|e| c_err(FutureCvErrorKind::InvalidInput, &k, origin, e))?;
        let var = Var::from_tensor(&v.detach())
            .map_err(|e| c_err(FutureCvErrorKind::Tensor, &k, origin, e))?
            .into_inner();
        out.insert(k, var);
    }
    Ok(out)
}

fn reg_param(
    params: &Named,
    order: &mut Vec<String>,
    name: &str,
    shape: &[usize],
) -> Result<Tensor> {
    let t = take_var(params, name, shape)?;
    order.push(name.to_owned());
    Ok(t)
}

fn reg_linear(
    params: &Named,
    order: &mut Vec<String>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<LinearParams> {
    let weight = reg_param(
        params,
        order,
        &format!("{prefix}.weight"),
        &[out_dim, in_dim],
    )?;
    let bias = reg_param(params, order, &format!("{prefix}.bias"), &[out_dim])?;
    Ok(LinearParams {
        weight,
        bias: Some(bias),
    })
}

fn check_exact_params(
    params: &Named,
    order: &[String],
    origin: &str,
) -> std::result::Result<(), FutureCvError> {
    if params.len() != order.len() {
        let missing: Vec<&str> = order
            .iter()
            .filter(|k| !params.contains_key(k.as_str()))
            .map(String::as_str)
            .collect();
        let extra: Vec<&str> = params
            .keys()
            .filter(|k| !order.iter().any(|o| o == *k))
            .map(String::as_str)
            .collect();
        return Err(FutureCvError::new(
            FutureCvErrorKind::IncompatibleCheckpoint,
            "weights",
            origin,
            format!("参数集合不匹配：缺少={missing:?}，多余={extra:?}"),
        ));
    }
    Ok(())
}

fn build_gru_encoder(
    raw_params: &Named,
    config: &FutureCvConfig,
    order: &mut Vec<String>,
    origin: &str,
) -> std::result::Result<(GruLayer, Named), FutureCvError> {
    let mut inner_params = Named::new();
    for layer in 0..config.e_layers {
        for suffix in ["weight_ih", "weight_hh", "bias_ih", "bias_hh"] {
            let short = format!("{suffix}_l{layer}");
            let full = format!("encoder.{short}");
            let Some(t) = raw_params.get(&full) else {
                return Err(FutureCvError::new(
                    FutureCvErrorKind::IncompatibleCheckpoint,
                    full,
                    origin,
                    "缺少 GRU 参数",
                ));
            };
            inner_params.insert(short, t.clone());
            order.push(full);
        }
    }
    let gru_cfg = GruConfig {
        input_size: config.n_hist_features,
        hidden_size: config.d_model,
        num_layers: config.e_layers,
        bidirectional: false,
        dropout: config.dropout as f32,
    };
    let gru = GruLayer::from_named(gru_cfg, inner_params).map_err(|e| {
        c_err(
            FutureCvErrorKind::IncompatibleCheckpoint,
            "encoder",
            origin,
            e,
        )
    })?;
    let mut leaves = Named::new();
    for (k, v) in gru.parameters() {
        leaves.insert(format!("encoder.{k}"), v.clone());
    }
    Ok((gru, leaves))
}

fn strip_prefix_map(params: &Named, prefix: &str) -> Named {
    let mut out = Named::new();
    for (k, v) in params {
        if let Some(rest) = k.strip_prefix(prefix) {
            out.insert(rest.to_owned(), v.clone());
        }
    }
    out
}

fn strip_prefix_buffers(buffers: &Buffers, prefix: &str) -> Buffers {
    let mut out = Buffers::default();
    for (k, v) in &buffers.floats {
        if let Some(rest) = k.strip_prefix(prefix) {
            out.floats.insert(rest.to_owned(), v.clone());
        }
    }
    for (k, &v) in &buffers.ints {
        if let Some(rest) = k.strip_prefix(prefix) {
            out.ints.insert(rest.to_owned(), v);
        }
    }
    out
}

fn strip_prefix_positions(
    positions: &BTreeMap<String, PositionSpec>,
    prefix: &str,
) -> BTreeMap<String, PositionSpec> {
    let mut out = BTreeMap::new();
    for (k, v) in positions {
        if let Some(rest) = k.strip_prefix(prefix) {
            out.insert(rest.to_owned(), v.clone());
        }
    }
    out
}

fn verify_position_specs(
    tables: &BTreeMap<String, Tensor>,
    specs: &BTreeMap<String, PositionSpec>,
    seq_len: usize,
    origin: &str,
) -> std::result::Result<(), FutureCvError> {
    if tables.len() != specs.len() {
        return Err(FutureCvError::new(
            FutureCvErrorKind::IncompatibleCheckpoint,
            "positions",
            origin,
            format!(
                "位置表数量不符：模型 {}，请求 {}",
                tables.len(),
                specs.len()
            ),
        ));
    }
    for (k, spec) in specs {
        let Some(pe) = tables.get(k) else {
            return Err(FutureCvError::new(
                FutureCvErrorKind::IncompatibleCheckpoint,
                k,
                origin,
                "缺少位置表",
            ));
        };
        if pe.dims() != spec.shape.as_slice() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::IncompatibleCheckpoint,
                k,
                origin,
                format!("位置表形状不符：{:?} vs {:?}", pe.dims(), spec.shape),
            ));
        }
        let prefix = pe
            .narrow(1, 0, seq_len)
            .and_then(|t| t.to_vec3::<f32>())
            .map_err(|e| c_err(FutureCvErrorKind::Tensor, k, origin, e))?;
        if prefix.len() != spec.prefix.len() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::IncompatibleCheckpoint,
                k,
                origin,
                "位置表前缀批次不符",
            ));
        }
        for (row_a, row_b) in prefix[0].iter().zip(&spec.prefix[0]) {
            for (&a, &b) in row_a.iter().zip(row_b) {
                if (a - b).abs() > 1e-5 {
                    return Err(FutureCvError::new(
                        FutureCvErrorKind::IncompatibleCheckpoint,
                        k,
                        origin,
                        format!("位置表数值不匹配：{a} vs {b}"),
                    ));
                }
            }
        }
    }
    Ok(())
}

fn check_no_extra_buffers(
    buffers: &Buffers,
    origin: &str,
) -> std::result::Result<(), FutureCvError> {
    if !buffers.floats.is_empty() || !buffers.ints.is_empty() {
        return Err(FutureCvError::new(
            FutureCvErrorKind::IncompatibleCheckpoint,
            "buffers",
            origin,
            "该模型不接受持久缓冲",
        ));
    }
    Ok(())
}

fn check_no_positions(
    positions: &BTreeMap<String, PositionSpec>,
    origin: &str,
) -> std::result::Result<(), FutureCvError> {
    if !positions.is_empty() {
        return Err(FutureCvError::new(
            FutureCvErrorKind::IncompatibleCheckpoint,
            "positions",
            origin,
            "该模型不接受位置编码表",
        ));
    }
    Ok(())
}

fn validate_hist_and_future(
    x_hist: &Tensor,
    future_cv: &Tensor,
    config: &FutureCvConfig,
    origin: &str,
) -> std::result::Result<usize, FutureCvError> {
    let (bh, sl, hf) = x_hist
        .dims3()
        .map_err(|e| c_err(FutureCvErrorKind::InvalidInput, "x_hist", origin, e))?;
    let (bf, pl, ff) = future_cv
        .dims3()
        .map_err(|e| c_err(FutureCvErrorKind::InvalidInput, "future_cv", origin, e))?;
    if bh == 0 || bh != bf {
        return Err(FutureCvError::new(
            FutureCvErrorKind::InvalidInput,
            "batch",
            origin,
            format!("批次维度不匹配或为零：x_hist={bh}, future_cv={bf}"),
        ));
    }
    if sl != config.seq_len || hf != config.n_hist_features {
        return Err(FutureCvError::new(
            FutureCvErrorKind::InvalidInput,
            "x_hist",
            origin,
            format!(
                "x_hist 形状不符：期望 [{bh}, {}, {}]，实际 [{bh}, {sl}, {hf}]",
                config.seq_len, config.n_hist_features
            ),
        ));
    }
    if pl != config.pred_len || ff != config.n_future_cv_features {
        return Err(FutureCvError::new(
            FutureCvErrorKind::InvalidInput,
            "future_cv",
            origin,
            format!(
                "future_cv 形状不符：期望 [{bf}, {}, {}]，实际 [{bf}, {pl}, {ff}]",
                config.pred_len, config.n_future_cv_features
            ),
        ));
    }
    check_finite(x_hist, "x_hist")
        .map_err(|e| c_err(FutureCvErrorKind::InvalidInput, "x_hist", origin, e))?;
    check_finite(future_cv, "future_cv")
        .map_err(|e| c_err(FutureCvErrorKind::InvalidInput, "future_cv", origin, e))?;
    Ok(bh)
}

#[derive(Clone)]
pub struct FutureCvGruEncDec {
    pub config: FutureCvConfig,
    pub parameters: Named,
    pub param_order: Vec<String>,
    encoder: GruLayer,
    head_norm: LayerNorm,
    head_l1: LinearParams,
    head_l4: LinearParams,
    quality_head: Option<IndependentQualityHead>,
}

impl FutureCvGruEncDec {
    pub fn from_named(
        config: FutureCvConfig,
        raw_params: Named,
    ) -> std::result::Result<Self, FutureCvError> {
        let origin = FUTURE_CV_GRU_ENC_DEC_ID;
        config.validate(origin)?;
        let stage = config.stage()?;
        let mut order = Vec::new();
        let (encoder, mut parameters) =
            build_gru_encoder(&raw_params, &config, &mut order, origin)?;

        let mut rest = raw_params;
        rest.retain(|k, _| !k.starts_with("encoder."));
        let rest_vars = wrap_vars(rest, origin)?;
        parameters.extend(rest_vars.clone());

        let head_norm = LayerNorm {
            weight: reg_param(&rest_vars, &mut order, "head.0.weight", &[config.d_model]).map_err(
                |e| {
                    c_err(
                        FutureCvErrorKind::IncompatibleCheckpoint,
                        "head.0.weight",
                        origin,
                        e,
                    )
                },
            )?,
            bias: reg_param(&rest_vars, &mut order, "head.0.bias", &[config.d_model]).map_err(
                |e| {
                    c_err(
                        FutureCvErrorKind::IncompatibleCheckpoint,
                        "head.0.bias",
                        origin,
                        e,
                    )
                },
            )?,
            eps: 1e-5,
        };
        let head_l1 = reg_linear(
            &rest_vars,
            &mut order,
            "head.1",
            config.d_model * 2,
            config.d_model,
        )
        .map_err(|e| {
            c_err(
                FutureCvErrorKind::IncompatibleCheckpoint,
                "head.1",
                origin,
                e,
            )
        })?;
        let head_l4 = reg_linear(
            &rest_vars,
            &mut order,
            "head.4",
            config.pred_len * config.c_out,
            config.d_model * 2,
        )
        .map_err(|e| {
            c_err(
                FutureCvErrorKind::IncompatibleCheckpoint,
                "head.4",
                origin,
                e,
            )
        })?;

        let quality_head = if stage.is_process_pretrain() {
            None
        } else {
            let qd = config.quality_dim(origin)?;
            Some(
                IndependentQualityHead::from_named(
                    &rest_vars,
                    &mut order,
                    config.c_out,
                    qd,
                    config.d_model,
                )
                .map_err(|e| {
                    c_err(
                        FutureCvErrorKind::IncompatibleCheckpoint,
                        "quality_head",
                        origin,
                        e,
                    )
                })?,
            )
        };
        check_exact_params(&parameters, &order, origin)?;
        Ok(Self {
            config,
            parameters,
            param_order: order,
            encoder,
            head_norm,
            head_l1,
            head_l4,
            quality_head,
        })
    }

    pub fn forward(
        &self,
        inputs: &FutureCvInputs<'_>,
        train: bool,
    ) -> std::result::Result<FutureCvOutput, FutureCvError> {
        let origin = FUTURE_CV_GRU_ENC_DEC_ID;
        if train && self.config.dropout > 0.0 {
            return Err(FutureCvError::new(
                FutureCvErrorKind::InvalidConfig,
                "dropout",
                origin,
                "训练态非零 dropout 需显式掩码，禁止静默跳过",
            ));
        }
        let batch =
            validate_hist_and_future(inputs.x_hist, inputs.future_cv, &self.config, origin)?;
        let out = self
            .encoder
            .forward(inputs.x_hist, None, train, &[])
            .map_err(|e| c_err(FutureCvErrorKind::Tensor, "encoder", origin, e))?;
        let last_hidden = out
            .hidden
            .narrow(0, self.config.e_layers - 1, 1)
            .and_then(|t| t.squeeze(0))
            .map_err(|e| c_err(FutureCvErrorKind::Tensor, "encoder", origin, e))?;
        let h = self
            .head_norm
            .forward(&last_hidden)
            .and_then(|t| self.head_l1.forward(&t))
            .and_then(|t| t.gelu_erf())
            .and_then(|t| self.head_l4.forward(&t))
            .map_err(|e| c_err(FutureCvErrorKind::Tensor, "head", origin, e))?;
        let y_main = h
            .reshape((batch, self.config.pred_len, self.config.c_out))
            .map_err(|e| c_err(FutureCvErrorKind::Tensor, "head", origin, e))?;
        match &self.quality_head {
            None => Ok(FutureCvOutput::ProcessOnly { y_main, aux: None }),
            Some(qh) => {
                let y_quality = qh
                    .forward(&y_main, inputs.quality_ctx)
                    .map_err(|e| c_err(FutureCvErrorKind::Tensor, "quality_head", origin, e))?;
                Ok(FutureCvOutput::Joint {
                    y_main,
                    y_quality,
                    aux: None,
                })
            }
        }
    }
}

#[derive(Clone)]
pub struct FutureCvGruConcat {
    pub config: FutureCvConfig,
    pub parameters: Named,
    pub param_order: Vec<String>,
    encoder: GruLayer,
    dec_norm: LayerNorm,
    dec_l1: LinearParams,
    dec_l4: LinearParams,
    quality_bias: LinearParams,
    quality_head: Option<IndependentQualityHead>,
}

impl FutureCvGruConcat {
    pub fn from_named(
        config: FutureCvConfig,
        raw_params: Named,
    ) -> std::result::Result<Self, FutureCvError> {
        let origin = FUTURE_CV_GRU_CONCAT_ID;
        config.validate(origin)?;
        let stage = config.stage()?;
        let qd = config.quality_dim(origin)?;
        let mut order = Vec::new();
        let (encoder, mut parameters) =
            build_gru_encoder(&raw_params, &config, &mut order, origin)?;

        let mut rest = raw_params;
        rest.retain(|k, _| !k.starts_with("encoder."));
        let rest_vars = wrap_vars(rest, origin)?;
        parameters.extend(rest_vars.clone());

        let dec_in = config.d_model + config.n_future_cv_features;
        let dec_norm = LayerNorm {
            weight: reg_param(&rest_vars, &mut order, "decoder.0.weight", &[dec_in]).map_err(
                |e| {
                    c_err(
                        FutureCvErrorKind::IncompatibleCheckpoint,
                        "decoder.0.weight",
                        origin,
                        e,
                    )
                },
            )?,
            bias: reg_param(&rest_vars, &mut order, "decoder.0.bias", &[dec_in]).map_err(|e| {
                c_err(
                    FutureCvErrorKind::IncompatibleCheckpoint,
                    "decoder.0.bias",
                    origin,
                    e,
                )
            })?,
            eps: 1e-5,
        };
        let dec_l1 = reg_linear(
            &rest_vars,
            &mut order,
            "decoder.1",
            config.d_model * 2,
            dec_in,
        )
        .map_err(|e| {
            c_err(
                FutureCvErrorKind::IncompatibleCheckpoint,
                "decoder.1",
                origin,
                e,
            )
        })?;
        let dec_l4 = reg_linear(
            &rest_vars,
            &mut order,
            "decoder.4",
            config.c_out,
            config.d_model * 2,
        )
        .map_err(|e| {
            c_err(
                FutureCvErrorKind::IncompatibleCheckpoint,
                "decoder.4",
                origin,
                e,
            )
        })?;
        let quality_bias = reg_linear(&rest_vars, &mut order, "quality_bias", config.c_out, qd)
            .map_err(|e| {
                c_err(
                    FutureCvErrorKind::IncompatibleCheckpoint,
                    "quality_bias",
                    origin,
                    e,
                )
            })?;

        let quality_head = if stage.is_process_pretrain() {
            None
        } else {
            Some(
                IndependentQualityHead::from_named(
                    &rest_vars,
                    &mut order,
                    config.c_out,
                    qd,
                    config.d_model,
                )
                .map_err(|e| {
                    c_err(
                        FutureCvErrorKind::IncompatibleCheckpoint,
                        "quality_head",
                        origin,
                        e,
                    )
                })?,
            )
        };
        check_exact_params(&parameters, &order, origin)?;
        Ok(Self {
            config,
            parameters,
            param_order: order,
            encoder,
            dec_norm,
            dec_l1,
            dec_l4,
            quality_bias,
            quality_head,
        })
    }

    pub fn is_responsive_config(&self) -> bool {
        !(self.config.gru_future_cv_residual_baseline_enabled
            && self.config.main_residual_scale == 0.0)
    }

    pub fn forward(
        &self,
        inputs: &FutureCvInputs<'_>,
        train: bool,
    ) -> std::result::Result<FutureCvOutput, FutureCvError> {
        let origin = FUTURE_CV_GRU_CONCAT_ID;
        if train && self.config.dropout > 0.0 {
            return Err(FutureCvError::new(
                FutureCvErrorKind::InvalidConfig,
                "dropout",
                origin,
                "训练态非零 dropout 需显式掩码，禁止静默跳过",
            ));
        }
        let batch =
            validate_hist_and_future(inputs.x_hist, inputs.future_cv, &self.config, origin)?;
        let out = self
            .encoder
            .forward(inputs.x_hist, None, train, &[])
            .map_err(|e| c_err(FutureCvErrorKind::Tensor, "encoder", origin, e))?;
        let last_hidden = out
            .hidden
            .narrow(0, self.config.e_layers - 1, 1)
            .and_then(|t| t.squeeze(0))
            .and_then(|t| t.unsqueeze(1))
            .and_then(|t| t.broadcast_as((batch, self.config.pred_len, self.config.d_model)))
            .and_then(|t| t.contiguous())
            .map_err(|e| c_err(FutureCvErrorKind::Tensor, "encoder", origin, e))?;
        let dec_in = Tensor::cat(&[&last_hidden, inputs.future_cv], 2)
            .map_err(|e| c_err(FutureCvErrorKind::Tensor, "decoder", origin, e))?;
        let y_step = self
            .dec_norm
            .forward(&dec_in)
            .and_then(|t| self.dec_l1.forward(&t))
            .and_then(|t| t.gelu_erf())
            .and_then(|t| self.dec_l4.forward(&t))
            .map_err(|e| c_err(FutureCvErrorKind::Tensor, "decoder", origin, e))?;
        let bias = self
            .quality_bias
            .forward(inputs.quality_ctx)
            .and_then(|t| t.unsqueeze(1))
            .map_err(|e| c_err(FutureCvErrorKind::Tensor, "quality_bias", origin, e))?;
        let main_delta = y_step
            .broadcast_add(&bias)
            .map_err(|e| c_err(FutureCvErrorKind::Tensor, "quality_bias", origin, e))?;

        let (y_main, main_direct) = if self.config.gru_future_cv_residual_baseline_enabled {
            let Some(y_base) = inputs.y_baseline else {
                return Err(FutureCvError::new(
                    FutureCvErrorKind::InvalidInput,
                    "y_baseline",
                    origin,
                    "GRU future-CV residual mode requires y_baseline",
                ));
            };
            if y_base.dims() != main_delta.dims() {
                return Err(FutureCvError::new(
                    FutureCvErrorKind::InvalidInput,
                    "y_baseline",
                    origin,
                    format!(
                        "GRU future-CV residual baseline shape mismatch: baseline={:?}, delta={:?}",
                        y_base.dims(),
                        main_delta.dims()
                    ),
                ));
            }
            check_finite(y_base, "y_baseline")
                .map_err(|e| c_err(FutureCvErrorKind::InvalidInput, "y_baseline", origin, e))?;
            let direct = y_base
                .add(&main_delta)
                .map_err(|e| c_err(FutureCvErrorKind::Tensor, "y_baseline", origin, e))?;
            let scaled = main_delta
                .affine(self.config.main_residual_scale, 0.0)
                .and_then(|d| y_base.add(&d))
                .map_err(|e| c_err(FutureCvErrorKind::Tensor, "main_residual_scale", origin, e))?;
            (scaled, direct)
        } else {
            (main_delta.clone(), main_delta.clone())
        };
        let aux = Some(FutureCvAux {
            main_delta_output: main_delta,
            main_direct_output: main_direct,
        });
        match &self.quality_head {
            None => Ok(FutureCvOutput::ProcessOnly { y_main, aux }),
            Some(qh) => {
                let y_quality = qh
                    .forward(&y_main, inputs.quality_ctx)
                    .map_err(|e| c_err(FutureCvErrorKind::Tensor, "quality_head", origin, e))?;
                Ok(FutureCvOutput::Joint {
                    y_main,
                    y_quality,
                    aux,
                })
            }
        }
    }
}

impl Respond for FutureCvGruConcat {
    fn respond_forward(
        &self,
        inputs: &FutureCvInputs<'_>,
    ) -> std::result::Result<FutureCvOutput, FutureCvError> {
        if !self.is_responsive_config() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::UnsupportedCapability,
                "Respond",
                FUTURE_CV_GRU_CONCAT_ID,
                "当前配置未证实对 future_cv 敏感，禁止调用 Respond",
            ));
        }
        self.forward(inputs, false)
    }
}

pub fn build_adapter_inner_inputs(
    x_hist: &Tensor,
    future_cv: &Tensor,
    config: &FutureCvConfig,
    origin: &str,
) -> std::result::Result<(Tensor, Tensor, usize), FutureCvError> {
    let (bh, sl, hf) = x_hist
        .dims3()
        .map_err(|e| c_err(FutureCvErrorKind::InvalidInput, "x_hist", origin, e))?;
    let (bf, pl, ff) = future_cv
        .dims3()
        .map_err(|e| c_err(FutureCvErrorKind::InvalidInput, "future_cv", origin, e))?;
    if bh == 0 || bh != bf || sl != config.seq_len || hf != config.n_hist_features {
        return Err(FutureCvError::new(
            FutureCvErrorKind::InvalidInput,
            "x_hist",
            origin,
            "x_hist 或批次形状不符",
        ));
    }
    if pl != config.pred_len || ff != config.n_future_cv_features {
        return Err(FutureCvError::new(
            FutureCvErrorKind::InvalidInput,
            "future_cv",
            origin,
            "future_cv 形状不符",
        ));
    }
    if config.seq_len < config.pred_len {
        return Err(FutureCvError::new(
            FutureCvErrorKind::InvalidInput,
            "seq_len",
            origin,
            format!(
                "FutureCVForecastingAdapter requires seq_len >= pred_len, got seq_len={}, pred_len={}",
                config.seq_len, config.pred_len
            ),
        ));
    }
    let pad_steps = config.seq_len - config.pred_len;
    let future_pad = if pad_steps > 0 {
        let zeros = Tensor::zeros((bh, pad_steps, ff), DType::F32, &Device::Cpu)
            .map_err(|e| c_err(FutureCvErrorKind::Tensor, "future_cv", origin, e))?;
        Tensor::cat(&[&zeros, future_cv], 1)
            .map_err(|e| c_err(FutureCvErrorKind::Tensor, "future_cv", origin, e))?
    } else {
        future_cv.clone()
    };
    let x_enc = Tensor::cat(&[x_hist, &future_pad], 2)
        .map_err(|e| c_err(FutureCvErrorKind::Tensor, "x_enc", origin, e))?;
    let x_mark_enc = Tensor::zeros((bh, config.seq_len, 5), DType::F32, &Device::Cpu)
        .map_err(|e| c_err(FutureCvErrorKind::Tensor, "x_mark_enc", origin, e))?;
    Ok((x_enc, x_mark_enc, pad_steps))
}

#[derive(Clone)]
pub struct FutureCvAdapterITransformer {
    pub config: FutureCvConfig,
    pub parameters: Named,
    pub param_order: Vec<String>,
    inner: ITransformer,
    output_head: LinearParams,
    quality_bias: LinearParams,
    quality_head: Option<IndependentQualityHead>,
}

impl FutureCvAdapterITransformer {
    pub fn from_named(
        config: FutureCvConfig,
        raw_params: Named,
        buffers: &Buffers,
        positions: &BTreeMap<String, PositionSpec>,
    ) -> std::result::Result<Self, FutureCvError> {
        let origin = FUTURE_CV_ADAPTER_ITRANSFORMER_ID;
        config.validate(origin)?;
        check_no_extra_buffers(buffers, origin)?;
        check_no_positions(positions, origin)?;
        let stage = config.stage()?;
        let qd = config.quality_dim(origin)?;
        let combined = config.combined_in_dim();

        let inner_raw = strip_prefix_map(&raw_params, "inner.");
        let inner =
            ITransformer::from_named(config.inner_attention_config(), inner_raw).map_err(|e| {
                c_err(
                    FutureCvErrorKind::IncompatibleCheckpoint,
                    "inner",
                    origin,
                    e,
                )
            })?;
        let mut order = Vec::new();
        let mut parameters = Named::new();
        for k in &inner.param_order {
            let full = format!("inner.{k}");
            parameters.insert(full.clone(), inner.parameters[k].clone());
            order.push(full);
        }

        let mut rest = raw_params;
        rest.retain(|k, _| !k.starts_with("inner."));
        let rest_vars = wrap_vars(rest, origin)?;
        parameters.extend(rest_vars.clone());

        let output_head = reg_linear(
            &rest_vars,
            &mut order,
            "output_head",
            config.c_out,
            combined,
        )
        .map_err(|e| {
            c_err(
                FutureCvErrorKind::IncompatibleCheckpoint,
                "output_head",
                origin,
                e,
            )
        })?;
        let quality_bias = reg_linear(&rest_vars, &mut order, "quality_bias", config.c_out, qd)
            .map_err(|e| {
                c_err(
                    FutureCvErrorKind::IncompatibleCheckpoint,
                    "quality_bias",
                    origin,
                    e,
                )
            })?;
        let quality_head = if stage.is_process_pretrain() {
            None
        } else {
            Some(
                IndependentQualityHead::from_named(
                    &rest_vars,
                    &mut order,
                    config.c_out,
                    qd,
                    config.d_model,
                )
                .map_err(|e| {
                    c_err(
                        FutureCvErrorKind::IncompatibleCheckpoint,
                        "quality_head",
                        origin,
                        e,
                    )
                })?,
            )
        };
        check_exact_params(&parameters, &order, origin)?;
        Ok(Self {
            config,
            parameters,
            param_order: order,
            inner,
            output_head,
            quality_bias,
            quality_head,
        })
    }

    pub fn is_responsive_config(&self) -> bool {
        self.config.seq_len >= self.config.pred_len
    }

    pub fn build_inner_inputs(
        &self,
        x_hist: &Tensor,
        future_cv: &Tensor,
    ) -> std::result::Result<(Tensor, Tensor, usize), FutureCvError> {
        build_adapter_inner_inputs(
            x_hist,
            future_cv,
            &self.config,
            FUTURE_CV_ADAPTER_ITRANSFORMER_ID,
        )
    }

    pub fn forward(
        &mut self,
        inputs: &FutureCvInputs<'_>,
        train: bool,
    ) -> std::result::Result<FutureCvOutput, FutureCvError> {
        let origin = FUTURE_CV_ADAPTER_ITRANSFORMER_ID;
        if train && self.config.dropout > 0.0 {
            return Err(FutureCvError::new(
                FutureCvErrorKind::InvalidConfig,
                "dropout",
                origin,
                "训练态非零 dropout 需显式掩码，禁止静默跳过",
            ));
        }
        let (x_enc, x_mark_enc, _) =
            build_adapter_inner_inputs(inputs.x_hist, inputs.future_cv, &self.config, origin)?;
        let mut opts = ForwardOptions {
            train,
            replay: None,
            capture: None,
            zero_padding_control: false,
        };
        let inner_out = self
            .inner
            .forward(&x_enc, Some(&x_mark_enc), &mut opts)
            .map_err(|e| c_err(FutureCvErrorKind::Tensor, "inner", origin, e))?;
        finish_adapter_forward(
            inner_out,
            inputs.quality_ctx,
            self.config.pred_len,
            &self.output_head,
            &self.quality_bias,
            self.quality_head.as_ref(),
            origin,
        )
    }

    pub fn forward_eval(
        &self,
        inputs: &FutureCvInputs<'_>,
    ) -> std::result::Result<FutureCvOutput, FutureCvError> {
        let mut cloned = self.clone();
        cloned.forward(inputs, false)
    }
}

impl Respond for FutureCvAdapterITransformer {
    fn respond_forward(
        &self,
        inputs: &FutureCvInputs<'_>,
    ) -> std::result::Result<FutureCvOutput, FutureCvError> {
        if !self.is_responsive_config() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::UnsupportedCapability,
                "Respond",
                FUTURE_CV_ADAPTER_ITRANSFORMER_ID,
                "当前配置未证实对 future_cv 敏感，禁止调用 Respond",
            ));
        }
        self.forward_eval(inputs)
    }
}

#[derive(Clone)]
pub struct FutureCvAdapterPatchTst {
    pub config: FutureCvConfig,
    pub parameters: Named,
    pub param_order: Vec<String>,
    inner: PatchTST,
    output_head: LinearParams,
    quality_bias: LinearParams,
    quality_head: Option<IndependentQualityHead>,
}

impl FutureCvAdapterPatchTst {
    pub fn from_named(
        config: FutureCvConfig,
        raw_params: Named,
        buffers: &Buffers,
        positions: &BTreeMap<String, PositionSpec>,
    ) -> std::result::Result<Self, FutureCvError> {
        let origin = FUTURE_CV_ADAPTER_PATCHTST_ID;
        config.validate(origin)?;
        let stage = config.stage()?;
        let qd = config.quality_dim(origin)?;
        let combined = config.combined_in_dim();

        let inner_raw = strip_prefix_map(&raw_params, "inner.");
        let inner_bufs = strip_prefix_buffers(buffers, "inner.");
        let inner_pos = strip_prefix_positions(positions, "inner.");
        // 与上游 forecasting_adapter.py 一致：InnerPatchTST 不透传 patch_len/stride 关键字，固定使用默认 16/8。
        let inner = PatchTST::from_named(
            config.inner_attention_config(),
            PatchKwargs::default(),
            inner_raw,
            inner_bufs,
            BTreeMap::new(),
        )
        .map_err(|e| {
            c_err(
                FutureCvErrorKind::IncompatibleCheckpoint,
                "inner",
                origin,
                e,
            )
        })?;
        if !inner_pos.is_empty() {
            verify_position_specs(&inner.positions(), &inner_pos, config.seq_len, origin)?;
        }

        let mut order = Vec::new();
        let mut parameters = Named::new();
        for k in &inner.param_order {
            let full = format!("inner.{k}");
            parameters.insert(full.clone(), inner.parameters[k].clone());
            order.push(full);
        }

        let mut rest = raw_params;
        rest.retain(|k, _| !k.starts_with("inner."));
        let rest_vars = wrap_vars(rest, origin)?;
        parameters.extend(rest_vars.clone());

        let output_head = reg_linear(
            &rest_vars,
            &mut order,
            "output_head",
            config.c_out,
            combined,
        )
        .map_err(|e| {
            c_err(
                FutureCvErrorKind::IncompatibleCheckpoint,
                "output_head",
                origin,
                e,
            )
        })?;
        let quality_bias = reg_linear(&rest_vars, &mut order, "quality_bias", config.c_out, qd)
            .map_err(|e| {
                c_err(
                    FutureCvErrorKind::IncompatibleCheckpoint,
                    "quality_bias",
                    origin,
                    e,
                )
            })?;
        let quality_head = if stage.is_process_pretrain() {
            None
        } else {
            Some(
                IndependentQualityHead::from_named(
                    &rest_vars,
                    &mut order,
                    config.c_out,
                    qd,
                    config.d_model,
                )
                .map_err(|e| {
                    c_err(
                        FutureCvErrorKind::IncompatibleCheckpoint,
                        "quality_head",
                        origin,
                        e,
                    )
                })?,
            )
        };
        check_exact_params(&parameters, &order, origin)?;
        Ok(Self {
            config,
            parameters,
            param_order: order,
            inner,
            output_head,
            quality_bias,
            quality_head,
        })
    }

    pub fn is_responsive_config(&self) -> bool {
        self.config.seq_len >= self.config.pred_len
    }

    pub fn build_inner_inputs(
        &self,
        x_hist: &Tensor,
        future_cv: &Tensor,
    ) -> std::result::Result<(Tensor, Tensor, usize), FutureCvError> {
        build_adapter_inner_inputs(
            x_hist,
            future_cv,
            &self.config,
            FUTURE_CV_ADAPTER_PATCHTST_ID,
        )
    }

    pub fn inner_patch_kwargs(&self) -> PatchKwargs {
        self.inner.kwargs
    }

    pub fn buffers(&self) -> Buffers {
        let b = self.inner.buffers();
        let mut out = Buffers::default();
        for (k, v) in b.floats {
            out.floats.insert(format!("inner.{k}"), v);
        }
        for (k, v) in b.ints {
            out.ints.insert(format!("inner.{k}"), v);
        }
        out
    }

    pub fn positions(&self) -> BTreeMap<String, Tensor> {
        self.inner
            .positions()
            .into_iter()
            .map(|(k, v)| (format!("inner.{k}"), v))
            .collect()
    }

    pub fn forward(
        &mut self,
        inputs: &FutureCvInputs<'_>,
        train: bool,
    ) -> std::result::Result<FutureCvOutput, FutureCvError> {
        let origin = FUTURE_CV_ADAPTER_PATCHTST_ID;
        if train && self.config.dropout > 0.0 {
            return Err(FutureCvError::new(
                FutureCvErrorKind::InvalidConfig,
                "dropout",
                origin,
                "训练态非零 dropout 需显式掩码，禁止静默跳过",
            ));
        }
        let (x_enc, _, _) =
            build_adapter_inner_inputs(inputs.x_hist, inputs.future_cv, &self.config, origin)?;
        let mut opts = ForwardOptions {
            train,
            replay: None,
            capture: None,
            zero_padding_control: false,
        };
        let inner_out = self
            .inner
            .forward(&x_enc, None, &mut opts)
            .map_err(|e| c_err(FutureCvErrorKind::Tensor, "inner", origin, e))?;
        finish_adapter_forward(
            inner_out,
            inputs.quality_ctx,
            self.config.pred_len,
            &self.output_head,
            &self.quality_bias,
            self.quality_head.as_ref(),
            origin,
        )
    }

    pub fn forward_eval(
        &self,
        inputs: &FutureCvInputs<'_>,
    ) -> std::result::Result<FutureCvOutput, FutureCvError> {
        let mut cloned = self.clone();
        cloned.forward(inputs, false)
    }
}

impl Respond for FutureCvAdapterPatchTst {
    fn respond_forward(
        &self,
        inputs: &FutureCvInputs<'_>,
    ) -> std::result::Result<FutureCvOutput, FutureCvError> {
        if !self.is_responsive_config() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::UnsupportedCapability,
                "Respond",
                FUTURE_CV_ADAPTER_PATCHTST_ID,
                "当前配置未证实对 future_cv 敏感，禁止调用 Respond",
            ));
        }
        self.forward_eval(inputs)
    }
}

fn finish_adapter_forward(
    inner_out: Tensor,
    quality_ctx: &Tensor,
    pred_len: usize,
    output_head: &LinearParams,
    quality_bias: &LinearParams,
    quality_head: Option<&IndependentQualityHead>,
    origin: &str,
) -> std::result::Result<FutureCvOutput, FutureCvError> {
    let total = inner_out
        .dim(1)
        .map_err(|e| c_err(FutureCvErrorKind::Tensor, "inner_out", origin, e))?;
    let y_step_inner = inner_out
        .narrow(1, total - pred_len, pred_len)
        .map_err(|e| c_err(FutureCvErrorKind::Tensor, "inner_out", origin, e))?;
    let y_step = output_head
        .forward(&y_step_inner)
        .map_err(|e| c_err(FutureCvErrorKind::Tensor, "output_head", origin, e))?;
    let bias = quality_bias
        .forward(quality_ctx)
        .and_then(|t| t.unsqueeze(1))
        .map_err(|e| c_err(FutureCvErrorKind::Tensor, "quality_bias", origin, e))?;
    let y_main = y_step
        .broadcast_add(&bias)
        .map_err(|e| c_err(FutureCvErrorKind::Tensor, "quality_bias", origin, e))?;
    match quality_head {
        None => Ok(FutureCvOutput::ProcessOnly { y_main, aux: None }),
        Some(qh) => {
            let y_quality = qh
                .forward(&y_main, quality_ctx)
                .map_err(|e| c_err(FutureCvErrorKind::Tensor, "quality_head", origin, e))?;
            Ok(FutureCvOutput::Joint {
                y_main,
                y_quality,
                aux: None,
            })
        }
    }
}

#[derive(Clone)]
pub enum FutureCvModel {
    GruEncDec(FutureCvGruEncDec),
    GruConcat(FutureCvGruConcat),
    AdapterITransformer(FutureCvAdapterITransformer),
    AdapterPatchTst(FutureCvAdapterPatchTst),
}

impl FutureCvModel {
    pub fn from_named(
        id: &str,
        config: FutureCvConfig,
        raw_params: Named,
        buffers: &Buffers,
        positions: &BTreeMap<String, PositionSpec>,
    ) -> std::result::Result<Self, FutureCvError> {
        match id {
            FUTURE_CV_GRU_ENC_DEC_ID | "FutureCVGRUEncDec" => {
                check_no_extra_buffers(buffers, FUTURE_CV_GRU_ENC_DEC_ID)?;
                check_no_positions(positions, FUTURE_CV_GRU_ENC_DEC_ID)?;
                Ok(Self::GruEncDec(FutureCvGruEncDec::from_named(
                    config, raw_params,
                )?))
            }
            FUTURE_CV_GRU_CONCAT_ID | "FutureCVGRUFutureCVConcat" => {
                check_no_extra_buffers(buffers, FUTURE_CV_GRU_CONCAT_ID)?;
                check_no_positions(positions, FUTURE_CV_GRU_CONCAT_ID)?;
                Ok(Self::GruConcat(FutureCvGruConcat::from_named(
                    config, raw_params,
                )?))
            }
            FUTURE_CV_ADAPTER_ITRANSFORMER_ID | "FutureCVAdapterIRTransformer" => Ok(
                Self::AdapterITransformer(FutureCvAdapterITransformer::from_named(
                    config, raw_params, buffers, positions,
                )?),
            ),
            FUTURE_CV_ADAPTER_PATCHTST_ID | "FutureCVAdapterPatchTST" => Ok(Self::AdapterPatchTst(
                FutureCvAdapterPatchTst::from_named(config, raw_params, buffers, positions)?,
            )),
            other => Err(FutureCvError::new(
                FutureCvErrorKind::InvalidConfig,
                "id",
                other,
                "未知的候选响应模型 ID",
            )),
        }
    }

    pub fn from_legacy_compat(
        id: &str,
        config: FutureCvConfig,
        mut raw_params: Named,
        buffers: &Buffers,
        positions: &BTreeMap<String, PositionSpec>,
    ) -> std::result::Result<Self, FutureCvError> {
        let origin = Self::canonical_id_for(id)?;
        config.validate(origin)?;
        if !config.stage()?.is_process_pretrain() {
            let qd = config.quality_dim(origin)?;
            inject_legacy_quality_head(&mut raw_params, config.c_out, qd, config.d_model, origin)?;
        }
        Self::from_named(origin, config, raw_params, buffers, positions)
    }

    pub fn canonical_id_for(id: &str) -> std::result::Result<&'static str, FutureCvError> {
        match id {
            FUTURE_CV_GRU_ENC_DEC_ID | "FutureCVGRUEncDec" => Ok(FUTURE_CV_GRU_ENC_DEC_ID),
            FUTURE_CV_GRU_CONCAT_ID | "FutureCVGRUFutureCVConcat" => Ok(FUTURE_CV_GRU_CONCAT_ID),
            FUTURE_CV_ADAPTER_ITRANSFORMER_ID | "FutureCVAdapterIRTransformer" => {
                Ok(FUTURE_CV_ADAPTER_ITRANSFORMER_ID)
            }
            FUTURE_CV_ADAPTER_PATCHTST_ID | "FutureCVAdapterPatchTST" => {
                Ok(FUTURE_CV_ADAPTER_PATCHTST_ID)
            }
            other => Err(FutureCvError::new(
                FutureCvErrorKind::InvalidConfig,
                "id",
                other,
                "未知的候选响应模型 ID",
            )),
        }
    }

    pub fn id(&self) -> &'static str {
        match self {
            Self::GruEncDec(_) => FUTURE_CV_GRU_ENC_DEC_ID,
            Self::GruConcat(_) => FUTURE_CV_GRU_CONCAT_ID,
            Self::AdapterITransformer(_) => FUTURE_CV_ADAPTER_ITRANSFORMER_ID,
            Self::AdapterPatchTst(_) => FUTURE_CV_ADAPTER_PATCHTST_ID,
        }
    }

    pub fn implementation(&self) -> &'static str {
        match self {
            Self::GruEncDec(_) => "FutureCVGRUEncDec",
            Self::GruConcat(_) => "FutureCVGRUFutureCVConcat",
            Self::AdapterITransformer(_) => "FutureCVAdapterIRTransformer",
            Self::AdapterPatchTst(_) => "FutureCVAdapterPatchTST",
        }
    }

    pub fn config(&self) -> &FutureCvConfig {
        match self {
            Self::GruEncDec(m) => &m.config,
            Self::GruConcat(m) => &m.config,
            Self::AdapterITransformer(m) => &m.config,
            Self::AdapterPatchTst(m) => &m.config,
        }
    }

    pub fn param_order(&self) -> &[String] {
        match self {
            Self::GruEncDec(m) => &m.param_order,
            Self::GruConcat(m) => &m.param_order,
            Self::AdapterITransformer(m) => &m.param_order,
            Self::AdapterPatchTst(m) => &m.param_order,
        }
    }

    pub fn parameters(&self) -> &Named {
        match self {
            Self::GruEncDec(m) => &m.parameters,
            Self::GruConcat(m) => &m.parameters,
            Self::AdapterITransformer(m) => &m.parameters,
            Self::AdapterPatchTst(m) => &m.parameters,
        }
    }

    pub fn buffers(&self) -> Buffers {
        match self {
            Self::AdapterPatchTst(m) => m.buffers(),
            _ => Buffers::default(),
        }
    }

    pub fn positions(&self) -> BTreeMap<String, Tensor> {
        match self {
            Self::AdapterPatchTst(m) => m.positions(),
            _ => BTreeMap::new(),
        }
    }

    pub fn can_respond(&self) -> bool {
        match self {
            Self::GruEncDec(_) => false,
            Self::GruConcat(m) => m.is_responsive_config(),
            Self::AdapterITransformer(m) => m.is_responsive_config(),
            Self::AdapterPatchTst(m) => m.is_responsive_config(),
        }
    }

    pub fn require_respond(&self) -> std::result::Result<&dyn Respond, FutureCvError> {
        if !self.can_respond() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::UnsupportedCapability,
                "Respond",
                self.id(),
                "当前模型或配置未证实对 future_cv 敏感，禁止声明 Respond",
            ));
        }
        match self {
            Self::GruEncDec(_) => unreachable!("can_respond is false"),
            Self::GruConcat(m) => Ok(m),
            Self::AdapterITransformer(m) => Ok(m),
            Self::AdapterPatchTst(m) => Ok(m),
        }
    }

    pub fn has_inplace_input_backward_error(&self) -> bool {
        matches!(self, Self::AdapterPatchTst(_))
    }

    pub fn inner_patch_kwargs(&self) -> Option<PatchKwargs> {
        match self {
            Self::AdapterPatchTst(m) => Some(m.inner_patch_kwargs()),
            _ => None,
        }
    }

    pub fn build_inner_inputs(
        &self,
        x_hist: &Tensor,
        future_cv: &Tensor,
    ) -> std::result::Result<(Tensor, Tensor, usize), FutureCvError> {
        match self {
            Self::AdapterITransformer(m) => m.build_inner_inputs(x_hist, future_cv),
            Self::AdapterPatchTst(m) => m.build_inner_inputs(x_hist, future_cv),
            _ => Err(FutureCvError::new(
                FutureCvErrorKind::UnsupportedCapability,
                "build_inner_inputs",
                self.id(),
                "仅预测基线适配器支持内部补齐输入",
            )),
        }
    }

    pub fn with_state(
        &self,
        raw_params: Named,
        buffers: &Buffers,
    ) -> std::result::Result<Self, FutureCvError> {
        Self::from_named(
            self.id(),
            self.config().clone(),
            raw_params,
            buffers,
            &BTreeMap::new(),
        )
    }

    pub fn forward(
        &mut self,
        inputs: &FutureCvInputs<'_>,
        train: bool,
    ) -> std::result::Result<FutureCvOutput, FutureCvError> {
        match self {
            Self::GruEncDec(m) => m.forward(inputs, train),
            Self::GruConcat(m) => m.forward(inputs, train),
            Self::AdapterITransformer(m) => m.forward(inputs, train),
            Self::AdapterPatchTst(m) => m.forward(inputs, train),
        }
    }

    pub fn forward_eval(
        &self,
        inputs: &FutureCvInputs<'_>,
    ) -> std::result::Result<FutureCvOutput, FutureCvError> {
        match self {
            Self::GruEncDec(m) => m.forward(inputs, false),
            Self::GruConcat(m) => m.forward(inputs, false),
            Self::AdapterITransformer(m) => m.forward_eval(inputs),
            Self::AdapterPatchTst(m) => m.forward_eval(inputs),
        }
    }

    pub fn encode_safetensors(&self) -> std::result::Result<Vec<u8>, FutureCvError> {
        package::encode(self)
    }

    pub fn decode_safetensors(
        id: &str,
        config: FutureCvConfig,
        bytes: &[u8],
    ) -> std::result::Result<Self, FutureCvError> {
        package::decode(id, config, bytes)
    }
}
