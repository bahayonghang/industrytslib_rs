//! `FutureCVInvertedWorldModel` 纯 Rust CPU `f32` 实现（#26，4.0.1-cpu-9，`mamba_ssm_used=false`）。
//!
//! 精确对齐上游 `FutureCVInvertedWorldModel.py`：
//! - 输入 `RevIN(affine=inverted_revin_affine)` 归一化历史与未来 CV；
//! - 变量轴倒置嵌入：`hist_embed(seq_len -> d_model)` 与 `cv_embed`（`linear` 或 `patch` 模式）；
//! - 低频 FiLM 全局调制所有变量 token（隐藏宽 `max(d_model * 2, 64)`）；
//! - `e_layers` 层 pre-norm 变量轴 Transformer 编码器 + `encoder_norm`；
//! - 仅解码输出变量后缀 `tokens[:, output_var_start..hist_dim, :]`；
//! - 可选 Path B 强制注入 `residual_film`（`cv_inject_freeze=true` 时归入 `f32_buffers()` 且不进入
//!   `named_parameters()`/`weights_sha256()`，反向无梯度）；
//! - 输出后缀经 `hist_revin.denorm` 反归一化，再执行 `direct`/`hybrid` 基线融合作主输出与 `fcao` 末通道别名。

use std::collections::BTreeSet;

use candle_core::{DType, Device, Tensor};
use its_nn::revin::RevIN;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::future_cv::{
    FutureCvAux, FutureCvError, FutureCvErrorKind, FutureCvInputs, FutureCvOutput, Respond,
};

use super::package::{decode_future_cv_world_safetensors, encode_future_cv_world_safetensors};
use super::shared::{FcvLayerNorm, FcvLinear, MultiheadAttention};
use super::{
    FUTURE_CV_INVERTED_WORLD_MODEL_ID, FutureCvInitSpec, FutureCvWorldError,
    FutureCvWorldErrorKind, FutureCvWorldModel, NamedTensors, check_dropout_zero, check_exact_keys,
    check_finite_f32, fcao_alias_from_main, require_f32, tensor_err, tensor_has_nonzero_f32,
};

const ORIGIN: &str = FUTURE_CV_INVERTED_WORLD_MODEL_ID;
const NORM_EPS: f64 = 1e-5;
const FFN_MULT: usize = 4;

fn default_task_name() -> String {
    "long_term_forecast".to_owned()
}
fn default_c_out() -> usize {
    10
}
fn default_d_model() -> usize {
    256
}
fn default_n_heads() -> usize {
    8
}
fn default_e_layers() -> usize {
    2
}
fn default_main_residual_scale() -> f64 {
    1.0
}
fn default_main_output_mode() -> String {
    "direct".to_owned()
}
fn default_cv_encoder_mode() -> String {
    "linear".to_owned()
}
fn default_cv_patch_size() -> usize {
    6
}
fn default_cv_injection_mode() -> String {
    "none".to_owned()
}
fn default_cv_injection_gamma_init() -> f64 {
    1.0
}
fn default_cv_inject_freeze() -> bool {
    true
}
fn default_cv_inject_init_gain() -> f64 {
    1.0
}

/// `FutureCVInvertedWorldModel` 配置（严格拒绝未知字段）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default = "default_task_name")]
    pub task_name: String,
    pub n_hist_features: usize,
    pub n_future_cv_features: usize,
    pub n_quality_features: usize,
    pub seq_len: usize,
    pub pred_len: usize,
    #[serde(default = "default_c_out")]
    pub c_out: usize,
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    #[serde(default)]
    pub dropout: f64,
    #[serde(default = "default_n_heads")]
    pub n_heads: usize,
    #[serde(default = "default_e_layers")]
    pub e_layers: usize,
    #[serde(default = "default_main_residual_scale")]
    pub main_residual_scale: f64,
    #[serde(default = "default_main_output_mode")]
    pub main_output_mode: String,
    #[serde(default)]
    pub hybrid_direct_residual_blend: f64,
    #[serde(default)]
    pub inverted_revin_affine: bool,
    #[serde(default = "default_cv_encoder_mode")]
    pub cv_encoder_mode: String,
    #[serde(default = "default_cv_patch_size")]
    pub cv_patch_size: usize,
    #[serde(default = "default_cv_injection_mode")]
    pub cv_injection_mode: String,
    #[serde(default = "default_cv_injection_gamma_init")]
    pub cv_injection_gamma_init: f64,
    #[serde(default = "default_cv_inject_freeze")]
    pub cv_inject_freeze: bool,
    #[serde(default = "default_cv_inject_init_gain")]
    pub cv_inject_init_gain: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_model_stage: Option<String>,
}

impl Config {
    pub fn normalized_main_output_mode(&self) -> Result<&'static str, FutureCvWorldError> {
        let trimmed = self.main_output_mode.trim().to_ascii_lowercase();
        let mode = if trimmed.is_empty() {
            "direct"
        } else {
            trimmed.as_str()
        };
        match mode {
            "direct" => Ok("direct"),
            "hybrid" => Ok("hybrid"),
            _ => Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "main_output_mode",
                ORIGIN,
                "invalid_main_output_mode",
            )),
        }
    }

    pub fn normalized_cv_encoder_mode(&self) -> Result<&'static str, FutureCvWorldError> {
        let trimmed = self.cv_encoder_mode.trim().to_ascii_lowercase();
        match trimmed.as_str() {
            "linear" => Ok("linear"),
            "patch" => Ok("patch"),
            _ => Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "cv_encoder_mode",
                ORIGIN,
                "invalid_cv_encoder_mode",
            )),
        }
    }

    pub fn normalized_cv_injection_mode(&self) -> Result<&'static str, FutureCvWorldError> {
        let trimmed = self.cv_injection_mode.trim().to_ascii_lowercase();
        match trimmed.as_str() {
            "none" => Ok("none"),
            "residual_film" => Ok("residual_film"),
            _ => Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "cv_injection_mode",
                ORIGIN,
                "invalid_cv_injection_mode",
            )),
        }
    }

    pub fn resolved_n_heads(&self) -> usize {
        if self.d_model == 0 {
            return 1;
        }
        let mut h = self.n_heads;
        while h > 1 && !self.d_model.is_multiple_of(h) {
            h -= 1;
        }
        h.max(1)
    }

    pub fn output_var_start(&self) -> Result<usize, FutureCvWorldError> {
        self.n_hist_features.checked_sub(self.c_out).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "n_hist_features",
                ORIGIN,
                "hist_dim_lt_target_dim",
            )
        })
    }

    pub fn resolved_cv_patch(&self) -> Result<(usize, usize), FutureCvWorldError> {
        match self.normalized_cv_encoder_mode()? {
            "patch" => {
                if self.cv_patch_size == 0 || !self.pred_len.is_multiple_of(self.cv_patch_size) {
                    return Err(FutureCvWorldError::new(
                        FutureCvWorldErrorKind::InvalidConfig,
                        "cv_patch_size",
                        ORIGIN,
                        "invalid_cv_patch_size",
                    ));
                }
                Ok((self.cv_patch_size, self.pred_len / self.cv_patch_size))
            }
            _ => Ok((self.pred_len, 1)),
        }
    }

    pub fn n_tokens(&self) -> Result<usize, FutureCvWorldError> {
        let (_, n_patches) = self.resolved_cv_patch()?;
        self.n_future_cv_features
            .checked_mul(n_patches)
            .and_then(|cv_tokens| self.n_hist_features.checked_add(cv_tokens))
            .ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "n_tokens",
                    ORIGIN,
                    "变量 token 数量溢出",
                )
            })
    }

    pub fn is_cv_inject_frozen(&self) -> Result<bool, FutureCvWorldError> {
        Ok(self.normalized_cv_injection_mode()? == "residual_film" && self.cv_inject_freeze)
    }

    fn lf_hidden(&self) -> usize {
        self.d_model.saturating_mul(2).max(64)
    }

    pub fn validate(&self) -> Result<(), FutureCvWorldError> {
        if !matches!(
            self.task_name.as_str(),
            "long_term_forecast" | "short_term_forecast"
        ) {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::UnsupportedTask,
                "task_name",
                ORIGIN,
                "FutureCVInvertedWorldModel 仅支持预测任务",
            ));
        }
        if self.n_hist_features == 0
            || self.n_future_cv_features == 0
            || self.n_quality_features == 0
            || self.seq_len == 0
            || self.pred_len == 0
            || self.c_out == 0
            || self.d_model == 0
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "dimensions",
                ORIGIN,
                "特征维度、窗口长度、输出维与模型宽度须为正整数",
            ));
        }
        let _ = self.output_var_start()?;
        let cv_flat = self
            .pred_len
            .checked_mul(self.n_future_cv_features)
            .ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "dimensions",
                    ORIGIN,
                    "模型内部张量维度溢出",
                )
            })?;
        let out_flat = self.pred_len.checked_mul(self.c_out).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "dimensions",
                ORIGIN,
                "模型内部张量维度溢出",
            )
        })?;
        let _ = self
            .d_model
            .checked_mul(FFN_MULT)
            .and_then(|_| cv_flat.checked_mul(out_flat))
            .ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "dimensions",
                    ORIGIN,
                    "模型内部张量维度溢出",
                )
            })?;
        check_dropout_zero(self.dropout, ORIGIN)?;
        if !self.main_residual_scale.is_finite() {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "main_residual_scale",
                ORIGIN,
                "main_residual_scale 须为有限浮点数",
            ));
        }
        let _ = self.normalized_main_output_mode()?;
        if !self.hybrid_direct_residual_blend.is_finite()
            || !(0.0..=1.0).contains(&self.hybrid_direct_residual_blend)
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "hybrid_direct_residual_blend",
                ORIGIN,
                "invalid_hybrid_direct_residual_blend",
            ));
        }
        let _ = self.resolved_cv_patch()?;
        let _ = self.n_tokens()?;
        let inj_mode = self.normalized_cv_injection_mode()?;
        if inj_mode == "residual_film" {
            if !self.cv_injection_gamma_init.is_finite() {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "cv_injection_gamma_init",
                    ORIGIN,
                    "cv_injection_gamma_init 须为有限浮点数",
                ));
            }
            if !self.cv_inject_init_gain.is_finite() {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "cv_inject_init_gain",
                    ORIGIN,
                    "cv_inject_init_gain 须为有限浮点数",
                ));
            }
        }
        Ok(())
    }
}

/// `FutureCVInvertedWorldModel` 前向输出（含训练诊断辅助张量）。
#[derive(Clone, Debug)]
pub struct Output {
    pub y_main: Tensor,
    pub y_fcao_alias: Tensor,
    pub main_delta_output: Tensor,
    pub main_direct_output: Tensor,
}

#[derive(Clone, Debug)]
struct TransformerBlock {
    norm1: FcvLayerNorm,
    attn: MultiheadAttention,
    norm2: FcvLayerNorm,
    ffn_0: FcvLinear,
    ffn_3: FcvLinear,
}

impl TransformerBlock {
    fn add_keys(prefix: &str, expected: &mut BTreeSet<String>) {
        FcvLayerNorm::add_keys(&format!("{prefix}.norm1"), expected);
        MultiheadAttention::add_keys(&format!("{prefix}.attn"), expected);
        FcvLayerNorm::add_keys(&format!("{prefix}.norm2"), expected);
        FcvLinear::add_keys(&format!("{prefix}.ffn.0"), expected);
        FcvLinear::add_keys(&format!("{prefix}.ffn.3"), expected);
    }

    fn init_params(
        spec: &FutureCvInitSpec,
        seed: u64,
        prefix: &str,
        d_model: usize,
        out: &mut NamedTensors,
    ) -> Result<(), FutureCvWorldError> {
        let ffn_dim = d_model * FFN_MULT;
        FcvLayerNorm::init_params(spec, seed, &format!("{prefix}.norm1"), d_model, out, ORIGIN)?;
        MultiheadAttention::init_params(
            spec,
            seed,
            &format!("{prefix}.attn"),
            d_model,
            out,
            ORIGIN,
        )?;
        FcvLayerNorm::init_params(spec, seed, &format!("{prefix}.norm2"), d_model, out, ORIGIN)?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}.ffn.0"),
            d_model,
            ffn_dim,
            out,
            ORIGIN,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            &format!("{prefix}.ffn.3"),
            ffn_dim,
            d_model,
            out,
            ORIGIN,
        )?;
        Ok(())
    }

    fn from_named(
        prefix: &str,
        d_model: usize,
        n_heads: usize,
        params: &NamedTensors,
    ) -> Result<Self, FutureCvWorldError> {
        let ffn_dim = d_model * FFN_MULT;
        Ok(Self {
            norm1: FcvLayerNorm::from_named(
                &format!("{prefix}.norm1"),
                d_model,
                NORM_EPS,
                params,
                ORIGIN,
            )?,
            attn: MultiheadAttention::from_named(
                &format!("{prefix}.attn"),
                d_model,
                n_heads,
                params,
                ORIGIN,
            )?,
            norm2: FcvLayerNorm::from_named(
                &format!("{prefix}.norm2"),
                d_model,
                NORM_EPS,
                params,
                ORIGIN,
            )?,
            ffn_0: FcvLinear::from_named(
                &format!("{prefix}.ffn.0"),
                d_model,
                ffn_dim,
                params,
                ORIGIN,
            )?,
            ffn_3: FcvLinear::from_named(
                &format!("{prefix}.ffn.3"),
                ffn_dim,
                d_model,
                params,
                ORIGIN,
            )?,
        })
    }

    fn insert_params(&self, prefix: &str, out: &mut NamedTensors) {
        self.norm1.insert_params(&format!("{prefix}.norm1"), out);
        self.attn.insert_params(&format!("{prefix}.attn"), out);
        self.norm2.insert_params(&format!("{prefix}.norm2"), out);
        self.ffn_0.insert_params(&format!("{prefix}.ffn.0"), out);
        self.ffn_3.insert_params(&format!("{prefix}.ffn.3"), out);
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, FutureCvWorldError> {
        let x_norm = self.norm1.forward(x, ORIGIN, "encoder.norm1")?;
        let attn_out = self.attn.forward_self(&x_norm, ORIGIN, "encoder.attn")?;
        let x = x
            .add(&attn_out)
            .map_err(|e| tensor_err(ORIGIN, "encoder.attn_res", e))?;
        let ffn_in = self.norm2.forward(&x, ORIGIN, "encoder.norm2")?;
        let ffn_h = self
            .ffn_0
            .forward(&ffn_in, ORIGIN, "encoder.ffn.0")?
            .gelu_erf()
            .map_err(|e| tensor_err(ORIGIN, "encoder.ffn.gelu", e))?;
        let ffn_out = self.ffn_3.forward(&ffn_h, ORIGIN, "encoder.ffn.3")?;
        x.add(&ffn_out)
            .map_err(|e| tensor_err(ORIGIN, "encoder.ffn_res", e))
    }
}

/// 构造确定性正交矩阵（行列中较短一维正交单位化并乘以 `gain`，精确对齐 `nn.init.orthogonal_` 数学契约）。
fn deterministic_orthogonal(
    spec: &FutureCvInitSpec,
    seed: u64,
    key: &str,
    rows: usize,
    cols: usize,
    gain: f64,
) -> Result<Tensor, FutureCvWorldError> {
    let total = rows.checked_mul(cols).ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            key,
            ORIGIN,
            "正交矩阵元素数溢出",
        )
    })?;
    if total == 0 {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            key,
            ORIGIN,
            "正交矩阵维度须为正",
        ));
    }
    let raw = spec.gen_tensor(seed, key, &[rows, cols], ORIGIN)?;
    let vals = raw
        .flatten_all()
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| tensor_err(ORIGIN, key, e))?;
    if vals.len() != total {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::Tensor,
            key,
            ORIGIN,
            "正交初始化张量元素数与形状不符",
        ));
    }
    let transposed = rows < cols;
    let m = if transposed { cols } else { rows };
    let n = if transposed { rows } else { cols };
    // 工作矩阵按 n 条长度为 m 的向量组织
    let mut vecs: Vec<Vec<f64>> = vec![vec![0.0_f64; m]; n];
    for r in 0..rows {
        for c in 0..cols {
            let v = vals[r * cols + c] as f64;
            if transposed {
                vecs[r][c] = v;
            } else {
                vecs[c][r] = v;
            }
        }
    }
    for i in 0..n {
        let (prev, rest) = vecs.split_at_mut(i);
        let cur = &mut rest[0];
        for _pass in 0..2 {
            for basis in prev.iter() {
                let dot: f64 = cur.iter().zip(basis.iter()).map(|(a, b)| a * b).sum();
                for (a, b) in cur.iter_mut().zip(basis.iter()) {
                    *a -= dot * *b;
                }
            }
        }
        let mut norm = cur.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !norm.is_finite() || norm < 1e-12 {
            // 退化回退：选取与已正交向量组最正交的标准基向量
            let mut best_norm = -1.0_f64;
            let mut best_vec = vec![0.0_f64; m];
            for k in 0..m {
                let mut cand = vec![0.0_f64; m];
                cand[k] = 1.0_f64;
                for basis in prev.iter() {
                    let dot: f64 = cand.iter().zip(basis.iter()).map(|(a, b)| a * b).sum();
                    for (a, b) in cand.iter_mut().zip(basis.iter()) {
                        *a -= dot * *b;
                    }
                }
                let cn = cand.iter().map(|v| v * v).sum::<f64>().sqrt();
                if cn > best_norm {
                    best_norm = cn;
                    best_vec = cand;
                }
            }
            *cur = best_vec;
            norm = best_norm.max(1e-12);
        }
        for v in cur.iter_mut() {
            *v /= norm;
        }
    }
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let v = if transposed { vecs[r][c] } else { vecs[c][r] };
            out[r * cols + c] = (v * gain) as f32;
        }
    }
    Tensor::from_vec(out, (rows, cols), &Device::Cpu).map_err(|e| tensor_err(ORIGIN, key, e))
}

/// `FutureCVInvertedWorldModel` 纯 Rust CPU 实现。
#[derive(Clone, Debug)]
pub struct FutureCVInvertedWorldModel {
    pub config: Config,
    output_var_start: usize,
    cv_patch_size: usize,
    cv_n_patches: usize,
    cv_inject_frozen: bool,
    hist_revin: RevIN,
    cv_revin: RevIN,
    hist_embed: FcvLinear,
    cv_embed: FcvLinear,
    lf_film_0: FcvLinear,
    lf_film_2: FcvLinear,
    encoder: Vec<TransformerBlock>,
    encoder_norm: FcvLayerNorm,
    decoder: FcvLinear,
    cv_inject_proj: Option<FcvLinear>,
    cv_inject_gamma: Option<Tensor>,
}

impl FutureCVInvertedWorldModel {
    pub fn expected_param_keys(cfg: &Config) -> Result<BTreeSet<String>, FutureCvWorldError> {
        cfg.validate()?;
        let mut keys = BTreeSet::new();
        if cfg.inverted_revin_affine {
            keys.insert("hist_revin.affine_weight".to_owned());
            keys.insert("hist_revin.affine_bias".to_owned());
            keys.insert("cv_revin.affine_weight".to_owned());
            keys.insert("cv_revin.affine_bias".to_owned());
        }
        FcvLinear::add_keys("hist_embed", &mut keys);
        FcvLinear::add_keys("cv_embed", &mut keys);
        FcvLinear::add_keys("lf_film.0", &mut keys);
        FcvLinear::add_keys("lf_film.2", &mut keys);
        for i in 0..cfg.e_layers {
            TransformerBlock::add_keys(&format!("encoder.{i}"), &mut keys);
        }
        FcvLayerNorm::add_keys("encoder_norm", &mut keys);
        FcvLinear::add_keys("decoder", &mut keys);
        if cfg.normalized_cv_injection_mode()? == "residual_film" && !cfg.cv_inject_freeze {
            FcvLinear::add_keys("cv_inject_proj", &mut keys);
            keys.insert("cv_inject_gamma".to_owned());
        }
        Ok(keys)
    }

    pub fn expected_f32_buffer_keys(cfg: &Config) -> Result<BTreeSet<String>, FutureCvWorldError> {
        cfg.validate()?;
        let mut keys = BTreeSet::new();
        if cfg.is_cv_inject_frozen()? {
            FcvLinear::add_keys("cv_inject_proj", &mut keys);
            keys.insert("cv_inject_gamma".to_owned());
        }
        Ok(keys)
    }

    pub fn init(
        cfg: Config,
        spec: &FutureCvInitSpec,
        seed: u64,
    ) -> Result<Self, FutureCvWorldError> {
        cfg.validate()?;
        spec.validate(ORIGIN)?;
        let d = cfg.d_model;
        let lf_h = cfg.lf_hidden();
        let (cv_patch_size, _) = cfg.resolved_cv_patch()?;

        let mut params = NamedTensors::new();
        let mut buffers = NamedTensors::new();

        if cfg.inverted_revin_affine {
            params.insert(
                "hist_revin.affine_weight".to_owned(),
                spec.gen_tensor(
                    seed,
                    "hist_revin.affine_weight",
                    &[cfg.n_hist_features],
                    ORIGIN,
                )?,
            );
            params.insert(
                "hist_revin.affine_bias".to_owned(),
                spec.gen_tensor(
                    seed,
                    "hist_revin.affine_bias",
                    &[cfg.n_hist_features],
                    ORIGIN,
                )?,
            );
            params.insert(
                "cv_revin.affine_weight".to_owned(),
                spec.gen_tensor(
                    seed,
                    "cv_revin.affine_weight",
                    &[cfg.n_future_cv_features],
                    ORIGIN,
                )?,
            );
            params.insert(
                "cv_revin.affine_bias".to_owned(),
                spec.gen_tensor(
                    seed,
                    "cv_revin.affine_bias",
                    &[cfg.n_future_cv_features],
                    ORIGIN,
                )?,
            );
        }

        FcvLinear::init_params(
            spec,
            seed,
            "hist_embed",
            cfg.seq_len,
            d,
            &mut params,
            ORIGIN,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            "cv_embed",
            cv_patch_size,
            d,
            &mut params,
            ORIGIN,
        )?;
        FcvLinear::init_params(
            spec,
            seed,
            "lf_film.0",
            cfg.n_quality_features,
            lf_h,
            &mut params,
            ORIGIN,
        )?;
        FcvLinear::init_params(spec, seed, "lf_film.2", lf_h, d * 2, &mut params, ORIGIN)?;

        for i in 0..cfg.e_layers {
            TransformerBlock::init_params(spec, seed, &format!("encoder.{i}"), d, &mut params)?;
        }
        FcvLayerNorm::init_params(spec, seed, "encoder_norm", d, &mut params, ORIGIN)?;
        FcvLinear::init_params(spec, seed, "decoder", d, cfg.pred_len, &mut params, ORIGIN)?;

        if cfg.normalized_cv_injection_mode()? == "residual_film" {
            let cv_flat_dim = cfg.pred_len * cfg.n_future_cv_features;
            let out_flat_dim = cfg.pred_len * cfg.c_out;
            if cfg.cv_inject_freeze {
                let w = deterministic_orthogonal(
                    spec,
                    seed,
                    "cv_inject_proj.weight",
                    out_flat_dim,
                    cv_flat_dim,
                    cfg.cv_inject_init_gain,
                )?;
                let b = Tensor::zeros(out_flat_dim, DType::F32, &Device::Cpu)
                    .map_err(|e| tensor_err(ORIGIN, "cv_inject_proj.bias", e))?;
                let gamma = Tensor::new(cfg.cv_injection_gamma_init as f32, &Device::Cpu)
                    .map_err(|e| tensor_err(ORIGIN, "cv_inject_gamma", e))?;
                buffers.insert("cv_inject_proj.weight".to_owned(), w);
                buffers.insert("cv_inject_proj.bias".to_owned(), b);
                buffers.insert("cv_inject_gamma".to_owned(), gamma);
            } else {
                FcvLinear::init_params(
                    spec,
                    seed,
                    "cv_inject_proj",
                    cv_flat_dim,
                    out_flat_dim,
                    &mut params,
                    ORIGIN,
                )?;
                params.insert(
                    "cv_inject_gamma".to_owned(),
                    spec.gen_tensor(seed, "cv_inject_gamma", &[], ORIGIN)?,
                );
            }
        }

        Self::from_named_and_buffers(cfg, &params, &buffers)
    }

    pub fn from_named(cfg: Config, params: &NamedTensors) -> Result<Self, FutureCvWorldError> {
        let empty = NamedTensors::new();
        Self::from_named_and_buffers(cfg, params, &empty)
    }

    pub fn from_named_and_buffers(
        cfg: Config,
        params: &NamedTensors,
        buffers: &NamedTensors,
    ) -> Result<Self, FutureCvWorldError> {
        cfg.validate()?;
        let expected_params = Self::expected_param_keys(&cfg)?;
        let expected_bufs = Self::expected_f32_buffer_keys(&cfg)?;
        check_exact_keys(params, &expected_params, ORIGIN, "参数")?;
        check_exact_keys(buffers, &expected_bufs, ORIGIN, "缓冲")?;
        for (k, t) in params {
            check_finite_f32(t, ORIGIN, k)?;
        }
        for (k, t) in buffers {
            check_finite_f32(t, ORIGIN, k)?;
        }

        let d = cfg.d_model;
        let lf_h = cfg.lf_hidden();
        let n_heads = cfg.resolved_n_heads();
        let output_var_start = cfg.output_var_start()?;
        let (cv_patch_size, cv_n_patches) = cfg.resolved_cv_patch()?;
        let cv_inject_frozen = cfg.is_cv_inject_frozen()?;

        let (hist_w, hist_b, cv_w, cv_b) = if cfg.inverted_revin_affine {
            (
                Some(require_f32(
                    params,
                    "hist_revin.affine_weight",
                    &[cfg.n_hist_features],
                    ORIGIN,
                )?),
                Some(require_f32(
                    params,
                    "hist_revin.affine_bias",
                    &[cfg.n_hist_features],
                    ORIGIN,
                )?),
                Some(require_f32(
                    params,
                    "cv_revin.affine_weight",
                    &[cfg.n_future_cv_features],
                    ORIGIN,
                )?),
                Some(require_f32(
                    params,
                    "cv_revin.affine_bias",
                    &[cfg.n_future_cv_features],
                    ORIGIN,
                )?),
            )
        } else {
            (None, None, None, None)
        };
        let hist_revin = RevIN {
            num_features: cfg.n_hist_features,
            eps: NORM_EPS,
            subtract_last: false,
            affine_weight: hist_w,
            affine_bias: hist_b,
        };
        let cv_revin = RevIN {
            num_features: cfg.n_future_cv_features,
            eps: NORM_EPS,
            subtract_last: false,
            affine_weight: cv_w,
            affine_bias: cv_b,
        };

        let hist_embed = FcvLinear::from_named("hist_embed", cfg.seq_len, d, params, ORIGIN)?;
        let cv_embed = FcvLinear::from_named("cv_embed", cv_patch_size, d, params, ORIGIN)?;
        let lf_film_0 =
            FcvLinear::from_named("lf_film.0", cfg.n_quality_features, lf_h, params, ORIGIN)?;
        let lf_film_2 = FcvLinear::from_named("lf_film.2", lf_h, d * 2, params, ORIGIN)?;

        let mut encoder = Vec::with_capacity(cfg.e_layers);
        for i in 0..cfg.e_layers {
            encoder.push(TransformerBlock::from_named(
                &format!("encoder.{i}"),
                d,
                n_heads,
                params,
            )?);
        }
        let encoder_norm = FcvLayerNorm::from_named("encoder_norm", d, NORM_EPS, params, ORIGIN)?;
        let decoder = FcvLinear::from_named("decoder", d, cfg.pred_len, params, ORIGIN)?;

        let (cv_inject_proj, cv_inject_gamma) =
            if cfg.normalized_cv_injection_mode()? == "residual_film" {
                let cv_flat_dim = cfg.pred_len * cfg.n_future_cv_features;
                let out_flat_dim = cfg.pred_len * cfg.c_out;
                if cv_inject_frozen {
                    let raw_proj = FcvLinear::from_named(
                        "cv_inject_proj",
                        cv_flat_dim,
                        out_flat_dim,
                        buffers,
                        ORIGIN,
                    )?;
                    let detached_proj = FcvLinear {
                        in_dim: raw_proj.in_dim,
                        out_dim: raw_proj.out_dim,
                        weight: raw_proj.weight.detach(),
                        bias: raw_proj.bias.detach(),
                    };
                    let gamma = require_f32(buffers, "cv_inject_gamma", &[], ORIGIN)?.detach();
                    (Some(detached_proj), Some(gamma))
                } else {
                    let proj = FcvLinear::from_named(
                        "cv_inject_proj",
                        cv_flat_dim,
                        out_flat_dim,
                        params,
                        ORIGIN,
                    )?;
                    let gamma = require_f32(params, "cv_inject_gamma", &[], ORIGIN)?;
                    (Some(proj), Some(gamma))
                }
            } else {
                (None, None)
            };

        Ok(Self {
            config: cfg,
            output_var_start,
            cv_patch_size,
            cv_n_patches,
            cv_inject_frozen,
            hist_revin,
            cv_revin,
            hist_embed,
            cv_embed,
            lf_film_0,
            lf_film_2,
            encoder,
            encoder_norm,
            decoder,
            cv_inject_proj,
            cv_inject_gamma,
        })
    }

    pub fn rebind_vars(&self, vars: &NamedTensors) -> Result<Self, FutureCvWorldError> {
        let bufs = self.f32_buffers()?;
        Self::from_named_and_buffers(self.config.clone(), vars, &bufs)
    }

    pub fn output_var_start(&self) -> usize {
        self.output_var_start
    }

    pub fn n_tokens(&self) -> usize {
        self.config.n_hist_features + self.config.n_future_cv_features * self.cv_n_patches
    }

    pub fn is_cv_inject_frozen(&self) -> bool {
        self.cv_inject_frozen
    }

    pub fn is_responsive_config(&self) -> bool {
        let scale_active = match self.config.normalized_main_output_mode() {
            Ok("direct") => true,
            Ok("hybrid") => {
                let blend = self.config.hybrid_direct_residual_blend;
                let eff_scale = (1.0 - blend) * self.config.main_residual_scale + blend;
                (self.config.main_residual_scale != 0.0 || blend > 0.0) && eff_scale != 0.0
            }
            _ => false,
        };
        let cv_input_active = self
            .cv_revin
            .affine_weight
            .as_ref()
            .is_none_or(tensor_has_nonzero_f32);
        let encoder_path_active = !self.encoder.is_empty()
            && tensor_has_nonzero_f32(&self.cv_embed.weight)
            && tensor_has_nonzero_f32(&self.decoder.weight);
        let inject_path_active = match (&self.cv_inject_proj, &self.cv_inject_gamma) {
            (Some(proj), Some(gamma)) => {
                tensor_has_nonzero_f32(&proj.weight) && tensor_has_nonzero_f32(gamma)
            }
            _ => false,
        };
        scale_active && cv_input_active && (encoder_path_active || inject_path_active)
    }

    pub fn can_respond(&self) -> bool {
        self.is_responsive_config()
    }

    pub fn require_respond(&self) -> Result<&dyn Respond, FutureCvError> {
        if !self.can_respond() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::UnsupportedCapability,
                "Respond",
                ORIGIN,
                "当前配置或权重未证实对 future_cv 敏感，禁止声明 Respond",
            ));
        }
        Ok(self)
    }

    pub fn input_channels(&self) -> usize {
        self.config.n_hist_features
    }

    pub fn encode_safetensors(&self) -> Result<Vec<u8>, FutureCvWorldError> {
        let params = self.named_parameters();
        let f32_bufs = self.f32_buffers()?;
        let i64_bufs = self.i64_buffers();
        encode_future_cv_world_safetensors(&params, &f32_bufs, &i64_bufs)
    }

    pub fn decode_from_safetensors(cfg: Config, bytes: &[u8]) -> Result<Self, FutureCvWorldError> {
        cfg.validate()?;
        let (f32_all, i64_bufs) = decode_future_cv_world_safetensors(bytes)?;
        if let Some(key) = i64_bufs.keys().next() {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                key.clone(),
                ORIGIN,
                "该模型不包含整数缓冲区",
            ));
        }
        let param_keys = Self::expected_param_keys(&cfg)?;
        let buf_keys = Self::expected_f32_buffer_keys(&cfg)?;
        let mut params = NamedTensors::new();
        let mut bufs = NamedTensors::new();
        for (k, v) in f32_all {
            if param_keys.contains(&k) {
                params.insert(k, v);
            } else if buf_keys.contains(&k) {
                bufs.insert(k, v);
            } else {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::IncompatibleCheckpoint,
                    k,
                    ORIGIN,
                    "存在未登记的检查点键",
                ));
            }
        }
        Self::from_named_and_buffers(cfg, &params, &bufs)
    }

    fn apply_main_residual_baseline(
        &self,
        future_delta: &Tensor,
        y_baseline: Option<&Tensor>,
    ) -> Result<Tensor, FutureCvWorldError> {
        let mode = self.config.normalized_main_output_mode()?;
        let Some(yb) = y_baseline else {
            return Ok(future_delta.clone());
        };
        if mode == "direct" {
            return Ok(future_delta.clone());
        }
        if yb.dims() != future_delta.dims() {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "y_baseline",
                ORIGIN,
                "baseline_shape_mismatch",
            ));
        }
        check_finite_f32(yb, ORIGIN, "y_baseline")?;
        let direct_output = yb
            .add(future_delta)
            .map_err(|e| tensor_err(ORIGIN, "direct_output", e))?;
        let residual_output = future_delta
            .affine(self.config.main_residual_scale, 0.0)
            .and_then(|scaled| yb.add(&scaled))
            .map_err(|e| tensor_err(ORIGIN, "residual_output", e))?;
        let blend = self.config.hybrid_direct_residual_blend;
        if blend <= 0.0 {
            return Ok(residual_output);
        }
        let r_part = residual_output
            .affine(1.0 - blend, 0.0)
            .map_err(|e| tensor_err(ORIGIN, "hybrid_blend_res", e))?;
        let d_part = direct_output
            .affine(blend, 0.0)
            .map_err(|e| tensor_err(ORIGIN, "hybrid_blend_dir", e))?;
        r_part
            .add(&d_part)
            .map_err(|e| tensor_err(ORIGIN, "hybrid_blend", e))
    }

    pub fn forward(
        &self,
        x_hist: &Tensor,
        quality_ctx: &Tensor,
        future_cv: &Tensor,
        y_baseline: Option<&Tensor>,
        y_history: Option<&Tensor>,
    ) -> Result<Output, FutureCvWorldError> {
        let _ = y_history;
        check_finite_f32(x_hist, ORIGIN, "x_hist")?;
        check_finite_f32(quality_ctx, ORIGIN, "quality_ctx")?;
        check_finite_f32(future_cv, ORIGIN, "future_cv")?;

        let (batch, seq_len, n_hist) = x_hist
            .dims3()
            .map_err(|e| tensor_err(ORIGIN, "x_hist", e))?;
        let (q_batch, n_qual) = quality_ctx
            .dims2()
            .map_err(|e| tensor_err(ORIGIN, "quality_ctx", e))?;
        let (f_batch, horizon, n_cv) = future_cv
            .dims3()
            .map_err(|e| tensor_err(ORIGIN, "future_cv", e))?;
        if batch == 0 || seq_len != self.config.seq_len || n_hist != self.config.n_hist_features {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "x_hist",
                ORIGIN,
                "x_hist 形状或通道数与配置不符",
            ));
        }
        if q_batch != batch || n_qual != self.config.n_quality_features {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "quality_ctx",
                ORIGIN,
                "quality_ctx 批次或通道数与配置不符",
            ));
        }
        if f_batch != batch
            || horizon != self.config.pred_len
            || n_cv != self.config.n_future_cv_features
        {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "future_cv",
                ORIGIN,
                "future_cv 批次、预测长度或通道数与配置不符",
            ));
        }

        // 1. RevIN 归一化历史与未来 CV
        let (h_norm, hist_stats) = self
            .hist_revin
            .norm(x_hist)
            .map_err(|e| tensor_err(ORIGIN, "hist_revin", e))?;
        let (cv_norm, _) = self
            .cv_revin
            .norm(future_cv)
            .map_err(|e| tensor_err(ORIGIN, "cv_revin", e))?;

        // 2. 变量轴倒置嵌入
        let h_transposed = h_norm
            .transpose(1, 2)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(ORIGIN, "h_transpose", e))?;
        let h_tokens = self
            .hist_embed
            .forward(&h_transposed, ORIGIN, "hist_embed")?;

        let cv_transposed = cv_norm
            .transpose(1, 2)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(ORIGIN, "cv_transpose", e))?;
        let cv_tokens = if self.config.normalized_cv_encoder_mode()? == "patch" {
            let cv_patches = cv_transposed
                .reshape((batch, n_cv, self.cv_n_patches, self.cv_patch_size))
                .map_err(|e| tensor_err(ORIGIN, "cv_patches", e))?;
            self.cv_embed
                .forward(&cv_patches, ORIGIN, "cv_embed")?
                .reshape((batch, n_cv * self.cv_n_patches, self.config.d_model))
                .map_err(|e| tensor_err(ORIGIN, "cv_tokens_patch", e))?
        } else {
            self.cv_embed.forward(&cv_transposed, ORIGIN, "cv_embed")?
        };
        let tokens = Tensor::cat(&[&h_tokens, &cv_tokens], 1)
            .map_err(|e| tensor_err(ORIGIN, "tokens_cat", e))?;

        // 3. 低频 FiLM 全局调制所有变量 token
        let d = self.config.d_model;
        let lf_h = self
            .lf_film_0
            .forward(quality_ctx, ORIGIN, "lf_film.0")?
            .gelu_erf()
            .map_err(|e| tensor_err(ORIGIN, "lf_film.gelu", e))?;
        let gamma_beta = self.lf_film_2.forward(&lf_h, ORIGIN, "lf_film.2")?;
        let gamma = gamma_beta
            .narrow(1, 0, d)
            .and_then(|t| t.unsqueeze(1))
            .map_err(|e| tensor_err(ORIGIN, "lf_film.gamma", e))?;
        let beta = gamma_beta
            .narrow(1, d, d)
            .and_then(|t| t.unsqueeze(1))
            .map_err(|e| tensor_err(ORIGIN, "lf_film.beta", e))?;
        let scale = gamma
            .tanh()
            .and_then(|t| t.affine(1.0, 1.0))
            .map_err(|e| tensor_err(ORIGIN, "lf_film.scale", e))?;
        let mut tokens = tokens
            .broadcast_mul(&scale)
            .and_then(|t| t.broadcast_add(&beta))
            .map_err(|e| tensor_err(ORIGIN, "lf_film.out", e))?;

        // 4. 变量轴自注意力编码器
        for block in &self.encoder {
            tokens = block.forward(&tokens)?;
        }
        let tokens = self.encoder_norm.forward(&tokens, ORIGIN, "encoder_norm")?;

        // 5. 解码输出变量后缀
        let output_tokens = tokens
            .narrow(1, self.output_var_start, self.config.c_out)
            .map_err(|e| tensor_err(ORIGIN, "output_tokens", e))?;
        let y_pred_per_var = self.decoder.forward(&output_tokens, ORIGIN, "decoder")?;
        let mut y_pred = y_pred_per_var
            .transpose(1, 2)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(ORIGIN, "y_pred", e))?;

        // 5.5 Path B: 强制未来 CV 残差注入
        if let (Some(proj), Some(gamma_scalar)) = (&self.cv_inject_proj, &self.cv_inject_gamma) {
            let cv_flat = cv_norm
                .contiguous()
                .and_then(|t| t.reshape((batch, self.config.pred_len * n_cv)))
                .map_err(|e| tensor_err(ORIGIN, "cv_flat", e))?;
            let cv_inject = proj
                .forward(&cv_flat, ORIGIN, "cv_inject_proj")?
                .reshape((batch, self.config.pred_len, self.config.c_out))
                .map_err(|e| tensor_err(ORIGIN, "cv_inject", e))?;
            let gamma_tanh = gamma_scalar
                .tanh()
                .and_then(|t| t.reshape((1, 1, 1)))
                .map_err(|e| tensor_err(ORIGIN, "cv_inject_gamma", e))?;
            let scaled_inject = cv_inject
                .broadcast_mul(&gamma_tanh)
                .map_err(|e| tensor_err(ORIGIN, "cv_inject_scaled", e))?;
            y_pred = y_pred
                .add(&scaled_inject)
                .map_err(|e| tensor_err(ORIGIN, "cv_inject_add", e))?;
        }

        // 6. RevIN 输出子域反归一化
        let y_pred_full = if self.output_var_start == 0 {
            y_pred
        } else {
            let pad = Tensor::zeros(
                (batch, self.config.pred_len, self.output_var_start),
                DType::F32,
                y_pred.device(),
            )
            .map_err(|e| tensor_err(ORIGIN, "denorm_pad", e))?;
            Tensor::cat(&[&pad, &y_pred], 2).map_err(|e| tensor_err(ORIGIN, "denorm_cat", e))?
        };
        let y_pred_denorm = self
            .hist_revin
            .denorm(&y_pred_full, &hist_stats)
            .map_err(|e| tensor_err(ORIGIN, "hist_revin.denorm", e))?;
        let future_delta = y_pred_denorm
            .narrow(2, self.output_var_start, self.config.c_out)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(ORIGIN, "future_delta", e))?;

        // 7. 基线残差融合与末通道别名
        let y_main = self.apply_main_residual_baseline(&future_delta, y_baseline)?;
        let y_fcao_alias = fcao_alias_from_main(&y_main, ORIGIN)?;

        // 8. 辅助诊断输出
        let main_direct_output = match y_baseline {
            Some(yb) if yb.dims() == future_delta.dims() => {
                check_finite_f32(yb, ORIGIN, "y_baseline")?;
                yb.add(&future_delta)
                    .map_err(|e| tensor_err(ORIGIN, "main_direct_output", e))?
            }
            _ => y_main.clone(),
        };

        Ok(Output {
            y_main,
            y_fcao_alias,
            main_delta_output: future_delta,
            main_direct_output,
        })
    }
}

impl FutureCvWorldModel for FutureCVInvertedWorldModel {
    fn id(&self) -> &'static str {
        ORIGIN
    }

    fn task(&self) -> &str {
        &self.config.task_name
    }

    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        if let Some(w) = &self.hist_revin.affine_weight {
            out.insert("hist_revin.affine_weight".to_owned(), w.clone());
        }
        if let Some(b) = &self.hist_revin.affine_bias {
            out.insert("hist_revin.affine_bias".to_owned(), b.clone());
        }
        if let Some(w) = &self.cv_revin.affine_weight {
            out.insert("cv_revin.affine_weight".to_owned(), w.clone());
        }
        if let Some(b) = &self.cv_revin.affine_bias {
            out.insert("cv_revin.affine_bias".to_owned(), b.clone());
        }
        self.hist_embed.insert_params("hist_embed", &mut out);
        self.cv_embed.insert_params("cv_embed", &mut out);
        self.lf_film_0.insert_params("lf_film.0", &mut out);
        self.lf_film_2.insert_params("lf_film.2", &mut out);
        for (i, block) in self.encoder.iter().enumerate() {
            block.insert_params(&format!("encoder.{i}"), &mut out);
        }
        self.encoder_norm.insert_params("encoder_norm", &mut out);
        self.decoder.insert_params("decoder", &mut out);
        if !self.cv_inject_frozen {
            if let Some(proj) = &self.cv_inject_proj {
                proj.insert_params("cv_inject_proj", &mut out);
            }
            if let Some(gamma) = &self.cv_inject_gamma {
                out.insert("cv_inject_gamma".to_owned(), gamma.clone());
            }
        }
        out
    }

    fn f32_buffers(&self) -> Result<NamedTensors, FutureCvWorldError> {
        let mut out = NamedTensors::new();
        if self.cv_inject_frozen {
            if let Some(proj) = &self.cv_inject_proj {
                proj.insert_params("cv_inject_proj", &mut out);
            }
            if let Some(gamma) = &self.cv_inject_gamma {
                out.insert("cv_inject_gamma".to_owned(), gamma.clone());
            }
        }
        Ok(out)
    }

    fn config_json(&self) -> Result<Value, FutureCvWorldError> {
        serde_json::to_value(&self.config).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "config",
                ORIGIN,
                "模型配置 JSON 序列化失败",
            )
        })
    }
}

impl Respond for FutureCVInvertedWorldModel {
    fn respond_forward(
        &self,
        inputs: &FutureCvInputs<'_>,
    ) -> Result<FutureCvOutput, FutureCvError> {
        if !self.can_respond() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::UnsupportedCapability,
                "Respond",
                ORIGIN,
                "当前配置或权重未证实对 future_cv 敏感，禁止调用 Respond",
            ));
        }
        let out = self.forward(
            inputs.x_hist,
            inputs.quality_ctx,
            inputs.future_cv,
            inputs.y_baseline,
            inputs.y_history,
        )?;
        Ok(FutureCvOutput::Joint {
            y_main: out.y_main,
            y_quality: out.y_fcao_alias,
            aux: Some(FutureCvAux {
                main_delta_output: out.main_delta_output,
                main_direct_output: out.main_direct_output,
            }),
        })
    }
}
