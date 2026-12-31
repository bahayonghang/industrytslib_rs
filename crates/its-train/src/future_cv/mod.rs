//! 双输入训练器（`direct:training:dual_input`，Issue #20）：掩码归并、质量损失、梯度累积裁剪、两阶段冻结与严格续训。

use std::collections::{BTreeMap, BTreeSet};

use candle_core::{DType, Device, Tensor};
use its_core::RunContext;
use its_models::future_cv::{
    Buffers, FutureCvConfig, FutureCvError, FutureCvErrorKind, FutureCvInputs, FutureCvModel, Named,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub mod reference;

pub const DUAL_INPUT_TRAINER_ID: &str = "direct:training:dual_input";

fn t_err(field: &str, err: candle_core::Error) -> FutureCvError {
    FutureCvError::new(
        FutureCvErrorKind::Tensor,
        field,
        DUAL_INPUT_TRAINER_ID,
        err.to_string(),
    )
}

fn cfg_err(field: &str, reason: impl Into<String>) -> FutureCvError {
    FutureCvError::new(
        FutureCvErrorKind::InvalidConfig,
        field,
        DUAL_INPUT_TRAINER_ID,
        reason,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualityLossType {
    Mse,
    SmoothL1,
    Correntropy,
}

impl QualityLossType {
    pub fn parse(raw: &str) -> Result<Self, FutureCvError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mse" => Ok(Self::Mse),
            "smooth_l1" => Ok(Self::SmoothL1),
            "correntropy" => Ok(Self::Correntropy),
            other => Err(cfg_err(
                "quality_loss_type",
                format!("未知 quality_loss_type：{other}"),
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualitySupervisionMode {
    Teacher,
    Anchor,
    None,
}

impl QualitySupervisionMode {
    pub fn parse(raw: &str) -> Result<Self, FutureCvError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "teacher" => Ok(Self::Teacher),
            "anchor" => Ok(Self::Anchor),
            "none" => Ok(Self::None),
            other => Err(cfg_err(
                "quality_supervision_mode",
                format!("未知 quality_supervision_mode：{other}"),
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskWeightingMode {
    Static,
    Uncertainty,
}

impl TaskWeightingMode {
    pub fn parse(raw: &str) -> Result<Self, FutureCvError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "static" => Ok(Self::Static),
            "uncertainty" => Ok(Self::Uncertainty),
            other => Err(cfg_err(
                "task_weighting_mode",
                format!("未知 task_weighting_mode：{other}"),
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DualLossConfig {
    pub alpha_quality: f64,
    pub beta_smooth: f64,
    pub quality_loss_type: QualityLossType,
    pub quality_correntropy_sigma: f64,
    pub quality_supervision_mode: QualitySupervisionMode,
    pub task_weighting_mode: TaskWeightingMode,
    pub anchor_weight: f64,
    pub trend_weight: f64,
    pub shape_weight: f64,
    pub curve_weight: f64,
    pub quality_loss_profile_future_anchor: bool,
}

impl Default for DualLossConfig {
    fn default() -> Self {
        Self {
            alpha_quality: 0.3,
            beta_smooth: 0.1,
            quality_loss_type: QualityLossType::Mse,
            quality_correntropy_sigma: 0.1,
            quality_supervision_mode: QualitySupervisionMode::Teacher,
            task_weighting_mode: TaskWeightingMode::Static,
            anchor_weight: 1.0,
            trend_weight: 1.0,
            shape_weight: 0.2,
            curve_weight: 0.05,
            quality_loss_profile_future_anchor: false,
        }
    }
}

impl DualLossConfig {
    pub fn from_json(v: &Value) -> Result<Self, FutureCvError> {
        let obj = v
            .as_object()
            .ok_or_else(|| cfg_err("config", "配置须为 JSON 对象"))?;
        let get_f64 = |k: &str, d: f64| -> Result<f64, FutureCvError> {
            match obj.get(k) {
                None | Some(Value::Null) => Ok(d),
                Some(val) => {
                    let x = val
                        .as_f64()
                        .ok_or_else(|| cfg_err(k, format!("字段 {k} 须为有限数值")))?;
                    if !x.is_finite() {
                        return Err(cfg_err(k, format!("字段 {k} 须为有限数值")));
                    }
                    Ok(x)
                }
            }
        };
        let get_str = |k: &str, d: &'static str| -> Result<String, FutureCvError> {
            match obj.get(k) {
                None | Some(Value::Null) => Ok(d.to_owned()),
                Some(val) => val
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| cfg_err(k, format!("字段 {k} 须为字符串"))),
            }
        };
        let get_opt_bool = |k: &str| -> Result<Option<bool>, FutureCvError> {
            match obj.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(val) => val
                    .as_bool()
                    .map(Some)
                    .ok_or_else(|| cfg_err(k, format!("字段 {k} 须为布尔值"))),
            }
        };

        let explicit_qte = get_opt_bool("quality_task_enabled")?;
        if let Some(qte) = explicit_qte {
            let aq = get_f64("alpha_quality", 0.3)?;
            if !qte && aq > 0.0 {
                return Err(cfg_err(
                    "quality_task_enabled",
                    "quality_task_enabled=false 但 alpha_quality>0",
                ));
            }
            if qte && aq <= 0.0 {
                return Err(cfg_err(
                    "quality_task_enabled",
                    "quality_task_enabled=true 但 alpha_quality<=0",
                ));
            }
        }

        let mut cfg = Self {
            alpha_quality: get_f64("alpha_quality", 0.3)?,
            beta_smooth: get_f64("beta_smooth", 0.1)?,
            quality_loss_type: QualityLossType::parse(&get_str("quality_loss_type", "mse")?)?,
            quality_correntropy_sigma: get_f64("quality_correntropy_sigma", 0.1)?,
            quality_supervision_mode: if explicit_qte == Some(false) {
                QualitySupervisionMode::None
            } else {
                QualitySupervisionMode::parse(&get_str("quality_supervision_mode", "teacher")?)?
            },
            task_weighting_mode: TaskWeightingMode::parse(&get_str(
                "task_weighting_mode",
                "static",
            )?)?,
            anchor_weight: get_f64("quality_loss_anchor_weight", 1.0)?,
            trend_weight: get_f64("quality_loss_trend_weight", 1.0)?,
            shape_weight: get_f64("quality_loss_shape_weight", 0.2)?,
            curve_weight: get_f64("quality_loss_curve_weight", 0.05)?,
            quality_loss_profile_future_anchor: match get_str(
                "quality_loss_profile",
                "legacy_dense",
            )?
            .trim()
            .to_ascii_lowercase()
            .as_str()
            {
                "legacy_dense" => false,
                "future_anchor" => true,
                other => {
                    return Err(cfg_err(
                        "quality_loss_profile",
                        format!("未知 quality_loss_profile：{other}"),
                    ));
                }
            },
        };
        cfg.apply_mode_weights();
        Ok(cfg)
    }

    pub fn apply_mode_weights(&mut self) {
        match self.quality_supervision_mode {
            QualitySupervisionMode::Teacher => {}
            QualitySupervisionMode::Anchor => {
                self.trend_weight = 0.0;
                self.shape_weight = 0.0;
                self.curve_weight = 0.0;
            }
            QualitySupervisionMode::None => {
                self.anchor_weight = 0.0;
                self.trend_weight = 0.0;
                self.shape_weight = 0.0;
                self.curve_weight = 0.0;
            }
        }
    }
}

pub fn masked_mean(values: &Tensor, mask: &Tensor) -> Result<Tensor, FutureCvError> {
    let mask_sum = mask.sum_all().map_err(|e| t_err("mask", e))?;
    let denom_val = mask_sum
        .to_scalar::<f32>()
        .map_err(|e| t_err("mask", e))?
        .max(1.0);
    let num = values
        .mul(mask)
        .and_then(|t| t.sum_all())
        .map_err(|e| t_err("masked_mean", e))?;
    num.affine(1.0 / denom_val as f64, 0.0)
        .map_err(|e| t_err("masked_mean", e))
}

pub fn main_task_loss(
    pred: &Tensor,
    target: &Tensor,
    mask: Option<&Tensor>,
) -> Result<Tensor, FutureCvError> {
    let sq = pred
        .sub(target)
        .and_then(|d| d.sqr())
        .map_err(|e| t_err("main_task_loss", e))?;
    match mask {
        Some(m) => masked_mean(&sq, m),
        None => sq.mean_all().map_err(|e| t_err("main_task_loss", e)),
    }
}

pub fn pooled_masked_mse(batches: &[(&Tensor, &Tensor, &Tensor)]) -> Result<f64, FutureCvError> {
    let mut num_sum = 0.0_f64;
    let mut den_sum = 0.0_f64;
    for (p, t, m) in batches {
        let num = p
            .sub(t)
            .and_then(|d| d.sqr())
            .and_then(|s| s.mul(m))
            .and_then(|x| x.sum_all())
            .and_then(|s| s.to_scalar::<f32>())
            .map_err(|e| t_err("pooled_masked_mse", e))?;
        let den = m
            .sum_all()
            .and_then(|s| s.to_scalar::<f32>())
            .map_err(|e| t_err("pooled_masked_mse", e))?;
        num_sum += num as f64;
        den_sum += den as f64;
    }
    if den_sum <= 0.0 {
        return Err(FutureCvError::new(
            FutureCvErrorKind::InvalidInput,
            "mask",
            DUAL_INPUT_TRAINER_ID,
            "validation_has_no_valid_labels",
        ));
    }
    Ok(num_sum / den_sum)
}

pub fn validate_non_empty_val_mask(mask: &Tensor) -> Result<(), FutureCvError> {
    let sum = mask
        .sum_all()
        .and_then(|s| s.to_scalar::<f32>())
        .map_err(|e| t_err("mask", e))?;
    if sum <= 0.0 {
        return Err(FutureCvError::new(
            FutureCvErrorKind::InvalidInput,
            "mask",
            DUAL_INPUT_TRAINER_ID,
            "validation_has_no_valid_labels",
        ));
    }
    Ok(())
}

pub fn masked_quality_residual_loss(
    pred: &Tensor,
    target: &Tensor,
    mask: &Tensor,
    loss_type: QualityLossType,
    correntropy_sigma: f64,
) -> Result<Tensor, FutureCvError> {
    let residual = pred.sub(target).map_err(|e| t_err("residual", e))?;
    let losses = match loss_type {
        QualityLossType::Mse => residual.sqr().map_err(|e| t_err("mse", e))?,
        QualityLossType::SmoothL1 => {
            // 保持纯张量可微计算图：|r| < 1 取 0.5*r^2，其余取 |r| - 0.5（等价 PyTorch beta=1.0）。
            let abs_r = residual.abs().map_err(|e| t_err("smooth_l1", e))?;
            let ones = Tensor::ones_like(&abs_r).map_err(|e| t_err("smooth_l1", e))?;
            let lt_one = abs_r.lt(&ones).map_err(|e| t_err("smooth_l1", e))?;
            let quad = abs_r
                .sqr()
                .and_then(|s| s.affine(0.5, 0.0))
                .map_err(|e| t_err("smooth_l1", e))?;
            let lin = abs_r.affine(1.0, -0.5).map_err(|e| t_err("smooth_l1", e))?;
            lt_one
                .where_cond(&quad, &lin)
                .map_err(|e| t_err("smooth_l1", e))?
        }
        QualityLossType::Correntropy => {
            let sigma = correntropy_sigma.max(1e-6);
            let inv = -1.0 / (2.0 * sigma * sigma);
            residual
                .sqr()
                .and_then(|s| s.affine(inv, 0.0))
                .and_then(|x| x.exp())
                .and_then(|e| e.affine(-1.0, 1.0))
                .map_err(|e| t_err("correntropy", e))?
        }
    };
    masked_mean(&losses, mask)
}

fn quality_shape_loss(
    pred: &Tensor,
    target: &Tensor,
    mask: &Tensor,
    loss_type: QualityLossType,
    correntropy_sigma: f64,
) -> Result<Tensor, FutureCvError> {
    let mask_sum = mask
        .sum_all()
        .and_then(|s| s.to_scalar::<f32>())
        .map_err(|e| t_err("mask", e))?;
    if mask_sum <= 1.0 {
        return Tensor::zeros((), DType::F32, &Device::Cpu).map_err(|e| t_err("shape_loss", e));
    }
    let pm = masked_mean(pred, mask)?;
    let tm = masked_mean(target, mask)?;
    let pc = pred
        .broadcast_sub(&pm)
        .and_then(|t| t.mul(mask))
        .map_err(|e| t_err("shape_loss", e))?;
    let tc = target
        .broadcast_sub(&tm)
        .and_then(|t| t.mul(mask))
        .map_err(|e| t_err("shape_loss", e))?;
    let ps = masked_mean(&pc.sqr().map_err(|e| t_err("shape_loss", e))?, mask)?
        .affine(1.0, 1e-6)
        .and_then(|t| t.sqrt())
        .map_err(|e| t_err("shape_loss", e))?;
    let ts = masked_mean(&tc.sqr().map_err(|e| t_err("shape_loss", e))?, mask)?
        .affine(1.0, 1e-6)
        .and_then(|t| t.sqrt())
        .map_err(|e| t_err("shape_loss", e))?;
    let p_norm = pc.broadcast_div(&ps).map_err(|e| t_err("shape_loss", e))?;
    let t_norm = tc.broadcast_div(&ts).map_err(|e| t_err("shape_loss", e))?;
    let level = masked_quality_residual_loss(&p_norm, &t_norm, mask, loss_type, correntropy_sigma)?;

    let horizon = pred.dim(1).map_err(|e| t_err("shape_loss", e))?;
    if horizon < 2 {
        return Ok(level);
    }
    let m1 = mask
        .narrow(1, 1, horizon - 1)
        .map_err(|e| t_err("shape_loss", e))?;
    let m0 = mask
        .narrow(1, 0, horizon - 1)
        .map_err(|e| t_err("shape_loss", e))?;
    let diff_mask = m1.mul(&m0).map_err(|e| t_err("shape_loss", e))?;
    let dm_sum = diff_mask
        .sum_all()
        .and_then(|s| s.to_scalar::<f32>())
        .map_err(|e| t_err("shape_loss", e))?;
    if dm_sum <= 0.0 {
        return Ok(level);
    }
    let pd = pred
        .narrow(1, 1, horizon - 1)
        .and_then(|a| a.sub(&pred.narrow(1, 0, horizon - 1)?))
        .map_err(|e| t_err("shape_loss", e))?;
    let td = target
        .narrow(1, 1, horizon - 1)
        .and_then(|a| a.sub(&target.narrow(1, 0, horizon - 1)?))
        .map_err(|e| t_err("shape_loss", e))?;
    let slope = masked_quality_residual_loss(&pd, &td, &diff_mask, loss_type, correntropy_sigma)?;
    level
        .add(&slope.affine(0.5, 0.0).map_err(|e| t_err("shape_loss", e))?)
        .map_err(|e| t_err("shape_loss", e))
}

fn quality_curve_loss(pred: &Tensor, mask: &Tensor) -> Result<Tensor, FutureCvError> {
    let horizon = pred.dim(1).map_err(|e| t_err("curve_loss", e))?;
    if horizon < 3 {
        return Tensor::zeros((), DType::F32, &Device::Cpu).map_err(|e| t_err("curve_loss", e));
    }
    let p2 = pred
        .narrow(1, 2, horizon - 2)
        .map_err(|e| t_err("curve_loss", e))?;
    let p1 = pred
        .narrow(1, 1, horizon - 2)
        .map_err(|e| t_err("curve_loss", e))?;
    let p0 = pred
        .narrow(1, 0, horizon - 2)
        .map_err(|e| t_err("curve_loss", e))?;
    let diff2 = p2
        .sub(&p1.affine(2.0, 0.0).map_err(|e| t_err("curve_loss", e))?)
        .and_then(|t| t.add(&p0))
        .map_err(|e| t_err("curve_loss", e))?;
    let m2 = mask
        .narrow(1, 2, horizon - 2)
        .map_err(|e| t_err("curve_loss", e))?;
    let m1 = mask
        .narrow(1, 1, horizon - 2)
        .map_err(|e| t_err("curve_loss", e))?;
    let m0 = mask
        .narrow(1, 0, horizon - 2)
        .map_err(|e| t_err("curve_loss", e))?;
    let dm = m2
        .mul(&m1)
        .and_then(|t| t.mul(&m0))
        .map_err(|e| t_err("curve_loss", e))?;
    let dm_sum = dm
        .sum_all()
        .and_then(|s| s.to_scalar::<f32>())
        .map_err(|e| t_err("curve_loss", e))?;
    if dm_sum <= 0.0 {
        return Tensor::zeros((), DType::F32, &Device::Cpu).map_err(|e| t_err("curve_loss", e));
    }
    let abs_d2 = diff2.abs().map_err(|e| t_err("curve_loss", e))?;
    masked_mean(&abs_d2, &dm)
}

pub fn compute_quality_loss(
    q_pred: &Tensor,
    q_pack: &Tensor,
    cfg: &DualLossConfig,
) -> Result<Tensor, FutureCvError> {
    let channels = q_pack.dim(2).map_err(|e| t_err("q_pack", e))?;
    let (q_teacher, q_mask, q_anchor_mask) = if channels >= 3 {
        (
            q_pack.narrow(2, 0, 1).map_err(|e| t_err("q_pack", e))?,
            q_pack.narrow(2, 1, 1).map_err(|e| t_err("q_pack", e))?,
            q_pack.narrow(2, 2, 1).map_err(|e| t_err("q_pack", e))?,
        )
    } else if channels == 2 {
        let t = q_pack.narrow(2, 0, 1).map_err(|e| t_err("q_pack", e))?;
        let m = q_pack.narrow(2, 1, 1).map_err(|e| t_err("q_pack", e))?;
        (t, m.clone(), m)
    } else {
        let t = q_pack.narrow(2, 0, 1).map_err(|e| t_err("q_pack", e))?;
        let ones = Tensor::ones_like(&t).map_err(|e| t_err("q_pack", e))?;
        (t, ones.clone(), ones)
    };
    let q_anchor_value = if channels >= 4 {
        q_pack.narrow(2, 3, 1).map_err(|e| t_err("q_pack", e))?
    } else {
        q_teacher.clone()
    };
    let trend_mask = if cfg.quality_loss_profile_future_anchor {
        let inv = q_anchor_mask
            .affine(-1.0, 1.0)
            .and_then(|x| x.clamp(0.0, 1.0))
            .map_err(|e| t_err("trend_mask", e))?;
        q_mask.mul(&inv).map_err(|e| t_err("trend_mask", e))?
    } else {
        q_mask.clone()
    };

    let trend_loss = masked_quality_residual_loss(
        q_pred,
        &q_teacher,
        &trend_mask,
        cfg.quality_loss_type,
        cfg.quality_correntropy_sigma,
    )?;
    let anchor_loss = masked_quality_residual_loss(
        q_pred,
        &q_anchor_value,
        &q_anchor_mask,
        cfg.quality_loss_type,
        cfg.quality_correntropy_sigma,
    )?;
    let shape_loss = quality_shape_loss(
        q_pred,
        &q_teacher,
        &trend_mask,
        cfg.quality_loss_type,
        cfg.quality_correntropy_sigma,
    )?;
    let curve_loss = quality_curve_loss(q_pred, &trend_mask)?;

    let total = anchor_loss
        .affine(cfg.anchor_weight, 0.0)
        .and_then(|t| t.add(&trend_loss.affine(cfg.trend_weight, 0.0)?))
        .and_then(|t| t.add(&shape_loss.affine(cfg.shape_weight, 0.0)?))
        .and_then(|t| t.add(&curve_loss.affine(cfg.curve_weight, 0.0)?))
        .map_err(|e| t_err("quality_loss", e))?;
    Ok(total)
}

pub fn smoothness_loss(pred: &Tensor) -> Result<Tensor, FutureCvError> {
    let h = pred.dim(1).map_err(|e| t_err("smoothness_loss", e))?;
    if h < 2 {
        return Tensor::zeros((), DType::F32, &Device::Cpu)
            .map_err(|e| t_err("smoothness_loss", e));
    }
    pred.narrow(1, 1, h - 1)
        .and_then(|a| a.sub(&pred.narrow(1, 0, h - 1)?))
        .and_then(|d| d.sqr())
        .and_then(|s| s.mean_all())
        .map_err(|e| t_err("smoothness_loss", e))
}

pub fn combine_loss_components(
    main_loss: f64,
    quality_loss: f64,
    smooth_loss: f64,
    include_quality: bool,
    cfg: &DualLossConfig,
    log_vars: (f64, f64),
) -> Result<f64, FutureCvError> {
    let mut total = match cfg.task_weighting_mode {
        TaskWeightingMode::Uncertainty => {
            let (mlv, qlv) = log_vars;
            let mut t = (-mlv).exp() * main_loss + mlv;
            if include_quality {
                t += (-qlv).exp() * quality_loss + qlv;
            }
            t
        }
        TaskWeightingMode::Static => {
            let mut t = main_loss;
            if include_quality {
                t += cfg.alpha_quality * quality_loss;
            }
            t
        }
    };
    if cfg.beta_smooth > 0.0 {
        total += cfg.beta_smooth * smooth_loss;
    }
    Ok(total)
}

/// 严格对齐 PyTorch `torch.nn.utils.clip_grad_norm_(..., norm_type=2.0)`（`eps=1e-6`）。
pub fn clip_grad_norm_l2(
    grads: &mut BTreeMap<String, Tensor>,
    param_order: &[String],
    max_norm: f64,
) -> Result<(f64, f64), FutureCvError> {
    let mut sq_sum = 0.0_f64;
    for name in param_order {
        if let Some(g) = grads.get(name) {
            let v = g
                .detach()
                .sqr()
                .and_then(|t| t.sum_all())
                .and_then(|t| t.to_scalar::<f32>())
                .map_err(|e| t_err(name, e))?;
            sq_sum += v as f64;
        }
    }
    let norm_before = sq_sum.sqrt();
    let clip_coef = (max_norm / (norm_before + 1e-6)).min(1.0);
    if clip_coef < 1.0 {
        for name in param_order {
            if let Some(g) = grads.get_mut(name) {
                *g = g
                    .detach()
                    .affine(clip_coef, 0.0)
                    .map_err(|e| t_err(name, e))?;
            }
        }
    }
    let mut after_sq = 0.0_f64;
    for name in param_order {
        if let Some(g) = grads.get(name) {
            let v = g
                .detach()
                .sqr()
                .and_then(|t| t.sum_all())
                .and_then(|t| t.to_scalar::<f32>())
                .map_err(|e| t_err(name, e))?;
            after_sq += v as f64;
        }
    }
    Ok((norm_before, after_sq.sqrt()))
}

#[derive(Debug, Clone)]
pub struct SgdMomentum {
    pub lr: f64,
    pub momentum: f64,
    pub buffers: BTreeMap<String, Tensor>,
}

impl SgdMomentum {
    pub fn new(lr: f64, momentum: f64) -> Self {
        Self {
            lr,
            momentum,
            buffers: BTreeMap::new(),
        }
    }

    pub fn step(
        &mut self,
        weights: &mut Named,
        grads: &BTreeMap<String, Tensor>,
        param_order: &[String],
        lr: f64,
    ) -> Result<(), FutureCvError> {
        self.lr = lr;
        for name in param_order {
            let (Some(w), Some(g)) = (weights.get(name), grads.get(name)) else {
                continue;
            };
            let d = g.detach();
            let update = if self.momentum != 0.0 {
                let buf = match self.buffers.get(name) {
                    Some(prev) => prev
                        .affine(self.momentum, 0.0)
                        .and_then(|b| b.add(&d))
                        .map_err(|e| t_err(name, e))?,
                    None => d.clone(),
                };
                self.buffers.insert(name.clone(), buf.clone());
                buf
            } else {
                d
            };
            let next = w
                .detach()
                .sub(&update.affine(lr, 0.0).map_err(|e| t_err(name, e))?)
                .map_err(|e| t_err(name, e))?;
            weights.insert(name.clone(), next);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepLr {
    pub base_lr: f64,
    pub step_size: usize,
    pub gamma: f64,
    pub last_epoch: usize,
    pub current_lr: f64,
}

impl StepLr {
    pub fn new(base_lr: f64, step_size: usize, gamma: f64) -> Self {
        Self {
            base_lr,
            step_size,
            gamma,
            last_epoch: 0,
            current_lr: base_lr,
        }
    }

    pub fn lr(&self) -> f64 {
        self.current_lr
    }

    pub fn step(&mut self) {
        self.last_epoch += 1;
        if self.step_size > 0 && self.last_epoch.is_multiple_of(self.step_size) {
            self.current_lr *= self.gamma;
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SerialTensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl SerialTensor {
    pub fn from_tensor(t: &Tensor) -> Result<Self, FutureCvError> {
        let shape = t.dims().to_vec();
        let data = t
            .detach()
            .contiguous()
            .and_then(|x| x.flatten_all())
            .and_then(|x| x.to_vec1::<f32>())
            .map_err(|e| t_err("checkpoint_tensor", e))?;
        Ok(Self { shape, data })
    }

    pub fn to_tensor(&self) -> Result<Tensor, FutureCvError> {
        Tensor::from_vec(self.data.clone(), self.shape.as_slice(), &Device::Cpu)
            .map_err(|e| t_err("checkpoint_tensor", e))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DualResumeCheckpoint {
    pub model: BTreeMap<String, SerialTensor>,
    pub optimizer: BTreeMap<String, SerialTensor>,
    pub scheduler: StepLr,
    pub frozen_names: Vec<String>,
    pub cursor: usize,
    pub epoch: usize,
    pub config_tag: String,
    pub rng_state: Vec<u8>,
}

const REQUIRED_RESUME_KEYS: [&str; 8] = [
    "model",
    "optimizer",
    "scheduler",
    "frozen_names",
    "cursor",
    "epoch",
    "config_tag",
    "rng_state",
];

impl DualResumeCheckpoint {
    #[allow(clippy::too_many_arguments)]
    pub fn capture(
        model: &FutureCvModel,
        optimizer: &SgdMomentum,
        scheduler: &StepLr,
        frozen_names: Vec<String>,
        cursor: usize,
        epoch: usize,
        config_tag: &str,
        rng_state: Vec<u8>,
    ) -> Result<Self, FutureCvError> {
        let mut model_map = BTreeMap::new();
        for (k, v) in model.parameters() {
            model_map.insert(k.clone(), SerialTensor::from_tensor(v)?);
        }
        let mut opt_map = BTreeMap::new();
        for (k, v) in &optimizer.buffers {
            opt_map.insert(k.clone(), SerialTensor::from_tensor(v)?);
        }
        Ok(Self {
            model: model_map,
            optimizer: opt_map,
            scheduler: scheduler.clone(),
            frozen_names,
            cursor,
            epoch,
            config_tag: config_tag.to_owned(),
            rng_state,
        })
    }
}

/// 严格校验续训包完整性与配置标签，严禁残缺状态静默回退热启动。
pub fn strict_resume_validate(
    raw: &Value,
    expected_tag: &str,
) -> Result<DualResumeCheckpoint, FutureCvError> {
    let obj = raw
        .as_object()
        .ok_or_else(|| cfg_err("checkpoint", "incomplete_checkpoint"))?;
    let expected: BTreeSet<&str> = REQUIRED_RESUME_KEYS.into_iter().collect();
    let actual: BTreeSet<&str> = obj.keys().map(String::as_str).collect();
    if actual != expected {
        return Err(FutureCvError::new(
            FutureCvErrorKind::IncompatibleCheckpoint,
            "checkpoint",
            DUAL_INPUT_TRAINER_ID,
            "incomplete_checkpoint",
        ));
    }
    let ckpt: DualResumeCheckpoint = serde_json::from_value(raw.clone()).map_err(|e| {
        FutureCvError::new(
            FutureCvErrorKind::IncompatibleCheckpoint,
            "checkpoint",
            DUAL_INPUT_TRAINER_ID,
            e.to_string(),
        )
    })?;
    if ckpt.config_tag != expected_tag {
        return Err(FutureCvError::new(
            FutureCvErrorKind::IncompatibleCheckpoint,
            "config_tag",
            DUAL_INPUT_TRAINER_ID,
            "config_mismatch",
        ));
    }
    Ok(ckpt)
}

pub struct DualStepOutcome {
    pub skipped: bool,
    pub loss: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64Rng {
    pub state: u64,
}

impl SplitMix64Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        self.state.to_le_bytes().to_vec()
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FutureCvError> {
        if bytes.len() != 8 {
            return Err(FutureCvError::new(
                FutureCvErrorKind::IncompatibleCheckpoint,
                "rng_state",
                DUAL_INPUT_TRAINER_ID,
                "rng_state 字节长度须为 8",
            ));
        }
        let mut buf = [0u8; 8];
        buf.copy_from_slice(bytes);
        Ok(Self {
            state: u64::from_le_bytes(buf),
        })
    }
}

/// 带零有效监督保护的单步主任务训练：有效掩码和 <= 0 时跳过反向传播、参数更新与学习率调度。
#[allow(clippy::too_many_arguments)]
pub fn run_masked_train_step(
    model: &mut FutureCvModel,
    weights: &mut Named,
    opt: &mut SgdMomentum,
    sched: &mut StepLr,
    inputs: &FutureCvInputs<'_>,
    target: &Tensor,
    mask: &Tensor,
    ctx: &RunContext,
) -> Result<DualStepOutcome, FutureCvError> {
    ctx.check()?;
    let valid_sum = mask
        .sum_all()
        .and_then(|s| s.to_scalar::<f32>())
        .map_err(|e| t_err("mask", e))?;
    if valid_sum <= 0.0 {
        return Ok(DualStepOutcome {
            skipped: true,
            loss: 0.0,
        });
    }
    let out = model.forward(inputs, true)?;
    let loss = main_task_loss(out.y_main(), target, Some(mask))?;
    let loss_val = loss.to_scalar::<f32>().map_err(|e| t_err("loss", e))? as f64;
    let grads = loss.backward().map_err(|e| t_err("backward", e))?;
    let param_order = model.param_order().to_vec();
    let mut grad_map = BTreeMap::new();
    for name in &param_order {
        if let Some(g) = grads.get(&model.parameters()[name]) {
            grad_map.insert(name.clone(), g.detach());
        }
    }
    let lr = sched.lr();
    opt.step(weights, &grad_map, &param_order, lr)?;
    sched.step();
    *model = rebuild_model_with_buffers(model, model.config(), weights.clone(), &model.buffers())?;
    Ok(DualStepOutcome {
        skipped: false,
        loss: loss_val,
    })
}

pub fn rebuild_model_with_buffers(
    model: &FutureCvModel,
    config: &FutureCvConfig,
    weights: Named,
    buffers: &Buffers,
) -> Result<FutureCvModel, FutureCvError> {
    FutureCvModel::from_named(
        model.id(),
        config.clone(),
        weights,
        buffers,
        &BTreeMap::new(),
    )
}
