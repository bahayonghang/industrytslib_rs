//! 独立绝对尺度质量头与阶段语义（对齐上游 `world_model_adapters/quality_head.py`）。

use candle_core::{DType, Device, Result, Tensor};
use its_nn::attention::{LayerNorm, LinearParams, check_finite};

use super::{FutureCvError, FutureCvErrorKind, Named, take_var};

pub const QUALITY_HEAD_PREFIX: &str = "quality_head.";
pub const QUALITY_HEAD_KEYS: [&str; 6] = [
    "quality_head.network.0.weight",
    "quality_head.network.0.bias",
    "quality_head.network.1.weight",
    "quality_head.network.1.bias",
    "quality_head.network.4.weight",
    "quality_head.network.4.bias",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorldModelStage {
    Joint,
    ProcessPretrain,
}

impl WorldModelStage {
    pub fn parse(raw: &str) -> std::result::Result<Self, FutureCvError> {
        let normalized = raw.trim().to_ascii_lowercase();
        if normalized.is_empty() || normalized == "joint" {
            Ok(Self::Joint)
        } else if normalized == "process_pretrain" {
            Ok(Self::ProcessPretrain)
        } else {
            Err(FutureCvError::new(
                FutureCvErrorKind::InvalidConfig,
                "world_model_stage",
                "quality_head",
                format!("未知的 world_model_stage：{raw}"),
            ))
        }
    }

    pub fn is_process_pretrain(self) -> bool {
        self == Self::ProcessPretrain
    }
}

pub fn resolve_quality_context_dim(
    n_quality_features: Option<usize>,
    n_process_context_features: Option<usize>,
    origin: &str,
) -> std::result::Result<usize, FutureCvError> {
    let dim = match (n_quality_features, n_process_context_features) {
        (Some(q), _) => q,
        (None, Some(p)) => p,
        (None, None) => {
            return Err(FutureCvError::new(
                FutureCvErrorKind::InvalidConfig,
                "n_quality_features",
                origin,
                "需要声明 n_quality_features 或 n_process_context_features",
            ));
        }
    };
    if dim == 0 {
        return Err(FutureCvError::new(
            FutureCvErrorKind::InvalidConfig,
            "quality_dim",
            origin,
            "质量上下文维度必须为正",
        ));
    }
    Ok(dim)
}

#[derive(Debug, Clone)]
pub struct IndependentQualityHead {
    pub process_dim: usize,
    pub quality_dim: usize,
    pub hidden_dim: usize,
    norm: LayerNorm,
    linear1: LinearParams,
    linear4: LinearParams,
}

impl IndependentQualityHead {
    pub fn from_named(
        params: &Named,
        order: &mut Vec<String>,
        process_dim: usize,
        quality_dim: usize,
        d_model: usize,
    ) -> Result<Self> {
        let in_dim = process_dim + quality_dim;
        let hidden_dim = d_model.max(16);
        let norm_w = take_var(params, "quality_head.network.0.weight", &[in_dim])?;
        order.push("quality_head.network.0.weight".to_owned());
        let norm_b = take_var(params, "quality_head.network.0.bias", &[in_dim])?;
        order.push("quality_head.network.0.bias".to_owned());
        let l1_w = take_var(
            params,
            "quality_head.network.1.weight",
            &[hidden_dim, in_dim],
        )?;
        order.push("quality_head.network.1.weight".to_owned());
        let l1_b = take_var(params, "quality_head.network.1.bias", &[hidden_dim])?;
        order.push("quality_head.network.1.bias".to_owned());
        let l4_w = take_var(params, "quality_head.network.4.weight", &[1, hidden_dim])?;
        order.push("quality_head.network.4.weight".to_owned());
        let l4_b = take_var(params, "quality_head.network.4.bias", &[1])?;
        order.push("quality_head.network.4.bias".to_owned());
        Ok(Self {
            process_dim,
            quality_dim,
            hidden_dim,
            norm: LayerNorm {
                weight: norm_w,
                bias: norm_b,
                eps: 1e-5,
            },
            linear1: LinearParams {
                weight: l1_w,
                bias: Some(l1_b),
            },
            linear4: LinearParams {
                weight: l4_w,
                bias: Some(l4_b),
            },
        })
    }

    pub fn forward(&self, y_main: &Tensor, quality_ctx: &Tensor) -> Result<Tensor> {
        let (batch, horizon, c_out) = y_main.dims3()?;
        if c_out != self.process_dim {
            candle_core::bail!(
                "quality_head 过程输出宽度不符：{c_out} vs {}",
                self.process_dim
            )
        }
        let (qb, qd) = quality_ctx.dims2()?;
        if qb != batch || qd != self.quality_dim {
            candle_core::bail!(
                "quality_ctx 形状不符：期望 [{batch}, {}]，实际 [{qb}, {qd}]",
                self.quality_dim
            )
        }
        check_finite(quality_ctx, "quality_ctx")?;
        let q_exp = quality_ctx
            .unsqueeze(1)?
            .broadcast_as((batch, horizon, qd))?
            .contiguous()?;
        // 严格阻断质量损失回传至过程主干。
        let y_det = y_main.detach();
        let head_in = Tensor::cat(&[&y_det, &q_exp], 2)?;
        let h = self.norm.forward(&head_in)?;
        let h = self.linear1.forward(&h)?;
        let h = h.gelu_erf()?;
        self.linear4.forward(&h)
    }
}

/// 当旧检查点完全缺少 `quality_head.*` 键时注入的零输出默认质量头权重。
pub fn legacy_default_weights(
    process_dim: usize,
    quality_dim: usize,
    d_model: usize,
) -> Result<Named> {
    let in_dim = process_dim + quality_dim;
    let hidden_dim = d_model.max(16);
    let mut out = Named::new();
    out.insert(
        "quality_head.network.0.weight".to_owned(),
        Tensor::ones(&[in_dim], DType::F32, &Device::Cpu)?,
    );
    out.insert(
        "quality_head.network.0.bias".to_owned(),
        Tensor::zeros(&[in_dim], DType::F32, &Device::Cpu)?,
    );
    let h1_vals: Vec<f32> = (0..(hidden_dim * in_dim))
        .map(|i| 0.05 * ((i + 1) as f32).sin())
        .collect();
    out.insert(
        "quality_head.network.1.weight".to_owned(),
        Tensor::from_vec(h1_vals, &[hidden_dim, in_dim], &Device::Cpu)?,
    );
    out.insert(
        "quality_head.network.1.bias".to_owned(),
        Tensor::zeros(&[hidden_dim], DType::F32, &Device::Cpu)?,
    );
    out.insert(
        "quality_head.network.4.weight".to_owned(),
        Tensor::zeros(&[1, hidden_dim], DType::F32, &Device::Cpu)?,
    );
    out.insert(
        "quality_head.network.4.bias".to_owned(),
        Tensor::zeros(&[1], DType::F32, &Device::Cpu)?,
    );
    Ok(out)
}

pub fn inject_legacy_quality_head(
    params: &mut Named,
    process_dim: usize,
    quality_dim: usize,
    d_model: usize,
    origin: &str,
) -> std::result::Result<(), FutureCvError> {
    let present = params
        .keys()
        .filter(|k| k.starts_with(QUALITY_HEAD_PREFIX))
        .count();
    if present == 0 {
        let defaults = legacy_default_weights(process_dim, quality_dim, d_model).map_err(|e| {
            FutureCvError::new(
                FutureCvErrorKind::Tensor,
                "quality_head",
                origin,
                e.to_string(),
            )
        })?;
        for (k, v) in defaults {
            params.insert(k, v);
        }
        return Ok(());
    }
    if present != QUALITY_HEAD_KEYS.len()
        || QUALITY_HEAD_KEYS.iter().any(|k| !params.contains_key(*k))
    {
        return Err(FutureCvError::new(
            FutureCvErrorKind::IncompatibleCheckpoint,
            "quality_head",
            origin,
            format!(
                "quality_head 检查点键不完整：检测到 {present}/{}",
                QUALITY_HEAD_KEYS.len()
            ),
        ));
    }
    Ok(())
}
