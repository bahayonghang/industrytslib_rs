//! 精确匹配 `industrytslib.models.time_series.layers.FiLMLayer.FiLM` 的条件特征线性调制层。

use candle_core::{Result, Tensor};

use super::conv1d::linear_nd_f32;
use super::norm::LayerNorm;

#[derive(Clone, Debug)]
pub struct FiLM {
    pub cond_w0: Tensor,
    pub cond_b0: Tensor,
    pub cond_w3: Tensor,
    pub cond_b3: Tensor,
    pub gamma_w: Tensor,
    pub gamma_b: Tensor,
    pub beta_w: Tensor,
    pub beta_b: Tensor,
    pub layer_norm: LayerNorm,
    pub use_residual: bool,
}

impl FiLM {
    /// 从条件向量 `cond [B, cond_dim]` 生成调制参数 `(gamma, beta)`，形状均为 `[B, hidden_dim]`。
    pub fn modulation_params(&self, cond: &Tensor) -> Result<(Tensor, Tensor)> {
        let h = linear_nd_f32(cond, &self.cond_w0, Some(&self.cond_b0))?.relu()?;
        let cond_emb = linear_nd_f32(&h, &self.cond_w3, Some(&self.cond_b3))?.relu()?;
        let gamma = linear_nd_f32(&cond_emb, &self.gamma_w, Some(&self.gamma_b))?;
        let beta = linear_nd_f32(&cond_emb, &self.beta_w, Some(&self.beta_b))?;
        Ok((gamma, beta))
    }

    /// 调制 `x`（`[B, T, d]` 或 `[B, d]`）与 `cond [B, cond_dim]`。
    pub fn forward(&self, x: &Tensor, cond: &Tensor) -> Result<Tensor> {
        let (mut gamma, mut beta) = self.modulation_params(cond)?;
        if x.rank() == 3 {
            gamma = gamma.unsqueeze(1)?;
            beta = beta.unsqueeze(1)?;
        }
        let mut modulated = gamma.broadcast_mul(x)?.broadcast_add(&beta)?;
        if self.use_residual {
            modulated = modulated.add(x)?;
        }
        self.layer_norm.forward(&modulated)
    }
}
