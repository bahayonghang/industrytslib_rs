//! 精确匹配 PyTorch `nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)` 的自注意力。

use candle_core::{Result, Tensor};

use super::conv1d::linear_nd_f32;
use super::norm::softmax_last_dim;

#[derive(Clone, Debug)]
pub struct MultiheadSelfAttention {
    pub in_proj_weight: Tensor,
    pub in_proj_bias: Tensor,
    pub out_proj_weight: Tensor,
    pub out_proj_bias: Tensor,
    pub n_heads: usize,
}

impl MultiheadSelfAttention {
    /// 输入 `[B, L, d_model]`，输出 `[B, L, d_model]`。
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, seq_len, d_model) = x.dims3()?;
        if self.n_heads == 0 || d_model == 0 || d_model % self.n_heads != 0 {
            candle_core::bail!(
                "MultiheadSelfAttention 参数非法：d_model={d_model}, n_heads={}",
                self.n_heads
            );
        }
        let head_dim = d_model / self.n_heads;
        let qkv = linear_nd_f32(x, &self.in_proj_weight, Some(&self.in_proj_bias))?;
        let q = qkv
            .narrow(2, 0, d_model)?
            .contiguous()?
            .reshape((batch, seq_len, self.n_heads, head_dim))?
            .permute((0, 2, 1, 3))?
            .contiguous()?;
        let k = qkv
            .narrow(2, d_model, d_model)?
            .contiguous()?
            .reshape((batch, seq_len, self.n_heads, head_dim))?
            .permute((0, 2, 1, 3))?
            .contiguous()?;
        let v = qkv
            .narrow(2, 2 * d_model, d_model)?
            .contiguous()?
            .reshape((batch, seq_len, self.n_heads, head_dim))?
            .permute((0, 2, 1, 3))?
            .contiguous()?;
        let scale = 1.0 / (head_dim as f64).sqrt();
        let scores = q
            .matmul(&k.transpose(2, 3)?.contiguous()?)?
            .affine(scale, 0.0)?;
        let attn = softmax_last_dim(&scores)?;
        let attended = attn
            .matmul(&v)?
            .permute((0, 2, 1, 3))?
            .contiguous()?
            .reshape((batch, seq_len, d_model))?;
        linear_nd_f32(&attended, &self.out_proj_weight, Some(&self.out_proj_bias))
    }
}
