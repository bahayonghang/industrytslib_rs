//! Mamba-1 配套层：LayerNorm、SimpleRmsNorm、正弦位置编码、DataEmbedding、SeriesDecomp、FullAttentionEncoder。

use candle_core::{Device, Result, Tensor};

use crate::tensor_ops::{linear_nd_f32, softmax_last_dim_f32, var_along_dim};

#[derive(Clone, Debug)]
pub struct LayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub eps: f64,
}

impl LayerNorm {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let last = x
            .rank()
            .checked_sub(1)
            .ok_or_else(|| candle_core::Error::Msg("LayerNorm 输入至少需 1 维".into()))?;
        let dim = x.dim(last)?;
        if self.weight.dims() != [dim] || self.bias.dims() != [dim] {
            candle_core::bail!(
                "LayerNorm 参数形状不符：期望 [{dim}]，实际 weight={:?}, bias={:?}",
                self.weight.dims(),
                self.bias.dims()
            );
        }
        let mean = x.mean_keepdim(last)?;
        let var = var_along_dim(x, last, false)?;
        let std = var.affine(1.0, self.eps)?.sqrt()?;
        let mut shape = vec![1usize; x.rank()];
        shape[last] = dim;
        x.broadcast_sub(&mean)?
            .broadcast_div(&std)?
            .broadcast_mul(&self.weight.reshape(shape.as_slice())?)?
            .broadcast_add(&self.bias.reshape(shape.as_slice())?)
    }
}

/// 精确匹配 `MambaSimple.py::RMSNorm`：`x * rsqrt(mean(x^2) + eps) * weight`。
#[derive(Clone, Debug)]
pub struct SimpleRmsNorm {
    pub weight: Tensor,
    pub eps: f64,
}

impl SimpleRmsNorm {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let last = x
            .rank()
            .checked_sub(1)
            .ok_or_else(|| candle_core::Error::Msg("SimpleRmsNorm 输入至少需 1 维".into()))?;
        let dim = x.dim(last)?;
        if self.weight.dims() != [dim] {
            candle_core::bail!(
                "SimpleRmsNorm 权重形状不符：期望 [{dim}]，实际 {:?}",
                self.weight.dims()
            );
        }
        let denom = x.sqr()?.mean_keepdim(last)?.affine(1.0, self.eps)?.sqrt()?;
        let mut shape = vec![1usize; x.rank()];
        shape[last] = dim;
        x.broadcast_div(&denom)?
            .broadcast_mul(&self.weight.reshape(shape.as_slice())?)
    }
}

fn build_sinusoidal_table(max_len: usize, d_model: usize) -> Vec<f32> {
    let mut table = vec![0.0_f32; max_len * d_model];
    let log_base = (-(10000.0_f64.ln()) / (d_model as f64)) as f32;
    let mut div_terms = Vec::with_capacity(d_model.div_ceil(2));
    let mut idx = 0usize;
    while idx < d_model {
        div_terms.push(((idx as f32) * log_base).exp());
        idx += 2;
    }
    for pos in 0..max_len {
        let p = pos as f32;
        for (pair, &dt) in div_terms.iter().enumerate() {
            let col = pair * 2;
            let angle = p * dt;
            table[pos * d_model + col] = angle.sin();
            if col + 1 < d_model {
                table[pos * d_model + col + 1] = angle.cos();
            }
        }
    }
    table
}

/// 精确匹配 `Embed.py::PositionalEmbedding`，形状 `[1, max_len, d_model]`。
pub fn sinusoidal_pe_1ld(max_len: usize, d_model: usize, dev: &Device) -> Result<Tensor> {
    Tensor::from_vec(
        build_sinusoidal_table(max_len, d_model),
        (1, max_len, d_model),
        dev,
    )
}

/// 精确匹配 `mambaformer.py::PositionalEncoding`，形状 `[max_len, 1, d_model]`。
pub fn sinusoidal_pe_l1d(max_len: usize, d_model: usize, dev: &Device) -> Result<Tensor> {
    Tensor::from_vec(
        build_sinusoidal_table(max_len, d_model),
        (max_len, 1, d_model),
        dev,
    )
}

/// 可微循环填充 `kernel_size=3, padding=1, bias=False` 1D 卷积（`TokenEmbedding.tokenConv`）。
///
/// - `x`: `[B, L, C_in]`
/// - `weight`: `[D_model, C_in, 3]`
pub fn circular_conv1d_k3_f32(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let (batch, seq_len, c_in) = x.dims3()?;
    let (d_model, w_in, kernel) = weight.dims3()?;
    if c_in != w_in || kernel != 3 || seq_len == 0 {
        candle_core::bail!(
            "circular_conv1d_k3_f32 参数不符：x={:?}, weight={:?}",
            x.dims(),
            weight.dims()
        );
    }
    let left = x.narrow(1, seq_len - 1, 1)?;
    let right = x.narrow(1, 0, 1)?;
    let padded = Tensor::cat(&[&left, x, &right], 1)?.contiguous()?;
    let mut acc: Option<Tensor> = None;
    for k in 0..3 {
        let slice_k = padded
            .narrow(1, k, seq_len)?
            .contiguous()?
            .reshape((batch * seq_len, c_in))?;
        let w_k = weight.narrow(2, k, 1)?.reshape((d_model, c_in))?;
        let term = slice_k.matmul(&w_k.t()?.contiguous()?)?;
        acc = Some(match acc {
            None => term,
            Some(prev) => prev.add(&term)?,
        });
    }
    let out = acc.ok_or_else(|| candle_core::Error::Msg("循环卷积累加为空".into()))?;
    out.reshape((batch, seq_len, d_model))
}

/// 精确匹配 `Embed.py::DataEmbedding`（`timeF` 模式：`tokenConv + pe + temporal_embed`）。
#[derive(Clone, Debug)]
pub struct DataEmbedding {
    pub token_conv_weight: Tensor,
    pub pe: Tensor,
    pub temporal_weight: Tensor,
}

impl DataEmbedding {
    pub fn forward(&self, x: &Tensor, x_mark: Option<&Tensor>) -> Result<Tensor> {
        let (_batch, seq_len, _c_in) = x.dims3()?;
        if seq_len > self.pe.dim(1)? {
            candle_core::bail!(
                "DataEmbedding 序列长度 {seq_len} 超出位置编码上限 {}",
                self.pe.dim(1)?
            );
        }
        let val = circular_conv1d_k3_f32(x, &self.token_conv_weight)?;
        let pos = self.pe.narrow(1, 0, seq_len)?;
        let mut out = val.broadcast_add(&pos)?;
        if let Some(mark) = x_mark {
            let temp = linear_nd_f32(mark, &self.temporal_weight, None)?;
            out = out.add(&temp)?;
        }
        Ok(out)
    }
}

/// 精确匹配 `layers/Decomp.py::SeriesDecomp`（复制边缘填充 + 步长 1 滑动平均）。
#[derive(Clone, Debug)]
pub struct SeriesDecomp {
    pub kernel_size: usize,
}

impl SeriesDecomp {
    pub fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        if self.kernel_size == 0 || self.kernel_size % 2 == 0 {
            candle_core::bail!(
                "SeriesDecomp kernel_size 须为正奇数，实际 {}",
                self.kernel_size
            );
        }
        let (_batch, seq_len, _channels) = x.dims3()?;
        if seq_len == 0 {
            candle_core::bail!("SeriesDecomp 输入序列长度不能为 0");
        }
        let pad = (self.kernel_size - 1) / 2;
        let padded = if pad > 0 {
            let front = x.narrow(1, 0, 1)?.repeat((1, pad, 1))?;
            let end = x.narrow(1, seq_len - 1, 1)?.repeat((1, pad, 1))?;
            Tensor::cat(&[&front, x, &end], 1)?.contiguous()?
        } else {
            x.clone()
        };
        let mut acc: Option<Tensor> = None;
        for k in 0..self.kernel_size {
            let win = padded.narrow(1, k, seq_len)?;
            acc = Some(match acc {
                None => win,
                Some(prev) => prev.add(&win)?,
            });
        }
        let denom = 1.0 / (self.kernel_size as f64);
        let trend = acc
            .ok_or_else(|| candle_core::Error::Msg("滑动平均为空".into()))?
            .affine(denom, 0.0)?;
        let seasonal = x.sub(&trend)?;
        Ok((seasonal, trend))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EncoderActivation {
    Relu,
    Gelu,
}

/// 精确匹配 `Transformer_EncDec.py::EncoderLayer` + `SelfAttention_Family.py::AttentionLayer(FullAttention(mask_flag=false))`。
#[derive(Clone, Debug)]
pub struct FullAttentionEncoderLayer {
    pub d_model: usize,
    pub n_heads: usize,
    pub query_weight: Tensor,
    pub query_bias: Tensor,
    pub key_weight: Tensor,
    pub key_bias: Tensor,
    pub value_weight: Tensor,
    pub value_bias: Tensor,
    pub out_weight: Tensor,
    pub out_bias: Tensor,
    pub conv1_weight: Tensor,
    pub conv1_bias: Tensor,
    pub conv2_weight: Tensor,
    pub conv2_bias: Tensor,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub activation: EncoderActivation,
}

impl FullAttentionEncoderLayer {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, seq_len, dim) = x.dims3()?;
        if dim != self.d_model || self.n_heads == 0 || dim % self.n_heads != 0 {
            candle_core::bail!(
                "FullAttentionEncoderLayer 维度非法：d_model={}, n_heads={}, x={:?}",
                self.d_model,
                self.n_heads,
                x.dims()
            );
        }
        let head_dim = dim / self.n_heads;
        let q = linear_nd_f32(x, &self.query_weight, Some(&self.query_bias))?
            .reshape((batch, seq_len, self.n_heads, head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = linear_nd_f32(x, &self.key_weight, Some(&self.key_bias))?
            .reshape((batch, seq_len, self.n_heads, head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = linear_nd_f32(x, &self.value_weight, Some(&self.value_bias))?
            .reshape((batch, seq_len, self.n_heads, head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let scale = 1.0 / (head_dim as f64).sqrt();
        let scores = q
            .matmul(&k.transpose(2, 3)?.contiguous()?)?
            .affine(scale, 0.0)?;
        let attn = softmax_last_dim_f32(&scores)?;
        let ctx = attn
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, seq_len, dim))?;
        let new_x = linear_nd_f32(&ctx, &self.out_weight, Some(&self.out_bias))?;
        let h = self.norm1.forward(&x.add(&new_x)?)?;

        let c1_w = self.conv1_weight.squeeze(2)?;
        let c2_w = self.conv2_weight.squeeze(2)?;
        let y = linear_nd_f32(&h, &c1_w, Some(&self.conv1_bias))?;
        let y = match self.activation {
            EncoderActivation::Relu => y.relu()?,
            EncoderActivation::Gelu => y.gelu_erf()?,
        };
        let y = linear_nd_f32(&y, &c2_w, Some(&self.conv2_bias))?;
        self.norm2.forward(&h.add(&y)?)
    }
}

#[derive(Clone, Debug)]
pub struct FullAttentionEncoder {
    pub layers: Vec<FullAttentionEncoderLayer>,
    pub norm: LayerNorm,
}

impl FullAttentionEncoder {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for layer in &self.layers {
            h = layer.forward(&h)?;
        }
        self.norm.forward(&h)
    }
}
