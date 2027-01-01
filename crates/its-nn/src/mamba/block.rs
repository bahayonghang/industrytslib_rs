//! Mamba-1 因果深度卷积与核心 `MambaBlock`（对齐 `state-spaces/mamba` `mamba_simple.Mamba`）。

use candle_core::{DType, Result, Tensor};

use crate::mamba::scan::{selective_scan_f32, silu_f32};
use crate::tensor_ops::linear_nd_f32;

/// 可微因果深度卷积（规避 Candle 0.11.1 `conv1d` 权重反传缺陷）。
///
/// - `x`: `[B, D, L]`
/// - `weight`: `[D, 1, K]`
/// - `bias`: 可选 `[D]`
/// - `conv_state`: 可选 `[B, D, K]`（左拼其末 `K-1` 步原始 `x`）
///
/// 返回 `(conv_out: [B, D, L], new_conv_state: [B, D, K])`。
pub fn depthwise_conv1d_causal_f32(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    conv_state: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    let (batch, dim, seq_len) = x.dims3()?;
    let (w_dim, w_in, kernel) = weight.dims3()?;
    if w_dim != dim || w_in != 1 || kernel == 0 {
        candle_core::bail!(
            "depthwise_conv1d_causal_f32 权重形状不符：期望 ({dim}, 1, K>0)，实际 ({w_dim}, {w_in}, {kernel})"
        );
    }
    if let Some(b) = bias {
        if b.dims() != [dim] {
            candle_core::bail!(
                "depthwise_conv1d_causal_f32 bias 形状不符：期望 [{dim}]，实际 {:?}",
                b.dims()
            );
        }
    }
    if seq_len == 0 {
        let state = match conv_state {
            Some(st) => {
                if st.dims() != [batch, dim, kernel] {
                    candle_core::bail!(
                        "conv_state 形状不符：期望 ({batch}, {dim}, {kernel})，实际 {:?}",
                        st.dims()
                    );
                }
                st.clone()
            }
            None => Tensor::zeros((batch, dim, kernel), DType::F32, x.device())?,
        };
        let empty = Tensor::zeros((batch, dim, 0), DType::F32, x.device())?;
        return Ok((empty, state));
    }

    let x_cat = if kernel > 1 {
        let prefix = match conv_state {
            Some(st) => {
                if st.dims() != [batch, dim, kernel] {
                    candle_core::bail!(
                        "conv_state 形状不符：期望 ({batch}, {dim}, {kernel})，实际 {:?}",
                        st.dims()
                    );
                }
                st.narrow(2, 1, kernel - 1)?
            }
            None => Tensor::zeros((batch, dim, kernel - 1), DType::F32, x.device())?,
        };
        Tensor::cat(&[&prefix, x], 2)?
    } else {
        if let Some(st) = conv_state {
            if st.dims() != [batch, dim, 1] {
                candle_core::bail!(
                    "conv_state 形状不符：期望 ({batch}, {dim}, 1)，实际 {:?}",
                    st.dims()
                );
            }
        }
        x.clone()
    };

    let total_len = x_cat.dim(2)?;
    let new_conv_state = x_cat.narrow(2, total_len - kernel, kernel)?.contiguous()?;

    let mut acc: Option<Tensor> = None;
    for k in 0..kernel {
        let slice_k = x_cat.narrow(2, k, seq_len)?;
        let w_k = weight.narrow(2, k, 1)?.reshape((1, dim, 1))?;
        let term = slice_k.broadcast_mul(&w_k)?;
        acc = Some(match acc {
            None => term,
            Some(prev) => prev.add(&term)?,
        });
    }
    let mut out = acc.ok_or_else(|| candle_core::Error::Msg("卷积核宽必须大于 0".into()))?;
    if let Some(b) = bias {
        out = out.broadcast_add(&b.reshape((1, dim, 1))?)?;
    }
    Ok((out, new_conv_state))
}

#[derive(Clone, Debug)]
pub struct MambaBlockConfig {
    pub d_model: usize,
    pub d_state: usize,
    pub d_conv: usize,
    pub expand: usize,
    pub dt_rank: usize,
    pub conv_bias: bool,
    pub bias: bool,
}

impl MambaBlockConfig {
    pub fn d_inner(&self) -> Result<usize> {
        self.d_model
            .checked_mul(self.expand)
            .filter(|&v| v > 0)
            .ok_or_else(|| candle_core::Error::Msg("MambaBlock d_inner 非法或溢出".into()))
    }

    pub fn validate(&self) -> Result<()> {
        if self.d_model == 0
            || self.d_state == 0
            || self.d_conv == 0
            || self.expand == 0
            || self.dt_rank == 0
        {
            candle_core::bail!("MambaBlock 维度参数均须大于 0");
        }
        let _ = self.d_inner()?;
        Ok(())
    }
}

pub struct MambaBlockOutput {
    pub out: Tensor,
    pub conv_state: Tensor,
    pub ssm_state: Tensor,
    pub step_states: Option<Tensor>,
}

#[derive(Clone, Debug)]
pub struct MambaBlock {
    pub cfg: MambaBlockConfig,
    pub in_proj_weight: Tensor,
    pub in_proj_bias: Option<Tensor>,
    pub conv1d_weight: Tensor,
    pub conv1d_bias: Option<Tensor>,
    pub x_proj_weight: Tensor,
    pub dt_proj_weight: Tensor,
    pub dt_proj_bias: Tensor,
    pub a_log: Tensor,
    pub d_skip: Tensor,
    pub out_proj_weight: Tensor,
    pub out_proj_bias: Option<Tensor>,
}

impl MambaBlock {
    pub fn d_inner(&self) -> usize {
        self.cfg.d_model * self.cfg.expand
    }

    pub fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        Ok(self
            .forward_with_state(hidden_states, None, None, false)?
            .out)
    }

    pub fn forward_with_state(
        &self,
        hidden_states: &Tensor,
        conv_state: Option<&Tensor>,
        ssm_state: Option<&Tensor>,
        want_steps: bool,
    ) -> Result<MambaBlockOutput> {
        self.cfg.validate()?;
        let (batch, seq_len, dim) = hidden_states.dims3()?;
        if dim != self.cfg.d_model {
            candle_core::bail!(
                "MambaBlock hidden_states 末维不符：期望 {}，实际 {dim}",
                self.cfg.d_model
            );
        }
        let d_inner = self.d_inner();
        let xz_bld = linear_nd_f32(
            hidden_states,
            &self.in_proj_weight,
            self.in_proj_bias.as_ref(),
        )?;
        let xz = xz_bld.transpose(1, 2)?.contiguous()?;
        let x = xz.narrow(1, 0, d_inner)?.contiguous()?;
        let z = xz.narrow(1, d_inner, d_inner)?.contiguous()?;

        let (x_conv, new_conv_state) = depthwise_conv1d_causal_f32(
            &x,
            &self.conv1d_weight,
            self.conv1d_bias.as_ref(),
            conv_state,
        )?;
        let x_act = silu_f32(&x_conv)?;

        let x_act_bld = x_act.transpose(1, 2)?.contiguous()?;
        let x_dbl = linear_nd_f32(&x_act_bld, &self.x_proj_weight, None)?;
        let dt_raw = x_dbl.narrow(2, 0, self.cfg.dt_rank)?;
        let b_raw = x_dbl.narrow(2, self.cfg.dt_rank, self.cfg.d_state)?;
        let c_raw = x_dbl.narrow(2, self.cfg.dt_rank + self.cfg.d_state, self.cfg.d_state)?;

        let dt = linear_nd_f32(&dt_raw, &self.dt_proj_weight, None)?
            .transpose(1, 2)?
            .contiguous()?;
        let b_mat = b_raw.transpose(1, 2)?.contiguous()?;
        let c_mat = c_raw.transpose(1, 2)?.contiguous()?;
        let a_mat = self.a_log.exp()?.neg()?;

        let scan = selective_scan_f32(
            &x_act,
            &dt,
            &a_mat,
            &b_mat,
            &c_mat,
            Some(&self.d_skip),
            Some(&z),
            Some(&self.dt_proj_bias),
            true,
            ssm_state,
            want_steps,
        )?;
        let y_bld = scan.out.transpose(1, 2)?.contiguous()?;
        let out = linear_nd_f32(&y_bld, &self.out_proj_weight, self.out_proj_bias.as_ref())?;
        if out.dims() != [batch, seq_len, self.cfg.d_model] {
            candle_core::bail!("MambaBlock 输出形状异常：{:?}", out.dims());
        }
        Ok(MambaBlockOutput {
            out,
            conv_state: new_conv_state,
            ssm_state: scan.last_state,
            step_states: scan.step_states,
        })
    }

    /// 单步（`L=1`）纯函数递推，精确对齐 `mamba_simple.Mamba.step`。
    pub fn step(
        &self,
        hidden_states: &Tensor,
        conv_state: &Tensor,
        ssm_state: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (_batch, seq_len, _dim) = hidden_states.dims3()?;
        if seq_len != 1 {
            candle_core::bail!("MambaBlock::step 仅支持 seq_len=1，实际 {seq_len}");
        }
        let res =
            self.forward_with_state(hidden_states, Some(conv_state), Some(ssm_state), false)?;
        Ok((res.out, res.conv_state, res.ssm_state))
    }
}
