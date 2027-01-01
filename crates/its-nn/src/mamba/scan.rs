//! 选择性状态空间扫描参考算子与可微激活函数（对齐 state-spaces/mamba 9beb79e7）。

use candle_core::{DType, Result, Tensor};

/// 数值稳定可微 sigmoid：`1 / (1 + exp(-x))`。
pub fn sigmoid_f32(x: &Tensor) -> Result<Tensor> {
    x.neg()?.exp()?.affine(1.0, 1.0)?.recip()
}

/// 数值稳定可微 SiLU：`x * sigmoid(x)`。
pub fn silu_f32(x: &Tensor) -> Result<Tensor> {
    x.mul(&sigmoid_f32(x)?)
}

/// 数值稳定可微 softplus：`x > 20` 走恒等分支，否则走 `log(1 + exp(clamp(x, -88, 20)))`。
pub fn softplus_f32(x: &Tensor) -> Result<Tensor> {
    let threshold = Tensor::full(20.0_f32, x.dims(), x.device())?;
    let high = x.gt(&threshold)?;
    let safe = x.clamp(-88.0_f32, 20.0_f32)?;
    let low_branch = safe.exp()?.affine(1.0, 1.0)?.log()?;
    high.where_cond(x, &low_branch)
}

pub struct ScanOutput {
    pub out: Tensor,
    pub last_state: Tensor,
    /// 可选逐步隐态 `[B, D, L, N]`（仅 `want_steps=true` 时生成）。
    pub step_states: Option<Tensor>,
}

/// 精确对齐 `state-spaces/mamba` `selective_scan_ref` 的 CPU `f32` 可微扫描。
///
/// - `u`, `delta`: `[B, D, L]`
/// - `a`: `[D, N]`（调用方传入 `-exp(A_log)`）
/// - `b`, `c`: `[B, N, L]`
/// - `d_skip`: 可选 `[D]`
/// - `z`: 可选 `[B, D, L]`
/// - `delta_bias`: 可选 `[D]`
/// - `initial_state`: 可选 `[B, D, N]`（不原地修改，支持分块梯度贯通）
#[allow(clippy::too_many_arguments)]
pub fn selective_scan_f32(
    u: &Tensor,
    delta: &Tensor,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    d_skip: Option<&Tensor>,
    z: Option<&Tensor>,
    delta_bias: Option<&Tensor>,
    delta_softplus: bool,
    initial_state: Option<&Tensor>,
    want_steps: bool,
) -> Result<ScanOutput> {
    let (batch, dim, seq_len) = u.dims3()?;
    if delta.dims() != [batch, dim, seq_len] {
        candle_core::bail!(
            "selective_scan_f32 delta 形状不符：期望 ({batch}, {dim}, {seq_len})，实际 {:?}",
            delta.dims()
        );
    }
    let (a_dim, dstate) = a.dims2()?;
    if a_dim != dim || dstate == 0 {
        candle_core::bail!(
            "selective_scan_f32 A 形状不符：期望 ({dim}, N>0)，实际 ({a_dim}, {dstate})"
        );
    }
    if b.dims() != [batch, dstate, seq_len] || c.dims() != [batch, dstate, seq_len] {
        candle_core::bail!(
            "selective_scan_f32 B/C 形状不符：期望 ({batch}, {dstate}, {seq_len})，实际 B={:?}, C={:?}",
            b.dims(),
            c.dims()
        );
    }
    if let Some(zv) = z {
        if zv.dims() != [batch, dim, seq_len] {
            candle_core::bail!(
                "selective_scan_f32 z 形状不符：期望 ({batch}, {dim}, {seq_len})，实际 {:?}",
                zv.dims()
            );
        }
    }
    if let Some(dv) = d_skip {
        if dv.dims() != [dim] {
            candle_core::bail!(
                "selective_scan_f32 D 形状不符：期望 [{dim}]，实际 {:?}",
                dv.dims()
            );
        }
    }

    let mut dt = delta.clone();
    if let Some(db) = delta_bias {
        if db.dims() != [dim] {
            candle_core::bail!(
                "selective_scan_f32 delta_bias 形状不符：期望 [{dim}]，实际 {:?}",
                db.dims()
            );
        }
        dt = dt.broadcast_add(&db.reshape((1, dim, 1))?)?;
    }
    if delta_softplus {
        dt = softplus_f32(&dt)?;
    }

    let mut state = match initial_state {
        Some(st) => {
            if st.dims() != [batch, dim, dstate] {
                candle_core::bail!(
                    "selective_scan_f32 initial_state 形状不符：期望 ({batch}, {dim}, {dstate})，实际 {:?}",
                    st.dims()
                );
            }
            st.clone()
        }
        None => Tensor::zeros((batch, dim, dstate), DType::F32, u.device())?,
    };

    if seq_len == 0 {
        let empty = Tensor::zeros((batch, dim, 0), DType::F32, u.device())?;
        let step_states = if want_steps {
            Some(Tensor::zeros(
                (batch, dim, 0, dstate),
                DType::F32,
                u.device(),
            )?)
        } else {
            None
        };
        return Ok(ScanOutput {
            out: empty,
            last_state: state,
            step_states,
        });
    }

    let delta_a = dt
        .unsqueeze(3)?
        .broadcast_mul(&a.reshape((1, dim, 1, dstate))?)?
        .exp()?;
    let b_bln = b.transpose(1, 2)?.contiguous()?.unsqueeze(1)?;
    let delta_b_u = dt.mul(u)?.unsqueeze(3)?.broadcast_mul(&b_bln)?;

    let mut ys = Vec::with_capacity(seq_len);
    let mut steps = if want_steps {
        Vec::with_capacity(seq_len)
    } else {
        Vec::new()
    };

    for idx in 0..seq_len {
        let da_t = delta_a.narrow(2, idx, 1)?.squeeze(2)?;
        let dbu_t = delta_b_u.narrow(2, idx, 1)?.squeeze(2)?;
        state = da_t.mul(&state)?.add(&dbu_t)?;
        let c_t = c.narrow(2, idx, 1)?.squeeze(2)?.unsqueeze(1)?;
        let y_t = state.broadcast_mul(&c_t)?.sum(2)?.unsqueeze(2)?;
        ys.push(y_t);
        if want_steps {
            steps.push(state.unsqueeze(2)?);
        }
    }

    let y_refs: Vec<&Tensor> = ys.iter().collect();
    let mut out = Tensor::cat(&y_refs, 2)?;
    if let Some(dv) = d_skip {
        out = out.add(&u.broadcast_mul(&dv.reshape((1, dim, 1))?)?)?;
    }
    if let Some(zv) = z {
        out = out.mul(&silu_f32(zv)?)?;
    }
    let step_states = if want_steps {
        let s_refs: Vec<&Tensor> = steps.iter().collect();
        Some(Tensor::cat(&s_refs, 2)?)
    } else {
        None
    };

    Ok(ScanOutput {
        out,
        last_state: state,
        step_states,
    })
}
