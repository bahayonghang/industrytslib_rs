//! ST-MoE 原语：`RMSNorm`、`GEGLU`、`Expert`、`TopNGating`、`Moe`、`SparseMoEBlock`。

use candle_core::{DType, Device, Result, Tensor};

use super::{linear_nd_f32, softmax_last_dim_f32};

pub const MIN_EXPERT_CAPACITY: usize = 4;

#[derive(Clone, Debug)]
pub struct RmsNorm {
    pub dim: usize,
    pub gamma: Tensor,
}

impl RmsNorm {
    pub fn ones(dim: usize) -> Self {
        Self {
            dim,
            gamma: Tensor::ones(dim, DType::F32, &Device::Cpu).expect("ones tensor"),
        }
    }

    /// 精确匹配 PyTorch `F.normalize(x, dim=-1) * gamma * sqrt(dim)`（`eps = 1e-12`）。
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let last = x.rank() - 1;
        let norm = x
            .sqr()?
            .sum_keepdim(last)?
            .sqrt()?
            .clamp(1e-12, f64::INFINITY)?;
        let scale = (self.dim as f64).sqrt();
        let mut g_shape = vec![1usize; x.rank()];
        g_shape[last] = self.dim;
        let gamma = self.gamma.reshape(g_shape.as_slice())?;
        x.broadcast_div(&norm)?
            .broadcast_mul(&gamma)?
            .affine(scale, 0.0)
    }
}

#[derive(Clone, Debug)]
pub struct Geglu {
    pub mult_bias: Tensor,
}

impl Geglu {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let last = x.rank() - 1;
        let half = x.dim(last)? / 2;
        let val = x.narrow(last, 0, half)?.contiguous()?;
        let gate = x.narrow(last, half, half)?.contiguous()?;
        let mut shape = vec![1usize; x.rank()];
        shape[last] = half;
        let mb = self.mult_bias.reshape(shape.as_slice())?;
        gate.gelu_erf()?.mul(&val)?.broadcast_mul(&mb)
    }
}

#[derive(Clone, Debug)]
pub struct Expert {
    pub prenorm: Option<RmsNorm>,
    pub w1: Tensor,
    pub b1: Tensor,
    pub geglu: Geglu,
    pub w2: Tensor,
    pub b2: Tensor,
}

impl Expert {
    pub fn new_identity_like(dim: usize) -> Self {
        let dev = &Device::Cpu;
        let hidden = (dim * 4 * 2) / 3;
        Self {
            prenorm: None,
            w1: Tensor::zeros((hidden * 2, dim), DType::F32, dev).expect("zeros"),
            b1: Tensor::zeros(hidden * 2, DType::F32, dev).expect("zeros"),
            geglu: Geglu {
                mult_bias: Tensor::ones(hidden, DType::F32, dev).expect("ones"),
            },
            w2: Tensor::zeros((dim, hidden), DType::F32, dev).expect("zeros"),
            b2: Tensor::zeros(dim, DType::F32, dev).expect("zeros"),
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = match &self.prenorm {
            Some(norm) => norm.forward(x)?,
            None => x.clone(),
        };
        let h = linear_nd_f32(&h, &self.w1, Some(&self.b1))?;
        let h = self.geglu.forward(&h)?;
        linear_nd_f32(&h, &self.w2, Some(&self.b2))
    }
}

pub struct TopNGatingOutput {
    pub dispatch: Tensor,
    pub combine: Tensor,
    pub balance_loss: Tensor,
    pub router_z_loss: Tensor,
}

#[derive(Clone, Debug)]
pub struct TopNGating {
    pub dim: usize,
    pub num_gates: usize,
    pub top_n: usize,
    pub eps: f64,
    pub to_gates_weight: Tensor,
    pub threshold_train: Vec<f32>,
    pub threshold_eval: Vec<f32>,
    pub capacity_factor_train: f64,
    pub capacity_factor_eval: f64,
}

fn logsumexp_last(x: &Tensor) -> Result<Tensor> {
    let last = x.rank() - 1;
    let m = x.max_keepdim(last)?;
    x.broadcast_sub(&m)?
        .exp()?
        .sum_keepdim(last)?
        .log()?
        .add(&m)?
        .squeeze(last)
}

impl TopNGating {
    /// 当 `routing_probs` 传入 `Some`（形状 `[top_n, B, N]`）时确定性替代 `uniform_(0, 1)`。
    pub fn forward(
        &self,
        x: &Tensor,
        training: bool,
        routing_probs: Option<&Tensor>,
    ) -> Result<TopNGatingOutput> {
        let (batch, group_size, dim) = x.dims3()?;
        if dim != self.dim {
            candle_core::bail!("TopNGating 输入宽度不符：期望 {}，实际 {dim}", self.dim);
        }
        let thresholds = if training {
            &self.threshold_train
        } else {
            &self.threshold_eval
        };
        let cap_factor = if training {
            self.capacity_factor_train
        } else {
            self.capacity_factor_eval
        };
        let expert_capacity = ((group_size as f64 * cap_factor) / (self.num_gates as f64))
            .floor()
            .max(0.0) as usize;
        let expert_capacity = expert_capacity.min(group_size).max(MIN_EXPERT_CAPACITY);

        let probs_vec = match routing_probs {
            Some(p) => {
                let (pk, pb, pn) = p.dims3()?;
                if (pk, pb, pn) != (self.top_n, batch, group_size) {
                    candle_core::bail!(
                        "routing_probs 形状不符：期望 ({}, {batch}, {group_size})，实际 ({pk}, {pb}, {pn})",
                        self.top_n
                    );
                }
                let v = p.detach().contiguous()?.flatten_all()?.to_vec1::<f32>()?;
                if v.iter().any(|x| !x.is_finite()) {
                    candle_core::bail!("routing_probs 含非有限值");
                }
                v
            }
            None => vec![0.5_f32; self.top_n * batch * group_size],
        };

        let gate_logits = linear_nd_f32(x, &self.to_gates_weight, None)?;
        let raw_gates = softmax_last_dim_f32(&gate_logits)?;
        let raw_vals = raw_gates.detach().to_vec3::<f32>()?;

        // 选取 top_n 专家（并列时低索引优先，匹配 torch.topk）。
        let mut topk_idx = vec![0u32; self.top_n * batch * group_size];
        let mut mask_1 = vec![0.0_f32; batch * group_size * self.num_gates];
        let mut assign_mask =
            vec![0.0_f32; self.top_n * batch * group_size * self.num_gates * expert_capacity];
        let mut dispatch_bool =
            vec![0.0_f32; batch * group_size * self.num_gates * expert_capacity];

        for b in 0..batch {
            let mut prev_count = vec![0usize; self.num_gates];
            let mut chosen_grid = vec![vec![0usize; group_size]; self.top_n];
            let mut gate_scores = vec![vec![0.0_f32; group_size]; self.top_n];
            for n in 0..group_size {
                let mut order: Vec<(f32, usize)> = raw_vals[b][n]
                    .iter()
                    .copied()
                    .enumerate()
                    .map(|(e, v)| (v, e))
                    .collect();
                order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut sum_top = 0.0_f32;
                for k in 0..self.top_n {
                    let (score, e) = order[k];
                    chosen_grid[k][n] = e;
                    gate_scores[k][n] = score;
                    topk_idx[(k * batch + b) * group_size + n] = e as u32;
                    sum_top += score;
                }
                let denom = sum_top.max(self.eps as f32);
                for k in 0..self.top_n {
                    gate_scores[k][n] /= denom;
                }
            }

            // 按 top_n 顺序与序列维 cumsum_exclusive 计算专家槽位与容量溢出丢弃。
            for k in 0..self.top_n {
                let mut local_cumsum = vec![0usize; self.num_gates];
                let thr = thresholds[k].max(self.eps as f32);
                let mut next_prev = prev_count.clone();
                for n in 0..group_size {
                    let p = probs_vec[(k * batch + b) * group_size + n];
                    let route = if k == 0 {
                        true
                    } else {
                        p < gate_scores[k][n] / thr
                    };
                    if !route {
                        continue;
                    }
                    let e = chosen_grid[k][n];
                    let pos = local_cumsum[e] + prev_count[e];
                    local_cumsum[e] += 1;
                    if pos < expert_capacity {
                        next_prev[e] += 1;
                        if k == 0 {
                            // 与 st_moe.py 一致：mask_1 = mask[0] 为共享视图，受容量溢出截断影响。
                            mask_1[(b * group_size + n) * self.num_gates + e] = 1.0;
                        }
                        let a_idx = ((((k * batch + b) * group_size + n) * self.num_gates + e)
                            * expert_capacity)
                            + pos;
                        assign_mask[a_idx] = 1.0;
                        let d_idx =
                            ((b * group_size + n) * self.num_gates + e) * expert_capacity + pos;
                        dispatch_bool[d_idx] = 1.0;
                    }
                }
                prev_count = next_prev;
            }
        }

        let dev = x.device();
        // 以可微方式 gather raw_gates 得到 top_n 权重并归一化。
        let flat_raw = raw_gates.reshape((batch * group_size, self.num_gates))?;
        let mut k_gates = Vec::with_capacity(self.top_n);
        for k in 0..self.top_n {
            let mut oh = vec![0.0_f32; batch * group_size * self.num_gates];
            for b in 0..batch {
                for n in 0..group_size {
                    let e = topk_idx[(k * batch + b) * group_size + n] as usize;
                    oh[(b * group_size + n) * self.num_gates + e] = 1.0;
                }
            }
            let oh_t = Tensor::from_vec(oh, (batch * group_size, self.num_gates), dev)?;
            let gk = flat_raw
                .mul(&oh_t)?
                .sum(1)?
                .reshape((1, batch, group_size))?;
            k_gates.push(gk);
        }
        let k_refs: Vec<&Tensor> = k_gates.iter().collect();
        let topk_gates = Tensor::cat(&k_refs, 0)?;
        let denom = topk_gates.sum_keepdim(0)?.clamp(self.eps, f64::INFINITY)?;
        let norm_gates = topk_gates.broadcast_div(&denom)?;

        let assign_t = Tensor::from_vec(
            assign_mask,
            (
                self.top_n,
                batch,
                group_size,
                self.num_gates,
                expert_capacity,
            ),
            dev,
        )?;
        let combine = norm_gates
            .unsqueeze(3)?
            .unsqueeze(4)?
            .broadcast_mul(&assign_t)?
            .sum(0)?;
        let dispatch_bool_t = Tensor::from_vec(
            dispatch_bool,
            (batch, group_size, self.num_gates, expert_capacity),
            dev,
        )?;
        // straight_through_dispatch_tensor = True
        let dispatch = dispatch_bool_t.add(&combine)?.sub(&combine.detach())?;

        let (balance_loss, router_z_loss) = if training {
            let mask_1_t = Tensor::from_vec(mask_1, (batch, group_size, self.num_gates), dev)?;
            let density_1 = mask_1_t.mean(1)?;
            let density_proxy = raw_gates.mean(1)?;
            let scale = (self.num_gates * self.num_gates) as f64;
            let bal = density_proxy
                .mul(&density_1)?
                .mean_all()?
                .affine(scale, 0.0)?;
            let lse = logsumexp_last(&gate_logits)?;
            let rz = lse.sqr()?.mean_all()?;
            (bal, rz)
        } else {
            (
                Tensor::zeros((), DType::F32, dev)?,
                Tensor::zeros((), DType::F32, dev)?,
            )
        };
        Ok(TopNGatingOutput {
            dispatch,
            combine,
            balance_loss,
            router_z_loss,
        })
    }
}

pub struct MoeOutput {
    pub outputs: Tensor,
    pub total_aux_loss: Tensor,
    pub balance_loss: Tensor,
    pub router_z_loss: Tensor,
}

#[derive(Clone, Debug)]
pub struct Moe {
    pub dim: usize,
    pub num_experts: usize,
    pub gate: TopNGating,
    pub experts: Vec<Expert>,
    pub balance_loss_coef: f64,
    pub router_z_loss_coef: f64,
}

impl Moe {
    pub fn forward(
        &self,
        x: &Tensor,
        training: bool,
        routing_probs: Option<&Tensor>,
    ) -> Result<MoeOutput> {
        let (batch, seq_len, dim) = x.dims3()?;
        let gated = self.gate.forward(x, training, routing_probs)?;
        let (_, _, num_e, cap) = gated.dispatch.dims4()?;

        // expert_inputs: einsum("bnd,bnec->becd")
        let d_mat = gated
            .dispatch
            .permute((0, 2, 3, 1))?
            .contiguous()?
            .reshape((batch, num_e * cap, seq_len))?;
        let expert_inputs = d_mat
            .matmul(&x.contiguous()?)?
            .reshape((batch, num_e, cap, dim))?;

        let mut e_outs = Vec::with_capacity(self.num_experts);
        for (e, expert) in self.experts.iter().enumerate() {
            let inp = expert_inputs.narrow(1, e, 1)?.squeeze(1)?.contiguous()?;
            let out = expert.forward(&inp)?;
            e_outs.push(out.unsqueeze(1)?);
        }
        let e_refs: Vec<&Tensor> = e_outs.iter().collect();
        let expert_outputs = Tensor::cat(&e_refs, 1)?;

        // output: einsum("becd,bnec->bnd")
        let c_mat = gated.combine.reshape((batch, seq_len, num_e * cap))?;
        let eo_flat = expert_outputs.reshape((batch, num_e * cap, dim))?;
        let outputs = c_mat.matmul(&eo_flat)?;

        let total_aux_loss = gated
            .balance_loss
            .affine(self.balance_loss_coef, 0.0)?
            .add(&gated.router_z_loss.affine(self.router_z_loss_coef, 0.0)?)?;
        Ok(MoeOutput {
            outputs,
            total_aux_loss,
            balance_loss: gated.balance_loss,
            router_z_loss: gated.router_z_loss,
        })
    }
}

#[derive(Clone, Debug)]
pub struct SparseMoEBlock {
    pub moe: Moe,
    pub moe_prenorm: RmsNorm,
    pub ff_before: Option<Expert>,
    pub ff_after: Option<Expert>,
}

impl SparseMoEBlock {
    pub fn forward(
        &self,
        x: &Tensor,
        training: bool,
        routing_probs: Option<&Tensor>,
    ) -> Result<MoeOutput> {
        let mut h = x.clone();
        if let Some(ff) = &self.ff_before {
            h = ff.forward(&h)?.add(&h)?;
        }
        let moe_ret = self
            .moe
            .forward(&self.moe_prenorm.forward(&h)?, training, routing_probs)?;
        h = moe_ret.outputs.add(&h)?;
        if let Some(ff) = &self.ff_after {
            h = ff.forward(&h)?.add(&h)?;
        }
        Ok(MoeOutput {
            outputs: h,
            total_aux_loss: moe_ret.total_aux_loss,
            balance_loss: moe_ret.balance_loss,
            router_z_loss: moe_ret.router_z_loss,
        })
    }
}
