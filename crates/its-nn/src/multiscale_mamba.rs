//! 多尺度 Mamba 与质检条件稀疏专家（`QCMTWaveSME` / `WaveMamba` / `MTWaveMamba*`）共用原语（#24）。

use candle_core::{DType, Result, Tensor};

use crate::mamba::{LayerNorm, MambaBlock};
use crate::tensor_ops::{linear_nd_f32, softmax_last_dim_f32};

/// 对应 `WaveMamba.py` / `MTWaveMamba.py` / `MTWaveMambaMOE.py` 中的 `MambaBlock`。
///
/// 路径：`LayerNorm(in_channels) -> in_proj(in_channels -> d_model) -> mamba -> out_proj(d_model -> in_channels) + x`。
#[derive(Clone, Debug)]
pub struct WaveMambaBlock {
    pub in_channels: usize,
    pub d_model: usize,
    pub norm: LayerNorm,
    pub in_proj_w: Tensor,
    pub in_proj_b: Tensor,
    pub mamba: MambaBlock,
    pub out_proj_w: Tensor,
    pub out_proj_b: Tensor,
}

impl WaveMambaBlock {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (_batch, _seq, channels) = x.dims3()?;
        if channels != self.in_channels {
            candle_core::bail!(
                "WaveMambaBlock 输入通道不符：期望 {}，实际 {channels}",
                self.in_channels
            );
        }
        let h = self.norm.forward(x)?;
        let h = linear_nd_f32(&h, &self.in_proj_w, Some(&self.in_proj_b))?;
        let h = self.mamba.forward(&h)?;
        let h = linear_nd_f32(&h, &self.out_proj_w, Some(&self.out_proj_b))?;
        h.add(x)
    }
}

/// 低频条件动态图调制器（`qc_mtwave_sme.py::LowFreqGraphModulator`）。
///
/// `M = ReLU(Linear(r_bar))`，`P, Q = Linear(M) -> [B, N, rank]`，`A_t = softmax(relu(P Q^T), dim=-1)`。
#[derive(Clone, Debug)]
pub struct LowFreqGraphModulator {
    pub n_nodes: usize,
    pub rank: usize,
    pub mlp_w: Tensor,
    pub mlp_b: Tensor,
    pub proj_p_w: Tensor,
    pub proj_p_b: Tensor,
    pub proj_q_w: Tensor,
    pub proj_q_b: Tensor,
}

impl LowFreqGraphModulator {
    pub fn forward(&self, r_bar: &Tensor) -> Result<Tensor> {
        let (batch, _d_lf) = r_bar.dims2()?;
        let m = linear_nd_f32(r_bar, &self.mlp_w, Some(&self.mlp_b))?.relu()?;
        let p = linear_nd_f32(&m, &self.proj_p_w, Some(&self.proj_p_b))?.reshape((
            batch,
            self.n_nodes,
            self.rank,
        ))?;
        let q = linear_nd_f32(&m, &self.proj_q_w, Some(&self.proj_q_b))?.reshape((
            batch,
            self.n_nodes,
            self.rank,
        ))?;
        let scores = p.matmul(&q.transpose(1, 2)?.contiguous()?)?.relu()?;
        softmax_last_dim_f32(&scores)
    }
}

/// 子带图传播（`qc_mtwave_sme.py::SubbandGraphProp`）：`z_l + relu(node_mix((a_t @ z_l)^T)^T)`。
#[derive(Clone, Debug)]
pub struct SubbandGraphProp {
    pub n_nodes: usize,
    pub node_mix_w: Tensor,
    pub node_mix_b: Tensor,
}

impl SubbandGraphProp {
    pub fn forward(&self, z_l: &Tensor, a_t: &Tensor) -> Result<Tensor> {
        let (batch, nodes, _len) = z_l.dims3()?;
        if nodes != self.n_nodes {
            candle_core::bail!(
                "SubbandGraphProp 节点数不符：期望 {}，实际 {nodes}",
                self.n_nodes
            );
        }
        if a_t.dims() != [batch, nodes, nodes] {
            candle_core::bail!(
                "SubbandGraphProp 邻接形状不符：期望 ({batch}, {nodes}, {nodes})，实际 {:?}",
                a_t.dims()
            );
        }
        let mixed = a_t.matmul(z_l)?;
        let h = linear_nd_f32(
            &mixed.transpose(1, 2)?.contiguous()?,
            &self.node_mix_w,
            Some(&self.node_mix_b),
        )?
        .transpose(1, 2)?
        .contiguous()?
        .relu()?;
        z_l.add(&h)
    }
}

/// 单个 Mamba 专家（`qc_mtwave_sme.py::MambaExpert`）。
#[derive(Clone, Debug)]
pub struct MambaExpert {
    pub in_channels: usize,
    pub norm: LayerNorm,
    pub in_proj_w: Tensor,
    pub in_proj_b: Tensor,
    pub core: MambaBlock,
    pub out_proj_w: Tensor,
    pub out_proj_b: Tensor,
}

impl MambaExpert {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (_batch, _seq, channels) = x.dims3()?;
        if channels != self.in_channels {
            candle_core::bail!(
                "MambaExpert 输入通道不符：期望 {}，实际 {channels}",
                self.in_channels
            );
        }
        let h = self.norm.forward(x)?;
        let h = linear_nd_f32(&h, &self.in_proj_w, Some(&self.in_proj_b))?;
        let h = self.core.forward(&h)?;
        let h = linear_nd_f32(&h, &self.out_proj_w, Some(&self.out_proj_b))?;
        h.add(x)
    }
}

/// `SrSme` 输出与辅助诊断项（`moe_balance_loss` 保留计算图可微，其余诊断张量已 detach）。
#[derive(Clone, Debug)]
pub struct SrSmeAux {
    pub moe_balance_loss: Tensor,
    pub router_entropy: Tensor,
    pub expert_load: Tensor,
    pub expert_importance: Tensor,
    pub gate_probs: Tensor,
    pub top_idx: Vec<Vec<usize>>,
    pub routing_weights: Tensor,
    pub expert_calls: Vec<usize>,
}

/// 序列路由稀疏 Mamba 专家（`qc_mtwave_sme.py::SRSME`）。
///
/// 实现真 top-k 稀疏 dispatch：每个命中专家仅对其对应的样本子集执行前向，未命中专家调用次数严格为 `0`。
#[derive(Clone, Debug)]
pub struct SrSme {
    pub n_nodes: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub out_dim: usize,
    pub gate_w: Tensor,
    pub gate_b: Tensor,
    pub experts: Vec<MambaExpert>,
    pub quality_head_w: Tensor,
    pub quality_head_b: Tensor,
}

impl SrSme {
    pub fn forward(&self, x: &Tensor) -> Result<(Tensor, SrSmeAux)> {
        let (batch, horizon, nodes) = x.dims3()?;
        if batch == 0 || horizon == 0 || nodes != self.n_nodes {
            candle_core::bail!(
                "SrSme 输入形状非法：期望 (B>0, H>0, {}), 实际 {:?}",
                self.n_nodes,
                x.dims()
            );
        }
        if self.n_experts == 0 || self.experts.len() != self.n_experts {
            candle_core::bail!("SrSme 专家列表长度不符");
        }
        let k = self.top_k.min(self.n_experts);
        if k == 0 {
            candle_core::bail!("SrSme top_k 须为正");
        }

        let pooled = x.mean(1)?;
        let gate_logits = linear_nd_f32(&pooled, &self.gate_w, Some(&self.gate_b))?;
        let gate_probs = softmax_last_dim_f32(&gate_logits)?;

        // 读取 detached 门控概率仅用于决定离散 top-k 索引；权重仍从可微 gate_probs gather。
        let prob_rows = gate_probs.detach().to_vec2::<f32>()?;
        let mut top_idx = Vec::with_capacity(batch);
        let mut dispatch_data = vec![0.0_f32; batch * self.n_experts];
        let mut expert_samples: Vec<Vec<(usize, usize)>> = vec![Vec::new(); self.n_experts];
        for (bi, row) in prob_rows.iter().enumerate() {
            let mut order: Vec<(f32, usize)> = row
                .iter()
                .copied()
                .enumerate()
                .map(|(ei, p)| (p, ei))
                .collect();
            order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut chosen = Vec::with_capacity(k);
            for &(p, ei) in order.iter().take(k) {
                let _ = p;
                chosen.push(ei);
                dispatch_data[bi * self.n_experts + ei] = 1.0;
                expert_samples[ei].push((bi, ei));
            }
            top_idx.push(chosen);
        }

        let dispatch = Tensor::from_vec(dispatch_data, (batch, self.n_experts), x.device())?;
        // 稀疏归一化路由权重：`w = (gate_probs * dispatch) / (sum(gate_probs * dispatch) + 1e-9)`。
        let masked_probs = gate_probs.mul(&dispatch)?;
        let denom = masked_probs.sum_keepdim(1)?.affine(1.0, 1e-9)?;
        let routing_weights = masked_probs.broadcast_div(&denom)?;

        // 真稀疏 dispatch：只调用至少命中 1 个样本的专家，并保持完整自动微分链路。
        let mut expert_calls = vec![0usize; self.n_experts];
        let mut sample_contribs: Vec<Vec<Tensor>> = (0..batch).map(|_| Vec::new()).collect();
        for (ei, hits) in expert_samples.iter().enumerate() {
            if hits.is_empty() {
                continue;
            }
            expert_calls[ei] = 1;
            let idx_u32: Vec<u32> = hits.iter().map(|&(bi, _)| bi as u32).collect();
            let idx_t = Tensor::from_vec(idx_u32, hits.len(), x.device())?;
            let x_sub = x.index_select(&idx_t, 0)?;
            let y_sub = self.experts[ei].forward(&x_sub)?;
            for (local_i, &(bi, _)) in hits.iter().enumerate() {
                let y_i = y_sub.narrow(0, local_i, 1)?;
                let w_i = routing_weights
                    .narrow(0, bi, 1)?
                    .narrow(1, ei, 1)?
                    .reshape((1, 1, 1))?;
                sample_contribs[bi].push(y_i.broadcast_mul(&w_i)?);
            }
        }

        let mut h_rows = Vec::with_capacity(batch);
        for contribs in sample_contribs {
            let mut acc: Option<Tensor> = None;
            for part in contribs {
                acc = Some(match acc {
                    None => part,
                    Some(prev) => prev.add(&part)?,
                });
            }
            let row = match acc {
                Some(t) => t,
                None => Tensor::zeros((1, horizon, nodes), DType::F32, x.device())?,
            };
            h_rows.push(row);
        }
        let h_refs: Vec<&Tensor> = h_rows.iter().collect();
        let h_star = Tensor::cat(&h_refs, 0)?;

        // Switch 负载均衡损失：`n_experts * sum(f_k * p_k)`。
        let f_k = dispatch.mean(0)?;
        let p_k = gate_probs.mean(0)?;
        let moe_balance_loss = f_k
            .mul(&p_k)?
            .sum_all()?
            .affine(self.n_experts as f64, 0.0)?;

        let quality = linear_nd_f32(
            &h_star.reshape((batch * horizon, nodes))?,
            &self.quality_head_w,
            Some(&self.quality_head_b),
        )?
        .reshape((batch, horizon, self.out_dim))?;

        let router_entropy = gate_probs
            .detach()
            .affine(1.0, 1e-9)?
            .log()?
            .mul(&gate_probs.detach())?
            .neg()?
            .sum(1)?
            .mean(0)?;

        Ok((
            quality,
            SrSmeAux {
                moe_balance_loss,
                router_entropy,
                expert_load: f_k.detach(),
                expert_importance: p_k.detach(),
                gate_probs: gate_probs.detach(),
                top_idx,
                routing_weights: routing_weights.detach(),
                expert_calls,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mamba::MambaBlockConfig;
    use candle_core::{Device, Var};

    fn make_expert(in_channels: usize, d_model: usize, bias: f32) -> Result<MambaExpert> {
        let dev = &Device::Cpu;
        let di = d_model;
        Ok(MambaExpert {
            in_channels,
            norm: LayerNorm {
                weight: Tensor::ones(in_channels, DType::F32, dev)?,
                bias: Tensor::zeros(in_channels, DType::F32, dev)?,
                eps: 1e-5,
            },
            in_proj_w: Tensor::zeros((d_model, in_channels), DType::F32, dev)?,
            in_proj_b: Tensor::zeros(d_model, DType::F32, dev)?,
            core: MambaBlock {
                cfg: MambaBlockConfig {
                    d_model,
                    d_state: 2,
                    d_conv: 2,
                    expand: 1,
                    dt_rank: 1,
                    conv_bias: true,
                    bias: false,
                },
                in_proj_weight: Tensor::zeros((di * 2, d_model), DType::F32, dev)?,
                in_proj_bias: None,
                conv1d_weight: Tensor::zeros((di, 1, 2), DType::F32, dev)?,
                conv1d_bias: Some(Tensor::zeros(di, DType::F32, dev)?),
                x_proj_weight: Tensor::zeros((5, di), DType::F32, dev)?,
                dt_proj_weight: Tensor::zeros((di, 1), DType::F32, dev)?,
                dt_proj_bias: Tensor::zeros(di, DType::F32, dev)?,
                a_log: Tensor::zeros((di, 2), DType::F32, dev)?,
                d_skip: Tensor::ones(di, DType::F32, dev)?,
                out_proj_weight: Tensor::zeros((d_model, di), DType::F32, dev)?,
                out_proj_bias: None,
            },
            out_proj_w: Tensor::zeros((in_channels, d_model), DType::F32, dev)?,
            out_proj_b: Tensor::full(bias, in_channels, dev)?,
        })
    }

    #[test]
    fn srsme_skips_unrouted_experts_and_backprops_balance_loss() -> Result<()> {
        let dev = &Device::Cpu;
        let gate_w = Var::zeros((3, 2), DType::F32, dev)?;
        let srsme = SrSme {
            n_nodes: 2,
            n_experts: 3,
            top_k: 1,
            out_dim: 1,
            gate_w: gate_w.as_tensor().clone(),
            gate_b: Tensor::from_vec(vec![10.0_f32, 0.0, 0.0], 3, dev)?,
            experts: vec![
                make_expert(2, 2, 1.0)?,
                make_expert(2, 2, 2.0)?,
                make_expert(2, 2, 3.0)?,
            ],
            quality_head_w: Tensor::ones((1, 2), DType::F32, dev)?,
            quality_head_b: Tensor::zeros(1, DType::F32, dev)?,
        };
        let x = Tensor::from_vec(vec![1.0_f32, 2.0, 3.0, 4.0], (2, 1, 2), dev)?;
        let (q, aux) = srsme.forward(&x)?;
        assert_eq!(q.dims(), &[2, 1, 1]);
        assert_eq!(aux.expert_calls, vec![1, 0, 0]);
        let grads = aux.moe_balance_loss.backward()?;
        let gw_grad = grads.get(&gate_w).ok_or_else(|| {
            candle_core::Error::Msg("missing gate_w grad from moe_balance_loss".into())
        })?;
        let vals = gw_grad.to_vec2::<f32>()?;
        assert!(vals.iter().flatten().all(|v| v.is_finite()));
        assert!(vals.iter().flatten().any(|&v| v.abs() > 0.0));
        Ok(())
    }

    #[test]
    fn revin_denorm_delta_excludes_anchor() -> Result<()> {
        let dev = &Device::Cpu;
        let rev = crate::revin::RevIN {
            num_features: 2,
            eps: 1e-5,
            subtract_last: false,
            affine_weight: Some(Tensor::from_vec(vec![2.0_f32, 4.0], 2, dev)?),
            affine_bias: Some(Tensor::from_vec(vec![1.0_f32, -1.0], 2, dev)?),
        };
        let x = Tensor::from_vec(vec![10.0_f32, 20.0, 14.0, 28.0], (1, 2, 2), dev)?;
        let (_xn, stats) = rev.norm(&x)?;
        let delta_norm = Tensor::from_vec(vec![1.0_f32, -1.0], (1, 1, 2), dev)?;
        let got = rev.denorm_delta(&delta_norm, &stats)?.to_vec3::<f32>()?;
        assert!((got[0][0][0] - 0.0).abs() < 1e-5);
        assert!((got[0][0][1] - 0.0).abs() < 1e-5);
        let d2 = rev.denorm(&delta_norm, &stats)?.to_vec3::<f32>()?;
        assert!((d2[0][0][0] - 12.0).abs() < 1e-4);
        assert!((d2[0][0][1] - 24.0).abs() < 1e-4);
        Ok(())
    }
}
