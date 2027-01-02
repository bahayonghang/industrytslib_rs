//! GCGNet（Graph-Consistent Generative Network）CPU `f32` 原生实现（#25，4.0.1-cpu-8）。
//!
//! 对照上游 `GCGNet.py`、`gcgnet_layers/blocks.py` 与 `gcgnet_layers/graph.py` 实现：
//! - `PatchEmbedding`（末维 replicate 填充 + 正弦位置编码 `patch_embedding.position_embedding.pe`）
//! - `VAE`（训练与推理期均按确定性 `NoiseReplay` 或默认零噪声执行重参数化）
//! - `GraphDiscriminator`（`GraphLearner` 精确对称邻接 + `_GraphVAE` 上三角对称还原）
//! - `Sparsifier`（GELU + top-k 稀疏掩码 + `_MaskMOE` 噪声 top-p 门控与变量优先节点序掩码）
//! - `GCNStack`（L1 行归一化 + 多头图卷积 + 层间 ReLU）
//! - `_FlattenHead` 与保留但不参与前向的 `ffn.{0,3}.*` 参数（反传梯度严格为 0）。

use std::collections::BTreeSet;

use candle_core::{DType, Device, Tensor};
use its_nn::attention::sinusoidal_pe;
use its_nn::tensor_ops::{linear_nd_f32, softmax_last_dim_f32, var_along_dim};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::graph_lf_world::{
    GCGNET_ID, GraphLfWorldError, GraphLfWorldErrorKind, GraphLfWorldModel, InitSpec, NamedTensors,
    check_dropout_zero, check_exact_keys, check_finite_f32, require_f32, tensor_err,
};
use crate::multiscale_mamba::package::{
    decode_multiscale_mamba_safetensors, encode_multiscale_mamba_safetensors,
};

pub const PE_BUFFER_KEY: &str = "patch_embedding.position_embedding.pe";
const PE_MAX_LEN: usize = 5000;
const MOE_NUM_EXPERTS: usize = 3;
const MOE_TOP_P: f32 = 0.5;
const SPARSIFIER_ALPHA: f64 = 0.5;

fn default_task_name() -> String {
    "long_term_forecast".to_owned()
}

fn default_patch_len() -> usize {
    24
}

fn default_e_layers() -> usize {
    1
}

fn default_rank() -> usize {
    4
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GcgNetConfig {
    #[serde(default = "default_task_name")]
    pub task_name: String,
    pub seq_len: usize,
    pub pred_len: usize,
    pub enc_in: usize,
    pub series_dim: usize,
    #[serde(default = "default_patch_len")]
    pub patch_len: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_heads: usize,
    #[serde(default = "default_e_layers")]
    pub e_layers: usize,
    #[serde(default = "default_rank")]
    pub rank: usize,
    #[serde(default)]
    pub dropout: f64,
    #[serde(default = "default_true")]
    pub use_norm: bool,
    #[serde(default = "default_true")]
    pub use_future_exog: bool,
}

impl GcgNetConfig {
    pub fn exog_num(&self) -> usize {
        self.enc_in.saturating_sub(self.series_dim)
    }

    pub fn input_patch_num(&self) -> usize {
        if self.patch_len == 0 {
            0
        } else {
            self.seq_len / self.patch_len
        }
    }

    pub fn input_len(&self) -> usize {
        self.patch_len.saturating_mul(self.input_patch_num())
    }

    pub fn pred_patch_num(&self) -> usize {
        if self.patch_len == 0 {
            0
        } else {
            self.pred_len.div_ceil(self.patch_len)
        }
    }

    pub fn total_patch_num(&self) -> usize {
        self.input_patch_num().saturating_add(self.pred_patch_num())
    }

    pub fn nodes_num(&self) -> usize {
        self.enc_in.saturating_mul(self.total_patch_num())
    }

    pub fn latent_dim(&self) -> usize {
        self.d_model / 2
    }

    pub fn triu_dim(&self) -> usize {
        let n = self.nodes_num();
        n.saturating_mul(n.saturating_add(1)) / 2
    }

    pub fn validate(&self) -> Result<(), GraphLfWorldError> {
        check_dropout_zero(self.dropout, GCGNET_ID)?;
        if self.task_name.trim().is_empty() {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "task_name",
                GCGNET_ID,
                "task_name 不能为空",
            ));
        }
        if self.seq_len == 0
            || self.pred_len == 0
            || self.enc_in == 0
            || self.series_dim == 0
            || self.patch_len == 0
            || self.d_model < 2
            || self.d_ff == 0
            || self.n_heads == 0
            || self.e_layers == 0
        {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "config",
                GCGNET_ID,
                "GCGNet 维度与层数参数须为有效正整数且 d_model >= 2",
            ));
        }
        if self.series_dim > self.enc_in {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "series_dim",
                GCGNET_ID,
                "series_dim 不能大于 enc_in",
            ));
        }
        if self.d_model % self.n_heads != 0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "n_heads",
                GCGNET_ID,
                "d_model 须能被 n_heads 整除",
            ));
        }
        if self.input_patch_num() == 0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "patch_len",
                GCGNET_ID,
                "seq_len 须不少于 patch_len",
            ));
        }
        let total_patches = self
            .input_patch_num()
            .checked_add(self.pred_patch_num())
            .ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidConfig,
                    "patch_len",
                    GCGNET_ID,
                    "分块数量溢出",
                )
            })?;
        if total_patches > PE_MAX_LEN {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "seq_len",
                GCGNET_ID,
                "分块总数超出正弦位置编码长度上限",
            ));
        }
        let nodes = self.enc_in.checked_mul(total_patches).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "enc_in",
                GCGNET_ID,
                "图节点数量溢出",
            )
        })?;
        let _ = nodes
            .checked_add(1)
            .and_then(|v| nodes.checked_mul(v))
            .ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidConfig,
                    "enc_in",
                    GCGNET_ID,
                    "图邻接矩阵元素数溢出",
                )
            })?;
        let _ = self.d_model.checked_mul(total_patches).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "d_model",
                GCGNET_ID,
                "预测头输入维度溢出",
            )
        })?;
        Ok(())
    }
}

/// 确定性 `randn_like` 抽样序列回放器：支持消费冻结噪声列表或默认全零噪声。
#[derive(Clone, Debug)]
pub struct NoiseReplay {
    draws: Option<Vec<Tensor>>,
    cursor: usize,
}

impl NoiseReplay {
    pub fn zeros() -> Self {
        Self {
            draws: None,
            cursor: 0,
        }
    }

    pub fn from_draws(draws: Vec<Tensor>) -> Self {
        Self {
            draws: Some(draws),
            cursor: 0,
        }
    }

    pub fn remaining(&self) -> usize {
        match &self.draws {
            Some(list) => list.len().saturating_sub(self.cursor),
            None => 0,
        }
    }

    pub fn is_exhausted(&self) -> bool {
        self.remaining() == 0
    }

    pub fn ensure_exhausted(&self, origin: &str, field: &str) -> Result<(), GraphLfWorldError> {
        if !self.is_exhausted() {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                field,
                origin,
                "存在未消费的确定性噪声抽样张量",
            ));
        }
        Ok(())
    }

    pub fn next_like(
        &mut self,
        expected_shape: &[usize],
        origin: &str,
        field: &str,
    ) -> Result<Tensor, GraphLfWorldError> {
        match &self.draws {
            None => Tensor::zeros(expected_shape, DType::F32, &Device::Cpu)
                .map_err(|e| tensor_err(origin, field, e)),
            Some(list) => {
                let draw = list.get(self.cursor).ok_or_else(|| {
                    GraphLfWorldError::new(
                        GraphLfWorldErrorKind::InvalidInput,
                        field,
                        origin,
                        "确定性噪声抽样序列已耗尽",
                    )
                })?;
                check_finite_f32(draw, origin, field)?;
                if draw.dims() != expected_shape {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::InvalidInput,
                        field,
                        origin,
                        "确定性噪声张量形状与期望不符",
                    ));
                }
                self.cursor += 1;
                Ok(draw.detach())
            }
        }
    }
}

#[derive(Clone, Debug)]
struct LinearLayer {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl LinearLayer {
    fn forward(&self, x: &Tensor, field: &str) -> Result<Tensor, GraphLfWorldError> {
        linear_nd_f32(x, &self.weight, self.bias.as_ref())
            .map_err(|e| tensor_err(GCGNET_ID, field, e))
    }
}

#[derive(Clone, Debug)]
struct PatchEmbeddingLayer {
    patch_len: usize,
    stride: usize,
    value_embedding: LinearLayer,
    pe: Tensor,
}

impl PatchEmbeddingLayer {
    fn forward(&self, x: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        let (b, n_vars, input_len) = x
            .dims3()
            .map_err(|e| tensor_err(GCGNET_ID, "patch_embedding.x", e))?;
        if input_len == 0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x",
                GCGNET_ID,
                "时间步长度不能为空",
            ));
        }
        let diff = (input_len as isize) - (self.patch_len as isize);
        let rem = diff.rem_euclid(self.stride as isize) as usize;
        let pad_right = (self.stride - rem) % self.stride;
        let padded = if pad_right > 0 {
            let last = x
                .narrow(2, input_len - 1, 1)
                .map_err(|e| tensor_err(GCGNET_ID, "patch_embedding.pad_last", e))?;
            let mut parts: Vec<&Tensor> = Vec::with_capacity(1 + pad_right);
            parts.push(x);
            for _ in 0..pad_right {
                parts.push(&last);
            }
            Tensor::cat(&parts, 2)
                .map_err(|e| tensor_err(GCGNET_ID, "patch_embedding.pad_cat", e))?
        } else {
            x.clone()
        };
        let padded_len = padded
            .dim(2)
            .map_err(|e| tensor_err(GCGNET_ID, "patch_embedding.padded_len", e))?;
        if padded_len < self.patch_len {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x",
                GCGNET_ID,
                "填充后序列长度小于 patch_len",
            ));
        }
        let n_patches = (padded_len - self.patch_len) / self.stride + 1;
        let unfolded = if self.stride == self.patch_len {
            padded
                .contiguous()
                .and_then(|t| t.reshape((b * n_vars, n_patches, self.patch_len)))
                .map_err(|e| tensor_err(GCGNET_ID, "patch_embedding.unfold", e))?
        } else {
            let mut slices = Vec::with_capacity(n_patches);
            for p in 0..n_patches {
                slices.push(
                    padded
                        .narrow(2, p * self.stride, self.patch_len)
                        .map_err(|e| tensor_err(GCGNET_ID, "patch_embedding.slice", e))?,
                );
            }
            Tensor::stack(&slices, 2)
                .and_then(|t| t.contiguous())
                .and_then(|t| t.reshape((b * n_vars, n_patches, self.patch_len)))
                .map_err(|e| tensor_err(GCGNET_ID, "patch_embedding.unfold", e))?
        };
        let pe_len = self
            .pe
            .dim(1)
            .map_err(|e| tensor_err(GCGNET_ID, PE_BUFFER_KEY, e))?;
        if n_patches > pe_len {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x",
                GCGNET_ID,
                "分块数量超过位置编码表上限",
            ));
        }
        let val = self
            .value_embedding
            .forward(&unfolded, "patch_embedding.value_embedding")?;
        let pe = self
            .pe
            .narrow(1, 0, n_patches)
            .map_err(|e| tensor_err(GCGNET_ID, PE_BUFFER_KEY, e))?;
        val.broadcast_add(&pe)
            .map_err(|e| tensor_err(GCGNET_ID, "patch_embedding.add_pe", e))
    }
}

#[derive(Clone, Debug)]
struct VaeLayer {
    enc0: LinearLayer,
    enc2: LinearLayer,
    fc_mu: LinearLayer,
    fc_logvar: LinearLayer,
    dec0: LinearLayer,
    dec2: LinearLayer,
    dec4: LinearLayer,
}

impl VaeLayer {
    fn forward(
        &self,
        x: &Tensor,
        noise: &mut NoiseReplay,
        noise_field: &str,
    ) -> Result<(Tensor, Tensor, Tensor), GraphLfWorldError> {
        let h0 = self
            .enc0
            .forward(x, "vae.encoder.0")?
            .relu()
            .map_err(|e| tensor_err(GCGNET_ID, "vae.encoder.1", e))?;
        let h1 = self
            .enc2
            .forward(&h0, "vae.encoder.2")?
            .relu()
            .map_err(|e| tensor_err(GCGNET_ID, "vae.encoder.3", e))?;
        let mu = self.fc_mu.forward(&h1, "vae.fc_mu")?;
        let logvar = self.fc_logvar.forward(&h1, "vae.fc_logvar")?;
        let std = logvar
            .affine(0.5, 0.0)
            .and_then(|t| t.exp())
            .map_err(|e| tensor_err(GCGNET_ID, "vae.std", e))?;
        let eps = noise.next_like(std.dims(), GCGNET_ID, noise_field)?;
        let z = mu
            .add(
                &eps.mul(&std)
                    .map_err(|e| tensor_err(GCGNET_ID, "vae.eps_std", e))?,
            )
            .map_err(|e| tensor_err(GCGNET_ID, "vae.reparam", e))?;
        let d0 = self
            .dec0
            .forward(&z, "vae.decoder.0")?
            .relu()
            .map_err(|e| tensor_err(GCGNET_ID, "vae.decoder.1", e))?;
        let d1 = self
            .dec2
            .forward(&d0, "vae.decoder.2")?
            .relu()
            .map_err(|e| tensor_err(GCGNET_ID, "vae.decoder.3", e))?;
        let out = self.dec4.forward(&d1, "vae.decoder.4")?;
        Ok((out, mu, logvar))
    }
}

#[derive(Clone, Debug)]
struct GraphLearnerLayer {
    n_heads: usize,
    proj_1: LinearLayer,
    proj_2: LinearLayer,
}

impl GraphLearnerLayer {
    fn forward(&self, x: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        let (b, n, d_model) = x
            .dims3()
            .map_err(|e| tensor_err(GCGNET_ID, "graph_learner.x", e))?;
        let d_head = d_model / self.n_heads;
        let p1 = self
            .proj_1
            .forward(x, "graph_learner.proj_1")?
            .reshape((b, n, self.n_heads, d_head))
            .and_then(|t| t.permute((0, 2, 1, 3)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(GCGNET_ID, "graph_learner.p1", e))?;
        let p2 = self
            .proj_2
            .forward(x, "graph_learner.proj_2")?
            .reshape((b, n, self.n_heads, d_head))
            .and_then(|t| t.permute((0, 2, 1, 3)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(GCGNET_ID, "graph_learner.p2", e))?;
        let p2_t = p2
            .transpose(2, 3)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(GCGNET_ID, "graph_learner.p2_t", e))?;
        let adj = p1
            .matmul(&p2_t)
            .and_then(|t| t.gelu_erf())
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(GCGNET_ID, "graph_learner.adj", e))?;
        let adj_t = adj
            .transpose(2, 3)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(GCGNET_ID, "graph_learner.adj_t", e))?;
        adj.add(&adj_t)
            .and_then(|t| t.affine(0.5, 0.0))
            .map_err(|e| tensor_err(GCGNET_ID, "graph_learner.sym", e))
    }
}

#[derive(Clone, Debug)]
struct GraphVaeLayer {
    max_num_nodes: usize,
    vae: VaeLayer,
    sym_indices: Tensor,
}

impl GraphVaeLayer {
    fn build_sym_indices(max_num_nodes: usize) -> Result<Tensor, GraphLfWorldError> {
        let mut triu_lookup = vec![0u32; max_num_nodes * max_num_nodes];
        let mut idx: u32 = 0;
        for r in 0..max_num_nodes {
            for c in r..max_num_nodes {
                triu_lookup[r * max_num_nodes + c] = idx;
                triu_lookup[c * max_num_nodes + r] = idx;
                idx += 1;
            }
        }
        Tensor::from_vec(triu_lookup, (max_num_nodes * max_num_nodes,), &Device::Cpu)
            .map_err(|e| tensor_err(GCGNET_ID, "graph_vae.sym_indices", e))
    }

    fn forward(
        &self,
        input_features: &Tensor,
        noise: &mut NoiseReplay,
        noise_field: &str,
    ) -> Result<(Tensor, Tensor, Tensor), GraphLfWorldError> {
        let (bh, n1, n2) = input_features
            .dims3()
            .map_err(|e| tensor_err(GCGNET_ID, "graph_vae.in", e))?;
        let n = self.max_num_nodes;
        if n1 != n || n2 != n {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "adj",
                GCGNET_ID,
                "图 VAE 输入邻接矩阵节点数与配置不符",
            ));
        }
        let graph_h = input_features
            .contiguous()
            .and_then(|t| t.reshape((bh, n * n)))
            .map_err(|e| tensor_err(GCGNET_ID, "graph_vae.flat", e))?;
        let (out, mu, logvar) = self.vae.forward(&graph_h, noise, noise_field)?;
        let full_adj = out
            .index_select(&self.sym_indices, 1)
            .and_then(|t| t.reshape((bh, n, n)))
            .map_err(|e| tensor_err(GCGNET_ID, "graph_vae.recover", e))?;
        Ok((full_adj, mu, logvar))
    }
}

#[derive(Clone, Debug)]
struct GraphDiscriminatorLayer {
    nodes_num: usize,
    n_heads: usize,
    graph_learner: GraphLearnerLayer,
    graph_vae: GraphVaeLayer,
}

impl GraphDiscriminatorLayer {
    fn forward(
        &self,
        x: &Tensor,
        noise: &mut NoiseReplay,
        noise_field: &str,
    ) -> Result<(Tensor, Tensor, Tensor), GraphLfWorldError> {
        let (b, n, _) = x
            .dims3()
            .map_err(|e| tensor_err(GCGNET_ID, "graph_discriminator.x", e))?;
        if n != self.nodes_num {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "node_features",
                GCGNET_ID,
                "图判别器节点数与配置不符",
            ));
        }
        let adj = self.graph_learner.forward(x)?;
        let adj_flat = adj
            .contiguous()
            .and_then(|t| t.reshape((b * self.n_heads, self.nodes_num, self.nodes_num)))
            .map_err(|e| tensor_err(GCGNET_ID, "graph_discriminator.flat", e))?;
        let (adj_recon, mu, logvar) = self.graph_vae.forward(&adj_flat, noise, noise_field)?;
        let adj_recon = adj_recon
            .reshape((b, self.n_heads, self.nodes_num, self.nodes_num))
            .map_err(|e| tensor_err(GCGNET_ID, "graph_discriminator.out", e))?;
        Ok((adj_recon, mu, logvar))
    }
}

#[derive(Clone, Debug)]
struct SparsifierLayer {
    patch_num: usize,
    top_p: f32,
    num_experts: usize,
    noisy_gating: bool,
    gate_w: Tensor,
    noise_w: Tensor,
    default_masks: Vec<f32>,
}

impl SparsifierLayer {
    fn build_default_masks(n_vars: usize, nodes_num: usize) -> Vec<f32> {
        let n_per_var = nodes_num / n_vars;
        let mut out = vec![0.0_f32; nodes_num * MOE_NUM_EXPERTS * nodes_num];
        for k in 0..nodes_num {
            let k_var = k / n_per_var;
            let k_patch = k % n_per_var;
            let base = k * MOE_NUM_EXPERTS * nodes_num;
            for d in 0..nodes_num {
                let s = if (d % n_per_var == k_patch) && (d != k) {
                    1.0_f32
                } else {
                    0.0_f32
                };
                let t = if d >= k_var * n_per_var && d < (k_var + 1) * n_per_var {
                    1.0_f32
                } else {
                    0.0_f32
                };
                let st = 1.0_f32 - s - t;
                out[base + d] = s;
                out[base + nodes_num + d] = t;
                out[base + 2 * nodes_num + d] = st;
            }
        }
        out
    }

    fn softplus_f32(x: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        let twenty = Tensor::full(20.0_f32, x.dims(), &Device::Cpu)
            .map_err(|e| tensor_err(GCGNET_ID, "softplus.const", e))?;
        let gt = x
            .gt(&twenty)
            .map_err(|e| tensor_err(GCGNET_ID, "softplus.gt", e))?;
        let clamped = x
            .minimum(&twenty)
            .map_err(|e| tensor_err(GCGNET_ID, "softplus.clamp", e))?;
        let sp = clamped
            .exp()
            .and_then(|t| t.affine(1.0, 1.0))
            .and_then(|t| t.log())
            .map_err(|e| tensor_err(GCGNET_ID, "softplus.log1p", e))?;
        gt.where_cond(x, &sp)
            .map_err(|e| tensor_err(GCGNET_ID, "softplus.where", e))
    }

    fn mask_topk(x: &Tensor, alpha: f64) -> Result<Tensor, GraphLfWorldError> {
        let dims = x.dims().to_vec();
        let last = *dims.last().ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "adj",
                GCGNET_ID,
                "邻接张量维度为空",
            )
        })?;
        let k = (alpha * (last as f64)).floor() as usize;
        let rows: usize = dims[..dims.len() - 1].iter().product();
        let flat = x
            .detach()
            .contiguous()
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| tensor_err(GCGNET_ID, "sparsifier.topk_read", e))?;
        let mut mask = vec![1.0_f32; flat.len()];
        let mut buf: Vec<(f32, usize)> = Vec::with_capacity(last);
        for r in 0..rows {
            let off = r * last;
            buf.clear();
            for j in 0..last {
                buf.push((flat[off + j], j));
            }
            buf.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, idx) in buf.iter().take(k.min(last)) {
                mask[off + idx] = 0.0;
            }
        }
        Tensor::from_vec(mask, dims.as_slice(), &Device::Cpu)
            .map_err(|e| tensor_err(GCGNET_ID, "sparsifier.topk_mask", e))
    }

    fn cross_entropy_loss(probs: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        let bh = probs
            .dim(0)
            .map_err(|e| tensor_err(GCGNET_ID, "mask_moe.ce_dim", e))?;
        if bh == 1 {
            return Tensor::new(0.0_f32, &Device::Cpu)
                .map_err(|e| tensor_err(GCGNET_ID, "mask_moe.ce_zero", e));
        }
        probs
            .affine(1.0, 1e-10)
            .and_then(|t| t.log())
            .and_then(|l| probs.mul(&l))
            .and_then(|p| p.sum(1))
            .and_then(|s| s.mean_all())
            .and_then(|m| m.neg())
            .map_err(|e| tensor_err(GCGNET_ID, "mask_moe.ce", e))
    }

    fn cv_squared_loss(x: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        let rows = x
            .dim(0)
            .map_err(|e| tensor_err(GCGNET_ID, "mask_moe.cv_dim", e))?;
        if rows == 1 {
            return Tensor::new(0.0_f32, &Device::Cpu)
                .map_err(|e| tensor_err(GCGNET_ID, "mask_moe.cv_zero", e));
        }
        let n = x.elem_count();
        if n <= 1 {
            return Tensor::new(0.0_f32, &Device::Cpu)
                .map_err(|e| tensor_err(GCGNET_ID, "mask_moe.cv_zero", e));
        }
        let mean = x
            .mean_all()
            .map_err(|e| tensor_err(GCGNET_ID, "mask_moe.cv_mean", e))?;
        let var = x
            .broadcast_sub(&mean)
            .and_then(|d| d.sqr())
            .and_then(|s| s.sum_all())
            .and_then(|tot| tot.affine(1.0 / ((n - 1) as f64), 0.0))
            .map_err(|e| tensor_err(GCGNET_ID, "mask_moe.cv_var", e))?;
        let denom = mean
            .sqr()
            .and_then(|m2| m2.affine(1.0, 1e-10))
            .map_err(|e| tensor_err(GCGNET_ID, "mask_moe.cv_denom", e))?;
        var.div(&denom)
            .map_err(|e| tensor_err(GCGNET_ID, "mask_moe.cv_div", e))
    }

    fn mask_moe_forward(
        &self,
        adj: &Tensor,
        is_training: bool,
        noise: &mut NoiseReplay,
    ) -> Result<(Tensor, Tensor), GraphLfWorldError> {
        let (b, h, l, l2) = adj
            .dims4()
            .map_err(|e| tensor_err(GCGNET_ID, "mask_moe.adj", e))?;
        if l != l2 || l != self.patch_num {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "adj",
                GCGNET_ID,
                "稀疏化输入邻接矩阵尺寸与节点数不符",
            ));
        }
        let bh = b * h;
        let e = self.num_experts;
        if self.top_p == 0.0 {
            let mut eye = vec![0.0_f32; l * l];
            for i in 0..l {
                eye[i * l + i] = 1.0;
            }
            let mask_base = Tensor::from_vec(eye, (1, 1, l, l), &Device::Cpu)
                .and_then(|t| t.broadcast_as((b, h, l, l)))
                .and_then(|t| t.contiguous())
                .map_err(|err| tensor_err(GCGNET_ID, "mask_moe.eye", err))?;
            let zero = Tensor::new(0.0_f32, &Device::Cpu)
                .map_err(|err| tensor_err(GCGNET_ID, "mask_moe.zero", err))?;
            return Ok((mask_base, zero));
        }

        let x_flat = adj
            .contiguous()
            .and_then(|t| t.reshape((bh, l, l)))
            .map_err(|err| tensor_err(GCGNET_ID, "mask_moe.flat", err))?;
        let clean_logits = linear_nd_f32(&x_flat, &self.gate_w, None)
            .map_err(|err| tensor_err(GCGNET_ID, "mask_moe.gate", err))?;
        let raw_logits = if self.noisy_gating && is_training {
            let raw_noise = linear_nd_f32(&x_flat, &self.noise_w, None)
                .map_err(|err| tensor_err(GCGNET_ID, "mask_moe.noise", err))?;
            let noise_stddev = Self::softplus_f32(&raw_noise)?
                .affine(1.0, 1e-2)
                .map_err(|err| tensor_err(GCGNET_ID, "mask_moe.noise_std", err))?;
            let eps = noise.next_like(clean_logits.dims(), GCGNET_ID, "sparsifier.noise")?;
            clean_logits
                .add(
                    &eps.mul(&noise_stddev)
                        .map_err(|err| tensor_err(GCGNET_ID, "mask_moe.noise_mul", err))?,
                )
                .map_err(|err| tensor_err(GCGNET_ID, "mask_moe.noisy_logits", err))?
        } else {
            clean_logits
        };

        let probs = softmax_last_dim_f32(&raw_logits)
            .map_err(|err| tensor_err(GCGNET_ID, "mask_moe.softmax", err))?;
        let loss_dynamic = Self::cross_entropy_loss(&probs)?;

        let probs_vec = probs
            .detach()
            .contiguous()
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|err| tensor_err(GCGNET_ID, "mask_moe.probs_read", err))?;

        let total_rows = bh * l;
        let mut gates_vec = vec![0.0_f32; total_rows * e];
        let mut perm_vec = vec![0.0_f32; total_rows * e * e];
        let mut row_items: Vec<(f32, usize)> = Vec::with_capacity(e);
        let mut raw_mask: Vec<bool> = Vec::with_capacity(e);

        for row in 0..total_rows {
            let p_off = row * e;
            row_items.clear();
            for ex in 0..e {
                row_items.push((probs_vec[p_off + ex], ex));
            }
            row_items.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            raw_mask.clear();
            let mut cum = 0.0_f32;
            for &(val, _) in &row_items {
                cum += val;
                raw_mask.push(cum > self.top_p);
            }
            let threshold_idx = raw_mask.iter().position(|&m| m).unwrap_or(0);
            let perm_off = row * e * e;
            for (rank, &(_, ex)) in row_items.iter().enumerate() {
                let masked_out = raw_mask[rank] && rank != threshold_idx;
                if !masked_out {
                    gates_vec[p_off + ex] = 1.0_f32;
                    perm_vec[perm_off + ex * e + rank] = 1.0_f32;
                }
            }
        }

        let perm_mat = Tensor::from_vec(perm_vec, (bh, l, e, e), &Device::Cpu)
            .map_err(|err| tensor_err(GCGNET_ID, "mask_moe.perm_mat", err))?;
        let masked_sorted = probs
            .unsqueeze(2)
            .and_then(|t| t.matmul(&perm_mat))
            .and_then(|t| t.squeeze(2))
            .map_err(|err| tensor_err(GCGNET_ID, "mask_moe.sorted_probs", err))?;
        let summed = masked_sorted
            .sum(0)
            .map_err(|err| tensor_err(GCGNET_ID, "mask_moe.sum0", err))?;
        let loss_importance = Self::cv_squared_loss(&summed)?;
        let loss = loss_importance
            .add(
                &loss_dynamic
                    .affine(0.1, 0.0)
                    .map_err(|err| tensor_err(GCGNET_ID, "mask_moe.dyn_scale", err))?,
            )
            .map_err(|err| tensor_err(GCGNET_ID, "mask_moe.loss", err))?;

        let mut res_mask = vec![0.0_f32; bh * l * l];
        for idx in 0..bh {
            for li in 0..l {
                let g_off = (idx * l + li) * e;
                let m_base = li * e * l;
                let r_off = (idx * l + li) * l;
                for d in 0..l {
                    let mut acc = if li == d { 1.0_f32 } else { 0.0_f32 };
                    for ex in 0..e {
                        let g = gates_vec[g_off + ex];
                        if g != 0.0 {
                            acc += g * self.default_masks[m_base + ex * l + d];
                        }
                    }
                    res_mask[r_off + d] = acc;
                }
            }
        }
        let result_mask = Tensor::from_vec(res_mask, (b, h, l, l), &Device::Cpu)
            .map_err(|err| tensor_err(GCGNET_ID, "mask_moe.result_mask", err))?;
        Ok((result_mask, loss))
    }

    fn forward(
        &self,
        adj: &Tensor,
        is_training: bool,
        alpha: f64,
        noise: &mut NoiseReplay,
    ) -> Result<(Tensor, Tensor), GraphLfWorldError> {
        let adj_g = adj
            .gelu_erf()
            .map_err(|e| tensor_err(GCGNET_ID, "sparsifier.gelu", e))?;
        let topk_mask = Self::mask_topk(&adj_g, alpha)?;
        let adj_t = adj_g
            .mul(&topk_mask)
            .map_err(|e| tensor_err(GCGNET_ID, "sparsifier.topk_mul", e))?;
        let (moe_mask, loss) = self.mask_moe_forward(&adj_t, is_training, noise)?;
        let adj_out = adj_t
            .mul(&moe_mask)
            .map_err(|e| tensor_err(GCGNET_ID, "sparsifier.moe_mul", e))?;
        Ok((adj_out, loss))
    }
}

#[derive(Clone, Debug)]
struct GcnLayer {
    n_heads: usize,
    proj: LinearLayer,
}

impl GcnLayer {
    fn forward(&self, adj: &Tensor, x: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        let (b, n, d_model) = x.dims3().map_err(|e| tensor_err(GCGNET_ID, "gcn.x", e))?;
        let d_head = d_model / self.n_heads;
        let x_proj = self
            .proj
            .forward(x, "gcn.proj")?
            .reshape((b, n, self.n_heads, d_head))
            .and_then(|t| t.transpose(1, 2))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(GCGNET_ID, "gcn.x_proj", e))?;
        let adj_norm = GcgNet::l1_row_normalize(adj)?;
        adj_norm
            .contiguous()
            .and_then(|a| a.matmul(&x_proj))
            .and_then(|t| t.transpose(1, 2))
            .and_then(|t| t.contiguous())
            .and_then(|t| t.reshape((b, n, d_model)))
            .map_err(|e| tensor_err(GCGNET_ID, "gcn.out", e))
    }
}

#[derive(Clone, Debug)]
struct GcnStackLayer {
    layers: Vec<GcnLayer>,
}

impl GcnStackLayer {
    fn forward(&self, adj: &Tensor, x: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        let mut h = x.clone();
        let last_idx = self.layers.len().saturating_sub(1);
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(adj, &h)?;
            if i < last_idx {
                h = h.relu().map_err(|e| tensor_err(GCGNET_ID, "gcn.relu", e))?;
            }
        }
        Ok(h)
    }
}

#[derive(Clone, Debug)]
struct UnusedFfnLayer {
    fc0: LinearLayer,
    fc3: LinearLayer,
}

#[derive(Clone, Debug)]
struct FlattenHeadLayer {
    linear: LinearLayer,
    mlp0: LinearLayer,
    mlp3: LinearLayer,
}

impl FlattenHeadLayer {
    fn forward(&self, x: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        let x_p = x
            .permute((0, 3, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(GCGNET_ID, "head.perm1", e))?;
        let x_l = self.linear.forward(&x_p, "head.linear")?;
        let x_b = x_l
            .permute((0, 3, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(GCGNET_ID, "head.perm2", e))?;
        let (b, endo, patches, dm) = x_b
            .dims4()
            .map_err(|e| tensor_err(GCGNET_ID, "head.dims", e))?;
        let flat = x_b
            .reshape((b, endo, patches * dm))
            .map_err(|e| tensor_err(GCGNET_ID, "head.flatten", e))?;
        let h = self
            .mlp0
            .forward(&flat, "head.mlp.0")?
            .relu()
            .map_err(|e| tensor_err(GCGNET_ID, "head.mlp.1", e))?;
        self.mlp3.forward(&h, "head.mlp.3")
    }
}

#[derive(Clone, Debug)]
pub struct GcgNet {
    pub config: GcgNetConfig,
    patch_embedding: PatchEmbeddingLayer,
    vae: VaeLayer,
    graph_discriminator: GraphDiscriminatorLayer,
    sparsifier: SparsifierLayer,
    gcn: GcnStackLayer,
    /// 与上游 `state_dict` 严格对齐，但前向不调用（反传梯度恒为 0）。
    ffn: UnusedFfnLayer,
    head: FlattenHeadLayer,
}

fn param_specs(cfg: &GcgNetConfig) -> Vec<(String, Vec<usize>)> {
    let d_model = cfg.d_model;
    let d_ff = cfg.d_ff;
    let latent = cfg.latent_dim();
    let var_num = cfg.enc_in;
    let endo_num = cfg.series_dim;
    let input_patch_num = cfg.input_patch_num();
    let total_patch_num = cfg.total_patch_num();
    let nodes_num = cfg.nodes_num();
    let triu_dim = cfg.triu_dim();

    let mut specs = Vec::with_capacity(45 + cfg.e_layers * 2);
    let mut push_linear = |prefix: &str, out_dim: usize, in_dim: usize, bias: bool| {
        specs.push((format!("{prefix}.weight"), vec![out_dim, in_dim]));
        if bias {
            specs.push((format!("{prefix}.bias"), vec![out_dim]));
        }
    };

    push_linear(
        "patch_embedding.value_embedding",
        d_model,
        cfg.patch_len,
        false,
    );

    // VAE
    push_linear("vae.encoder.0", d_ff, d_model * input_patch_num, true);
    push_linear("vae.encoder.2", d_model, d_ff, true);
    push_linear("vae.fc_mu", latent, d_model, true);
    push_linear("vae.fc_logvar", latent, d_model, true);
    push_linear("vae.decoder.0", d_model, latent, true);
    push_linear("vae.decoder.2", d_ff, d_model, true);
    push_linear("vae.decoder.4", cfg.pred_len, d_ff, true);

    // GraphDiscriminator
    push_linear(
        "graph_discriminator.graph_learner.proj_1",
        d_model,
        d_model,
        true,
    );
    push_linear(
        "graph_discriminator.graph_learner.proj_2",
        d_model,
        d_model,
        true,
    );
    push_linear(
        "graph_discriminator.graph_vae.vae.encoder.0",
        d_ff,
        nodes_num * nodes_num,
        true,
    );
    push_linear(
        "graph_discriminator.graph_vae.vae.encoder.2",
        d_model,
        d_ff,
        true,
    );
    push_linear(
        "graph_discriminator.graph_vae.vae.fc_mu",
        latent,
        d_model,
        true,
    );
    push_linear(
        "graph_discriminator.graph_vae.vae.fc_logvar",
        latent,
        d_model,
        true,
    );
    push_linear(
        "graph_discriminator.graph_vae.vae.decoder.0",
        d_model,
        latent,
        true,
    );
    push_linear(
        "graph_discriminator.graph_vae.vae.decoder.2",
        d_ff,
        d_model,
        true,
    );
    push_linear(
        "graph_discriminator.graph_vae.vae.decoder.4",
        triu_dim,
        d_ff,
        true,
    );

    // Sparsifier
    push_linear(
        "sparsifier.mask_moe.gate",
        MOE_NUM_EXPERTS,
        nodes_num,
        false,
    );
    push_linear(
        "sparsifier.mask_moe.noise",
        MOE_NUM_EXPERTS,
        nodes_num,
        false,
    );

    // GCNStack
    for i in 0..cfg.e_layers {
        push_linear(&format!("gcn.layers.{i}.proj"), d_model, d_model, true);
    }

    // FFN (registered, never called in forward)
    push_linear("ffn.0", d_ff, d_model, true);
    push_linear("ffn.3", d_model, d_ff, true);

    // FlattenHead
    push_linear("head.linear", endo_num, var_num, true);
    push_linear("head.mlp.0", d_ff, d_model * total_patch_num, true);
    push_linear("head.mlp.3", cfg.pred_len, d_ff, true);

    specs
}

fn load_linear(
    params: &NamedTensors,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    has_bias: bool,
) -> Result<LinearLayer, GraphLfWorldError> {
    let weight = require_f32(
        params,
        &format!("{prefix}.weight"),
        &[out_dim, in_dim],
        GCGNET_ID,
    )?;
    let bias = if has_bias {
        Some(require_f32(
            params,
            &format!("{prefix}.bias"),
            &[out_dim],
            GCGNET_ID,
        )?)
    } else {
        None
    };
    Ok(LinearLayer { weight, bias })
}

fn insert_linear(prefix: &str, layer: &LinearLayer, out: &mut NamedTensors) {
    out.insert(format!("{prefix}.weight"), layer.weight.clone());
    if let Some(b) = &layer.bias {
        out.insert(format!("{prefix}.bias"), b.clone());
    }
}

fn load_vae(
    params: &NamedTensors,
    prefix: &str,
    input_len: usize,
    output_len: usize,
    d_model: usize,
    d_ff: usize,
    latent_dim: usize,
) -> Result<VaeLayer, GraphLfWorldError> {
    Ok(VaeLayer {
        enc0: load_linear(
            params,
            &format!("{prefix}.encoder.0"),
            d_ff,
            input_len,
            true,
        )?,
        enc2: load_linear(params, &format!("{prefix}.encoder.2"), d_model, d_ff, true)?,
        fc_mu: load_linear(
            params,
            &format!("{prefix}.fc_mu"),
            latent_dim,
            d_model,
            true,
        )?,
        fc_logvar: load_linear(
            params,
            &format!("{prefix}.fc_logvar"),
            latent_dim,
            d_model,
            true,
        )?,
        dec0: load_linear(
            params,
            &format!("{prefix}.decoder.0"),
            d_model,
            latent_dim,
            true,
        )?,
        dec2: load_linear(params, &format!("{prefix}.decoder.2"), d_ff, d_model, true)?,
        dec4: load_linear(
            params,
            &format!("{prefix}.decoder.4"),
            output_len,
            d_ff,
            true,
        )?,
    })
}

fn insert_vae(prefix: &str, vae: &VaeLayer, out: &mut NamedTensors) {
    insert_linear(&format!("{prefix}.encoder.0"), &vae.enc0, out);
    insert_linear(&format!("{prefix}.encoder.2"), &vae.enc2, out);
    insert_linear(&format!("{prefix}.fc_mu"), &vae.fc_mu, out);
    insert_linear(&format!("{prefix}.fc_logvar"), &vae.fc_logvar, out);
    insert_linear(&format!("{prefix}.decoder.0"), &vae.dec0, out);
    insert_linear(&format!("{prefix}.decoder.2"), &vae.dec2, out);
    insert_linear(&format!("{prefix}.decoder.4"), &vae.dec4, out);
}

fn kl_divergence_loss(
    mu: &Tensor,
    logvar: &Tensor,
    field: &str,
) -> Result<Tensor, GraphLfWorldError> {
    logvar
        .affine(1.0, 1.0)
        .and_then(|t| t.sub(&mu.sqr()?))
        .and_then(|t| t.sub(&logvar.exp()?))
        .and_then(|t| t.mean_all())
        .and_then(|t| t.affine(-0.5, 0.0))
        .map_err(|e| tensor_err(GCGNET_ID, field, e))
}

impl GcgNet {
    pub fn expected_param_keys(config: &GcgNetConfig) -> BTreeSet<String> {
        param_specs(config).into_iter().map(|(k, _)| k).collect()
    }

    pub fn expected_buffer_keys() -> BTreeSet<String> {
        BTreeSet::from([PE_BUFFER_KEY.to_owned()])
    }

    pub fn init(
        config: GcgNetConfig,
        spec: &InitSpec,
        seed: u64,
    ) -> Result<Self, GraphLfWorldError> {
        config.validate()?;
        spec.validate(GCGNET_ID).map_err(GraphLfWorldError::from)?;
        let mut params = NamedTensors::new();
        for (key, shape) in param_specs(&config) {
            let t = spec
                .gen_tensor(seed, &key, &shape, GCGNET_ID)
                .map_err(GraphLfWorldError::from)?;
            params.insert(key, t);
        }
        Self::from_named(config, &params, None)
    }

    pub fn from_named(
        config: GcgNetConfig,
        params: &NamedTensors,
        buffers: Option<&NamedTensors>,
    ) -> Result<Self, GraphLfWorldError> {
        config.validate()?;
        let expected = Self::expected_param_keys(&config);
        check_exact_keys(params, &expected, GCGNET_ID, "参数")?;

        let pe = match buffers {
            Some(buf) => {
                let expected_bufs = Self::expected_buffer_keys();
                check_exact_keys(buf, &expected_bufs, GCGNET_ID, "缓冲区")?;
                require_f32(
                    buf,
                    PE_BUFFER_KEY,
                    &[1, PE_MAX_LEN, config.d_model],
                    GCGNET_ID,
                )?
            }
            None => sinusoidal_pe(PE_MAX_LEN, config.d_model)
                .map_err(|e| tensor_err(GCGNET_ID, PE_BUFFER_KEY, e))?,
        };

        let d_model = config.d_model;
        let d_ff = config.d_ff;
        let latent = config.latent_dim();
        let var_num = config.enc_in;
        let endo_num = config.series_dim;
        let input_patch_num = config.input_patch_num();
        let total_patch_num = config.total_patch_num();
        let nodes_num = config.nodes_num();
        let triu_dim = config.triu_dim();

        let patch_embedding = PatchEmbeddingLayer {
            patch_len: config.patch_len,
            stride: config.patch_len,
            value_embedding: load_linear(
                params,
                "patch_embedding.value_embedding",
                d_model,
                config.patch_len,
                false,
            )?,
            pe,
        };

        let vae = load_vae(
            params,
            "vae",
            d_model * input_patch_num,
            config.pred_len,
            d_model,
            d_ff,
            latent,
        )?;

        let graph_learner = GraphLearnerLayer {
            n_heads: config.n_heads,
            proj_1: load_linear(
                params,
                "graph_discriminator.graph_learner.proj_1",
                d_model,
                d_model,
                true,
            )?,
            proj_2: load_linear(
                params,
                "graph_discriminator.graph_learner.proj_2",
                d_model,
                d_model,
                true,
            )?,
        };

        let graph_vae = GraphVaeLayer {
            max_num_nodes: nodes_num,
            vae: load_vae(
                params,
                "graph_discriminator.graph_vae.vae",
                nodes_num * nodes_num,
                triu_dim,
                d_model,
                d_ff,
                latent,
            )?,
            sym_indices: GraphVaeLayer::build_sym_indices(nodes_num)?,
        };

        let graph_discriminator = GraphDiscriminatorLayer {
            nodes_num,
            n_heads: config.n_heads,
            graph_learner,
            graph_vae,
        };

        let sparsifier = SparsifierLayer {
            patch_num: nodes_num,
            top_p: MOE_TOP_P,
            num_experts: MOE_NUM_EXPERTS,
            noisy_gating: true,
            gate_w: require_f32(
                params,
                "sparsifier.mask_moe.gate.weight",
                &[MOE_NUM_EXPERTS, nodes_num],
                GCGNET_ID,
            )?,
            noise_w: require_f32(
                params,
                "sparsifier.mask_moe.noise.weight",
                &[MOE_NUM_EXPERTS, nodes_num],
                GCGNET_ID,
            )?,
            default_masks: SparsifierLayer::build_default_masks(var_num, nodes_num),
        };

        let mut gcn_layers = Vec::with_capacity(config.e_layers);
        for i in 0..config.e_layers {
            gcn_layers.push(GcnLayer {
                n_heads: config.n_heads,
                proj: load_linear(
                    params,
                    &format!("gcn.layers.{i}.proj"),
                    d_model,
                    d_model,
                    true,
                )?,
            });
        }
        let gcn = GcnStackLayer { layers: gcn_layers };

        let ffn = UnusedFfnLayer {
            fc0: load_linear(params, "ffn.0", d_ff, d_model, true)?,
            fc3: load_linear(params, "ffn.3", d_model, d_ff, true)?,
        };

        let head = FlattenHeadLayer {
            linear: load_linear(params, "head.linear", endo_num, var_num, true)?,
            mlp0: load_linear(params, "head.mlp.0", d_ff, d_model * total_patch_num, true)?,
            mlp3: load_linear(params, "head.mlp.3", config.pred_len, d_ff, true)?,
        };

        Ok(Self {
            config,
            patch_embedding,
            vae,
            graph_discriminator,
            sparsifier,
            gcn,
            ffn,
            head,
        })
    }

    pub fn from_state(
        config: GcgNetConfig,
        params: &NamedTensors,
        buffers: Option<&NamedTensors>,
    ) -> Result<Self, GraphLfWorldError> {
        Self::from_named(config, params, buffers)
    }

    /// 将当前模型的可训练参数原子重绑定到新变量集合，保留正弦位置编码缓冲。
    pub fn rebind_vars(&mut self, params: &NamedTensors) -> Result<(), GraphLfWorldError> {
        let mut bufs = NamedTensors::new();
        bufs.insert(PE_BUFFER_KEY.to_owned(), self.patch_embedding.pe.clone());
        let rebuilt = Self::from_named(self.config.clone(), params, Some(&bufs))?;
        *self = rebuilt;
        Ok(())
    }

    pub fn encode_safetensors(&self) -> Result<Vec<u8>, GraphLfWorldError> {
        let bufs = self.f32_buffers()?;
        encode_multiscale_mamba_safetensors(&self.named_parameters(), &bufs)
            .map_err(GraphLfWorldError::from)
    }

    pub fn decode_from_safetensors(
        config: GcgNetConfig,
        bytes: &[u8],
    ) -> Result<Self, GraphLfWorldError> {
        let all = decode_multiscale_mamba_safetensors(bytes).map_err(GraphLfWorldError::from)?;
        let mut params = NamedTensors::new();
        let mut buffers = NamedTensors::new();
        for (k, v) in all {
            if k == PE_BUFFER_KEY {
                buffers.insert(k, v);
            } else {
                params.insert(k, v);
            }
        }
        Self::from_named(config, &params, Some(&buffers))
    }

    /// L1 行归一化（对齐 `F.normalize(adj, p=1, dim=-1, eps=1e-12)`）。
    pub fn l1_row_normalize(adj: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        let last = adj.rank().checked_sub(1).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "adj",
                GCGNET_ID,
                "邻接张量维度为空",
            )
        })?;
        let norm = adj
            .abs()
            .and_then(|t| t.sum_keepdim(last))
            .map_err(|e| tensor_err(GCGNET_ID, "l1_norm.sum", e))?;
        let eps = Tensor::full(1e-12_f32, norm.dims(), &Device::Cpu)
            .map_err(|e| tensor_err(GCGNET_ID, "l1_norm.eps", e))?;
        let denom = norm
            .maximum(&eps)
            .map_err(|e| tensor_err(GCGNET_ID, "l1_norm.clamp", e))?;
        adj.broadcast_div(&denom)
            .map_err(|e| tensor_err(GCGNET_ID, "l1_norm.div", e))
    }

    pub fn graph_learner_forward(&self, node_feat: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        check_finite_f32(node_feat, GCGNET_ID, "node_feat")?;
        let (_, _, dm) = node_feat
            .dims3()
            .map_err(|e| tensor_err(GCGNET_ID, "node_feat", e))?;
        if dm != self.config.d_model {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "node_feat",
                GCGNET_ID,
                "节点特征宽度与 d_model 不符",
            ));
        }
        self.graph_discriminator.graph_learner.forward(node_feat)
    }

    pub fn sparsifier_forward(
        &self,
        adj: &Tensor,
        is_training: bool,
        noise: Option<&mut NoiseReplay>,
    ) -> Result<(Tensor, Tensor), GraphLfWorldError> {
        check_finite_f32(adj, GCGNET_ID, "adj")?;
        let mut fallback = NoiseReplay::zeros();
        let replay = match noise {
            Some(r) => r,
            None => &mut fallback,
        };
        self.sparsifier
            .forward(adj, is_training, SPARSIFIER_ALPHA, replay)
    }

    pub fn gcn_forward(&self, adj: &Tensor, x: &Tensor) -> Result<Tensor, GraphLfWorldError> {
        check_finite_f32(adj, GCGNET_ID, "adj")?;
        check_finite_f32(x, GCGNET_ID, "node_in")?;
        let (ab, ah, an1, an2) = adj.dims4().map_err(|e| tensor_err(GCGNET_ID, "adj", e))?;
        let (xb, xn, xd) = x.dims3().map_err(|e| tensor_err(GCGNET_ID, "node_in", e))?;
        if ab != xb
            || ah != self.config.n_heads
            || an1 != an2
            || an1 != xn
            || xd != self.config.d_model
        {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "gcn",
                GCGNET_ID,
                "GCN 输入邻接矩阵与节点特征维度不匹配",
            ));
        }
        self.gcn.forward(adj, x)
    }

    /// 供推理包直接调用的默认推理接口（eval 模式，默认零噪声重参数化）。
    pub fn forward(
        &self,
        x_enc: &Tensor,
        x_dec: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor), GraphLfWorldError> {
        self.forward_with_noise(x_enc, x_dec, None, false, None)
    }

    /// 完整前向接口，对齐 `GCGNet.forward(x_enc, None, x_dec, x_mark_dec)`。
    pub fn forward_with_noise(
        &self,
        x_enc: &Tensor,
        x_dec: Option<&Tensor>,
        x_mark_dec: Option<&Tensor>,
        training: bool,
        noise: Option<&mut NoiseReplay>,
    ) -> Result<(Tensor, Tensor), GraphLfWorldError> {
        if self.config.task_name != "long_term_forecast"
            && self.config.task_name != "short_term_forecast"
        {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::UnsupportedTask,
                "task_name",
                GCGNET_ID,
                "GCGNet 仅支持 long_term_forecast 与 short_term_forecast 任务",
            ));
        }
        check_finite_f32(x_enc, GCGNET_ID, "x_enc")?;
        if let Some(exo) = x_dec {
            check_finite_f32(exo, GCGNET_ID, "x_dec")?;
        }
        if let Some(endo) = x_mark_dec {
            check_finite_f32(endo, GCGNET_ID, "x_mark_dec")?;
        }
        let mut default_noise = NoiseReplay::zeros();
        let replay = match noise {
            Some(r) => r,
            None => &mut default_noise,
        };
        let (pred, aux) = self.forecast_core(x_enc, x_dec, x_mark_dec, training, replay)?;
        let out_len = pred
            .dim(1)
            .map_err(|e| tensor_err(GCGNET_ID, "pred.len", e))?;
        let pred_tail = pred
            .narrow(1, out_len - self.config.pred_len, self.config.pred_len)
            .map_err(|e| tensor_err(GCGNET_ID, "pred.tail", e))?;
        Ok((pred_tail, aux))
    }

    fn forecast_core(
        &self,
        history: &Tensor,
        exog_future: Option<&Tensor>,
        endo_future: Option<&Tensor>,
        training: bool,
        noise: &mut NoiseReplay,
    ) -> Result<(Tensor, Tensor), GraphLfWorldError> {
        let (b, seq_in, channels) = history
            .dims3()
            .map_err(|e| tensor_err(GCGNET_ID, "x_enc", e))?;
        let input_len = self.config.input_len();
        let pred_len = self.config.pred_len;
        let var_num = self.config.enc_in;
        let endo_num = self.config.series_dim;
        let exog_num = self.config.exog_num();

        if seq_in < input_len || channels != var_num {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_enc",
                GCGNET_ID,
                "历史输入窗口形状与模型配置不符",
            ));
        }

        let mut exog_fut = match exog_future {
            Some(t) => {
                let (eb, el, ec) = t.dims3().map_err(|e| tensor_err(GCGNET_ID, "x_dec", e))?;
                if eb != b || el < pred_len || ec != exog_num {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::InvalidInput,
                        "x_dec",
                        GCGNET_ID,
                        "未来外生输入形状与模型配置不符",
                    ));
                }
                Some(
                    t.narrow(1, 0, pred_len)
                        .map_err(|e| tensor_err(GCGNET_ID, "x_dec.slice", e))?,
                )
            }
            None => None,
        };

        let mut endo_fut = match endo_future {
            Some(t) => {
                let (tb, tl, tc) = t
                    .dims3()
                    .map_err(|e| tensor_err(GCGNET_ID, "x_mark_dec", e))?;
                if tb != b || tl < pred_len || tc != endo_num {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::InvalidInput,
                        "x_mark_dec",
                        GCGNET_ID,
                        "未来内生目标形状与模型配置不符",
                    ));
                }
                Some(
                    t.narrow(1, 0, pred_len)
                        .map_err(|e| tensor_err(GCGNET_ID, "x_mark_dec.slice", e))?,
                )
            }
            None => None,
        };

        if training && endo_fut.is_some() && exog_fut.is_none() && exog_num > 0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_dec",
                GCGNET_ID,
                "训练期提供未来内生目标且含外生变量时缺少未来外生输入（通道数不匹配）",
            ));
        }

        let hist_tail = history
            .narrow(1, seq_in - input_len, input_len)
            .map_err(|e| tensor_err(GCGNET_ID, "history.tail", e))?;
        let mut endo_history = hist_tail
            .narrow(2, 0, endo_num)
            .map_err(|e| tensor_err(GCGNET_ID, "endo_history", e))?;
        let mut exog_history = if exog_num > 0 {
            Some(
                hist_tail
                    .narrow(2, endo_num, exog_num)
                    .map_err(|e| tensor_err(GCGNET_ID, "exog_history", e))?,
            )
        } else {
            None
        };

        let mut endo_stats: Option<(Tensor, Tensor)> = None;
        if self.config.use_norm {
            let endo_means = endo_history
                .mean_keepdim(1)
                .map_err(|e| tensor_err(GCGNET_ID, "norm.endo_mean", e))?
                .detach();
            let endo_stdev = var_along_dim(&endo_history, 1, false)
                .and_then(|v| v.affine(1.0, 1e-5)?.sqrt())
                .map_err(|e| tensor_err(GCGNET_ID, "norm.endo_std", e))?
                .detach();
            endo_history = endo_history
                .broadcast_sub(&endo_means)
                .and_then(|t| t.broadcast_div(&endo_stdev))
                .map_err(|e| tensor_err(GCGNET_ID, "norm.endo_hist", e))?;
            if training && let Some(ef) = endo_fut.take() {
                endo_fut = Some(
                    ef.broadcast_sub(&endo_means)
                        .and_then(|t| t.broadcast_div(&endo_stdev))
                        .map_err(|e| tensor_err(GCGNET_ID, "norm.endo_fut", e))?,
                );
            }
            if let Some(ex_h) = exog_history.take() {
                let exog_all = match (&exog_fut, self.config.use_future_exog) {
                    (Some(ex_f), true) => Tensor::cat(&[&ex_h, ex_f], 1)
                        .map_err(|e| tensor_err(GCGNET_ID, "norm.exog_cat", e))?,
                    _ => ex_h.clone(),
                };
                let exog_means = exog_all
                    .mean_keepdim(1)
                    .map_err(|e| tensor_err(GCGNET_ID, "norm.exog_mean", e))?
                    .detach();
                let exog_stdev = var_along_dim(&exog_all, 1, false)
                    .and_then(|v| v.affine(1.0, 1e-5)?.sqrt())
                    .map_err(|e| tensor_err(GCGNET_ID, "norm.exog_std", e))?
                    .detach();
                exog_history = Some(
                    ex_h.broadcast_sub(&exog_means)
                        .and_then(|t| t.broadcast_div(&exog_stdev))
                        .map_err(|e| tensor_err(GCGNET_ID, "norm.exog_hist", e))?,
                );
                if let Some(ex_f) = exog_fut.take() {
                    exog_fut = Some(
                        ex_f.broadcast_sub(&exog_means)
                            .and_then(|t| t.broadcast_div(&exog_stdev))
                            .map_err(|e| tensor_err(GCGNET_ID, "norm.exog_fut", e))?,
                    );
                }
            }
            endo_stats = Some((endo_means, endo_stdev));
        }

        let history_cat = match &exog_history {
            Some(ex_h) => Tensor::cat(&[&endo_history, ex_h], 2)
                .map_err(|e| tensor_err(GCGNET_ID, "history_cat", e))?,
            None => endo_history,
        };
        let history_t = history_cat
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(GCGNET_ID, "history_t", e))?;

        let input_patch_num = self.config.input_patch_num();
        let total_patch_num = self.config.total_patch_num();
        let nodes_num = self.config.nodes_num();
        let d_model = self.config.d_model;

        let patch_history = self
            .patch_embedding
            .forward(&history_t)?
            .reshape((b, var_num, input_patch_num * d_model))
            .map_err(|e| tensor_err(GCGNET_ID, "patch_history.reshape", e))?;

        let (predict_future, mu, logvar) = self.vae.forward(&patch_history, noise, "vae.noise")?;
        let kl_loss = kl_divergence_loss(&mu, &logvar, "kl_loss")?;

        let predict_full = match (&exog_fut, self.config.use_future_exog) {
            (Some(ex_f), true) => {
                let predict_endo_future = predict_future
                    .narrow(1, 0, endo_num)
                    .and_then(|t| t.permute((0, 2, 1)))
                    .and_then(|t| t.contiguous())
                    .map_err(|e| tensor_err(GCGNET_ID, "predict_endo_future", e))?;
                let mix_future = Tensor::cat(&[&predict_endo_future, ex_f], 2)
                    .and_then(|t| t.permute((0, 2, 1)))
                    .and_then(|t| t.contiguous())
                    .map_err(|e| tensor_err(GCGNET_ID, "mix_future", e))?;
                Tensor::cat(&[&history_t, &mix_future], 2)
                    .map_err(|e| tensor_err(GCGNET_ID, "predict_full.mix", e))?
            }
            _ => Tensor::cat(&[&history_t, &predict_future], 2)
                .map_err(|e| tensor_err(GCGNET_ID, "predict_full.vae", e))?,
        };

        let patch_pred_full = self
            .patch_embedding
            .forward(&predict_full)?
            .reshape((b, nodes_num, d_model))
            .map_err(|e| tensor_err(GCGNET_ID, "patch_pred_full.reshape", e))?;

        let (predict_adj, gd_mu, gd_logvar) = self.graph_discriminator.forward(
            &patch_pred_full,
            noise,
            "graph_discriminator.pred_noise",
        )?;
        let graph_kl_loss = kl_divergence_loss(&gd_mu, &gd_logvar, "graph_kl_loss")?;

        let graph_loss = if training && let Some(ef) = &endo_fut {
            let target_future_cat = match &exog_fut {
                Some(ex_f) => Tensor::cat(&[ef, ex_f], 2)
                    .and_then(|t| t.permute((0, 2, 1)))
                    .and_then(|t| t.contiguous())
                    .map_err(|e| tensor_err(GCGNET_ID, "target_future_cat", e))?,
                None => ef
                    .permute((0, 2, 1))
                    .and_then(|t| t.contiguous())
                    .map_err(|e| tensor_err(GCGNET_ID, "target_future_endo", e))?,
            };
            let target_full = Tensor::cat(&[&history_t, &target_future_cat], 2)
                .map_err(|e| tensor_err(GCGNET_ID, "target_full", e))?;
            let patch_target_full = self
                .patch_embedding
                .forward(&target_full)?
                .reshape((b, nodes_num, d_model))
                .map_err(|e| tensor_err(GCGNET_ID, "patch_target_full.reshape", e))?;
            let (target_adj, _, _) = self.graph_discriminator.forward(
                &patch_target_full,
                noise,
                "graph_discriminator.target_noise",
            )?;
            Some(
                predict_adj
                    .sub(&target_adj.detach())
                    .and_then(|d| d.abs())
                    .and_then(|a| a.mean_all())
                    .map_err(|e| tensor_err(GCGNET_ID, "graph_loss", e))?,
            )
        } else {
            None
        };

        let (sparse_adj, moe_loss) =
            self.sparsifier
                .forward(&predict_adj, training, SPARSIFIER_ALPHA, noise)?;
        let patch_full_enc = self
            .gcn
            .forward(&sparse_adj, &patch_pred_full)?
            .reshape((b, var_num, total_patch_num, d_model))
            .map_err(|e| tensor_err(GCGNET_ID, "gcn.reshape", e))?;

        let mut endo_dec = self
            .head
            .forward(&patch_full_enc)?
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(GCGNET_ID, "head.out", e))?;

        if let Some((endo_means, endo_stdev)) = endo_stats {
            endo_dec = endo_dec
                .broadcast_mul(&endo_stdev)
                .and_then(|t| t.broadcast_add(&endo_means))
                .map_err(|e| tensor_err(GCGNET_ID, "denorm", e))?;
        }

        let mut aux_loss = moe_loss
            .add(&kl_loss)
            .and_then(|s| s.add(&graph_kl_loss))
            .map_err(|e| tensor_err(GCGNET_ID, "aux_loss", e))?;
        if let Some(gl) = graph_loss {
            aux_loss = gl
                .add(&aux_loss)
                .map_err(|e| tensor_err(GCGNET_ID, "aux_loss.graph", e))?;
        }
        Ok((endo_dec, aux_loss))
    }
}

impl GraphLfWorldModel for GcgNet {
    fn id(&self) -> &'static str {
        GCGNET_ID
    }

    fn task(&self) -> &str {
        &self.config.task_name
    }

    fn input_channels(&self) -> usize {
        self.config.enc_in
    }

    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        insert_linear(
            "patch_embedding.value_embedding",
            &self.patch_embedding.value_embedding,
            &mut out,
        );
        insert_vae("vae", &self.vae, &mut out);
        insert_linear(
            "graph_discriminator.graph_learner.proj_1",
            &self.graph_discriminator.graph_learner.proj_1,
            &mut out,
        );
        insert_linear(
            "graph_discriminator.graph_learner.proj_2",
            &self.graph_discriminator.graph_learner.proj_2,
            &mut out,
        );
        insert_vae(
            "graph_discriminator.graph_vae.vae",
            &self.graph_discriminator.graph_vae.vae,
            &mut out,
        );
        out.insert(
            "sparsifier.mask_moe.gate.weight".to_owned(),
            self.sparsifier.gate_w.clone(),
        );
        out.insert(
            "sparsifier.mask_moe.noise.weight".to_owned(),
            self.sparsifier.noise_w.clone(),
        );
        for (i, layer) in self.gcn.layers.iter().enumerate() {
            insert_linear(&format!("gcn.layers.{i}.proj"), &layer.proj, &mut out);
        }
        insert_linear("ffn.0", &self.ffn.fc0, &mut out);
        insert_linear("ffn.3", &self.ffn.fc3, &mut out);
        insert_linear("head.linear", &self.head.linear, &mut out);
        insert_linear("head.mlp.0", &self.head.mlp0, &mut out);
        insert_linear("head.mlp.3", &self.head.mlp3, &mut out);
        out
    }

    fn f32_buffers(&self) -> Result<NamedTensors, GraphLfWorldError> {
        let mut out = NamedTensors::new();
        out.insert(PE_BUFFER_KEY.to_owned(), self.patch_embedding.pe.clone());
        Ok(out)
    }

    fn config_json(&self) -> Result<Value, GraphLfWorldError> {
        serde_json::to_value(&self.config).map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "config",
                GCGNET_ID,
                "GCGNet 配置序列化失败",
            )
        })
    }
}
