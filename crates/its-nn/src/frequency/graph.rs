//! 图构建器（`GraphConstructor`）、扩散混合传播（`MixProp`）、膨胀 Inception 与 `GPModule`。

use candle_core::{DType, Device, Result, Tensor};

use super::{conv2d_1xk_f32, linear_nd_f32, sigmoid_f32};

#[derive(Clone, Debug)]
pub struct GraphConstructor {
    pub embedding1: Tensor,
    pub embedding2: Tensor,
    pub linear1_w: Tensor,
    pub linear1_b: Tensor,
    pub linear2_w: Tensor,
    pub linear2_b: Tensor,
    pub k: usize,
    pub alpha: f64,
}

impl GraphConstructor {
    pub fn forward(&self, idx: &[usize]) -> Result<Tensor> {
        let n = idx.len();
        let idx_u32: Vec<u32> = idx.iter().map(|&i| i as u32).collect();
        let idx_t = Tensor::from_vec(idx_u32, n, self.embedding1.device())?;
        let e1 = self.embedding1.index_select(&idx_t, 0)?;
        let e2 = self.embedding2.index_select(&idx_t, 0)?;
        let v1 = linear_nd_f32(&e1, &self.linear1_w, Some(&self.linear1_b))?
            .affine(self.alpha, 0.0)?
            .tanh()?;
        let v2 = linear_nd_f32(&e2, &self.linear2_w, Some(&self.linear2_b))?
            .affine(self.alpha, 0.0)?
            .tanh()?;
        let a = v1
            .matmul(&v2.t()?.contiguous()?)?
            .sub(&v2.matmul(&v1.t()?.contiguous()?)?)?;
        let adj = a.affine(self.alpha, 0.0)?.tanh()?.relu()?;
        let vals = adj.detach().to_vec2::<f32>()?;
        let mut mask = vec![0.0_f32; n * n];
        let k = self.k.min(n);
        for (r, row) in vals.iter().enumerate() {
            let mut order: Vec<(f32, usize)> = row
                .iter()
                .copied()
                .enumerate()
                .map(|(c, v)| (v, c))
                .collect();
            order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, c) in order.iter().take(k) {
                mask[r * n + c] = 1.0;
            }
        }
        let mask_t = Tensor::from_vec(mask, (n, n), adj.device())?;
        adj.mul(&mask_t)
    }
}

#[derive(Clone, Debug)]
pub struct MixProp {
    pub gdep: usize,
    pub alpha: f64,
    pub weight: Tensor,
    pub bias: Tensor,
}

impl MixProp {
    /// 支持 2D `[N, N]` 与 3D `[B, N, N]` 邻接矩阵；传播 `einsum("bcnl,vn->bcvl", H, A_norm)`。
    pub fn forward(&self, x: &Tensor, adj: &Tensor) -> Result<Tensor> {
        let (batch, c_in, nodes, length) = x.dims4()?;
        let a_norm = match adj.rank() {
            2 => {
                let (r, c) = adj.dims2()?;
                if r != nodes || c != nodes {
                    candle_core::bail!("MixProp 2D 邻接矩阵形状不符：{:?}", adj.dims());
                }
                let eye = Tensor::eye(nodes, DType::F32, adj.device())?;
                let a = adj.add(&eye)?;
                let d = a.sum_keepdim(1)?;
                a.broadcast_div(&d)?
            }
            3 => {
                let (ab, r, c) = adj.dims3()?;
                if ab != batch || r != nodes || c != nodes {
                    candle_core::bail!("MixProp 3D 邻接矩阵形状不符：{:?}", adj.dims());
                }
                let eye = Tensor::eye(nodes, DType::F32, adj.device())?
                    .unsqueeze(0)?
                    .broadcast_as((batch, nodes, nodes))?;
                let a = adj.add(&eye)?;
                let d = a.sum_keepdim(2)?;
                a.broadcast_div(&d)?
            }
            other => candle_core::bail!("MixProp 仅支持 2D/3D 邻接矩阵，实际 {other}D"),
        };

        let mut h = x.clone();
        let mut concat_parts = vec![x.clone()];
        let one_minus_alpha = 1.0 - self.alpha;
        for _ in 0..self.gdep {
            let prop = if a_norm.rank() == 2 {
                let h_flat = h
                    .permute((2, 0, 1, 3))?
                    .contiguous()?
                    .reshape((nodes, batch * c_in * length))?;
                a_norm
                    .matmul(&h_flat)?
                    .reshape((nodes, batch, c_in, length))?
                    .permute((1, 2, 0, 3))?
                    .contiguous()?
            } else {
                let h_flat = h.permute((0, 2, 1, 3))?.contiguous()?.reshape((
                    batch,
                    nodes,
                    c_in * length,
                ))?;
                a_norm
                    .matmul(&h_flat)?
                    .reshape((batch, nodes, c_in, length))?
                    .permute((0, 2, 1, 3))?
                    .contiguous()?
            };
            h = x
                .affine(self.alpha, 0.0)?
                .add(&prop.affine(one_minus_alpha, 0.0)?)?;
            concat_parts.push(h.clone());
        }
        let refs: Vec<&Tensor> = concat_parts.iter().collect();
        let h_all = Tensor::cat(&refs, 1)?;
        conv2d_1xk_f32(&h_all, &self.weight, Some(&self.bias), 1)
    }
}

#[derive(Clone, Debug)]
pub struct Conv2dParams {
    pub weight: Tensor,
    pub bias: Tensor,
}

#[derive(Clone, Debug)]
pub struct DilatedInception {
    pub convs: Vec<Conv2dParams>,
    pub dilation: usize,
}

impl DilatedInception {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut outs = Vec::with_capacity(self.convs.len());
        for c in &self.convs {
            outs.push(conv2d_1xk_f32(x, &c.weight, Some(&c.bias), self.dilation)?);
        }
        let min_len = outs
            .last()
            .ok_or_else(|| candle_core::Error::Msg("DilatedInception 卷积列表为空".into()))?
            .dim(3)?;
        let mut cropped = Vec::with_capacity(outs.len());
        for t in outs {
            let l = t.dim(3)?;
            cropped.push(if l == min_len {
                t
            } else {
                t.narrow(3, l - min_len, min_len)?.contiguous()?
            });
        }
        let refs: Vec<&Tensor> = cropped.iter().collect();
        Tensor::cat(&refs, 1)
    }
}

#[derive(Clone, Debug)]
pub struct GpLayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub eps: f64,
}

impl GpLayerNorm {
    pub fn forward(&self, x: &Tensor, idx: &[usize]) -> Result<Tensor> {
        let (batch, c, n, l) = x.dims4()?;
        let elem = (c * n * l) as f64;
        let flat = x.contiguous()?.reshape((batch, c * n * l))?;
        let mean = flat.mean_keepdim(1)?;
        let diff = flat.broadcast_sub(&mean)?;
        let var = diff.sqr()?.sum_keepdim(1)?.affine(1.0 / elem, 0.0)?;
        let denom = var.affine(1.0, self.eps)?.sqrt()?;
        let normed = diff.broadcast_div(&denom)?.reshape((batch, c, n, l))?;
        let idx_u32: Vec<u32> = idx.iter().map(|&i| i as u32).collect();
        let idx_t = Tensor::from_vec(idx_u32, idx.len(), x.device())?;
        let w = self.weight.index_select(&idx_t, 1)?.unsqueeze(0)?;
        let b = self.bias.index_select(&idx_t, 1)?.unsqueeze(0)?;
        normed.broadcast_mul(&w)?.broadcast_add(&b)
    }
}

#[derive(Clone, Debug)]
pub struct GpModuleLayer {
    pub filter_conv: DilatedInception,
    pub gate_conv: DilatedInception,
    /// 保留与上游 `state_dict` 对齐的未用参数（`gcn_true=true` 时不参与前向）。
    pub residual_conv: Conv2dParams,
    pub skip_conv: Conv2dParams,
    pub mixprop_conv1: MixProp,
    pub mixprop_conv2: MixProp,
    pub norm: GpLayerNorm,
}

impl GpModuleLayer {
    pub fn forward(
        &self,
        x: &Tensor,
        x_skip: &Tensor,
        adj: &Tensor,
        idx: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let x_res = x;
        let filt = self.filter_conv.forward(x)?.tanh()?;
        let gate = sigmoid_f32(&self.gate_conv.forward(x)?)?;
        let h = filt.mul(&gate)?;
        let next_skip = conv2d_1xk_f32(&h, &self.skip_conv.weight, Some(&self.skip_conv.bias), 1)?
            .add(x_skip)?;
        let adj_t = if adj.rank() == 3 {
            adj.transpose(1, 2)?.contiguous()?
        } else {
            adj.t()?.contiguous()?
        };
        let mixed = self
            .mixprop_conv1
            .forward(&h, adj)?
            .add(&self.mixprop_conv2.forward(&h, &adj_t)?)?;
        let out_l = mixed.dim(3)?;
        let res_l = x_res.dim(3)?;
        let res_crop = if res_l == out_l {
            x_res.clone()
        } else {
            x_res.narrow(3, res_l - out_l, out_l)?.contiguous()?
        };
        let out = self.norm.forward(&mixed.add(&res_crop)?, idx)?;
        Ok((out, next_skip))
    }
}

#[derive(Clone, Debug)]
pub struct GpModuleConfig {
    pub num_nodes: usize,
    pub seq_length: usize,
    pub out_dim: usize,
    pub layers: usize,
    pub kernel_set: Vec<usize>,
    pub kernel_size: usize,
    pub dilation_exponential: usize,
    pub conv_channels: usize,
    pub residual_channels: usize,
    pub skip_channels: usize,
    pub end_channels: usize,
    pub in_dim: usize,
    pub gcn_depth: usize,
    pub propalpha: f64,
    pub build_adj: bool,
}

impl GpModuleConfig {
    pub fn receptive_field(&self) -> usize {
        if self.dilation_exponential > 1 {
            let num =
                (self.kernel_size - 1) * (self.dilation_exponential.pow(self.layers as u32) - 1);
            1 + num / (self.dilation_exponential - 1)
        } else {
            self.layers * (self.kernel_size - 1) + 1
        }
    }
}

#[derive(Clone, Debug)]
pub struct GpModule {
    pub config: GpModuleConfig,
    pub receptive_field: usize,
    pub gp_layers: Vec<GpModuleLayer>,
    pub start_conv: Conv2dParams,
    pub skip_conv_0: Conv2dParams,
    pub skip_conv_e: Conv2dParams,
    pub end_conv_1: Conv2dParams,
    pub end_conv_2: Option<Conv2dParams>,
}

impl GpModule {
    pub fn new_zeros(config: GpModuleConfig) -> Result<Self> {
        let dev = Device::Cpu;
        let rf = config.receptive_field();
        let mut gp_layers = Vec::with_capacity(config.layers);
        let mut dilation = 1usize;
        let c_per_k = config.conv_channels / config.kernel_set.len();
        for j in 1..=config.layers {
            let rf_j = if config.dilation_exponential > 1 {
                1 + (config.kernel_size - 1) * (config.dilation_exponential.pow(j as u32) - 1)
                    / (config.dilation_exponential - 1)
            } else {
                1 + j * (config.kernel_size - 1)
            };
            let span = if config.seq_length > rf {
                config.seq_length - rf_j + 1
            } else {
                rf - rf_j + 1
            };
            let make_inc = |d| -> Result<DilatedInception> {
                let mut convs = Vec::with_capacity(config.kernel_set.len());
                for &k in &config.kernel_set {
                    convs.push(Conv2dParams {
                        weight: Tensor::zeros(
                            (c_per_k, config.residual_channels, 1, k),
                            DType::F32,
                            &dev,
                        )?,
                        bias: Tensor::zeros(c_per_k, DType::F32, &dev)?,
                    });
                }
                Ok(DilatedInception { convs, dilation: d })
            };
            gp_layers.push(GpModuleLayer {
                filter_conv: make_inc(dilation)?,
                gate_conv: make_inc(dilation)?,
                residual_conv: Conv2dParams {
                    weight: Tensor::zeros(
                        (config.residual_channels, config.conv_channels, 1, 1),
                        DType::F32,
                        &dev,
                    )?,
                    bias: Tensor::zeros(config.residual_channels, DType::F32, &dev)?,
                },
                skip_conv: Conv2dParams {
                    weight: Tensor::zeros(
                        (config.skip_channels, config.conv_channels, 1, span),
                        DType::F32,
                        &dev,
                    )?,
                    bias: Tensor::zeros(config.skip_channels, DType::F32, &dev)?,
                },
                mixprop_conv1: MixProp {
                    gdep: config.gcn_depth,
                    alpha: config.propalpha,
                    weight: Tensor::zeros(
                        (
                            config.residual_channels,
                            (config.gcn_depth + 1) * config.conv_channels,
                            1,
                            1,
                        ),
                        DType::F32,
                        &dev,
                    )?,
                    bias: Tensor::zeros(config.residual_channels, DType::F32, &dev)?,
                },
                mixprop_conv2: MixProp {
                    gdep: config.gcn_depth,
                    alpha: config.propalpha,
                    weight: Tensor::zeros(
                        (
                            config.residual_channels,
                            (config.gcn_depth + 1) * config.conv_channels,
                            1,
                            1,
                        ),
                        DType::F32,
                        &dev,
                    )?,
                    bias: Tensor::zeros(config.residual_channels, DType::F32, &dev)?,
                },
                norm: GpLayerNorm {
                    weight: Tensor::ones(
                        (config.residual_channels, config.num_nodes, span),
                        DType::F32,
                        &dev,
                    )?,
                    bias: Tensor::zeros(
                        (config.residual_channels, config.num_nodes, span),
                        DType::F32,
                        &dev,
                    )?,
                    eps: 1e-5,
                },
            });
            dilation *= config.dilation_exponential;
        }
        let (skip0_k, skipe_k) = if config.seq_length > rf {
            (config.seq_length, config.seq_length - rf + 1)
        } else {
            (rf, 1)
        };
        let end_conv_2 = if config.out_dim > 0 {
            Some(Conv2dParams {
                weight: Tensor::zeros(
                    (config.out_dim, config.end_channels, 1, 1),
                    DType::F32,
                    &dev,
                )?,
                bias: Tensor::zeros(config.out_dim, DType::F32, &dev)?,
            })
        } else {
            None
        };
        Ok(Self {
            start_conv: Conv2dParams {
                weight: Tensor::zeros(
                    (config.residual_channels, config.in_dim, 1, 1),
                    DType::F32,
                    &dev,
                )?,
                bias: Tensor::zeros(config.residual_channels, DType::F32, &dev)?,
            },
            skip_conv_0: Conv2dParams {
                weight: Tensor::zeros(
                    (config.skip_channels, config.in_dim, 1, skip0_k),
                    DType::F32,
                    &dev,
                )?,
                bias: Tensor::zeros(config.skip_channels, DType::F32, &dev)?,
            },
            skip_conv_e: Conv2dParams {
                weight: Tensor::zeros(
                    (config.skip_channels, config.residual_channels, 1, skipe_k),
                    DType::F32,
                    &dev,
                )?,
                bias: Tensor::zeros(config.skip_channels, DType::F32, &dev)?,
            },
            end_conv_1: Conv2dParams {
                weight: Tensor::zeros(
                    (config.end_channels, config.skip_channels, 1, 1),
                    DType::F32,
                    &dev,
                )?,
                bias: Tensor::zeros(config.end_channels, DType::F32, &dev)?,
            },
            end_conv_2,
            gp_layers,
            receptive_field: rf,
            config,
        })
    }

    pub fn forward(
        &self,
        context: &Tensor,
        ext_adj: Option<&Tensor>,
        ext_idx: Option<&[usize]>,
        graph_constructor: &GraphConstructor,
        count_adj_build: bool,
    ) -> Result<Tensor> {
        let _ = count_adj_build;
        let x_in_raw = context.permute((0, 3, 2, 1))?.contiguous()?;
        let (batch, _, nodes, seq_len) = x_in_raw.dims4()?;
        if seq_len != self.config.seq_length {
            candle_core::bail!(
                "GPModule 输入长度不符：期望 {}，实际 {seq_len}",
                self.config.seq_length
            );
        }
        if self.config.out_dim == 0 {
            return Tensor::zeros((batch, 0, nodes, 1), DType::F32, context.device());
        }
        let x_in = if self.config.seq_length < self.receptive_field {
            let pad_left = self.receptive_field - self.config.seq_length;
            let pad = Tensor::zeros(
                (batch, self.config.in_dim, nodes, pad_left),
                DType::F32,
                context.device(),
            )?;
            Tensor::cat(&[&pad, &x_in_raw], 3)?
        } else {
            x_in_raw
        };
        let default_idx: Vec<usize> = (0..self.config.num_nodes).collect();
        let idx = ext_idx.unwrap_or(&default_idx);
        let owned_adj;
        let adj = if self.config.build_adj {
            owned_adj = graph_constructor.forward(idx)?;
            &owned_adj
        } else {
            ext_adj.ok_or_else(|| {
                candle_core::Error::Msg("build_adj=false 时需要传入外部邻接矩阵".into())
            })?
        };
        let mut x = conv2d_1xk_f32(
            &x_in,
            &self.start_conv.weight,
            Some(&self.start_conv.bias),
            1,
        )?;
        let mut x_skip = conv2d_1xk_f32(
            &x_in,
            &self.skip_conv_0.weight,
            Some(&self.skip_conv_0.bias),
            1,
        )?;
        for layer in &self.gp_layers {
            let (nx, nskip) = layer.forward(&x, &x_skip, adj, idx)?;
            x = nx;
            x_skip = nskip;
        }
        let x_skip = conv2d_1xk_f32(
            &x,
            &self.skip_conv_e.weight,
            Some(&self.skip_conv_e.bias),
            1,
        )?
        .add(&x_skip)?;
        let h = conv2d_1xk_f32(
            &x_skip.relu()?,
            &self.end_conv_1.weight,
            Some(&self.end_conv_1.bias),
            1,
        )?
        .relu()?;
        let end2 = match &self.end_conv_2 {
            Some(c) => c,
            None => return Tensor::zeros((batch, 0, nodes, 1), DType::F32, context.device()),
        };
        conv2d_1xk_f32(&h, &end2.weight, Some(&end2.bias), 1)
    }
}
