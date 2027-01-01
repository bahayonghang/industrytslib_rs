//! `time_series:forecasting:iTransformer_Mamba_MOE`（倒置 Mamba 嵌入 + FullAttention 编码器 + 复用 `#23` `st_moe`）。

use std::collections::BTreeSet;

use candle_core::{DType, Tensor};
use its_nn::mamba::{
    FullAttentionEncoder, FullAttentionEncoderLayer, MambaBlock, MambaBlockConfig,
    layers::EncoderActivation,
};
use its_nn::st_moe::{Expert, Geglu, Moe, RmsNorm, SparseMoEBlock, TopNGating};
use its_nn::tensor_ops::{linear_nd_f32, var_along_dim};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    ITRANSFORMER_MAMBA_MOE_ID, InitSpec, MambaError, MambaErrorKind, MambaModel, NamedTensors,
    add_mamba_block_keys, auto_dt_rank, check_exact_keys, init_mamba_block_params,
    insert_layernorm_params, insert_mamba_block_params, load_layernorm, load_mamba_block,
    require_f32, tensor_err,
};

const NUM_EXPERTS: usize = 16;
const GATING_TOP_N: usize = 2;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ITransformerMambaMoeConfig {
    pub seq_len: usize,
    pub pred_len: usize,
    pub in_channels: usize,
    pub c_out: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub e_layers: usize,
    pub d_ff: usize,
    pub factor: usize,
    pub dropout: f64,
    pub activation: String,
    pub embed: String,
    pub freq: String,
    pub output_attention: bool,
    pub use_norm: bool,
    pub class_strategy: String,
}

impl ITransformerMambaMoeConfig {
    pub fn dim_var(&self) -> usize {
        self.in_channels.abs_diff(self.c_out)
    }

    pub fn validate(&self) -> Result<(), MambaError> {
        if self.seq_len == 0
            || self.pred_len == 0
            || self.in_channels == 0
            || self.c_out == 0
            || self.d_model == 0
            || self.n_heads == 0
            || self.d_model % self.n_heads != 0
            || self.e_layers == 0
            || self.d_ff == 0
        {
            return Err(MambaError::new(
                MambaErrorKind::InvalidConfig,
                "config",
                ITRANSFORMER_MAMBA_MOE_ID,
                "iTransformer_Mamba_MOE 维度配置非法",
            ));
        }
        if !matches!(self.activation.as_str(), "relu" | "gelu") {
            return Err(MambaError::new(
                MambaErrorKind::InvalidConfig,
                "activation",
                ITRANSFORMER_MAMBA_MOE_ID,
                "不支持的激活函数",
            ));
        }
        if !self.dropout.is_finite() || self.dropout != 0.0 {
            return Err(MambaError::new(
                MambaErrorKind::InvalidConfig,
                "dropout",
                ITRANSFORMER_MAMBA_MOE_ID,
                "当前 CPU 参考仅支持 dropout=0.0",
            ));
        }
        Ok(())
    }

    pub fn embed_mamba_config(&self) -> MambaBlockConfig {
        MambaBlockConfig {
            d_model: self.seq_len,
            d_state: 64,
            d_conv: 4,
            expand: 2,
            dt_rank: auto_dt_rank(self.seq_len),
            conv_bias: true,
            bias: false,
        }
    }
}

fn expert_hidden(dim: usize) -> usize {
    (dim * 4 * 2) / 3
}

fn add_expert_keys(prefix: &str, has_prenorm: bool, out: &mut BTreeSet<String>) {
    let (l1, g, l2) = if has_prenorm {
        out.insert(format!("{prefix}.net.0.gamma"));
        (1, 2, 3)
    } else {
        (0, 1, 2)
    };
    out.insert(format!("{prefix}.net.{l1}.weight"));
    out.insert(format!("{prefix}.net.{l1}.bias"));
    out.insert(format!("{prefix}.net.{g}.mult_bias"));
    out.insert(format!("{prefix}.net.{l2}.weight"));
    out.insert(format!("{prefix}.net.{l2}.bias"));
}

fn init_expert(
    spec: &InitSpec,
    seed: u64,
    prefix: &str,
    dim: usize,
    has_prenorm: bool,
    out: &mut NamedTensors,
) -> Result<(), MambaError> {
    let hidden = expert_hidden(dim);
    let (l1, g, l2) = if has_prenorm {
        let gk = format!("{prefix}.net.0.gamma");
        out.insert(
            gk.clone(),
            spec.gen_tensor(seed, &gk, &[dim], ITRANSFORMER_MAMBA_MOE_ID)?,
        );
        (1, 2, 3)
    } else {
        (0, 1, 2)
    };
    for (k, shape) in [
        (format!("{prefix}.net.{l1}.weight"), vec![hidden * 2, dim]),
        (format!("{prefix}.net.{l1}.bias"), vec![hidden * 2]),
        (format!("{prefix}.net.{g}.mult_bias"), vec![hidden]),
        (format!("{prefix}.net.{l2}.weight"), vec![dim, hidden]),
        (format!("{prefix}.net.{l2}.bias"), vec![dim]),
    ] {
        out.insert(
            k.clone(),
            spec.gen_tensor(seed, &k, &shape, ITRANSFORMER_MAMBA_MOE_ID)?,
        );
    }
    Ok(())
}

fn load_expert(
    prefix: &str,
    dim: usize,
    has_prenorm: bool,
    params: &NamedTensors,
) -> Result<Expert, MambaError> {
    let hidden = expert_hidden(dim);
    let (prenorm, l1, g, l2) = if has_prenorm {
        (
            Some(RmsNorm {
                dim,
                gamma: require_f32(
                    params,
                    &format!("{prefix}.net.0.gamma"),
                    &[dim],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
            }),
            1,
            2,
            3,
        )
    } else {
        (None, 0, 1, 2)
    };
    Ok(Expert {
        prenorm,
        w1: require_f32(
            params,
            &format!("{prefix}.net.{l1}.weight"),
            &[hidden * 2, dim],
            ITRANSFORMER_MAMBA_MOE_ID,
        )?,
        b1: require_f32(
            params,
            &format!("{prefix}.net.{l1}.bias"),
            &[hidden * 2],
            ITRANSFORMER_MAMBA_MOE_ID,
        )?,
        geglu: Geglu {
            mult_bias: require_f32(
                params,
                &format!("{prefix}.net.{g}.mult_bias"),
                &[hidden],
                ITRANSFORMER_MAMBA_MOE_ID,
            )?,
        },
        w2: require_f32(
            params,
            &format!("{prefix}.net.{l2}.weight"),
            &[dim, hidden],
            ITRANSFORMER_MAMBA_MOE_ID,
        )?,
        b2: require_f32(
            params,
            &format!("{prefix}.net.{l2}.bias"),
            &[dim],
            ITRANSFORMER_MAMBA_MOE_ID,
        )?,
    })
}

fn insert_expert(prefix: &str, expert: &Expert, out: &mut NamedTensors) {
    let (l1, g, l2) = if let Some(pn) = &expert.prenorm {
        out.insert(format!("{prefix}.net.0.gamma"), pn.gamma.clone());
        (1, 2, 3)
    } else {
        (0, 1, 2)
    };
    out.insert(format!("{prefix}.net.{l1}.weight"), expert.w1.clone());
    out.insert(format!("{prefix}.net.{l1}.bias"), expert.b1.clone());
    out.insert(
        format!("{prefix}.net.{g}.mult_bias"),
        expert.geglu.mult_bias.clone(),
    );
    out.insert(format!("{prefix}.net.{l2}.weight"), expert.w2.clone());
    out.insert(format!("{prefix}.net.{l2}.bias"), expert.b2.clone());
}

/// 核验并剔除上游 `st_moe` 共享内存别名 `moe_block.moe.*`（若存在须与 `moe.*` 逐位一致）。
pub fn canonicalize_moe_aliases(params: &NamedTensors) -> Result<NamedTensors, MambaError> {
    let mut out = NamedTensors::new();
    for (k, v) in params {
        if let Some(rest) = k.strip_prefix("moe_block.moe.") {
            let canon = format!("moe.{rest}");
            let orig = params.get(&canon).ok_or_else(|| {
                MambaError::new(
                    MambaErrorKind::IncompatibleCheckpoint,
                    k,
                    ITRANSFORMER_MAMBA_MOE_ID,
                    format!("存在孤立别名键 {k} 而缺少规范键 {canon}"),
                )
            })?;
            let a = orig
                .detach()
                .contiguous()
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, &canon, e))?;
            let b = v
                .detach()
                .contiguous()
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, k, e))?;
            if orig.dims() != v.dims()
                || a.len() != b.len()
                || a.iter().zip(&b).any(|(x, y)| x.to_bits() != y.to_bits())
            {
                return Err(MambaError::new(
                    MambaErrorKind::IncompatibleCheckpoint,
                    k,
                    ITRANSFORMER_MAMBA_MOE_ID,
                    format!("别名键 {k} 与规范键 {canon} 内容不一致"),
                ));
            }
            continue;
        }
        out.insert(k.clone(), v.clone());
    }
    Ok(out)
}

pub struct ITransformerMambaMoeIntermediates {
    pub emb_out: Tensor,
    pub enc_out: Tensor,
    pub moe_out: Tensor,
    pub output: Tensor,
}

#[derive(Clone, Debug)]
pub struct ITransformerMambaMoe {
    pub config: ITransformerMambaMoeConfig,
    pub embed_mamba: MambaBlock,
    pub embed_out_proj_weight: Tensor,
    pub embed_out_proj_bias: Tensor,
    pub encoder: FullAttentionEncoder,
    pub moe_block: SparseMoEBlock,
    pub threshold_train_buf: Tensor,
    pub threshold_eval_buf: Tensor,
    pub projector_weight: Tensor,
    pub projector_bias: Tensor,
    pub output_proj_weight: Option<Tensor>,
    pub output_proj_bias: Option<Tensor>,
}

impl ITransformerMambaMoe {
    /// 上游 `iTransformer_Mamba_MOE` 在 `use_norm=true` 时执行就地除法，原输入反传触发 `inplace_version`；
    /// Rust 采用非原地等价实现，并通过该标记与参考探针如实报告上游契约。
    pub fn has_inplace_input_backward_error(&self) -> bool {
        self.config.use_norm
    }

    pub fn init(
        config: ITransformerMambaMoeConfig,
        spec: &InitSpec,
        seed: u64,
    ) -> Result<Self, MambaError> {
        config.validate()?;
        spec.validate(ITRANSFORMER_MAMBA_MOE_ID)?;
        let mut params = NamedTensors::new();
        init_mamba_block_params(
            spec,
            seed,
            "enc_embedding.mamba_embedding",
            &config.embed_mamba_config(),
            &mut params,
            ITRANSFORMER_MAMBA_MOE_ID,
        )?;
        params.insert(
            "enc_embedding.out_proj.weight".into(),
            spec.gen_tensor(
                seed,
                "enc_embedding.out_proj.weight",
                &[config.d_model, config.seq_len],
                ITRANSFORMER_MAMBA_MOE_ID,
            )?,
        );
        params.insert(
            "enc_embedding.out_proj.bias".into(),
            spec.gen_tensor(
                seed,
                "enc_embedding.out_proj.bias",
                &[config.d_model],
                ITRANSFORMER_MAMBA_MOE_ID,
            )?,
        );
        for i in 0..config.e_layers {
            let p = format!("encoder.attn_layers.{i}");
            for sub in [
                "query_projection",
                "key_projection",
                "value_projection",
                "out_projection",
            ] {
                let wk = format!("{p}.attention.{sub}.weight");
                let bk = format!("{p}.attention.{sub}.bias");
                params.insert(
                    wk.clone(),
                    spec.gen_tensor(
                        seed,
                        &wk,
                        &[config.d_model, config.d_model],
                        ITRANSFORMER_MAMBA_MOE_ID,
                    )?,
                );
                params.insert(
                    bk.clone(),
                    spec.gen_tensor(seed, &bk, &[config.d_model], ITRANSFORMER_MAMBA_MOE_ID)?,
                );
            }
            for (k, shape) in [
                (
                    format!("{p}.conv1.weight"),
                    vec![config.d_ff, config.d_model, 1],
                ),
                (format!("{p}.conv1.bias"), vec![config.d_ff]),
                (
                    format!("{p}.conv2.weight"),
                    vec![config.d_model, config.d_ff, 1],
                ),
                (format!("{p}.conv2.bias"), vec![config.d_model]),
                (format!("{p}.norm1.weight"), vec![config.d_model]),
                (format!("{p}.norm1.bias"), vec![config.d_model]),
                (format!("{p}.norm2.weight"), vec![config.d_model]),
                (format!("{p}.norm2.bias"), vec![config.d_model]),
            ] {
                params.insert(
                    k.clone(),
                    spec.gen_tensor(seed, &k, &shape, ITRANSFORMER_MAMBA_MOE_ID)?,
                );
            }
        }
        params.insert(
            "encoder.norm.weight".into(),
            spec.gen_tensor(
                seed,
                "encoder.norm.weight",
                &[config.d_model],
                ITRANSFORMER_MAMBA_MOE_ID,
            )?,
        );
        params.insert(
            "encoder.norm.bias".into(),
            spec.gen_tensor(
                seed,
                "encoder.norm.bias",
                &[config.d_model],
                ITRANSFORMER_MAMBA_MOE_ID,
            )?,
        );
        params.insert(
            "moe.gate.to_gates.weight".into(),
            spec.gen_tensor(
                seed,
                "moe.gate.to_gates.weight",
                &[NUM_EXPERTS, config.d_model],
                ITRANSFORMER_MAMBA_MOE_ID,
            )?,
        );
        for e in 0..NUM_EXPERTS {
            init_expert(
                spec,
                seed,
                &format!("moe.experts.experts.{e}"),
                config.d_model,
                false,
                &mut params,
            )?;
        }
        params.insert(
            "moe_block.moe_prenorm.gamma".into(),
            spec.gen_tensor(
                seed,
                "moe_block.moe_prenorm.gamma",
                &[config.d_model],
                ITRANSFORMER_MAMBA_MOE_ID,
            )?,
        );
        for ff in ["moe_block.ff_before", "moe_block.ff_after"] {
            init_expert(spec, seed, ff, config.d_model, true, &mut params)?;
        }
        params.insert(
            "projector.weight".into(),
            spec.gen_tensor(
                seed,
                "projector.weight",
                &[config.pred_len, config.d_model],
                ITRANSFORMER_MAMBA_MOE_ID,
            )?,
        );
        params.insert(
            "projector.bias".into(),
            spec.gen_tensor(
                seed,
                "projector.bias",
                &[config.pred_len],
                ITRANSFORMER_MAMBA_MOE_ID,
            )?,
        );
        if config.dim_var() != 0 {
            params.insert(
                "output_proj.weight".into(),
                spec.gen_tensor(
                    seed,
                    "output_proj.weight",
                    &[config.pred_len, config.d_model],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
            );
            params.insert(
                "output_proj.bias".into(),
                spec.gen_tensor(
                    seed,
                    "output_proj.bias",
                    &[config.pred_len],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
            );
        }
        Self::from_state(config, &params, None)
    }

    pub fn from_state(
        config: ITransformerMambaMoeConfig,
        raw_params: &NamedTensors,
        buffers: Option<&NamedTensors>,
    ) -> Result<Self, MambaError> {
        config.validate()?;
        let params = canonicalize_moe_aliases(raw_params)?;
        let mut expected = BTreeSet::new();
        add_mamba_block_keys(
            "enc_embedding.mamba_embedding",
            &config.embed_mamba_config(),
            &mut expected,
        );
        expected.insert("enc_embedding.out_proj.weight".into());
        expected.insert("enc_embedding.out_proj.bias".into());
        for i in 0..config.e_layers {
            let p = format!("encoder.attn_layers.{i}");
            for sub in [
                "query_projection",
                "key_projection",
                "value_projection",
                "out_projection",
            ] {
                expected.insert(format!("{p}.attention.{sub}.weight"));
                expected.insert(format!("{p}.attention.{sub}.bias"));
            }
            for suffix in [
                "conv1.weight",
                "conv1.bias",
                "conv2.weight",
                "conv2.bias",
                "norm1.weight",
                "norm1.bias",
                "norm2.weight",
                "norm2.bias",
            ] {
                expected.insert(format!("{p}.{suffix}"));
            }
        }
        expected.insert("encoder.norm.weight".into());
        expected.insert("encoder.norm.bias".into());
        expected.insert("moe.gate.to_gates.weight".into());
        for e in 0..NUM_EXPERTS {
            add_expert_keys(&format!("moe.experts.experts.{e}"), false, &mut expected);
        }
        expected.insert("moe_block.moe_prenorm.gamma".into());
        add_expert_keys("moe_block.ff_before", true, &mut expected);
        add_expert_keys("moe_block.ff_after", true, &mut expected);
        expected.insert("projector.weight".into());
        expected.insert("projector.bias".into());
        if config.dim_var() != 0 {
            expected.insert("output_proj.weight".into());
            expected.insert("output_proj.bias".into());
        }
        check_exact_keys(&params, &expected, ITRANSFORMER_MAMBA_MOE_ID)?;

        let activation = if config.activation == "relu" {
            EncoderActivation::Relu
        } else {
            EncoderActivation::Gelu
        };
        let mut layers = Vec::with_capacity(config.e_layers);
        for i in 0..config.e_layers {
            let p = format!("encoder.attn_layers.{i}");
            layers.push(FullAttentionEncoderLayer {
                d_model: config.d_model,
                n_heads: config.n_heads,
                query_weight: require_f32(
                    &params,
                    &format!("{p}.attention.query_projection.weight"),
                    &[config.d_model, config.d_model],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
                query_bias: require_f32(
                    &params,
                    &format!("{p}.attention.query_projection.bias"),
                    &[config.d_model],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
                key_weight: require_f32(
                    &params,
                    &format!("{p}.attention.key_projection.weight"),
                    &[config.d_model, config.d_model],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
                key_bias: require_f32(
                    &params,
                    &format!("{p}.attention.key_projection.bias"),
                    &[config.d_model],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
                value_weight: require_f32(
                    &params,
                    &format!("{p}.attention.value_projection.weight"),
                    &[config.d_model, config.d_model],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
                value_bias: require_f32(
                    &params,
                    &format!("{p}.attention.value_projection.bias"),
                    &[config.d_model],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
                out_weight: require_f32(
                    &params,
                    &format!("{p}.attention.out_projection.weight"),
                    &[config.d_model, config.d_model],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
                out_bias: require_f32(
                    &params,
                    &format!("{p}.attention.out_projection.bias"),
                    &[config.d_model],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
                conv1_weight: require_f32(
                    &params,
                    &format!("{p}.conv1.weight"),
                    &[config.d_ff, config.d_model, 1],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
                conv1_bias: require_f32(
                    &params,
                    &format!("{p}.conv1.bias"),
                    &[config.d_ff],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
                conv2_weight: require_f32(
                    &params,
                    &format!("{p}.conv2.weight"),
                    &[config.d_model, config.d_ff, 1],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
                conv2_bias: require_f32(
                    &params,
                    &format!("{p}.conv2.bias"),
                    &[config.d_model],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
                norm1: load_layernorm(
                    &format!("{p}.norm1"),
                    config.d_model,
                    &params,
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
                norm2: load_layernorm(
                    &format!("{p}.norm2"),
                    config.d_model,
                    &params,
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
                activation,
            });
        }
        let (thr_train_t, thr_eval_t, thr_train, thr_eval) = match buffers {
            Some(buf) => {
                let canon_buf = canonicalize_moe_aliases(buf)?;
                let expected_bufs = BTreeSet::from([
                    "moe.gate.threshold_train".to_owned(),
                    "moe.gate.threshold_eval".to_owned(),
                ]);
                check_exact_keys(&canon_buf, &expected_bufs, ITRANSFORMER_MAMBA_MOE_ID)?;
                let train_t = require_f32(
                    &canon_buf,
                    "moe.gate.threshold_train",
                    &[GATING_TOP_N],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?;
                let eval_t = require_f32(
                    &canon_buf,
                    "moe.gate.threshold_eval",
                    &[GATING_TOP_N],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?;
                let train_v = train_t.to_vec1::<f32>().map_err(|e| {
                    tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "moe.gate.threshold_train", e)
                })?;
                let eval_v = eval_t.to_vec1::<f32>().map_err(|e| {
                    tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "moe.gate.threshold_eval", e)
                })?;
                (train_t, eval_t, train_v, eval_v)
            }
            None => {
                let train_v = vec![1e-9_f32, 0.2_f32];
                let eval_v = vec![1e-9_f32, 0.2_f32];
                let train_t =
                    Tensor::from_vec(train_v.clone(), &[GATING_TOP_N], &candle_core::Device::Cpu)
                        .map_err(|e| {
                        tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "moe.gate.threshold_train", e)
                    })?;
                let eval_t =
                    Tensor::from_vec(eval_v.clone(), &[GATING_TOP_N], &candle_core::Device::Cpu)
                        .map_err(|e| {
                            tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "moe.gate.threshold_eval", e)
                        })?;
                (train_t, eval_t, train_v, eval_v)
            }
        };
        if thr_train.iter().chain(&thr_eval).any(|v| !v.is_finite()) {
            return Err(MambaError::new(
                MambaErrorKind::IncompatibleCheckpoint,
                "moe.gate.threshold",
                ITRANSFORMER_MAMBA_MOE_ID,
                "MoE 阈值缓冲区含非有限值",
            ));
        }
        let mut experts = Vec::with_capacity(NUM_EXPERTS);
        for e in 0..NUM_EXPERTS {
            experts.push(load_expert(
                &format!("moe.experts.experts.{e}"),
                config.d_model,
                false,
                &params,
            )?);
        }
        let moe_block = SparseMoEBlock {
            moe: Moe {
                dim: config.d_model,
                num_experts: NUM_EXPERTS,
                gate: TopNGating {
                    dim: config.d_model,
                    num_gates: NUM_EXPERTS,
                    top_n: GATING_TOP_N,
                    eps: 1e-9,
                    to_gates_weight: require_f32(
                        &params,
                        "moe.gate.to_gates.weight",
                        &[NUM_EXPERTS, config.d_model],
                        ITRANSFORMER_MAMBA_MOE_ID,
                    )?,
                    threshold_train: thr_train,
                    threshold_eval: thr_eval,
                    capacity_factor_train: 1.25,
                    capacity_factor_eval: 2.0,
                },
                experts,
                balance_loss_coef: 1e-2,
                router_z_loss_coef: 1e-3,
            },
            moe_prenorm: RmsNorm {
                dim: config.d_model,
                gamma: require_f32(
                    &params,
                    "moe_block.moe_prenorm.gamma",
                    &[config.d_model],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
            },
            ff_before: Some(load_expert(
                "moe_block.ff_before",
                config.d_model,
                true,
                &params,
            )?),
            ff_after: Some(load_expert(
                "moe_block.ff_after",
                config.d_model,
                true,
                &params,
            )?),
        };
        let (output_proj_weight, output_proj_bias) = if config.dim_var() != 0 {
            (
                Some(require_f32(
                    &params,
                    "output_proj.weight",
                    &[config.pred_len, config.d_model],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?),
                Some(require_f32(
                    &params,
                    "output_proj.bias",
                    &[config.pred_len],
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            embed_mamba: load_mamba_block(
                "enc_embedding.mamba_embedding",
                &config.embed_mamba_config(),
                &params,
                ITRANSFORMER_MAMBA_MOE_ID,
            )?,
            embed_out_proj_weight: require_f32(
                &params,
                "enc_embedding.out_proj.weight",
                &[config.d_model, config.seq_len],
                ITRANSFORMER_MAMBA_MOE_ID,
            )?,
            embed_out_proj_bias: require_f32(
                &params,
                "enc_embedding.out_proj.bias",
                &[config.d_model],
                ITRANSFORMER_MAMBA_MOE_ID,
            )?,
            encoder: FullAttentionEncoder {
                layers,
                norm: load_layernorm(
                    "encoder.norm",
                    config.d_model,
                    &params,
                    ITRANSFORMER_MAMBA_MOE_ID,
                )?,
            },
            moe_block,
            threshold_train_buf: thr_train_t,
            threshold_eval_buf: thr_eval_t,
            projector_weight: require_f32(
                &params,
                "projector.weight",
                &[config.pred_len, config.d_model],
                ITRANSFORMER_MAMBA_MOE_ID,
            )?,
            projector_bias: require_f32(
                &params,
                "projector.bias",
                &[config.pred_len],
                ITRANSFORMER_MAMBA_MOE_ID,
            )?,
            output_proj_weight,
            output_proj_bias,
            config,
        })
    }

    pub fn forward_detailed(
        &self,
        x_enc: &Tensor,
        x_mark_enc: Option<&Tensor>,
        training: bool,
        routing_probs: Option<&Tensor>,
    ) -> Result<ITransformerMambaMoeIntermediates, MambaError> {
        let (_b, seq_len, n_vars) = x_enc
            .dims3()
            .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "x", e))?;
        if seq_len != self.config.seq_len || n_vars != self.config.in_channels {
            return Err(MambaError::new(
                MambaErrorKind::InvalidInput,
                "x",
                ITRANSFORMER_MAMBA_MOE_ID,
                "输入窗口形状与配置不符",
            ));
        }
        let (x_work, norm_stats) = if self.config.use_norm {
            let means = x_enc
                .mean_keepdim(1)
                .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "means", e))?
                .detach();
            let centered = x_enc
                .broadcast_sub(&means)
                .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "center", e))?;
            // 非原地除法：与上游参数梯度（x.requires_grad=False）逐位等价；
            // x.requires_grad=True 的原地冲突由参考端隔离探针如实报告。
            let stdev = var_along_dim(&centered, 1, false)
                .and_then(|v| v.affine(1.0, 1e-5)?.sqrt())
                .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "stdev", e))?;
            let normed = centered
                .broadcast_div(&stdev)
                .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "norm", e))?;
            (normed, Some((means, stdev)))
        } else {
            (x_enc.clone(), None)
        };
        let x_perm = x_work
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "x_perm", e))?;
        let inv_x = match x_mark_enc {
            Some(mark) => {
                let m_perm = mark
                    .permute((0, 2, 1))
                    .and_then(|t| t.contiguous())
                    .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "mark_perm", e))?;
                Tensor::cat(&[&x_perm, &m_perm], 1)
                    .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "cat_inv", e))?
            }
            None => x_perm,
        };
        let emb_m = self
            .embed_mamba
            .forward(&inv_x)
            .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "embed_mamba", e))?;
        let emb_out = linear_nd_f32(
            &emb_m,
            &self.embed_out_proj_weight,
            Some(&self.embed_out_proj_bias),
        )
        .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "embed_out_proj", e))?;
        let enc_out = self
            .encoder
            .forward(&emb_out)
            .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "encoder", e))?;
        // 严格只消费 SparseMoEBlock 主输出 [0]，不向训练损失添加辅助项。
        let moe_out = self
            .moe_block
            .forward(&enc_out, training, routing_probs)
            .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "moe_block", e))?
            .outputs;

        let mut dec_out =
            linear_nd_f32(&moe_out, &self.projector_weight, Some(&self.projector_bias))
                .and_then(|t| t.permute((0, 2, 1)))
                .and_then(|t| t.narrow(2, 0, n_vars))
                .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "projector", e))?;
        if let Some((means, stdev)) = norm_stats {
            let s = stdev
                .narrow(1, 0, 1)
                .and_then(|t| t.repeat((1, self.config.pred_len, 1)))
                .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "stdev_rep", e))?;
            let m = means
                .narrow(1, 0, 1)
                .and_then(|t| t.repeat((1, self.config.pred_len, 1)))
                .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "means_rep", e))?;
            dec_out = dec_out
                .mul(&s)
                .and_then(|t| t.add(&m))
                .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "denorm", e))?;
        }
        let output = if self.config.dim_var() != 0 {
            let ow = self.output_proj_weight.as_ref().ok_or_else(|| {
                MambaError::new(
                    MambaErrorKind::InvalidConfig,
                    "output_proj.weight",
                    ITRANSFORMER_MAMBA_MOE_ID,
                    "缺少 output_proj.weight",
                )
            })?;
            let extra = linear_nd_f32(&moe_out, ow, self.output_proj_bias.as_ref())
                .and_then(|t| t.permute((0, 2, 1)))
                .and_then(|t| t.narrow(2, 0, self.config.dim_var()))
                .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "output_proj", e))?;
            Tensor::cat(&[&dec_out, &extra], 2)
                .map_err(|e| tensor_err(ITRANSFORMER_MAMBA_MOE_ID, "cat_extra", e))?
        } else {
            dec_out
        };
        if output.dtype() != DType::F32 {
            return Err(MambaError::new(
                MambaErrorKind::Tensor,
                "output",
                ITRANSFORMER_MAMBA_MOE_ID,
                "输出类型非 F32",
            ));
        }
        Ok(ITransformerMambaMoeIntermediates {
            emb_out,
            enc_out,
            moe_out,
            output,
        })
    }
}

impl MambaModel for ITransformerMambaMoe {
    fn id(&self) -> &'static str {
        ITRANSFORMER_MAMBA_MOE_ID
    }

    fn task(&self) -> &str {
        "long_term_forecast"
    }

    fn input_channels(&self) -> usize {
        self.config.in_channels
    }

    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        insert_mamba_block_params("enc_embedding.mamba_embedding", &self.embed_mamba, &mut out);
        out.insert(
            "enc_embedding.out_proj.weight".into(),
            self.embed_out_proj_weight.clone(),
        );
        out.insert(
            "enc_embedding.out_proj.bias".into(),
            self.embed_out_proj_bias.clone(),
        );
        for (i, layer) in self.encoder.layers.iter().enumerate() {
            let p = format!("encoder.attn_layers.{i}");
            out.insert(
                format!("{p}.attention.query_projection.weight"),
                layer.query_weight.clone(),
            );
            out.insert(
                format!("{p}.attention.query_projection.bias"),
                layer.query_bias.clone(),
            );
            out.insert(
                format!("{p}.attention.key_projection.weight"),
                layer.key_weight.clone(),
            );
            out.insert(
                format!("{p}.attention.key_projection.bias"),
                layer.key_bias.clone(),
            );
            out.insert(
                format!("{p}.attention.value_projection.weight"),
                layer.value_weight.clone(),
            );
            out.insert(
                format!("{p}.attention.value_projection.bias"),
                layer.value_bias.clone(),
            );
            out.insert(
                format!("{p}.attention.out_projection.weight"),
                layer.out_weight.clone(),
            );
            out.insert(
                format!("{p}.attention.out_projection.bias"),
                layer.out_bias.clone(),
            );
            out.insert(format!("{p}.conv1.weight"), layer.conv1_weight.clone());
            out.insert(format!("{p}.conv1.bias"), layer.conv1_bias.clone());
            out.insert(format!("{p}.conv2.weight"), layer.conv2_weight.clone());
            out.insert(format!("{p}.conv2.bias"), layer.conv2_bias.clone());
            insert_layernorm_params(&format!("{p}.norm1"), &layer.norm1, &mut out);
            insert_layernorm_params(&format!("{p}.norm2"), &layer.norm2, &mut out);
        }
        insert_layernorm_params("encoder.norm", &self.encoder.norm, &mut out);
        out.insert(
            "moe.gate.to_gates.weight".into(),
            self.moe_block.moe.gate.to_gates_weight.clone(),
        );
        for (e, expert) in self.moe_block.moe.experts.iter().enumerate() {
            insert_expert(&format!("moe.experts.experts.{e}"), expert, &mut out);
        }
        out.insert(
            "moe_block.moe_prenorm.gamma".into(),
            self.moe_block.moe_prenorm.gamma.clone(),
        );
        if let Some(ff) = &self.moe_block.ff_before {
            insert_expert("moe_block.ff_before", ff, &mut out);
        }
        if let Some(ff) = &self.moe_block.ff_after {
            insert_expert("moe_block.ff_after", ff, &mut out);
        }
        out.insert("projector.weight".into(), self.projector_weight.clone());
        out.insert("projector.bias".into(), self.projector_bias.clone());
        if let (Some(w), Some(b)) = (&self.output_proj_weight, &self.output_proj_bias) {
            out.insert("output_proj.weight".into(), w.clone());
            out.insert("output_proj.bias".into(), b.clone());
        }
        out
    }

    fn f32_buffers(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        out.insert(
            "moe.gate.threshold_train".into(),
            self.threshold_train_buf.clone(),
        );
        out.insert(
            "moe.gate.threshold_eval".into(),
            self.threshold_eval_buf.clone(),
        );
        out
    }

    fn config_json(&self) -> Result<Value, MambaError> {
        serde_json::to_value(&self.config).map_err(|_| {
            MambaError::new(
                MambaErrorKind::InvalidConfig,
                "config",
                ITRANSFORMER_MAMBA_MOE_ID,
                "iTransformer_Mamba_MOE 配置序列化失败",
            )
        })
    }

    fn forward_default(&self, x: &Tensor, x_mark: Option<&Tensor>) -> Result<Tensor, MambaError> {
        Ok(self.forward_detailed(x, x_mark, false, None)?.output)
    }
}
