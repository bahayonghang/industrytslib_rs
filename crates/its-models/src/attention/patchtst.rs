use std::collections::BTreeMap;

use candle_core::{DType, Result, Tensor};
use its_nn::attention::{
    BatchNorm1d, BatchNormState, Encoder, EncoderNorm, ForwardOptions, LinearParams,
    PatchEmbedding, apply_dropout,
};
use serde::{Deserialize, Serialize};

use super::{
    Buffers, Config, Named, Task, build_encoder_layer, check_exact_param_count, device_cpu,
    position_or_default, reg_linear, reg_param, wrap_vars,
};

fn default_patch_len() -> usize {
    16
}

fn default_stride() -> usize {
    8
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PatchKwargs {
    #[serde(default = "default_patch_len")]
    pub patch_len: usize,
    #[serde(default = "default_stride")]
    pub stride: usize,
}

impl Default for PatchKwargs {
    fn default() -> Self {
        Self {
            patch_len: 16,
            stride: 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PatchTST {
    pub config: Config,
    pub kwargs: PatchKwargs,
    pub task: Task,
    pub head_nf: usize,
    pub parameters: Named,
    pub param_order: Vec<String>,
    patch_embedding: PatchEmbedding,
    encoder: Encoder,
    head: Option<LinearParams>,
    projection: Option<LinearParams>,
}

impl PatchTST {
    pub fn from_named(
        config: Config,
        kwargs: PatchKwargs,
        raw_params: Named,
        buffers: Buffers,
        positions: BTreeMap<String, Tensor>,
    ) -> Result<Self> {
        let task = config.validate_common()?;
        if kwargs.patch_len == 0 || kwargs.stride == 0 {
            candle_core::bail!("patch_len 与 stride 必须为正整数")
        }
        let dropout = config.dropout as f32;
        let parameters = wrap_vars(raw_params)?;
        let mut order = Vec::new();

        let pe = position_or_default(
            &positions,
            "patch_embedding.position_embedding.pe",
            config.d_model,
        )?;
        let patch_embedding = PatchEmbedding {
            name: "patch_embedding".to_owned(),
            patch_len: kwargs.patch_len,
            stride: kwargs.stride,
            padding: kwargs.stride,
            value_embedding: reg_linear(
                &parameters,
                &mut order,
                "patch_embedding.value_embedding",
                config.d_model,
                kwargs.patch_len,
                false,
            )?,
            pe,
            dropout,
        };

        let mut attn_layers = Vec::with_capacity(config.e_layers);
        for i in 0..config.e_layers {
            attn_layers.push(build_encoder_layer(
                &parameters,
                &mut order,
                &format!("encoder.attn_layers.{i}"),
                config.d_model,
                config.n_heads,
                config.d_ff,
                dropout,
                &config.activation,
            )?);
        }

        let bn_w = reg_param(
            &parameters,
            &mut order,
            "encoder.norm.1.weight",
            &[config.d_model],
        )?;
        let bn_b = reg_param(
            &parameters,
            &mut order,
            "encoder.norm.1.bias",
            &[config.d_model],
        )?;
        let running_mean = match buffers.floats.get("encoder.norm.1.running_mean") {
            Some(t) if t.dims() == [config.d_model] && t.dtype() == DType::F32 => {
                its_nn::attention::check_finite(t, "encoder.norm.1.running_mean")?;
                t.detach().contiguous()?
            }
            Some(t) => candle_core::bail!(
                "running_mean 形状或类型不符：{:?} {:?}",
                t.dims(),
                t.dtype()
            ),
            None => candle_core::bail!("PatchTST 缺少 encoder.norm.1.running_mean 缓冲"),
        };
        let running_var = match buffers.floats.get("encoder.norm.1.running_var") {
            Some(t) if t.dims() == [config.d_model] && t.dtype() == DType::F32 => {
                its_nn::attention::check_finite(t, "encoder.norm.1.running_var")?;
                t.detach().contiguous()?
            }
            Some(t) => {
                candle_core::bail!("running_var 形状或类型不符：{:?} {:?}", t.dims(), t.dtype())
            }
            None => candle_core::bail!("PatchTST 缺少 encoder.norm.1.running_var 缓冲"),
        };
        let num_batches_tracked = *buffers
            .ints
            .get("encoder.norm.1.num_batches_tracked")
            .ok_or_else(|| {
                candle_core::Error::Msg("PatchTST 缺少 encoder.norm.1.num_batches_tracked".into())
            })?;
        if buffers.floats.len() != 2 || buffers.ints.len() != 1 {
            candle_core::bail!("PatchTST 缓冲集合包含多余项")
        }

        let encoder = Encoder {
            attn_layers,
            norm: EncoderNorm::Batch1d(BatchNorm1d {
                weight: bn_w,
                bias: bn_b,
                state: BatchNormState {
                    running_mean,
                    running_var,
                    num_batches_tracked,
                },
                eps: 1e-5,
                momentum: 0.1,
            }),
        };

        let patch_num = ((config.seq_len as isize - kwargs.patch_len as isize) as f64
            / kwargs.stride as f64
            + 2.0) as usize;
        let head_nf = config.d_model * patch_num;

        let (head, projection) = match task {
            Task::LongTermForecast | Task::ShortTermForecast => {
                if config.pred_len == 0 {
                    candle_core::bail!("预测任务要求 pred_len > 0")
                }
                let h = reg_linear(
                    &parameters,
                    &mut order,
                    "head.linear",
                    config.pred_len,
                    head_nf,
                    true,
                )?;
                (Some(h), None)
            }
            Task::Imputation | Task::AnomalyDetection => {
                let h = reg_linear(
                    &parameters,
                    &mut order,
                    "head.linear",
                    config.seq_len,
                    head_nf,
                    true,
                )?;
                (Some(h), None)
            }
            Task::Classification => {
                let p = reg_linear(
                    &parameters,
                    &mut order,
                    "projection",
                    config.num_class,
                    head_nf * config.enc_in,
                    true,
                )?;
                (None, Some(p))
            }
        };

        check_exact_param_count(&parameters, &order)?;
        if !positions.is_empty() && positions.len() != 1 {
            candle_core::bail!("PatchTST 位置表数量不符：{}", positions.len())
        }
        Ok(Self {
            config,
            kwargs,
            task,
            head_nf,
            parameters,
            param_order: order,
            patch_embedding,
            encoder,
            head,
            projection,
        })
    }

    pub fn buffers(&self) -> Buffers {
        let EncoderNorm::Batch1d(bn) = &self.encoder.norm else {
            unreachable!("PatchTST always uses BatchNorm1d")
        };
        let mut floats = BTreeMap::new();
        floats.insert(
            "encoder.norm.1.running_mean".to_owned(),
            bn.state.running_mean.clone(),
        );
        floats.insert(
            "encoder.norm.1.running_var".to_owned(),
            bn.state.running_var.clone(),
        );
        let mut ints = BTreeMap::new();
        ints.insert(
            "encoder.norm.1.num_batches_tracked".to_owned(),
            bn.state.num_batches_tracked,
        );
        Buffers { floats, ints }
    }

    pub fn positions(&self) -> BTreeMap<String, Tensor> {
        let mut out = BTreeMap::new();
        out.insert(
            "patch_embedding.position_embedding.pe".to_owned(),
            self.patch_embedding.pe.clone(),
        );
        out
    }

    pub fn with_stride(&self, stride: usize) -> Result<Self> {
        let mut next = self.clone();
        next.kwargs.stride = stride;
        next.patch_embedding.stride = stride;
        next.patch_embedding.padding = stride;
        Ok(next)
    }

    pub fn forward_eval(
        &self,
        inputs: super::ForwardInputs<'_>,
        opts: &mut ForwardOptions<'_>,
    ) -> Result<Tensor> {
        if opts.train {
            candle_core::bail!("forward_eval 不允许 train=true")
        }
        let mut cloned = self.clone();
        cloned.forward(inputs.x_enc, inputs.mask, opts)
    }

    pub fn forward(
        &mut self,
        x_enc: &Tensor,
        mask: Option<&Tensor>,
        opts: &mut ForwardOptions<'_>,
    ) -> Result<Tensor> {
        let (batch, seq_len, n_vars) = x_enc.dims3()?;
        let (normalized, means, stdev) = if self.task == Task::Imputation {
            let valid = mask
                .ok_or_else(|| candle_core::Error::Msg("PatchTST 插补任务缺少有效掩码".into()))?;
            let valid_f = valid.to_dtype(DType::F32)?;
            let count = valid_f.sum_keepdim(1)?;
            let counts = count.to_vec3::<f32>()?;
            if counts.iter().flatten().flatten().any(|&c| c <= 0.0) {
                candle_core::bail!("PatchTST 插补窗口存在全缺失列")
            }
            // 与上游一致：先对原 x_enc 求和除有效数再清零隐藏项。
            let means = x_enc.sum_keepdim(1)?.broadcast_div(&count)?.detach();
            let centered = x_enc.broadcast_sub(&means)?;
            let zero_u8 = Tensor::zeros(valid.dims(), DType::U8, device_cpu())?;
            let masked_bool = valid.eq(&zero_u8)?;
            let zeros_f = Tensor::zeros(centered.dims(), DType::F32, device_cpu())?;
            let masked = masked_bool.where_cond(&zeros_f, &centered)?;
            let stdev = (masked.sqr()?.sum_keepdim(1)?.broadcast_div(&count)? + 1e-5)?
                .sqrt()?
                .detach();
            let norm = masked.broadcast_div(&stdev)?;
            (norm, means, stdev)
        } else {
            // 与上游一致：forecast / anomaly / classification 中 stdev 未 detach。
            let means = x_enc.mean_keepdim(1)?.detach();
            let centered = x_enc.broadcast_sub(&means)?;
            let stdev = (centered.sqr()?.mean_keepdim(1)? + 1e-5)?.sqrt()?;
            let norm = centered.broadcast_div(&stdev)?;
            (norm, means, stdev)
        };
        if let Some(cap) = opts.capture.as_deref_mut() {
            cap.normalized = Some(normalized.clone());
        }

        let x_perm = normalized.transpose(1, 2)?.contiguous()?;
        let (enc_out, out_vars) = self.patch_embedding.forward(&x_perm, opts)?;
        if out_vars != n_vars {
            candle_core::bail!("通道数不一致")
        }

        let enc_out = self.encoder.forward(&enc_out, opts)?;
        let (_, patch_num, d_model) = enc_out.dims3()?;
        let actual_nf = d_model * patch_num;
        if actual_nf != self.head_nf {
            candle_core::bail!(
                "head_width_mismatch: actual {actual_nf}, expected {}",
                self.head_nf
            )
        }
        let reshaped = enc_out
            .reshape((batch, n_vars, patch_num, d_model))?
            .permute((0, 1, 3, 2))?
            .contiguous()?;

        if self.task == Task::Classification {
            let flat = reshaped.reshape((batch, n_vars, actual_nf))?;
            let dropped = apply_dropout(
                &flat,
                self.config.dropout as f32,
                opts.train,
                "dropout",
                opts.replay.as_deref_mut(),
            )?;
            let all_flat = dropped.reshape((batch, n_vars * actual_nf))?;
            let proj = self
                .projection
                .as_ref()
                .expect("classification has projection");
            let out = proj.forward(&all_flat)?;
            let out = if let Some(cap) = opts.capture.as_deref_mut() {
                cap.record_layer("projection", &out)?
            } else {
                out
            };
            return Ok(out);
        }

        let head = self.head.as_ref().expect("non-classification has head");
        let flat = reshaped.reshape((batch, n_vars, actual_nf))?;
        let projected = head.forward(&flat)?;
        let head_out = apply_dropout(
            &projected,
            self.config.dropout as f32,
            opts.train,
            "head.dropout",
            opts.replay.as_deref_mut(),
        )?;
        let head_out = if let Some(cap) = opts.capture.as_deref_mut() {
            cap.record_layer("head", &head_out)?
        } else {
            head_out
        };
        let dec_out = head_out.transpose(1, 2)?.contiguous()?;
        if let Some(cap) = opts.capture.as_deref_mut() {
            cap.projected = Some(dec_out.clone());
        }
        let target_len = if self.task.is_forecast() {
            self.config.pred_len
        } else {
            seq_len
        };
        let rescaled = dec_out
            .broadcast_mul(&stdev.broadcast_as((batch, target_len, n_vars))?)?
            .broadcast_add(&means.broadcast_as((batch, target_len, n_vars))?)?;
        if self.task.is_forecast() {
            let total = rescaled.dim(1)?;
            rescaled.narrow(1, total - self.config.pred_len, self.config.pred_len)
        } else {
            Ok(rescaled)
        }
    }
}
