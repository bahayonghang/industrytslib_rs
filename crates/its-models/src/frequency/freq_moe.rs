//! `time_series:forecasting:FreqMoE` 原生实现（严格复现 `FreqDecompMoE` 与复数频域 `Block`）。

use std::collections::BTreeSet;

use candle_core::{DType, Device, Tensor};
use its_nn::frequency::fft::{ComplexLinear, complex_abs, complex_relu, irfft_1d, rfft_1d};
use its_nn::frequency::{linear_nd_f32, sigmoid_f32, softmax_last_dim_f32, var_along_dim};
use serde::{Deserialize, Serialize};

use super::{
    FREQMOE_ID, FrequencyError, FrequencyErrorKind, InitSpec, NamedTensors, check_exact_keys,
    init_param_tensor, require_f32, tensor_err,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FreqMoEConfig {
    pub seq_len: usize,
    pub pred_len: usize,
    pub enc_in: usize,
    pub freq_num_blocks: usize,
    pub expert_num: usize,
    pub dropout_freq: f64,
}

impl FreqMoEConfig {
    pub fn validate(&self) -> Result<(), FrequencyError> {
        if self.seq_len < 2 || self.pred_len == 0 || self.enc_in == 0 || self.freq_num_blocks == 0 {
            return Err(FrequencyError::new(
                FrequencyErrorKind::InvalidConfig,
                "config",
                FREQMOE_ID,
                "seq_len>=2 且 pred_len/enc_in/freq_num_blocks 须为正",
            ));
        }
        if self.expert_num < 2 {
            return Err(FrequencyError::new(
                FrequencyErrorKind::InvalidConfig,
                "expert_num",
                FREQMOE_ID,
                "expert_num 至少为 2",
            ));
        }
        if !self.dropout_freq.is_finite() || !(0.0..1.0).contains(&self.dropout_freq) {
            return Err(FrequencyError::new(
                FrequencyErrorKind::InvalidConfig,
                "dropout_freq",
                FREQMOE_ID,
                "dropout_freq 须在 [0, 1) 内",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct FreqBlock {
    seq_len: usize,
    pred_len: usize,
    upsampler: ComplexLinear,
    upsampler1: ComplexLinear,
}

impl FreqBlock {
    fn forward(&self, x: &Tensor) -> Result<Tensor, FrequencyError> {
        let total_len = self.seq_len + self.pred_len;
        if total_len % 2 != 0 {
            return Err(FrequencyError::new(
                FrequencyErrorKind::OddSumLength,
                "seq_len+pred_len",
                FREQMOE_ID,
                format!("FreqMoE Block irfft 未指定 n，奇总长 {total_len} 与上游一致报错"),
            ));
        }
        let x_mean = x
            .mean_keepdim(1)
            .map_err(|e| tensor_err(FREQMOE_ID, "x_mean", e))?;
        let xc = x
            .broadcast_sub(&x_mean)
            .map_err(|e| tensor_err(FREQMOE_ID, "xc", e))?;
        let x_var = var_along_dim(&xc, 1, true)
            .and_then(|v| v.affine(1.0, 1e-5))
            .map_err(|e| tensor_err(FREQMOE_ID, "x_var", e))?;
        let x_std = x_var
            .sqrt()
            .map_err(|e| tensor_err(FREQMOE_ID, "x_std", e))?;
        let xn = xc
            .broadcast_div(&x_std)
            .map_err(|e| tensor_err(FREQMOE_ID, "xn", e))?;

        let (spec_re, spec_im) = rfft_1d(&xn, 1).map_err(|e| tensor_err(FREQMOE_ID, "rfft", e))?;
        let p_re = spec_re
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(FREQMOE_ID, "perm_re", e))?;
        let p_im = spec_im
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(FREQMOE_ID, "perm_im", e))?;
        let up1 = self
            .upsampler
            .forward(&p_re, &p_im)
            .map_err(|e| tensor_err(FREQMOE_ID, "upsampler", e))?;
        let act = complex_relu(&up1.real, &up1.imag)
            .map_err(|e| tensor_err(FREQMOE_ID, "complex_relu", e))?;
        let up2 = self
            .upsampler1
            .forward(&act.real, &act.imag)
            .map_err(|e| tensor_err(FREQMOE_ID, "upsampler1", e))?;
        let u_re = up2
            .real
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(FREQMOE_ID, "u_re", e))?;
        let u_im = up2
            .imag
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(FREQMOE_ID, "u_im", e))?;
        let length_ratio = (total_len as f64) / (self.seq_len as f64);
        irfft_1d(&u_re, &u_im, 1, None)
            .and_then(|y| y.affine(length_ratio, 0.0))
            .and_then(|y| y.broadcast_mul(&x_std))
            .and_then(|y| y.broadcast_add(&x_mean))
            .map_err(|e| tensor_err(FREQMOE_ID, "irfft", e))
    }
}

#[derive(Clone, Debug)]
pub struct FreqMoE {
    pub config: FreqMoEConfig,
    pub band_boundaries: Tensor,
    pub gate_w0: Tensor,
    pub gate_b0: Tensor,
    pub gate_w2: Tensor,
    pub gate_b2: Tensor,
    blocks: Vec<FreqBlock>,
}

impl FreqMoE {
    pub fn expected_keys(cfg: &FreqMoEConfig) -> BTreeSet<String> {
        let mut keys = BTreeSet::new();
        keys.insert("moe.band_boundaries".into());
        keys.insert("moe.gating_network.0.weight".into());
        keys.insert("moe.gating_network.0.bias".into());
        keys.insert("moe.gating_network.2.weight".into());
        keys.insert("moe.gating_network.2.bias".into());
        for i in 0..cfg.freq_num_blocks {
            for layer in ["freq_upsampler", "freq_upsampler1"] {
                for field in ["weight", "bias"] {
                    keys.insert(format!("blocks.{i}.{layer}.{field}.real"));
                    keys.insert(format!("blocks.{i}.{layer}.{field}.imag"));
                }
            }
        }
        keys
    }

    pub fn complex_bases(&self) -> BTreeSet<String> {
        let mut bases = BTreeSet::new();
        for i in 0..self.config.freq_num_blocks {
            for layer in ["freq_upsampler", "freq_upsampler1"] {
                for field in ["weight", "bias"] {
                    bases.insert(format!("blocks.{i}.{layer}.{field}"));
                }
            }
        }
        bases
    }

    pub fn from_init_seed(cfg: FreqMoEConfig, seed: u64) -> Result<Self, FrequencyError> {
        Self::from_init_spec(cfg, seed, &InitSpec::default())
    }

    pub fn from_init_spec(
        cfg: FreqMoEConfig,
        seed: u64,
        spec: &InitSpec,
    ) -> Result<Self, FrequencyError> {
        cfg.validate()?;
        spec.validate(FREQMOE_ID)?;
        let freq_len = cfg.seq_len / 2 + 1;
        let pre_freq = (cfg.seq_len + cfg.pred_len) / 2 + 1;
        let mut params = NamedTensors::new();
        params.insert(
            "moe.band_boundaries".into(),
            init_param_tensor(
                spec,
                seed,
                "moe.band_boundaries",
                &[cfg.expert_num - 1],
                false,
                "moe.band_boundaries",
                FREQMOE_ID,
            )?,
        );
        params.insert(
            "moe.gating_network.0.weight".into(),
            init_param_tensor(
                spec,
                seed,
                "moe.gating_network.0.weight",
                &[freq_len, freq_len],
                false,
                "moe.gating_network.0.weight",
                FREQMOE_ID,
            )?,
        );
        params.insert(
            "moe.gating_network.0.bias".into(),
            init_param_tensor(
                spec,
                seed,
                "moe.gating_network.0.bias",
                &[freq_len],
                false,
                "moe.gating_network.0.bias",
                FREQMOE_ID,
            )?,
        );
        params.insert(
            "moe.gating_network.2.weight".into(),
            init_param_tensor(
                spec,
                seed,
                "moe.gating_network.2.weight",
                &[cfg.expert_num, freq_len],
                false,
                "moe.gating_network.2.weight",
                FREQMOE_ID,
            )?,
        );
        params.insert(
            "moe.gating_network.2.bias".into(),
            init_param_tensor(
                spec,
                seed,
                "moe.gating_network.2.bias",
                &[cfg.expert_num],
                false,
                "moe.gating_network.2.bias",
                FREQMOE_ID,
            )?,
        );
        for i in 0..cfg.freq_num_blocks {
            for (layer, in_f, out_f) in [
                ("freq_upsampler", freq_len, pre_freq),
                ("freq_upsampler1", pre_freq, pre_freq),
            ] {
                let w_base = format!("blocks.{i}.{layer}.weight");
                let b_base = format!("blocks.{i}.{layer}.bias");
                for suffix in [".real", ".imag"] {
                    let wk = format!("{w_base}{suffix}");
                    let bk = format!("{b_base}{suffix}");
                    params.insert(
                        wk.clone(),
                        init_param_tensor(
                            spec,
                            seed,
                            &wk,
                            &[out_f, in_f],
                            true,
                            &w_base,
                            FREQMOE_ID,
                        )?,
                    );
                    params.insert(
                        bk.clone(),
                        init_param_tensor(spec, seed, &bk, &[out_f], true, &b_base, FREQMOE_ID)?,
                    );
                }
            }
        }
        Self::from_state(cfg, &params)
    }

    pub fn from_state(cfg: FreqMoEConfig, state: &NamedTensors) -> Result<Self, FrequencyError> {
        cfg.validate()?;
        let expected = Self::expected_keys(&cfg);
        check_exact_keys(state, &expected, FREQMOE_ID)?;
        let freq_len = cfg.seq_len / 2 + 1;
        let pre_freq = (cfg.seq_len + cfg.pred_len) / 2 + 1;
        let mut blocks = Vec::with_capacity(cfg.freq_num_blocks);
        for i in 0..cfg.freq_num_blocks {
            let load_lin =
                |layer: &str, in_f: usize, out_f: usize| -> Result<ComplexLinear, FrequencyError> {
                    Ok(ComplexLinear::new(
                        require_f32(
                            state,
                            &format!("blocks.{i}.{layer}.weight.real"),
                            &[out_f, in_f],
                            FREQMOE_ID,
                        )?,
                        require_f32(
                            state,
                            &format!("blocks.{i}.{layer}.weight.imag"),
                            &[out_f, in_f],
                            FREQMOE_ID,
                        )?,
                        require_f32(
                            state,
                            &format!("blocks.{i}.{layer}.bias.real"),
                            &[out_f],
                            FREQMOE_ID,
                        )?,
                        require_f32(
                            state,
                            &format!("blocks.{i}.{layer}.bias.imag"),
                            &[out_f],
                            FREQMOE_ID,
                        )?,
                    ))
                };
            blocks.push(FreqBlock {
                seq_len: cfg.seq_len,
                pred_len: cfg.pred_len,
                upsampler: load_lin("freq_upsampler", freq_len, pre_freq)?,
                upsampler1: load_lin("freq_upsampler1", pre_freq, pre_freq)?,
            });
        }
        Ok(Self {
            band_boundaries: require_f32(
                state,
                "moe.band_boundaries",
                &[cfg.expert_num - 1],
                FREQMOE_ID,
            )?,
            gate_w0: require_f32(
                state,
                "moe.gating_network.0.weight",
                &[freq_len, freq_len],
                FREQMOE_ID,
            )?,
            gate_b0: require_f32(state, "moe.gating_network.0.bias", &[freq_len], FREQMOE_ID)?,
            gate_w2: require_f32(
                state,
                "moe.gating_network.2.weight",
                &[cfg.expert_num, freq_len],
                FREQMOE_ID,
            )?,
            gate_b2: require_f32(
                state,
                "moe.gating_network.2.bias",
                &[cfg.expert_num],
                FREQMOE_ID,
            )?,
            config: cfg,
            blocks,
        })
    }

    pub fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        out.insert("moe.band_boundaries".into(), self.band_boundaries.clone());
        out.insert("moe.gating_network.0.weight".into(), self.gate_w0.clone());
        out.insert("moe.gating_network.0.bias".into(), self.gate_b0.clone());
        out.insert("moe.gating_network.2.weight".into(), self.gate_w2.clone());
        out.insert("moe.gating_network.2.bias".into(), self.gate_b2.clone());
        for (i, blk) in self.blocks.iter().enumerate() {
            for (layer, lin) in [
                ("freq_upsampler", &blk.upsampler),
                ("freq_upsampler1", &blk.upsampler1),
            ] {
                out.insert(
                    format!("blocks.{i}.{layer}.weight.real"),
                    lin.weight_re.clone(),
                );
                out.insert(
                    format!("blocks.{i}.{layer}.weight.imag"),
                    lin.weight_im.clone(),
                );
                out.insert(format!("blocks.{i}.{layer}.bias.real"), lin.bias_re.clone());
                out.insert(format!("blocks.{i}.{layer}.bias.imag"), lin.bias_im.clone());
            }
        }
        out
    }

    /// `FreqDecompMoE` 前向：输入 `[B, C, L]`，返回 `(decomposed [B, C, L], boundaries [E+1], weights [B, E], band_indices [E+1])`。
    pub fn decomp_forward(
        &self,
        x: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor, Vec<usize>), FrequencyError> {
        let (batch, channels, seq_len) = x.dims3().map_err(|e| tensor_err(FREQMOE_ID, "x", e))?;
        if seq_len != self.config.seq_len || channels != self.config.enc_in {
            return Err(FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "x",
                FREQMOE_ID,
                format!(
                    "FreqDecompMoE 输入形状不符：期望 [B, {}, {}]，实际 [{batch}, {channels}, {seq_len}]",
                    self.config.enc_in, self.config.seq_len
                ),
            ));
        }
        let x_mean = x
            .mean_keepdim(2)
            .map_err(|e| tensor_err(FREQMOE_ID, "x_mean", e))?;
        let xc = x
            .broadcast_sub(&x_mean)
            .map_err(|e| tensor_err(FREQMOE_ID, "xc", e))?;
        let x_var = var_along_dim(&xc, 2, true)
            .and_then(|v| v.affine(1.0, 1e-5))
            .map_err(|e| tensor_err(FREQMOE_ID, "x_var", e))?;
        let x_std = x_var
            .sqrt()
            .map_err(|e| tensor_err(FREQMOE_ID, "x_std", e))?;
        let xn = xc
            .broadcast_div(&x_std)
            .map_err(|e| tensor_err(FREQMOE_ID, "xn", e))?;

        let (freq_re, freq_im) = rfft_1d(&xn, 2).map_err(|e| tensor_err(FREQMOE_ID, "rfft", e))?;
        let total_f = freq_re
            .dim(2)
            .map_err(|e| tensor_err(FREQMOE_ID, "total_f", e))?;

        let mut inner_bnd = sigmoid_f32(&self.band_boundaries)
            .and_then(|t| t.detach().to_vec1::<f32>())
            .map_err(|e| tensor_err(FREQMOE_ID, "band_boundaries", e))?;
        inner_bnd.sort_by(f32::total_cmp);
        let mut bnd_vals = Vec::with_capacity(self.config.expert_num + 1);
        bnd_vals.push(0.0_f32);
        bnd_vals.extend(inner_bnd);
        bnd_vals.push(1.0_f32);
        let mut indices: Vec<usize> = bnd_vals
            .iter()
            .map(|&b| (b * (total_f as f32)) as usize)
            .collect();
        *indices.last_mut().expect("non-empty") = total_f;
        let boundaries = Tensor::from_vec(bnd_vals, self.config.expert_num + 1, x.device())
            .map_err(|e| tensor_err(FREQMOE_ID, "boundaries", e))?;

        let mag = complex_abs(&freq_re, &freq_im)
            .map_err(|e| tensor_err(FREQMOE_ID, "complex_abs", e))?;
        let gate_in = mag
            .mean(1)
            .map_err(|e| tensor_err(FREQMOE_ID, "gate_in", e))?;
        let h0 = linear_nd_f32(&gate_in, &self.gate_w0, Some(&self.gate_b0))
            .and_then(|t| t.relu())
            .map_err(|e| tensor_err(FREQMOE_ID, "gate_0", e))?;
        let logits = linear_nd_f32(&h0, &self.gate_w2, Some(&self.gate_b2))
            .map_err(|e| tensor_err(FREQMOE_ID, "gate_2", e))?;
        let gating_scores = softmax_last_dim_f32(&logits)
            .map_err(|e| tensor_err(FREQMOE_ID, "gating_scores", e))?;

        let mut comb_re: Option<Tensor> = None;
        let mut comb_im: Option<Tensor> = None;
        for e in 0..self.config.expert_num {
            let start = indices[e];
            let end = indices[e + 1];
            let mut mask = vec![0.0_f32; total_f];
            if end > start {
                for item in mask.iter_mut().take(end.min(total_f)).skip(start) {
                    *item = 1.0;
                }
            }
            let mask_t = Tensor::from_vec(mask, (1, 1, total_f), x.device())
                .map_err(|err| tensor_err(FREQMOE_ID, "freq_mask", err))?;
            let score_e = gating_scores
                .narrow(1, e, 1)
                .and_then(|t| t.unsqueeze(2))
                .map_err(|err| tensor_err(FREQMOE_ID, "score_e", err))?;
            let part_re = freq_re
                .broadcast_mul(&mask_t)
                .and_then(|t| t.broadcast_mul(&score_e))
                .map_err(|err| tensor_err(FREQMOE_ID, "part_re", err))?;
            let part_im = freq_im
                .broadcast_mul(&mask_t)
                .and_then(|t| t.broadcast_mul(&score_e))
                .map_err(|err| tensor_err(FREQMOE_ID, "part_im", err))?;
            comb_re = Some(match comb_re {
                None => part_re,
                Some(prev) => prev
                    .add(&part_re)
                    .map_err(|err| tensor_err(FREQMOE_ID, "comb_re", err))?,
            });
            comb_im = Some(match comb_im {
                None => part_im,
                Some(prev) => prev
                    .add(&part_im)
                    .map_err(|err| tensor_err(FREQMOE_ID, "comb_im", err))?,
            });
        }

        let comb_out = irfft_1d(
            comb_re.as_ref().expect("expert_num >= 2"),
            comb_im.as_ref().expect("expert_num >= 2"),
            2,
            Some(self.config.seq_len),
        )
        .and_then(|y| y.broadcast_mul(&x_std))
        .and_then(|y| y.broadcast_add(&x_mean))
        .map_err(|e| tensor_err(FREQMOE_ID, "decomp_irfft", e))?;

        Ok((comb_out, boundaries, gating_scores, indices))
    }

    pub fn forward(
        &self,
        x_enc: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor, Vec<usize>), FrequencyError> {
        let (batch, seq_len, channels) = x_enc
            .dims3()
            .map_err(|e| tensor_err(FREQMOE_ID, "x_enc", e))?;
        if seq_len != self.config.seq_len || channels != self.config.enc_in {
            return Err(FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "x_enc",
                FREQMOE_ID,
                format!(
                    "FreqMoE 输入形状不符：期望 [B, {}, {}]，实际 [{batch}, {seq_len}, {channels}]",
                    self.config.seq_len, self.config.enc_in
                ),
            ));
        }
        let xt = x_enc
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(FREQMOE_ID, "permute", e))?;
        let (decomp, bound, weight, indices) = self.decomp_forward(&xt)?;
        let x = decomp
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(FREQMOE_ID, "permute_back", e))?;
        let mut residual = x.clone();
        let mut total = Tensor::zeros(
            (batch, self.config.pred_len, channels),
            DType::F32,
            &Device::Cpu,
        )
        .map_err(|e| tensor_err(FREQMOE_ID, "total", e))?;
        for (i, block) in self.blocks.iter().enumerate() {
            let pred = block.forward(&residual)?;
            let pred_hist = pred
                .narrow(1, 0, self.config.seq_len)
                .map_err(|e| tensor_err(FREQMOE_ID, "pred_hist", e))?;
            residual = if i == 0 {
                x.sub(&pred_hist)
            } else {
                residual.sub(&pred_hist)
            }
            .map_err(|e| tensor_err(FREQMOE_ID, "residual", e))?;
            let pred_fut = pred
                .narrow(1, self.config.seq_len, self.config.pred_len)
                .map_err(|e| tensor_err(FREQMOE_ID, "pred_fut", e))?;
            total = total
                .add(&pred_fut)
                .map_err(|e| tensor_err(FREQMOE_ID, "total_add", e))?;
        }
        Ok((total, bound, weight, indices))
    }
}
