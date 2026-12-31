//! `time_series:forecasting:WPMixer`（`BatchNorm2d`、`do_patching`、多分辨率混合与任务拒绝）。

use std::collections::{BTreeMap, BTreeSet};

use candle_core::{Device, Tensor};
use its_nn::batch_norm::{BatchNorm2d, BatchNormState};
use its_nn::frequency::wavelet::{
    Dwt1dForward, Dwt1dInverse, WaveletMode, dwt_coeff_len, wavelet_filters,
};
use its_nn::frequency::{linear_nd_f32, var_along_dim};
use serde::{Deserialize, Serialize};

use super::{
    FrequencyError, FrequencyErrorKind, InitSpec, NamedTensors, WPMIXER_ID, check_exact_keys,
    init_param_tensor, require_f32, require_i64, tensor_err,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WPMixerConfig {
    pub task_name: String,
    pub seq_len: usize,
    pub pred_len: usize,
    pub batch_size: usize,
    pub c_out: usize,
    pub d_model: usize,
    pub dropout: f64,
    pub patch_len: usize,
    pub tfactor: usize,
    pub dfactor: usize,
    pub wavelet: String,
    pub level: usize,
    pub stride: usize,
    pub no_decomposition: bool,
}

impl WPMixerConfig {
    pub fn validate_shape(&self) -> Result<(), FrequencyError> {
        if self.seq_len == 0
            || self.pred_len == 0
            || self.c_out == 0
            || self.d_model == 0
            || self.patch_len == 0
            || self.stride == 0
            || self.tfactor == 0
            || self.dfactor == 0
        {
            return Err(FrequencyError::new(
                FrequencyErrorKind::InvalidConfig,
                "config",
                WPMIXER_ID,
                "WPMixer 维度与步长参数须为正",
            ));
        }
        Ok(())
    }

    pub fn check_task(&self) -> Result<(), FrequencyError> {
        match self.task_name.as_str() {
            "long_term_forecast" | "short_term_forecast" => Ok(()),
            "imputation" | "anomaly_detection" | "classification" => Err(FrequencyError::new(
                FrequencyErrorKind::UnsupportedTask,
                "task_name",
                WPMIXER_ID,
                format!(
                    "Task {} for WPMixer is temporarily not supported",
                    self.task_name
                ),
            )),
            other => Err(FrequencyError::new(
                FrequencyErrorKind::UnknownTask,
                "task_name",
                WPMIXER_ID,
                format!("Unsupported task: {other}"),
            )),
        }
    }
}

fn wp_dims(
    len: usize,
    wavelet: &str,
    level: usize,
    no_decomp: bool,
) -> Result<Vec<usize>, FrequencyError> {
    if no_decomp {
        return Ok(vec![len]);
    }
    let f = wavelet_filters(wavelet).map_err(|e| tensor_err(WPMIXER_ID, "wavelet", e))?;
    let fl = f.dec_lo.len();
    let mut cur = len;
    let mut highs = Vec::with_capacity(level);
    for _ in 0..level {
        cur = dwt_coeff_len(cur, fl, WaveletMode::Zero);
        highs.push(cur);
    }
    let mut out = Vec::with_capacity(level + 1);
    out.push(cur);
    out.extend(highs);
    Ok(out)
}

#[derive(Clone, Debug)]
struct MixerBlock {
    t_w0: Tensor,
    t_b0: Tensor,
    t_w3: Tensor,
    t_b3: Tensor,
    norm1: BatchNorm2d,
    norm2: BatchNorm2d,
    e_w0: Tensor,
    e_b0: Tensor,
    e_w3: Tensor,
    e_b3: Tensor,
}

impl MixerBlock {
    fn forward(&mut self, x: &Tensor, train: bool) -> Result<Tensor, FrequencyError> {
        let h = self
            .norm1
            .forward(x, train)
            .map_err(|e| tensor_err(WPMIXER_ID, "norm1", e))?;
        let h = h
            .permute((0, 3, 1, 2))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(WPMIXER_ID, "perm1", e))?;
        let ht = h
            .transpose(1, 2)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(WPMIXER_ID, "tmix_t1", e))?;
        let ht = linear_nd_f32(&ht, &self.t_w0, Some(&self.t_b0))
            .and_then(|t| t.gelu_erf())
            .and_then(|t| linear_nd_f32(&t, &self.t_w3, Some(&self.t_b3)))
            .map_err(|e| tensor_err(WPMIXER_ID, "tmix_mlp", e))?;
        let h = ht
            .transpose(1, 2)
            .and_then(|t| t.permute((0, 2, 3, 1)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(WPMIXER_ID, "perm2", e))?;
        let h = self
            .norm2
            .forward(&h, train)
            .map_err(|e| tensor_err(WPMIXER_ID, "norm2", e))?;
        let emb = linear_nd_f32(&h, &self.e_w0, Some(&self.e_b0))
            .and_then(|t| t.gelu_erf())
            .and_then(|t| linear_nd_f32(&t, &self.e_w3, Some(&self.e_b3)))
            .map_err(|e| tensor_err(WPMIXER_ID, "emix_mlp", e))?;
        h.add(&emb)
            .map_err(|e| tensor_err(WPMIXER_ID, "mixer_add", e))
    }
}

#[derive(Clone, Debug)]
struct ResolutionBranch {
    patch_len: usize,
    patch_stride: usize,
    patch_num: usize,
    patch_norm: BatchNorm2d,
    embed_w: Tensor,
    embed_b: Tensor,
    mixer1: MixerBlock,
    mixer2: MixerBlock,
    norm: BatchNorm2d,
    head_w: Tensor,
    head_b: Tensor,
}

impl ResolutionBranch {
    fn do_patching(&self, x: &Tensor) -> Result<Tensor, FrequencyError> {
        let (batch, channels, len) = x
            .dims3()
            .map_err(|e| tensor_err(WPMIXER_ID, "branch_x", e))?;
        let last = x
            .narrow(2, len - 1, 1)
            .map_err(|e| tensor_err(WPMIXER_ID, "last", e))?;
        let pad = last
            .broadcast_as((batch, channels, self.patch_stride))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(WPMIXER_ID, "pad", e))?;
        let x_new = Tensor::cat(&[x, &pad], 2).map_err(|e| tensor_err(WPMIXER_ID, "cat_pad", e))?;
        let mut patches = Vec::with_capacity(self.patch_num);
        for p in 0..self.patch_num {
            let start = p * self.patch_stride;
            let slice = x_new
                .narrow(2, start, self.patch_len)
                .and_then(|t| t.unsqueeze(2))
                .map_err(|e| tensor_err(WPMIXER_ID, "unfold", e))?;
            patches.push(slice);
        }
        let refs: Vec<&Tensor> = patches.iter().collect();
        Tensor::cat(&refs, 2).map_err(|e| tensor_err(WPMIXER_ID, "patches", e))
    }

    fn forward(&mut self, x: &Tensor, train: bool) -> Result<Tensor, FrequencyError> {
        let patched = self.do_patching(x)?;
        let normed = self
            .patch_norm
            .forward(&patched, train)
            .map_err(|e| tensor_err(WPMIXER_ID, "patch_norm", e))?;
        let emb = linear_nd_f32(&normed, &self.embed_w, Some(&self.embed_b))
            .map_err(|e| tensor_err(WPMIXER_ID, "patch_embed", e))?;
        let out1 = self.mixer1.forward(&emb, train)?;
        let out2 = self.mixer2.forward(&out1, train)?;
        let res = out1
            .add(&out2)
            .map_err(|e| tensor_err(WPMIXER_ID, "res_add", e))?;
        let n = self
            .norm
            .forward(&res, train)
            .map_err(|e| tensor_err(WPMIXER_ID, "branch_norm", e))?;
        let (b, c, p, d) = n
            .dims4()
            .map_err(|e| tensor_err(WPMIXER_ID, "head_dims", e))?;
        let flat = n
            .reshape((b, c, p * d))
            .map_err(|e| tensor_err(WPMIXER_ID, "flatten", e))?;
        linear_nd_f32(&flat, &self.head_w, Some(&self.head_b))
            .map_err(|e| tensor_err(WPMIXER_ID, "head", e))
    }
}

fn bn_param_specs(prefix: &str, ch: usize) -> Vec<(String, Vec<usize>)> {
    vec![
        (format!("{prefix}.weight"), vec![ch]),
        (format!("{prefix}.bias"), vec![ch]),
    ]
}

fn load_bn2d(
    prefix: &str,
    ch: usize,
    params: &NamedTensors,
    f32_buf: &NamedTensors,
    i64_buf: &BTreeMap<String, i64>,
) -> Result<BatchNorm2d, FrequencyError> {
    Ok(BatchNorm2d {
        weight: require_f32(params, &format!("{prefix}.weight"), &[ch], WPMIXER_ID)?,
        bias: require_f32(params, &format!("{prefix}.bias"), &[ch], WPMIXER_ID)?,
        state: BatchNormState {
            running_mean: require_f32(
                f32_buf,
                &format!("{prefix}.running_mean"),
                &[ch],
                WPMIXER_ID,
            )?,
            running_var: require_f32(f32_buf, &format!("{prefix}.running_var"), &[ch], WPMIXER_ID)?,
            num_batches_tracked: require_i64(
                i64_buf,
                &format!("{prefix}.num_batches_tracked"),
                WPMIXER_ID,
            )?,
        },
        eps: 1e-5,
        momentum: 0.1,
    })
}

fn insert_bn2d(
    prefix: &str,
    bn: &BatchNorm2d,
    params: &mut NamedTensors,
    f32_buf: &mut NamedTensors,
    i64_buf: &mut BTreeMap<String, i64>,
) {
    params.insert(format!("{prefix}.weight"), bn.weight.clone());
    params.insert(format!("{prefix}.bias"), bn.bias.clone());
    f32_buf.insert(
        format!("{prefix}.running_mean"),
        bn.state.running_mean.clone(),
    );
    f32_buf.insert(
        format!("{prefix}.running_var"),
        bn.state.running_var.clone(),
    );
    i64_buf.insert(
        format!("{prefix}.num_batches_tracked"),
        bn.state.num_batches_tracked,
    );
}

#[derive(Clone, Debug)]
pub struct WPMixer {
    pub config: WPMixerConfig,
    pub dwt: Dwt1dForward,
    pub idwt: Dwt1dInverse,
    pub input_w_dim: Vec<usize>,
    pub pred_w_dim: Vec<usize>,
    pub patch_nums: Vec<usize>,
    branches: Vec<ResolutionBranch>,
}

impl WPMixer {
    /// 仅预测任务会经过上游 `WPMixer.py:341` 的就地除法路径（触发 `inplace_version`）。
    pub fn has_inplace_input_backward_error(&self) -> bool {
        matches!(
            self.config.task_name.as_str(),
            "long_term_forecast" | "short_term_forecast"
        )
    }

    fn compute_patch_num(cfg: &WPMixerConfig, in_seq: usize) -> Result<usize, FrequencyError> {
        if cfg.stride == 0 {
            return Err(FrequencyError::new(
                FrequencyErrorKind::InvalidConfig,
                "stride",
                WPMIXER_ID,
                "stride 必须大于 0",
            ));
        }
        let diff = in_seq.checked_sub(cfg.patch_len).ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::InvalidConfig,
                "patch_len",
                WPMIXER_ID,
                format!(
                    "子带长度 {in_seq} 小于 patch_len {}，无法分块",
                    cfg.patch_len
                ),
            )
        })?;
        Ok(diff / cfg.stride + 2)
    }

    fn branch_param_specs(
        cfg: &WPMixerConfig,
        in_w: &[usize],
        pred_w: &[usize],
    ) -> Result<Vec<(String, Vec<usize>)>, FrequencyError> {
        let mut specs = Vec::new();
        let ch = cfg.c_out;
        let dm = cfg.d_model;
        for (i, (&in_seq, &pred_seq)) in in_w.iter().zip(pred_w.iter()).enumerate() {
            let bp = format!("wpmixerCore.resolutionBranch.{i}");
            let patch_num = Self::compute_patch_num(cfg, in_seq)?;
            specs.extend(bn_param_specs(&format!("{bp}.patch_norm"), ch));
            specs.push((
                format!("{bp}.patch_embedding_layer.weight"),
                vec![dm, cfg.patch_len],
            ));
            specs.push((format!("{bp}.patch_embedding_layer.bias"), vec![dm]));
            for m_name in ["mixer1", "mixer2"] {
                let mp = format!("{bp}.{m_name}");
                let tf = patch_num * cfg.tfactor;
                let df = dm * cfg.dfactor;
                specs.push((format!("{mp}.tMixer.layers.0.weight"), vec![tf, patch_num]));
                specs.push((format!("{mp}.tMixer.layers.0.bias"), vec![tf]));
                specs.push((format!("{mp}.tMixer.layers.3.weight"), vec![patch_num, tf]));
                specs.push((format!("{mp}.tMixer.layers.3.bias"), vec![patch_num]));
                specs.extend(bn_param_specs(&format!("{mp}.norm1"), ch));
                specs.extend(bn_param_specs(&format!("{mp}.norm2"), ch));
                specs.push((format!("{mp}.embeddingMixer.0.weight"), vec![df, dm]));
                specs.push((format!("{mp}.embeddingMixer.0.bias"), vec![df]));
                specs.push((format!("{mp}.embeddingMixer.3.weight"), vec![dm, df]));
                specs.push((format!("{mp}.embeddingMixer.3.bias"), vec![dm]));
            }
            specs.extend(bn_param_specs(&format!("{bp}.norm"), ch));
            specs.push((
                format!("{bp}.head.1.weight"),
                vec![pred_seq, patch_num * dm],
            ));
            specs.push((format!("{bp}.head.1.bias"), vec![pred_seq]));
        }
        Ok(specs)
    }

    pub fn from_init_seed(cfg: WPMixerConfig, seed: u64) -> Result<Self, FrequencyError> {
        Self::from_init_spec(cfg, seed, &InitSpec::default())
    }

    pub fn from_init_spec(
        cfg: WPMixerConfig,
        seed: u64,
        spec: &InitSpec,
    ) -> Result<Self, FrequencyError> {
        cfg.validate_shape()?;
        spec.validate(WPMIXER_ID)?;
        let in_w = wp_dims(cfg.seq_len, &cfg.wavelet, cfg.level, cfg.no_decomposition)?;
        let pred_w = wp_dims(cfg.pred_len, &cfg.wavelet, cfg.level, cfg.no_decomposition)?;
        let mut params = NamedTensors::new();
        let mut f32_buf = NamedTensors::new();
        let mut i64_buf = BTreeMap::new();
        for (k, shape) in Self::branch_param_specs(&cfg, &in_w, &pred_w)? {
            params.insert(
                k.clone(),
                init_param_tensor(spec, seed, &k, &shape, false, &k, WPMIXER_ID)?,
            );
        }
        let dev = &Device::Cpu;
        for i in 0..in_w.len() {
            let bp = format!("wpmixerCore.resolutionBranch.{i}");
            for sub in [
                "patch_norm",
                "mixer1.norm1",
                "mixer1.norm2",
                "mixer2.norm1",
                "mixer2.norm2",
                "norm",
            ] {
                let p = format!("{bp}.{sub}");
                f32_buf.insert(
                    format!("{p}.running_mean"),
                    Tensor::zeros(cfg.c_out, candle_core::DType::F32, dev).expect("rm"),
                );
                f32_buf.insert(
                    format!("{p}.running_var"),
                    Tensor::ones(cfg.c_out, candle_core::DType::F32, dev).expect("rv"),
                );
                i64_buf.insert(format!("{p}.num_batches_tracked"), 0);
            }
        }
        let dwt = Dwt1dForward::from_name(&cfg.wavelet, cfg.level, WaveletMode::Zero)
            .map_err(|e| tensor_err(WPMIXER_ID, "dwt", e))?;
        let idwt = Dwt1dInverse::from_name(&cfg.wavelet, WaveletMode::Zero)
            .map_err(|e| tensor_err(WPMIXER_ID, "idwt", e))?;
        f32_buf.insert(
            "wpmixerCore.Decomposition_model.dwt.h0".into(),
            Tensor::from_vec(dwt.h0.clone(), (1, 1, dwt.h0.len()), dev).expect("h0"),
        );
        f32_buf.insert(
            "wpmixerCore.Decomposition_model.dwt.h1".into(),
            Tensor::from_vec(dwt.h1.clone(), (1, 1, dwt.h1.len()), dev).expect("h1"),
        );
        f32_buf.insert(
            "wpmixerCore.Decomposition_model.idwt.g0".into(),
            Tensor::from_vec(idwt.g0.clone(), (1, 1, idwt.g0.len()), dev).expect("g0"),
        );
        f32_buf.insert(
            "wpmixerCore.Decomposition_model.idwt.g1".into(),
            Tensor::from_vec(idwt.g1.clone(), (1, 1, idwt.g1.len()), dev).expect("g1"),
        );
        Self::from_state(cfg, &params, &f32_buf, &i64_buf)
    }

    pub fn from_state(
        cfg: WPMixerConfig,
        params: &NamedTensors,
        f32_buf: &NamedTensors,
        i64_buf: &BTreeMap<String, i64>,
    ) -> Result<Self, FrequencyError> {
        cfg.validate_shape()?;
        let in_w = wp_dims(cfg.seq_len, &cfg.wavelet, cfg.level, cfg.no_decomposition)?;
        let pred_w = wp_dims(cfg.pred_len, &cfg.wavelet, cfg.level, cfg.no_decomposition)?;
        let specs = Self::branch_param_specs(&cfg, &in_w, &pred_w)?;
        let expected: BTreeSet<String> = specs.into_iter().map(|(k, _)| k).collect();
        check_exact_keys(params, &expected, WPMIXER_ID)?;

        let h0 = f32_buf
            .get("wpmixerCore.Decomposition_model.dwt.h0")
            .ok_or_else(|| {
                FrequencyError::new(
                    FrequencyErrorKind::IncompatibleCheckpoint,
                    "wpmixerCore.Decomposition_model.dwt.h0",
                    WPMIXER_ID,
                    "缺少 dwt.h0",
                )
            })?
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| tensor_err(WPMIXER_ID, "dwt.h0", e))?;
        let h1 = f32_buf
            .get("wpmixerCore.Decomposition_model.dwt.h1")
            .ok_or_else(|| {
                FrequencyError::new(
                    FrequencyErrorKind::IncompatibleCheckpoint,
                    "wpmixerCore.Decomposition_model.dwt.h1",
                    WPMIXER_ID,
                    "缺少 dwt.h1",
                )
            })?
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| tensor_err(WPMIXER_ID, "dwt.h1", e))?;
        let g0 = f32_buf
            .get("wpmixerCore.Decomposition_model.idwt.g0")
            .ok_or_else(|| {
                FrequencyError::new(
                    FrequencyErrorKind::IncompatibleCheckpoint,
                    "wpmixerCore.Decomposition_model.idwt.g0",
                    WPMIXER_ID,
                    "缺少 idwt.g0",
                )
            })?
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| tensor_err(WPMIXER_ID, "idwt.g0", e))?;
        let g1 = f32_buf
            .get("wpmixerCore.Decomposition_model.idwt.g1")
            .ok_or_else(|| {
                FrequencyError::new(
                    FrequencyErrorKind::IncompatibleCheckpoint,
                    "wpmixerCore.Decomposition_model.idwt.g1",
                    WPMIXER_ID,
                    "缺少 idwt.g1",
                )
            })?
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| tensor_err(WPMIXER_ID, "idwt.g1", e))?;

        let dwt = Dwt1dForward::from_buffers(h0, h1, cfg.level, WaveletMode::Zero)
            .map_err(|e| tensor_err(WPMIXER_ID, "dwt", e))?;
        let idwt = Dwt1dInverse::from_buffers(g0, g1, WaveletMode::Zero)
            .map_err(|e| tensor_err(WPMIXER_ID, "idwt", e))?;

        let ch = cfg.c_out;
        let dm = cfg.d_model;
        let mut patch_nums = Vec::with_capacity(in_w.len());
        let mut branches = Vec::with_capacity(in_w.len());
        for (i, (&in_seq, &pred_seq)) in in_w.iter().zip(pred_w.iter()).enumerate() {
            let bp = format!("wpmixerCore.resolutionBranch.{i}");
            let pn = Self::compute_patch_num(&cfg, in_seq)?;
            patch_nums.push(pn);
            let load_mixer = |m_name: &str| -> Result<MixerBlock, FrequencyError> {
                let mp = format!("{bp}.{m_name}");
                let tf = pn * cfg.tfactor;
                let df = dm * cfg.dfactor;
                Ok(MixerBlock {
                    t_w0: require_f32(
                        params,
                        &format!("{mp}.tMixer.layers.0.weight"),
                        &[tf, pn],
                        WPMIXER_ID,
                    )?,
                    t_b0: require_f32(
                        params,
                        &format!("{mp}.tMixer.layers.0.bias"),
                        &[tf],
                        WPMIXER_ID,
                    )?,
                    t_w3: require_f32(
                        params,
                        &format!("{mp}.tMixer.layers.3.weight"),
                        &[pn, tf],
                        WPMIXER_ID,
                    )?,
                    t_b3: require_f32(
                        params,
                        &format!("{mp}.tMixer.layers.3.bias"),
                        &[pn],
                        WPMIXER_ID,
                    )?,
                    norm1: load_bn2d(&format!("{mp}.norm1"), ch, params, f32_buf, i64_buf)?,
                    norm2: load_bn2d(&format!("{mp}.norm2"), ch, params, f32_buf, i64_buf)?,
                    e_w0: require_f32(
                        params,
                        &format!("{mp}.embeddingMixer.0.weight"),
                        &[df, dm],
                        WPMIXER_ID,
                    )?,
                    e_b0: require_f32(
                        params,
                        &format!("{mp}.embeddingMixer.0.bias"),
                        &[df],
                        WPMIXER_ID,
                    )?,
                    e_w3: require_f32(
                        params,
                        &format!("{mp}.embeddingMixer.3.weight"),
                        &[dm, df],
                        WPMIXER_ID,
                    )?,
                    e_b3: require_f32(
                        params,
                        &format!("{mp}.embeddingMixer.3.bias"),
                        &[dm],
                        WPMIXER_ID,
                    )?,
                })
            };
            branches.push(ResolutionBranch {
                patch_len: cfg.patch_len,
                patch_stride: cfg.stride,
                patch_num: pn,
                patch_norm: load_bn2d(&format!("{bp}.patch_norm"), ch, params, f32_buf, i64_buf)?,
                embed_w: require_f32(
                    params,
                    &format!("{bp}.patch_embedding_layer.weight"),
                    &[dm, cfg.patch_len],
                    WPMIXER_ID,
                )?,
                embed_b: require_f32(
                    params,
                    &format!("{bp}.patch_embedding_layer.bias"),
                    &[dm],
                    WPMIXER_ID,
                )?,
                mixer1: load_mixer("mixer1")?,
                mixer2: load_mixer("mixer2")?,
                norm: load_bn2d(&format!("{bp}.norm"), ch, params, f32_buf, i64_buf)?,
                head_w: require_f32(
                    params,
                    &format!("{bp}.head.1.weight"),
                    &[pred_seq, pn * dm],
                    WPMIXER_ID,
                )?,
                head_b: require_f32(
                    params,
                    &format!("{bp}.head.1.bias"),
                    &[pred_seq],
                    WPMIXER_ID,
                )?,
            });
        }

        Ok(Self {
            config: cfg,
            dwt,
            idwt,
            input_w_dim: in_w,
            pred_w_dim: pred_w,
            patch_nums,
            branches,
        })
    }

    pub fn named_parameters(&self) -> NamedTensors {
        let mut p = NamedTensors::new();
        let mut _f = NamedTensors::new();
        let mut _i = BTreeMap::new();
        self.collect_state(&mut p, &mut _f, &mut _i);
        p
    }

    pub fn f32_buffers(&self) -> NamedTensors {
        let mut _p = NamedTensors::new();
        let mut f = NamedTensors::new();
        let mut _i = BTreeMap::new();
        self.collect_state(&mut _p, &mut f, &mut _i);
        f
    }

    pub fn i64_buffers(&self) -> BTreeMap<String, i64> {
        let mut _p = NamedTensors::new();
        let mut _f = NamedTensors::new();
        let mut i = BTreeMap::new();
        self.collect_state(&mut _p, &mut _f, &mut i);
        i
    }

    fn collect_state(
        &self,
        params: &mut NamedTensors,
        f32_buf: &mut NamedTensors,
        i64_buf: &mut BTreeMap<String, i64>,
    ) {
        let dev = &Device::Cpu;
        f32_buf.insert(
            "wpmixerCore.Decomposition_model.dwt.h0".into(),
            Tensor::from_vec(self.dwt.h0.clone(), (1, 1, self.dwt.h0.len()), dev).expect("h0"),
        );
        f32_buf.insert(
            "wpmixerCore.Decomposition_model.dwt.h1".into(),
            Tensor::from_vec(self.dwt.h1.clone(), (1, 1, self.dwt.h1.len()), dev).expect("h1"),
        );
        f32_buf.insert(
            "wpmixerCore.Decomposition_model.idwt.g0".into(),
            Tensor::from_vec(self.idwt.g0.clone(), (1, 1, self.idwt.g0.len()), dev).expect("g0"),
        );
        f32_buf.insert(
            "wpmixerCore.Decomposition_model.idwt.g1".into(),
            Tensor::from_vec(self.idwt.g1.clone(), (1, 1, self.idwt.g1.len()), dev).expect("g1"),
        );
        for (i, br) in self.branches.iter().enumerate() {
            let bp = format!("wpmixerCore.resolutionBranch.{i}");
            insert_bn2d(
                &format!("{bp}.patch_norm"),
                &br.patch_norm,
                params,
                f32_buf,
                i64_buf,
            );
            params.insert(
                format!("{bp}.patch_embedding_layer.weight"),
                br.embed_w.clone(),
            );
            params.insert(
                format!("{bp}.patch_embedding_layer.bias"),
                br.embed_b.clone(),
            );
            for (m_name, mx) in [("mixer1", &br.mixer1), ("mixer2", &br.mixer2)] {
                let mp = format!("{bp}.{m_name}");
                params.insert(format!("{mp}.tMixer.layers.0.weight"), mx.t_w0.clone());
                params.insert(format!("{mp}.tMixer.layers.0.bias"), mx.t_b0.clone());
                params.insert(format!("{mp}.tMixer.layers.3.weight"), mx.t_w3.clone());
                params.insert(format!("{mp}.tMixer.layers.3.bias"), mx.t_b3.clone());
                insert_bn2d(&format!("{mp}.norm1"), &mx.norm1, params, f32_buf, i64_buf);
                insert_bn2d(&format!("{mp}.norm2"), &mx.norm2, params, f32_buf, i64_buf);
                params.insert(format!("{mp}.embeddingMixer.0.weight"), mx.e_w0.clone());
                params.insert(format!("{mp}.embeddingMixer.0.bias"), mx.e_b0.clone());
                params.insert(format!("{mp}.embeddingMixer.3.weight"), mx.e_w3.clone());
                params.insert(format!("{mp}.embeddingMixer.3.bias"), mx.e_b3.clone());
            }
            insert_bn2d(&format!("{bp}.norm"), &br.norm, params, f32_buf, i64_buf);
            params.insert(format!("{bp}.head.1.weight"), br.head_w.clone());
            params.insert(format!("{bp}.head.1.bias"), br.head_b.clone());
        }
    }

    pub fn forward(&mut self, x_enc: &Tensor, train: bool) -> Result<Tensor, FrequencyError> {
        self.config.check_task()?;
        let (batch, seq_len, channels) = x_enc
            .dims3()
            .map_err(|e| tensor_err(WPMIXER_ID, "x_enc", e))?;
        if seq_len != self.config.seq_len || channels != self.config.c_out {
            return Err(FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "x_enc",
                WPMIXER_ID,
                format!(
                    "WPMixer 输入形状不符：期望 [B, {}, {}]，实际 [{batch}, {seq_len}, {channels}]",
                    self.config.seq_len, self.config.c_out
                ),
            ));
        }
        let means = x_enc
            .mean_keepdim(1)
            .map(|t| t.detach())
            .map_err(|e| tensor_err(WPMIXER_ID, "means", e))?;
        let xc = x_enc
            .broadcast_sub(&means)
            .map_err(|e| tensor_err(WPMIXER_ID, "xc", e))?;
        // 保留 stdev 在计算图中，与上游非 detach 梯度行为一致。
        let stdev = var_along_dim(&xc, 1, false)
            .and_then(|v| v.affine(1.0, 1e-5))
            .and_then(|v| v.sqrt())
            .map_err(|e| tensor_err(WPMIXER_ID, "stdev", e))?;
        let xn = xc
            .broadcast_div(&stdev)
            .map_err(|e| tensor_err(WPMIXER_ID, "xn", e))?;

        let xt = xn
            .transpose(1, 2)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(WPMIXER_ID, "xt", e))?;
        let y = if self.config.no_decomposition {
            self.branches[0].forward(&xt, train)?
        } else {
            let (xa, xd) = self
                .dwt
                .forward(&xt)
                .map_err(|e| tensor_err(WPMIXER_ID, "dwt", e))?;
            let ya = self.branches[0].forward(&xa, train)?;
            let mut yd = Vec::with_capacity(xd.len());
            for (i, d) in xd.iter().enumerate() {
                yd.push(self.branches[i + 1].forward(d, train)?);
            }
            self.idwt
                .forward(&ya, &yd)
                .map_err(|e| tensor_err(WPMIXER_ID, "idwt", e))?
        };
        let yt = y
            .transpose(1, 2)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(WPMIXER_ID, "yt", e))?;
        let y_len = yt.dim(1).map_err(|e| tensor_err(WPMIXER_ID, "y_len", e))?;
        let pred = yt
            .narrow(1, y_len - self.config.pred_len, self.config.pred_len)
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(WPMIXER_ID, "pred", e))?;
        let stdev_b = stdev
            .broadcast_as((batch, self.config.pred_len, self.config.c_out))
            .map_err(|e| tensor_err(WPMIXER_ID, "stdev_b", e))?;
        let means_b = means
            .broadcast_as((batch, self.config.pred_len, self.config.c_out))
            .map_err(|e| tensor_err(WPMIXER_ID, "means_b", e))?;
        pred.mul(&stdev_b)
            .and_then(|t| t.add(&means_b))
            .map_err(|e| tensor_err(WPMIXER_ID, "denorm", e))
    }
}
