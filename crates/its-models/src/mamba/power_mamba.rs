//! `time_series:forecasting:PowerMamba`（双分支 Mamba、`RevIN` 与 `SeriesDecomp`，含 `include_pred=0/1`）。

use std::collections::{BTreeMap, BTreeSet};

use candle_core::{DType, Tensor};
use its_nn::mamba::{MambaBlock, MambaBlockConfig, SeriesDecomp};
use its_nn::revin::RevIN;
use its_nn::tensor_ops::linear_nd_f32;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    InitSpec, MambaError, MambaErrorKind, MambaModel, NamedTensors, POWER_MAMBA_ID,
    add_mamba_block_keys, auto_dt_rank, check_exact_keys, init_mamba_block_params,
    insert_mamba_block_params, load_mamba_block, require_f32, tensor_err,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PowerMambaConfig {
    pub seq_len: usize,
    pub pred_len: usize,
    pub enc_in: usize,
    pub c_out: usize,
    pub kernel_size: usize,
    pub n_embed: usize,
    pub d_state: usize,
    pub dconv: usize,
    pub e_fact: usize,
    pub dropout: f64,
    pub include_pred: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_dict: Option<BTreeMap<String, Vec<usize>>>,
}

impl PowerMambaConfig {
    pub fn effective_enc_in(&self) -> Result<usize, MambaError> {
        if self.include_pred == 1 {
            let map = self.project_dict.as_ref().ok_or_else(|| {
                MambaError::new(
                    MambaErrorKind::InvalidConfig,
                    "project_dict",
                    POWER_MAMBA_ID,
                    "include_pred=1 必须提供 project_dict",
                )
            })?;
            Ok(self.enc_in.saturating_add(map.len()))
        } else if self.include_pred == 0 {
            Ok(self.enc_in)
        } else {
            Err(MambaError::new(
                MambaErrorKind::InvalidConfig,
                "include_pred",
                POWER_MAMBA_ID,
                "include_pred 仅支持 0 或 1",
            ))
        }
    }

    pub fn validate(&self) -> Result<(), MambaError> {
        let eff = self.effective_enc_in()?;
        if self.seq_len == 0
            || self.pred_len == 0
            || self.pred_len > self.seq_len
            || eff == 0
            || self.c_out == 0
            || self.kernel_size == 0
            || self.kernel_size % 2 == 0
            || self.n_embed == 0
            || self.d_state == 0
            || self.dconv == 0
            || self.e_fact == 0
        {
            return Err(MambaError::new(
                MambaErrorKind::InvalidConfig,
                "config",
                POWER_MAMBA_ID,
                "PowerMamba 维度配置非法",
            ));
        }
        if !self.dropout.is_finite() || self.dropout != 0.0 {
            return Err(MambaError::new(
                MambaErrorKind::InvalidConfig,
                "dropout",
                POWER_MAMBA_ID,
                "当前 CPU 参考仅支持 dropout=0.0",
            ));
        }
        if self.include_pred == 1 {
            if self.enc_in != self.c_out {
                return Err(MambaError::new(
                    MambaErrorKind::InvalidConfig,
                    "enc_in",
                    POWER_MAMBA_ID,
                    "include_pred=1 时要求 enc_in 等于 c_out",
                ));
            }
            if let Some(map) = &self.project_dict {
                for (k, v) in map {
                    if v.len() != 2 || v[0] == 0 || v[1] == 0 {
                        return Err(MambaError::new(
                            MambaErrorKind::InvalidConfig,
                            k,
                            POWER_MAMBA_ID,
                            "project_dict 条目须为含两个 1-based 索引的数组",
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn mamba1_config(&self) -> MambaBlockConfig {
        MambaBlockConfig {
            d_model: self.n_embed,
            d_state: self.d_state,
            d_conv: self.dconv,
            expand: self.e_fact,
            dt_rank: auto_dt_rank(self.n_embed),
            conv_bias: true,
            bias: false,
        }
    }

    pub fn mamba2_config(&self) -> Result<MambaBlockConfig, MambaError> {
        let eff = self.effective_enc_in()?;
        Ok(MambaBlockConfig {
            d_model: eff,
            d_state: self.d_state,
            d_conv: self.dconv,
            expand: self.e_fact,
            dt_rank: auto_dt_rank(eff),
            conv_bias: true,
            bias: false,
        })
    }
}

pub struct PowerMambaIntermediates {
    pub revin_norm_out: Tensor,
    pub seasonal_init: Tensor,
    pub trend_init: Tensor,
    pub x_e: Tensor,
    pub x_m: Tensor,
    pub x_im: Tensor,
    pub output: Tensor,
}

#[derive(Clone, Debug)]
pub struct PowerMamba {
    pub config: PowerMambaConfig,
    pub effective_enc_in: usize,
    pub decomp: SeriesDecomp,
    pub revin_layer: RevIN,
    pub revin_layer_enc: RevIN,
    pub lin1_weight: Option<Tensor>,
    pub lin1_bias: Option<Tensor>,
    pub lin2_weight: Tensor,
    pub lin2_bias: Tensor,
    pub lin3_weight: Tensor,
    pub lin3_bias: Tensor,
    pub mamba1: MambaBlock,
    pub mamba2: MambaBlock,
}

impl PowerMamba {
    pub fn init(config: PowerMambaConfig, spec: &InitSpec, seed: u64) -> Result<Self, MambaError> {
        config.validate()?;
        spec.validate(POWER_MAMBA_ID)?;
        let eff = config.effective_enc_in()?;
        let mut params = NamedTensors::new();
        if config.include_pred == 1 {
            let in_len = 2 * (config.seq_len + config.pred_len);
            params.insert(
                "lin1.weight".into(),
                spec.gen_tensor(
                    seed,
                    "lin1.weight",
                    &[config.seq_len, in_len],
                    POWER_MAMBA_ID,
                )?,
            );
            params.insert(
                "lin1.bias".into(),
                spec.gen_tensor(seed, "lin1.bias", &[config.seq_len], POWER_MAMBA_ID)?,
            );
        }
        for prefix in ["revin_layer", "revin_layer_enc"] {
            let wk = format!("{prefix}.affine_weight");
            let bk = format!("{prefix}.affine_bias");
            params.insert(
                wk.clone(),
                spec.gen_tensor(seed, &wk, &[eff], POWER_MAMBA_ID)?,
            );
            params.insert(
                bk.clone(),
                spec.gen_tensor(seed, &bk, &[eff], POWER_MAMBA_ID)?,
            );
        }
        params.insert(
            "lin2.weight".into(),
            spec.gen_tensor(
                seed,
                "lin2.weight",
                &[config.n_embed, 2 * config.seq_len],
                POWER_MAMBA_ID,
            )?,
        );
        params.insert(
            "lin2.bias".into(),
            spec.gen_tensor(seed, "lin2.bias", &[config.n_embed], POWER_MAMBA_ID)?,
        );
        params.insert(
            "lin3.weight".into(),
            spec.gen_tensor(
                seed,
                "lin3.weight",
                &[config.pred_len, 4 * config.n_embed],
                POWER_MAMBA_ID,
            )?,
        );
        params.insert(
            "lin3.bias".into(),
            spec.gen_tensor(seed, "lin3.bias", &[config.pred_len], POWER_MAMBA_ID)?,
        );
        init_mamba_block_params(
            spec,
            seed,
            "mamba1",
            &config.mamba1_config(),
            &mut params,
            POWER_MAMBA_ID,
        )?;
        init_mamba_block_params(
            spec,
            seed,
            "mamba2",
            &config.mamba2_config()?,
            &mut params,
            POWER_MAMBA_ID,
        )?;
        Self::from_state(config, &params)
    }

    pub fn from_state(config: PowerMambaConfig, params: &NamedTensors) -> Result<Self, MambaError> {
        config.validate()?;
        let eff = config.effective_enc_in()?;
        let m1_cfg = config.mamba1_config();
        let m2_cfg = config.mamba2_config()?;
        let mut expected = BTreeSet::new();
        if config.include_pred == 1 {
            expected.insert("lin1.weight".into());
            expected.insert("lin1.bias".into());
        }
        for prefix in ["revin_layer", "revin_layer_enc"] {
            expected.insert(format!("{prefix}.affine_weight"));
            expected.insert(format!("{prefix}.affine_bias"));
        }
        expected.insert("lin2.weight".into());
        expected.insert("lin2.bias".into());
        expected.insert("lin3.weight".into());
        expected.insert("lin3.bias".into());
        add_mamba_block_keys("mamba1", &m1_cfg, &mut expected);
        add_mamba_block_keys("mamba2", &m2_cfg, &mut expected);
        check_exact_keys(params, &expected, POWER_MAMBA_ID)?;

        let (lin1_weight, lin1_bias) = if config.include_pred == 1 {
            let in_len = 2 * (config.seq_len + config.pred_len);
            (
                Some(require_f32(
                    params,
                    "lin1.weight",
                    &[config.seq_len, in_len],
                    POWER_MAMBA_ID,
                )?),
                Some(require_f32(
                    params,
                    "lin1.bias",
                    &[config.seq_len],
                    POWER_MAMBA_ID,
                )?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            effective_enc_in: eff,
            decomp: SeriesDecomp {
                kernel_size: config.kernel_size,
            },
            revin_layer: RevIN {
                num_features: eff,
                eps: 1e-5,
                subtract_last: false,
                affine_weight: Some(require_f32(
                    params,
                    "revin_layer.affine_weight",
                    &[eff],
                    POWER_MAMBA_ID,
                )?),
                affine_bias: Some(require_f32(
                    params,
                    "revin_layer.affine_bias",
                    &[eff],
                    POWER_MAMBA_ID,
                )?),
            },
            revin_layer_enc: RevIN {
                num_features: eff,
                eps: 1e-5,
                subtract_last: false,
                affine_weight: Some(require_f32(
                    params,
                    "revin_layer_enc.affine_weight",
                    &[eff],
                    POWER_MAMBA_ID,
                )?),
                affine_bias: Some(require_f32(
                    params,
                    "revin_layer_enc.affine_bias",
                    &[eff],
                    POWER_MAMBA_ID,
                )?),
            },
            lin1_weight,
            lin1_bias,
            lin2_weight: require_f32(
                params,
                "lin2.weight",
                &[config.n_embed, 2 * config.seq_len],
                POWER_MAMBA_ID,
            )?,
            lin2_bias: require_f32(params, "lin2.bias", &[config.n_embed], POWER_MAMBA_ID)?,
            lin3_weight: require_f32(
                params,
                "lin3.weight",
                &[config.pred_len, 4 * config.n_embed],
                POWER_MAMBA_ID,
            )?,
            lin3_bias: require_f32(params, "lin3.bias", &[config.pred_len], POWER_MAMBA_ID)?,
            mamba1: load_mamba_block("mamba1", &m1_cfg, params, POWER_MAMBA_ID)?,
            mamba2: load_mamba_block("mamba2", &m2_cfg, params, POWER_MAMBA_ID)?,
            config,
        })
    }

    fn apply_include_pred(&self, x: &Tensor) -> Result<Tensor, MambaError> {
        let (_batch, seq_len, channels) = x
            .dims3()
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "include_pred_x", e))?;
        if seq_len != self.config.seq_len {
            return Err(MambaError::new(
                MambaErrorKind::InvalidInput,
                "seq_len",
                POWER_MAMBA_ID,
                "include_pred 输入序列长度不符",
            ));
        }
        let proj = self.config.project_dict.as_ref().ok_or_else(|| {
            MambaError::new(
                MambaErrorKind::InvalidConfig,
                "project_dict",
                POWER_MAMBA_ID,
                "缺少 project_dict",
            )
        })?;
        let keep_cols = self.config.c_out + proj.len();
        if channels < keep_cols {
            return Err(MambaError::new(
                MambaErrorKind::InvalidInput,
                "channels",
                POWER_MAMBA_ID,
                "include_pred 输入通道数不足",
            ));
        }
        let tail = x
            .narrow(1, seq_len - self.config.pred_len, self.config.pred_len)
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "include_pred_tail", e))?;
        let x_pred = Tensor::cat(&[x, &tail], 1)
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "include_pred_cat", e))?;
        let total_len = seq_len + self.config.pred_len;
        let mut cols = Vec::with_capacity(channels);
        for c in 0..channels {
            cols.push(
                x_pred
                    .narrow(2, c, 1)
                    .map_err(|e| tensor_err(POWER_MAMBA_ID, "include_pred_col", e))?,
            );
        }
        let mut k = 0usize;
        for (key, value) in proj {
            k += 1;
            let proj_to = value[0] - 1;
            let proj_from = value[1] - 1;
            if proj_to >= channels || proj_from + self.config.pred_len > channels {
                return Err(MambaError::new(
                    MambaErrorKind::InvalidInput,
                    key,
                    POWER_MAMBA_ID,
                    "project_dict 索引超出输入通道边界",
                ));
            }
            let target_col = channels
                .checked_sub(self.config.c_out + k - 1)
                .ok_or_else(|| {
                    MambaError::new(
                        MambaErrorKind::InvalidInput,
                        key,
                        POWER_MAMBA_ID,
                        "project_dict 目标列计算下溢",
                    )
                })?;
            let last_step = x
                .narrow(1, seq_len - 1, 1)
                .map_err(|e| tensor_err(POWER_MAMBA_ID, "include_pred_last", e))?;
            let mut ext_parts = Vec::with_capacity(self.config.pred_len);
            for p in 0..self.config.pred_len {
                ext_parts.push(
                    last_step
                        .narrow(2, proj_from + p, 1)
                        .map_err(|e| tensor_err(POWER_MAMBA_ID, "include_pred_ext_part", e))?,
                );
            }
            let ext_refs: Vec<&Tensor> = ext_parts.iter().collect();
            let ext_seq = Tensor::cat(&ext_refs, 1)
                .map_err(|e| tensor_err(POWER_MAMBA_ID, "include_pred_ext", e))?;
            let old_head = cols[proj_to]
                .narrow(1, 0, seq_len)
                .map_err(|e| tensor_err(POWER_MAMBA_ID, "include_pred_head", e))?;
            cols[proj_to] = Tensor::cat(&[&old_head, &ext_seq], 1)
                .map_err(|e| tensor_err(POWER_MAMBA_ID, "include_pred_update_proj", e))?;
            let target_head = cols[proj_to]
                .narrow(1, total_len - seq_len, seq_len)
                .map_err(|e| tensor_err(POWER_MAMBA_ID, "include_pred_target_head", e))?;
            cols[target_col] = Tensor::cat(&[&target_head, &ext_seq], 1)
                .map_err(|e| tensor_err(POWER_MAMBA_ID, "include_pred_update_target", e))?;
        }
        let start_col = channels - keep_cols;
        let kept_refs: Vec<&Tensor> = cols[start_col..].iter().collect();
        let x_ext =
            Tensor::cat(&kept_refs, 2).map_err(|e| tensor_err(POWER_MAMBA_ID, "x_ext", e))?;
        let (x_n, stats) = self
            .revin_layer_enc
            .norm(&x_ext)
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "revin_enc_norm", e))?;
        let (s_init, t_init) = self
            .decomp
            .forward(&x_n)
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "decomp_enc", e))?;
        let cat = Tensor::cat(&[&s_init, &t_init], 1)
            .and_then(|t| t.permute((0, 2, 1)))
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "cat_enc", e))?;
        let lin1_w = self.lin1_weight.as_ref().ok_or_else(|| {
            MambaError::new(
                MambaErrorKind::InvalidConfig,
                "lin1.weight",
                POWER_MAMBA_ID,
                "缺少 lin1.weight",
            )
        })?;
        let h = linear_nd_f32(&cat, lin1_w, self.lin1_bias.as_ref())
            .and_then(|t| t.permute((0, 2, 1)))
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "lin1", e))?;
        self.revin_layer_enc
            .denorm(&h, &stats)
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "revin_enc_denorm", e))
    }

    pub fn forward_detailed_with_revin(
        &self,
        x: &Tensor,
        revin_override: Option<&RevIN>,
    ) -> Result<PowerMambaIntermediates, MambaError> {
        let x_in = if self.config.include_pred == 1 {
            self.apply_include_pred(x)?
        } else {
            let (_, seq_len, channels) =
                x.dims3().map_err(|e| tensor_err(POWER_MAMBA_ID, "x", e))?;
            if seq_len != self.config.seq_len || channels != self.effective_enc_in {
                return Err(MambaError::new(
                    MambaErrorKind::InvalidInput,
                    "x",
                    POWER_MAMBA_ID,
                    "输入窗口形状与配置不符",
                ));
            }
            x.clone()
        };
        let revin = revin_override.unwrap_or(&self.revin_layer);
        let (revin_norm_out, stats) = revin
            .norm(&x_in)
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "revin_norm", e))?;
        let (seasonal_init, trend_init) = self
            .decomp
            .forward(&revin_norm_out)
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "decomp", e))?;
        let x_cat = Tensor::cat(&[&seasonal_init, &trend_init], 1)
            .and_then(|t| t.permute((0, 2, 1)))
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "cat_st", e))?;
        let x_e = linear_nd_f32(&x_cat, &self.lin2_weight, Some(&self.lin2_bias))
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "lin2", e))?;
        let x_m = self
            .mamba1
            .forward(&x_e)
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "mamba1", e))?;
        let x_e_t = x_e
            .permute((0, 2, 1))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "x_e_t", e))?;
        let x_im = self
            .mamba2
            .forward(&x_e_t)
            .and_then(|t| t.permute((0, 2, 1)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "mamba2", e))?;
        let sum_m = x_m
            .add(&x_im)
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "sum_m", e))?;
        let fused = Tensor::cat(&[&x_im, &x_m, &sum_m, &x_e], 2)
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "fuse", e))?;
        let proj = linear_nd_f32(&fused, &self.lin3_weight, Some(&self.lin3_bias))
            .and_then(|t| t.permute((0, 2, 1)))
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "lin3", e))?;
        let output = revin
            .denorm(&proj, &stats)
            .map_err(|e| tensor_err(POWER_MAMBA_ID, "revin_denorm", e))?;
        if output.dtype() != DType::F32 {
            return Err(MambaError::new(
                MambaErrorKind::Tensor,
                "output",
                POWER_MAMBA_ID,
                "输出类型非 F32",
            ));
        }
        Ok(PowerMambaIntermediates {
            revin_norm_out,
            seasonal_init,
            trend_init,
            x_e,
            x_m,
            x_im,
            output,
        })
    }
}

impl MambaModel for PowerMamba {
    fn id(&self) -> &'static str {
        POWER_MAMBA_ID
    }

    fn task(&self) -> &str {
        "long_term_forecast"
    }

    fn input_channels(&self) -> usize {
        self.effective_enc_in
    }

    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        if let (Some(w), Some(b)) = (&self.lin1_weight, &self.lin1_bias) {
            out.insert("lin1.weight".into(), w.clone());
            out.insert("lin1.bias".into(), b.clone());
        }
        if let (Some(w), Some(b)) = (
            &self.revin_layer.affine_weight,
            &self.revin_layer.affine_bias,
        ) {
            out.insert("revin_layer.affine_weight".into(), w.clone());
            out.insert("revin_layer.affine_bias".into(), b.clone());
        }
        if let (Some(w), Some(b)) = (
            &self.revin_layer_enc.affine_weight,
            &self.revin_layer_enc.affine_bias,
        ) {
            out.insert("revin_layer_enc.affine_weight".into(), w.clone());
            out.insert("revin_layer_enc.affine_bias".into(), b.clone());
        }
        out.insert("lin2.weight".into(), self.lin2_weight.clone());
        out.insert("lin2.bias".into(), self.lin2_bias.clone());
        out.insert("lin3.weight".into(), self.lin3_weight.clone());
        out.insert("lin3.bias".into(), self.lin3_bias.clone());
        insert_mamba_block_params("mamba1", &self.mamba1, &mut out);
        insert_mamba_block_params("mamba2", &self.mamba2, &mut out);
        out
    }

    fn f32_buffers(&self) -> NamedTensors {
        NamedTensors::new()
    }

    fn config_json(&self) -> Result<Value, MambaError> {
        serde_json::to_value(&self.config).map_err(|_| {
            MambaError::new(
                MambaErrorKind::InvalidConfig,
                "config",
                POWER_MAMBA_ID,
                "PowerMamba 配置序列化失败",
            )
        })
    }

    fn forward_default(&self, x: &Tensor, _x_mark: Option<&Tensor>) -> Result<Tensor, MambaError> {
        Ok(self.forward_detailed_with_revin(x, None)?.output)
    }
}
