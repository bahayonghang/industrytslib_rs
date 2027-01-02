//! FutureCV 条件世界模型族（#26，4.0.1-cpu-9）共享训练底座与参考运行器助手。

use std::collections::BTreeMap;

use candle_core::{DType, Device, Tensor, Var};
use its_models::future_cv_world::shared::{
    LightweightMoEBlock, MambaBlock, default_mamba_block_cfg,
};
use its_models::future_cv_world::{
    FutureCvInitSpec, FutureCvWorldError, FutureCvWorldErrorKind, NamedTensors, wrap_leaf_vars,
};
use serde_json::{Map, Value, json};

use crate::mamba::{c_err, tensor_l2_f64, tensor_to_json};

pub mod cond_mamba_moe;
pub mod direct_fusion;
pub mod inverted;
pub mod mamba_cross_attn;
pub mod paper_aligned;
pub mod reference;

pub fn fcv_c_err(origin: &str, field: &str, e: candle_core::Error) -> FutureCvWorldError {
    c_err(origin, field, e).into()
}

pub fn parse_init_spec(
    inputs: &Value,
    origin: &str,
) -> Result<FutureCvInitSpec, FutureCvWorldError> {
    match inputs.get("init_spec") {
        Some(v) => {
            let spec: FutureCvInitSpec = serde_json::from_value(v.clone()).map_err(|_| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "init_spec",
                    origin,
                    "init_spec 字段类型无效或含未知字段",
                )
            })?;
            spec.validate(origin)?;
            Ok(spec)
        }
        None => Ok(FutureCvInitSpec::default()),
    }
}

/// 精确对齐 `tools/reference/future_cv_world.py::_multichannel`（含 `+ 0.25 * (c + 1)` 偏置）。
pub fn fcv_multichannel(series: &[f64], channels: usize, seed_offset: f64) -> Vec<Vec<f32>> {
    let mut rows = Vec::with_capacity(series.len());
    for (t, &v) in series.iter().enumerate() {
        let mut row = Vec::with_capacity(channels);
        for c in 0..channels {
            let phase = 0.31 * ((c + 1) as f64) * (t as f64) + seed_offset + 0.17 * (c as f64);
            let val = v * (0.85 + 0.15 * (c as f64)) + 0.18 * phase.sin() + 0.25 * ((c + 1) as f64);
            row.push(val as f32);
        }
        rows.push(row);
    }
    rows
}

pub struct FcvWindows {
    pub x_hists: Vec<Vec<Vec<f32>>>,
    pub q_ctxs: Vec<Vec<f32>>,
    pub f_cvs: Vec<Vec<Vec<f32>>>,
    pub y_bases: Vec<Vec<Vec<f32>>>,
    pub y_hists: Vec<Vec<Vec<f32>>>,
    pub y_mains: Vec<Vec<Vec<f32>>>,
}

/// 精确对齐 `tools/reference/future_cv_world.py::_build_fcv_windows`。
#[allow(clippy::too_many_arguments)]
pub fn build_fcv_windows(
    series: &[f64],
    seq_len: usize,
    pred_len: usize,
    label_len: usize,
    n_hist: usize,
    n_cv: usize,
    n_quality: usize,
    c_out: usize,
    seed_offset: f64,
    origin: &str,
) -> Result<FcvWindows, FutureCvWorldError> {
    if seq_len == 0
        || pred_len == 0
        || label_len == 0
        || label_len > seq_len
        || n_hist == 0
        || n_cv == 0
        || n_cv > n_hist
        || c_out == 0
        || c_out > n_hist
    {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "windows",
            origin,
            "FutureCV 窗口维度配置非法",
        ));
    }
    let Some(win_len) = seq_len.checked_add(pred_len) else {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "windows",
            origin,
            "窗口总长度溢出",
        ));
    };
    let mc = fcv_multichannel(series, n_hist, seed_offset);
    if mc.len() < win_len {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "values",
            origin,
            "输入序列长度不足以切分训练窗口",
        ));
    }
    let count = mc.len() - win_len + 1;
    let out_start = n_hist - c_out;
    let mut x_hists = Vec::with_capacity(count);
    let mut q_ctxs = Vec::with_capacity(count);
    let mut f_cvs = Vec::with_capacity(count);
    let mut y_bases = Vec::with_capacity(count);
    let mut y_hists = Vec::with_capacity(count);
    let mut y_mains = Vec::with_capacity(count);

    for i in 0..count {
        let hist_win = &mc[i..i + seq_len];
        let fut_win = &mc[i + seq_len..i + win_len];

        x_hists.push(hist_win.to_vec());
        f_cvs.push(
            fut_win
                .iter()
                .map(|row| row[..n_cv].to_vec())
                .collect::<Vec<_>>(),
        );

        let mut q_row = Vec::with_capacity(n_quality);
        for j in 0..n_quality {
            let col = j % n_hist;
            let mean_v = hist_win.iter().map(|r| r[col] as f64).sum::<f64>() / (seq_len as f64);
            if j == 0 {
                q_row.push(mean_v as f32);
            } else if j == 1 {
                let half = (seq_len / 2).max(1);
                let tail_len = (seq_len - half).max(1);
                let m_tail =
                    hist_win[half..].iter().map(|r| r[col] as f64).sum::<f64>() / (tail_len as f64);
                let m_head =
                    hist_win[..half].iter().map(|r| r[col] as f64).sum::<f64>() / (half as f64);
                q_row.push((m_tail - m_head) as f32);
            } else {
                let var = hist_win
                    .iter()
                    .map(|r| {
                        let d = (r[col] as f64) - mean_v;
                        d * d
                    })
                    .sum::<f64>()
                    / (seq_len as f64);
                q_row.push(var.sqrt() as f32);
            }
        }
        q_ctxs.push(q_row);

        let last_out = hist_win[seq_len - 1][out_start..out_start + c_out].to_vec();
        y_bases.push(vec![last_out; pred_len]);
        y_hists.push(
            hist_win[seq_len - label_len..]
                .iter()
                .map(|row| row[out_start..out_start + c_out].to_vec())
                .collect::<Vec<_>>(),
        );
        y_mains.push(
            fut_win
                .iter()
                .map(|row| row[out_start..out_start + c_out].to_vec())
                .collect::<Vec<_>>(),
        );
    }

    Ok(FcvWindows {
        x_hists,
        q_ctxs,
        f_cvs,
        y_bases,
        y_hists,
        y_mains,
    })
}

/// 精确对齐 `tools/reference/future_cv_world.py::_make_quality_targets`。
pub fn make_quality_targets(
    y_mains: &[Vec<Vec<f32>>],
    mode: &str,
    quality_horizon_steps: usize,
    origin: &str,
) -> Result<Vec<Vec<Vec<f32>>>, FutureCvWorldError> {
    let mut out = Vec::with_capacity(y_mains.len());
    match mode {
        "alias_last_channel" => {
            for w in y_mains {
                let mut rows = Vec::with_capacity(w.len());
                for row in w {
                    let last = *row.last().ok_or_else(|| {
                        FutureCvWorldError::new(
                            FutureCvWorldErrorKind::InvalidInput,
                            "y_mains",
                            origin,
                            "主目标窗口包含空行",
                        )
                    })?;
                    rows.push(vec![last]);
                }
                out.push(rows);
            }
            Ok(out)
        }
        "scaled_shift" => {
            for w in y_mains {
                let mut rows = Vec::with_capacity(w.len());
                for row in w {
                    let last = *row.last().ok_or_else(|| {
                        FutureCvWorldError::new(
                            FutureCvWorldErrorKind::InvalidInput,
                            "y_mains",
                            origin,
                            "主目标窗口包含空行",
                        )
                    })?;
                    rows.push(vec![((last as f64) * 0.6 + 0.15) as f32]);
                }
                out.push(rows);
            }
            Ok(out)
        }
        "chunk_mean_shift" => {
            if quality_horizon_steps == 0 {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "quality_horizon_steps",
                    origin,
                    "quality_horizon_steps 必须为正整数",
                ));
            }
            for w in y_mains {
                if w.is_empty() {
                    return Err(FutureCvWorldError::new(
                        FutureCvWorldErrorKind::InvalidInput,
                        "y_mains",
                        origin,
                        "主目标窗口不能为空",
                    ));
                }
                let step = (w.len() / quality_horizon_steps).max(1);
                let mut rows = Vec::with_capacity(quality_horizon_steps);
                for k in 0..quality_horizon_steps {
                    let start = k.saturating_mul(step);
                    let end = if k + 1 < quality_horizon_steps {
                        (k + 1).saturating_mul(step).min(w.len())
                    } else {
                        w.len()
                    };
                    if start >= end {
                        return Err(FutureCvWorldError::new(
                            FutureCvWorldErrorKind::InvalidConfig,
                            "quality_horizon_steps",
                            origin,
                            "质量步数切片超出主目标长度",
                        ));
                    }
                    let chunk = &w[start..end];
                    let mut sum = 0.0_f64;
                    for r in chunk {
                        let last = *r.last().ok_or_else(|| {
                            FutureCvWorldError::new(
                                FutureCvWorldErrorKind::InvalidInput,
                                "y_mains",
                                origin,
                                "主目标窗口包含空行",
                            )
                        })?;
                        sum += last as f64;
                    }
                    let mean_v = sum / (chunk.len() as f64);
                    rows.push(vec![(mean_v * 0.6 + 0.15) as f32]);
                }
                out.push(rows);
            }
            Ok(out)
        }
        _ => Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "quality_target_mode",
            origin,
            "未知质量目标模式",
        )),
    }
}

pub fn check_indices(
    indices: &[usize],
    win_count: usize,
    field: &str,
    origin: &str,
) -> Result<(), FutureCvWorldError> {
    if indices.is_empty() || indices.iter().any(|&i| i >= win_count) {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            field,
            origin,
            "窗口索引为空或越界",
        ));
    }
    Ok(())
}

pub fn slice_batch_3d(
    windows: &[Vec<Vec<f32>>],
    indices: &[usize],
    rows: usize,
    cols: usize,
    field: &str,
    origin: &str,
) -> Result<Tensor, FutureCvWorldError> {
    let cap = indices
        .len()
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(cols))
        .ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                field,
                origin,
                "批次张量元素数溢出",
            )
        })?;
    let mut flat = Vec::with_capacity(cap);
    for &idx in indices {
        let win = windows.get(idx).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                field,
                origin,
                "窗口索引越界",
            )
        })?;
        if win.len() != rows {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                field,
                origin,
                "窗口时间步长度与配置不符",
            ));
        }
        for step in win {
            if step.len() != cols {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidInput,
                    field,
                    origin,
                    "窗口通道宽与配置不符",
                ));
            }
            flat.extend_from_slice(step);
        }
    }
    Tensor::from_vec(flat, (indices.len(), rows, cols), &Device::Cpu)
        .map_err(|e| fcv_c_err(origin, field, e))
}

pub fn slice_batch_2d(
    windows: &[Vec<f32>],
    indices: &[usize],
    cols: usize,
    field: &str,
    origin: &str,
) -> Result<Tensor, FutureCvWorldError> {
    let cap = indices.len().checked_mul(cols).ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            field,
            origin,
            "二维批次张量元素数溢出",
        )
    })?;
    let mut flat = Vec::with_capacity(cap);
    for &idx in indices {
        let row = windows.get(idx).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                field,
                origin,
                "窗口索引越界",
            )
        })?;
        if row.len() != cols {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                field,
                origin,
                "低频上下文通道宽与配置不符",
            ));
        }
        flat.extend_from_slice(row);
    }
    Tensor::from_vec(flat, (indices.len(), cols), &Device::Cpu)
        .map_err(|e| fcv_c_err(origin, field, e))
}

/// 面向自持有叶子 `Var` 参数的原生 Adam 优化器（支持自定义 `adam_eps`，含严格长度与步数饱和保护）。
pub struct FcvNamedAdam {
    keys: Vec<String>,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    steps: Vec<u64>,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
}

impl FcvNamedAdam {
    pub fn with_eps(
        params: &NamedTensors,
        lr: f64,
        eps: f64,
        origin: &str,
    ) -> Result<Self, FutureCvWorldError> {
        if !lr.is_finite() || lr <= 0.0 {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "lr",
                origin,
                "Adam 学习率须为正有限浮点数",
            ));
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "adam_eps",
                origin,
                "Adam eps 须为正有限浮点数",
            ));
        }
        let mut keys = Vec::with_capacity(params.len());
        let mut m = Vec::with_capacity(params.len());
        let mut v = Vec::with_capacity(params.len());
        for (k, t) in params {
            keys.push(k.clone());
            m.push(vec![0.0_f32; t.elem_count()]);
            v.push(vec![0.0_f32; t.elem_count()]);
        }
        let n = keys.len();
        Ok(Self {
            keys,
            m,
            v,
            steps: vec![0; n],
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps,
        })
    }

    pub fn grad_l2_map(
        &self,
        params: &NamedTensors,
        grads: &candle_core::backprop::GradStore,
        origin: &str,
    ) -> Result<Map<String, Value>, FutureCvWorldError> {
        let mut out = Map::new();
        for k in &self.keys {
            let p = params.get(k).ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::IncompatibleCheckpoint,
                    k.clone(),
                    origin,
                    "缺少参数键",
                )
            })?;
            let norm = match grads.get(p) {
                Some(g) => tensor_l2_f64(g, origin, k).map_err(FutureCvWorldError::from)?,
                None => 0.0,
            };
            let n = serde_json::Number::from_f64(norm).ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::Tensor,
                    k.clone(),
                    origin,
                    "梯度 L2 非有限值",
                )
            })?;
            out.insert(k.clone(), Value::Number(n));
        }
        Ok(out)
    }

    pub fn param_l2_map(
        &self,
        params: &NamedTensors,
        origin: &str,
    ) -> Result<Map<String, Value>, FutureCvWorldError> {
        let mut out = Map::new();
        for k in &self.keys {
            let p = params.get(k).ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::IncompatibleCheckpoint,
                    k.clone(),
                    origin,
                    "缺少参数键",
                )
            })?;
            let norm = tensor_l2_f64(p, origin, k).map_err(FutureCvWorldError::from)?;
            let n = serde_json::Number::from_f64(norm).ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::Tensor,
                    k.clone(),
                    origin,
                    "参数 L2 非有限值",
                )
            })?;
            out.insert(k.clone(), Value::Number(n));
        }
        Ok(out)
    }

    pub fn step_named(
        &mut self,
        params: &NamedTensors,
        grads: &candle_core::backprop::GradStore,
        origin: &str,
    ) -> Result<NamedTensors, FutureCvWorldError> {
        let mut updated = NamedTensors::new();
        for (idx, k) in self.keys.iter().enumerate() {
            let p = params.get(k).ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::IncompatibleCheckpoint,
                    k.clone(),
                    origin,
                    "缺少参数键",
                )
            })?;
            if self.m[idx].len() != p.elem_count() || self.v[idx].len() != p.elem_count() {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidInput,
                    k.clone(),
                    origin,
                    "参数与优化器状态元素数不匹配",
                ));
            }
            let Some(g_tensor) = grads.get(p) else {
                let copy = p.detach().copy().map_err(|e| fcv_c_err(origin, k, e))?;
                updated.insert(k.clone(), copy);
                continue;
            };
            let shape = p.dims().to_vec();
            let g_vals = g_tensor
                .detach()
                .contiguous()
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| fcv_c_err(origin, k, e))?;
            let mut p_vals = p
                .detach()
                .contiguous()
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| fcv_c_err(origin, k, e))?;
            if g_vals.len() != p_vals.len()
                || self.m[idx].len() != p_vals.len()
                || self.v[idx].len() != p_vals.len()
            {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidInput,
                    k.clone(),
                    origin,
                    "参数、梯度或优化器状态元素数不匹配",
                ));
            }
            self.steps[idx] = self.steps[idx].saturating_add(1);
            let bc1 = 1.0_f64 - self.beta1.powi(self.steps[idx].min(i32::MAX as u64) as i32);
            let bc2 = 1.0_f64 - self.beta2.powi(self.steps[idx].min(i32::MAX as u64) as i32);
            for j in 0..p_vals.len() {
                let g = g_vals[j];
                if !g.is_finite() {
                    return Err(FutureCvWorldError::new(
                        FutureCvWorldErrorKind::Tensor,
                        k.clone(),
                        origin,
                        "参数梯度含非有限值",
                    ));
                }
                let m_new = (self.beta1 as f32) * self.m[idx][j] + (1.0 - self.beta1 as f32) * g;
                let v_new =
                    (self.beta2 as f32) * self.v[idx][j] + (1.0 - self.beta2 as f32) * g * g;
                self.m[idx][j] = m_new;
                self.v[idx][j] = v_new;
                let step_size = self.lr / bc1;
                let denom = ((v_new as f64) / bc2).sqrt() + self.eps;
                let next_v = (p_vals[j] as f64) - step_size * ((m_new as f64) / denom);
                if !next_v.is_finite() {
                    return Err(FutureCvWorldError::new(
                        FutureCvWorldErrorKind::Tensor,
                        k.clone(),
                        origin,
                        "Adam 更新后出现非有限值",
                    ));
                }
                p_vals[j] = next_v as f32;
            }
            let new_t = Tensor::from_vec(p_vals, shape.as_slice(), &Device::Cpu)
                .map_err(|e| fcv_c_err(origin, k, e))?;
            updated.insert(k.clone(), new_t);
        }
        Ok(updated)
    }
}

/// 公共方案 A Mamba 整段与分块前向/状态/反向一致性验证（精确对齐 `future_cv_world.py::_check_mamba_scan_chunk`）。
pub fn check_mamba_scan_chunk(
    mamba: &MambaBlock,
    x: &Tensor,
    split_at: usize,
    origin: &str,
) -> Result<Map<String, Value>, FutureCvWorldError> {
    let (batch, seq_len, _) = x.dims3().map_err(|e| fcv_c_err(origin, "scan_x", e))?;
    if split_at == 0 || split_at >= seq_len {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "split_at",
            origin,
            "分块切分点越界",
        ));
    }
    let di = mamba
        .cfg
        .d_inner()
        .map_err(|e| fcv_c_err(origin, "mamba", e))?;
    let d_conv = mamba.cfg.d_conv;
    let d_state = mamba.cfg.d_state;
    let mcfg = default_mamba_block_cfg(
        mamba.cfg.d_model,
        mamba.cfg.d_state,
        mamba.cfg.d_conv,
        mamba.cfg.expand,
    );

    let mut base_params = NamedTensors::new();
    base_params.insert("in_proj.weight".into(), mamba.in_proj_weight.clone());
    if let Some(b) = &mamba.in_proj_bias {
        base_params.insert("in_proj.bias".into(), b.clone());
    }
    base_params.insert("conv1d.weight".into(), mamba.conv1d_weight.clone());
    if let Some(b) = &mamba.conv1d_bias {
        base_params.insert("conv1d.bias".into(), b.clone());
    }
    base_params.insert("x_proj.weight".into(), mamba.x_proj_weight.clone());
    base_params.insert("dt_proj.weight".into(), mamba.dt_proj_weight.clone());
    base_params.insert("dt_proj.bias".into(), mamba.dt_proj_bias.clone());
    base_params.insert("A_log".into(), mamba.a_log.clone());
    base_params.insert("D".into(), mamba.d_skip.clone());
    base_params.insert("out_proj.weight".into(), mamba.out_proj_weight.clone());
    if let Some(b) = &mamba.out_proj_bias {
        base_params.insert("out_proj.bias".into(), b.clone());
    }

    let build_var_mamba = |vars: &NamedTensors| -> Result<MambaBlock, FutureCvWorldError> {
        let get = |k: &str| -> Result<Tensor, FutureCvWorldError> {
            vars.get(k).cloned().ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::IncompatibleCheckpoint,
                    k,
                    origin,
                    "缺少 Mamba 参数键",
                )
            })
        };
        Ok(MambaBlock {
            cfg: mcfg.clone(),
            in_proj_weight: get("in_proj.weight")?,
            in_proj_bias: vars.get("in_proj.bias").cloned(),
            conv1d_weight: get("conv1d.weight")?,
            conv1d_bias: vars.get("conv1d.bias").cloned(),
            x_proj_weight: get("x_proj.weight")?,
            dt_proj_weight: get("dt_proj.weight")?,
            dt_proj_bias: get("dt_proj.bias")?,
            a_log: get("A_log")?,
            d_skip: get("D")?,
            out_proj_weight: get("out_proj.weight")?,
            out_proj_bias: vars.get("out_proj.bias").cloned(),
        })
    };

    let grad_map = |vars: &NamedTensors,
                    grads: &candle_core::backprop::GradStore|
     -> Result<Map<String, Value>, FutureCvWorldError> {
        let mut out = Map::new();
        for (k, p) in vars {
            let norm = match grads.get(p) {
                Some(g) => tensor_l2_f64(g, origin, k).map_err(FutureCvWorldError::from)?,
                None => 0.0,
            };
            let n = serde_json::Number::from_f64(norm).ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::Tensor,
                    k.clone(),
                    origin,
                    "梯度 L2 非有限值",
                )
            })?;
            out.insert(k.clone(), Value::Number(n));
        }
        Ok(out)
    };

    // 整段前向与反向
    let w_vars = wrap_leaf_vars(&base_params, origin)?;
    let w_block = build_var_mamba(&w_vars)?;
    let w_x = Var::from_tensor(
        &x.detach()
            .contiguous()
            .map_err(|e| fcv_c_err(origin, "w_x", e))?,
    )
    .map_err(|e| fcv_c_err(origin, "w_x", e))?;
    let w_res = w_block
        .forward_with_state(w_x.as_tensor(), None, None, false)
        .map_err(|e| fcv_c_err(origin, "w_out", e))?;
    let (w_out, w_cs, w_ss) = (w_res.out, w_res.conv_state, w_res.ssm_state);
    let w_grads = w_out
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| fcv_c_err(origin, "w_backward", e))?;
    let w_in_grad = w_grads.get(w_x.as_tensor()).ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Tensor,
            "whole_input_grad",
            origin,
            "整段输入梯度缺失",
        )
    })?;
    let w_p_grad = grad_map(&w_vars, &w_grads)?;

    // 分块前向与反向
    let c_vars = wrap_leaf_vars(&base_params, origin)?;
    let c_block = build_var_mamba(&c_vars)?;
    let c_x = Var::from_tensor(
        &x.detach()
            .contiguous()
            .map_err(|e| fcv_c_err(origin, "c_x", e))?,
    )
    .map_err(|e| fcv_c_err(origin, "c_x", e))?;
    let x1 = c_x
        .as_tensor()
        .narrow(1, 0, split_at)
        .and_then(|t| t.contiguous())
        .map_err(|e| fcv_c_err(origin, "x1", e))?;
    let x2 = c_x
        .as_tensor()
        .narrow(1, split_at, seq_len - split_at)
        .and_then(|t| t.contiguous())
        .map_err(|e| fcv_c_err(origin, "x2", e))?;
    let c1 = c_block
        .forward_with_state(&x1, None, None, false)
        .map_err(|e| fcv_c_err(origin, "o1", e))?;
    let c2 = c_block
        .forward_with_state(&x2, Some(&c1.conv_state), Some(&c1.ssm_state), false)
        .map_err(|e| fcv_c_err(origin, "o2", e))?;
    let (o1, o2, c_cs, c_ss) = (c1.out, c2.out, c2.conv_state, c2.ssm_state);
    let c_out = Tensor::cat(&[&o1, &o2], 1).map_err(|e| fcv_c_err(origin, "c_out", e))?;
    let c_grads = c_out
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| fcv_c_err(origin, "c_backward", e))?;
    let c_in_grad = c_grads.get(c_x.as_tensor()).ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Tensor,
            "chunked_input_grad",
            origin,
            "分块输入梯度缺失",
        )
    })?;
    let c_p_grad = grad_map(&c_vars, &c_grads)?;

    // 冷启动 vs 显式零重置一致性
    let x2_det = x
        .narrow(1, split_at, seq_len - split_at)
        .and_then(|t| t.contiguous())
        .map_err(|e| fcv_c_err(origin, "x2_det", e))?;
    let cold_out = mamba
        .forward_with_state(&x2_det, None, None, false)
        .map_err(|e| fcv_c_err(origin, "cold_out", e))?
        .out;
    let zero_cs = Tensor::zeros((batch, di, d_conv), DType::F32, &Device::Cpu)
        .map_err(|e| fcv_c_err(origin, "zero_cs", e))?;
    let zero_ss = Tensor::zeros((batch, di, d_state), DType::F32, &Device::Cpu)
        .map_err(|e| fcv_c_err(origin, "zero_ss", e))?;
    let rst_out = mamba
        .forward_with_state(&x2_det, Some(&zero_cs), Some(&zero_ss), false)
        .map_err(|e| fcv_c_err(origin, "rst_out", e))?
        .out;
    let reset_max = cold_out
        .sub(&rst_out)
        .and_then(|d| d.abs())
        .and_then(|d| d.flatten_all())
        .and_then(|d| d.to_vec1::<f32>())
        .map_err(|e| fcv_c_err(origin, "reset_max", e))?
        .into_iter()
        .fold(0.0_f32, f32::max);
    let unreset_diff = tensor_l2_f64(
        &o2.detach()
            .sub(&cold_out)
            .map_err(|e| fcv_c_err(origin, "unreset_diff", e))?,
        origin,
        "unreset_diff",
    )
    .map_err(FutureCvWorldError::from)?;

    let mut out = Map::new();
    out.insert(
        "whole_out".into(),
        tensor_to_json(&w_out, origin, "whole_out").map_err(FutureCvWorldError::from)?,
    );
    out.insert(
        "chunked_out".into(),
        tensor_to_json(&c_out, origin, "chunked_out").map_err(FutureCvWorldError::from)?,
    );
    out.insert(
        "whole_conv_state".into(),
        tensor_to_json(&w_cs, origin, "whole_conv_state").map_err(FutureCvWorldError::from)?,
    );
    out.insert(
        "chunked_conv_state".into(),
        tensor_to_json(&c_cs, origin, "chunked_conv_state").map_err(FutureCvWorldError::from)?,
    );
    out.insert(
        "whole_ssm_state".into(),
        tensor_to_json(&w_ss, origin, "whole_ssm_state").map_err(FutureCvWorldError::from)?,
    );
    out.insert(
        "chunked_ssm_state".into(),
        tensor_to_json(&c_ss, origin, "chunked_ssm_state").map_err(FutureCvWorldError::from)?,
    );
    out.insert(
        "whole_input_grad".into(),
        tensor_to_json(w_in_grad, origin, "whole_input_grad").map_err(FutureCvWorldError::from)?,
    );
    out.insert(
        "chunked_input_grad".into(),
        tensor_to_json(c_in_grad, origin, "chunked_input_grad")
            .map_err(FutureCvWorldError::from)?,
    );
    out.insert("whole_param_grad_l2".into(), Value::Object(w_p_grad));
    out.insert("chunked_param_grad_l2".into(), Value::Object(c_p_grad));
    out.insert(
        "reset_vs_cold_exact_zero".into(),
        Value::Bool(reset_max == 0.0),
    );
    out.insert("unreset_diff_norm".into(), json!(unreset_diff));
    Ok(out)
}

/// 公共 `LightweightMoEBlock` 路由与平局验证（精确对齐 `future_cv_world.py::_check_lightweight_moe`）。
pub fn check_lightweight_moe(
    moe: &LightweightMoEBlock,
    feat: &Tensor,
    origin: &str,
) -> Result<Map<String, Value>, FutureCvWorldError> {
    let normal = moe.forward(feat, origin, "moe")?;
    let bal = normal
        .balance_loss
        .to_scalar::<f32>()
        .map_err(|e| fcv_c_err(origin, "moe_balance_loss", e))?;

    let mut tie_moe = moe.clone();
    tie_moe.gate.weight = Tensor::zeros((moe.num_experts, moe.d_model), DType::F32, &Device::Cpu)
        .map_err(|e| fcv_c_err(origin, "tie_gate_w", e))?;
    tie_moe.gate.bias = Tensor::zeros(moe.num_experts, DType::F32, &Device::Cpu)
        .map_err(|e| fcv_c_err(origin, "tie_gate_b", e))?;
    let tie = tie_moe.forward(feat, origin, "moe_tie")?;

    let mut out = Map::new();
    out.insert("moe_invoked".into(), Value::Bool(true));
    out.insert("moe_top_k".into(), json!(moe.top_k));
    out.insert("moe_num_experts".into(), json!(moe.num_experts));
    out.insert(
        "moe_active_fraction".into(),
        json!(normal.active_fraction as f64),
    );
    out.insert("moe_balance_loss".into(), json!(bal as f64));
    out.insert(
        "moe_out".into(),
        tensor_to_json(&normal.output, origin, "moe_out").map_err(FutureCvWorldError::from)?,
    );
    out.insert(
        "moe_tie_out".into(),
        tensor_to_json(&tie.output, origin, "moe_tie_out").map_err(FutureCvWorldError::from)?,
    );
    out.insert(
        "moe_tie_active_fraction".into(),
        json!(tie.active_fraction as f64),
    );
    Ok(out)
}

/// 辅助函数：抽取指定关键权重键的 JSON 映射。
pub fn collect_key_weights(
    params: &NamedTensors,
    want: &[&str],
    origin: &str,
) -> Result<Map<String, Value>, FutureCvWorldError> {
    let mut out = Map::new();
    for &k in want {
        let t = params.get(k).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                k,
                origin,
                "缺少关键权重键",
            )
        })?;
        out.insert(
            k.into(),
            tensor_to_json(t, origin, k).map_err(FutureCvWorldError::from)?,
        );
    }
    Ok(out)
}

/// 辅助函数：提取张量最大绝对值（`f32`）。
pub fn tensor_max_abs(t: &Tensor, origin: &str, field: &str) -> Result<f32, FutureCvWorldError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|v| v.flatten_all())
        .and_then(|v| v.to_vec1::<f32>())
        .map_err(|e| fcv_c_err(origin, field, e))?;
    Ok(vals.into_iter().map(f32::abs).fold(0.0_f32, f32::max))
}

/// 辅助函数：计算两张量之差的最大绝对值（`f64`）。
pub fn max_abs_diff(
    a: &Tensor,
    b: &Tensor,
    origin: &str,
    field: &str,
) -> Result<f64, FutureCvWorldError> {
    let diff = a.sub(b).map_err(|e| fcv_c_err(origin, field, e))?;
    Ok(tensor_max_abs(&diff, origin, field)? as f64)
}

/// 辅助函数：按 `BTreeMap` 逐项比较所有张量是否有限。
pub fn check_all_finite_pair(
    a: &Tensor,
    b: &Tensor,
    origin: &str,
) -> Result<bool, FutureCvWorldError> {
    let ok_a = crate::mamba::tensor_all_finite(a, origin, "a").map_err(FutureCvWorldError::from)?;
    let ok_b = crate::mamba::tensor_all_finite(b, origin, "b").map_err(FutureCvWorldError::from)?;
    Ok(ok_a && ok_b)
}

/// 辅助函数：克隆参数映射为脱离计算图的快照。
pub fn snapshot_params(
    params: &NamedTensors,
    origin: &str,
) -> Result<NamedTensors, FutureCvWorldError> {
    let mut out = BTreeMap::new();
    for (k, v) in params {
        out.insert(
            k.clone(),
            v.detach().copy().map_err(|e| fcv_c_err(origin, k, e))?,
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use its_models::future_cv_world::FutureCvWorldErrorKind;

    use super::{build_fcv_windows, make_quality_targets, slice_batch_2d, slice_batch_3d};

    #[test]
    fn fcv_windows_and_quality_targets_validate_bounds() {
        let series: Vec<f64> = (0..40).map(|i| (i as f64) * 0.1).collect();
        let w = build_fcv_windows(&series, 12, 4, 4, 5, 2, 3, 3, 0.1, "test").expect("windows");
        assert_eq!(w.x_hists.len(), 25);
        assert_eq!(w.f_cvs[0].len(), 4);
        assert_eq!(w.f_cvs[0][0].len(), 2);
        assert_eq!(w.q_ctxs[0].len(), 3);
        assert_eq!(w.y_bases[0].len(), 4);
        assert_eq!(w.y_hists[0].len(), 4);
        assert_eq!(w.y_mains[0].len(), 4);

        let q_alias = make_quality_targets(&w.y_mains, "alias_last_channel", 4, "test").unwrap();
        assert_eq!(q_alias[0][0][0], w.y_mains[0][0][2]);
        let q_chunk = make_quality_targets(&w.y_mains, "chunk_mean_shift", 2, "test").unwrap();
        assert_eq!(q_chunk[0].len(), 2);

        let bad_mode = make_quality_targets(&w.y_mains, "unknown", 4, "test").unwrap_err();
        assert_eq!(bad_mode.kind, FutureCvWorldErrorKind::InvalidConfig);

        let bad_slice = slice_batch_3d(&w.x_hists, &[0], 12, 99, "xh", "test").unwrap_err();
        assert_eq!(bad_slice.kind, FutureCvWorldErrorKind::InvalidInput);
        let bad_2d = slice_batch_2d(&w.q_ctxs, &[999], 3, "q", "test").unwrap_err();
        assert_eq!(bad_2d.kind, FutureCvWorldErrorKind::InvalidInput);
    }
}
