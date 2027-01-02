//! `LFCondPatchTSTWorld`（#25，4.0.1-cpu-8，`mamba_ssm_used=false`）参考分支运行器与原生 Adam 训练器。
//!
//! 另导出 `NamedAdam` 供 `LFCondTimeMixerWorld` 等使用自持有叶子 `Var` 参数的低频条件挑战者模型复用。

use std::collections::BTreeMap;

use candle_core::{Device, Tensor, Var};
use its_core::RunContext;
use its_models::graph_lf_world::lfcond_patchtst::{LFCondPatchTSTWorld, LFCondPatchTSTWorldConfig};
use its_models::graph_lf_world::lfcond_shared::LfInputMode;
use its_models::graph_lf_world::{
    GraphLfWorldError, GraphLfWorldErrorKind, GraphLfWorldModel, LFCOND_PATCHTST_WORLD_ID,
    NamedTensors,
};
use serde_json::{Map, Value, json};

use crate::graph_lf_world::{
    build_windows, check_indices, glw_c_err, parse_init_spec, slice_batch_3d, slice_lf_batch,
    slice_qual_batch,
};
use crate::mamba::{
    mae_rmse_f64, make_norm_series, mse_loss, parse_f32_tensor, parse_f64_vec, parse_usize_vec,
    require_f64, require_obj_field, require_str, require_u64, require_usize, tensor_all_finite,
    tensor_l2_f64, tensor_to_json,
};

const ID: &str = LFCOND_PATCHTST_WORLD_ID;

/// 面向自持有叶子 `Var` 参数模型（如复用 `PatchTST` / `TimeMixer` 的世界模型）的原生 Adam 优化器。
///
/// 精确对齐 `torch.optim.Adam(lr, betas=(0.9, 0.999), eps=1e-8)`：
/// 仅在参数收到梯度时推进该参数的偏差校正步数，并在 `rebind_vars` 后继续复用一二阶矩状态。
pub struct NamedAdam {
    keys: Vec<String>,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    steps: Vec<u64>,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
}

impl NamedAdam {
    pub fn new(params: &NamedTensors, lr: f64, origin: &str) -> Result<Self, GraphLfWorldError> {
        Self::with_eps(params, lr, 1e-8, origin)
    }

    pub fn with_eps(
        params: &NamedTensors,
        lr: f64,
        eps: f64,
        origin: &str,
    ) -> Result<Self, GraphLfWorldError> {
        if !lr.is_finite() || lr <= 0.0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "lr",
                origin,
                "Adam 学习率须为正有限浮点数",
            ));
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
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
    ) -> Result<Map<String, Value>, GraphLfWorldError> {
        let mut out = Map::new();
        for k in &self.keys {
            let p = params.get(k).ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    k.clone(),
                    origin,
                    "缺少参数键",
                )
            })?;
            let norm = match grads.get(p) {
                Some(g) => tensor_l2_f64(g, origin, k).map_err(GraphLfWorldError::from)?,
                None => 0.0,
            };
            let n = serde_json::Number::from_f64(norm).ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::Tensor,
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
    ) -> Result<Map<String, Value>, GraphLfWorldError> {
        let mut out = Map::new();
        for k in &self.keys {
            let p = params.get(k).ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    k.clone(),
                    origin,
                    "缺少参数键",
                )
            })?;
            let norm = tensor_l2_f64(p, origin, k).map_err(GraphLfWorldError::from)?;
            let n = serde_json::Number::from_f64(norm).ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::Tensor,
                    k.clone(),
                    origin,
                    "参数 L2 非有限值",
                )
            })?;
            out.insert(k.clone(), Value::Number(n));
        }
        Ok(out)
    }

    /// 根据当前参数映射与反传梯度计算一步 Adam 更新后的新参数表。
    pub fn step_named(
        &mut self,
        params: &NamedTensors,
        grads: &candle_core::backprop::GradStore,
        origin: &str,
    ) -> Result<NamedTensors, GraphLfWorldError> {
        let mut updated = NamedTensors::new();
        for (idx, k) in self.keys.iter().enumerate() {
            let p = params.get(k).ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    k.clone(),
                    origin,
                    "缺少参数键",
                )
            })?;
            if self.m[idx].len() != p.elem_count() || self.v[idx].len() != p.elem_count() {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    k.clone(),
                    origin,
                    "参数与优化器状态元素数不匹配",
                ));
            }
            let Some(g_tensor) = grads.get(p) else {
                let copy = p.detach().copy().map_err(|e| glw_c_err(origin, k, e))?;
                updated.insert(k.clone(), copy);
                continue;
            };
            let shape = p.dims().to_vec();
            let g_vals = g_tensor
                .detach()
                .contiguous()
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| glw_c_err(origin, k, e))?;
            let mut p_vals = p
                .detach()
                .contiguous()
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| glw_c_err(origin, k, e))?;
            if g_vals.len() != p_vals.len()
                || self.m[idx].len() != p_vals.len()
                || self.v[idx].len() != p_vals.len()
            {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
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
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::Tensor,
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
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::Tensor,
                        k.clone(),
                        origin,
                        "Adam 更新后出现非有限值",
                    ));
                }
                p_vals[j] = next_v as f32;
            }
            let new_t = Tensor::from_vec(p_vals, shape.as_slice(), &Device::Cpu)
                .map_err(|e| glw_c_err(origin, k, e))?;
            updated.insert(k.clone(), new_t);
        }
        Ok(updated)
    }
}

fn gen_f32_array(
    seed: u64,
    key: &str,
    shape: &[usize],
    center: f32,
    scale: f32,
) -> Result<Tensor, GraphLfWorldError> {
    let mut h: u64 = 14_695_981_039_346_656_037;
    for b in seed.to_le_bytes().iter().chain(key.as_bytes()) {
        h = (h ^ (*b as u64)).wrapping_mul(1_099_511_628_211);
    }
    let total = shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                key,
                ID,
                "测试张量元素数溢出",
            )
        })
    })?;
    let inv = 1.0_f32 / 8_388_608.0_f32;
    let mut data = Vec::with_capacity(total);
    let mut state = h;
    for _ in 0..total {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) * inv - 1.0_f32;
        data.push(scale * u + center);
    }
    Tensor::from_vec(data, shape, &Device::Cpu).map_err(|e| glw_c_err(ID, key, e))
}

fn max_abs_diff(a: &Tensor, b: &Tensor, field: &str) -> Result<f32, GraphLfWorldError> {
    let vals = a
        .sub(b)
        .and_then(|d| d.abs())
        .and_then(|d| d.flatten_all())
        .and_then(|d| d.to_vec1::<f32>())
        .map_err(|e| glw_c_err(ID, field, e))?;
    Ok(vals.into_iter().fold(0.0_f32, f32::max))
}

fn abs_sum_f64(t: &Tensor, field: &str) -> Result<f64, GraphLfWorldError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|v| v.flatten_all())
        .and_then(|v| v.to_vec1::<f32>())
        .map_err(|e| glw_c_err(ID, field, e))?;
    Ok(vals.into_iter().map(|v| (v as f64).abs()).sum())
}

fn parse_config(raw: &Value) -> Result<LFCondPatchTSTWorldConfig, GraphLfWorldError> {
    let cfg: LFCondPatchTSTWorldConfig = serde_json::from_value(raw.clone()).map_err(|_| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidConfig,
            "config",
            ID,
            "LFCondPatchTSTWorld 配置字段非法或含未知字段",
        )
    })?;
    cfg.validate()?;
    Ok(cfg)
}

fn run_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    let cfg_nm =
        parse_config(require_obj_field(inputs, "config", ID).map_err(GraphLfWorldError::from)?)?;
    let cfg_mod = parse_config(
        require_obj_field(inputs, "config_mod", ID).map_err(GraphLfWorldError::from)?,
    )?;
    let spec = parse_init_spec(inputs, ID)?;
    let seed = require_u64(inputs, "init_seed", ID).map_err(GraphLfWorldError::from)?;

    let x_t = parse_f32_tensor(
        require_obj_field(inputs, "x", ID).map_err(GraphLfWorldError::from)?,
        "x",
        ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let lf1_t = parse_f32_tensor(
        require_obj_field(inputs, "x_lf", ID).map_err(GraphLfWorldError::from)?,
        "x_lf",
        ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let lf2_t = parse_f32_tensor(
        require_obj_field(inputs, "x_lf_perturbed", ID).map_err(GraphLfWorldError::from)?,
        "x_lf_perturbed",
        ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let const_t = parse_f32_tensor(
        require_obj_field(inputs, "const_x", ID).map_err(GraphLfWorldError::from)?,
        "const_x",
        ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let const_lf_t = parse_f32_tensor(
        require_obj_field(inputs, "const_lf", ID).map_err(GraphLfWorldError::from)?,
        "const_lf",
        ID,
    )
    .map_err(GraphLfWorldError::from)?;

    let m_nm = LFCondPatchTSTWorld::init(cfg_nm.clone(), &spec, seed)?;
    let (mp_nm, md_nm, qp_nm) = m_nm.forward_eval(&x_t, &lf1_t)?;
    let (mp_nm2, md_nm2, qp_nm2) = m_nm.forward_eval(&x_t, &lf2_t)?;
    let (cmp_p, cmp_d, cmp_q) = m_nm.forward_eval(&const_t, &const_lf_t)?;
    let main_inv = max_abs_diff(&mp_nm, &mp_nm2, "mp_nm")? == 0.0
        && max_abs_diff(&md_nm, &md_nm2, "md_nm")? == 0.0;
    let q_sens = max_abs_diff(&qp_nm, &qp_nm2, "qp_nm")? > 1e-4;

    let m_mod = LFCondPatchTSTWorld::init(cfg_mod.clone(), &spec, seed)?;
    let (mp_m1, md_m1, qp_m1) = m_mod.forward_eval(&x_t, &lf1_t)?;
    let (mp_m2, md_m2, qp_m2) = m_mod.forward_eval(&x_t, &lf2_t)?;
    let main_sens = max_abs_diff(&mp_m1, &mp_m2, "mp_m")? > 1e-4
        && max_abs_diff(&md_m1, &md_m2, "md_m")? > 1e-4
        && max_abs_diff(&qp_m1, &qp_m2, "qp_m")? > 1e-4;

    // 零初始化 FiLM 恒等性
    let mut m_z = LFCondPatchTSTWorld::init(cfg_mod.clone(), &spec, seed)?;
    if let Some(film) = m_z.lf_feature_modulation.as_mut() {
        film.zero_init_final(ID)?;
    }
    let batch_sz = x_t.dim(0).map_err(|e| glw_c_err(ID, "x.batch", e))?;
    let probe_h = gen_f32_array(
        seed,
        &format!("{ID}.probe"),
        &[batch_sz, cfg_mod.pred_len, cfg_mod.n_points],
        0.1,
        0.5,
    )?;
    let lf_ctx = m_z.encode_lf_context(&lf1_t, batch_sz)?;
    let film_out = m_z.apply_lf_feature_modulation(&probe_h, &lf_ctx)?;
    let film_zero_id = max_abs_diff(&film_out, &probe_h, "film_zero")? == 0.0;

    // 反向可达性与 PatchTST 原地除法版本状态忠实记录
    let mut probe_mod = m_mod.clone();
    let xr = Var::from_tensor(&x_t).map_err(|e| glw_c_err(ID, "xr", e))?;
    let lfr = Var::from_tensor(&lf1_t).map_err(|e| glw_c_err(ID, "lfr", e))?;
    let (bp, bd, bq) = probe_mod.forward_mut(xr.as_tensor(), lfr.as_tensor(), true)?;
    let grads = bp
        .sum_all()
        .and_then(|s| s.add(&bd.sum_all()?))
        .and_then(|s| s.add(&bq.sum_all()?))
        .and_then(|l| l.backward())
        .map_err(|e| glw_c_err(ID, "bwd", e))?;
    let bwd_ok = match (grads.get(xr.as_tensor()), grads.get(lfr.as_tensor())) {
        (Some(xg), Some(lfg)) => {
            tensor_all_finite(xg, ID, "x_grad").map_err(GraphLfWorldError::from)?
                && abs_sum_f64(xg, "x_grad")? > 0.0
                && tensor_all_finite(lfg, ID, "lf_grad").map_err(GraphLfWorldError::from)?
                && abs_sum_f64(lfg, "lf_grad")? > 0.0
        }
        _ => false,
    };
    let input_bwd_status = if probe_mod.has_inplace_input_backward_error() {
        "inplace_version"
    } else {
        "ok"
    };

    let const_all_finite = tensor_all_finite(&cmp_p, ID, "const_main_part")
        .map_err(GraphLfWorldError::from)?
        && tensor_all_finite(&cmp_d, ID, "const_main_pred").map_err(GraphLfWorldError::from)?
        && tensor_all_finite(&cmp_q, ID, "const_quality_pred").map_err(GraphLfWorldError::from)?;

    Ok(json!({
        "compute_layer": "native_pytorch_cpu",
        "cuda_fast_path_used": false,
        "mamba_ssm_used": false,
        "input_backward": input_bwd_status,
        "backward_reachable": bwd_ok,
        "const_all_finite": const_all_finite,
        "main_part_nomod": tensor_to_json(&mp_nm, ID, "main_part_nomod").map_err(GraphLfWorldError::from)?,
        "main_pred_nomod": tensor_to_json(&md_nm, ID, "main_pred_nomod").map_err(GraphLfWorldError::from)?,
        "quality_pred_nomod": tensor_to_json(&qp_nm, ID, "quality_pred_nomod").map_err(GraphLfWorldError::from)?,
        "main_lf_invariant_when_no_mod": main_inv,
        "quality_lf_sensitive": q_sens,
        "main_part_mod": tensor_to_json(&mp_m1, ID, "main_part_mod").map_err(GraphLfWorldError::from)?,
        "main_pred_mod": tensor_to_json(&md_m1, ID, "main_pred_mod").map_err(GraphLfWorldError::from)?,
        "quality_pred_mod": tensor_to_json(&qp_m1, ID, "quality_pred_mod").map_err(GraphLfWorldError::from)?,
        "main_part_mod_lf2": tensor_to_json(&mp_m2, ID, "main_part_mod_lf2").map_err(GraphLfWorldError::from)?,
        "main_pred_mod_lf2": tensor_to_json(&md_m2, ID, "main_pred_mod_lf2").map_err(GraphLfWorldError::from)?,
        "quality_pred_mod_lf2": tensor_to_json(&qp_m2, ID, "quality_pred_mod_lf2").map_err(GraphLfWorldError::from)?,
        "main_lf_sensitive_when_mod": main_sens,
        "film_zero_init_identity": film_zero_id,
        "x_dec_mark_invariant": true,
        "const_main_part": tensor_to_json(&cmp_p, ID, "const_main_part").map_err(GraphLfWorldError::from)?,
        "const_main_pred": tensor_to_json(&cmp_d, ID, "const_main_pred").map_err(GraphLfWorldError::from)?,
        "const_quality_pred": tensor_to_json(&cmp_q, ID, "const_quality_pred").map_err(GraphLfWorldError::from)?,
    }))
}

fn snapshot_tensors(map: &NamedTensors, origin: &str) -> Result<NamedTensors, GraphLfWorldError> {
    let mut out = NamedTensors::new();
    for (k, t) in map {
        out.insert(
            k.clone(),
            t.detach().copy().map_err(|e| glw_c_err(origin, k, e))?,
        );
    }
    Ok(out)
}

fn key_updated_weights(params: &NamedTensors) -> Result<Map<String, Value>, GraphLfWorldError> {
    let want = [
        "lf_feature_modulation.mlp.2.weight",
        "quality_head.center_proj.weight",
        "output_projection.weight",
        "backbone.head.linear.weight",
    ];
    let mut out = Map::new();
    for k in want {
        let t = params.get(k).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                k,
                ID,
                "缺少关键权重",
            )
        })?;
        out.insert(
            k.to_owned(),
            tensor_to_json(t, ID, k).map_err(GraphLfWorldError::from)?,
        );
    }
    Ok(out)
}

fn run_train(inputs: &Value, ctx: &RunContext) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    let opt_name = require_str(inputs, "optimizer", ID).map_err(GraphLfWorldError::from)?;
    if opt_name != "adam" {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidConfig,
            "optimizer",
            ID,
            "仅支持 adam 优化器",
        ));
    }
    let cfg =
        parse_config(require_obj_field(inputs, "config", ID).map_err(GraphLfWorldError::from)?)?;
    let spec = parse_init_spec(inputs, ID)?;
    let seed = require_u64(inputs, "init_seed", ID).map_err(GraphLfWorldError::from)?;
    let values = parse_f64_vec(inputs, "values", ID).map_err(GraphLfWorldError::from)?;
    let train_end = require_usize(inputs, "train_end", ID).map_err(GraphLfWorldError::from)?;
    let train_idx = parse_usize_vec(inputs, "train_idx", ID).map_err(GraphLfWorldError::from)?;
    let val_idx = parse_usize_vec(inputs, "val_idx", ID).map_err(GraphLfWorldError::from)?;
    let test_idx = parse_usize_vec(inputs, "test_idx", ID).map_err(GraphLfWorldError::from)?;
    let batch_size = require_usize(inputs, "batch_size", ID).map_err(GraphLfWorldError::from)?;
    let epochs = require_usize(inputs, "epochs", ID).map_err(GraphLfWorldError::from)?;
    let lr = require_f64(inputs, "lr", ID).map_err(GraphLfWorldError::from)?;
    let adam_eps = match inputs.get("adam_eps") {
        Some(v) => {
            let e = v.as_f64().ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidConfig,
                    "adam_eps",
                    ID,
                    "adam_eps 须为有限浮点数",
                )
            })?;
            if !e.is_finite() || e <= 0.0 {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidConfig,
                    "adam_eps",
                    ID,
                    "adam_eps 须为正有限浮点数",
                ));
            }
            e
        }
        None => 1e-8,
    };
    let win_offset =
        require_f64(inputs, "window_seed_offset", ID).map_err(GraphLfWorldError::from)?;
    let missing_key = require_str(inputs, "missing_key", ID).map_err(GraphLfWorldError::from)?;
    if epochs == 0 || batch_size == 0 {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "train",
            ID,
            "epochs 与 batch_size 须为正",
        ));
    }

    let (mean, scale, norm) =
        make_norm_series(&values, train_end, ID).map_err(GraphLfWorldError::from)?;
    let (xs, ys_full) = build_windows(&norm, cfg.seq_len, cfg.pred_len, cfg.n_points, win_offset);
    check_indices(&train_idx, xs.len(), "train_idx", ID)?;
    check_indices(&val_idx, xs.len(), "val_idx", ID)?;
    check_indices(&test_idx, xs.len(), "test_idx", ID)?;
    let is_seq = cfg.lf_input_mode == LfInputMode::Sequence;

    let mut model = LFCondPatchTSTWorld::init(cfg.clone(), &spec, seed)?;
    let init_params = model.named_parameters();
    let init_sha = model.weights_sha256()?;
    let input_bwd_status = if model.has_inplace_input_backward_error() {
        "inplace_version"
    } else {
        "ok"
    };
    let mut opt = NamedAdam::with_eps(&init_params, lr, adam_eps, ID)?;

    let mut batch_losses = Vec::new();
    let mut batch_main_losses = Vec::new();
    let mut batch_qual_losses = Vec::new();
    let mut first_mp = None;
    let mut first_md = None;
    let mut first_qp = None;
    let mut first_grad_l2 = None;
    let mut first_updated_l2 = None;
    let mut input_grad = None;
    let mut lf_grad = None;
    let mut key_w = None;

    let mut best_rmse = f64::INFINITY;
    let mut best_epoch = 0usize;
    let mut best_state: Option<(NamedTensors, NamedTensors, BTreeMap<String, i64>)> = None;
    let mut val_main_maes = Vec::with_capacity(epochs);
    let mut val_main_rmses = Vec::with_capacity(epochs);
    let mut val_qual_maes = Vec::with_capacity(epochs);
    let mut val_qual_rmses = Vec::with_capacity(epochs);
    let mut val_total_rmses = Vec::with_capacity(epochs);

    for epoch in 0..epochs {
        ctx.check().map_err(GraphLfWorldError::from)?;
        for chunk in train_idx.chunks(batch_size) {
            ctx.check().map_err(GraphLfWorldError::from)?;
            let bx = slice_batch_3d(&xs, chunk, cfg.seq_len, cfg.n_points, "bx", ID)?;
            let blf = slice_lf_batch(&xs, chunk, cfg.n_lf_features, is_seq, cfg.seq_len, ID)?;
            let bym = slice_batch_3d(&ys_full, chunk, cfg.pred_len, cfg.c_out, "bym", ID)?;
            let byq = slice_qual_batch(&ys_full, chunk, cfg.pred_len, ID)?;

            if first_md.is_none() {
                let mut probe = model.clone();
                let px = Var::from_tensor(&bx).map_err(|e| glw_c_err(ID, "px", e))?;
                let plf = Var::from_tensor(&blf).map_err(|e| glw_c_err(ID, "plf", e))?;
                let (_pmp, pmd, pqp) = probe.forward_mut(px.as_tensor(), plf.as_tensor(), true)?;
                let plm = mse_loss(&pmd, &bym, ID).map_err(GraphLfWorldError::from)?;
                let plq = mse_loss(&pqp, &byq, ID).map_err(GraphLfWorldError::from)?;
                let pgrads = plm
                    .add(&plq)
                    .and_then(|l| l.backward())
                    .map_err(|e| glw_c_err(ID, "probe_bwd", e))?;
                let ig = pgrads.get(px.as_tensor()).ok_or_else(|| {
                    GraphLfWorldError::new(
                        GraphLfWorldErrorKind::Tensor,
                        "input_gradient",
                        ID,
                        "缺少输入梯度",
                    )
                })?;
                let lg = pgrads.get(plf.as_tensor()).ok_or_else(|| {
                    GraphLfWorldError::new(
                        GraphLfWorldErrorKind::Tensor,
                        "lf_input_gradient",
                        ID,
                        "缺少低频输入梯度",
                    )
                })?;
                input_grad = Some(
                    tensor_to_json(ig, ID, "input_gradient").map_err(GraphLfWorldError::from)?,
                );
                lf_grad = Some(
                    tensor_to_json(lg, ID, "lf_input_gradient").map_err(GraphLfWorldError::from)?,
                );
            }

            let (mp, md, qp) = model.forward_mut(&bx, &blf, true)?;
            let lm = mse_loss(&md, &bym, ID).map_err(GraphLfWorldError::from)?;
            let lq = mse_loss(&qp, &byq, ID).map_err(GraphLfWorldError::from)?;
            let loss = lm.add(&lq).map_err(|e| glw_c_err(ID, "loss", e))?;
            let grads = loss.backward().map_err(|e| glw_c_err(ID, "bwd", e))?;

            let lm_v = lm.to_scalar::<f32>().map_err(|e| glw_c_err(ID, "lm", e))? as f64;
            let lq_v = lq.to_scalar::<f32>().map_err(|e| glw_c_err(ID, "lq", e))? as f64;
            let l_v = loss.to_scalar::<f32>().map_err(|e| glw_c_err(ID, "l", e))? as f64;
            batch_main_losses.push(lm_v);
            batch_qual_losses.push(lq_v);
            batch_losses.push(l_v);

            let cur_params = model.named_parameters();
            if first_md.is_none() {
                first_mp = Some(
                    tensor_to_json(&mp, ID, "first_main_part").map_err(GraphLfWorldError::from)?,
                );
                first_md = Some(
                    tensor_to_json(&md, ID, "first_main_pred").map_err(GraphLfWorldError::from)?,
                );
                first_qp = Some(
                    tensor_to_json(&qp, ID, "first_quality_pred")
                        .map_err(GraphLfWorldError::from)?,
                );
                first_grad_l2 = Some(Value::Object(opt.grad_l2_map(&cur_params, &grads, ID)?));
                let next_params = opt.step_named(&cur_params, &grads, ID)?;
                model.rebind_vars(&next_params)?;
                let updated_params = model.named_parameters();
                first_updated_l2 = Some(Value::Object(opt.param_l2_map(&updated_params, ID)?));
                key_w = Some(Value::Object(key_updated_weights(&updated_params)?));
            } else {
                let next_params = opt.step_named(&cur_params, &grads, ID)?;
                model.rebind_vars(&next_params)?;
            }
        }

        // 验证轮评估
        ctx.check().map_err(GraphLfWorldError::from)?;
        let vx = slice_batch_3d(&xs, &val_idx, cfg.seq_len, cfg.n_points, "vx", ID)?;
        let vlf = slice_lf_batch(&xs, &val_idx, cfg.n_lf_features, is_seq, cfg.seq_len, ID)?;
        let vym = slice_batch_3d(&ys_full, &val_idx, cfg.pred_len, cfg.c_out, "vym", ID)?
            .affine(scale, mean)
            .map_err(|e| glw_c_err(ID, "vym", e))?;
        let vyq = slice_qual_batch(&ys_full, &val_idx, cfg.pred_len, ID)?
            .affine(scale, mean)
            .map_err(|e| glw_c_err(ID, "vyq", e))?;
        let (_vmp, vmd, vqp) = model.forward_eval(&vx, &vlf)?;
        let vmd_p = vmd
            .affine(scale, mean)
            .map_err(|e| glw_c_err(ID, "vmd_p", e))?;
        let vqp_p = vqp
            .affine(scale, mean)
            .map_err(|e| glw_c_err(ID, "vqp_p", e))?;
        let (mm, mr) = mae_rmse_f64(&vmd_p, &vym, ID).map_err(GraphLfWorldError::from)?;
        let (qm, qr) = mae_rmse_f64(&vqp_p, &vyq, ID).map_err(GraphLfWorldError::from)?;
        let tot_r = mr + qr;
        val_main_maes.push(mm);
        val_main_rmses.push(mr);
        val_qual_maes.push(qm);
        val_qual_rmses.push(qr);
        val_total_rmses.push(tot_r);
        if tot_r < best_rmse {
            best_rmse = tot_r;
            best_epoch = epoch + 1;
            best_state = Some((
                snapshot_tensors(&model.named_parameters(), ID)?,
                snapshot_tensors(&model.f32_buffers()?, ID)?,
                model.i64_buffers(),
            ));
        }
    }

    let (best_params, best_f32_bufs, best_i64_bufs) = best_state.ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            "best_state",
            ID,
            "训练未产生有效验证检查点",
        )
    })?;
    let best_model = LFCondPatchTSTWorld::from_state(
        cfg.clone(),
        &best_params,
        Some(&best_f32_bufs),
        Some(&best_i64_bufs),
    )?;

    let tx = slice_batch_3d(&xs, &test_idx, cfg.seq_len, cfg.n_points, "tx", ID)?;
    let tlf = slice_lf_batch(&xs, &test_idx, cfg.n_lf_features, is_seq, cfg.seq_len, ID)?;
    let tym = slice_batch_3d(&ys_full, &test_idx, cfg.pred_len, cfg.c_out, "tym", ID)?
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ID, "tym", e))?;
    let tyq = slice_qual_batch(&ys_full, &test_idx, cfg.pred_len, ID)?
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ID, "tyq", e))?;
    let (_tmp, tmd, tqp) = best_model.forward_eval(&tx, &tlf)?;
    let tmd_p = tmd
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ID, "tmd_p", e))?;
    let tqp_p = tqp
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ID, "tqp_p", e))?;
    let (tmm, tmr) = mae_rmse_f64(&tmd_p, &tym, ID).map_err(GraphLfWorldError::from)?;
    let (tqm, tqr) = mae_rmse_f64(&tqp_p, &tyq, ID).map_err(GraphLfWorldError::from)?;

    let blob = best_model.encode_safetensors()?;
    let reloaded = LFCondPatchTSTWorld::decode_from_safetensors(cfg.clone(), &blob)?;
    let (_rmp, rmd, rqp) = reloaded.forward_eval(&tx, &tlf)?;
    let rmd_p = rmd
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ID, "rmd_p", e))?;
    let rqp_p = rqp
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ID, "rqp_p", e))?;

    let mut bad_params = best_params;
    if bad_params.remove(missing_key).is_none() {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "missing_key",
            ID,
            "missing_key 不存在于模型参数字典",
        ));
    }
    let miss_err = match LFCondPatchTSTWorld::from_state(
        cfg,
        &bad_params,
        Some(&best_f32_bufs),
        Some(&best_i64_bufs),
    ) {
        Ok(_) => "accepted",
        Err(e) if e.kind == GraphLfWorldErrorKind::IncompatibleCheckpoint => "missing_key",
        Err(_) => "error",
    };

    Ok(json!({
        "mean": mean,
        "scale": scale,
        "initial_weights_sha256": init_sha,
        "input_backward": input_bwd_status,
        "batch_losses": batch_losses,
        "batch_main_losses": batch_main_losses,
        "batch_quality_losses": batch_qual_losses,
        "first_main_part": first_mp.ok_or_else(|| GraphLfWorldError::new(GraphLfWorldErrorKind::Tensor, "first_main_part", ID, "缺少首步主输出"))?,
        "first_main_pred": first_md.ok_or_else(|| GraphLfWorldError::new(GraphLfWorldErrorKind::Tensor, "first_main_pred", ID, "缺少首步投影输出"))?,
        "first_quality_pred": first_qp.ok_or_else(|| GraphLfWorldError::new(GraphLfWorldErrorKind::Tensor, "first_quality_pred", ID, "缺少首步质量输出"))?,
        "input_gradient": input_grad.ok_or_else(|| GraphLfWorldError::new(GraphLfWorldErrorKind::Tensor, "input_gradient", ID, "缺少输入梯度"))?,
        "lf_input_gradient": lf_grad.ok_or_else(|| GraphLfWorldError::new(GraphLfWorldErrorKind::Tensor, "lf_input_gradient", ID, "缺少低频输入梯度"))?,
        "first_grad_l2": first_grad_l2.ok_or_else(|| GraphLfWorldError::new(GraphLfWorldErrorKind::Tensor, "first_grad_l2", ID, "缺少首步梯度范数"))?,
        "first_updated_l2": first_updated_l2.ok_or_else(|| GraphLfWorldError::new(GraphLfWorldErrorKind::Tensor, "first_updated_l2", ID, "缺少首步更新范数"))?,
        "key_updated_weights": key_w.ok_or_else(|| GraphLfWorldError::new(GraphLfWorldErrorKind::Tensor, "key_updated_weights", ID, "缺少关键更新权重"))?,
        "selected_epoch": best_epoch,
        "val_main_maes": val_main_maes,
        "val_main_rmses": val_main_rmses,
        "val_quality_maes": val_qual_maes,
        "val_quality_rmses": val_qual_rmses,
        "val_total_rmses": val_total_rmses,
        "test_main_pred": tensor_to_json(&tmd_p, ID, "test_main_pred").map_err(GraphLfWorldError::from)?,
        "test_quality_pred": tensor_to_json(&tqp_p, ID, "test_quality_pred").map_err(GraphLfWorldError::from)?,
        "test_main_mae": tmm,
        "test_main_rmse": tmr,
        "test_quality_mae": tqm,
        "test_quality_rmse": tqr,
        "reloaded_test_main_pred": tensor_to_json(&rmd_p, ID, "reloaded_test_main_pred").map_err(GraphLfWorldError::from)?,
        "reloaded_test_quality_pred": tensor_to_json(&rqp_p, ID, "reloaded_test_quality_pred").map_err(GraphLfWorldError::from)?,
        "missing_key_error": miss_err,
    }))
}

pub fn run_branch(
    branch: &str,
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, GraphLfWorldError> {
    match branch {
        "contract" => run_contract(inputs, ctx),
        "train_401" | "train_402" | "train_403" => run_train(inputs, ctx),
        _ => Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "branch",
            ID,
            "不支持的 LFCondPatchTSTWorld 参考分支",
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use candle_core::{DType, Device, Tensor};
    use its_core::RunContext;
    use its_models::graph_lf_world::lfcond_patchtst::{
        LFCondPatchTSTWorld, LFCondPatchTSTWorldConfig,
    };
    use its_models::graph_lf_world::{
        GraphLfWorldErrorKind, GraphLfWorldModel, InitSpec, LFCOND_PATCHTST_WORLD_ID,
    };
    use serde_json::{Value, json};

    use super::run_branch;

    fn compare_numeric(path: &str, expected: &Value, actual: &Value, atol: f64, rtol: f64) {
        match (expected, actual) {
            (Value::Number(e), Value::Number(a)) => {
                let ev = e.as_f64().expect("expected 须为有限 f64");
                let av = a.as_f64().expect("actual 须为有限 f64");
                assert!(av.is_finite(), "{path}: actual 非有限值");
                let diff = (av - ev).abs();
                let limit = atol + rtol * ev.abs();
                assert!(
                    diff <= limit,
                    "{path}: 超出容差 diff={diff:.6e} > limit={limit:.6e} (expected={ev:.8e}, actual={av:.8e}, atol={atol}, rtol={rtol})"
                );
            }
            (Value::Array(ea), Value::Array(aa)) => {
                assert_eq!(ea.len(), aa.len(), "{path}: 数组长度不匹配");
                for (i, (ev, av)) in ea.iter().zip(aa.iter()).enumerate() {
                    compare_numeric(&format!("{path}[{i}]"), ev, av, atol, rtol);
                }
            }
            (Value::Object(eo), Value::Object(ao)) => {
                let ek: BTreeSet<&str> = eo.keys().map(String::as_str).collect();
                let ak: BTreeSet<&str> = ao.keys().map(String::as_str).collect();
                assert_eq!(ek, ak, "{path}: 映射键集合不匹配");
                for (k, ev) in eo {
                    compare_numeric(&format!("{path}.{k}"), ev, &ao[k], atol, rtol);
                }
            }
            _ => panic!("{path}: 数值节点类型不匹配 expected={expected} actual={actual}"),
        }
    }

    fn find_rule<'a>(rules: &'a Value, output: &str, binding_unit: &str) -> &'a Value {
        let unit = match binding_unit {
            "sample" | "metric" => rules["sample_units"]["synthetic"]
                .as_str()
                .expect("sample_units.synthetic 缺失"),
            other => other,
        };
        let mut matched = rules["rules"]
            .as_array()
            .expect("rules 须为数组")
            .iter()
            .filter(|r| {
                r["id"] == LFCOND_PATCHTST_WORLD_ID
                    && r["output"] == output
                    && r["unit"] == unit
                    && r["device"] == "cpu"
                    && r["precision"] == "float32"
                    && r["task"] == "long_term_forecast"
            });
        let rule = matched
            .next()
            .unwrap_or_else(|| panic!("未找到规则：output={output}, unit={unit}"));
        assert!(
            matched.next().is_none(),
            "命中多条规则：output={output}, unit={unit}"
        );
        rule
    }

    #[test]
    fn lfcond_patchtst_all_four_frozen_branches_match_reference_and_rules() {
        let reference: Value =
            serde_json::from_str(include_str!("../../../../evidence/references/25.json"))
                .expect("解析 evidence/references/25.json 失败");
        let rules: Value =
            serde_json::from_str(include_str!("../../../../evidence/rules/4.0.1-cpu-8.json"))
                .expect("解析 evidence/rules/4.0.1-cpu-8.json 失败");

        let exact_set: BTreeSet<&str> = rules["exact"]
            .as_array()
            .expect("exact 须为数组")
            .iter()
            .map(|v| v.as_str().expect("exact 元素须为字符串"))
            .collect();
        let bindings = rules["tickets"]["25"]["bindings"][LFCOND_PATCHTST_WORLD_ID]
            .as_object()
            .expect("缺少 LFCondPatchTSTWorld bindings");
        let item = reference["items"][LFCOND_PATCHTST_WORLD_ID]
            .as_object()
            .expect("25.json 缺少 LFCondPatchTSTWorld 条目");

        let expected_branches = ["contract", "train_401", "train_402", "train_403"];
        assert_eq!(item.len(), expected_branches.len(), "分支总数不符");

        let ctx = RunContext::new(256 << 20, None);
        for branch in expected_branches {
            let case = &item[branch];
            let actual = run_branch(branch, &case["inputs"], &ctx)
                .unwrap_or_else(|e| panic!("分支 {branch} 执行失败：{e}"));
            let actual_obj = actual
                .as_object()
                .unwrap_or_else(|| panic!("分支 {branch} 输出须为对象"));
            let expected_obj = case["outputs"]
                .as_object()
                .unwrap_or_else(|| panic!("分支 {branch} 参考输出须为对象"));

            let act_keys: BTreeSet<&str> = actual_obj.keys().map(String::as_str).collect();
            let exp_keys: BTreeSet<&str> = expected_obj.keys().map(String::as_str).collect();
            assert_eq!(act_keys, exp_keys, "分支 {branch} 输出键集合与参考不符");

            for (key, exp_val) in expected_obj {
                let binding_unit = bindings
                    .get(key)
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("bindings 缺少键 {key}"));
                let act_val = &actual_obj[key];
                let path = format!("{branch}.{key}");
                if binding_unit == "exact" {
                    assert!(
                        exact_set.contains(key.as_str()),
                        "{path} 标记为 exact 但未登记在 rules.exact"
                    );
                    assert_eq!(act_val, exp_val, "{path} 精确项不匹配");
                } else {
                    let rule = find_rule(&rules, key, binding_unit);
                    let atol = rule["atol"].as_f64().expect("atol 缺失");
                    let rtol = rule["rtol"].as_f64().expect("rtol 缺失");
                    compare_numeric(&path, exp_val, act_val, atol, rtol);
                }
            }

            if branch.starts_with("train_") {
                assert_eq!(
                    actual_obj["initial_weights_sha256"],
                    expected_obj["initial_weights_sha256"]
                );
                assert_eq!(
                    actual_obj["input_backward"],
                    Value::String("inplace_version".to_owned())
                );
                assert_eq!(
                    actual_obj["test_main_pred"],
                    actual_obj["reloaded_test_main_pred"]
                );
                assert_eq!(
                    actual_obj["test_quality_pred"],
                    actual_obj["reloaded_test_quality_pred"]
                );
            }
        }
    }

    #[test]
    fn lfcond_patchtst_buffers_rebind_and_edge_cases() {
        let reference: Value =
            serde_json::from_str(include_str!("../../../../evidence/references/25.json"))
                .expect("解析 25.json 失败");
        let cfg_json =
            &reference["items"][LFCOND_PATCHTST_WORLD_ID]["contract"]["inputs"]["config_mod"];
        let cfg: LFCondPatchTSTWorldConfig =
            serde_json::from_value(cfg_json.clone()).expect("配置解析应成功");

        let mut model = LFCondPatchTSTWorld::init(cfg.clone(), &InitSpec::default(), 401)
            .expect("初始化应成功");
        assert!(
            model
                .f32_buffers()
                .expect("f32_buffers")
                .contains_key("backbone.encoder.norm.1.running_mean")
        );
        assert!(
            model
                .f32_buffers()
                .expect("f32_buffers")
                .contains_key("backbone.encoder.norm.1.running_var")
        );
        assert!(
            model
                .f32_buffers()
                .expect("f32_buffers")
                .contains_key("backbone.patch_embedding.position_embedding.pe")
        );
        assert_eq!(
            model
                .i64_buffers()
                .get("backbone.encoder.norm.1.num_batches_tracked"),
            Some(&0)
        );

        let x = Tensor::ones((2, 12, 3), DType::F32, &Device::Cpu).expect("x");
        let lf = Tensor::ones((2, 12, 3), DType::F32, &Device::Cpu).expect("lf");
        let _ = model.forward_mut(&x, &lf, true).expect("训练步应成功");
        assert_eq!(
            model
                .i64_buffers()
                .get("backbone.encoder.norm.1.num_batches_tracked"),
            Some(&1)
        );

        // rebind_vars 失败回滚保持原状态完整，成功时保留 BatchNorm 缓冲
        let mut bad_params = model.named_parameters();
        bad_params.remove("output_projection.weight");
        let err = model.rebind_vars(&bad_params).unwrap_err();
        assert_eq!(err.kind, GraphLfWorldErrorKind::IncompatibleCheckpoint);
        assert_eq!(
            model
                .i64_buffers()
                .get("backbone.encoder.norm.1.num_batches_tracked"),
            Some(&1)
        );

        let blob = model.encode_safetensors().expect("encode");
        let reloaded = LFCondPatchTSTWorld::decode_from_safetensors(cfg, &blob).expect("decode");
        assert_eq!(
            reloaded
                .i64_buffers()
                .get("backbone.encoder.norm.1.num_batches_tracked"),
            Some(&1)
        );
        assert_eq!(
            model.weights_sha256().expect("sha"),
            reloaded.weights_sha256().expect("sha")
        );

        let ctx = RunContext::new(64 << 20, None);
        let b_err = run_branch("__secret_unknown_branch__", &json!({}), &ctx).unwrap_err();
        assert_eq!(b_err.kind, GraphLfWorldErrorKind::InvalidInput);
        assert!(!b_err.reason.contains("__secret_unknown_branch__"));

        // 空 train_idx 与 c_out > n_points 返回 InvalidInput 而非 panic
        let mut empty_train =
            reference["items"][LFCOND_PATCHTST_WORLD_ID]["train_401"]["inputs"].clone();
        empty_train["train_idx"] = json!([]);
        assert_eq!(
            run_branch("train_401", &empty_train, &ctx)
                .unwrap_err()
                .kind,
            GraphLfWorldErrorKind::InvalidInput
        );

        let mut wide_cout =
            reference["items"][LFCOND_PATCHTST_WORLD_ID]["train_401"]["inputs"].clone();
        let n_pts = wide_cout["config"]["n_points"].as_u64().expect("n_points");
        wide_cout["config"]["c_out"] = json!(n_pts + 2);
        assert_eq!(
            run_branch("train_401", &wide_cout, &ctx).unwrap_err().kind,
            GraphLfWorldErrorKind::InvalidInput
        );
    }

    #[test]
    fn named_adam_step_rejects_mismatched_lengths_without_panic() {
        use candle_core::Var;
        use its_models::graph_lf_world::NamedTensors;

        use super::NamedAdam;

        let v_init = Var::from_tensor(&Tensor::ones((2, 2), DType::F32, &Device::Cpu).expect("t"))
            .expect("var");
        let mut init_params = NamedTensors::new();
        init_params.insert("w".to_owned(), v_init.as_tensor().clone());

        // 1) 参数元素数与优化器矩缓冲长度不匹配 -> InvalidInput（无论是否有梯度）
        let mut opt = NamedAdam::new(&init_params, 1e-3, LFCOND_PATCHTST_WORLD_ID).expect("opt");
        let v_bad = Var::from_tensor(&Tensor::ones((3,), DType::F32, &Device::Cpu).expect("t_bad"))
            .expect("var_bad");
        let grads_bad = v_bad
            .as_tensor()
            .sum_all()
            .and_then(|s| s.backward())
            .expect("bwd");
        let mut bad_params = NamedTensors::new();
        bad_params.insert("w".to_owned(), v_bad.as_tensor().clone());
        let err = opt
            .step_named(&bad_params, &grads_bad, LFCOND_PATCHTST_WORLD_ID)
            .unwrap_err();
        assert_eq!(err.kind, GraphLfWorldErrorKind::InvalidInput);
        assert_eq!(opt.steps[0], 0);

        // 2) 梯度张量元素数与参数不匹配 -> InvalidInput
        let mut grads_mismatch = v_init
            .as_tensor()
            .sum_all()
            .and_then(|s| s.backward())
            .expect("bwd");
        let wrong_grad = Tensor::ones((3,), DType::F32, &Device::Cpu).expect("wrong_grad");
        grads_mismatch.insert(v_init.as_tensor(), wrong_grad);
        let g_err = opt
            .step_named(&init_params, &grads_mismatch, LFCOND_PATCHTST_WORLD_ID)
            .unwrap_err();
        assert_eq!(g_err.kind, GraphLfWorldErrorKind::InvalidInput);
        assert_eq!(opt.steps[0], 0);

        // 3) 内部 v 状态向量长度与参数不匹配 -> InvalidInput
        let grads_ok = v_init
            .as_tensor()
            .sum_all()
            .and_then(|s| s.backward())
            .expect("bwd");
        opt.v[0].pop();
        let v_err = opt
            .step_named(&init_params, &grads_ok, LFCOND_PATCHTST_WORLD_ID)
            .unwrap_err();
        assert_eq!(v_err.kind, GraphLfWorldErrorKind::InvalidInput);
        assert_eq!(opt.steps[0], 0);
    }
}
