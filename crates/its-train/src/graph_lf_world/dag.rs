//! DAG 训练、契约校验与 `4.0.1-cpu-8` 参考运行器（#25）。

use candle_core::{Device, Tensor, Var};
use its_core::RunContext;
use its_models::graph_lf_world::dag::{DAG_SOURCE_LICENSE, Dag, DagConfig};
use its_models::graph_lf_world::{
    DAG_ID, GraphLfWorldError, GraphLfWorldErrorKind, GraphLfWorldModel, NamedTensors,
    weights_sha256,
};
use serde_json::{Map, Value, json};

use crate::mamba::{
    AdamOptimizer, mae_rmse_f64, make_norm_series, mse_loss, parse_f32_tensor, parse_f64_vec,
    parse_usize_vec, require_f64, require_obj_field, require_str, require_u64, require_usize,
    tensor_all_finite, tensor_to_json,
};

use super::{build_windows, glw_c_err, parse_init_spec};

const DAG_KEY_WEIGHTS: [&str; 4] = [
    "temporal_encoder.x_patch_embedding.value_embedding.weight",
    "temporal_encoder.x_head.linear.weight",
    "cov_encoder.history_projection.feature_proj.weight",
    "cov_encoder.future_projection.sequence_proj.weight",
];

fn cfg_err(field: &str, reason: &str) -> GraphLfWorldError {
    GraphLfWorldError::new(GraphLfWorldErrorKind::InvalidConfig, field, DAG_ID, reason)
}

fn input_err(field: &str, reason: &str) -> GraphLfWorldError {
    GraphLfWorldError::new(GraphLfWorldErrorKind::InvalidInput, field, DAG_ID, reason)
}

fn tensor_abs_sum_f64(t: &Tensor, field: &str) -> Result<f64, GraphLfWorldError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|c| c.flatten_all())
        .and_then(|c| c.to_vec1::<f32>())
        .map_err(|e| glw_c_err(DAG_ID, field, e))?;
    Ok(vals.into_iter().map(|v| (v as f64).abs()).sum())
}

fn max_abs_diff_f64(a: &Tensor, b: &Tensor, field: &str) -> Result<f64, GraphLfWorldError> {
    let vals = a
        .detach()
        .sub(&b.detach())
        .and_then(|d| d.abs())
        .and_then(|d| d.flatten_all())
        .and_then(|d| d.to_vec1::<f32>())
        .map_err(|e| glw_c_err(DAG_ID, field, e))?;
    Ok(vals.into_iter().fold(0.0_f64, |acc, v| acc.max(v as f64)))
}

fn checked_mul3(a: usize, b: usize, c: usize, field: &str) -> Result<usize, GraphLfWorldError> {
    a.checked_mul(b)
        .and_then(|v| v.checked_mul(c))
        .ok_or_else(|| input_err(field, "张量元素数溢出"))
}

fn expect_invalid_config(
    bad_cfg: DagConfig,
    spec: &its_models::graph_lf_world::InitSpec,
    seed: u64,
    tag: &'static str,
) -> Result<&'static str, GraphLfWorldError> {
    match Dag::init(bad_cfg, spec, seed) {
        Err(ref e) if e.kind == GraphLfWorldErrorKind::InvalidConfig => Ok(tag),
        Err(other) => Err(other),
        Ok(_) => Err(cfg_err("config", "DAG 未拦截预期非法配置")),
    }
}

fn run_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    let cfg_val = require_obj_field(inputs, "config", DAG_ID).map_err(GraphLfWorldError::from)?;
    let cfg: DagConfig =
        serde_json::from_value(cfg_val.clone()).map_err(|_| cfg_err("config", "DAG 配置无效"))?;
    let cfg_f_val =
        require_obj_field(inputs, "config_future", DAG_ID).map_err(GraphLfWorldError::from)?;
    let cfg_f: DagConfig = serde_json::from_value(cfg_f_val.clone())
        .map_err(|_| cfg_err("config_future", "DAG 未来模式配置无效"))?;
    let spec = parse_init_spec(inputs, DAG_ID)?;
    let seed = require_u64(inputs, "init_seed", DAG_ID).map_err(GraphLfWorldError::from)?;
    let x = parse_f32_tensor(
        require_obj_field(inputs, "x", DAG_ID).map_err(GraphLfWorldError::from)?,
        "x",
        DAG_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let exog_future = parse_f32_tensor(
        require_obj_field(inputs, "exog_future", DAG_ID).map_err(GraphLfWorldError::from)?,
        "exog_future",
        DAG_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let exog_perturbed = parse_f32_tensor(
        require_obj_field(inputs, "exog_future_perturbed", DAG_ID)
            .map_err(GraphLfWorldError::from)?,
        "exog_future_perturbed",
        DAG_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let const_x = parse_f32_tensor(
        require_obj_field(inputs, "const_x", DAG_ID).map_err(GraphLfWorldError::from)?,
        "const_x",
        DAG_ID,
    )
    .map_err(GraphLfWorldError::from)?;

    let m_h = Dag::init(cfg.clone(), &spec, seed)?;
    let (p_hist, a_hist, attn_l0_opt) = m_h.forward_with_attn(&x, None, None, None, false)?;
    let attn_l0 = attn_l0_opt.ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            "attn_weights_l0",
            DAG_ID,
            "未能捕获时间编码器首层注意力权重",
        )
    })?;

    let batch = x.dim(0).map_err(|e| glw_c_err(DAG_ID, "x_batch", e))?;
    let x_mark_dec = Tensor::full(9.0_f32, (batch, cfg.pred_len, 1), &Device::Cpu)
        .map_err(|e| glw_c_err(DAG_ID, "x_mark_dec", e))?;
    let (p_hist_m, a_hist_m) = m_h.forward(&x, None, None, Some(&x_mark_dec), false)?;
    let (const_out, _) = m_h.forward(&const_x, None, None, None, false)?;
    let const_all_finite =
        tensor_all_finite(&const_out, DAG_ID, "const_out").map_err(GraphLfWorldError::from)?;

    let aux_hist_val = a_hist
        .to_scalar::<f32>()
        .map_err(|e| glw_c_err(DAG_ID, "aux_hist", e))? as f64;
    let aux_hist_m_val = a_hist_m
        .to_scalar::<f32>()
        .map_err(|e| glw_c_err(DAG_ID, "aux_hist_m", e))? as f64;
    let xm_inv = max_abs_diff_f64(&p_hist, &p_hist_m, "xm_inv")? == 0.0
        && (aux_hist_val - aux_hist_m_val).abs() == 0.0;

    let m_f = Dag::init(cfg_f, &spec, seed)?;
    let (p_fut, a_fut) = m_f.forward(&x, None, Some(&exog_future), None, false)?;
    let (p_fut_pt, _) = m_f.forward(&x, None, Some(&exog_perturbed), None, false)?;
    let (_, _, t_loss) = m_f.temporal_encoder_forward(&x, Some(&exog_future), true)?;
    let (_, c_loss) = m_f.cov_encoder_forward(&x, &exog_future, true)?;
    let aux_fut_val = a_fut
        .to_scalar::<f32>()
        .map_err(|e| glw_c_err(DAG_ID, "aux_future", e))? as f64;
    let t_loss_val = t_loss
        .to_scalar::<f32>()
        .map_err(|e| glw_c_err(DAG_ID, "t_loss", e))? as f64;
    let c_loss_val = c_loss
        .to_scalar::<f32>()
        .map_err(|e| glw_c_err(DAG_ID, "c_loss", e))? as f64;
    let expected_aux = ((t_loss_val as f32 + c_loss_val as f32) * (cfg.beta as f32)) as f64;
    let beta_exact = (aux_fut_val - expected_aux).abs() <= 1e-7;

    let x_var = Var::from_tensor(&x).map_err(|e| glw_c_err(DAG_ID, "x_var", e))?;
    let (pf, af) = m_f.forward(x_var.as_tensor(), None, Some(&exog_future), None, true)?;
    let grads = pf
        .sum_all()
        .and_then(|s| s.add(&af))
        .and_then(|l| l.backward())
        .map_err(|e| glw_c_err(DAG_ID, "bwd_check", e))?;
    let bwd_ok = match grads.get(x_var.as_tensor()) {
        None => false,
        Some(g) => {
            tensor_all_finite(g, DAG_ID, "bwd_x_grad").map_err(GraphLfWorldError::from)?
                && tensor_abs_sum_f64(g, "bwd_x_grad")? > 0.0
        }
    };

    let mut cfg_sd = cfg.clone();
    cfg_sd.series_dim = 2;
    let invalid_series_dim_error =
        expect_invalid_config(cfg_sd, &spec, seed, "invalid_series_dim")?;

    let mut cfg_no_exog = cfg.clone();
    cfg_no_exog.enc_in = 1;
    let no_exog_error = expect_invalid_config(cfg_no_exog, &spec, seed, "no_exog")?;

    let mut cfg_short = cfg.clone();
    cfg_short.seq_len = 2;
    let short_seq_error = expect_invalid_config(cfg_short, &spec, seed, "short_seq")?;

    let mut cfg_single = cfg.clone();
    cfg_single.use_t = false;
    let single_branch_error = expect_invalid_config(cfg_single, &spec, seed, "single_branch")?;

    let mut cfg_crit = cfg;
    cfg_crit.criterion = Some("NOPE".into());
    let unknown_criterion_error =
        expect_invalid_config(cfg_crit, &spec, seed, "unknown_criterion")?;

    let missing_x_dec_train_error = match m_f.forward(&x, None, None, None, true) {
        Err(ref e) if e.kind == GraphLfWorldErrorKind::InvalidInput => "missing_x_dec_train",
        Err(other) => return Err(other),
        Ok(_) => return Err(input_err("x_dec", "DAG 训练缺 x_dec 未报错")),
    };

    Ok(json!({
        "compute_layer": "native_pytorch_cpu",
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "const_all_finite": const_all_finite,
        "source_license": DAG_SOURCE_LICENSE,
        "pred_hist": tensor_to_json(&p_hist, DAG_ID, "pred_hist").map_err(GraphLfWorldError::from)?,
        "aux_hist": aux_hist_val,
        "historical_aux_zero": aux_hist_val == 0.0,
        "pred_future": tensor_to_json(&p_fut, DAG_ID, "pred_future").map_err(GraphLfWorldError::from)?,
        "aux_future": aux_fut_val,
        "pred_future_perturbed": tensor_to_json(&p_fut_pt, DAG_ID, "pred_future_perturbed").map_err(GraphLfWorldError::from)?,
        "attn_weights_l0": tensor_to_json(&attn_l0, DAG_ID, "attn_weights_l0").map_err(GraphLfWorldError::from)?,
        "x_mark_dec_invariant": xm_inv,
        "beta_scale_exact": beta_exact,
        "invalid_series_dim_error": invalid_series_dim_error,
        "no_exog_error": no_exog_error,
        "short_seq_error": short_seq_error,
        "single_branch_error": single_branch_error,
        "unknown_criterion_error": unknown_criterion_error,
        "missing_x_dec_train_error": missing_x_dec_train_error,
        "const_output": tensor_to_json(&const_out, DAG_ID, "const_output").map_err(GraphLfWorldError::from)?,
    }))
}

fn key_weights_json(params: &NamedTensors) -> Result<Map<String, Value>, GraphLfWorldError> {
    let mut out = Map::new();
    for key in DAG_KEY_WEIGHTS {
        let t = params.get(key).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                key,
                DAG_ID,
                "缺少关键权重",
            )
        })?;
        out.insert(
            key.to_owned(),
            tensor_to_json(t, DAG_ID, key).map_err(GraphLfWorldError::from)?,
        );
    }
    Ok(out)
}

fn run_train(inputs: &Value, ctx: &RunContext) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    let opt_name = require_str(inputs, "optimizer", DAG_ID).map_err(GraphLfWorldError::from)?;
    if opt_name != "adam" {
        return Err(cfg_err("optimizer", "仅支持 adam 优化器"));
    }
    let cfg_val = require_obj_field(inputs, "config", DAG_ID).map_err(GraphLfWorldError::from)?;
    let cfg: DagConfig =
        serde_json::from_value(cfg_val.clone()).map_err(|_| cfg_err("config", "DAG 配置无效"))?;
    cfg.validate()?;
    let ch = cfg.enc_in;
    let endo = cfg.series_dim;
    let exog_dim = cfg.exog_dim();

    let spec = parse_init_spec(inputs, DAG_ID)?;
    let seed = require_u64(inputs, "init_seed", DAG_ID).map_err(GraphLfWorldError::from)?;
    let values = parse_f64_vec(inputs, "values", DAG_ID).map_err(GraphLfWorldError::from)?;
    let train_end = require_usize(inputs, "train_end", DAG_ID).map_err(GraphLfWorldError::from)?;
    let train_idx =
        parse_usize_vec(inputs, "train_idx", DAG_ID).map_err(GraphLfWorldError::from)?;
    let val_idx = parse_usize_vec(inputs, "val_idx", DAG_ID).map_err(GraphLfWorldError::from)?;
    let test_idx = parse_usize_vec(inputs, "test_idx", DAG_ID).map_err(GraphLfWorldError::from)?;
    let batch_size =
        require_usize(inputs, "batch_size", DAG_ID).map_err(GraphLfWorldError::from)?;
    let epochs = require_usize(inputs, "epochs", DAG_ID).map_err(GraphLfWorldError::from)?;
    let lr = require_f64(inputs, "lr", DAG_ID).map_err(GraphLfWorldError::from)?;
    let window_seed_offset =
        require_f64(inputs, "window_seed_offset", DAG_ID).map_err(GraphLfWorldError::from)?;
    let missing_key =
        require_str(inputs, "missing_key", DAG_ID).map_err(GraphLfWorldError::from)?;

    if batch_size == 0 || epochs == 0 {
        return Err(input_err("train", "epochs 与 batch_size 必须为正"));
    }

    let (mean, scale, norm) =
        make_norm_series(&values, train_end, DAG_ID).map_err(GraphLfWorldError::from)?;
    let (xs, ys) = build_windows(&norm, cfg.seq_len, cfg.pred_len, ch, window_seed_offset);
    let win_count = xs.len();
    for (label, idxs) in [
        ("train_idx", &train_idx),
        ("val_idx", &val_idx),
        ("test_idx", &test_idx),
    ] {
        if idxs.is_empty() || idxs.iter().any(|&i| i >= win_count) {
            return Err(input_err(label, "窗口索引为空或越界"));
        }
    }

    let slice_x = |idxs: &[usize]| -> Result<Tensor, GraphLfWorldError> {
        let cap = checked_mul3(idxs.len(), cfg.seq_len, ch, "batch_x")?;
        let mut flat = Vec::with_capacity(cap);
        for &i in idxs {
            for row in &xs[i] {
                flat.extend_from_slice(row);
            }
        }
        Tensor::from_vec(flat, (idxs.len(), cfg.seq_len, ch), &Device::Cpu)
            .map_err(|e| glw_c_err(DAG_ID, "batch_x", e))
    };
    let slice_y = |idxs: &[usize]| -> Result<Tensor, GraphLfWorldError> {
        let cap = checked_mul3(idxs.len(), cfg.pred_len, ch, "batch_y")?;
        let mut flat = Vec::with_capacity(cap);
        for &i in idxs {
            for row in &ys[i] {
                flat.extend_from_slice(row);
            }
        }
        Tensor::from_vec(flat, (idxs.len(), cfg.pred_len, ch), &Device::Cpu)
            .map_err(|e| glw_c_err(DAG_ID, "batch_y", e))
    };

    let mut model = Dag::init(cfg.clone(), &spec, seed)?;
    let init_params = model.named_parameters();
    let init_sha = weights_sha256(&init_params, DAG_ID).map_err(GraphLfWorldError::from)?;
    let mut opt = AdamOptimizer::new(&init_params, lr, DAG_ID).map_err(GraphLfWorldError::from)?;

    let mut batch_losses = Vec::new();
    let mut batch_main_losses = Vec::new();
    let mut batch_aux_losses = Vec::new();
    let mut first_pred = Value::Null;
    let mut input_grad = Value::Null;
    let mut first_grad_l2 = Value::Null;
    let mut first_updated_l2 = Value::Null;
    let mut key_w = Value::Null;
    let mut val_maes = Vec::with_capacity(epochs);
    let mut val_rmses = Vec::with_capacity(epochs);
    let mut best_rmse = f64::INFINITY;
    let mut best_epoch = 0usize;
    let mut best_state = opt.snapshot_map(DAG_ID).map_err(GraphLfWorldError::from)?;
    let mut is_first = true;

    for epoch in 1..=epochs {
        ctx.check().map_err(GraphLfWorldError::from)?;
        for chunk in train_idx.chunks(batch_size) {
            ctx.check().map_err(GraphLfWorldError::from)?;
            let bx_raw = slice_x(chunk)?;
            let by = slice_y(chunk)?;
            let b_exo = by
                .narrow(2, endo, exog_dim)
                .and_then(|t| t.contiguous())
                .map_err(|e| glw_c_err(DAG_ID, "b_exo", e))?;
            let b_endo = by
                .narrow(2, 0, endo)
                .and_then(|t| t.contiguous())
                .map_err(|e| glw_c_err(DAG_ID, "b_endo", e))?;

            let bx_var = if is_first {
                Some(Var::from_tensor(&bx_raw).map_err(|e| glw_c_err(DAG_ID, "bx_var", e))?)
            } else {
                None
            };
            let bx = match &bx_var {
                Some(v) => v.as_tensor().clone(),
                None => bx_raw,
            };
            model.rebind_vars(&opt.params_map())?;
            let (pred, aux) = model.forward(&bx, None, Some(&b_exo), None, true)?;
            let main_loss = mse_loss(&pred, &b_endo, DAG_ID).map_err(GraphLfWorldError::from)?;
            let loss = main_loss
                .add(&aux)
                .map_err(|e| glw_c_err(DAG_ID, "total_loss", e))?;

            let ml_val = main_loss
                .to_scalar::<f32>()
                .map_err(|e| glw_c_err(DAG_ID, "main_loss", e))? as f64;
            let al_val = aux
                .to_scalar::<f32>()
                .map_err(|e| glw_c_err(DAG_ID, "aux_loss", e))? as f64;
            let l_val = loss
                .to_scalar::<f32>()
                .map_err(|e| glw_c_err(DAG_ID, "loss", e))? as f64;
            if !l_val.is_finite() || !ml_val.is_finite() || !al_val.is_finite() {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::Tensor,
                    "loss",
                    DAG_ID,
                    "训练损失出现非有限值",
                ));
            }
            let grads = loss
                .backward()
                .map_err(|e| glw_c_err(DAG_ID, "backward", e))?;
            batch_main_losses.push(ml_val);
            batch_aux_losses.push(al_val);
            batch_losses.push(l_val);

            if is_first {
                first_pred =
                    tensor_to_json(&pred, DAG_ID, "first_pred").map_err(GraphLfWorldError::from)?;
                if let Some(v) = &bx_var {
                    let g = grads.get(v.as_tensor()).ok_or_else(|| {
                        GraphLfWorldError::new(
                            GraphLfWorldErrorKind::Tensor,
                            "input_gradient",
                            DAG_ID,
                            "缺少输入梯度",
                        )
                    })?;
                    input_grad = tensor_to_json(g, DAG_ID, "input_gradient")
                        .map_err(GraphLfWorldError::from)?;
                }
                first_grad_l2 = Value::Object(
                    opt.grad_l2_map(&grads, DAG_ID)
                        .map_err(GraphLfWorldError::from)?,
                );
                opt.step(&grads, DAG_ID).map_err(GraphLfWorldError::from)?;
                first_updated_l2 =
                    Value::Object(opt.param_l2_map(DAG_ID).map_err(GraphLfWorldError::from)?);
                let snap = opt.snapshot_map(DAG_ID).map_err(GraphLfWorldError::from)?;
                key_w = Value::Object(key_weights_json(&snap)?);
                is_first = false;
            } else {
                opt.step(&grads, DAG_ID).map_err(GraphLfWorldError::from)?;
            }
        }

        let cur_snap = opt.snapshot_map(DAG_ID).map_err(GraphLfWorldError::from)?;
        let eval_model = Dag::from_named(cfg.clone(), &cur_snap)?;
        let vx = slice_x(&val_idx)?;
        let vy = slice_y(&val_idx)?;
        let v_endo = vy
            .narrow(2, 0, endo)
            .and_then(|t| t.contiguous())
            .and_then(|t| t.affine(scale, mean))
            .map_err(|e| glw_c_err(DAG_ID, "v_endo", e))?;
        let (vp_norm, _) = eval_model.forward(&vx, None, None, None, false)?;
        let vp = vp_norm
            .affine(scale, mean)
            .map_err(|e| glw_c_err(DAG_ID, "vp", e))?;
        let (vmae, vrmse) = mae_rmse_f64(&vp, &v_endo, DAG_ID).map_err(GraphLfWorldError::from)?;
        val_maes.push(vmae);
        val_rmses.push(vrmse);
        if vrmse < best_rmse {
            best_rmse = vrmse;
            best_epoch = epoch;
            best_state = cur_snap;
        }
    }

    let best_model = Dag::from_named(cfg.clone(), &best_state)?;
    let tx = slice_x(&test_idx)?;
    let ty = slice_y(&test_idx)?;
    let t_endo = ty
        .narrow(2, 0, endo)
        .and_then(|t| t.contiguous())
        .and_then(|t| t.affine(scale, mean))
        .map_err(|e| glw_c_err(DAG_ID, "t_endo", e))?;
    let (tp_norm, _) = best_model.forward(&tx, None, None, None, false)?;
    let tp = tp_norm
        .affine(scale, mean)
        .map_err(|e| glw_c_err(DAG_ID, "tp", e))?;
    let (tmae, trmse) = mae_rmse_f64(&tp, &t_endo, DAG_ID).map_err(GraphLfWorldError::from)?;

    let reloaded = Dag::from_named(cfg.clone(), &best_state)?;
    let (rtp_norm, _) = reloaded.forward(&tx, None, None, None, false)?;
    let rtp = rtp_norm
        .affine(scale, mean)
        .map_err(|e| glw_c_err(DAG_ID, "rtp", e))?;

    let mut bad_state = best_state.clone();
    if bad_state.remove(missing_key).is_none() {
        return Err(input_err("missing_key", "missing_key 不存在于模型状态字典"));
    }
    let missing_key_error = match Dag::from_named(cfg, &bad_state) {
        Err(ref e) if e.kind == GraphLfWorldErrorKind::IncompatibleCheckpoint => "missing_key",
        Err(other) => return Err(other),
        Ok(_) => {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                "missing_key",
                DAG_ID,
                "缺键检查点未被拦截",
            ));
        }
    };

    Ok(json!({
        "mean": mean,
        "scale": scale,
        "initial_weights_sha256": init_sha,
        "batch_losses": batch_losses,
        "batch_main_losses": batch_main_losses,
        "batch_aux_losses": batch_aux_losses,
        "first_pred": first_pred,
        "input_gradient": input_grad,
        "first_grad_l2": first_grad_l2,
        "first_updated_l2": first_updated_l2,
        "key_updated_weights": key_w,
        "selected_epoch": best_epoch,
        "val_maes": val_maes,
        "val_rmses": val_rmses,
        "test_pred": tensor_to_json(&tp, DAG_ID, "test_pred").map_err(GraphLfWorldError::from)?,
        "test_mae": tmae,
        "test_rmse": trmse,
        "reloaded_test_pred": tensor_to_json(&rtp, DAG_ID, "reloaded_test_pred").map_err(GraphLfWorldError::from)?,
        "missing_key_error": missing_key_error,
    }))
}

pub fn run_branch(
    branch: &str,
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    match branch {
        "contract" => run_contract(inputs, ctx),
        "train_401" | "train_402" | "train_403" => run_train(inputs, ctx),
        _ => Err(input_err("branch", "不支持的 DAG 参考分支")),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    use its_core::RunContext;
    use its_models::graph_lf_world::DAG_ID;
    use serde_json::{Value, json};

    use super::run_branch;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn load_json(rel: &str) -> Value {
        let raw = std::fs::read(repo_root().join(rel)).expect("read evidence json");
        serde_json::from_slice(&raw).expect("parse evidence json")
    }

    fn lookup_rule(
        rules_doc: &Value,
        model_id: &str,
        field: &str,
        binding_unit: &str,
    ) -> (f64, f64) {
        let mapped_unit = match binding_unit {
            "sample" | "metric" => "synthetic",
            other => other,
        };
        let rules = rules_doc["rules"].as_array().expect("rules array");
        let matched: Vec<&Value> = rules
            .iter()
            .filter(|r| {
                r["id"].as_str() == Some(model_id)
                    && r["task"].as_str() == Some("long_term_forecast")
                    && r["output"].as_str() == Some(field)
                    && r["device"].as_str() == Some("cpu")
                    && r["precision"].as_str() == Some("float32")
                    && r["unit"].as_str() == Some(mapped_unit)
            })
            .collect();
        assert_eq!(
            matched.len(),
            1,
            "expected unique tolerance rule for {model_id}/{field} ({mapped_unit}), found {}",
            matched.len()
        );
        let atol = matched[0]["atol"].as_f64().expect("atol f64");
        let rtol = matched[0]["rtol"].as_f64().expect("rtol f64");
        (atol, rtol)
    }

    fn assert_exact_value(expected: &Value, actual: &Value, path: &str) {
        match (expected, actual) {
            (Value::Bool(a), Value::Bool(b)) => assert_eq!(a, b, "exact bool mismatch at {path}"),
            (Value::String(a), Value::String(b)) => {
                assert_eq!(a, b, "exact string mismatch at {path}")
            }
            (Value::Null, Value::Null) => {}
            (Value::Number(a), Value::Number(b)) => {
                if let (Some(ai), Some(bi)) = (a.as_i64(), b.as_i64()) {
                    assert_eq!(ai, bi, "exact int mismatch at {path}");
                } else if let (Some(au), Some(bu)) = (a.as_u64(), b.as_u64()) {
                    assert_eq!(au, bu, "exact uint mismatch at {path}");
                } else if a.is_f64() && b.is_f64() {
                    let af = a.as_f64().expect("expected f64");
                    let bf = b.as_f64().expect("actual f64");
                    assert_eq!(af, bf, "exact float mismatch at {path}");
                } else {
                    panic!("exact number type mismatch at {path}: expected {a:?}, got {b:?}");
                }
            }
            (Value::Array(ea), Value::Array(aa)) => {
                assert_eq!(ea.len(), aa.len(), "exact array length mismatch at {path}");
                for (i, (ev, av)) in ea.iter().zip(aa.iter()).enumerate() {
                    assert_exact_value(ev, av, &format!("{path}[{i}]"));
                }
            }
            (Value::Object(eo), Value::Object(ao)) => {
                let ek: BTreeSet<&String> = eo.keys().collect();
                let ak: BTreeSet<&String> = ao.keys().collect();
                assert_eq!(ek, ak, "exact object keys mismatch at {path}");
                for (k, ev) in eo {
                    assert_exact_value(ev, &ao[k], &format!("{path}.{k}"));
                }
            }
            _ => panic!("exact type mismatch at {path}: expected {expected:?}, got {actual:?}"),
        }
    }

    fn assert_numeric_value(expected: &Value, actual: &Value, atol: f64, rtol: f64, path: &str) {
        match (expected, actual) {
            (Value::Number(a), Value::Number(b)) => {
                let af = a.as_f64().expect("expected float");
                let bf = b.as_f64().expect("actual float");
                assert!(
                    af.is_finite() && bf.is_finite(),
                    "non-finite value at {path}: ref={af}, actual={bf}"
                );
                let delta = (af - bf).abs();
                let bound = atol + rtol * af.abs();
                assert!(
                    delta <= bound,
                    "tolerance exceeded at {path}: ref={af}, actual={bf}, delta={delta:.3e} > bound={bound:.3e} (atol={atol:.1e}, rtol={rtol:.1e})"
                );
            }
            (Value::Array(ea), Value::Array(aa)) => {
                assert_eq!(ea.len(), aa.len(), "array len mismatch at {path}");
                for (i, (ev, av)) in ea.iter().zip(aa.iter()).enumerate() {
                    assert_numeric_value(ev, av, atol, rtol, &format!("{path}[{i}]"));
                }
            }
            (Value::Object(eo), Value::Object(ao)) => {
                let ek: BTreeSet<&String> = eo.keys().collect();
                let ak: BTreeSet<&String> = ao.keys().collect();
                assert_eq!(ek, ak, "object keys mismatch at {path}");
                for (k, ev) in eo {
                    assert_numeric_value(ev, &ao[k], atol, rtol, &format!("{path}.{k}"));
                }
            }
            _ => panic!("numeric type mismatch at {path}: expected {expected:?}, got {actual:?}"),
        }
    }

    #[test]
    fn dag_matches_all_frozen_branches_against_rules() {
        let ref_doc = load_json("evidence/references/25.json");
        let rules_doc = load_json("evidence/rules/4.0.1-cpu-8.json");
        let bindings = rules_doc["tickets"]["25"]["bindings"][DAG_ID]
            .as_object()
            .expect("DAG bindings");
        let model_cases = ref_doc["items"][DAG_ID].as_object().expect("DAG cases");
        let ctx = RunContext::new(256 << 20, None);

        for branch in ["contract", "train_401", "train_402", "train_403"] {
            let case = model_cases
                .get(branch)
                .unwrap_or_else(|| panic!("missing branch {branch}"));
            let actual = run_branch(branch, &case["inputs"], &ctx)
                .unwrap_or_else(|e| panic!("DAG branch {branch} failed: {e}"));
            let expected_obj = case["outputs"]
                .as_object()
                .expect("expected outputs object");
            let actual_obj = actual.as_object().expect("actual outputs object");
            let ek: BTreeSet<&String> = expected_obj.keys().collect();
            let ak: BTreeSet<&String> = actual_obj.keys().collect();
            assert_eq!(ek, ak, "DAG/{branch} output keys mismatch");

            for (field, expected_val) in expected_obj {
                let actual_val = &actual_obj[field];
                let unit = bindings
                    .get(field)
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("missing rule binding for DAG/{field}"));
                let path = format!("DAG.{branch}.{field}");
                if unit == "exact" {
                    assert_exact_value(expected_val, actual_val, &path);
                } else {
                    let (atol, rtol) = lookup_rule(&rules_doc, DAG_ID, field, unit);
                    assert_numeric_value(expected_val, actual_val, atol, rtol, &path);
                }
            }
        }
    }

    #[test]
    fn dag_rejects_unknown_branch_and_nonzero_dropout() {
        let ctx = RunContext::new(64 << 20, None);
        assert!(run_branch("unknown_branch", &json!({}), &ctx).is_err());

        let ref_doc = load_json("evidence/references/25.json");
        let mut bad_inputs = ref_doc["items"][DAG_ID]["contract"]["inputs"].clone();
        bad_inputs["config"]["dropout"] = json!(0.1);
        assert!(run_branch("contract", &bad_inputs, &ctx).is_err());
    }

    #[test]
    fn dag_trait_criteria_and_rebind_vars() {
        use candle_core::{DType, Device, Tensor, Var};
        use its_models::graph_lf_world::dag::{Dag, DagConfig};
        use its_models::graph_lf_world::{GraphLfWorldModel, InitSpec};

        let ref_doc = load_json("evidence/references/25.json");
        let mut base_cfg: DagConfig = serde_json::from_value(
            ref_doc["items"][DAG_ID]["contract"]["inputs"]["config"].clone(),
        )
        .expect("base cfg");
        let spec = InitSpec::default();
        let x = Tensor::ones((2, 12, 3), DType::F32, &Device::Cpu).expect("x");
        let exog = Tensor::zeros((2, 4, 2), DType::F32, &Device::Cpu).expect("exog");

        for crit in ["MSE", "HUBER"] {
            base_cfg.criterion = Some(crit.into());
            let mut m = Dag::init(base_cfg.clone(), &spec, 401).expect("init dag");
            assert_eq!(m.id(), DAG_ID);
            assert_eq!(m.task(), "long_term_forecast");
            assert_eq!(m.input_channels(), 3);
            assert_eq!(m.f32_buffers().expect("buffers").len(), 2);
            assert!(m.config_json().expect("config_json").is_object());
            let sha = m.weights_sha256().expect("sha");
            let params = m.named_parameters();
            m.rebind_vars(&params).expect("rebind");
            assert_eq!(m.weights_sha256().expect("sha2"), sha);

            let xv = Var::from_tensor(&x).expect("xv");
            let (pred, aux) = m
                .forward(xv.as_tensor(), None, Some(&exog), None, true)
                .expect("train fwd");
            let grads = pred
                .sum_all()
                .and_then(|s| s.add(&aux))
                .and_then(|l| l.backward())
                .expect("bwd");
            assert!(grads.get(xv.as_tensor()).is_some());
        }
    }
}
