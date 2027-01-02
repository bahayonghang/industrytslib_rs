//! GTFTS 训练、契约校验与 `4.0.1-cpu-8` 参考运行器（#25）。

use candle_core::{Device, Tensor, Var};
use its_core::RunContext;
use its_models::graph_lf_world::gtfts::{
    GTFTS_SOURCE_LICENSE, Gtfts, GtftsConfig, build_graphs, compute_stft_batch,
};
use its_models::graph_lf_world::{
    GTFTS_ID, GraphLfWorldError, GraphLfWorldErrorKind, GraphLfWorldModel, NamedTensors,
    weights_sha256,
};
use serde_json::{Map, Value, json};

use crate::mamba::{
    AdamOptimizer, mae_rmse_f64, make_norm_series, mse_loss, parse_f32_tensor, parse_f64_vec,
    parse_usize_vec, require_f64, require_obj_field, require_str, require_u64, require_usize,
    tensor_all_finite, tensor_to_json,
};

use super::{build_windows, glw_c_err, parse_init_spec};

const GTFTS_KEY_WEIGHTS: [&str; 4] = [
    "time_gat.gat1.proj.weight",
    "freq_gat.gat1.attn.weight",
    "fusion.fc1.weight",
    "projection.weight",
];

fn cfg_err(field: &str, reason: &str) -> GraphLfWorldError {
    GraphLfWorldError::new(
        GraphLfWorldErrorKind::InvalidConfig,
        field,
        GTFTS_ID,
        reason,
    )
}

fn input_err(field: &str, reason: &str) -> GraphLfWorldError {
    GraphLfWorldError::new(GraphLfWorldErrorKind::InvalidInput, field, GTFTS_ID, reason)
}

fn tensor_abs_sum_f64(t: &Tensor, field: &str) -> Result<f64, GraphLfWorldError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|c| c.flatten_all())
        .and_then(|c| c.to_vec1::<f32>())
        .map_err(|e| glw_c_err(GTFTS_ID, field, e))?;
    Ok(vals.into_iter().map(|v| (v as f64).abs()).sum())
}

fn max_abs_diff_f64(a: &Tensor, b: &Tensor, field: &str) -> Result<f64, GraphLfWorldError> {
    let vals = a
        .detach()
        .sub(&b.detach())
        .and_then(|d| d.abs())
        .and_then(|d| d.flatten_all())
        .and_then(|d| d.to_vec1::<f32>())
        .map_err(|e| glw_c_err(GTFTS_ID, field, e))?;
    Ok(vals.into_iter().fold(0.0_f64, |acc, v| acc.max(v as f64)))
}

fn is_binary_01(t: &Tensor, field: &str) -> Result<bool, GraphLfWorldError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|c| c.flatten_all())
        .and_then(|c| c.to_vec1::<f32>())
        .map_err(|e| glw_c_err(GTFTS_ID, field, e))?;
    Ok(vals.into_iter().all(|v| v == 0.0_f32 || v == 1.0_f32))
}

fn checked_mul3(a: usize, b: usize, c: usize, field: &str) -> Result<usize, GraphLfWorldError> {
    a.checked_mul(b)
        .and_then(|v| v.checked_mul(c))
        .ok_or_else(|| input_err(field, "张量元素数溢出"))
}

fn expect_invalid_config(
    bad_cfg: GtftsConfig,
    spec: &its_models::graph_lf_world::InitSpec,
    seed: u64,
    tag: &'static str,
) -> Result<&'static str, GraphLfWorldError> {
    match Gtfts::init(bad_cfg, spec, seed) {
        Err(ref e) if e.kind == GraphLfWorldErrorKind::InvalidConfig => Ok(tag),
        Err(other) => Err(other),
        Ok(_) => Err(cfg_err("config", "GTFTS 未拦截预期非法配置")),
    }
}

fn run_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    let cfg_val = require_obj_field(inputs, "config", GTFTS_ID).map_err(GraphLfWorldError::from)?;
    let cfg: GtftsConfig =
        serde_json::from_value(cfg_val.clone()).map_err(|_| cfg_err("config", "GTFTS 配置无效"))?;
    let cfg_short_val = require_obj_field(inputs, "config_short_nfft", GTFTS_ID)
        .map_err(GraphLfWorldError::from)?;
    let cfg_short: GtftsConfig = serde_json::from_value(cfg_short_val.clone())
        .map_err(|_| cfg_err("config_short_nfft", "GTFTS 短窗配置无效"))?;
    let spec = parse_init_spec(inputs, GTFTS_ID)?;
    let seed = require_u64(inputs, "init_seed", GTFTS_ID).map_err(GraphLfWorldError::from)?;
    let x = parse_f32_tensor(
        require_obj_field(inputs, "x", GTFTS_ID).map_err(GraphLfWorldError::from)?,
        "x",
        GTFTS_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let y_future = parse_f32_tensor(
        require_obj_field(inputs, "y_future", GTFTS_ID).map_err(GraphLfWorldError::from)?,
        "y_future",
        GTFTS_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let const_x = parse_f32_tensor(
        require_obj_field(inputs, "const_x", GTFTS_ID).map_err(GraphLfWorldError::from)?,
        "const_x",
        GTFTS_ID,
    )
    .map_err(GraphLfWorldError::from)?;

    let m = Gtfts::init(cfg.clone(), &spec, seed)?;
    let series = x
        .permute((0, 2, 1))
        .and_then(|t| t.contiguous())
        .map_err(|e| glw_c_err(GTFTS_ID, "series", e))?;
    let stft_mag = compute_stft_batch(&series, cfg.n_fft)?;
    let adj = build_graphs(&series, cfg.graph_threshold)?;
    let const_series = const_x
        .permute((0, 2, 1))
        .and_then(|t| t.contiguous())
        .map_err(|e| glw_c_err(GTFTS_ID, "const_series", e))?;
    let const_adj = build_graphs(&const_series, cfg.graph_threshold)?;

    let (eval_pred, _) = m.forward(&x, None, None, None, None, false)?;
    let ones_x = x
        .ones_like()
        .map_err(|e| glw_c_err(GTFTS_ID, "ones_x", e))?;
    let (eval_pred_yf, _) = m.forward(&x, None, Some(&ones_x), None, Some(&y_future), false)?;
    let eval_ignores = max_abs_diff_f64(&eval_pred, &eval_pred_yf, "eval_ignores")? == 0.0;
    let adj_bin = is_binary_01(&adj, "adjacency")?;
    let const_graph_finite =
        tensor_all_finite(&const_adj, GTFTS_ID, "const_adj").map_err(GraphLfWorldError::from)?;

    let (const_out, _) = m.forward(&const_x, None, None, None, None, false)?;
    let const_all_finite =
        tensor_all_finite(&const_out, GTFTS_ID, "const_out").map_err(GraphLfWorldError::from)?;

    let ch = x.dim(2).map_err(|e| glw_c_err(GTFTS_ID, "x_channels", e))?;
    if ch < 3 {
        return Err(input_err("x", "节点置换校验需要至少 3 个通道"));
    }
    let c2 = x
        .narrow(2, 2, 1)
        .map_err(|e| glw_c_err(GTFTS_ID, "perm_c2", e))?;
    let c0 = x
        .narrow(2, 0, 1)
        .map_err(|e| glw_c_err(GTFTS_ID, "perm_c0", e))?;
    let c1 = x
        .narrow(2, 1, 1)
        .map_err(|e| glw_c_err(GTFTS_ID, "perm_c1", e))?;
    let mut perm_parts = vec![c2, c0, c1];
    for idx in 3..ch {
        perm_parts.push(
            x.narrow(2, idx, 1)
                .map_err(|e| glw_c_err(GTFTS_ID, "perm_rest", e))?,
        );
    }
    let perm_refs: Vec<&Tensor> = perm_parts.iter().collect();
    let x_perm = Tensor::cat(&perm_refs, 2)
        .and_then(|t| t.contiguous())
        .map_err(|e| glw_c_err(GTFTS_ID, "x_perm", e))?;
    let (perm_pred, _) = m.forward(&x_perm, None, None, None, None, false)?;

    let m_s = Gtfts::init(cfg_short, &spec, seed)?;
    let (short_pred, _) = m_s.forward(&x, None, None, None, None, false)?;

    // 训练态梯度隔离：pred 对 y_future 严格零梯度，aux 对 y_future 非零梯度
    let yf_var1 = Var::from_tensor(&y_future).map_err(|e| glw_c_err(GTFTS_ID, "yf_var1", e))?;
    let (tr_pred, tr_aux_opt) = m.forward(&x, None, None, None, Some(yf_var1.as_tensor()), true)?;
    let tr_aux = tr_aux_opt.ok_or_else(|| input_err("y_future", "训练态应返回辅助损失"))?;
    let pred_grads = tr_pred
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| glw_c_err(GTFTS_ID, "pred_bwd", e))?;
    let pred_yf_zero = match pred_grads.get(yf_var1.as_tensor()) {
        None => true,
        Some(g) => tensor_abs_sum_f64(g, "pred_yf_grad")? == 0.0,
    };

    let yf_var2 = Var::from_tensor(&y_future).map_err(|e| glw_c_err(GTFTS_ID, "yf_var2", e))?;
    let (_, tr_aux2_opt) = m.forward(&x, None, None, None, Some(yf_var2.as_tensor()), true)?;
    let tr_aux2 = tr_aux2_opt.ok_or_else(|| input_err("y_future", "训练态应返回辅助损失"))?;
    let aux_grads = tr_aux2
        .backward()
        .map_err(|e| glw_c_err(GTFTS_ID, "aux_bwd", e))?;
    let aux_yf_nz = match aux_grads.get(yf_var2.as_tensor()) {
        None => false,
        Some(g) => tensor_abs_sum_f64(g, "aux_yf_grad")? > 0.0,
    };

    let x_var = Var::from_tensor(&x).map_err(|e| glw_c_err(GTFTS_ID, "x_var", e))?;
    let (p_b, a_b_opt) = m.forward(x_var.as_tensor(), None, None, None, Some(&y_future), true)?;
    let a_b = a_b_opt.ok_or_else(|| input_err("y_future", "训练态应返回辅助损失"))?;
    let bwd_grads = p_b
        .sum_all()
        .and_then(|s| s.add(&a_b))
        .and_then(|l| l.backward())
        .map_err(|e| glw_c_err(GTFTS_ID, "bwd_check", e))?;
    let bwd_ok = match bwd_grads.get(x_var.as_tensor()) {
        None => false,
        Some(g) => {
            tensor_all_finite(g, GTFTS_ID, "bwd_x_grad").map_err(GraphLfWorldError::from)?
                && tensor_abs_sum_f64(g, "bwd_x_grad")? > 0.0
        }
    };

    let mut cfg_high = cfg.clone();
    cfg_high.n_fft = 16;
    let invalid_nfft_high_error =
        expect_invalid_config(cfg_high, &spec, seed, "invalid_nfft_high")?;

    let mut cfg_low = cfg.clone();
    cfg_low.n_fft = 2;
    let invalid_nfft_low_error = expect_invalid_config(cfg_low, &spec, seed, "invalid_nfft_low")?;

    let mut cfg_cin = cfg.clone();
    cfg_cin.c_in_alias = Some(4);
    let enc_in_mismatch_error = expect_invalid_config(cfg_cin, &spec, seed, "enc_in_mismatch")?;

    let mut cfg_cout = cfg;
    cfg_cout.c_out_alias = Some(2);
    let c_out_mismatch_error = expect_invalid_config(cfg_cout, &spec, seed, "c_out_mismatch")?;

    let train_aux_val = tr_aux
        .to_scalar::<f32>()
        .map_err(|e| glw_c_err(GTFTS_ID, "train_aux", e))? as f64;

    Ok(json!({
        "compute_layer": "native_pytorch_cpu",
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "const_all_finite": const_all_finite,
        "source_license": GTFTS_SOURCE_LICENSE,
        "eval_pred": tensor_to_json(&eval_pred, GTFTS_ID, "eval_pred").map_err(GraphLfWorldError::from)?,
        "short_nfft_pred": tensor_to_json(&short_pred, GTFTS_ID, "short_nfft_pred").map_err(GraphLfWorldError::from)?,
        "stft_mag": tensor_to_json(&stft_mag, GTFTS_ID, "stft_mag").map_err(GraphLfWorldError::from)?,
        "adjacency": tensor_to_json(&adj, GTFTS_ID, "adjacency").map_err(GraphLfWorldError::from)?,
        "const_graph_finite": const_graph_finite,
        "adjacency_binary": adj_bin,
        "permuted_pred": tensor_to_json(&perm_pred, GTFTS_ID, "permuted_pred").map_err(GraphLfWorldError::from)?,
        "eval_ignores_y_future_and_x_dec": eval_ignores,
        "train_pred": tensor_to_json(&tr_pred, GTFTS_ID, "train_pred").map_err(GraphLfWorldError::from)?,
        "train_aux": train_aux_val,
        "y_future_pred_grad_exact_zero": pred_yf_zero,
        "y_future_aux_grad_nonzero": aux_yf_nz,
        "invalid_nfft_high_error": invalid_nfft_high_error,
        "invalid_nfft_low_error": invalid_nfft_low_error,
        "enc_in_mismatch_error": enc_in_mismatch_error,
        "c_out_mismatch_error": c_out_mismatch_error,
        "const_output": tensor_to_json(&const_out, GTFTS_ID, "const_output").map_err(GraphLfWorldError::from)?,
    }))
}

fn key_weights_json(params: &NamedTensors) -> Result<Map<String, Value>, GraphLfWorldError> {
    let mut out = Map::new();
    for key in GTFTS_KEY_WEIGHTS {
        let t = params.get(key).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                key,
                GTFTS_ID,
                "缺少关键权重",
            )
        })?;
        out.insert(
            key.to_owned(),
            tensor_to_json(t, GTFTS_ID, key).map_err(GraphLfWorldError::from)?,
        );
    }
    Ok(out)
}

fn run_train(inputs: &Value, ctx: &RunContext) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    let opt_name = require_str(inputs, "optimizer", GTFTS_ID).map_err(GraphLfWorldError::from)?;
    if opt_name != "adam" {
        return Err(cfg_err("optimizer", "仅支持 adam 优化器"));
    }
    let cfg_val = require_obj_field(inputs, "config", GTFTS_ID).map_err(GraphLfWorldError::from)?;
    let cfg: GtftsConfig =
        serde_json::from_value(cfg_val.clone()).map_err(|_| cfg_err("config", "GTFTS 配置无效"))?;
    cfg.validate()?;
    let ch = cfg.resolved_input_dim()?;
    let cout = cfg.resolved_output_dim()?;

    let spec = parse_init_spec(inputs, GTFTS_ID)?;
    let seed = require_u64(inputs, "init_seed", GTFTS_ID).map_err(GraphLfWorldError::from)?;
    let values = parse_f64_vec(inputs, "values", GTFTS_ID).map_err(GraphLfWorldError::from)?;
    let train_end =
        require_usize(inputs, "train_end", GTFTS_ID).map_err(GraphLfWorldError::from)?;
    let train_idx =
        parse_usize_vec(inputs, "train_idx", GTFTS_ID).map_err(GraphLfWorldError::from)?;
    let val_idx = parse_usize_vec(inputs, "val_idx", GTFTS_ID).map_err(GraphLfWorldError::from)?;
    let test_idx =
        parse_usize_vec(inputs, "test_idx", GTFTS_ID).map_err(GraphLfWorldError::from)?;
    let batch_size =
        require_usize(inputs, "batch_size", GTFTS_ID).map_err(GraphLfWorldError::from)?;
    let epochs = require_usize(inputs, "epochs", GTFTS_ID).map_err(GraphLfWorldError::from)?;
    let lr = require_f64(inputs, "lr", GTFTS_ID).map_err(GraphLfWorldError::from)?;
    let window_seed_offset =
        require_f64(inputs, "window_seed_offset", GTFTS_ID).map_err(GraphLfWorldError::from)?;
    let missing_key =
        require_str(inputs, "missing_key", GTFTS_ID).map_err(GraphLfWorldError::from)?;

    if batch_size == 0 || epochs == 0 {
        return Err(input_err("train", "epochs 与 batch_size 必须为正"));
    }

    let (mean, scale, norm) =
        make_norm_series(&values, train_end, GTFTS_ID).map_err(GraphLfWorldError::from)?;
    let (xs, ys_full) = build_windows(&norm, cfg.seq_len, cfg.pred_len, ch, window_seed_offset);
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
            .map_err(|e| glw_c_err(GTFTS_ID, "batch_x", e))
    };
    let slice_y = |idxs: &[usize]| -> Result<Tensor, GraphLfWorldError> {
        let cap = checked_mul3(idxs.len(), cfg.pred_len, cout, "batch_y")?;
        let mut flat = Vec::with_capacity(cap);
        for &i in idxs {
            for row in &ys_full[i] {
                if row.len() < cout {
                    return Err(input_err("batch_y", "目标通道数不足"));
                }
                flat.extend_from_slice(&row[..cout]);
            }
        }
        Tensor::from_vec(flat, (idxs.len(), cfg.pred_len, cout), &Device::Cpu)
            .map_err(|e| glw_c_err(GTFTS_ID, "batch_y", e))
    };

    let mut model = Gtfts::init(cfg.clone(), &spec, seed)?;
    let init_params = model.named_parameters();
    let init_sha = weights_sha256(&init_params, GTFTS_ID).map_err(GraphLfWorldError::from)?;
    let mut opt =
        AdamOptimizer::new(&init_params, lr, GTFTS_ID).map_err(GraphLfWorldError::from)?;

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
    let mut best_state = opt
        .snapshot_map(GTFTS_ID)
        .map_err(GraphLfWorldError::from)?;
    let mut is_first = true;

    for epoch in 1..=epochs {
        ctx.check().map_err(GraphLfWorldError::from)?;
        for chunk in train_idx.chunks(batch_size) {
            ctx.check().map_err(GraphLfWorldError::from)?;
            let bx_raw = slice_x(chunk)?;
            let by = slice_y(chunk)?;
            let bx_var = if is_first {
                Some(Var::from_tensor(&bx_raw).map_err(|e| glw_c_err(GTFTS_ID, "bx_var", e))?)
            } else {
                None
            };
            let bx = match &bx_var {
                Some(v) => v.as_tensor().clone(),
                None => bx_raw,
            };
            model.rebind_vars(&opt.params_map())?;
            let (pred, aux_opt) = model.forward(&bx, None, None, None, Some(&by), true)?;
            let aux = aux_opt.ok_or_else(|| input_err("y_future", "训练态应返回辅助损失"))?;
            let main_loss = mse_loss(&pred, &by, GTFTS_ID).map_err(GraphLfWorldError::from)?;
            let loss = main_loss
                .add(&aux)
                .map_err(|e| glw_c_err(GTFTS_ID, "total_loss", e))?;

            let ml_val = main_loss
                .to_scalar::<f32>()
                .map_err(|e| glw_c_err(GTFTS_ID, "main_loss", e))? as f64;
            let al_val = aux
                .to_scalar::<f32>()
                .map_err(|e| glw_c_err(GTFTS_ID, "aux_loss", e))? as f64;
            let l_val = loss
                .to_scalar::<f32>()
                .map_err(|e| glw_c_err(GTFTS_ID, "loss", e))? as f64;
            if !l_val.is_finite() || !ml_val.is_finite() || !al_val.is_finite() {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::Tensor,
                    "loss",
                    GTFTS_ID,
                    "训练损失出现非有限值",
                ));
            }
            let grads = loss
                .backward()
                .map_err(|e| glw_c_err(GTFTS_ID, "backward", e))?;
            batch_main_losses.push(ml_val);
            batch_aux_losses.push(al_val);
            batch_losses.push(l_val);

            if is_first {
                first_pred = tensor_to_json(&pred, GTFTS_ID, "first_pred")
                    .map_err(GraphLfWorldError::from)?;
                if let Some(v) = &bx_var {
                    let g = grads.get(v.as_tensor()).ok_or_else(|| {
                        GraphLfWorldError::new(
                            GraphLfWorldErrorKind::Tensor,
                            "input_gradient",
                            GTFTS_ID,
                            "缺少输入梯度",
                        )
                    })?;
                    input_grad = tensor_to_json(g, GTFTS_ID, "input_gradient")
                        .map_err(GraphLfWorldError::from)?;
                }
                first_grad_l2 = Value::Object(
                    opt.grad_l2_map(&grads, GTFTS_ID)
                        .map_err(GraphLfWorldError::from)?,
                );
                opt.step(&grads, GTFTS_ID)
                    .map_err(GraphLfWorldError::from)?;
                first_updated_l2 = Value::Object(
                    opt.param_l2_map(GTFTS_ID)
                        .map_err(GraphLfWorldError::from)?,
                );
                let snap = opt
                    .snapshot_map(GTFTS_ID)
                    .map_err(GraphLfWorldError::from)?;
                key_w = Value::Object(key_weights_json(&snap)?);
                is_first = false;
            } else {
                opt.step(&grads, GTFTS_ID)
                    .map_err(GraphLfWorldError::from)?;
            }
        }

        let cur_snap = opt
            .snapshot_map(GTFTS_ID)
            .map_err(GraphLfWorldError::from)?;
        let eval_model = Gtfts::from_named(cfg.clone(), &cur_snap)?;
        let vx = slice_x(&val_idx)?;
        let vy = slice_y(&val_idx)?
            .affine(scale, mean)
            .map_err(|e| glw_c_err(GTFTS_ID, "vy", e))?;
        let (vp_norm, _) = eval_model.forward(&vx, None, None, None, None, false)?;
        let vp = vp_norm
            .affine(scale, mean)
            .map_err(|e| glw_c_err(GTFTS_ID, "vp", e))?;
        let (vmae, vrmse) = mae_rmse_f64(&vp, &vy, GTFTS_ID).map_err(GraphLfWorldError::from)?;
        val_maes.push(vmae);
        val_rmses.push(vrmse);
        if vrmse < best_rmse {
            best_rmse = vrmse;
            best_epoch = epoch;
            best_state = cur_snap;
        }
    }

    let best_model = Gtfts::from_named(cfg.clone(), &best_state)?;
    let tx = slice_x(&test_idx)?;
    let ty = slice_y(&test_idx)?
        .affine(scale, mean)
        .map_err(|e| glw_c_err(GTFTS_ID, "ty", e))?;
    let (tp_norm, _) = best_model.forward(&tx, None, None, None, None, false)?;
    let tp = tp_norm
        .affine(scale, mean)
        .map_err(|e| glw_c_err(GTFTS_ID, "tp", e))?;
    let (tmae, trmse) = mae_rmse_f64(&tp, &ty, GTFTS_ID).map_err(GraphLfWorldError::from)?;

    let reloaded = Gtfts::from_named(cfg.clone(), &best_state)?;
    let (rtp_norm, _) = reloaded.forward(&tx, None, None, None, None, false)?;
    let rtp = rtp_norm
        .affine(scale, mean)
        .map_err(|e| glw_c_err(GTFTS_ID, "rtp", e))?;

    let mut bad_state = best_state.clone();
    if bad_state.remove(missing_key).is_none() {
        return Err(input_err("missing_key", "missing_key 不存在于模型状态字典"));
    }
    let missing_key_error = match Gtfts::from_named(cfg, &bad_state) {
        Err(ref e) if e.kind == GraphLfWorldErrorKind::IncompatibleCheckpoint => "missing_key",
        Err(other) => return Err(other),
        Ok(_) => {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                "missing_key",
                GTFTS_ID,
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
        "test_pred": tensor_to_json(&tp, GTFTS_ID, "test_pred").map_err(GraphLfWorldError::from)?,
        "test_mae": tmae,
        "test_rmse": trmse,
        "reloaded_test_pred": tensor_to_json(&rtp, GTFTS_ID, "reloaded_test_pred").map_err(GraphLfWorldError::from)?,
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
        _ => Err(input_err("branch", "不支持的 GTFTS 参考分支")),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    use its_core::RunContext;
    use its_models::graph_lf_world::GTFTS_ID;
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
    fn gtfts_matches_all_frozen_branches_against_rules() {
        let ref_doc = load_json("evidence/references/25.json");
        let rules_doc = load_json("evidence/rules/4.0.1-cpu-8.json");
        let bindings = rules_doc["tickets"]["25"]["bindings"][GTFTS_ID]
            .as_object()
            .expect("GTFTS bindings");
        let model_cases = ref_doc["items"][GTFTS_ID].as_object().expect("GTFTS cases");
        let ctx = RunContext::new(256 << 20, None);

        for branch in ["contract", "train_401", "train_402", "train_403"] {
            let case = model_cases
                .get(branch)
                .unwrap_or_else(|| panic!("missing branch {branch}"));
            let actual = run_branch(branch, &case["inputs"], &ctx)
                .unwrap_or_else(|e| panic!("GTFTS branch {branch} failed: {e}"));
            let expected_obj = case["outputs"]
                .as_object()
                .expect("expected outputs object");
            let actual_obj = actual.as_object().expect("actual outputs object");
            let ek: BTreeSet<&String> = expected_obj.keys().collect();
            let ak: BTreeSet<&String> = actual_obj.keys().collect();
            assert_eq!(ek, ak, "GTFTS/{branch} output keys mismatch");

            for (field, expected_val) in expected_obj {
                let actual_val = &actual_obj[field];
                let unit = bindings
                    .get(field)
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("missing rule binding for GTFTS/{field}"));
                let path = format!("GTFTS.{branch}.{field}");
                if unit == "exact" {
                    assert_exact_value(expected_val, actual_val, &path);
                } else {
                    let (atol, rtol) = lookup_rule(&rules_doc, GTFTS_ID, field, unit);
                    assert_numeric_value(expected_val, actual_val, atol, rtol, &path);
                }
            }
        }
    }

    #[test]
    fn gtfts_rejects_unknown_branch_and_nonzero_dropout() {
        let ctx = RunContext::new(64 << 20, None);
        assert!(run_branch("unknown_branch", &json!({}), &ctx).is_err());

        let ref_doc = load_json("evidence/references/25.json");
        let mut bad_inputs = ref_doc["items"][GTFTS_ID]["contract"]["inputs"].clone();
        bad_inputs["config"]["dropout"] = json!(0.1);
        assert!(run_branch("contract", &bad_inputs, &ctx).is_err());
    }

    #[test]
    fn gtfts_trait_aliases_and_rebind_vars() {
        use candle_core::{DType, Device, Tensor};
        use its_models::graph_lf_world::gtfts::{Gtfts, GtftsConfig};
        use its_models::graph_lf_world::{GraphLfWorldModel, InitSpec};

        let cfg: GtftsConfig = serde_json::from_value(json!({
            "seq_len": 8,
            "pred_len": 2,
            "C_in": 3,
            "C_out": 1,
            "n_fft": 4,
            "hidden_dim": 4,
            "latent_dim": 4,
            "dropout": 0.0
        }))
        .expect("alias-only config");
        let spec = InitSpec::default();
        let mut m = Gtfts::init(cfg, &spec, 401).expect("init gtfts");
        assert_eq!(m.id(), GTFTS_ID);
        assert_eq!(m.task(), "long_term_forecast");
        assert_eq!(m.input_channels(), 3);
        assert!(m.f32_buffers().expect("buffers").is_empty());
        assert!(m.config_json().expect("config_json").is_object());
        let sha_before = m.weights_sha256().expect("sha");
        let params = m.named_parameters();
        m.rebind_vars(&params).expect("rebind");
        assert_eq!(m.weights_sha256().expect("sha after"), sha_before);

        let bad_x = Tensor::zeros((1, 7, 3), DType::F32, &Device::Cpu).expect("bad_x");
        assert!(m.forward(&bad_x, None, None, None, None, false).is_err());
    }
}
