//! `FutureCVInvertedWorldModel` 训练与离线参考运行器（#26，4.0.1-cpu-9，`mamba_ssm_used=false`）。

use candle_core::{DType, Device, Tensor, Var};
use its_core::RunContext;
use its_models::future_cv_world::inverted::{Config, FutureCVInvertedWorldModel};
use its_models::future_cv_world::{
    FUTURE_CV_INVERTED_WORLD_MODEL_ID, FutureCvWorldError, FutureCvWorldErrorKind,
    FutureCvWorldModel, wrap_leaf_vars,
};
use serde_json::{Value, json};

use crate::mamba::{
    mae_rmse_f64, make_norm_series, mse_loss, parse_f32_tensor, parse_f64_vec, parse_usize_vec,
    require_f64, require_obj_field, require_str, require_u64, require_usize, tensor_all_finite,
    tensor_to_json, tensors_bit_equal,
};

use super::{
    FcvNamedAdam, build_fcv_windows, check_indices, collect_key_weights, fcv_c_err,
    make_quality_targets, max_abs_diff, parse_init_spec, slice_batch_2d, slice_batch_3d,
    snapshot_params,
};

const ORIGIN: &str = FUTURE_CV_INVERTED_WORLD_MODEL_ID;
const KEY_WEIGHTS: [&str; 4] = [
    "hist_embed.weight",
    "cv_embed.weight",
    "encoder.0.ffn.0.weight",
    "decoder.weight",
];

fn parse_config(inputs: &Value, key: &str) -> Result<Config, FutureCvWorldError> {
    let val = require_obj_field(inputs, key, ORIGIN).map_err(FutureCvWorldError::from)?;
    serde_json::from_value(val.clone()).map_err(|_| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            key,
            ORIGIN,
            "FutureCVInvertedWorldModel 配置字段非法或含未知字段",
        )
    })
}

fn require_tensor(inputs: &Value, key: &str) -> Result<Tensor, FutureCvWorldError> {
    let val = require_obj_field(inputs, key, ORIGIN).map_err(FutureCvWorldError::from)?;
    parse_f32_tensor(val, key, ORIGIN).map_err(FutureCvWorldError::from)
}

fn tensor_abs_sum(t: &Tensor, field: &str) -> Result<f64, FutureCvWorldError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|v| v.flatten_all())
        .and_then(|v| v.to_vec1::<f32>())
        .map_err(|e| fcv_c_err(ORIGIN, field, e))?;
    Ok(vals.into_iter().map(|v| (v as f64).abs()).sum())
}

fn expect_invalid_config(
    res: Result<(), FutureCvWorldError>,
    tag: &'static str,
) -> Result<&'static str, FutureCvWorldError> {
    match res {
        Err(e) if e.kind == FutureCvWorldErrorKind::InvalidConfig => Ok(tag),
        Ok(()) => Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            tag,
            ORIGIN,
            "非法配置未被按预期拦截",
        )),
        Err(e) => Err(e),
    }
}

fn run_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, FutureCvWorldError> {
    ctx.check().map_err(FutureCvWorldError::from)?;
    let base_cfg = parse_config(inputs, "config")?;
    let cfg_patch = parse_config(inputs, "config_patch")?;
    let cfg_hyb = parse_config(inputs, "config_hybrid")?;
    let cfg_rfilm = parse_config(inputs, "config_residual_film")?;
    let cfg_rfilm_freeze = parse_config(inputs, "config_residual_film_freeze")?;
    let cfg_pre = parse_config(inputs, "config_pretrain")?;
    let spec = parse_init_spec(inputs, ORIGIN)?;
    let seed = require_u64(inputs, "init_seed", ORIGIN).map_err(FutureCvWorldError::from)?;

    let xh = require_tensor(inputs, "x_hist")?;
    let qc = require_tensor(inputs, "quality_ctx")?;
    let fcv = require_tensor(inputs, "future_cv")?;
    let fcv_pt = require_tensor(inputs, "future_cv_perturbed")?;
    let fcv_perm = require_tensor(inputs, "future_cv_permuted")?;
    let yb = require_tensor(inputs, "y_baseline")?;
    let yh = require_tensor(inputs, "y_history")?;
    let yh_pt = require_tensor(inputs, "y_history_perturbed")?;
    let c_xh = require_tensor(inputs, "const_x_hist")?;
    let c_qc = require_tensor(inputs, "const_quality_ctx")?;
    let c_fcv = require_tensor(inputs, "const_future_cv")?;
    let c_yb = require_tensor(inputs, "const_y_baseline")?;

    let m = FutureCVInvertedWorldModel::init(base_cfg.clone(), &spec, seed)?;
    let m_patch = FutureCVInvertedWorldModel::init(cfg_patch, &spec, seed)?;
    let m_hyb = FutureCVInvertedWorldModel::init(cfg_hyb, &spec, seed)?;
    let m_rf = FutureCVInvertedWorldModel::init(cfg_rfilm, &spec, seed)?;
    let m_pre = FutureCVInvertedWorldModel::init(cfg_pre, &spec, seed)?;

    let out = m.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?;
    let out_h = m.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh_pt))?;
    let out_nb = m.forward(&xh, &qc, &fcv, None, Some(&yh))?;
    let out_pt = m.forward(&xh, &qc, &fcv_pt, Some(&yb), Some(&yh))?;
    let out_patch = m_patch.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?;
    let out_hyb = m_hyb.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?;
    let out_rf = m_rf.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?;
    let out_rf_perm = m_rf.forward(&xh, &qc, &fcv_perm, Some(&yb), Some(&yh))?;
    let pre_out = m_pre.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?;
    let out_c = m.forward(&c_xh, &c_qc, &c_fcv, Some(&c_yb), None)?;

    let c_out_dim = base_cfg.c_out;
    let last_ch = out
        .y_main
        .narrow(2, c_out_dim - 1, 1)
        .and_then(|t| t.contiguous())
        .map_err(|e| fcv_c_err(ORIGIN, "fcao_alias_slice", e))?;
    let alias_exact = tensors_bit_equal(&out.y_fcao_alias, &last_ch, ORIGIN, "fcao_alias_exact")
        .map_err(FutureCvWorldError::from)?;

    let hidden_inv = max_abs_diff(&out.y_main, &out_h.y_main, ORIGIN, "hidden_main")? == 0.0
        && max_abs_diff(
            &out.y_fcao_alias,
            &out_h.y_fcao_alias,
            ORIGIN,
            "hidden_fcao",
        )? == 0.0;

    let pert_diff = max_abs_diff(&out.y_main, &out_pt.y_main, ORIGIN, "pert_diff")?;
    let cv_sens = pert_diff > 1e-4;
    let perm_sens = max_abs_diff(&out_rf.y_main, &out_rf_perm.y_main, ORIGIN, "perm_diff")? > 1e-4;

    // residual_film_freeze 冻结梯度校验：3 个注入张量归入 f32_buffers() 且不接收反传梯度
    let m_rf_frz = FutureCVInvertedWorldModel::init(cfg_rfilm_freeze, &spec, seed)?;
    let frz_params = m_rf_frz.named_parameters();
    let frz_bufs = m_rf_frz.f32_buffers()?;
    let frz_keys_disjoint = m_rf_frz.is_cv_inject_frozen()
        && !frz_params.contains_key("cv_inject_proj.weight")
        && !frz_params.contains_key("cv_inject_proj.bias")
        && !frz_params.contains_key("cv_inject_gamma")
        && frz_bufs.contains_key("cv_inject_proj.weight")
        && frz_bufs.contains_key("cv_inject_proj.bias")
        && frz_bufs.contains_key("cv_inject_gamma");
    let frz_vars = wrap_leaf_vars(&frz_params, ORIGIN)?;
    let m_rf_frz_var = m_rf_frz.rebind_vars(&frz_vars)?;
    let frz_out = m_rf_frz_var.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?;
    let frz_grads = frz_out
        .y_main
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| fcv_c_err(ORIGIN, "frz_backward", e))?;
    let frz_no_buf_grads = [
        "cv_inject_proj.weight",
        "cv_inject_proj.bias",
        "cv_inject_gamma",
    ]
    .iter()
    .all(|k| match frz_bufs.get(*k) {
        Some(t) => frz_grads.get(t).is_none(),
        None => false,
    });
    let frz_trainable_grad_ok = match frz_vars.get("decoder.bias").and_then(|t| frz_grads.get(t)) {
        Some(g) => tensor_abs_sum(g, "frz_decoder_bias_grad")? > 0.0,
        None => false,
    };
    let frz_ok = frz_keys_disjoint && frz_no_buf_grads && frz_trainable_grad_ok;

    // 真实非响应实例检验：hybrid 且 main_residual_scale=0.0, hybrid_direct_residual_blend=0.0
    let mut cfg_non_resp = base_cfg.clone();
    cfg_non_resp.main_output_mode = "hybrid".to_owned();
    cfg_non_resp.main_residual_scale = 0.0;
    cfg_non_resp.hybrid_direct_residual_blend = 0.0;
    let m_non_resp = FutureCVInvertedWorldModel::init(cfg_non_resp, &spec, seed)?;
    let non_responsive_rejected =
        !m_non_resp.can_respond() && m_non_resp.require_respond().is_err();

    // 确认 process_pretrain 阶段仍返回双输出 (y_main, y_fcao_alias)，非单张量
    let pretrain_returns_single = {
        let _ = (&pre_out.y_main, &pre_out.y_fcao_alias);
        false
    };

    // 反向可达检验（x_hist 与 future_cv 梯度均有限且非零）
    let m_bwd = FutureCVInvertedWorldModel::init(base_cfg.clone(), &spec, seed)?;
    let xh_r = Var::from_tensor(&xh).map_err(|e| fcv_c_err(ORIGIN, "xh_r", e))?;
    let fcv_r = Var::from_tensor(&fcv).map_err(|e| fcv_c_err(ORIGIN, "fcv_r", e))?;
    let bm = m_bwd
        .forward(
            xh_r.as_tensor(),
            &qc,
            fcv_r.as_tensor(),
            Some(&yb),
            Some(&yh),
        )?
        .y_main;
    let grads = bm
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| fcv_c_err(ORIGIN, "bwd_backward", e))?;
    let xh_grad_ok = match grads.get(xh_r.as_tensor()) {
        Some(g) => {
            tensor_all_finite(g, ORIGIN, "xh_grad").map_err(FutureCvWorldError::from)?
                && tensor_abs_sum(g, "xh_grad")? > 0.0
        }
        None => false,
    };
    let fcv_grad_ok = match grads.get(fcv_r.as_tensor()) {
        Some(g) => {
            tensor_all_finite(g, ORIGIN, "fcv_grad").map_err(FutureCvWorldError::from)?
                && tensor_abs_sum(g, "fcv_grad")? > 0.0
        }
        None => false,
    };
    let bwd_ok = xh_grad_ok && fcv_grad_ok;

    // 常量输入全有限检验
    let const_all_finite = tensor_all_finite(&out_c.y_main, ORIGIN, "const_y_main")
        .map_err(FutureCvWorldError::from)?
        && tensor_all_finite(&out_c.y_fcao_alias, ORIGIN, "const_y_fcao")
            .map_err(FutureCvWorldError::from)?;

    // 7 项非法配置 / 形状拦截检验
    let mut bad_hlt = base_cfg.clone();
    bad_hlt.n_hist_features = 2;
    bad_hlt.c_out = 3;
    let err_hlt = expect_invalid_config(bad_hlt.validate(), "hist_dim_lt_target_dim")?;

    let mut bad_mm = base_cfg.clone();
    bad_mm.main_output_mode = "residual".to_owned();
    let err_mm = expect_invalid_config(bad_mm.validate(), "invalid_main_output_mode")?;

    let mut bad_bl = base_cfg.clone();
    bad_bl.hybrid_direct_residual_blend = 2.0;
    let err_bl = expect_invalid_config(bad_bl.validate(), "invalid_hybrid_direct_residual_blend")?;

    let mut bad_cm = base_cfg.clone();
    bad_cm.cv_encoder_mode = "bad".to_owned();
    let err_cm = expect_invalid_config(bad_cm.validate(), "invalid_cv_encoder_mode")?;

    let mut bad_ps = base_cfg.clone();
    bad_ps.cv_encoder_mode = "patch".to_owned();
    bad_ps.cv_patch_size = 3;
    let err_ps = expect_invalid_config(bad_ps.validate(), "invalid_cv_patch_size")?;

    let mut bad_im = base_cfg.clone();
    bad_im.cv_injection_mode = "bad".to_owned();
    let err_im = expect_invalid_config(bad_im.validate(), "invalid_cv_injection_mode")?;

    let bad_yb = Tensor::zeros((2, 3, 3), DType::F32, &Device::Cpu)
        .map_err(|e| fcv_c_err(ORIGIN, "bad_yb", e))?;
    let err_bs = match m_hyb.forward(&xh, &qc, &fcv, Some(&bad_yb), None) {
        Err(e) if e.kind == FutureCvWorldErrorKind::InvalidInput => "baseline_shape_mismatch",
        Ok(_) => {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "y_baseline",
                ORIGIN,
                "错误形状的 y_baseline 未被拦截",
            ));
        }
        Err(e) => return Err(e),
    };

    Ok(json!({
        "compute_layer": "native_pytorch_cpu",
        "mamba_ssm_used": false,
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "const_all_finite": const_all_finite,
        "quality_axis": "fcao_alias_last_channel",
        "fcao_alias_exact": alias_exact,
        "pretrain_returns_single": pretrain_returns_single,
        "hidden_future_invariant": hidden_inv,
        "future_cv_sensitive": cv_sens,
        "respond_eligible": cv_sens && m.can_respond(),
        "non_responsive_rejected": non_responsive_rejected,
        "output_var_start": m.output_var_start(),
        "linear_n_tokens": m.n_tokens(),
        "patch_n_tokens": m_patch.n_tokens(),
        "linear_y_main": tensor_to_json(&out.y_main, ORIGIN, "linear_y_main").map_err(FutureCvWorldError::from)?,
        "linear_y_fcao": tensor_to_json(&out.y_fcao_alias, ORIGIN, "linear_y_fcao").map_err(FutureCvWorldError::from)?,
        "patch_y_main": tensor_to_json(&out_patch.y_main, ORIGIN, "patch_y_main").map_err(FutureCvWorldError::from)?,
        "patch_y_fcao": tensor_to_json(&out_patch.y_fcao_alias, ORIGIN, "patch_y_fcao").map_err(FutureCvWorldError::from)?,
        "hybrid_y_main": tensor_to_json(&out_hyb.y_main, ORIGIN, "hybrid_y_main").map_err(FutureCvWorldError::from)?,
        "no_baseline_y_main": tensor_to_json(&out_nb.y_main, ORIGIN, "no_baseline_y_main").map_err(FutureCvWorldError::from)?,
        "residual_film_y_main": tensor_to_json(&out_rf.y_main, ORIGIN, "residual_film_y_main").map_err(FutureCvWorldError::from)?,
        "residual_film_freeze_grads_disabled": frz_ok,
        "perturbed_y_main": tensor_to_json(&out_pt.y_main, ORIGIN, "perturbed_y_main").map_err(FutureCvWorldError::from)?,
        "future_cv_pert_max_diff": pert_diff,
        "permuted_cv_y_main": tensor_to_json(&out_rf_perm.y_main, ORIGIN, "permuted_cv_y_main").map_err(FutureCvWorldError::from)?,
        "cv_channel_perm_sensitive": perm_sens,
        "hist_lt_target_error": err_hlt,
        "invalid_main_mode_error": err_mm,
        "invalid_hybrid_blend_error": err_bl,
        "invalid_cv_encoder_mode_error": err_cm,
        "invalid_cv_patch_size_error": err_ps,
        "invalid_cv_injection_mode_error": err_im,
        "bad_baseline_shape_error": err_bs,
        "const_y_main": tensor_to_json(&out_c.y_main, ORIGIN, "const_y_main").map_err(FutureCvWorldError::from)?,
        "const_y_fcao": tensor_to_json(&out_c.y_fcao_alias, ORIGIN, "const_y_fcao").map_err(FutureCvWorldError::from)?,
    }))
}

fn run_train(inputs: &Value, ctx: &RunContext) -> Result<Value, FutureCvWorldError> {
    ctx.check().map_err(FutureCvWorldError::from)?;
    let opt_name = require_str(inputs, "optimizer", ORIGIN).map_err(FutureCvWorldError::from)?;
    if opt_name != "adam" {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "optimizer",
            ORIGIN,
            "仅支持 adam 优化器",
        ));
    }
    let cfg = parse_config(inputs, "config")?;
    cfg.validate()?;
    let spec = parse_init_spec(inputs, ORIGIN)?;
    let seed = require_u64(inputs, "init_seed", ORIGIN).map_err(FutureCvWorldError::from)?;
    let values = parse_f64_vec(inputs, "values", ORIGIN).map_err(FutureCvWorldError::from)?;
    let seq_len = require_usize(inputs, "seq_len", ORIGIN).map_err(FutureCvWorldError::from)?;
    if seq_len != cfg.seq_len {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "seq_len",
            ORIGIN,
            "输入 seq_len 与模型配置不一致",
        ));
    }
    let label_len = require_usize(inputs, "label_len", ORIGIN).map_err(FutureCvWorldError::from)?;
    let train_end = require_usize(inputs, "train_end", ORIGIN).map_err(FutureCvWorldError::from)?;
    let train_idx =
        parse_usize_vec(inputs, "train_idx", ORIGIN).map_err(FutureCvWorldError::from)?;
    let val_idx = parse_usize_vec(inputs, "val_idx", ORIGIN).map_err(FutureCvWorldError::from)?;
    let test_idx = parse_usize_vec(inputs, "test_idx", ORIGIN).map_err(FutureCvWorldError::from)?;
    let batch_size =
        require_usize(inputs, "batch_size", ORIGIN).map_err(FutureCvWorldError::from)?;
    let epochs = require_usize(inputs, "epochs", ORIGIN).map_err(FutureCvWorldError::from)?;
    let lr = require_f64(inputs, "lr", ORIGIN).map_err(FutureCvWorldError::from)?;
    let adam_eps = require_f64(inputs, "adam_eps", ORIGIN).map_err(FutureCvWorldError::from)?;
    let window_seed_offset =
        require_f64(inputs, "window_seed_offset", ORIGIN).map_err(FutureCvWorldError::from)?;
    let train_loss_mode =
        require_str(inputs, "train_loss_mode", ORIGIN).map_err(FutureCvWorldError::from)?;
    let quality_target_mode =
        require_str(inputs, "quality_target_mode", ORIGIN).map_err(FutureCvWorldError::from)?;
    let missing_key =
        require_str(inputs, "missing_key", ORIGIN).map_err(FutureCvWorldError::from)?;

    if epochs == 0 || batch_size == 0 {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "train",
            ORIGIN,
            "epochs 与 batch_size 须为正整数",
        ));
    }
    if !matches!(
        train_loss_mode,
        "main_only_fcao_alias" | "main_plus_quality"
    ) {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "train_loss_mode",
            ORIGIN,
            "不支持的训练损失模式",
        ));
    }

    let nh = cfg.n_hist_features;
    let ncv = cfg.n_future_cv_features;
    let nq = cfg.n_quality_features;
    let cout = cfg.c_out;
    let pred_len = cfg.pred_len;

    let (mean, scale, norm) =
        make_norm_series(&values, train_end, ORIGIN).map_err(FutureCvWorldError::from)?;
    let w = build_fcv_windows(
        &norm,
        seq_len,
        pred_len,
        label_len,
        nh,
        ncv,
        nq,
        cout,
        window_seed_offset,
        ORIGIN,
    )?;
    let yquals = make_quality_targets(&w.y_mains, quality_target_mode, pred_len, ORIGIN)?;
    let win_count = w.x_hists.len();
    check_indices(&train_idx, win_count, "train_idx", ORIGIN)?;
    check_indices(&val_idx, win_count, "val_idx", ORIGIN)?;
    check_indices(&test_idx, win_count, "test_idx", ORIGIN)?;

    let init_model = FutureCVInvertedWorldModel::init(cfg.clone(), &spec, seed)?;
    let init_sha = init_model.weights_sha256()?;
    let init_bufs = init_model.f32_buffers()?;
    let mut cur_params = init_model.named_parameters();
    let mut opt = FcvNamedAdam::with_eps(&cur_params, lr, adam_eps, ORIGIN)?;

    let mut batch_losses = Vec::new();
    let mut batch_main_losses = Vec::new();
    let mut batch_qual_losses = Vec::new();
    let mut first_md = None;
    let mut first_qp = None;
    let mut input_gradient = None;
    let mut fcv_input_gradient = None;
    let mut fcv_grad_is_none = false;
    let mut first_grad_l2 = None;
    let mut first_updated_l2 = None;
    let mut key_w = None;

    let mut val_main_maes = Vec::with_capacity(epochs);
    let mut val_main_rmses = Vec::with_capacity(epochs);
    let mut val_qual_maes = Vec::with_capacity(epochs);
    let mut val_qual_rmses = Vec::with_capacity(epochs);
    let mut val_total_rmses = Vec::with_capacity(epochs);
    let mut best_rmse = f64::INFINITY;
    let mut selected_epoch = 1usize;
    let mut best_params = snapshot_params(&cur_params, ORIGIN)?;

    for epoch in 1..=epochs {
        ctx.check().map_err(FutureCvWorldError::from)?;
        for chunk in train_idx.chunks(batch_size) {
            ctx.check().map_err(FutureCvWorldError::from)?;
            let bxh_raw = slice_batch_3d(&w.x_hists, chunk, seq_len, nh, "bxh", ORIGIN)?;
            let bq = slice_batch_2d(&w.q_ctxs, chunk, nq, "bq", ORIGIN)?;
            let bfcv_raw = slice_batch_3d(&w.f_cvs, chunk, pred_len, ncv, "bfcv", ORIGIN)?;
            let byb = slice_batch_3d(&w.y_bases, chunk, pred_len, cout, "byb", ORIGIN)?;
            let byh = slice_batch_3d(&w.y_hists, chunk, label_len, cout, "byh", ORIGIN)?;
            let bym = slice_batch_3d(&w.y_mains, chunk, pred_len, cout, "bym", ORIGIN)?;
            let byq = slice_batch_3d(&yquals, chunk, pred_len, 1, "byq", ORIGIN)?;

            let var_params = wrap_leaf_vars(&cur_params, ORIGIN)?;
            let step_model = init_model.rebind_vars(&var_params)?;
            let is_first = first_md.is_none();
            let bxh_var = if is_first {
                Some(Var::from_tensor(&bxh_raw).map_err(|e| fcv_c_err(ORIGIN, "bxh_var", e))?)
            } else {
                None
            };
            let bfcv_var = if is_first {
                Some(Var::from_tensor(&bfcv_raw).map_err(|e| fcv_c_err(ORIGIN, "bfcv_var", e))?)
            } else {
                None
            };
            let bxh_in = match &bxh_var {
                Some(v) => v.as_tensor().clone(),
                None => bxh_raw,
            };
            let bfcv_in = match &bfcv_var {
                Some(v) => v.as_tensor().clone(),
                None => bfcv_raw,
            };

            let out = step_model.forward(&bxh_in, &bq, &bfcv_in, Some(&byb), Some(&byh))?;
            let lm = mse_loss(&out.y_main, &bym, ORIGIN).map_err(FutureCvWorldError::from)?;
            let lq = mse_loss(&out.y_fcao_alias, &byq, ORIGIN).map_err(FutureCvWorldError::from)?;
            let loss = if train_loss_mode == "main_plus_quality" {
                lm.add(&lq).map_err(|e| fcv_c_err(ORIGIN, "loss_add", e))?
            } else {
                lm.clone()
            };

            let lm_val = lm
                .to_scalar::<f32>()
                .map_err(|e| fcv_c_err(ORIGIN, "lm", e))? as f64;
            let lq_val = lq
                .to_scalar::<f32>()
                .map_err(|e| fcv_c_err(ORIGIN, "lq", e))? as f64;
            let loss_val = loss
                .to_scalar::<f32>()
                .map_err(|e| fcv_c_err(ORIGIN, "loss", e))? as f64;
            if !lm_val.is_finite() || !lq_val.is_finite() || !loss_val.is_finite() {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::Tensor,
                    "loss",
                    ORIGIN,
                    "训练损失含非有限值",
                ));
            }

            let grads = loss
                .backward()
                .map_err(|e| fcv_c_err(ORIGIN, "backward", e))?;
            batch_main_losses.push(lm_val);
            batch_qual_losses.push(lq_val);
            batch_losses.push(loss_val);

            if is_first {
                first_md = Some(
                    tensor_to_json(&out.y_main, ORIGIN, "first_main_pred")
                        .map_err(FutureCvWorldError::from)?,
                );
                first_qp = Some(
                    tensor_to_json(&out.y_fcao_alias, ORIGIN, "first_quality_pred")
                        .map_err(FutureCvWorldError::from)?,
                );
                if let Some(v) = &bxh_var {
                    let ig = grads.get(v.as_tensor()).ok_or_else(|| {
                        FutureCvWorldError::new(
                            FutureCvWorldErrorKind::Tensor,
                            "input_gradient",
                            ORIGIN,
                            "首步反传缺少 x_hist 输入梯度",
                        )
                    })?;
                    input_gradient = Some(
                        tensor_to_json(ig, ORIGIN, "input_gradient")
                            .map_err(FutureCvWorldError::from)?,
                    );
                }
                if let Some(v) = &bfcv_var {
                    match grads.get(v.as_tensor()) {
                        Some(fg) => {
                            fcv_grad_is_none = false;
                            fcv_input_gradient = Some(
                                tensor_to_json(fg, ORIGIN, "future_cv_input_gradient")
                                    .map_err(FutureCvWorldError::from)?,
                            );
                        }
                        None => {
                            fcv_grad_is_none = true;
                            let zeros =
                                Tensor::zeros(v.as_tensor().dims(), DType::F32, &Device::Cpu)
                                    .map_err(|e| fcv_c_err(ORIGIN, "future_cv_grad_zeros", e))?;
                            fcv_input_gradient = Some(
                                tensor_to_json(&zeros, ORIGIN, "future_cv_input_gradient")
                                    .map_err(FutureCvWorldError::from)?,
                            );
                        }
                    }
                }
                first_grad_l2 = Some(Value::Object(opt.grad_l2_map(
                    &var_params,
                    &grads,
                    ORIGIN,
                )?));
                cur_params = opt.step_named(&var_params, &grads, ORIGIN)?;
                first_updated_l2 = Some(Value::Object(opt.param_l2_map(&cur_params, ORIGIN)?));
                key_w = Some(Value::Object(collect_key_weights(
                    &cur_params,
                    &KEY_WEIGHTS,
                    ORIGIN,
                )?));
            } else {
                cur_params = opt.step_named(&var_params, &grads, ORIGIN)?;
            }
        }

        let vxh = slice_batch_3d(&w.x_hists, &val_idx, seq_len, nh, "vxh", ORIGIN)?;
        let vq = slice_batch_2d(&w.q_ctxs, &val_idx, nq, "vq", ORIGIN)?;
        let vfcv = slice_batch_3d(&w.f_cvs, &val_idx, pred_len, ncv, "vfcv", ORIGIN)?;
        let vyb = slice_batch_3d(&w.y_bases, &val_idx, pred_len, cout, "vyb", ORIGIN)?;
        let vyh = slice_batch_3d(&w.y_hists, &val_idx, label_len, cout, "vyh", ORIGIN)?;
        let vym = slice_batch_3d(&w.y_mains, &val_idx, pred_len, cout, "vym", ORIGIN)?
            .affine(scale, mean)
            .map_err(|e| fcv_c_err(ORIGIN, "vym_denorm", e))?;
        let vyq = slice_batch_3d(&yquals, &val_idx, pred_len, 1, "vyq", ORIGIN)?
            .affine(scale, mean)
            .map_err(|e| fcv_c_err(ORIGIN, "vyq_denorm", e))?;
        let val_model = FutureCVInvertedWorldModel::from_named_and_buffers(
            cfg.clone(),
            &cur_params,
            &init_bufs,
        )?;
        let val_out = val_model.forward(&vxh, &vq, &vfcv, Some(&vyb), Some(&vyh))?;
        let vmp = val_out
            .y_main
            .affine(scale, mean)
            .map_err(|e| fcv_c_err(ORIGIN, "vmp_denorm", e))?;
        let vqp = val_out
            .y_fcao_alias
            .affine(scale, mean)
            .map_err(|e| fcv_c_err(ORIGIN, "vqp_denorm", e))?;
        let (mm, mr) = mae_rmse_f64(&vmp, &vym, ORIGIN).map_err(FutureCvWorldError::from)?;
        let (qm, qr) = mae_rmse_f64(&vqp, &vyq, ORIGIN).map_err(FutureCvWorldError::from)?;
        let tot_r = mr + qr;
        val_main_maes.push(mm);
        val_main_rmses.push(mr);
        val_qual_maes.push(qm);
        val_qual_rmses.push(qr);
        val_total_rmses.push(tot_r);
        if tot_r < best_rmse {
            best_rmse = tot_r;
            selected_epoch = epoch;
            best_params = snapshot_params(&cur_params, ORIGIN)?;
        }
    }

    let best_model =
        FutureCVInvertedWorldModel::from_named_and_buffers(cfg.clone(), &best_params, &init_bufs)?;
    let txh = slice_batch_3d(&w.x_hists, &test_idx, seq_len, nh, "txh", ORIGIN)?;
    let tq = slice_batch_2d(&w.q_ctxs, &test_idx, nq, "tq", ORIGIN)?;
    let tfcv = slice_batch_3d(&w.f_cvs, &test_idx, pred_len, ncv, "tfcv", ORIGIN)?;
    let tyb = slice_batch_3d(&w.y_bases, &test_idx, pred_len, cout, "tyb", ORIGIN)?;
    let tyh = slice_batch_3d(&w.y_hists, &test_idx, label_len, cout, "tyh", ORIGIN)?;
    let tym = slice_batch_3d(&w.y_mains, &test_idx, pred_len, cout, "tym", ORIGIN)?
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(ORIGIN, "tym_denorm", e))?;
    let tyq = slice_batch_3d(&yquals, &test_idx, pred_len, 1, "tyq", ORIGIN)?
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(ORIGIN, "tyq_denorm", e))?;

    let test_out = best_model.forward(&txh, &tq, &tfcv, Some(&tyb), Some(&tyh))?;
    let tmp = test_out
        .y_main
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(ORIGIN, "tmp_denorm", e))?;
    let tqp = test_out
        .y_fcao_alias
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(ORIGIN, "tqp_denorm", e))?;
    let (tmm, tmr) = mae_rmse_f64(&tmp, &tym, ORIGIN).map_err(FutureCvWorldError::from)?;
    let (tqm, tqr) = mae_rmse_f64(&tqp, &tyq, ORIGIN).map_err(FutureCvWorldError::from)?;

    let st_bytes = best_model.encode_safetensors()?;
    let reloaded = FutureCVInvertedWorldModel::decode_from_safetensors(cfg.clone(), &st_bytes)?;
    let rel_out = reloaded.forward(&txh, &tq, &tfcv, Some(&tyb), Some(&tyh))?;
    let rmp = rel_out
        .y_main
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(ORIGIN, "rmp_denorm", e))?;
    let rqp = rel_out
        .y_fcao_alias
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(ORIGIN, "rqp_denorm", e))?;

    let mut bad_params = best_params;
    let mut bad_bufs = init_bufs;
    let removed_p = bad_params.remove(missing_key).is_some();
    let removed_b = bad_bufs.remove(missing_key).is_some();
    if !removed_p && !removed_b {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "missing_key",
            ORIGIN,
            "missing_key 不存在于模型状态字典",
        ));
    }
    let missing_key_error =
        match FutureCVInvertedWorldModel::from_named_and_buffers(cfg, &bad_params, &bad_bufs) {
            Err(e) if e.kind == FutureCvWorldErrorKind::IncompatibleCheckpoint => "missing_key",
            Ok(_) => {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::IncompatibleCheckpoint,
                    "missing_key",
                    ORIGIN,
                    "缺失关键权重未被严格加载拦截",
                ));
            }
            Err(e) => return Err(e),
        };

    let first_md = first_md.ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "train_idx",
            ORIGIN,
            "训练未执行任何批次",
        )
    })?;
    let first_qp = first_qp.ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Tensor,
            "first_quality_pred",
            ORIGIN,
            "缺少首步质量预测输出",
        )
    })?;
    let input_gradient = input_gradient.ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Tensor,
            "input_gradient",
            ORIGIN,
            "缺少首步 x_hist 输入梯度",
        )
    })?;
    let fcv_input_gradient = fcv_input_gradient.ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Tensor,
            "future_cv_input_gradient",
            ORIGIN,
            "缺少首步 future_cv 输入梯度",
        )
    })?;
    let first_grad_l2 = first_grad_l2.ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Tensor,
            "first_grad_l2",
            ORIGIN,
            "缺少首步梯度范数",
        )
    })?;
    let first_updated_l2 = first_updated_l2.ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Tensor,
            "first_updated_l2",
            ORIGIN,
            "缺少首步更新后参数范数",
        )
    })?;
    let key_w = key_w.ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Tensor,
            "key_updated_weights",
            ORIGIN,
            "缺少首步关键权重快照",
        )
    })?;

    Ok(json!({
        "mean": mean,
        "scale": scale,
        "initial_weights_sha256": init_sha,
        "train_compute_layer": "native_pytorch_cpu",
        "train_mamba_ssm_used": false,
        "batch_losses": batch_losses,
        "batch_main_losses": batch_main_losses,
        "batch_quality_losses": batch_qual_losses,
        "first_main_pred": first_md,
        "first_quality_pred": first_qp,
        "input_gradient": input_gradient,
        "future_cv_input_gradient": fcv_input_gradient,
        "future_cv_grad_is_none": fcv_grad_is_none,
        "first_grad_l2": first_grad_l2,
        "first_updated_l2": first_updated_l2,
        "key_updated_weights": key_w,
        "selected_epoch": selected_epoch,
        "val_main_maes": val_main_maes,
        "val_main_rmses": val_main_rmses,
        "val_quality_maes": val_qual_maes,
        "val_quality_rmses": val_qual_rmses,
        "val_total_rmses": val_total_rmses,
        "test_main_pred": tensor_to_json(&tmp, ORIGIN, "test_main_pred").map_err(FutureCvWorldError::from)?,
        "test_quality_pred": tensor_to_json(&tqp, ORIGIN, "test_quality_pred").map_err(FutureCvWorldError::from)?,
        "test_main_mae": tmm,
        "test_main_rmse": tmr,
        "test_quality_mae": tqm,
        "test_quality_rmse": tqr,
        "reloaded_test_main_pred": tensor_to_json(&rmp, ORIGIN, "reloaded_test_main_pred").map_err(FutureCvWorldError::from)?,
        "reloaded_test_quality_pred": tensor_to_json(&rqp, ORIGIN, "reloaded_test_quality_pred").map_err(FutureCvWorldError::from)?,
        "missing_key_error": missing_key_error,
    }))
}

pub fn run_case(
    branch: &str,
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, FutureCvWorldError> {
    ctx.check().map_err(FutureCvWorldError::from)?;
    match branch {
        "contract" => run_contract(inputs, ctx),
        "train_401" | "train_402" | "train_403" => run_train(inputs, ctx),
        _ => Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "branch",
            ORIGIN,
            "不支持的 FutureCVInvertedWorldModel 参考分支",
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::path::Path;
    use std::time::{Duration, Instant};

    use candle_core::{DType, Device, Tensor};
    use its_core::RunContext;
    use its_models::future_cv::{FutureCvInputs, FutureCvOutput, Respond};
    use its_models::future_cv_world::inverted::{Config, FutureCVInvertedWorldModel};
    use its_models::future_cv_world::{
        FUTURE_CV_INVERTED_WORLD_MODEL_ID, FutureCvInitSpec, FutureCvWorldErrorKind,
        FutureCvWorldModel,
    };
    use serde_json::{Value, json};

    use super::run_case;

    fn load_json(rel: &str) -> Result<Value, String> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(rel);
        let raw = fs::read_to_string(&path).map_err(|e| format!("读取 {rel} 失败: {e}"))?;
        serde_json::from_str(&raw).map_err(|e| format!("解析 {rel} 失败: {e}"))
    }

    fn compare_numeric(
        actual: &Value,
        expected: &Value,
        atol: f64,
        rtol: f64,
        path: &str,
    ) -> Result<f64, String> {
        match (actual, expected) {
            (Value::Number(a), Value::Number(e)) => {
                let av = a
                    .as_f64()
                    .ok_or_else(|| format!("{path}: actual 非有限数"))?;
                let ev = e
                    .as_f64()
                    .ok_or_else(|| format!("{path}: expected 非有限数"))?;
                let diff = (av - ev).abs();
                let tol = atol + rtol * ev.abs();
                if diff > tol {
                    return Err(format!(
                        "{path}: actual={av:.9e} expected={ev:.9e} diff={diff:.9e} > tol={tol:.9e} (atol={atol}, rtol={rtol})"
                    ));
                }
                Ok(diff)
            }
            (Value::Array(a), Value::Array(e)) => {
                if a.len() != e.len() {
                    return Err(format!(
                        "{path}: 数组长度不符 actual={} expected={}",
                        a.len(),
                        e.len()
                    ));
                }
                let mut max_diff = 0.0_f64;
                for (i, (ai, ei)) in a.iter().zip(e.iter()).enumerate() {
                    let d = compare_numeric(ai, ei, atol, rtol, &format!("{path}[{i}]"))?;
                    if d > max_diff {
                        max_diff = d;
                    }
                }
                Ok(max_diff)
            }
            (Value::Object(a), Value::Object(e)) => {
                let a_keys: BTreeSet<&str> = a.keys().map(String::as_str).collect();
                let e_keys: BTreeSet<&str> = e.keys().map(String::as_str).collect();
                if a_keys != e_keys {
                    return Err(format!(
                        "{path}: 键集合不符 actual={a_keys:?} expected={e_keys:?}"
                    ));
                }
                let mut max_diff = 0.0_f64;
                for (k, ev) in e {
                    let av = a.get(k).ok_or_else(|| format!("{path}.{k}: 缺少键"))?;
                    let d = compare_numeric(av, ev, atol, rtol, &format!("{path}.{k}"))?;
                    if d > max_diff {
                        max_diff = d;
                    }
                }
                Ok(max_diff)
            }
            _ => Err(format!(
                "{path}: JSON 类型不符 actual={actual} expected={expected}"
            )),
        }
    }

    #[test]
    fn inverted_matches_frozen_reference_26_and_rules_cpu9() -> Result<(), String> {
        let ref_doc = load_json("evidence/references/26.json")?;
        let rules_doc = load_json("evidence/rules/4.0.1-cpu-9.json")?;

        let exact_keys: BTreeSet<String> = rules_doc["exact"]
            .as_array()
            .ok_or_else(|| "rules.exact 缺失".to_owned())?
            .iter()
            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
            .collect();

        let mut tol_map: BTreeMap<(String, String), (f64, f64)> = BTreeMap::new();
        for rule in rules_doc["rules"]
            .as_array()
            .ok_or_else(|| "rules.rules 缺失".to_owned())?
        {
            if rule["id"].as_str() != Some(FUTURE_CV_INVERTED_WORLD_MODEL_ID) {
                continue;
            }
            let task = rule["task"]
                .as_str()
                .ok_or_else(|| "rule.task 缺失".to_owned())?
                .to_owned();
            let output = rule["output"]
                .as_str()
                .ok_or_else(|| "rule.output 缺失".to_owned())?
                .to_owned();
            let atol = rule["atol"]
                .as_f64()
                .ok_or_else(|| "rule.atol 缺失".to_owned())?;
            let rtol = rule["rtol"]
                .as_f64()
                .ok_or_else(|| "rule.rtol 缺失".to_owned())?;
            tol_map
                .entry((task, output))
                .and_modify(|(ea, er)| {
                    *ea = ea.min(atol);
                    *er = er.min(rtol);
                })
                .or_insert((atol, rtol));
        }

        let item = ref_doc["items"][FUTURE_CV_INVERTED_WORLD_MODEL_ID]
            .as_object()
            .ok_or_else(|| "26.json 缺少 FutureCVInvertedWorldModel 条目".to_owned())?;

        let branch_tasks = [
            ("contract", "long_term_forecast"),
            ("train_401", "long_term_forecast"),
            ("train_402", "long_term_forecast"),
            ("train_403", "long_term_forecast"),
        ];

        let ctx = RunContext::new(256 << 20, None);
        for (branch, task) in branch_tasks {
            let case = item
                .get(branch)
                .ok_or_else(|| format!("26.json 缺少分支 {branch}"))?;
            let inputs = &case["inputs"];
            let expected_outputs = case["outputs"]
                .as_object()
                .ok_or_else(|| format!("{branch}.outputs 非对象"))?;

            let actual_val = run_case(branch, inputs, &ctx)
                .map_err(|e| format!("分支 {branch} 执行失败: {e}"))?;
            let actual_outputs = actual_val
                .as_object()
                .ok_or_else(|| format!("{branch} 实际输出非对象"))?;

            let act_keys: BTreeSet<&str> = actual_outputs.keys().map(String::as_str).collect();
            let exp_keys: BTreeSet<&str> = expected_outputs.keys().map(String::as_str).collect();
            if act_keys != exp_keys {
                return Err(format!(
                    "分支 {branch} 输出键不匹配: actual={act_keys:?} expected={exp_keys:?}"
                ));
            }

            for (key, exp_v) in expected_outputs {
                let act_v = actual_outputs
                    .get(key)
                    .ok_or_else(|| format!("{branch}.{key} 缺失"))?;
                if exact_keys.contains(key) {
                    if act_v != exp_v {
                        return Err(format!(
                            "分支 {branch} exact 项 {key} 不一致: actual={act_v} expected={exp_v}"
                        ));
                    }
                } else {
                    let &(atol, rtol) = tol_map
                        .get(&(task.to_owned(), key.clone()))
                        .ok_or_else(|| format!("规则表缺少 ({task}, {key}) 容差定义"))?;
                    let _ = compare_numeric(act_v, exp_v, atol, rtol, &format!("{branch}.{key}"))?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn inverted_frozen_buffers_affine_safetensors_and_guardrails() -> Result<(), String> {
        let cfg: Config = serde_json::from_value(json!({
            "n_hist_features": 5,
            "n_future_cv_features": 2,
            "n_quality_features": 3,
            "seq_len": 12,
            "pred_len": 4,
            "c_out": 3,
            "d_model": 8,
            "n_heads": 3,
            "e_layers": 1,
            "dropout": 0.0,
            "inverted_revin_affine": true,
            "cv_encoder_mode": "patch",
            "cv_patch_size": 2,
            "cv_injection_mode": "residual_film",
            "cv_injection_gamma_init": 0.75,
            "cv_inject_freeze": true,
            "cv_inject_init_gain": 1.0
        }))
        .map_err(|e| format!("配置解析失败: {e}"))?;
        assert_eq!(cfg.resolved_n_heads(), 2);

        let spec = FutureCvInitSpec::default();
        let m =
            FutureCVInvertedWorldModel::init(cfg.clone(), &spec, 401).map_err(|e| e.to_string())?;
        assert_eq!(m.id(), FUTURE_CV_INVERTED_WORLD_MODEL_ID);
        assert_eq!(m.task(), "long_term_forecast");
        assert_eq!(m.output_var_start(), 2);
        assert_eq!(m.n_tokens(), 9);
        assert!(m.is_cv_inject_frozen());

        let p_keys: BTreeSet<String> = m.named_parameters().keys().cloned().collect();
        let b_keys: BTreeSet<String> = m
            .f32_buffers()
            .map_err(|e| e.to_string())?
            .keys()
            .cloned()
            .collect();
        assert!(p_keys.is_disjoint(&b_keys));
        assert!(p_keys.contains("hist_revin.affine_weight"));
        assert!(p_keys.contains("cv_revin.affine_weight"));
        assert_eq!(b_keys.len(), 3);
        assert!(b_keys.contains("cv_inject_proj.weight"));
        assert!(b_keys.contains("cv_inject_proj.bias"));
        assert!(b_keys.contains("cv_inject_gamma"));

        // safetensors 往返与 config_json 往返
        let bytes = m.encode_safetensors().map_err(|e| e.to_string())?;
        let reloaded = FutureCVInvertedWorldModel::decode_from_safetensors(cfg.clone(), &bytes)
            .map_err(|e| e.to_string())?;
        assert_eq!(
            m.weights_sha256().map_err(|e| e.to_string())?,
            reloaded.weights_sha256().map_err(|e| e.to_string())?
        );
        let cfg_rt: Config = serde_json::from_value(m.config_json().map_err(|e| e.to_string())?)
            .map_err(|e| format!("config_json 反序列化失败: {e}"))?;
        assert_eq!(cfg_rt, cfg);

        let xh = Tensor::ones((1, 12, 5), DType::F32, &Device::Cpu).map_err(|e| e.to_string())?;
        let qc = Tensor::ones((1, 3), DType::F32, &Device::Cpu).map_err(|e| e.to_string())?;
        let fcv = Tensor::ones((1, 4, 2), DType::F32, &Device::Cpu).map_err(|e| e.to_string())?;
        let resp = m
            .respond_forward(&FutureCvInputs::new(&xh, &qc, &fcv, None, None))
            .map_err(|e| e.to_string())?;
        assert!(matches!(resp, FutureCvOutput::Joint { .. }));
        assert_eq!(resp.y_main().dims(), &[1, 4, 3]);

        // 非响应配置（hybrid 零残差缩放且零混合、零编码层无注入、零输出头）必须被 Respond 门控拒绝
        let mut nr_cfg = cfg.clone();
        nr_cfg.main_output_mode = "hybrid".to_owned();
        nr_cfg.main_residual_scale = 0.0;
        nr_cfg.hybrid_direct_residual_blend = 0.0;
        let nr_model =
            FutureCVInvertedWorldModel::init(nr_cfg, &spec, 401).map_err(|e| e.to_string())?;
        assert!(!nr_model.can_respond());
        assert!(nr_model.require_respond().is_err());
        assert!(
            nr_model
                .respond_forward(&FutureCvInputs::new(&xh, &qc, &fcv, None, None))
                .is_err()
        );

        let mut no_enc_cfg = cfg.clone();
        no_enc_cfg.e_layers = 0;
        no_enc_cfg.cv_injection_mode = "none".to_owned();
        let no_enc_m =
            FutureCVInvertedWorldModel::init(no_enc_cfg, &spec, 401).map_err(|e| e.to_string())?;
        assert!(!no_enc_m.can_respond());
        assert!(no_enc_m.require_respond().is_err());

        let mut zero_dec_cfg = cfg;
        zero_dec_cfg.cv_injection_mode = "none".to_owned();
        let base_no_inj = FutureCVInvertedWorldModel::init(zero_dec_cfg.clone(), &spec, 401)
            .map_err(|e| e.to_string())?;
        let mut zero_params = base_no_inj.named_parameters();
        let dec_shape = zero_params["decoder.weight"].dims().to_vec();
        zero_params.insert(
            "decoder.weight".to_owned(),
            Tensor::zeros(dec_shape, DType::F32, &Device::Cpu).map_err(|e| e.to_string())?,
        );
        let zero_dec_m = FutureCVInvertedWorldModel::from_named(zero_dec_cfg, &zero_params)
            .map_err(|e| e.to_string())?;
        assert!(!zero_dec_m.can_respond());
        assert!(zero_dec_m.require_respond().is_err());

        // 未知分支脱敏（不回显用户输入）
        let ctx = RunContext::new(64 << 20, None);
        let secret_branch = "secret_inv_branch_token_xyz";
        let err = run_case(secret_branch, &json!({}), &ctx)
            .err()
            .ok_or_else(|| "未知分支应拒载".to_owned())?;
        assert_eq!(err.kind, FutureCvWorldErrorKind::InvalidInput);
        assert!(!err.reason.contains(secret_branch));

        // 过期上下文立即中止
        let expired = RunContext::new(64 << 20, Some(Instant::now()));
        std::thread::sleep(Duration::from_millis(2));
        let derr = run_case("contract", &json!({}), &expired)
            .err()
            .ok_or_else(|| "过期上下文应拦截".to_owned())?;
        assert_eq!(derr.to_core_error().code, "deadline_exceeded");
        Ok(())
    }
}
