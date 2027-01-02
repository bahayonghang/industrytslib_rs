//! `FutureCVMambaCrossAttnOnly` 训练与参考运行器（#26，4.0.1-cpu-9，方案 A）。

use candle_core::{Tensor, Var};
use its_core::RunContext;
use its_models::future_cv_world::mamba_cross_attn::{
    FutureCVMambaCrossAttnOnly, FutureCVMambaCrossAttnOnlyConfig, MambaCrossAttnOutput,
};
use its_models::future_cv_world::shared::SequenceMixerType;
use its_models::future_cv_world::{
    FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID, FutureCvWorldError, FutureCvWorldErrorKind,
    FutureCvWorldModel, NamedTensors, PINNED_MAMBA_SSM_REV, fcao_alias_from_main, wrap_leaf_vars,
};
use serde_json::{Map, Value, json};

use crate::future_cv_world::{
    FcvNamedAdam, build_fcv_windows, check_indices, check_mamba_scan_chunk, collect_key_weights,
    fcv_c_err, make_quality_targets, max_abs_diff, parse_init_spec, slice_batch_2d, slice_batch_3d,
    snapshot_params, tensor_max_abs,
};
use crate::mamba::{
    mae_rmse_f64, make_norm_series, mse_loss, parse_f32_tensor, parse_f64_vec, parse_usize_vec,
    require_f64, require_obj_field, require_str, require_u64, require_usize, tensor_all_finite,
    tensor_to_json, tensors_bit_equal,
};

const ID: &str = FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID;

fn key_weights_for_mixer(mixer_type: SequenceMixerType) -> [&'static str; 4] {
    let mixer_key = match mixer_type {
        SequenceMixerType::Mamba | SequenceMixerType::Auto => {
            "inner.blocks.0.mixer.mamba.in_proj.weight"
        }
        SequenceMixerType::Gru => "inner.blocks.0.mixer.gru.weight_ih_l0",
        SequenceMixerType::Ffn => "inner.blocks.0.mixer.ffn.0.weight",
    };
    [
        "inner.hist_proj.weight",
        mixer_key,
        "inner.head.4.weight",
        "quality_head.network.4.weight",
    ]
}

fn abs_sum_f64(t: &Tensor, field: &str) -> Result<f64, FutureCvWorldError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|v| v.flatten_all())
        .and_then(|v| v.to_vec1::<f32>())
        .map_err(|e| fcv_c_err(ID, field, e))?;
    Ok(vals.into_iter().map(|v| (v as f64).abs()).sum())
}

fn parse_cfg(
    inputs: &Value,
    key: &str,
) -> Result<FutureCVMambaCrossAttnOnlyConfig, FutureCvWorldError> {
    let raw = require_obj_field(inputs, key, ID).map_err(FutureCvWorldError::from)?;
    FutureCVMambaCrossAttnOnlyConfig::from_json_checked(raw)
}

fn require_joint(
    out: MambaCrossAttnOutput,
    field: &str,
) -> Result<(Tensor, Tensor), FutureCvWorldError> {
    match out {
        MambaCrossAttnOutput::Joint {
            y_main, y_quality, ..
        } => Ok((y_main, y_quality)),
        MambaCrossAttnOutput::ProcessOnly { .. } => Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::Core,
            field,
            ID,
            "joint 阶段期望返回双输出",
        )),
    }
}

fn run_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, FutureCvWorldError> {
    ctx.check().map_err(FutureCvWorldError::from)?;
    let base_cfg = parse_cfg(inputs, "config")?;
    let cfg_gru = parse_cfg(inputs, "config_gru")?;
    let cfg_pre = parse_cfg(inputs, "config_pretrain")?;
    let cfg_hyb = parse_cfg(inputs, "config_hybrid")?;
    let seed = require_u64(inputs, "init_seed", ID).map_err(FutureCvWorldError::from)?;
    let spec = parse_init_spec(inputs, ID)?;

    let get_t = |k: &str| -> Result<Tensor, FutureCvWorldError> {
        let v = require_obj_field(inputs, k, ID).map_err(FutureCvWorldError::from)?;
        parse_f32_tensor(v, k, ID).map_err(FutureCvWorldError::from)
    };
    let xh = get_t("x_hist")?;
    let qc = get_t("quality_ctx")?;
    let fcv = get_t("future_cv")?;
    let fcv_pt = get_t("future_cv_perturbed")?;
    let yb = get_t("y_baseline")?;
    let yh = get_t("y_history")?;
    let yh_pt = get_t("y_history_perturbed")?;
    let c_xh = get_t("const_x_hist")?;
    let c_qc = get_t("const_quality_ctx")?;
    let c_fcv = get_t("const_future_cv")?;
    let c_yb = get_t("const_y_baseline")?;

    let m = FutureCVMambaCrossAttnOnly::init(base_cfg.clone(), &spec, seed)?;
    let m_gru = FutureCVMambaCrossAttnOnly::init(cfg_gru, &spec, seed)?;
    let m_hyb = FutureCVMambaCrossAttnOnly::init(cfg_hyb, &spec, seed)?;

    // 共享 inner 权重核对 process_pretrain 单输出与 joint 主输出严格一致
    let m_params = m.named_parameters();
    let m_bufs = m.f32_buffers()?;
    let mut shared_inner = NamedTensors::new();
    for (k, v) in &m_params {
        if !k.starts_with("quality_head.") {
            shared_inner.insert(
                k.clone(),
                v.detach().copy().map_err(|e| fcv_c_err(ID, k, e))?,
            );
        }
    }
    let m_pre =
        FutureCVMambaCrossAttnOnly::from_named_and_buffers(cfg_pre, &shared_inner, Some(&m_bufs))?;

    let mut cfg_nocv = base_cfg.clone();
    cfg_nocv.enable_future_cv_branch = false;
    let m_nocv = FutureCVMambaCrossAttnOnly::init(cfg_nocv, &spec, seed)?;

    let (ym, yf) = require_joint(
        m.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?,
        "joint_out",
    )?;
    let (ym_h, yf_h) = require_joint(
        m.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh_pt))?,
        "joint_out_h",
    )?;
    let (ym_nb, _) = require_joint(m.forward(&xh, &qc, &fcv, None, Some(&yh))?, "joint_out_nb")?;
    let (ym_pt, _) = require_joint(
        m.forward(&xh, &qc, &fcv_pt, Some(&yb), Some(&yh))?,
        "joint_out_pt",
    )?;
    let (gru_ym, gru_yf) = require_joint(
        m_gru.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?,
        "gru_out",
    )?;
    let (hyb_ym, _) = require_joint(
        m_hyb.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?,
        "hyb_out",
    )?;
    let pre_res = m_pre.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?;
    let pre_single = pre_res.is_single();
    let pre_has_qh = m_pre.has_quality_head();
    let pre_out = pre_res.y_main().clone();
    let pre_matches_joint =
        pre_single && max_abs_diff(&pre_out, &ym, ID, "pre_matches_joint")? == 0.0;
    let (c_ym, c_yf) = require_joint(
        m.forward(&c_xh, &c_qc, &c_fcv, Some(&c_yb), None)?,
        "const_out",
    )?;

    let hidden_inv = max_abs_diff(&ym, &ym_h, ID, "hidden_inv_m")? == 0.0
        && max_abs_diff(&yf, &yf_h, ID, "hidden_inv_f")? == 0.0;
    let pert_diff = max_abs_diff(&ym, &ym_pt, ID, "pert_diff")?;
    let cv_sens = pert_diff > 1e-4;

    // IndependentQualityHead 原始零初始化 & 非别名核验
    let m_raw =
        FutureCVMambaCrossAttnOnly::init_with_zero_quality_head(base_cfg.clone(), &spec, seed)?;
    let (raw_ym, raw_yf) = require_joint(
        m_raw.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?,
        "raw_out",
    )?;
    let q_zero_ok = tensor_max_abs(&raw_yf, ID, "raw_yf")? == 0.0;
    let raw_alias = fcao_alias_from_main(&raw_ym, ID)?;
    let q_not_alias = !tensors_bit_equal(&raw_yf, &raw_alias, ID, "q_not_alias")
        .map_err(FutureCvWorldError::from)?;

    // 质量头梯度断链（y_main.detach()）
    let mut m_qgrad = FutureCVMambaCrossAttnOnly::init(base_cfg.clone(), &spec, seed)?;
    let qg_vars = wrap_leaf_vars(&m_qgrad.named_parameters(), ID)?;
    m_qgrad.rebind_vars(&qg_vars)?;
    let (_, q_b) = require_joint(
        m_qgrad.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?,
        "qgrad_out",
    )?;
    let ones_q = Tensor::ones_like(&q_b).map_err(|e| fcv_c_err(ID, "ones_q", e))?;
    let q_loss = mse_loss(&q_b, &ones_q, ID).map_err(FutureCvWorldError::from)?;
    let q_grads = q_loss
        .backward()
        .map_err(|e| fcv_c_err(ID, "q_backward", e))?;
    let mut inner_all_zero = true;
    let mut qh_any_nonzero = false;
    for (k, p) in &qg_vars {
        if k.starts_with("inner.") {
            if let Some(g) = q_grads.get(p)
                && abs_sum_f64(g, k)? != 0.0
            {
                inner_all_zero = false;
            }
        } else if k.starts_with("quality_head.")
            && let Some(g) = q_grads.get(p)
            && abs_sum_f64(g, k)? > 0.0
        {
            qh_any_nonzero = true;
        }
    }
    let q_grad_main_zero = inner_all_zero && qh_any_nonzero;

    // legacy 全缺 quality_head 可加载 vs 半缺报错 partial_legacy_quality_head
    let m_leg = FutureCVMambaCrossAttnOnly::from_named_and_buffers(
        base_cfg.clone(),
        &shared_inner,
        Some(&m_bufs),
    )?;
    let legacy_full_missing_ok = m_leg.has_quality_head();
    let mut part_state = shared_inner;
    let q0_w = m_params
        .get("quality_head.network.0.weight")
        .ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::Core,
                "quality_head.network.0.weight",
                ID,
                "缺少 quality_head.network.0.weight",
            )
        })?
        .detach()
        .copy()
        .map_err(|e| fcv_c_err(ID, "part_q0", e))?;
    part_state.insert("quality_head.network.0.weight".to_owned(), q0_w);
    let part_err = match FutureCVMambaCrossAttnOnly::from_named_and_buffers(
        base_cfg.clone(),
        &part_state,
        Some(&m_bufs),
    ) {
        Err(e)
            if e.kind == FutureCvWorldErrorKind::IncompatibleCheckpoint
                && e.reason == "partial_legacy_quality_head" =>
        {
            e.reason
        }
        _ => {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::Core,
                "quality_head",
                ID,
                "quality_head 半缺未被按预期拦截",
            ));
        }
    };

    // 反向可达
    let mut m_bwd = FutureCVMambaCrossAttnOnly::init(base_cfg, &spec, seed)?;
    let bwd_vars = wrap_leaf_vars(&m_bwd.named_parameters(), ID)?;
    m_bwd.rebind_vars(&bwd_vars)?;
    let xh_r = Var::from_tensor(&xh).map_err(|e| fcv_c_err(ID, "xh_r", e))?;
    let fcv_r = Var::from_tensor(&fcv).map_err(|e| fcv_c_err(ID, "fcv_r", e))?;
    let (bm, bq) = require_joint(
        m_bwd.forward(
            xh_r.as_tensor(),
            &qc,
            fcv_r.as_tensor(),
            Some(&yb),
            Some(&yh),
        )?,
        "bwd_out",
    )?;
    let bwd_loss = bm
        .sum_all()
        .and_then(|a| bq.sum_all().and_then(|b| a.add(&b)))
        .map_err(|e| fcv_c_err(ID, "bwd_loss", e))?;
    let grads = bwd_loss.backward().map_err(|e| fcv_c_err(ID, "bwd", e))?;
    let bwd_ok = match (grads.get(xh_r.as_tensor()), grads.get(fcv_r.as_tensor())) {
        (Some(gx), Some(gf)) => {
            tensor_all_finite(gx, ID, "gx").map_err(FutureCvWorldError::from)?
                && abs_sum_f64(gx, "gx")? > 0.0
                && tensor_all_finite(gf, ID, "gf").map_err(FutureCvWorldError::from)?
                && abs_sum_f64(gf, "gf")? > 0.0
        }
        _ => false,
    };

    let const_all_finite = tensor_all_finite(&c_ym, ID, "c_ym")
        .map_err(FutureCvWorldError::from)?
        && tensor_all_finite(&c_yf, ID, "c_yf").map_err(FutureCvWorldError::from)?;

    Ok(json!({
        "compute_layer": "mamba_ssm_cpu_ref",
        "mamba_ssm_used": true,
        "pinned_mamba_ssm_rev": PINNED_MAMBA_SSM_REV,
        "gru_compute_layer": "native_pytorch_cpu",
        "gru_mamba_ssm_used": false,
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "const_all_finite": const_all_finite,
        "quality_axis": "independent_absolute_scaled",
        "pretrain_returns_single": pre_single,
        "pretrain_has_quality_head": pre_has_qh,
        "pretrain_matches_joint_main": pre_matches_joint,
        "hidden_future_invariant": hidden_inv,
        "future_cv_sensitive": cv_sens,
        "respond_eligible": cv_sens && m.can_respond(),
        "non_responsive_rejected": m_nocv.require_respond().is_err(),
        "inner_enable_moe": m.inner.config.enable_moe,
        "inner_enable_attn_res": m.inner.config.enable_attn_res,
        "inner_enable_mamba_in_blocks": m.inner.config.enable_mamba_in_blocks,
        "joint_y_main": tensor_to_json(&ym, ID, "joint_y_main").map_err(FutureCvWorldError::from)?,
        "joint_y_fcao": tensor_to_json(&yf, ID, "joint_y_fcao").map_err(FutureCvWorldError::from)?,
        "gru_y_main": tensor_to_json(&gru_ym, ID, "gru_y_main").map_err(FutureCvWorldError::from)?,
        "gru_y_fcao": tensor_to_json(&gru_yf, ID, "gru_y_fcao").map_err(FutureCvWorldError::from)?,
        "pretrain_y_main": tensor_to_json(&pre_out, ID, "pretrain_y_main").map_err(FutureCvWorldError::from)?,
        "hybrid_y_main": tensor_to_json(&hyb_ym, ID, "hybrid_y_main").map_err(FutureCvWorldError::from)?,
        "no_baseline_y_main": tensor_to_json(&ym_nb, ID, "no_baseline_y_main").map_err(FutureCvWorldError::from)?,
        "perturbed_y_main": tensor_to_json(&ym_pt, ID, "perturbed_y_main").map_err(FutureCvWorldError::from)?,
        "future_cv_pert_max_diff": pert_diff,
        "quality_head_zero_init": q_zero_ok,
        "quality_not_alias_of_main": q_not_alias,
        "quality_grad_to_main_zero": q_grad_main_zero,
        "legacy_full_missing_ok": legacy_full_missing_ok,
        "legacy_partial_missing_error": part_err,
        "const_y_main": tensor_to_json(&c_ym, ID, "const_y_main").map_err(FutureCvWorldError::from)?,
        "const_y_fcao": tensor_to_json(&c_yf, ID, "const_y_fcao").map_err(FutureCvWorldError::from)?,
    }))
}

fn run_mixer_and_ablation(inputs: &Value, ctx: &RunContext) -> Result<Value, FutureCvWorldError> {
    ctx.check().map_err(FutureCvWorldError::from)?;
    let base_cfg = parse_cfg(inputs, "config")?;
    let cfg_gru = parse_cfg(inputs, "config_gru")?;
    let seed = require_u64(inputs, "init_seed", ID).map_err(FutureCvWorldError::from)?;
    let spec = parse_init_spec(inputs, ID)?;
    let split_at = require_usize(inputs, "split_at", ID).map_err(FutureCvWorldError::from)?;
    let scan_t = parse_f32_tensor(
        require_obj_field(inputs, "x", ID).map_err(FutureCvWorldError::from)?,
        "x",
        ID,
    )
    .map_err(FutureCvWorldError::from)?;

    let m = FutureCVMambaCrossAttnOnly::init(base_cfg.clone(), &spec, seed)?;
    let m_gru = FutureCVMambaCrossAttnOnly::init(cfg_gru, &spec, seed)?;

    let b0 = m.inner.blocks.first().ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Core,
            "inner.blocks.0",
            ID,
            "模型缺少第 0 层骨干块",
        )
    })?;
    let mamba = b0.mixer.mamba.as_ref().ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Core,
            "inner.blocks.0.mixer.mamba",
            ID,
            "模型第 0 层混合器未启用 Mamba",
        )
    })?;

    let mut out = check_mamba_scan_chunk(mamba, &scan_t, split_at, ID)?;
    let mx_mamba = b0.mixer.forward(&scan_t, ID, "mx_mamba")?;
    let b0_gru = m_gru.inner.blocks.first().ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Core,
            "gru.inner.blocks.0",
            ID,
            "GRU 模型缺少第 0 层骨干块",
        )
    })?;
    let mx_gru = b0_gru.mixer.forward(&scan_t, ID, "mx_gru")?;
    let mamba_vs_gru_diff = max_abs_diff(&mx_mamba, &mx_gru, ID, "mamba_vs_gru_diff")?;

    // 在独立可微图上实测禁用分支（moe / attn_res）梯度为 None，替代分支与 cross_attn 梯度非零
    let mut m_bwd = FutureCVMambaCrossAttnOnly::init(base_cfg.clone(), &spec, seed)?;
    let bwd_vars = wrap_leaf_vars(&m_bwd.named_parameters(), ID)?;
    m_bwd.rebind_vars(&bwd_vars)?;
    let q_dim = base_cfg.quality_dim()?;
    let filter_len = m_bwd
        .inner
        .hist_dwt
        .lo_d
        .dims1()
        .map_err(|e| fcv_c_err(ID, "lo_d", e))?;
    let probe_seq = base_cfg.seq_len.unwrap_or(12).max(filter_len + 2);
    let probe_xh = spec.gen_tensor(
        seed,
        "ablation_probe_xh",
        &[2, probe_seq, base_cfg.n_hist_features],
        ID,
    )?;
    let probe_qc = spec.gen_tensor(seed, "ablation_probe_qc", &[2, q_dim], ID)?;
    let probe_fcv = spec.gen_tensor(
        seed,
        "ablation_probe_fcv",
        &[2, base_cfg.pred_len, base_cfg.n_future_cv_features],
        ID,
    )?;
    let probe_yb = spec.gen_tensor(
        seed,
        "ablation_probe_yb",
        &[2, base_cfg.pred_len, base_cfg.c_out],
        ID,
    )?;
    let (bm, bq) = require_joint(
        m_bwd.forward(&probe_xh, &probe_qc, &probe_fcv, Some(&probe_yb), None)?,
        "ablation_probe",
    )?;
    let bwd_loss = bm
        .sum_all()
        .and_then(|a| bq.sum_all().and_then(|b| a.add(&b)))
        .map_err(|e| fcv_c_err(ID, "ablation_loss", e))?;
    let grads = bwd_loss
        .backward()
        .map_err(|e| fcv_c_err(ID, "ablation_bwd", e))?;

    let mut bypassed_moe_none = true;
    let mut bypassed_ar_none = true;
    let mut moe_rep_nz = false;
    let mut cross_attn_nz = false;
    for (k, p) in &bwd_vars {
        if !k.starts_with("inner.") {
            continue;
        }
        if k.contains(".moe.") && grads.get(p).is_some() {
            bypassed_moe_none = false;
        }
        if k.contains(".attn_res.") && grads.get(p).is_some() {
            bypassed_ar_none = false;
        }
        if k.contains(".moe_replacement.")
            && let Some(g) = grads.get(p)
            && abs_sum_f64(g, k)? > 0.0
        {
            moe_rep_nz = true;
        }
        if (k.contains(".cross_attn.") || k.contains("fusion_attn."))
            && let Some(g) = grads.get(p)
            && abs_sum_f64(g, k)? > 0.0
        {
            cross_attn_nz = true;
        }
    }

    out.insert(
        "bypassed_moe_grad_all_none".into(),
        json!(bypassed_moe_none),
    );
    out.insert(
        "bypassed_attn_res_grad_all_none".into(),
        json!(bypassed_ar_none),
    );
    out.insert("moe_replacement_grad_nonzero".into(), json!(moe_rep_nz));
    out.insert("cross_attn_grad_nonzero".into(), json!(cross_attn_nz));
    out.insert(
        "mixer_mamba_out".into(),
        tensor_to_json(&mx_mamba, ID, "mixer_mamba_out").map_err(FutureCvWorldError::from)?,
    );
    out.insert(
        "mixer_gru_out".into(),
        tensor_to_json(&mx_gru, ID, "mixer_gru_out").map_err(FutureCvWorldError::from)?,
    );
    out.insert("mamba_vs_gru_diff".into(), json!(mamba_vs_gru_diff));
    Ok(Value::Object(out))
}

fn run_train(inputs: &Value, ctx: &RunContext) -> Result<Value, FutureCvWorldError> {
    ctx.check().map_err(FutureCvWorldError::from)?;
    let cfg = parse_cfg(inputs, "config")?;
    let q_dim = cfg.quality_dim()?;
    let values = parse_f64_vec(inputs, "values", ID).map_err(FutureCvWorldError::from)?;
    let seq_len = require_usize(inputs, "seq_len", ID).map_err(FutureCvWorldError::from)?;
    let label_len = require_usize(inputs, "label_len", ID).map_err(FutureCvWorldError::from)?;
    let train_end = require_usize(inputs, "train_end", ID).map_err(FutureCvWorldError::from)?;
    let train_idx = parse_usize_vec(inputs, "train_idx", ID).map_err(FutureCvWorldError::from)?;
    let val_idx = parse_usize_vec(inputs, "val_idx", ID).map_err(FutureCvWorldError::from)?;
    let test_idx = parse_usize_vec(inputs, "test_idx", ID).map_err(FutureCvWorldError::from)?;
    let batch_size = require_usize(inputs, "batch_size", ID).map_err(FutureCvWorldError::from)?;
    let epochs = require_usize(inputs, "epochs", ID).map_err(FutureCvWorldError::from)?;
    let lr = require_f64(inputs, "lr", ID).map_err(FutureCvWorldError::from)?;
    let adam_eps = require_f64(inputs, "adam_eps", ID).map_err(FutureCvWorldError::from)?;
    let optimizer_name = require_str(inputs, "optimizer", ID).map_err(FutureCvWorldError::from)?;
    if optimizer_name != "adam" {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "optimizer",
            ID,
            "当前训练运行器仅支持 adam 优化器",
        ));
    }
    if batch_size == 0 || epochs == 0 {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "budget",
            ID,
            "batch_size 与 epochs 须为正整数",
        ));
    }
    let train_loss_mode =
        require_str(inputs, "train_loss_mode", ID).map_err(FutureCvWorldError::from)?;
    if !matches!(train_loss_mode, "main_only" | "main_plus_quality") {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "train_loss_mode",
            ID,
            "不支持的训练损失模式",
        ));
    }
    let quality_target_mode =
        require_str(inputs, "quality_target_mode", ID).map_err(FutureCvWorldError::from)?;
    let init_seed = require_u64(inputs, "init_seed", ID).map_err(FutureCvWorldError::from)?;
    let init_spec = parse_init_spec(inputs, ID)?;
    let window_seed_offset =
        require_f64(inputs, "window_seed_offset", ID).map_err(FutureCvWorldError::from)?;
    let missing_key = require_str(inputs, "missing_key", ID).map_err(FutureCvWorldError::from)?;

    let (mean, scale, norm) =
        make_norm_series(&values, train_end, ID).map_err(FutureCvWorldError::from)?;
    let wins = build_fcv_windows(
        &norm,
        seq_len,
        cfg.pred_len,
        label_len,
        cfg.n_hist_features,
        cfg.n_future_cv_features,
        q_dim,
        cfg.c_out,
        window_seed_offset,
        ID,
    )?;
    let y_quals = make_quality_targets(&wins.y_mains, quality_target_mode, cfg.pred_len, ID)?;
    let win_count = wins.x_hists.len();
    check_indices(&train_idx, win_count, "train_idx", ID)?;
    check_indices(&val_idx, win_count, "val_idx", ID)?;
    check_indices(&test_idx, win_count, "test_idx", ID)?;

    let mut model = FutureCVMambaCrossAttnOnly::init(cfg.clone(), &init_spec, init_seed)?;
    let init_sha = model.weights_sha256()?;
    let bufs = model.f32_buffers()?;
    let mut params = snapshot_params(&model.named_parameters(), ID)?;
    let mut opt = FcvNamedAdam::with_eps(&params, lr, adam_eps, ID)?;

    let mut batch_losses = Vec::new();
    let mut batch_main_losses = Vec::new();
    let mut batch_qual_losses = Vec::new();

    let mut first_md: Option<Value> = None;
    let mut first_qp: Option<Value> = None;
    let mut input_grad: Option<Value> = None;
    let mut fcv_grad: Option<Value> = None;
    let mut fcv_grad_is_none = false;
    let mut first_grad_l2: Option<Map<String, Value>> = None;
    let mut first_updated_l2: Option<Map<String, Value>> = None;
    let mut key_w: Option<Map<String, Value>> = None;

    let mut best_rmse = f64::INFINITY;
    let mut best_epoch: usize = 0;
    let mut best_params: Option<NamedTensors> = None;

    let mut val_main_maes = Vec::with_capacity(epochs);
    let mut val_main_rmses = Vec::with_capacity(epochs);
    let mut val_qual_maes = Vec::with_capacity(epochs);
    let mut val_qual_rmses = Vec::with_capacity(epochs);
    let mut val_total_rmses = Vec::with_capacity(epochs);

    for epoch in 0..epochs {
        ctx.check().map_err(FutureCvWorldError::from)?;
        for chunk in train_idx.chunks(batch_size) {
            ctx.check().map_err(FutureCvWorldError::from)?;
            let bxh = slice_batch_3d(
                &wins.x_hists,
                chunk,
                seq_len,
                cfg.n_hist_features,
                "x_hist",
                ID,
            )?;
            let bq = slice_batch_2d(&wins.q_ctxs, chunk, q_dim, "q_ctx", ID)?;
            let bfcv = slice_batch_3d(
                &wins.f_cvs,
                chunk,
                cfg.pred_len,
                cfg.n_future_cv_features,
                "future_cv",
                ID,
            )?;
            let byb = slice_batch_3d(
                &wins.y_bases,
                chunk,
                cfg.pred_len,
                cfg.c_out,
                "y_baseline",
                ID,
            )?;
            let byh = slice_batch_3d(&wins.y_hists, chunk, label_len, cfg.c_out, "y_history", ID)?;
            let bym = slice_batch_3d(&wins.y_mains, chunk, cfg.pred_len, cfg.c_out, "y_main", ID)?;
            let byq = slice_batch_3d(&y_quals, chunk, cfg.pred_len, 1, "y_qual", ID)?;

            let vars = wrap_leaf_vars(&params, ID)?;
            model.rebind_vars(&vars)?;

            let is_first = first_md.is_none();
            let ((ym, yq), xh_var_opt, fcv_var_opt) = if is_first {
                let xh_v = Var::from_tensor(&bxh).map_err(|e| fcv_c_err(ID, "bxh_var", e))?;
                let fcv_v = Var::from_tensor(&bfcv).map_err(|e| fcv_c_err(ID, "bfcv_var", e))?;
                let o = require_joint(
                    model.forward(
                        xh_v.as_tensor(),
                        &bq,
                        fcv_v.as_tensor(),
                        Some(&byb),
                        Some(&byh),
                    )?,
                    "train_out",
                )?;
                (o, Some(xh_v), Some(fcv_v))
            } else {
                let o = require_joint(
                    model.forward(&bxh, &bq, &bfcv, Some(&byb), Some(&byh))?,
                    "train_out",
                )?;
                (o, None, None)
            };

            let lm = mse_loss(&ym, &bym, ID).map_err(FutureCvWorldError::from)?;
            let lq = mse_loss(&yq, &byq, ID).map_err(FutureCvWorldError::from)?;
            let loss = match train_loss_mode {
                "main_plus_quality" => lm.add(&lq).map_err(|e| fcv_c_err(ID, "loss_add", e))?,
                "main_only" => lm.clone(),
                _ => {
                    return Err(FutureCvWorldError::new(
                        FutureCvWorldErrorKind::InvalidConfig,
                        "train_loss_mode",
                        ID,
                        "不支持的训练损失模式",
                    ));
                }
            };
            let grads = loss.backward().map_err(|e| fcv_c_err(ID, "backward", e))?;

            let lm_v = lm.to_scalar::<f32>().map_err(|e| fcv_c_err(ID, "lm", e))? as f64;
            let lq_v = lq.to_scalar::<f32>().map_err(|e| fcv_c_err(ID, "lq", e))? as f64;
            let l_v = loss
                .to_scalar::<f32>()
                .map_err(|e| fcv_c_err(ID, "loss", e))? as f64;
            batch_main_losses.push(lm_v);
            batch_qual_losses.push(lq_v);
            batch_losses.push(l_v);

            if is_first {
                first_md = Some(
                    tensor_to_json(&ym, ID, "first_main_pred").map_err(FutureCvWorldError::from)?,
                );
                first_qp = Some(
                    tensor_to_json(&yq, ID, "first_quality_pred")
                        .map_err(FutureCvWorldError::from)?,
                );
                let xh_v = xh_var_opt.ok_or_else(|| {
                    FutureCvWorldError::new(
                        FutureCvWorldErrorKind::Core,
                        "input_gradient",
                        ID,
                        "首步缺少输入叶子变量",
                    )
                })?;
                let fcv_v = fcv_var_opt.ok_or_else(|| {
                    FutureCvWorldError::new(
                        FutureCvWorldErrorKind::Core,
                        "future_cv_input_gradient",
                        ID,
                        "首步缺少候选输入叶子变量",
                    )
                })?;
                let ig = grads.get(xh_v.as_tensor()).ok_or_else(|| {
                    FutureCvWorldError::new(
                        FutureCvWorldErrorKind::Tensor,
                        "input_gradient",
                        ID,
                        "首步 x_hist 输入梯度缺失",
                    )
                })?;
                input_grad = Some(
                    tensor_to_json(ig, ID, "input_gradient").map_err(FutureCvWorldError::from)?,
                );
                match grads.get(fcv_v.as_tensor()) {
                    None => {
                        fcv_grad_is_none = true;
                        let zeros = Tensor::zeros_like(&bfcv)
                            .map_err(|e| fcv_c_err(ID, "fcv_zero_grad", e))?;
                        fcv_grad = Some(
                            tensor_to_json(&zeros, ID, "future_cv_input_gradient")
                                .map_err(FutureCvWorldError::from)?,
                        );
                    }
                    Some(g) => {
                        fcv_grad_is_none = false;
                        fcv_grad = Some(
                            tensor_to_json(g, ID, "future_cv_input_gradient")
                                .map_err(FutureCvWorldError::from)?,
                        );
                    }
                }
                first_grad_l2 = Some(opt.grad_l2_map(&vars, &grads, ID)?);
                let next_params = opt.step_named(&vars, &grads, ID)?;
                first_updated_l2 = Some(opt.param_l2_map(&next_params, ID)?);
                let kw_names = key_weights_for_mixer(model.inner.options.sequence_mixer_type);
                key_w = Some(collect_key_weights(&next_params, &kw_names, ID)?);
                params = next_params;
            } else {
                params = opt.step_named(&vars, &grads, ID)?;
            }
        }

        ctx.check().map_err(FutureCvWorldError::from)?;
        model.rebind_vars(&params)?;
        let vxh = slice_batch_3d(
            &wins.x_hists,
            &val_idx,
            seq_len,
            cfg.n_hist_features,
            "vxh",
            ID,
        )?;
        let vq = slice_batch_2d(&wins.q_ctxs, &val_idx, q_dim, "vq", ID)?;
        let vfcv = slice_batch_3d(
            &wins.f_cvs,
            &val_idx,
            cfg.pred_len,
            cfg.n_future_cv_features,
            "vfcv",
            ID,
        )?;
        let vyb = slice_batch_3d(&wins.y_bases, &val_idx, cfg.pred_len, cfg.c_out, "vyb", ID)?;
        let vyh = slice_batch_3d(&wins.y_hists, &val_idx, label_len, cfg.c_out, "vyh", ID)?;
        let vym = slice_batch_3d(&wins.y_mains, &val_idx, cfg.pred_len, cfg.c_out, "vym", ID)?
            .affine(scale, mean)
            .map_err(|e| fcv_c_err(ID, "vym_scale", e))?;
        let vyq = slice_batch_3d(&y_quals, &val_idx, cfg.pred_len, 1, "vyq", ID)?
            .affine(scale, mean)
            .map_err(|e| fcv_c_err(ID, "vyq_scale", e))?;
        let (vmp_raw, vqp_raw) = require_joint(
            model.forward(&vxh, &vq, &vfcv, Some(&vyb), Some(&vyh))?,
            "val_out",
        )?;
        let vmp = vmp_raw
            .affine(scale, mean)
            .map_err(|e| fcv_c_err(ID, "vmp_scale", e))?;
        let vqp = vqp_raw
            .affine(scale, mean)
            .map_err(|e| fcv_c_err(ID, "vqp_scale", e))?;
        let (mm, mr) = mae_rmse_f64(&vmp, &vym, ID).map_err(FutureCvWorldError::from)?;
        let (qm, qr) = mae_rmse_f64(&vqp, &vyq, ID).map_err(FutureCvWorldError::from)?;
        let tot_r = mr + qr;
        val_main_maes.push(mm);
        val_main_rmses.push(mr);
        val_qual_maes.push(qm);
        val_qual_rmses.push(qr);
        val_total_rmses.push(tot_r);
        if tot_r < best_rmse {
            best_rmse = tot_r;
            best_epoch = epoch + 1;
            best_params = Some(snapshot_params(&params, ID)?);
        }
    }

    let best = best_params.ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Core,
            "best_state",
            ID,
            "训练未产生有效最佳检查点",
        )
    })?;
    model.rebind_vars(&best)?;

    let txh = slice_batch_3d(
        &wins.x_hists,
        &test_idx,
        seq_len,
        cfg.n_hist_features,
        "txh",
        ID,
    )?;
    let tq = slice_batch_2d(&wins.q_ctxs, &test_idx, q_dim, "tq", ID)?;
    let tfcv = slice_batch_3d(
        &wins.f_cvs,
        &test_idx,
        cfg.pred_len,
        cfg.n_future_cv_features,
        "tfcv",
        ID,
    )?;
    let tyb = slice_batch_3d(&wins.y_bases, &test_idx, cfg.pred_len, cfg.c_out, "tyb", ID)?;
    let tyh = slice_batch_3d(&wins.y_hists, &test_idx, label_len, cfg.c_out, "tyh", ID)?;
    let tym = slice_batch_3d(&wins.y_mains, &test_idx, cfg.pred_len, cfg.c_out, "tym", ID)?
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(ID, "tym_scale", e))?;
    let tyq = slice_batch_3d(&y_quals, &test_idx, cfg.pred_len, 1, "tyq", ID)?
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(ID, "tyq_scale", e))?;

    let (tmp_raw, tqp_raw) = require_joint(
        model.forward(&txh, &tq, &tfcv, Some(&tyb), Some(&tyh))?,
        "test_out",
    )?;
    let tmp = tmp_raw
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(ID, "tmp_scale", e))?;
    let tqp = tqp_raw
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(ID, "tqp_scale", e))?;
    let (tmm, tmr) = mae_rmse_f64(&tmp, &tym, ID).map_err(FutureCvWorldError::from)?;
    let (tqm, tqr) = mae_rmse_f64(&tqp, &tyq, ID).map_err(FutureCvWorldError::from)?;

    let reloaded =
        FutureCVMambaCrossAttnOnly::from_named_and_buffers(cfg.clone(), &best, Some(&bufs))?;
    let (rmp_raw, rqp_raw) = require_joint(
        reloaded.forward(&txh, &tq, &tfcv, Some(&tyb), Some(&tyh))?,
        "reloaded_out",
    )?;
    let rmp = rmp_raw
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(ID, "rmp_scale", e))?;
    let rqp = rqp_raw
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(ID, "rqp_scale", e))?;

    let uses_mamba = model.inner.uses_mamba();
    let train_compute_layer = if uses_mamba {
        "mamba_ssm_cpu_ref"
    } else {
        "native_pytorch_cpu"
    };

    let mut bad_state = best.clone();
    if bad_state.remove(missing_key).is_none() {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "missing_key",
            ID,
            "missing_key 不存在于模型参数字典",
        ));
    }
    let miss_err =
        match FutureCVMambaCrossAttnOnly::from_named_and_buffers(cfg, &bad_state, Some(&bufs)) {
            Ok(_) => "accepted",
            Err(e) if e.kind == FutureCvWorldErrorKind::IncompatibleCheckpoint => "missing_key",
            Err(_) => "error",
        };

    Ok(json!({
        "mean": mean,
        "scale": scale,
        "initial_weights_sha256": init_sha,
        "train_compute_layer": train_compute_layer,
        "train_mamba_ssm_used": uses_mamba,
        "batch_losses": batch_losses,
        "batch_main_losses": batch_main_losses,
        "batch_quality_losses": batch_qual_losses,
        "first_main_pred": first_md.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Core, "first_main_pred", ID, "缺少首步主预测"))?,
        "first_quality_pred": first_qp.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Core, "first_quality_pred", ID, "缺少首步质量预测"))?,
        "input_gradient": input_grad.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Core, "input_gradient", ID, "缺少首步输入梯度"))?,
        "future_cv_input_gradient": fcv_grad.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Core, "future_cv_input_gradient", ID, "缺少首步候选梯度"))?,
        "future_cv_grad_is_none": fcv_grad_is_none,
        "first_grad_l2": Value::Object(first_grad_l2.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Core, "first_grad_l2", ID, "缺少首步梯度范数"))?),
        "first_updated_l2": Value::Object(first_updated_l2.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Core, "first_updated_l2", ID, "缺少首步更新范数"))?),
        "key_updated_weights": Value::Object(key_w.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Core, "key_updated_weights", ID, "缺少关键更新权重"))?),
        "selected_epoch": best_epoch,
        "val_main_maes": val_main_maes,
        "val_main_rmses": val_main_rmses,
        "val_quality_maes": val_qual_maes,
        "val_quality_rmses": val_qual_rmses,
        "val_total_rmses": val_total_rmses,
        "test_main_pred": tensor_to_json(&tmp, ID, "test_main_pred").map_err(FutureCvWorldError::from)?,
        "test_quality_pred": tensor_to_json(&tqp, ID, "test_quality_pred").map_err(FutureCvWorldError::from)?,
        "test_main_mae": tmm,
        "test_main_rmse": tmr,
        "test_quality_mae": tqm,
        "test_quality_rmse": tqr,
        "reloaded_test_main_pred": tensor_to_json(&rmp, ID, "reloaded_test_main_pred").map_err(FutureCvWorldError::from)?,
        "reloaded_test_quality_pred": tensor_to_json(&rqp, ID, "reloaded_test_quality_pred").map_err(FutureCvWorldError::from)?,
        "missing_key_error": miss_err,
    }))
}

pub fn run_case(
    branch: &str,
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, FutureCvWorldError> {
    match branch {
        "contract" => run_contract(inputs, ctx),
        "mixer_and_ablation" => run_mixer_and_ablation(inputs, ctx),
        "train_401" | "train_402" | "train_403" => run_train(inputs, ctx),
        _ => Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "branch",
            ID,
            "不支持的 FutureCVMambaCrossAttnOnly 参考分支",
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use its_core::RunContext;
    use its_models::future_cv_world::{FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID, FutureCvWorldErrorKind};
    use serde_json::{Value, json};

    use super::run_case;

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
                r["id"] == FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID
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
    fn mamba_cross_attn_only_all_five_frozen_branches_match_reference_and_rules() {
        let reference: Value =
            serde_json::from_str(include_str!("../../../../evidence/references/26.json"))
                .expect("解析 evidence/references/26.json 失败");
        let rules: Value =
            serde_json::from_str(include_str!("../../../../evidence/rules/4.0.1-cpu-9.json"))
                .expect("解析 evidence/rules/4.0.1-cpu-9.json 失败");

        let exact_set: BTreeSet<&str> = rules["exact"]
            .as_array()
            .expect("exact 须为数组")
            .iter()
            .map(|v| v.as_str().expect("exact 元素须为字符串"))
            .collect();
        let bindings = rules["tickets"]["26"]["bindings"][FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID]
            .as_object()
            .expect("缺少 FutureCVMambaCrossAttnOnly bindings");
        let item = reference["items"][FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID]
            .as_object()
            .expect("26.json 缺少 FutureCVMambaCrossAttnOnly 条目");

        let expected_branches = [
            "contract",
            "mixer_and_ablation",
            "train_401",
            "train_402",
            "train_403",
        ];
        assert_eq!(item.len(), expected_branches.len(), "分支总数不符");

        let ctx = RunContext::new(256 << 20, None);
        for branch in expected_branches {
            let case = &item[branch];
            let actual = run_case(branch, &case["inputs"], &ctx)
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
    fn unknown_branch_process_context_buffers_respond_and_deadline() {
        use std::time::{Duration, Instant};

        use candle_core::{DType, Device, Tensor};
        use its_models::future_cv::FutureCvInputs;
        use its_models::future_cv_world::mamba_cross_attn::{
            FutureCVMambaCrossAttnOnly, FutureCVMambaCrossAttnOnlyConfig,
        };
        use its_models::future_cv_world::{FutureCvInitSpec, FutureCvWorldModel};

        let ctx = RunContext::new(64 << 20, None);
        let secret = "__secret_mamba_cross_branch__";
        let err = run_case(secret, &json!({}), &ctx).unwrap_err();
        assert_eq!(err.kind, FutureCvWorldErrorKind::InvalidInput);
        assert!(!err.reason.contains(secret));

        // 仅声明 n_process_context_features 的 process_pretrain 路径 + Respond + 缓冲往返
        let reference: Value =
            serde_json::from_str(include_str!("../../../../evidence/references/26.json"))
                .expect("解析 26.json 失败");
        let mut pre_raw = reference["items"][FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID]["contract"]
            ["inputs"]["config_pretrain"]
            .clone();
        let obj = pre_raw.as_object_mut().expect("config_pretrain 对象");
        let q_val = obj
            .remove("n_quality_features")
            .expect("n_quality_features");
        obj.insert("n_process_context_features".to_owned(), q_val);
        let pre_cfg = FutureCVMambaCrossAttnOnlyConfig::from_json_checked(&pre_raw)
            .expect("process_context 配置合法");
        let m_pre =
            FutureCVMambaCrossAttnOnly::init(pre_cfg.clone(), &FutureCvInitSpec::default(), 401)
                .expect("init ok");
        assert!(!m_pre.has_quality_head());
        let xh = Tensor::ones((1, 12, 5), DType::F32, &Device::Cpu).expect("xh");
        let qc = Tensor::ones((1, 3), DType::F32, &Device::Cpu).expect("qc");
        let fcv = Tensor::ones((1, 4, 2), DType::F32, &Device::Cpu).expect("fcv");
        let inp = FutureCvInputs::new(&xh, &qc, &fcv, None, None);
        let resp_out = m_pre
            .require_respond()
            .expect("respond")
            .respond_forward(&inp)
            .expect("respond forward");
        assert!(resp_out.y_quality().is_none());

        let bufs = m_pre.f32_buffers().expect("bufs");
        assert_eq!(
            bufs.keys().cloned().collect::<BTreeSet<_>>(),
            FutureCVMambaCrossAttnOnly::expected_buffer_keys()
        );
        let mut bad_bufs = bufs;
        bad_bufs.remove("inner.hist_dwt.hi_d");
        let b_err = FutureCVMambaCrossAttnOnly::from_named_and_buffers(
            pre_cfg,
            &m_pre.named_parameters(),
            Some(&bad_bufs),
        )
        .unwrap_err();
        assert_eq!(b_err.kind, FutureCvWorldErrorKind::IncompatibleCheckpoint);

        let expired = RunContext::new(64 << 20, Some(Instant::now()));
        std::thread::sleep(Duration::from_millis(2));
        let tr_in = &reference["items"][FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID]["train_401"]["inputs"];
        let dl_err = run_case("train_401", tr_in, &expired).unwrap_err();
        assert_eq!(dl_err.to_core_error().code, "deadline_exceeded");

        // 未知 train_loss_mode 返回 InvalidConfig，未知 missing_key 返回 InvalidInput
        let mut bad_loss_in = tr_in.clone();
        bad_loss_in["train_loss_mode"] = json!("bogus_loss_mode");
        assert_eq!(
            run_case("train_401", &bad_loss_in, &ctx).unwrap_err().kind,
            FutureCvWorldErrorKind::InvalidConfig
        );

        let mut bad_key_in = tr_in.clone();
        bad_key_in["missing_key"] = json!("nonexistent.parameter.key");
        assert_eq!(
            run_case("train_401", &bad_key_in, &ctx).unwrap_err().kind,
            FutureCvWorldErrorKind::InvalidInput
        );

        // strict_gru 配置下动态报告 native_pytorch_cpu / train_mamba_ssm_used=false
        let mut gru_train_in = tr_in.clone();
        gru_train_in["config"]["world_model_mixer_safe_mode"] = json!("strict_gru");
        gru_train_in["epochs"] = json!(1);
        gru_train_in["missing_key"] = json!("inner.hist_proj.weight");
        let gru_out = run_case("train_401", &gru_train_in, &ctx).unwrap();
        assert_eq!(gru_out["train_compute_layer"], json!("native_pytorch_cpu"));
        assert_eq!(gru_out["train_mamba_ssm_used"], json!(false));
    }
}
