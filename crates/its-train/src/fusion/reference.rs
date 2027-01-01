//! `4.0.1-cpu-5`（#27）融合模型参考分派实现。

use candle_core::{DType, Device, Tensor, Var};
use its_core::{Error, RunContext};
use its_models::fusion::{
    FusionError, FusionErrorKind, FusionModel, OAMNET_ID, OAMNet, OAMNetConfig, WAFINET_CTRL_ID,
    WAFINET_ID, WAFINET_V2_ID, WaFiNet, WaFiNetConfig, WaFiNetControlOnly,
    WaFiNetControlOnlyConfig, WaFiNetV2, WaFiNetV2Config, resolve_model_name,
};
use serde_json::{Value, json};

use super::{
    c_err, parse_f32_tensor, parse_init_spec, parse_special_f32_tensor, require_obj_field,
    require_u64, run_minute_trace, run_train_branch, tensor_all_finite, tensor_max_abs_f64,
    tensor_to_json,
};

fn oamnet_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, FusionError> {
    ctx.check().map_err(FusionError::from)?;
    let id = OAMNET_ID;
    let cfg_json = require_obj_field(inputs, "config", id)?;
    let cfg: OAMNetConfig = serde_json::from_value(cfg_json.clone()).map_err(|_| {
        FusionError::new(
            FusionErrorKind::InvalidConfig,
            "config",
            id,
            "OAMNet 配置字段类型无效或含未知字段",
        )
    })?;
    let seed = require_u64(inputs, "init_seed", id)?;
    let spec = parse_init_spec(inputs, id)?;
    let model = OAMNet::from_init_spec(cfg, seed, &spec)?;
    let init_sha = FusionModel::OAMNet(model.clone()).weights_sha256()?;

    let xc_t = parse_f32_tensor(require_obj_field(inputs, "x_control", id)?, "x_control", id)?;
    let qv_t = parse_f32_tensor(require_obj_field(inputs, "q_value", id)?, "q_value", id)?;
    let qm_t = parse_f32_tensor(require_obj_field(inputs, "q_mask", id)?, "q_mask", id)?;
    let qa_t = parse_f32_tensor(
        require_obj_field(inputs, "q_age_minutes", id)?,
        "q_age_minutes",
        id,
    )?;

    let xc_var = Var::from_tensor(&xc_t).map_err(|e| c_err(id, "xc_var", e))?;
    let qv_var = Var::from_tensor(&qv_t).map_err(|e| c_err(id, "qv_var", e))?;
    let aux = model.forward(xc_var.as_tensor(), qv_var.as_tensor(), &qm_t, &qa_t)?;
    let loss = aux
        .mean
        .sum_all()
        .and_then(|s| s.add(&aux.log_variance.sum_all()?.affine(0.1, 0.0)?))
        .map_err(|e| c_err(id, "contract_loss", e))?;
    let grads = loss.backward().map_err(|e| c_err(id, "backward", e))?;
    let ig_c = grads
        .get(xc_var.as_tensor())
        .ok_or_else(|| FusionError::new(FusionErrorKind::Tensor, "ig_c", id, "缺少控制输入梯度"))?;
    let ig_q = grads
        .get(qv_var.as_tensor())
        .ok_or_else(|| FusionError::new(FusionErrorKind::Tensor, "ig_q", id, "缺少质量输入梯度"))?;
    let bwd_ok = tensor_all_finite(ig_c, id, "ig_c")?
        && tensor_all_finite(ig_q, id, "ig_q")?
        && tensor_max_abs_f64(ig_c, id, "ig_c")? > 0.0
        && tensor_max_abs_f64(ig_q, id, "ig_q")? > 0.0;

    let tokens = model.encode_control_tokens(&xc_t)?;
    let qm_zero = qm_t.zeros_like().map_err(|e| c_err(id, "qm_zero", e))?;
    let aux_zero = model.forward(&xc_t, &qv_t, &qm_zero, &qa_t)?;
    let dz_zero = tensor_max_abs_f64(&aux_zero.delta_z, id, "dz_zero")?;

    let qm_ones =
        Tensor::ones(qm_t.dims(), DType::F32, &Device::Cpu).map_err(|e| c_err(id, "qm_ones", e))?;
    let qa_stale =
        Tensor::full(180.0_f32, qa_t.dims(), &Device::Cpu).map_err(|e| c_err(id, "qa_stale", e))?;
    let aux_stale = model.forward(&xc_t, &qv_t, &qm_ones, &qa_stale)?;
    let dz_stale = tensor_max_abs_f64(&aux_stale.delta_z, id, "dz_stale")?;

    let qm_part = parse_f32_tensor(
        require_obj_field(inputs, "qm_partial", id)?,
        "qm_partial",
        id,
    )?;
    let qa_part = parse_f32_tensor(
        require_obj_field(inputs, "qa_partial", id)?,
        "qa_partial",
        id,
    )?;
    let aux_part = model.forward(&xc_t, &qv_t, &qm_part, &qa_part)?;

    let qv_nan = parse_special_f32_tensor(
        require_obj_field(inputs, "qv_nan_encoded", id)?,
        "qv_nan_encoded",
        id,
    )?;
    let qm_nan = parse_special_f32_tensor(
        require_obj_field(inputs, "qm_nan_encoded", id)?,
        "qm_nan_encoded",
        id,
    )?;
    let qa_nan = parse_special_f32_tensor(
        require_obj_field(inputs, "qa_nan_encoded", id)?,
        "qa_nan_encoded",
        id,
    )?;
    let aux_nan = model.forward(&xc_t, &qv_nan, &qm_nan, &qa_nan)?;

    let bad_obj = require_obj_field(inputs, "invalid_configs", id)?
        .as_object()
        .ok_or_else(|| {
            FusionError::new(
                FusionErrorKind::InvalidInput,
                "invalid_configs",
                id,
                "期望对象",
            )
        })?;
    let mut bad_errs = serde_json::Map::new();
    for (k, v) in bad_obj {
        let err_name = match serde_json::from_value::<OAMNetConfig>(v.clone()) {
            Err(_) => "ValueError",
            Ok(bc) => match OAMNet::from_init_spec(bc, seed, &spec) {
                Ok(_) => "accepted",
                Err(e) => e.python_error_name(),
            },
        };
        bad_errs.insert(k.clone(), json!(err_name));
    }

    Ok(json!({
        "initial_weights_sha256": init_sha,
        "mean": tensor_to_json(&aux.mean, id, "mean")?,
        "log_variance": tensor_to_json(&aux.log_variance, id, "log_variance")?,
        "state_overlap_embedding": tensor_to_json(&aux.state_overlap_embedding, id, "overlap")?,
        "attention_weights": tensor_to_json(&aux.attention_weights, id, "attn")?,
        "reliability": tensor_to_json(&aux.reliability, id, "reliability")?,
        "z_control": tensor_to_json(&aux.z_control, id, "z_control")?,
        "delta_z": tensor_to_json(&aux.delta_z, id, "delta_z")?,
        "fused_representation": tensor_to_json(&aux.fused_representation, id, "fused")?,
        "control_tokens": tensor_to_json(&tokens, id, "control_tokens")?,
        "x_control_grad": tensor_to_json(ig_c, id, "x_control_grad")?,
        "q_value_grad": tensor_to_json(ig_q, id, "q_value_grad")?,
        "backward_reachable": bwd_ok,
        "delta_z_zero_mask_max_abs": dz_zero,
        "delta_z_stale_max_abs": dz_stale,
        "partial_attention": tensor_to_json(&aux_part.attention_weights, id, "partial_attention")?,
        "partial_reliability": tensor_to_json(&aux_part.reliability, id, "partial_reliability")?,
        "nan_clean_mean": tensor_to_json(&aux_nan.mean, id, "nan_clean_mean")?,
        "nan_clean_reliability": tensor_to_json(&aux_nan.reliability, id, "nan_clean_reliability")?,
        "invalid_config_errors": Value::Object(bad_errs),
    }))
}

fn oamnet_variants(inputs: &Value, ctx: &RunContext) -> Result<Value, FusionError> {
    ctx.check().map_err(FusionError::from)?;
    let id = OAMNET_ID;
    let base_cfg = require_obj_field(inputs, "config", id)?;
    let seed = require_u64(inputs, "init_seed", id)?;
    let spec = parse_init_spec(inputs, id)?;
    let xc = parse_f32_tensor(require_obj_field(inputs, "x_control", id)?, "x_control", id)?;
    let qv = parse_f32_tensor(require_obj_field(inputs, "q_value", id)?, "q_value", id)?;
    let qm = parse_f32_tensor(require_obj_field(inputs, "q_mask", id)?, "q_mask", id)?;
    let qa = parse_f32_tensor(
        require_obj_field(inputs, "q_age_minutes", id)?,
        "q_age_minutes",
        id,
    )?;
    let qm_zero = qm.zeros_like().map_err(|e| c_err(id, "qm_zero", e))?;
    let qm_ones =
        Tensor::ones(qm.dims(), DType::F32, &Device::Cpu).map_err(|e| c_err(id, "qm_ones", e))?;
    let qa_zero = qa.zeros_like().map_err(|e| c_err(id, "qa_zero", e))?;

    let mut fusion_means = serde_json::Map::new();
    let mut ctrl_only_diff = 0.0_f64;
    let mut no_rel_attn = Value::Null;
    for (idx, strat) in [
        "control_only",
        "concat",
        "additive_gate",
        "film",
        "cross_attention",
        "low_rank_bilinear",
    ]
    .iter()
    .enumerate()
    {
        let mut vc = base_cfg.clone();
        let obj = vc.as_object_mut().ok_or_else(|| {
            FusionError::new(
                FusionErrorKind::InvalidConfig,
                "config",
                id,
                "config 须为对象",
            )
        })?;
        obj.insert("fusion_strategy".into(), json!(strat));
        obj.insert("bilinear_rank".into(), json!(8));
        let vcfg: OAMNetConfig = serde_json::from_value(vc.clone()).map_err(|_| {
            FusionError::new(
                FusionErrorKind::InvalidConfig,
                "config",
                id,
                "OAMNet 变体配置无效",
            )
        })?;
        let vm = OAMNet::from_init_spec(vcfg, seed + 10 + idx as u64, &spec)?;
        let vo = vm.forward(&xc, &qv, &qm, &qa)?;
        fusion_means.insert((*strat).into(), tensor_to_json(&vo.mean, id, strat)?);
        if *strat == "control_only" {
            let qv_p = qv.affine(1.0, 50.0).map_err(|e| c_err(id, "qv_p", e))?;
            let vop = vm.forward(&xc, &qv_p, &qm_ones, &qa_zero)?;
            ctrl_only_diff = tensor_max_abs_f64(
                &vo.mean
                    .sub(&vop.mean)
                    .map_err(|e| c_err(id, "ctrl_diff", e))?,
                id,
                "ctrl_only_diff",
            )?;
        }
        if *strat == "cross_attention" {
            let mut nrc = vc;
            let nr_obj = nrc.as_object_mut().ok_or_else(|| {
                FusionError::new(
                    FusionErrorKind::InvalidConfig,
                    "config",
                    id,
                    "config 须为对象",
                )
            })?;
            nr_obj.insert("reliability_weighting".into(), json!(false));
            let nr_cfg: OAMNetConfig = serde_json::from_value(nrc).map_err(|_| {
                FusionError::new(
                    FusionErrorKind::InvalidConfig,
                    "config",
                    id,
                    "OAMNet 变体配置无效",
                )
            })?;
            let vm_nr = OAMNet::from_init_spec(nr_cfg, seed + 10 + idx as u64, &spec)?;
            no_rel_attn = tensor_to_json(
                &vm_nr.forward(&xc, &qv, &qm, &qa)?.attention_weights,
                id,
                "no_rel_attn",
            )?;
        }
    }

    let make_variant = |offset: u64, patch: &[(&str, Value)]| -> Result<OAMNet, FusionError> {
        let mut vc = base_cfg.clone();
        let obj = vc.as_object_mut().ok_or_else(|| {
            FusionError::new(
                FusionErrorKind::InvalidConfig,
                "config",
                id,
                "config 须为对象",
            )
        })?;
        for (k, v) in patch {
            obj.insert((*k).into(), v.clone());
        }
        let cfg: OAMNetConfig = serde_json::from_value(vc).map_err(|_| {
            FusionError::new(
                FusionErrorKind::InvalidConfig,
                "config",
                id,
                "OAMNet 变体配置无效",
            )
        })?;
        OAMNet::from_init_spec(cfg, seed + offset, &spec)
    };

    let qv_p20 = qv.affine(1.0, 20.0).map_err(|e| c_err(id, "qv_p20", e))?;
    let ml = make_variant(31, &[("quality_residual_shortcut", json!("linear"))])?;
    let sl_m = ml.forward(&xc, &qv, &qm, &qa)?.mean;
    let sl_fb = tensor_max_abs_f64(
        &ml.forward(&xc, &qv, &qm_zero, &qa)?
            .mean
            .sub(&ml.forward(&xc, &qv_p20, &qm_zero, &qa)?.mean)
            .map_err(|e| c_err(id, "sl_fb", e))?,
        id,
        "sl_fb",
    )?;
    let mm = make_variant(32, &[("quality_residual_shortcut", json!("mlp"))])?;
    let sm_m = mm.forward(&xc, &qv, &qm, &qa)?.mean;
    let sm_fb = tensor_max_abs_f64(
        &mm.forward(&xc, &qv, &qm_zero, &qa)?
            .mean
            .sub(&mm.forward(&xc, &qv_p20, &qm_zero, &qa)?.mean)
            .map_err(|e| c_err(id, "sm_fb", e))?,
        id,
        "sm_fb",
    )?;

    let mh = make_variant(
        33,
        &[
            ("prediction_head_strategy", json!("hybrid")),
            ("target_history_quality_index", json!(2)),
        ],
    )?;
    let ho = mh.forward(&xc, &qv, &qm, &qa)?;
    let qm_no_hist = Tensor::from_vec(vec![1.0_f32, 1.0, 0.0, 1.0, 1.0, 0.0], (2, 3), &Device::Cpu)
        .map_err(|e| c_err(id, "qm_no_hist", e))?;
    let ho_no_hist = mh.forward(&xc, &qv, &qm_no_hist, &qa)?;
    let h_miss_abs = tensor_max_abs_f64(
        ho_no_hist.history_gate.as_ref().ok_or_else(|| {
            FusionError::new(
                FusionErrorKind::Core,
                "history_gate",
                id,
                "缺少 history_gate",
            )
        })?,
        id,
        "h_miss_abs",
    )?;

    let mtcn = make_variant(
        34,
        &[
            ("temporal_mixer", json!("tcn")),
            ("temporal_hidden_dim", json!(16)),
        ],
    )?;
    let xt_var = Var::from_tensor(&xc).map_err(|e| c_err(id, "xt_var", e))?;
    let yt = mtcn.forward(xt_var.as_tensor(), &qv, &qm, &qa)?.mean;
    let g_tcn = yt
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| c_err(id, "tcn_bwd", e))?;
    let tcn_ok = match g_tcn.get(xt_var.as_tensor()) {
        Some(g) => tensor_all_finite(g, id, "g_tcn")? && tensor_max_abs_f64(g, id, "g_tcn")? > 0.0,
        None => false,
    };

    let mdlt = make_variant(
        35,
        &[
            ("temporal_mixer", json!("delta")),
            ("temporal_hidden_dim", json!(16)),
            ("temporal_heads", json!(4)),
        ],
    )?;
    let xd_var = Var::from_tensor(&xc).map_err(|e| c_err(id, "xd_var", e))?;
    let yd = mdlt.forward(xd_var.as_tensor(), &qv, &qm, &qa)?.mean;
    let g_dlt = yd
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| c_err(id, "dlt_bwd", e))?;
    let dlt_ok = match g_dlt.get(xd_var.as_tensor()) {
        Some(g) => tensor_all_finite(g, id, "g_dlt")? && tensor_max_abs_f64(g, id, "g_dlt")? > 0.0,
        None => false,
    };

    let mwls = make_variant(36, &[("window_level_shape", json!(true))])?;
    let wls_a = mwls.forward(&xc, &qv, &qm, &qa)?.mean;
    let xc_p5 = xc.affine(1.0, 5.0).map_err(|e| c_err(id, "xc_p5", e))?;
    let wls_b = mwls.forward(&xc_p5, &qv, &qm, &qa)?.mean;
    let wls_shift = tensor_max_abs_f64(
        &wls_a.sub(&wls_b).map_err(|e| c_err(id, "wls_diff", e))?,
        id,
        "wls_shift",
    )?;

    let mdz = make_variant(37, &[("state_overlap_projection_source", json!("delta_z"))])?;
    let dz_emb = mdz.forward(&xc, &qv, &qm, &qa)?.state_overlap_embedding;

    let me2 = make_variant(38, &[("encoder_layers", json!(2))])?;
    let e2_mean = me2.forward(&xc, &qv, &qm, &qa)?.mean;

    Ok(json!({
        "fusion_means": Value::Object(fusion_means),
        "control_only_q_perturb_max_diff": ctrl_only_diff,
        "no_rel_weighting_attention": no_rel_attn,
        "shortcut_linear_mean": tensor_to_json(&sl_m, id, "shortcut_linear_mean")?,
        "shortcut_linear_fallback_diff": sl_fb,
        "shortcut_mlp_mean": tensor_to_json(&sm_m, id, "shortcut_mlp_mean")?,
        "shortcut_mlp_fallback_diff": sm_fb,
        "hybrid_mean": tensor_to_json(&ho.mean, id, "hybrid_mean")?,
        "hybrid_direct_mean": tensor_to_json(
            ho.direct_mean.as_ref().ok_or_else(|| FusionError::new(FusionErrorKind::Core, "direct_mean", id, "缺少 direct_mean"))?,
            id,
            "hybrid_direct_mean",
        )?,
        "hybrid_history_gate": tensor_to_json(
            ho.history_gate.as_ref().ok_or_else(|| FusionError::new(FusionErrorKind::Core, "history_gate", id, "缺少 history_gate"))?,
            id,
            "hybrid_history_gate",
        )?,
        "hybrid_missing_history_gate_max_abs": h_miss_abs,
        "mixer_tcn_mean": tensor_to_json(&yt, id, "mixer_tcn_mean")?,
        "mixer_tcn_grad_reachable": tcn_ok,
        "mixer_delta_mean": tensor_to_json(&yd, id, "mixer_delta_mean")?,
        "mixer_delta_grad_reachable": dlt_ok,
        "window_level_shape_mean": tensor_to_json(&wls_a, id, "window_level_shape_mean")?,
        "window_level_shape_shift_diff": wls_shift,
        "delta_z_overlap_embedding": tensor_to_json(&dz_emb, id, "delta_z_overlap_embedding")?,
        "encoder_2l_mean": tensor_to_json(&e2_mean, id, "encoder_2l_mean")?,
    }))
}

fn wafinet_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, FusionError> {
    ctx.check().map_err(FusionError::from)?;
    let id = WAFINET_ID;
    let cfg: WaFiNetConfig =
        serde_json::from_value(require_obj_field(inputs, "config", id)?.clone()).map_err(|_| {
            FusionError::new(
                FusionErrorKind::InvalidConfig,
                "config",
                id,
                "WaFiNet 配置字段类型无效或含未知字段",
            )
        })?;
    let mut cfg_z: WaFiNetConfig = serde_json::from_value(
        require_obj_field(inputs, "config_db2_zero", id)?.clone(),
    )
    .map_err(|_| {
        FusionError::new(
            FusionErrorKind::InvalidConfig,
            "config_db2_zero",
            id,
            "WaFiNet db2_zero 配置无效",
        )
    })?;
    cfg_z.wavelet_mode = "zero".into();
    let cfg_ms: WaFiNetConfig =
        serde_json::from_value(require_obj_field(inputs, "config_multi_step", id)?.clone())
            .map_err(|_| {
                FusionError::new(
                    FusionErrorKind::InvalidConfig,
                    "config_multi_step",
                    id,
                    "WaFiNet multi_step 配置无效",
                )
            })?;
    let seed = require_u64(inputs, "init_seed", id)?;
    let seed_z = require_u64(inputs, "init_seed_db2_zero", id)?;
    let seed_ms = require_u64(inputs, "init_seed_multi_step", id)?;
    let spec = parse_init_spec(inputs, id)?;

    let xt_e = parse_f32_tensor(
        require_obj_field(inputs, "x_time_even", id)?,
        "x_time_even",
        id,
    )?;
    let xt_o = parse_f32_tensor(
        require_obj_field(inputs, "x_time_odd", id)?,
        "x_time_odd",
        id,
    )?;
    let qv = parse_f32_tensor(require_obj_field(inputs, "x_quality", id)?, "x_quality", id)?;

    let mut m = WaFiNet::from_init_spec(cfg, seed, &spec)?;
    let init_sha = FusionModel::WaFiNet(m.clone()).weights_sha256()?;
    let xt_var = Var::from_tensor(&xt_e).map_err(|e| c_err(id, "xt_var", e))?;
    let qv_var = Var::from_tensor(&qv).map_err(|e| c_err(id, "qv_var", e))?;
    let (y_even, t_attn, c_attn) =
        m.forward_with_attn(xt_var.as_tensor(), qv_var.as_tensor(), false)?;
    let grads = y_even
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| c_err(id, "bwd", e))?;
    let ig_t = grads
        .get(xt_var.as_tensor())
        .ok_or_else(|| FusionError::new(FusionErrorKind::Tensor, "ig_t", id, "缺少时间输入梯度"))?;
    let ig_q = grads
        .get(qv_var.as_tensor())
        .ok_or_else(|| FusionError::new(FusionErrorKind::Tensor, "ig_q", id, "缺少质量输入梯度"))?;
    let bwd_ok = tensor_all_finite(ig_t, id, "ig_t")?
        && tensor_all_finite(ig_q, id, "ig_q")?
        && tensor_max_abs_f64(ig_t, id, "ig_t")? > 0.0
        && tensor_max_abs_f64(ig_q, id, "ig_q")? > 0.0;
    let (gamma, beta) = m.modulation_params(&qv)?;
    let y_odd = m.forward(&xt_o, &qv, false)?;

    let mut mz = WaFiNet::from_init_spec(cfg_z, seed_z, &spec)?;
    let y_z = mz.forward(&xt_e, &qv, false)?;
    let mut mms = WaFiNet::from_init_spec(cfg_ms, seed_ms, &spec)?;
    let y_ms = mms.forward(&xt_e, &qv, false)?;

    Ok(json!({
        "initial_weights_sha256": init_sha,
        "output_even": tensor_to_json(&y_even, id, "output_even")?,
        "output_odd": tensor_to_json(&y_odd, id, "output_odd")?,
        "output_db2_zero": tensor_to_json(&y_z, id, "output_db2_zero")?,
        "output_multi_step": tensor_to_json(&y_ms, id, "output_multi_step")?,
        "film_gamma": tensor_to_json(&gamma, id, "film_gamma")?,
        "film_beta": tensor_to_json(&beta, id, "film_beta")?,
        "temporal_attention": tensor_to_json(&t_attn, id, "temporal_attention")?,
        "channel_attention": tensor_to_json(&c_attn, id, "channel_attention")?,
        "x_time_grad": tensor_to_json(ig_t, id, "x_time_grad")?,
        "x_quality_grad": tensor_to_json(ig_q, id, "x_quality_grad")?,
        "backward_reachable": bwd_ok,
    }))
}

fn wafinet_ctrl_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, FusionError> {
    ctx.check().map_err(FusionError::from)?;
    let id = WAFINET_CTRL_ID;
    let cfg: WaFiNetControlOnlyConfig =
        serde_json::from_value(require_obj_field(inputs, "config", id)?.clone()).map_err(|_| {
            FusionError::new(
                FusionErrorKind::InvalidConfig,
                "config",
                id,
                "WaFiNetControlOnly 配置字段类型无效或含未知字段",
            )
        })?;
    let seed = require_u64(inputs, "init_seed", id)?;
    let spec = parse_init_spec(inputs, id)?;

    let xt_e = parse_f32_tensor(
        require_obj_field(inputs, "x_time_even", id)?,
        "x_time_even",
        id,
    )?;
    let xt_o = parse_f32_tensor(
        require_obj_field(inputs, "x_time_odd", id)?,
        "x_time_odd",
        id,
    )?;
    let xt_s = parse_f32_tensor(
        require_obj_field(inputs, "x_time_shifted", id)?,
        "x_time_shifted",
        id,
    )?;
    let qv = parse_f32_tensor(require_obj_field(inputs, "x_quality", id)?, "x_quality", id)?;
    let qv_p = parse_f32_tensor(
        require_obj_field(inputs, "x_quality_perturbed", id)?,
        "x_quality_perturbed",
        id,
    )?;

    let mut m = WaFiNetControlOnly::from_init_spec(cfg, seed, &spec)?;
    let init_sha = FusionModel::WaFiNetControlOnly(m.clone()).weights_sha256()?;
    let xt_var = Var::from_tensor(&xt_e).map_err(|e| c_err(id, "xt_var", e))?;
    let y_omit = m.forward(xt_var.as_tensor(), None, false)?;
    let grads = y_omit
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| c_err(id, "bwd", e))?;
    let ig_t = grads
        .get(xt_var.as_tensor())
        .ok_or_else(|| FusionError::new(FusionErrorKind::Tensor, "ig_t", id, "缺少时间输入梯度"))?;
    let bwd_ok =
        tensor_all_finite(ig_t, id, "ig_t")? && tensor_max_abs_f64(ig_t, id, "ig_t")? > 0.0;

    let y_orig = m.forward(&xt_e, Some(&qv), false)?;
    let y_pert = m.forward(&xt_e, Some(&qv_p), false)?;
    let y_odd = m.forward(&xt_o, None, false)?;
    let y_shift = m.forward(&xt_s, None, false)?;

    let d_omit = tensor_max_abs_f64(
        &y_omit.sub(&y_orig).map_err(|e| c_err(id, "d_omit", e))?,
        id,
        "d_omit",
    )?;
    let d_pert = tensor_max_abs_f64(
        &y_pert.sub(&y_orig).map_err(|e| c_err(id, "d_pert", e))?,
        id,
        "d_pert",
    )?;
    let sens = tensor_max_abs_f64(
        &y_shift.sub(&y_orig).map_err(|e| c_err(id, "sens", e))?,
        id,
        "sens",
    )?;

    Ok(json!({
        "initial_weights_sha256": init_sha,
        "output_omitted": tensor_to_json(&y_omit, id, "output_omitted")?,
        "output_orig": tensor_to_json(&y_orig, id, "output_orig")?,
        "output_perturbed": tensor_to_json(&y_pert, id, "output_perturbed")?,
        "omitted_vs_orig_max_diff": d_omit,
        "perturbed_vs_orig_max_diff": d_pert,
        "output_odd": tensor_to_json(&y_odd, id, "output_odd")?,
        "output_shifted_time": tensor_to_json(&y_shift, id, "output_shifted_time")?,
        "control_sensitivity": sens,
        "x_time_grad": tensor_to_json(ig_t, id, "x_time_grad")?,
        "backward_reachable": bwd_ok,
    }))
}

fn wafinet_v2_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, FusionError> {
    ctx.check().map_err(FusionError::from)?;
    let id = WAFINET_V2_ID;
    let base_cfg = require_obj_field(inputs, "config", id)?;
    let cfg: WaFiNetV2Config = serde_json::from_value(base_cfg.clone()).map_err(|_| {
        FusionError::new(
            FusionErrorKind::InvalidConfig,
            "config",
            id,
            "WaFiNetV2 配置字段类型无效或含未知字段",
        )
    })?;
    let seed = require_u64(inputs, "init_seed", id)?;
    let seed_layer = require_u64(inputs, "init_seed_layer", id)?;
    let seed_batch = require_u64(inputs, "init_seed_batch", id)?;
    let seed_no_anc = require_u64(inputs, "init_seed_no_anchor", id)?;
    let seed_no_rev = require_u64(inputs, "init_seed_no_revin", id)?;
    let seed_fb = require_u64(inputs, "init_seed_fallback", id)?;
    let spec = parse_init_spec(inputs, id)?;

    let xt_e = parse_f32_tensor(
        require_obj_field(inputs, "x_time_even", id)?,
        "x_time_even",
        id,
    )?;
    let xt_o = parse_f32_tensor(
        require_obj_field(inputs, "x_time_odd", id)?,
        "x_time_odd",
        id,
    )?;
    let xt_c = parse_f32_tensor(
        require_obj_field(inputs, "x_time_const", id)?,
        "x_time_const",
        id,
    )?;
    let qv = parse_f32_tensor(require_obj_field(inputs, "x_quality", id)?, "x_quality", id)?;

    let mut m = WaFiNetV2::from_init_spec(cfg, seed, &spec)?;
    let init_sha = FusionModel::WaFiNetV2(m.clone()).weights_sha256()?;
    let xt_var = Var::from_tensor(&xt_e).map_err(|e| c_err(id, "xt_var", e))?;
    let qv_var = Var::from_tensor(&qv).map_err(|e| c_err(id, "qv_var", e))?;
    let (y_def, t_attn, c_attn) =
        m.forward_with_attn(xt_var.as_tensor(), qv_var.as_tensor(), false)?;
    let grads = y_def
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| c_err(id, "bwd", e))?;
    let ig_t = grads
        .get(xt_var.as_tensor())
        .ok_or_else(|| FusionError::new(FusionErrorKind::Tensor, "ig_t", id, "缺少时间输入梯度"))?;
    let ig_q = grads
        .get(qv_var.as_tensor())
        .ok_or_else(|| FusionError::new(FusionErrorKind::Tensor, "ig_q", id, "缺少质量输入梯度"))?;
    let bwd_ok = tensor_all_finite(ig_t, id, "ig_t")?
        && tensor_all_finite(ig_q, id, "ig_q")?
        && tensor_max_abs_f64(ig_t, id, "ig_t")? > 0.0
        && tensor_max_abs_f64(ig_q, id, "ig_q")? > 0.0;

    let y_odd = m.forward(&xt_o, &qv, false)?;
    let y_const = m.forward(&xt_c, &qv, false)?;
    let const_ok = tensor_all_finite(&y_const, id, "const_channel_output")?;

    let make_v2 = |s: u64, patch: &[(&str, Value)]| -> Result<WaFiNetV2, FusionError> {
        let mut vc = base_cfg.clone();
        let obj = vc.as_object_mut().ok_or_else(|| {
            FusionError::new(
                FusionErrorKind::InvalidConfig,
                "config",
                id,
                "config 须为对象",
            )
        })?;
        for (k, v) in patch {
            obj.insert((*k).into(), v.clone());
        }
        let cfg_v: WaFiNetV2Config = serde_json::from_value(vc).map_err(|_| {
            FusionError::new(
                FusionErrorKind::InvalidConfig,
                "config",
                id,
                "WaFiNetV2 变体配置无效",
            )
        })?;
        WaFiNetV2::from_init_spec(cfg_v, s, &spec)
    };

    let y_layer =
        make_v2(seed_layer, &[("norm_type", json!("layer"))])?.forward(&xt_e, &qv, false)?;
    let y_batch =
        make_v2(seed_batch, &[("norm_type", json!("batch"))])?.forward(&xt_e, &qv, false)?;
    let y_no_anc = make_v2(seed_no_anc, &[("use_quality_anchor", json!(false))])?
        .forward(&xt_e, &qv, false)?;
    let y_no_rev =
        make_v2(seed_no_rev, &[("use_window_revin", json!(false))])?.forward(&xt_e, &qv, false)?;

    let mut m_fb = make_v2(
        seed_fb,
        &[
            ("norm_type", json!("batch")),
            ("use_quality_anchor", json!(false)),
            ("use_window_revin", json!(false)),
        ],
    )?;
    let y_fb = m_fb.forward(&xt_e, &qv, false)?;
    let mut cfg_v1_json = base_cfg.clone();
    if let Some(obj) = cfg_v1_json.as_object_mut() {
        obj.remove("norm_type");
        obj.remove("use_quality_anchor");
        obj.remove("use_window_revin");
    }
    let cfg_v1: WaFiNetConfig = serde_json::from_value(cfg_v1_json).map_err(|_| {
        FusionError::new(
            FusionErrorKind::InvalidConfig,
            "config_v1",
            id,
            "WaFiNet 回退配置无效",
        )
    })?;
    let mut m_v1 = WaFiNet::from_state(
        cfg_v1,
        &m_fb.named_parameters(),
        &m_fb.f32_buffers(),
        &m_fb.i64_buffers(),
    )?;
    let y_v1 = m_v1.forward(&xt_e, &qv, false)?;
    let eq_diff = tensor_max_abs_f64(
        &y_fb.sub(&y_v1).map_err(|e| c_err(id, "eq_diff", e))?,
        id,
        "eq_diff",
    )?;

    let bad_norm_err = match make_v2(seed, &[("norm_type", json!("unknown"))]) {
        Ok(_) => "accepted",
        Err(e) => e.python_error_name(),
    };

    Ok(json!({
        "initial_weights_sha256": init_sha,
        "output_default": tensor_to_json(&y_def, id, "output_default")?,
        "output_odd": tensor_to_json(&y_odd, id, "output_odd")?,
        "output_layer": tensor_to_json(&y_layer, id, "output_layer")?,
        "output_batch": tensor_to_json(&y_batch, id, "output_batch")?,
        "output_no_anchor": tensor_to_json(&y_no_anc, id, "output_no_anchor")?,
        "output_no_revin": tensor_to_json(&y_no_rev, id, "output_no_revin")?,
        "output_fallback": tensor_to_json(&y_fb, id, "output_fallback")?,
        "equiv_wafinet_max_diff": eq_diff,
        "const_channel_all_finite": const_ok,
        "const_channel_output": tensor_to_json(&y_const, id, "const_channel_output")?,
        "invalid_norm_type_error": bad_norm_err,
        "temporal_attention": tensor_to_json(&t_attn, id, "temporal_attention")?,
        "channel_attention": tensor_to_json(&c_attn, id, "channel_attention")?,
        "x_time_grad": tensor_to_json(ig_t, id, "x_time_grad")?,
        "x_quality_grad": tensor_to_json(ig_q, id, "x_quality_grad")?,
        "backward_reachable": bwd_ok,
    }))
}

pub fn run_reference_json(request: &str, ctx: &RunContext) -> Result<Value, Error> {
    ctx.check()?;
    let _req_permit = ctx.reserve(request.len())?;
    let req: Value = serde_json::from_str(request)
        .map_err(|_| Error::new("invalid_inputs", "request", "fusion", "请求 JSON 格式无效"))?;
    let raw_id = req
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::new("invalid_inputs", "id", "fusion", "缺少模型 id"))?;
    let branch = req
        .get("branch")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::new("invalid_inputs", "branch", "fusion", "缺少分支名 branch"))?;
    let inputs = req
        .get("inputs")
        .ok_or_else(|| Error::new("invalid_inputs", "inputs", "fusion", "缺少 inputs"))?;
    let id = resolve_model_name(raw_id).map_err(|e| e.to_core_error())?;

    let result = if branch.starts_with("train_") {
        run_train_branch(id, inputs, ctx)
    } else if branch == "minute_trace" {
        run_minute_trace(id, inputs, ctx)
    } else {
        match (id, branch) {
            (OAMNET_ID, "contract") => oamnet_contract(inputs, ctx),
            (OAMNET_ID, "variants") => oamnet_variants(inputs, ctx),
            (WAFINET_ID, "contract") => wafinet_contract(inputs, ctx),
            (WAFINET_CTRL_ID, "contract") => wafinet_ctrl_contract(inputs, ctx),
            (WAFINET_V2_ID, "contract") => wafinet_v2_contract(inputs, ctx),
            _ => Err(FusionError::new(
                FusionErrorKind::InvalidInput,
                "branch",
                id,
                format!("不支持的分支：{id}/{branch}"),
            )),
        }
    };
    result.map_err(|e| e.to_core_error())
}
