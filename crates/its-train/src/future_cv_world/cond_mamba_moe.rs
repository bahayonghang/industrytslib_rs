//! `FutureCVCondMambaMoEWorld`（#26，4.0.1-cpu-9，方案 A）参考分支运行器与原生 Adam 训练器。

use std::collections::BTreeMap;

use candle_core::{DType, Device, Tensor, Var};
use its_core::RunContext;
use its_models::future_cv::{FutureCvErrorKind, FutureCvInputs, FutureCvOutput, Respond};
use its_models::future_cv_world::cond_mamba_moe::{
    FutureCVCondMambaMoEWorld, FutureCVCondMambaMoEWorldConfig, FutureSequenceMixerType,
};
use its_models::future_cv_world::shared::SequenceMixerType;
use its_models::future_cv_world::{
    FUTURE_CV_COND_MAMBA_MOE_WORLD_ID, FutureCvInitSpec, FutureCvWorldError,
    FutureCvWorldErrorKind, FutureCvWorldModel, NamedTensors, PINNED_MAMBA_SSM_REV, wrap_leaf_vars,
};
use its_models::graph_lf_world::lfcond_shared::NLLHead;
use serde_json::{Map, Value, json};

use crate::future_cv_world::{
    FcvNamedAdam, build_fcv_windows, check_indices, check_lightweight_moe, check_mamba_scan_chunk,
    collect_key_weights, fcv_c_err, make_quality_targets, max_abs_diff, parse_init_spec,
    slice_batch_2d, slice_batch_3d, snapshot_params, tensor_max_abs,
};
use crate::mamba::{
    mae_rmse_f64, make_norm_series, mse_loss, parse_f32_tensor, parse_f64_vec, parse_usize_vec,
    require_f64, require_obj_field, require_str, require_u64, require_usize, tensor_all_finite,
    tensor_to_json,
};

const ID: &str = FUTURE_CV_COND_MAMBA_MOE_WORLD_ID;

const KEY_WEIGHT_NAMES: [&str; 4] = [
    "history_proj.weight",
    "blocks.0.mixer.mamba.in_proj.weight",
    "output_head.3.weight",
    "quality_head.3.weight",
];

fn tensor_abs_sum_f64(t: &Tensor, field: &str) -> Result<f64, FutureCvWorldError> {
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
) -> Result<FutureCVCondMambaMoEWorldConfig, FutureCvWorldError> {
    let raw = require_obj_field(inputs, key, ID).map_err(FutureCvWorldError::from)?;
    FutureCVCondMambaMoEWorldConfig::from_json_checked(raw)
}

fn parse_tensor(inputs: &Value, key: &str) -> Result<Tensor, FutureCvWorldError> {
    let raw = require_obj_field(inputs, key, ID).map_err(FutureCvWorldError::from)?;
    parse_f32_tensor(raw, key, ID).map_err(FutureCvWorldError::from)
}

fn expect_invalid_config_tag(
    cfg: FutureCVCondMambaMoEWorldConfig,
    spec: &FutureCvInitSpec,
    seed: u64,
    expected_tag: &'static str,
) -> Result<&'static str, FutureCvWorldError> {
    match FutureCVCondMambaMoEWorld::init_neutral(cfg, spec, seed) {
        Err(e) if e.kind == FutureCvWorldErrorKind::InvalidConfig && e.reason == expected_tag => {
            Ok(expected_tag)
        }
        Ok(_) => Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            expected_tag,
            ID,
            "非法配置未被拦截",
        )),
        Err(e) => Err(e),
    }
}

fn run_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, FutureCvWorldError> {
    ctx.check().map_err(FutureCvWorldError::from)?;
    let base_cfg = parse_cfg(inputs, "config")?;
    let cfg_gru = parse_cfg(inputs, "config_gru")?;
    let cfg_ffn = parse_cfg(inputs, "config_ffn")?;
    let cfg_fgru = parse_cfg(inputs, "config_future_gru")?;
    let cfg_res = parse_cfg(inputs, "config_residual")?;
    let cfg_dir = parse_cfg(inputs, "config_direct")?;
    let cfg_thist = parse_cfg(inputs, "config_target_hist")?;
    let cfg_pre = parse_cfg(inputs, "config_pretrain")?;

    let spec = parse_init_spec(inputs, ID)?;
    let seed = require_u64(inputs, "init_seed", ID).map_err(FutureCvWorldError::from)?;
    let nll_thresh =
        require_f64(inputs, "nll_exceed_threshold", ID).map_err(FutureCvWorldError::from)?;

    let xh = parse_tensor(inputs, "x_hist")?;
    let qc = parse_tensor(inputs, "quality_ctx")?;
    let fcv = parse_tensor(inputs, "future_cv")?;
    let fcv_pt = parse_tensor(inputs, "future_cv_perturbed")?;
    let yb = parse_tensor(inputs, "y_baseline")?;
    let yh = parse_tensor(inputs, "y_history")?;
    let yh_pt = parse_tensor(inputs, "y_history_perturbed")?;
    let c_xh = parse_tensor(inputs, "const_x_hist")?;
    let c_qc = parse_tensor(inputs, "const_quality_ctx")?;
    let c_fcv = parse_tensor(inputs, "const_future_cv")?;
    let c_yb = parse_tensor(inputs, "const_y_baseline")?;

    // 主分支（方案 A Mamba）与扰动/隐藏未来/常量输入核验
    let m_mamba = FutureCVCondMambaMoEWorld::init(base_cfg.clone(), &spec, seed)?;
    let out = m_mamba.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?;
    let out_h = m_mamba.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh_pt))?;
    let out_pt = m_mamba.forward(&xh, &qc, &fcv_pt, Some(&yb), Some(&yh))?;
    let out_c = m_mamba.forward(&c_xh, &c_qc, &c_fcv, Some(&c_yb), None)?;

    let hidden_inv = max_abs_diff(&out.y_main, &out_h.y_main, ID, "hidden_main")? == 0.0
        && max_abs_diff(&out.y_quality, &out_h.y_quality, ID, "hidden_quality")? == 0.0;
    let pert_diff = max_abs_diff(&out.y_main, &out_pt.y_main, ID, "future_cv_pert_max_diff")?;
    let cv_sens = pert_diff > 1e-4;
    if !cv_sens {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::Tensor,
            "future_cv_pert_max_diff",
            ID,
            "候选 future_cv 扰动响应差值过小",
        ));
    }

    let const_all_finite = tensor_all_finite(&out_c.y_main, ID, "const_y_main")
        .map_err(FutureCvWorldError::from)?
        && tensor_all_finite(&out_c.y_quality, ID, "const_y_quality")
            .map_err(FutureCvWorldError::from)?;

    let ood_init_dist = out.ood_distance.as_ref().ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Tensor,
            "ood_distance",
            ID,
            "启用 OODHead 时缺少 ood_distance 输出",
        )
    })?;
    let ood_below_zero = tensor_max_abs(ood_init_dist, ID, "ood_distance")? == 0.0;

    let nll_mu = out.nll_mu.as_ref().ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Tensor,
            "nll_mu",
            ID,
            "启用 NLLHead 时缺少 nll_mu 输出",
        )
    })?;
    let nll_lv = out.nll_log_sigma_sq.as_ref().ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Tensor,
            "nll_log_sigma_sq",
            ID,
            "启用 NLLHead 时缺少 nll_log_sigma_sq 输出",
        )
    })?;
    let nll_zeros = Tensor::zeros(nll_mu.dims(), DType::F32, &Device::Cpu)
        .map_err(|e| fcv_c_err(ID, "nll_zeros", e))?;
    let nll_loss = NLLHead::gaussian_nll(nll_mu, nll_lv, &nll_zeros, None, ID)
        .map_err(FutureCvWorldError::from)?
        .to_scalar::<f32>()
        .map_err(|e| fcv_c_err(ID, "nll_loss", e))? as f64;
    let nll_exc = NLLHead::exceed_probability(nll_mu, nll_lv, nll_thresh, "upper", ID)
        .map_err(FutureCvWorldError::from)?;
    let min_lv = 2.0 * base_cfg.nll_sigma_floor.ln();
    let lv_vals = nll_lv
        .detach()
        .contiguous()
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| fcv_c_err(ID, "nll_log_sigma_sq", e))?;
    let nll_clamped = lv_vals
        .iter()
        .all(|&v| v.is_finite() && (v as f64) >= min_lv - 1e-6 && (v as f64) <= 20.0 + 1e-6);

    let moe_bal_aux = out
        .moe_balance_loss
        .as_ref()
        .ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::Tensor,
                "moe_balance_loss",
                ID,
                "缺少 moe_balance_loss 辅助输出",
            )
        })?
        .to_scalar::<f32>()
        .map_err(|e| fcv_c_err(ID, "moe_balance_loss_aux", e))? as f64;

    // OOD 激活：训练态更新支撑集（B=2 >= min_support_samples=2），评估态测扰动样本距离
    ctx.check().map_err(FutureCvWorldError::from)?;
    let mut m_ood = FutureCVCondMambaMoEWorld::init(base_cfg.clone(), &spec, seed)?;
    let _ = m_ood.forward_mut(&xh, &qc, &fcv, Some(&yb), Some(&yh), true)?;
    let ood_eval = m_ood.forward(&xh, &qc, &fcv_pt, Some(&yb), Some(&yh))?;
    let ood_dist_active = ood_eval.ood_distance.as_ref().ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Tensor,
            "ood_dist_active",
            ID,
            "OOD 激活评估缺少 ood_distance",
        )
    })?;

    // GRU / FFN / Future-GRU / Residual / Direct / TargetHist / Pretrain 分离核验
    ctx.check().map_err(FutureCvWorldError::from)?;
    let m_gru = FutureCVCondMambaMoEWorld::init(cfg_gru, &spec, seed)?;
    let m_ffn = FutureCVCondMambaMoEWorld::init(cfg_ffn, &spec, seed)?;
    let m_fgru = FutureCVCondMambaMoEWorld::init(cfg_fgru, &spec, seed)?;
    let m_res = FutureCVCondMambaMoEWorld::init(cfg_res.clone(), &spec, seed)?;
    let m_dir = FutureCVCondMambaMoEWorld::init(cfg_dir, &spec, seed)?;
    let m_th = FutureCVCondMambaMoEWorld::init(cfg_thist, &spec, seed)?;
    let m_pre = FutureCVCondMambaMoEWorld::init(cfg_pre, &spec, seed)?;

    let gru_out = m_gru.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?;
    let ffn_out = m_ffn.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?;
    let fgru_out = m_fgru.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?;
    let res_out = m_res.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?;
    let dir_out = m_dir.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?;
    let th_out = m_th.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?;
    let th_out_pt = m_th.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh_pt))?;
    let pre_out = m_pre.forward_contract_output(&FutureCvInputs::new(
        &xh,
        &qc,
        &fcv,
        Some(&yb),
        Some(&yh),
    ))?;

    let th_diff = max_abs_diff(&th_out.y_main, &th_out_pt.y_main, ID, "target_hist_diff")?;
    let th_sens = th_diff > 5e-5;
    if !th_sens {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::Tensor,
            "target_hist_sensitive",
            ID,
            "target_history 扰动差值过小",
        ));
    }
    let pre_single = matches!(pre_out, FutureCvOutput::ProcessOnly { .. });

    // 原始中性条件调制与零残差头核验
    let m_raw = FutureCVCondMambaMoEWorld::init_neutral(cfg_res.clone(), &spec, seed)?;
    let h_r = m_raw.history_proj.forward(&xh, ID, "raw_history_proj")?;
    let q_r = m_raw.encode_quality_context(&qc)?;
    let c_h = m_raw.apply_history_conditioning(&h_r, &q_r)?;
    let film_id = max_abs_diff(&c_h, &h_r, ID, "neutral_film")? == 0.0;
    let f_r = m_raw
        .future_cv_proj
        .forward(&fcv, ID, "raw_future_cv_proj")?;
    let f_g = m_raw.apply_future_context_gate(&f_r, &q_r)?;
    let gate_id = max_abs_diff(&f_g, &f_r, ID, "neutral_gate")? == 0.0;
    let raw_out = m_raw.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))?;
    let raw_base_ok = max_abs_diff(&raw_out.y_main, &yb, ID, "neutral_main")? == 0.0
        && tensor_max_abs(&raw_out.y_quality, ID, "neutral_quality")? == 0.0;

    // Respond 能力门禁：正常模型通过且结果逐位一致，非响应模型严格拦截
    let contract_inputs = FutureCvInputs::new(&xh, &qc, &fcv, Some(&yb), Some(&yh));
    let resp_handle = m_mamba
        .require_respond()
        .map_err(FutureCvWorldError::from)?;
    let resp_out = resp_handle
        .respond_forward(&contract_inputs)
        .map_err(FutureCvWorldError::from)?;
    let resp_matches = match resp_out {
        FutureCvOutput::Joint {
            y_main, y_quality, ..
        } => {
            max_abs_diff(&out.y_main, &y_main, ID, "respond_main")? == 0.0
                && max_abs_diff(&out.y_quality, &y_quality, ID, "respond_quality")? == 0.0
        }
        FutureCvOutput::ProcessOnly { .. } => false,
    };
    let respond_eligible = cv_sens && m_mamba.can_respond() && resp_matches;

    let mut cfg_zero_scale = cfg_res;
    cfg_zero_scale.main_residual_scale = 0.0;
    let m_zero_scale = FutureCVCondMambaMoEWorld::init(cfg_zero_scale, &spec, seed)?;
    let non_responsive_rejected = !m_raw.can_respond()
        && matches!(
            m_raw.require_respond(),
            Err(e) if e.kind == FutureCvErrorKind::UnsupportedCapability
        )
        && matches!(
            m_raw.respond_forward(&contract_inputs),
            Err(e) if e.kind == FutureCvErrorKind::UnsupportedCapability
        )
        && !m_zero_scale.can_respond()
        && matches!(
            m_zero_scale.require_respond(),
            Err(e) if e.kind == FutureCvErrorKind::UnsupportedCapability
        )
        && matches!(
            m_zero_scale.respond_forward(&contract_inputs),
            Err(e) if e.kind == FutureCvErrorKind::UnsupportedCapability
        );

    // 反向可达核验
    ctx.check().map_err(FutureCvWorldError::from)?;
    let mut m_bwd = FutureCVCondMambaMoEWorld::init(base_cfg.clone(), &spec, seed)?;
    let xh_var = Var::from_tensor(&xh).map_err(|e| fcv_c_err(ID, "xh_var", e))?;
    let fcv_var = Var::from_tensor(&fcv).map_err(|e| fcv_c_err(ID, "fcv_var", e))?;
    let bwd_out = m_bwd.forward_mut(
        xh_var.as_tensor(),
        &qc,
        fcv_var.as_tensor(),
        Some(&yb),
        Some(&yh),
        true,
    )?;
    let bwd_grads = bwd_out
        .y_main
        .sum_all()
        .and_then(|a| bwd_out.y_quality.sum_all().and_then(|b| a.add(&b)))
        .and_then(|s| s.backward())
        .map_err(|e| fcv_c_err(ID, "bwd_backward", e))?;
    let xh_bwd_ok = match bwd_grads.get(xh_var.as_tensor()) {
        Some(g) => {
            tensor_all_finite(g, ID, "xh_grad").map_err(FutureCvWorldError::from)?
                && tensor_abs_sum_f64(g, "xh_grad")? > 0.0
        }
        None => false,
    };
    let fcv_bwd_ok = match bwd_grads.get(fcv_var.as_tensor()) {
        Some(g) => {
            tensor_all_finite(g, ID, "fcv_grad").map_err(FutureCvWorldError::from)?
                && tensor_abs_sum_f64(g, "fcv_grad")? > 0.0
        }
        None => false,
    };
    let bwd_ok = xh_bwd_ok && fcv_bwd_ok;

    // 7 项非法配置与基线形状错误反例校验
    let mut bad_seq = base_cfg.clone();
    bad_seq.sequence_mixer_type = "bad".to_owned();
    let err_seq = expect_invalid_config_tag(bad_seq, &spec, seed, "invalid_sequence_mixer_type")?;

    let mut bad_fut = base_cfg.clone();
    bad_fut.future_sequence_mixer_type = "bad".to_owned();
    let err_fut =
        expect_invalid_config_tag(bad_fut, &spec, seed, "invalid_future_sequence_mixer_type")?;

    let mut bad_th = base_cfg.clone();
    bad_th.target_history_encoder_type = "bad".to_owned();
    let err_th =
        expect_invalid_config_tag(bad_th, &spec, seed, "invalid_target_history_encoder_type")?;

    let mut bad_ab = base_cfg.clone();
    bad_ab.attention_backend = "bad".to_owned();
    let err_ab = expect_invalid_config_tag(bad_ab, &spec, seed, "invalid_attention_backend")?;

    let mut bad_mm = base_cfg.clone();
    bad_mm.main_output_mode = "bad".to_owned();
    let err_mm = expect_invalid_config_tag(bad_mm, &spec, seed, "invalid_main_output_mode")?;

    let mut bad_bl = base_cfg.clone();
    bad_bl.hybrid_direct_residual_blend = 1.5;
    let err_bl =
        expect_invalid_config_tag(bad_bl, &spec, seed, "invalid_hybrid_direct_residual_blend")?;

    let b_batch = xh.dim(0).map_err(|e| fcv_c_err(ID, "x_hist", e))?;
    let bad_t = if base_cfg.pred_len == 3 { 2 } else { 3 };
    let bad_yb = Tensor::zeros((b_batch, bad_t, base_cfg.c_out), DType::F32, &Device::Cpu)
        .map_err(|e| fcv_c_err(ID, "bad_yb", e))?;
    let err_bs = match m_mamba.forward(&xh, &qc, &fcv, Some(&bad_yb), None) {
        Err(e)
            if e.kind == FutureCvWorldErrorKind::InvalidInput
                && e.reason == "baseline_shape_mismatch" =>
        {
            "baseline_shape_mismatch"
        }
        Ok(_) => {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidInput,
                "y_baseline",
                ID,
                "基线形状不匹配未被拦截",
            ));
        }
        Err(e) => return Err(e),
    };

    let q_steps = out
        .y_quality
        .dim(1)
        .map_err(|e| fcv_c_err(ID, "quality_horizon_steps", e))?;

    let mut result = Map::new();
    result.insert("compute_layer".to_owned(), json!("mamba_ssm_cpu_ref"));
    result.insert("mamba_ssm_used".to_owned(), json!(true));
    result.insert(
        "pinned_mamba_ssm_rev".to_owned(),
        json!(PINNED_MAMBA_SSM_REV),
    );
    result.insert("gru_compute_layer".to_owned(), json!("native_pytorch_cpu"));
    result.insert("gru_mamba_ssm_used".to_owned(), json!(false));
    result.insert("cuda_fast_path_used".to_owned(), json!(false));
    result.insert("backward_reachable".to_owned(), json!(bwd_ok));
    result.insert("const_all_finite".to_owned(), json!(const_all_finite));
    result.insert("quality_axis".to_owned(), json!("pooled_quality_head"));
    result.insert("quality_horizon_steps".to_owned(), json!(q_steps));
    result.insert("pretrain_returns_single".to_owned(), json!(pre_single));
    result.insert("hidden_future_invariant".to_owned(), json!(hidden_inv));
    result.insert("future_cv_sensitive".to_owned(), json!(cv_sens));
    result.insert("respond_eligible".to_owned(), json!(respond_eligible));
    result.insert(
        "non_responsive_rejected".to_owned(),
        json!(non_responsive_rejected),
    );
    result.insert(
        "mamba_y_main".to_owned(),
        tensor_to_json(&out.y_main, ID, "mamba_y_main").map_err(FutureCvWorldError::from)?,
    );
    result.insert(
        "mamba_y_quality".to_owned(),
        tensor_to_json(&out.y_quality, ID, "mamba_y_quality").map_err(FutureCvWorldError::from)?,
    );
    result.insert(
        "gru_y_main".to_owned(),
        tensor_to_json(&gru_out.y_main, ID, "gru_y_main").map_err(FutureCvWorldError::from)?,
    );
    result.insert(
        "gru_y_quality".to_owned(),
        tensor_to_json(&gru_out.y_quality, ID, "gru_y_quality")
            .map_err(FutureCvWorldError::from)?,
    );
    result.insert(
        "ffn_y_main".to_owned(),
        tensor_to_json(&ffn_out.y_main, ID, "ffn_y_main").map_err(FutureCvWorldError::from)?,
    );
    result.insert(
        "ffn_y_quality".to_owned(),
        tensor_to_json(&ffn_out.y_quality, ID, "ffn_y_quality")
            .map_err(FutureCvWorldError::from)?,
    );
    result.insert(
        "future_gru_y_main".to_owned(),
        tensor_to_json(&fgru_out.y_main, ID, "future_gru_y_main")
            .map_err(FutureCvWorldError::from)?,
    );
    result.insert(
        "future_gru_y_quality".to_owned(),
        tensor_to_json(&fgru_out.y_quality, ID, "future_gru_y_quality")
            .map_err(FutureCvWorldError::from)?,
    );
    result.insert(
        "perturbed_y_main".to_owned(),
        tensor_to_json(&out_pt.y_main, ID, "perturbed_y_main").map_err(FutureCvWorldError::from)?,
    );
    result.insert(
        "perturbed_y_quality".to_owned(),
        tensor_to_json(&out_pt.y_quality, ID, "perturbed_y_quality")
            .map_err(FutureCvWorldError::from)?,
    );
    result.insert("future_cv_pert_max_diff".to_owned(), json!(pert_diff));
    result.insert(
        "residual_y_main".to_owned(),
        tensor_to_json(&res_out.y_main, ID, "residual_y_main").map_err(FutureCvWorldError::from)?,
    );
    result.insert(
        "direct_y_main".to_owned(),
        tensor_to_json(&dir_out.y_main, ID, "direct_y_main").map_err(FutureCvWorldError::from)?,
    );
    result.insert(
        "hybrid_y_main".to_owned(),
        tensor_to_json(&out.y_main, ID, "hybrid_y_main").map_err(FutureCvWorldError::from)?,
    );
    result.insert(
        "target_hist_y_main".to_owned(),
        tensor_to_json(&th_out.y_main, ID, "target_hist_y_main")
            .map_err(FutureCvWorldError::from)?,
    );
    result.insert(
        "target_hist_perturbed_y_main".to_owned(),
        tensor_to_json(&th_out_pt.y_main, ID, "target_hist_perturbed_y_main")
            .map_err(FutureCvWorldError::from)?,
    );
    result.insert("target_hist_sensitive".to_owned(), json!(th_sens));
    result.insert(
        "neutral_init_history_film_identity".to_owned(),
        json!(film_id),
    );
    result.insert(
        "neutral_init_future_gate_identity".to_owned(),
        json!(gate_id),
    );
    result.insert(
        "neutral_init_matches_baseline_and_zero_quality".to_owned(),
        json!(raw_base_ok),
    );
    result.insert(
        "future_cv_support_violation".to_owned(),
        tensor_to_json(
            &out.future_cv_support_violation,
            ID,
            "future_cv_support_violation",
        )
        .map_err(FutureCvWorldError::from)?,
    );
    result.insert(
        "latent_support_violation".to_owned(),
        tensor_to_json(
            &out.latent_support_violation,
            ID,
            "latent_support_violation",
        )
        .map_err(FutureCvWorldError::from)?,
    );
    result.insert("moe_balance_loss_aux".to_owned(), json!(moe_bal_aux));
    result.insert("ood_below_min_zero".to_owned(), json!(ood_below_zero));
    result.insert(
        "ood_dist_active".to_owned(),
        tensor_to_json(ood_dist_active, ID, "ood_dist_active").map_err(FutureCvWorldError::from)?,
    );
    result.insert(
        "nll_mu".to_owned(),
        tensor_to_json(nll_mu, ID, "nll_mu").map_err(FutureCvWorldError::from)?,
    );
    result.insert(
        "nll_log_sigma_sq".to_owned(),
        tensor_to_json(nll_lv, ID, "nll_log_sigma_sq").map_err(FutureCvWorldError::from)?,
    );
    result.insert("nll_loss".to_owned(), json!(nll_loss));
    result.insert(
        "nll_exceed_upper".to_owned(),
        tensor_to_json(&nll_exc, ID, "nll_exceed_upper").map_err(FutureCvWorldError::from)?,
    );
    result.insert("nll_sigma_clamped".to_owned(), json!(nll_clamped));
    result.insert("invalid_seq_mixer_error".to_owned(), json!(err_seq));
    result.insert("invalid_future_mixer_error".to_owned(), json!(err_fut));
    result.insert("invalid_target_hist_error".to_owned(), json!(err_th));
    result.insert("invalid_attn_backend_error".to_owned(), json!(err_ab));
    result.insert("invalid_main_mode_error".to_owned(), json!(err_mm));
    result.insert("invalid_hybrid_blend_error".to_owned(), json!(err_bl));
    result.insert("bad_baseline_shape_error".to_owned(), json!(err_bs));
    result.insert(
        "const_y_main".to_owned(),
        tensor_to_json(&out_c.y_main, ID, "const_y_main").map_err(FutureCvWorldError::from)?,
    );
    result.insert(
        "const_y_quality".to_owned(),
        tensor_to_json(&out_c.y_quality, ID, "const_y_quality")
            .map_err(FutureCvWorldError::from)?,
    );
    Ok(Value::Object(result))
}

fn run_mixer_and_moe(inputs: &Value, ctx: &RunContext) -> Result<Value, FutureCvWorldError> {
    ctx.check().map_err(FutureCvWorldError::from)?;
    let base_cfg = parse_cfg(inputs, "config")?;
    let cfg_gru = parse_cfg(inputs, "config_gru")?;
    let cfg_ffn = parse_cfg(inputs, "config_ffn")?;
    let spec = parse_init_spec(inputs, ID)?;
    let seed = require_u64(inputs, "init_seed", ID).map_err(FutureCvWorldError::from)?;
    let scan_x = parse_tensor(inputs, "x")?;
    let split_at = require_usize(inputs, "split_at", ID).map_err(FutureCvWorldError::from)?;

    let m_mamba = FutureCVCondMambaMoEWorld::init(base_cfg, &spec, seed)?;
    let m_gru = FutureCVCondMambaMoEWorld::init(cfg_gru, &spec, seed)?;
    let m_ffn = FutureCVCondMambaMoEWorld::init(cfg_ffn, &spec, seed)?;

    let blk0 = m_mamba.blocks.first().ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "blocks",
            ID,
            "模型缺少 blocks.0",
        )
    })?;
    let gru_blk0 = m_gru.blocks.first().ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "blocks",
            ID,
            "GRU 模型缺少 blocks.0",
        )
    })?;
    let ffn_blk0 = m_ffn.blocks.first().ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "blocks",
            ID,
            "FFN 模型缺少 blocks.0",
        )
    })?;
    let mamba = blk0.mixer.mamba.as_ref().ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "blocks.0.mixer.mamba",
            ID,
            "blocks.0.mixer 未启用方案 A Mamba 分支",
        )
    })?;

    ctx.check().map_err(FutureCvWorldError::from)?;
    let mut merged = check_mamba_scan_chunk(mamba, &scan_x, split_at, ID)?;
    let moe_map = check_lightweight_moe(&blk0.moe, &scan_x, ID)?;
    merged.extend(moe_map);

    let mx_mamba = blk0.mixer.forward(&scan_x, ID, "mixer_mamba_out")?;
    let mx_gru = gru_blk0.mixer.forward(&scan_x, ID, "mixer_gru_out")?;
    let mx_ffn = ffn_blk0.mixer.forward(&scan_x, ID, "mixer_ffn_out")?;
    let mamba_vs_gru_diff = max_abs_diff(&mx_mamba, &mx_gru, ID, "mamba_vs_gru_diff")?;

    merged.insert(
        "mixer_mamba_out".to_owned(),
        tensor_to_json(&mx_mamba, ID, "mixer_mamba_out").map_err(FutureCvWorldError::from)?,
    );
    merged.insert(
        "mixer_gru_out".to_owned(),
        tensor_to_json(&mx_gru, ID, "mixer_gru_out").map_err(FutureCvWorldError::from)?,
    );
    merged.insert(
        "mixer_ffn_out".to_owned(),
        tensor_to_json(&mx_ffn, ID, "mixer_ffn_out").map_err(FutureCvWorldError::from)?,
    );
    merged.insert("mamba_vs_gru_diff".to_owned(), json!(mamba_vs_gru_diff));
    Ok(Value::Object(merged))
}

fn run_train(inputs: &Value, ctx: &RunContext) -> Result<Value, FutureCvWorldError> {
    ctx.check().map_err(FutureCvWorldError::from)?;
    let opt_name = require_str(inputs, "optimizer", ID).map_err(FutureCvWorldError::from)?;
    if opt_name != "adam" {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "optimizer",
            ID,
            "仅支持 adam 优化器",
        ));
    }
    let cfg = parse_cfg(inputs, "config")?;
    let spec = parse_init_spec(inputs, ID)?;
    let seed = require_u64(inputs, "init_seed", ID).map_err(FutureCvWorldError::from)?;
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
    let adam_eps = match inputs.get("adam_eps") {
        Some(v) => {
            let e = v.as_f64().ok_or_else(|| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "adam_eps",
                    ID,
                    "adam_eps 须为有限浮点数",
                )
            })?;
            if !e.is_finite() || e <= 0.0 {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::InvalidConfig,
                    "adam_eps",
                    ID,
                    "adam_eps 须为正有限浮点数",
                ));
            }
            e
        }
        None => 1e-8,
    };
    let train_loss_mode =
        require_str(inputs, "train_loss_mode", ID).map_err(FutureCvWorldError::from)?;
    if !matches!(train_loss_mode, "main_plus_quality" | "main_only") {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "train_loss_mode",
            ID,
            "不支持的训练损失模式",
        ));
    }
    let quality_target_mode =
        require_str(inputs, "quality_target_mode", ID).map_err(FutureCvWorldError::from)?;
    let win_offset =
        require_f64(inputs, "window_seed_offset", ID).map_err(FutureCvWorldError::from)?;
    let missing_key = require_str(inputs, "missing_key", ID).map_err(FutureCvWorldError::from)?;
    if epochs == 0 || batch_size == 0 {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "train",
            ID,
            "epochs 与 batch_size 须为正整数",
        ));
    }

    let (mean, scale, norm) =
        make_norm_series(&values, train_end, ID).map_err(FutureCvWorldError::from)?;
    let wins = build_fcv_windows(
        &norm,
        seq_len,
        cfg.pred_len,
        label_len,
        cfg.n_hist_features,
        cfg.n_future_cv_features,
        cfg.n_quality_features,
        cfg.c_out,
        win_offset,
        ID,
    )?;
    let q_steps = cfg.resolved_quality_horizon_steps();
    let y_quals = make_quality_targets(&wins.y_mains, quality_target_mode, q_steps, ID)?;
    let win_count = wins.x_hists.len();
    check_indices(&train_idx, win_count, "train_idx", ID)?;
    check_indices(&val_idx, win_count, "val_idx", ID)?;
    check_indices(&test_idx, win_count, "test_idx", ID)?;

    let mut model = FutureCVCondMambaMoEWorld::init(cfg.clone(), &spec, seed)?;
    let init_params = model.named_parameters();
    let init_sha = model.weights_sha256()?;
    let mut opt = FcvNamedAdam::with_eps(&init_params, lr, adam_eps, ID)?;
    let init_leaves = wrap_leaf_vars(&init_params, ID)?;
    model = model.rebind_vars(&init_leaves)?;

    let mut batch_losses = Vec::new();
    let mut batch_main_losses = Vec::new();
    let mut batch_qual_losses = Vec::new();
    let mut first_md: Option<Value> = None;
    let mut first_qp: Option<Value> = None;
    let mut input_grad: Option<Value> = None;
    let mut fcv_grad: Option<Value> = None;
    let mut fcv_grad_is_none = false;
    let mut first_grad_l2: Option<Value> = None;
    let mut first_updated_l2: Option<Value> = None;
    let mut key_w: Option<Value> = None;

    let mut best_rmse = f64::INFINITY;
    let mut best_epoch = 0usize;
    let mut best_state: Option<(NamedTensors, NamedTensors, BTreeMap<String, i64>)> = None;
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
                "bxh",
                ID,
            )?;
            let bq = slice_batch_2d(&wins.q_ctxs, chunk, cfg.n_quality_features, "bq", ID)?;
            let bfcv = slice_batch_3d(
                &wins.f_cvs,
                chunk,
                cfg.pred_len,
                cfg.n_future_cv_features,
                "bfcv",
                ID,
            )?;
            let byb = slice_batch_3d(&wins.y_bases, chunk, cfg.pred_len, cfg.c_out, "byb", ID)?;
            let byh = slice_batch_3d(&wins.y_hists, chunk, label_len, cfg.c_out, "byh", ID)?;
            let bym = slice_batch_3d(&wins.y_mains, chunk, cfg.pred_len, cfg.c_out, "bym", ID)?;
            let byq = slice_batch_3d(&y_quals, chunk, q_steps, 1, "byq", ID)?;

            let is_first = first_md.is_none();
            let (bxh_var, bfcv_var) = if is_first {
                (
                    Some(Var::from_tensor(&bxh).map_err(|e| fcv_c_err(ID, "bxh_var", e))?),
                    Some(Var::from_tensor(&bfcv).map_err(|e| fcv_c_err(ID, "bfcv_var", e))?),
                )
            } else {
                (None, None)
            };
            let bxh_in = bxh_var.as_ref().map_or(&bxh, Var::as_tensor);
            let bfcv_in = bfcv_var.as_ref().map_or(&bfcv, Var::as_tensor);

            let out = model.forward_mut(bxh_in, &bq, bfcv_in, Some(&byb), Some(&byh), true)?;
            let lm = mse_loss(&out.y_main, &bym, ID).map_err(FutureCvWorldError::from)?;
            let lq = mse_loss(&out.y_quality, &byq, ID).map_err(FutureCvWorldError::from)?;
            let loss = if train_loss_mode == "main_plus_quality" {
                lm.add(&lq).map_err(|e| fcv_c_err(ID, "loss", e))?
            } else {
                lm.clone()
            };
            let grads = loss.backward().map_err(|e| fcv_c_err(ID, "backward", e))?;

            let lm_v = lm.to_scalar::<f32>().map_err(|e| fcv_c_err(ID, "lm", e))? as f64;
            let lq_v = lq.to_scalar::<f32>().map_err(|e| fcv_c_err(ID, "lq", e))? as f64;
            let l_v = loss.to_scalar::<f32>().map_err(|e| fcv_c_err(ID, "l", e))? as f64;
            batch_main_losses.push(lm_v);
            batch_qual_losses.push(lq_v);
            batch_losses.push(l_v);

            let cur_params = model.named_parameters();
            if is_first {
                first_md = Some(
                    tensor_to_json(&out.y_main, ID, "first_main_pred")
                        .map_err(FutureCvWorldError::from)?,
                );
                first_qp = Some(
                    tensor_to_json(&out.y_quality, ID, "first_quality_pred")
                        .map_err(FutureCvWorldError::from)?,
                );
                let ig_t = bxh_var
                    .as_ref()
                    .and_then(|v| grads.get(v.as_tensor()))
                    .ok_or_else(|| {
                        FutureCvWorldError::new(
                            FutureCvWorldErrorKind::Tensor,
                            "input_gradient",
                            ID,
                            "缺少首步历史输入梯度",
                        )
                    })?;
                input_grad = Some(
                    tensor_to_json(ig_t, ID, "input_gradient").map_err(FutureCvWorldError::from)?,
                );
                let fcv_g_opt = bfcv_var.as_ref().and_then(|v| grads.get(v.as_tensor()));
                fcv_grad_is_none = fcv_g_opt.is_none();
                let fcv_g_val = match fcv_g_opt {
                    Some(g) => tensor_to_json(g, ID, "future_cv_input_gradient")
                        .map_err(FutureCvWorldError::from)?,
                    None => {
                        let zeros = Tensor::zeros(bfcv.dims(), DType::F32, &Device::Cpu)
                            .map_err(|e| fcv_c_err(ID, "fcv_zero_grad", e))?;
                        tensor_to_json(&zeros, ID, "future_cv_input_gradient")
                            .map_err(FutureCvWorldError::from)?
                    }
                };
                fcv_grad = Some(fcv_g_val);
                first_grad_l2 = Some(Value::Object(opt.grad_l2_map(&cur_params, &grads, ID)?));
            }

            let next_params = opt.step_named(&cur_params, &grads, ID)?;
            let next_leaves = wrap_leaf_vars(&next_params, ID)?;
            model = model.rebind_vars(&next_leaves)?;

            if is_first {
                let updated_params = model.named_parameters();
                first_updated_l2 = Some(Value::Object(opt.param_l2_map(&updated_params, ID)?));
                key_w = Some(Value::Object(collect_key_weights(
                    &updated_params,
                    &KEY_WEIGHT_NAMES,
                    ID,
                )?));
            }
        }

        // 验证轮评估
        ctx.check().map_err(FutureCvWorldError::from)?;
        let vxh = slice_batch_3d(
            &wins.x_hists,
            &val_idx,
            seq_len,
            cfg.n_hist_features,
            "vxh",
            ID,
        )?;
        let vq = slice_batch_2d(&wins.q_ctxs, &val_idx, cfg.n_quality_features, "vq", ID)?;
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
            .map_err(|e| fcv_c_err(ID, "vym", e))?;
        let vyq = slice_batch_3d(&y_quals, &val_idx, q_steps, 1, "vyq", ID)?
            .affine(scale, mean)
            .map_err(|e| fcv_c_err(ID, "vyq", e))?;

        let vout = model.forward(&vxh, &vq, &vfcv, Some(&vyb), Some(&vyh))?;
        let vmp = vout
            .y_main
            .affine(scale, mean)
            .map_err(|e| fcv_c_err(ID, "vmp", e))?;
        let vqp = vout
            .y_quality
            .affine(scale, mean)
            .map_err(|e| fcv_c_err(ID, "vqp", e))?;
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
            let snap = snapshot_params(&model.named_parameters(), ID)?;
            best_state = Some((snap, model.f32_buffers()?, model.i64_buffers()));
        }
    }

    ctx.check().map_err(FutureCvWorldError::from)?;
    let (best_params, best_f32_bufs, best_i64_bufs) = best_state.ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Tensor,
            "best_state",
            ID,
            "训练未产生有效验证检查点",
        )
    })?;
    let best_model = FutureCVCondMambaMoEWorld::from_named_and_buffers(
        cfg.clone(),
        &best_params,
        Some(&best_f32_bufs),
        Some(&best_i64_bufs),
    )?;

    let txh = slice_batch_3d(
        &wins.x_hists,
        &test_idx,
        seq_len,
        cfg.n_hist_features,
        "txh",
        ID,
    )?;
    let tq = slice_batch_2d(&wins.q_ctxs, &test_idx, cfg.n_quality_features, "tq", ID)?;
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
        .map_err(|e| fcv_c_err(ID, "tym", e))?;
    let tyq = slice_batch_3d(&y_quals, &test_idx, q_steps, 1, "tyq", ID)?
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(ID, "tyq", e))?;

    let tout = best_model.forward(&txh, &tq, &tfcv, Some(&tyb), Some(&tyh))?;
    let tmp = tout
        .y_main
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(ID, "tmp", e))?;
    let tqp = tout
        .y_quality
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(ID, "tqp", e))?;
    let (tmm, tmr) = mae_rmse_f64(&tmp, &tym, ID).map_err(FutureCvWorldError::from)?;
    let (tqm, tqr) = mae_rmse_f64(&tqp, &tyq, ID).map_err(FutureCvWorldError::from)?;

    let blob = best_model.encode_safetensors()?;
    let reloaded = FutureCVCondMambaMoEWorld::decode_from_safetensors(cfg.clone(), &blob)?;
    let rout = reloaded.forward(&txh, &tq, &tfcv, Some(&tyb), Some(&tyh))?;
    let rmp = rout
        .y_main
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(ID, "rmp", e))?;
    let rqp = rout
        .y_quality
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(ID, "rqp", e))?;

    let uses_mamba = cfg.parsed_sequence_mixer_type()? == SequenceMixerType::Mamba
        || cfg.parsed_future_sequence_mixer_type()? == FutureSequenceMixerType::Mamba;
    let train_compute_layer = if uses_mamba {
        "mamba_ssm_cpu_ref"
    } else {
        "native_pytorch_cpu"
    };

    let mut bad_params = best_params;
    if bad_params.remove(missing_key).is_none() {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "missing_key",
            ID,
            "missing_key 不存在于模型参数字典",
        ));
    }
    let miss_err = match FutureCVCondMambaMoEWorld::from_named_and_buffers(
        cfg,
        &bad_params,
        Some(&best_f32_bufs),
        Some(&best_i64_bufs),
    ) {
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
        "first_main_pred": first_md.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Tensor, "first_main_pred", ID, "缺少首步主预测"))?,
        "first_quality_pred": first_qp.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Tensor, "first_quality_pred", ID, "缺少首步质量预测"))?,
        "input_gradient": input_grad.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Tensor, "input_gradient", ID, "缺少首步历史输入梯度"))?,
        "future_cv_input_gradient": fcv_grad.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Tensor, "future_cv_input_gradient", ID, "缺少首步候选输入梯度"))?,
        "future_cv_grad_is_none": fcv_grad_is_none,
        "first_grad_l2": first_grad_l2.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Tensor, "first_grad_l2", ID, "缺少首步梯度范数"))?,
        "first_updated_l2": first_updated_l2.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Tensor, "first_updated_l2", ID, "缺少首步更新范数"))?,
        "key_updated_weights": key_w.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Tensor, "key_updated_weights", ID, "缺少关键更新权重"))?,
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
        "mixer_and_moe" => run_mixer_and_moe(inputs, ctx),
        "train_401" | "train_402" | "train_403" => run_train(inputs, ctx),
        _ => Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "branch",
            ID,
            "不支持的 FutureCVCondMambaMoEWorld 参考分支",
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::time::{Duration, Instant};

    use its_core::RunContext;
    use its_models::future_cv::FutureCvErrorKind;
    use its_models::future_cv_world::cond_mamba_moe::{
        FutureCVCondMambaMoEWorld, FutureCVCondMambaMoEWorldConfig, FutureSequenceMixerType,
        TargetHistoryEncoderType,
    };
    use its_models::future_cv_world::shared::SequenceMixerType;
    use its_models::future_cv_world::{
        FUTURE_CV_COND_MAMBA_MOE_WORLD_ID, FutureCvInitSpec, FutureCvWorldErrorKind,
        FutureCvWorldModel,
    };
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
                r["id"] == FUTURE_CV_COND_MAMBA_MOE_WORLD_ID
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
    fn cond_mamba_moe_all_five_frozen_branches_match_reference_and_rules() {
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
        let bindings = rules["tickets"]["26"]["bindings"][FUTURE_CV_COND_MAMBA_MOE_WORLD_ID]
            .as_object()
            .expect("缺少 FutureCVCondMambaMoEWorld bindings");
        let item = reference["items"][FUTURE_CV_COND_MAMBA_MOE_WORLD_ID]
            .as_object()
            .expect("26.json 缺少 FutureCVCondMambaMoEWorld 条目");

        let expected_branches = [
            "contract",
            "mixer_and_moe",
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
    fn cond_mamba_moe_edge_cases_and_safetensors_ood_roundtrip() {
        let reference: Value =
            serde_json::from_str(include_str!("../../../../evidence/references/26.json"))
                .expect("解析 26.json 失败");
        let contract_in =
            &reference["items"][FUTURE_CV_COND_MAMBA_MOE_WORLD_ID]["contract"]["inputs"];
        let cfg = FutureCVCondMambaMoEWorldConfig::from_json_checked(&contract_in["config"])
            .expect("基础配置解析应成功");

        // safetensors 往返保留 OODHead 运行缓冲且不污染 weights_sha256
        let mut m = FutureCVCondMambaMoEWorld::init(cfg.clone(), &FutureCvInitSpec::default(), 401)
            .expect("初始化应成功");
        let sha_before = m.weights_sha256().expect("sha_before");
        let xh = crate::mamba::parse_f32_tensor(&contract_in["x_hist"], "xh", "test").unwrap();
        let qc = crate::mamba::parse_f32_tensor(&contract_in["quality_ctx"], "qc", "test").unwrap();
        let fcv = crate::mamba::parse_f32_tensor(&contract_in["future_cv"], "fcv", "test").unwrap();
        let fcv_pt =
            crate::mamba::parse_f32_tensor(&contract_in["future_cv_perturbed"], "fcv_pt", "test")
                .unwrap();
        let yb = crate::mamba::parse_f32_tensor(&contract_in["y_baseline"], "yb", "test").unwrap();

        let _ = m
            .forward_mut(&xh, &qc, &fcv, Some(&yb), None, true)
            .expect("训练态 OOD 更新应成功");
        assert_eq!(m.i64_buffers().get("ood_head.support_count"), Some(&2));
        assert_eq!(m.weights_sha256().expect("sha_after"), sha_before);

        let blob = m.encode_safetensors().expect("encode_safetensors");
        let reloaded = FutureCVCondMambaMoEWorld::decode_from_safetensors(cfg.clone(), &blob)
            .expect("decode_from_safetensors");
        assert_eq!(
            reloaded.i64_buffers().get("ood_head.support_count"),
            Some(&2)
        );
        let orig_eval = m.forward(&xh, &qc, &fcv_pt, Some(&yb), None).expect("orig");
        let rel_eval = reloaded
            .forward(&xh, &qc, &fcv_pt, Some(&yb), None)
            .expect("rel");
        let ood_diff = crate::future_cv_world::max_abs_diff(
            orig_eval.ood_distance.as_ref().expect("orig ood"),
            rel_eval.ood_distance.as_ref().expect("rel ood"),
            "test",
            "ood_diff",
        )
        .expect("ood_diff");
        assert_eq!(ood_diff, 0.0);

        // 中性初始化被 Respond 门禁拒绝
        let neutral =
            FutureCVCondMambaMoEWorld::init_neutral(cfg.clone(), &FutureCvInitSpec::default(), 401)
                .expect("neutral init");
        assert!(!neutral.can_respond());
        let r_err = neutral.require_respond().err().expect("neutral rejected");
        assert_eq!(r_err.kind, FutureCvErrorKind::UnsupportedCapability);

        // 未知分支脱敏，不回显调用方原始字符串
        let ctx = RunContext::new(64 << 20, None);
        let b_err = run_case("__secret_unknown_branch__", &json!({}), &ctx).unwrap_err();
        assert_eq!(b_err.kind, FutureCvWorldErrorKind::InvalidInput);
        assert!(!b_err.reason.contains("__secret_unknown_branch__"));

        // 空 train_idx 与缺键均返回明确错误而非 panic
        let mut empty_train =
            reference["items"][FUTURE_CV_COND_MAMBA_MOE_WORLD_ID]["train_401"]["inputs"].clone();
        empty_train["train_idx"] = json!([]);
        let e_err = run_case("train_401", &empty_train, &ctx).unwrap_err();
        assert_eq!(e_err.kind, FutureCvWorldErrorKind::InvalidInput);

        // 非法 adam_eps 与超期 RunContext 均被正确拦截
        let mut bad_eps =
            reference["items"][FUTURE_CV_COND_MAMBA_MOE_WORLD_ID]["train_401"]["inputs"].clone();
        bad_eps["adam_eps"] = json!(0.0);
        let eps_err = run_case("train_401", &bad_eps, &ctx).unwrap_err();
        assert_eq!(eps_err.kind, FutureCvWorldErrorKind::InvalidConfig);

        let expired = RunContext::new(64 << 20, Some(Instant::now()));
        std::thread::sleep(Duration::from_millis(2));
        let dl_err = run_case(
            "train_401",
            &reference["items"][FUTURE_CV_COND_MAMBA_MOE_WORLD_ID]["train_401"]["inputs"],
            &expired,
        )
        .unwrap_err();
        assert_eq!(dl_err.to_core_error().code, "deadline_exceeded");

        // 别名规范化（future_sequence_mixer_type=none、target_history_encoder_type=identity、sequence_mixer_type=auto）
        let mut alias_cfg = cfg.clone();
        alias_cfg.sequence_mixer_type = "auto".to_owned();
        alias_cfg.future_sequence_mixer_type = "none".to_owned();
        alias_cfg.target_history_encoder_type = "identity".to_owned();
        assert_eq!(
            alias_cfg.parsed_sequence_mixer_type().unwrap(),
            SequenceMixerType::Auto
        );
        assert_eq!(
            alias_cfg.parsed_future_sequence_mixer_type().unwrap(),
            FutureSequenceMixerType::Identity
        );
        assert_eq!(
            alias_cfg.parsed_target_history_encoder_type().unwrap(),
            TargetHistoryEncoderType::Mean
        );
        let m_alias = FutureCVCondMambaMoEWorld::init(alias_cfg, &FutureCvInitSpec::default(), 401)
            .expect("别名配置初始化应成功");
        let yh = crate::mamba::parse_f32_tensor(&contract_in["y_history"], "yh", "test").unwrap();
        let alias_out = m_alias
            .forward(&xh, &qc, &fcv, Some(&yb), Some(&yh))
            .expect("别名配置前向应成功");
        assert_eq!(alias_out.y_main.dims(), &[2, 4, 3]);
        assert_eq!(alias_out.y_quality.dims(), &[2, 2, 1]);

        // 未登记整数缓冲键必须被拒绝
        let mut bad_i64 = BTreeMap::new();
        bad_i64.insert("ood_head.support_count".to_owned(), 0);
        bad_i64.insert("unexpected.buf".to_owned(), 1);
        let buf_err = FutureCVCondMambaMoEWorld::from_named_and_buffers(
            cfg,
            &m.named_parameters(),
            Some(&m.f32_buffers().unwrap()),
            Some(&bad_i64),
        )
        .unwrap_err();
        assert_eq!(buf_err.kind, FutureCvWorldErrorKind::IncompatibleCheckpoint);
    }
}
