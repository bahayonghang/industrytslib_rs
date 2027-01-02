//! FutureCVAdapterTimeMixer 训练与离线参考运行器（#25，4.0.1-cpu-8）。

use candle_core::{DType, Device, Tensor, Var};
use its_core::RunContext;
use its_models::future_cv::{
    FutureCvErrorKind, FutureCvInputs, FutureCvOutput, QUALITY_HEAD_PREFIX, Respond,
};
use its_models::graph_lf_world::fcv_timemixer::{
    FutureCvAdapterTimeMixer, FutureCvAdapterTimeMixerConfig,
};
use its_models::graph_lf_world::{
    FUTURE_CV_ADAPTER_TIMEMIXER_ID, GraphLfWorldError, GraphLfWorldErrorKind, GraphLfWorldModel,
    NamedTensors,
};
use serde_json::{Map, Value, json};

use crate::mamba::{
    AdamOptimizer, mae_rmse_f64, make_norm_series, mse_loss, parse_f32_tensor, parse_f64_vec,
    parse_usize_vec, require_f64, require_obj_field, require_str, require_u64, require_usize,
    tensor_all_finite, tensor_to_json,
};

use super::{build_lf_from_window, build_windows, glw_c_err, parse_init_spec};

const ORIGIN: &str = FUTURE_CV_ADAPTER_TIMEMIXER_ID;

fn parse_config(
    inputs: &Value,
    key: &str,
) -> Result<FutureCvAdapterTimeMixerConfig, GraphLfWorldError> {
    let val = require_obj_field(inputs, key, ORIGIN).map_err(GraphLfWorldError::from)?;
    serde_json::from_value(val.clone()).map_err(|_| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidConfig,
            key,
            ORIGIN,
            "FutureCVAdapterTimeMixer 配置字段非法或含未知字段",
        )
    })
}

fn checked_mul3(a: usize, b: usize, c: usize, field: &str) -> Result<usize, GraphLfWorldError> {
    a.checked_mul(b)
        .and_then(|v| v.checked_mul(c))
        .ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                field,
                ORIGIN,
                "批张量元素数溢出",
            )
        })
}

fn checked_mul2(a: usize, b: usize, field: &str) -> Result<usize, GraphLfWorldError> {
    a.checked_mul(b).ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            field,
            ORIGIN,
            "二维批张量元素数溢出",
        )
    })
}

fn check_indices(
    indices: &[usize],
    win_count: usize,
    field: &str,
) -> Result<(), GraphLfWorldError> {
    if indices.is_empty() || indices.iter().any(|&i| i >= win_count) {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            field,
            ORIGIN,
            "窗口索引为空或越界",
        ));
    }
    Ok(())
}

fn tensor_abs_max(t: &Tensor, field: &str) -> Result<f32, GraphLfWorldError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|x| x.flatten_all())
        .and_then(|x| x.to_vec1::<f32>())
        .map_err(|e| glw_c_err(ORIGIN, field, e))?;
    Ok(vals.into_iter().map(f32::abs).fold(0.0_f32, f32::max))
}

fn tensor_abs_sum(t: &Tensor, field: &str) -> Result<f64, GraphLfWorldError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|x| x.flatten_all())
        .and_then(|x| x.to_vec1::<f32>())
        .map_err(|e| glw_c_err(ORIGIN, field, e))?;
    Ok(vals.into_iter().map(|v| (v as f64).abs()).sum())
}

fn max_abs_diff(a: &Tensor, b: &Tensor, field: &str) -> Result<f32, GraphLfWorldError> {
    let d = a.sub(b).map_err(|e| glw_c_err(ORIGIN, field, e))?;
    tensor_abs_max(&d, field)
}

fn expect_joint(
    out: FutureCvOutput,
    field: &str,
) -> Result<(Tensor, Tensor), GraphLfWorldError> {
    match out {
        FutureCvOutput::Joint {
            y_main, y_quality, ..
        } => Ok((y_main, y_quality)),
        FutureCvOutput::ProcessOnly { .. } => Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidConfig,
            field,
            ORIGIN,
            "joint 阶段期望返回 (y_main, y_fcao) 双输出",
        )),
    }
}

fn make_var_map(params: &NamedTensors) -> Result<NamedTensors, GraphLfWorldError> {
    let mut vars = NamedTensors::new();
    for (k, t) in params {
        let var = Var::from_tensor(&t.detach()).map_err(|e| glw_c_err(ORIGIN, k, e))?;
        vars.insert(k.clone(), var.into_inner());
    }
    Ok(vars)
}

fn slice_3d(
    windows: &[Vec<Vec<f32>>],
    indices: &[usize],
    steps: usize,
    channels: usize,
    field: &str,
) -> Result<Tensor, GraphLfWorldError> {
    let cap = checked_mul3(indices.len(), steps, channels, field)?;
    let mut flat = Vec::with_capacity(cap);
    for &i in indices {
        for row in &windows[i] {
            flat.extend_from_slice(&row[..channels]);
        }
    }
    Tensor::from_vec(flat, (indices.len(), steps, channels), &Device::Cpu)
        .map_err(|e| glw_c_err(ORIGIN, field, e))
}

fn slice_2d(
    vecs: &[Vec<f32>],
    indices: &[usize],
    width: usize,
    field: &str,
) -> Result<Tensor, GraphLfWorldError> {
    let cap = checked_mul2(indices.len(), width, field)?;
    let mut flat = Vec::with_capacity(cap);
    for &i in indices {
        flat.extend_from_slice(&vecs[i][..width]);
    }
    Tensor::from_vec(flat, (indices.len(), width), &Device::Cpu)
        .map_err(|e| glw_c_err(ORIGIN, field, e))
}

fn key_updated_weights(params: &NamedTensors) -> Result<Map<String, Value>, GraphLfWorldError> {
    const KEYS: [&str; 4] = [
        "inner.projection_layer.weight",
        "output_head.weight",
        "quality_bias.weight",
        "quality_head.network.4.weight",
    ];
    let mut out = Map::new();
    for key in KEYS {
        let t = params.get(key).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                key,
                ORIGIN,
                "缺少 FutureCVAdapterTimeMixer 关键权重",
            )
        })?;
        out.insert(
            key.to_owned(),
            tensor_to_json(t, ORIGIN, key).map_err(GraphLfWorldError::from)?,
        );
    }
    Ok(out)
}

fn run_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    let cfg = parse_config(inputs, "config")?;
    let cfg_pre = parse_config(inputs, "config_pretrain")?;
    let spec = parse_init_spec(inputs, ORIGIN)?;
    let seed = require_u64(inputs, "init_seed", ORIGIN).map_err(GraphLfWorldError::from)?;

    let x_hist = parse_f32_tensor(
        require_obj_field(inputs, "x_hist", ORIGIN).map_err(GraphLfWorldError::from)?,
        "x_hist",
        ORIGIN,
    )
    .map_err(GraphLfWorldError::from)?;
    let f_cv = parse_f32_tensor(
        require_obj_field(inputs, "future_cv", ORIGIN).map_err(GraphLfWorldError::from)?,
        "future_cv",
        ORIGIN,
    )
    .map_err(GraphLfWorldError::from)?;
    let f_cv_pert = parse_f32_tensor(
        require_obj_field(inputs, "future_cv_perturbed", ORIGIN)
            .map_err(GraphLfWorldError::from)?,
        "future_cv_perturbed",
        ORIGIN,
    )
    .map_err(GraphLfWorldError::from)?;
    let q_ctx = parse_f32_tensor(
        require_obj_field(inputs, "quality_ctx", ORIGIN).map_err(GraphLfWorldError::from)?,
        "quality_ctx",
        ORIGIN,
    )
    .map_err(GraphLfWorldError::from)?;
    let const_hist = parse_f32_tensor(
        require_obj_field(inputs, "const_x_hist", ORIGIN).map_err(GraphLfWorldError::from)?,
        "const_x_hist",
        ORIGIN,
    )
    .map_err(GraphLfWorldError::from)?;
    let const_cv = parse_f32_tensor(
        require_obj_field(inputs, "const_future_cv", ORIGIN).map_err(GraphLfWorldError::from)?,
        "const_future_cv",
        ORIGIN,
    )
    .map_err(GraphLfWorldError::from)?;
    let const_q = parse_f32_tensor(
        require_obj_field(inputs, "const_quality_ctx", ORIGIN).map_err(GraphLfWorldError::from)?,
        "const_quality_ctx",
        ORIGIN,
    )
    .map_err(GraphLfWorldError::from)?;

    let batch = x_hist
        .dim(0)
        .map_err(|e| glw_c_err(ORIGIN, "x_hist", e))?;

    let m = FutureCvAdapterTimeMixer::init(cfg.clone(), &spec, seed)?;
    let yb_zero = Tensor::zeros((batch, cfg.pred_len, cfg.c_out), DType::F32, &Device::Cpu)
        .map_err(|e| glw_c_err(ORIGIN, "y_baseline", e))?;
    let yh_zero = Tensor::zeros((batch, cfg.seq_len, cfg.c_out), DType::F32, &Device::Cpu)
        .map_err(|e| glw_c_err(ORIGIN, "y_history", e))?;
    let yb_hi = Tensor::full(99.0_f32, (batch, cfg.pred_len, cfg.c_out), &Device::Cpu)
        .map_err(|e| glw_c_err(ORIGIN, "y_baseline", e))?;
    let yh_lo = Tensor::full(-77.0_f32, (batch, cfg.seq_len, cfg.c_out), &Device::Cpu)
        .map_err(|e| glw_c_err(ORIGIN, "y_history", e))?;

    let (ym, yf) = expect_joint(
        m.forward(&FutureCvInputs::new(
            &x_hist,
            &q_ctx,
            &f_cv,
            Some(&yb_zero),
            Some(&yh_zero),
        ))?,
        "joint",
    )?;
    let (ym_h, yf_h) = expect_joint(
        m.forward(&FutureCvInputs::new(
            &x_hist,
            &q_ctx,
            &f_cv,
            Some(&yb_hi),
            Some(&yh_lo),
        ))?,
        "joint_hidden",
    )?;
    let (ym_pt, _) = expect_joint(
        m.forward(&FutureCvInputs::new(&x_hist, &q_ctx, &f_cv_pert, None, None))?,
        "perturbed",
    )?;
    let (c_ym, c_yf) = expect_joint(
        m.forward(&FutureCvInputs::new(
            &const_hist,
            &const_q,
            &const_cv,
            None,
            None,
        ))?,
        "const",
    )?;

    let hidden_inv = max_abs_diff(&ym, &ym_h, "hidden_main")? == 0.0
        && max_abs_diff(&yf, &yf_h, "hidden_fcao")? == 0.0;
    let cv_sens = max_abs_diff(&ym, &ym_pt, "cv_sens")? > 1e-4;
    let const_all_finite = tensor_all_finite(&c_ym, ORIGIN, "const_y_main")
        .map_err(GraphLfWorldError::from)?
        && tensor_all_finite(&c_yf, ORIGIN, "const_y_fcao").map_err(GraphLfWorldError::from)?;

    // IndependentQualityHead 零初始化检验
    let m_z = m.with_zero_init_quality_head()?;
    let (_, z_yf) = expect_joint(
        m_z.forward(&FutureCvInputs::new(&x_hist, &q_ctx, &f_cv, None, None))?,
        "zero_init",
    )?;
    let q_zero_ok = tensor_abs_max(&z_yf, "zero_init")? == 0.0;

    // 质量损失梯度不回传至过程主干检验（需绑定可微 Var 以确保真实图反传）
    let vars = make_var_map(&m.named_parameters())?;
    let m_var = m.rebind_vars(&vars)?;
    let (_, q_b) = expect_joint(
        m_var.forward(&FutureCvInputs::new(&x_hist, &q_ctx, &f_cv, None, None))?,
        "quality_grad",
    )?;
    let q_grads = q_b
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| glw_c_err(ORIGIN, "quality_backward", e))?;
    let qh_last_bias = vars.get("quality_head.network.4.bias").ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::IncompatibleCheckpoint,
            "quality_head.network.4.bias",
            ORIGIN,
            "缺少质量头输出偏置参数",
        )
    })?;
    let qh_grad_nonzero = match q_grads.get(qh_last_bias) {
        Some(g) => tensor_abs_sum(g, "quality_head_grad")? > 0.0,
        None => false,
    };
    let mut q_grad_main_zero = qh_grad_nonzero;
    for (k, p) in &vars {
        if k.starts_with("inner.") || k.starts_with("output_head.") || k.starts_with("quality_bias.")
        {
            if let Some(g) = q_grads.get(p) {
                if tensor_abs_sum(g, k)? != 0.0 {
                    q_grad_main_zero = false;
                }
            }
        }
    }

    // future_cv 反向可达检验
    let fcv_var = Var::from_tensor(&f_cv).map_err(|e| glw_c_err(ORIGIN, "fcv_var", e))?;
    let (bm, bq) = expect_joint(
        m.forward(&FutureCvInputs::new(
            &x_hist,
            &q_ctx,
            fcv_var.as_tensor(),
            None,
            None,
        ))?,
        "bwd",
    )?;
    let bwd_grads = bm
        .sum_all()
        .and_then(|a| bq.sum_all().and_then(|b| a.add(&b)))
        .and_then(|s| s.backward())
        .map_err(|e| glw_c_err(ORIGIN, "backward", e))?;
    let bwd_ok = match bwd_grads.get(fcv_var.as_tensor()) {
        Some(g) => {
            tensor_all_finite(g, ORIGIN, "fcv_grad").map_err(GraphLfWorldError::from)?
                && tensor_abs_sum(g, "fcv_grad")? > 0.0
        }
        None => false,
    };

    // process_pretrain 阶段单张量且无 quality_head
    let m_pre = FutureCvAdapterTimeMixer::init(cfg_pre, &spec, seed)?;
    let pre_has_qh = m_pre.has_quality_head();
    let pre_out = m_pre.forward(&FutureCvInputs::new(&x_hist, &q_ctx, &f_cv, None, None))?;
    let pre_single = matches!(pre_out, FutureCvOutput::ProcessOnly { .. });
    let pre_y_main = pre_out.y_main().clone();

    // legacy quality_head 全缺可加载，半缺严格拒绝
    let bufs = m.f32_buffers()?;
    let full_params = m.named_parameters();
    let mut no_qh_params = full_params.clone();
    no_qh_params.retain(|k, _| !k.starts_with(QUALITY_HEAD_PREFIX));
    let m_leg = FutureCvAdapterTimeMixer::from_legacy_compat(
        cfg.clone(),
        &no_qh_params,
        Some(&bufs),
    )?;
    let (leg_ym, leg_yf) = expect_joint(
        m_leg.forward(&FutureCvInputs::new(&x_hist, &q_ctx, &f_cv, None, None))?,
        "legacy",
    )?;
    let legacy_full_missing_ok = max_abs_diff(&ym, &leg_ym, "legacy_main")? == 0.0
        && tensor_abs_max(&leg_yf, "legacy_fcao")? == 0.0;

    let mut part_params = no_qh_params;
    let first_qh_key = "quality_head.network.0.weight";
    let first_qh_val = full_params.get(first_qh_key).ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::IncompatibleCheckpoint,
            first_qh_key,
            ORIGIN,
            "缺少质量头首层权重",
        )
    })?;
    part_params.insert(first_qh_key.to_owned(), first_qh_val.clone());
    let part_err = match FutureCvAdapterTimeMixer::from_legacy_compat(
        cfg.clone(),
        &part_params,
        Some(&bufs),
    ) {
        Err(e) if e.kind == GraphLfWorldErrorKind::IncompatibleCheckpoint => {
            "partial_legacy_quality_head"
        }
        Ok(_) => {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                "quality_head",
                ORIGIN,
                "quality_head 半缺检查点未被拦截",
            ));
        }
        Err(e) => return Err(e),
    };

    // seq_len < pred_len 拒载与 Respond 能力门禁
    let mut cfg_short = cfg.clone();
    cfg_short.seq_len = 4;
    cfg_short.pred_len = 6;
    let m_short = FutureCvAdapterTimeMixer::init(cfg_short, &spec, seed)?;
    let z_xh = Tensor::zeros((1, 4, cfg.n_hist_features), DType::F32, &Device::Cpu)
        .map_err(|e| glw_c_err(ORIGIN, "short_x_hist", e))?;
    let qd = cfg.quality_dim(ORIGIN)?;
    let z_q = Tensor::zeros((1, qd), DType::F32, &Device::Cpu)
        .map_err(|e| glw_c_err(ORIGIN, "short_quality_ctx", e))?;
    let z_fcv = Tensor::zeros((1, 6, cfg.n_future_cv_features), DType::F32, &Device::Cpu)
        .map_err(|e| glw_c_err(ORIGIN, "short_future_cv", e))?;
    let short_inputs = FutureCvInputs::new(&z_xh, &z_q, &z_fcv, None, None);
    let short_err = match m_short.forward(&short_inputs) {
        Err(e) if e.kind == GraphLfWorldErrorKind::InvalidInput && e.field == "seq_len" => {
            "seq_len_lt_pred_len"
        }
        Ok(_) => {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "seq_len",
                ORIGIN,
                "seq_len < pred_len 未被拦截",
            ));
        }
        Err(e) => return Err(e),
    };

    let resp_handle = m.require_respond().map_err(GraphLfWorldError::from)?;
    let (resp_ym, resp_yf) = expect_joint(
        resp_handle
            .respond_forward(&FutureCvInputs::new(&x_hist, &q_ctx, &f_cv, None, None))
            .map_err(GraphLfWorldError::from)?,
        "respond_forward",
    )?;
    let resp_matches = max_abs_diff(&ym, &resp_ym, "respond_main")? == 0.0
        && max_abs_diff(&yf, &resp_yf, "respond_fcao")? == 0.0;
    let respond_eligible = cv_sens && m.can_respond() && resp_matches;
    let non_responsive_rejected = !m_short.can_respond()
        && matches!(
            m_short.require_respond(),
            Err(e) if e.kind == FutureCvErrorKind::UnsupportedCapability
        )
        && matches!(
            m_short.respond_forward(&short_inputs),
            Err(e) if e.kind == FutureCvErrorKind::UnsupportedCapability
        );

    Ok(json!({
        "compute_layer": "native_pytorch_cpu",
        "cuda_fast_path_used": false,
        "mamba_ssm_used": false,
        "backward_reachable": bwd_ok,
        "const_all_finite": const_all_finite,
        "joint_y_main": tensor_to_json(&ym, ORIGIN, "joint_y_main").map_err(GraphLfWorldError::from)?,
        "joint_y_fcao": tensor_to_json(&yf, ORIGIN, "joint_y_fcao").map_err(GraphLfWorldError::from)?,
        "pretrain_y_main": tensor_to_json(&pre_y_main, ORIGIN, "pretrain_y_main").map_err(GraphLfWorldError::from)?,
        "pretrain_returns_single": pre_single,
        "pretrain_has_quality_head": pre_has_qh,
        "perturbed_y_main": tensor_to_json(&ym_pt, ORIGIN, "perturbed_y_main").map_err(GraphLfWorldError::from)?,
        "future_cv_sensitive": cv_sens,
        "hidden_future_invariant": hidden_inv,
        "quality_head_zero_init": q_zero_ok,
        "quality_grad_to_main_zero": q_grad_main_zero,
        "legacy_full_missing_ok": legacy_full_missing_ok,
        "legacy_partial_missing_error": part_err,
        "short_seq_error": short_err,
        "respond_eligible": respond_eligible,
        "non_responsive_rejected": non_responsive_rejected,
        "const_y_main": tensor_to_json(&c_ym, ORIGIN, "const_y_main").map_err(GraphLfWorldError::from)?,
        "const_y_fcao": tensor_to_json(&c_yf, ORIGIN, "const_y_fcao").map_err(GraphLfWorldError::from)?,
    }))
}

fn run_train(inputs: &Value, ctx: &RunContext) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    let opt_name = require_str(inputs, "optimizer", ORIGIN).map_err(GraphLfWorldError::from)?;
    if opt_name != "adam" {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidConfig,
            "optimizer",
            ORIGIN,
            "仅支持 adam 优化器",
        ));
    }
    let cfg = parse_config(inputs, "config")?;
    cfg.validate(ORIGIN)?;
    if cfg.stage()?.is_process_pretrain() {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidConfig,
            "world_model_stage",
            ORIGIN,
            "联合训练分支要求 joint 阶段配置",
        ));
    }
    let spec = parse_init_spec(inputs, ORIGIN)?;
    let seed = require_u64(inputs, "init_seed", ORIGIN).map_err(GraphLfWorldError::from)?;
    let values = parse_f64_vec(inputs, "values", ORIGIN).map_err(GraphLfWorldError::from)?;
    let train_end = require_usize(inputs, "train_end", ORIGIN).map_err(GraphLfWorldError::from)?;
    let train_idx = parse_usize_vec(inputs, "train_idx", ORIGIN).map_err(GraphLfWorldError::from)?;
    let val_idx = parse_usize_vec(inputs, "val_idx", ORIGIN).map_err(GraphLfWorldError::from)?;
    let test_idx = parse_usize_vec(inputs, "test_idx", ORIGIN).map_err(GraphLfWorldError::from)?;
    let batch_size = require_usize(inputs, "batch_size", ORIGIN).map_err(GraphLfWorldError::from)?;
    let epochs = require_usize(inputs, "epochs", ORIGIN).map_err(GraphLfWorldError::from)?;
    let lr = require_f64(inputs, "lr", ORIGIN).map_err(GraphLfWorldError::from)?;
    let window_seed_offset =
        require_f64(inputs, "window_seed_offset", ORIGIN).map_err(GraphLfWorldError::from)?;
    let missing_key =
        require_str(inputs, "missing_key", ORIGIN).map_err(GraphLfWorldError::from)?;

    if epochs == 0 || batch_size == 0 {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "train",
            ORIGIN,
            "epochs 与 batch_size 须为正整数",
        ));
    }
    if cfg.seq_len < cfg.pred_len {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "seq_len",
            ORIGIN,
            "FutureCVAdapterTimeMixer 训练要求 seq_len 不小于 pred_len",
        ));
    }

    let nh = cfg.n_hist_features;
    let ncv = cfg.n_future_cv_features;
    let nq = cfg.quality_dim(ORIGIN)?;
    let cout = cfg.c_out;
    let combined = cfg.combined_in_dim(ORIGIN)?;
    if cout > combined {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidConfig,
            "c_out",
            ORIGIN,
            "输出通道数超过合成窗口通道宽",
        ));
    }

    let (mean, scale, norm) =
        make_norm_series(&values, train_end, ORIGIN).map_err(GraphLfWorldError::from)?;
    let (xs_full, ys_full) =
        build_windows(&norm, cfg.seq_len, cfg.pred_len, combined, window_seed_offset);
    let win_count = xs_full.len();
    check_indices(&train_idx, win_count, "train_idx")?;
    check_indices(&val_idx, win_count, "val_idx")?;
    check_indices(&test_idx, win_count, "test_idx")?;

    let mut xs = Vec::with_capacity(win_count);
    let mut fcvs = Vec::with_capacity(win_count);
    let mut qctxs = Vec::with_capacity(win_count);
    let mut ys_main = Vec::with_capacity(win_count);
    let mut ys_qual = Vec::with_capacity(win_count);
    let fcv_start = cfg.seq_len - cfg.pred_len;
    for (xw, yw) in xs_full.iter().zip(ys_full.iter()) {
        let hist_w: Vec<Vec<f32>> = xw.iter().map(|r| r[..nh].to_vec()).collect();
        let fcv_w: Vec<Vec<f32>> = xw[fcv_start..]
            .iter()
            .map(|r| r[nh..nh + ncv].to_vec())
            .collect();
        let q_vec = build_lf_from_window(&hist_w, nq);
        let ym_w: Vec<Vec<f32>> = yw.iter().map(|r| r[..cout].to_vec()).collect();
        let yq_w: Vec<Vec<f32>> = yw
            .iter()
            .map(|r| vec![((r[0] as f64) * 0.4 + 0.05) as f32])
            .collect();
        xs.push(hist_w);
        fcvs.push(fcv_w);
        qctxs.push(q_vec);
        ys_main.push(ym_w);
        ys_qual.push(yq_w);
    }

    let init_model = FutureCvAdapterTimeMixer::init(cfg.clone(), &spec, seed)?;
    let init_sha = init_model.weights_sha256()?;
    let init_params = init_model.named_parameters();
    let init_bufs = init_model.f32_buffers()?;
    let mut opt = AdamOptimizer::new(&init_params, lr, ORIGIN).map_err(GraphLfWorldError::from)?;

    let mut batch_losses = Vec::new();
    let mut batch_main_losses = Vec::new();
    let mut batch_qual_losses = Vec::new();
    let mut first_md = None;
    let mut first_qp = None;
    let mut input_gradient = None;
    let mut lf_input_gradient = None;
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
    let mut best_params = opt.snapshot_map(ORIGIN).map_err(GraphLfWorldError::from)?;

    for epoch in 1..=epochs {
        ctx.check().map_err(GraphLfWorldError::from)?;
        for chunk in train_idx.chunks(batch_size) {
            ctx.check().map_err(GraphLfWorldError::from)?;
            let bxh_raw = slice_3d(&xs, chunk, cfg.seq_len, nh, "batch_x_hist")?;
            let bfcv_raw = slice_3d(&fcvs, chunk, cfg.pred_len, ncv, "batch_future_cv")?;
            let bq = slice_2d(&qctxs, chunk, nq, "batch_quality_ctx")?;
            let bym = slice_3d(&ys_main, chunk, cfg.pred_len, cout, "batch_y_main")?;
            let byq = slice_3d(&ys_qual, chunk, cfg.pred_len, 1, "batch_y_qual")?;

            let model = init_model.rebind_vars(&opt.params_map())?;
            let is_first = first_md.is_none();
            let bxh_var = if is_first {
                Some(Var::from_tensor(&bxh_raw).map_err(|e| glw_c_err(ORIGIN, "bxh_var", e))?)
            } else {
                None
            };
            let bfcv_var = if is_first {
                Some(Var::from_tensor(&bfcv_raw).map_err(|e| glw_c_err(ORIGIN, "bfcv_var", e))?)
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

            let (ym, yf) = expect_joint(
                model.forward(&FutureCvInputs::new(&bxh_in, &bq, &bfcv_in, None, None))?,
                "train_step",
            )?;
            let lm = mse_loss(&ym, &bym, ORIGIN).map_err(GraphLfWorldError::from)?;
            let lq = mse_loss(&yf, &byq, ORIGIN).map_err(GraphLfWorldError::from)?;
            let loss = lm.add(&lq).map_err(|e| glw_c_err(ORIGIN, "loss_add", e))?;

            let lm_val = lm
                .to_scalar::<f32>()
                .map_err(|e| glw_c_err(ORIGIN, "main_loss", e))? as f64;
            let lq_val = lq
                .to_scalar::<f32>()
                .map_err(|e| glw_c_err(ORIGIN, "qual_loss", e))? as f64;
            let loss_val = loss
                .to_scalar::<f32>()
                .map_err(|e| glw_c_err(ORIGIN, "loss", e))? as f64;
            if !lm_val.is_finite() || !lq_val.is_finite() || !loss_val.is_finite() {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::Tensor,
                    "loss",
                    ORIGIN,
                    "训练损失含非有限值",
                ));
            }

            let grads = loss
                .backward()
                .map_err(|e| glw_c_err(ORIGIN, "backward", e))?;
            batch_main_losses.push(lm_val);
            batch_qual_losses.push(lq_val);
            batch_losses.push(loss_val);

            if is_first {
                first_md = Some(
                    tensor_to_json(&ym, ORIGIN, "first_main_pred")
                        .map_err(GraphLfWorldError::from)?,
                );
                first_qp = Some(
                    tensor_to_json(&yf, ORIGIN, "first_quality_pred")
                        .map_err(GraphLfWorldError::from)?,
                );
                if let Some(v) = &bxh_var {
                    let ig = grads.get(v.as_tensor()).ok_or_else(|| {
                        GraphLfWorldError::new(
                            GraphLfWorldErrorKind::Tensor,
                            "input_gradient",
                            ORIGIN,
                            "首步反传缺少 x_hist 输入梯度",
                        )
                    })?;
                    input_gradient = Some(
                        tensor_to_json(ig, ORIGIN, "input_gradient")
                            .map_err(GraphLfWorldError::from)?,
                    );
                }
                if let Some(v) = &bfcv_var {
                    let fg = grads.get(v.as_tensor()).ok_or_else(|| {
                        GraphLfWorldError::new(
                            GraphLfWorldErrorKind::Tensor,
                            "lf_input_gradient",
                            ORIGIN,
                            "首步反传缺少 future_cv 输入梯度",
                        )
                    })?;
                    lf_input_gradient = Some(
                        tensor_to_json(fg, ORIGIN, "lf_input_gradient")
                            .map_err(GraphLfWorldError::from)?,
                    );
                }
                first_grad_l2 = Some(Value::Object(
                    opt.grad_l2_map(&grads, ORIGIN)
                        .map_err(GraphLfWorldError::from)?,
                ));
                opt.step(&grads, ORIGIN).map_err(GraphLfWorldError::from)?;
                first_updated_l2 = Some(Value::Object(
                    opt.param_l2_map(ORIGIN).map_err(GraphLfWorldError::from)?,
                ));
                let snap = opt.snapshot_map(ORIGIN).map_err(GraphLfWorldError::from)?;
                key_w = Some(Value::Object(key_updated_weights(&snap)?));
            } else {
                opt.step(&grads, ORIGIN).map_err(GraphLfWorldError::from)?;
            }
        }

        let vxh = slice_3d(&xs, &val_idx, cfg.seq_len, nh, "val_x_hist")?;
        let vfcv = slice_3d(&fcvs, &val_idx, cfg.pred_len, ncv, "val_future_cv")?;
        let vq = slice_2d(&qctxs, &val_idx, nq, "val_quality_ctx")?;
        let vym = slice_3d(&ys_main, &val_idx, cfg.pred_len, cout, "val_y_main")?
            .affine(scale, mean)
            .map_err(|e| glw_c_err(ORIGIN, "val_y_main", e))?;
        let vyq = slice_3d(&ys_qual, &val_idx, cfg.pred_len, 1, "val_y_qual")?
            .affine(scale, mean)
            .map_err(|e| glw_c_err(ORIGIN, "val_y_qual", e))?;
        let snap = opt.snapshot_map(ORIGIN).map_err(GraphLfWorldError::from)?;
        let val_model = FutureCvAdapterTimeMixer::from_named(cfg.clone(), &snap, Some(&init_bufs))?;
        let (vmp_raw, vfp_raw) = expect_joint(
            val_model.forward(&FutureCvInputs::new(&vxh, &vq, &vfcv, None, None))?,
            "val_forward",
        )?;
        let vmp = vmp_raw
            .affine(scale, mean)
            .map_err(|e| glw_c_err(ORIGIN, "val_main_pred", e))?;
        let vfp = vfp_raw
            .affine(scale, mean)
            .map_err(|e| glw_c_err(ORIGIN, "val_qual_pred", e))?;
        let (mm, mr) = mae_rmse_f64(&vmp, &vym, ORIGIN).map_err(GraphLfWorldError::from)?;
        let (qm, qr) = mae_rmse_f64(&vfp, &vyq, ORIGIN).map_err(GraphLfWorldError::from)?;
        let tot_r = mr + qr;
        val_main_maes.push(mm);
        val_main_rmses.push(mr);
        val_qual_maes.push(qm);
        val_qual_rmses.push(qr);
        val_total_rmses.push(tot_r);
        if tot_r < best_rmse {
            best_rmse = tot_r;
            selected_epoch = epoch;
            best_params = snap;
        }
    }

    let best_model =
        FutureCvAdapterTimeMixer::from_named(cfg.clone(), &best_params, Some(&init_bufs))?;
    let txh = slice_3d(&xs, &test_idx, cfg.seq_len, nh, "test_x_hist")?;
    let tfcv = slice_3d(&fcvs, &test_idx, cfg.pred_len, ncv, "test_future_cv")?;
    let tq = slice_2d(&qctxs, &test_idx, nq, "test_quality_ctx")?;
    let tym = slice_3d(&ys_main, &test_idx, cfg.pred_len, cout, "test_y_main")?
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ORIGIN, "test_y_main", e))?;
    let tyq = slice_3d(&ys_qual, &test_idx, cfg.pred_len, 1, "test_y_qual")?
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ORIGIN, "test_y_qual", e))?;

    let (tmp_raw, tfp_raw) = expect_joint(
        best_model.forward(&FutureCvInputs::new(&txh, &tq, &tfcv, None, None))?,
        "test_forward",
    )?;
    let tmp = tmp_raw
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ORIGIN, "test_main_pred", e))?;
    let tfp = tfp_raw
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ORIGIN, "test_qual_pred", e))?;
    let (tmm, tmr) = mae_rmse_f64(&tmp, &tym, ORIGIN).map_err(GraphLfWorldError::from)?;
    let (tqm, tqr) = mae_rmse_f64(&tfp, &tyq, ORIGIN).map_err(GraphLfWorldError::from)?;

    let st_bytes = best_model.encode_safetensors()?;
    let reloaded = FutureCvAdapterTimeMixer::decode_from_safetensors(cfg.clone(), &st_bytes)?;
    let (rmp_raw, rfp_raw) = expect_joint(
        reloaded.forward(&FutureCvInputs::new(&txh, &tq, &tfcv, None, None))?,
        "reloaded_forward",
    )?;
    let rmp = rmp_raw
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ORIGIN, "reloaded_test_main_pred", e))?;
    let rfp = rfp_raw
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ORIGIN, "reloaded_test_quality_pred", e))?;

    let mut bad_params = best_params;
    let mut bad_bufs = init_bufs;
    let removed_p = bad_params.remove(missing_key).is_some();
    let removed_b = bad_bufs.remove(missing_key).is_some();
    if !removed_p && !removed_b {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "missing_key",
            ORIGIN,
            "missing_key 不存在于模型状态字典",
        ));
    }
    let missing_key_error =
        match FutureCvAdapterTimeMixer::from_named(cfg, &bad_params, Some(&bad_bufs)) {
            Err(e) if e.kind == GraphLfWorldErrorKind::IncompatibleCheckpoint => "missing_key",
            Ok(_) => {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    "missing_key",
                    ORIGIN,
                    "缺失关键权重未被严格加载拦截",
                ));
            }
            Err(e) => return Err(e),
        };

    let first_md = first_md.ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "train_idx",
            ORIGIN,
            "训练未执行任何批次",
        )
    })?;
    let first_qp = first_qp.ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            "first_quality_pred",
            ORIGIN,
            "缺少首步质量预测输出",
        )
    })?;
    let input_gradient = input_gradient.ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            "input_gradient",
            ORIGIN,
            "缺少首步 x_hist 输入梯度",
        )
    })?;
    let lf_input_gradient = lf_input_gradient.ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            "lf_input_gradient",
            ORIGIN,
            "缺少首步 future_cv 输入梯度",
        )
    })?;
    let first_grad_l2 = first_grad_l2.ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            "first_grad_l2",
            ORIGIN,
            "缺少首步梯度范数",
        )
    })?;
    let first_updated_l2 = first_updated_l2.ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            "first_updated_l2",
            ORIGIN,
            "缺少首步更新后参数范数",
        )
    })?;
    let key_w = key_w.ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            "key_updated_weights",
            ORIGIN,
            "缺少首步关键权重快照",
        )
    })?;

    Ok(json!({
        "mean": mean,
        "scale": scale,
        "initial_weights_sha256": init_sha,
        "input_backward": "ok",
        "batch_losses": batch_losses,
        "batch_main_losses": batch_main_losses,
        "batch_quality_losses": batch_qual_losses,
        "first_main_part": first_md.clone(),
        "first_main_pred": first_md,
        "first_quality_pred": first_qp,
        "input_gradient": input_gradient,
        "lf_input_gradient": lf_input_gradient,
        "first_grad_l2": first_grad_l2,
        "first_updated_l2": first_updated_l2,
        "key_updated_weights": key_w,
        "selected_epoch": selected_epoch,
        "val_main_maes": val_main_maes,
        "val_main_rmses": val_main_rmses,
        "val_quality_maes": val_qual_maes,
        "val_quality_rmses": val_qual_rmses,
        "val_total_rmses": val_total_rmses,
        "test_main_pred": tensor_to_json(&tmp, ORIGIN, "test_main_pred").map_err(GraphLfWorldError::from)?,
        "test_quality_pred": tensor_to_json(&tfp, ORIGIN, "test_quality_pred").map_err(GraphLfWorldError::from)?,
        "test_main_mae": tmm,
        "test_main_rmse": tmr,
        "test_quality_mae": tqm,
        "test_quality_rmse": tqr,
        "reloaded_test_main_pred": tensor_to_json(&rmp, ORIGIN, "reloaded_test_main_pred").map_err(GraphLfWorldError::from)?,
        "reloaded_test_quality_pred": tensor_to_json(&rfp, ORIGIN, "reloaded_test_quality_pred").map_err(GraphLfWorldError::from)?,
        "missing_key_error": missing_key_error,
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
            ORIGIN,
            "不支持的 FutureCVAdapterTimeMixer 参考分支",
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::path::Path;

    use candle_core::{DType, Device, Tensor};
    use its_core::RunContext;
    use its_models::future_cv::{FutureCvErrorKind, FutureCvInputs, FutureCvOutput, Respond};
    use its_models::graph_lf_world::fcv_timemixer::{
        FutureCvAdapterTimeMixer, FutureCvAdapterTimeMixerConfig,
    };
    use its_models::graph_lf_world::{
        FUTURE_CV_ADAPTER_TIMEMIXER_ID, GraphLfWorldErrorKind, GraphLfWorldModel, InitSpec,
    };
    use serde_json::{Value, json};

    use super::run_branch;

    fn load_json(rel: &str) -> Result<Value, String> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(rel);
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
                    let av = a
                        .get(k)
                        .ok_or_else(|| format!("{path}.{k}: 缺少键"))?;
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
    fn fcv_timemixer_matches_frozen_reference_25_and_rules_cpu8() -> Result<(), String> {
        let ref_doc = load_json("evidence/references/25.json")?;
        let rules_doc = load_json("evidence/rules/4.0.1-cpu-8.json")?;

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
            if rule["id"].as_str() != Some(FUTURE_CV_ADAPTER_TIMEMIXER_ID) {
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

        let item = ref_doc["items"][FUTURE_CV_ADAPTER_TIMEMIXER_ID]
            .as_object()
            .ok_or_else(|| "25.json 缺少 FutureCVAdapterTimeMixer 条目".to_owned())?;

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
                .ok_or_else(|| format!("25.json 缺少分支 {branch}"))?;
            let inputs = &case["inputs"];
            let expected_outputs = case["outputs"]
                .as_object()
                .ok_or_else(|| format!("{branch}.outputs 非对象"))?;

            let actual_val = run_branch(branch, inputs, &ctx)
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
    fn fcv_timemixer_config_buffers_safetensors_and_respond_contracts() -> Result<(), String> {
        let cfg: FutureCvAdapterTimeMixerConfig = serde_json::from_value(json!({
            "seq_len": 12,
            "pred_len": 4,
            "n_hist_features": 2,
            "n_future_cv_features": 1,
            "n_process_context_features": 2,
            "c_out": 1,
            "d_model": 8,
            "d_ff": 16,
            "e_layers": 1,
            "down_sampling_window": 2,
            "down_sampling_layers": 1,
            "down_sampling_method": "avg",
            "decomp_method": "moving_avg",
            "moving_avg": 3,
            "use_norm": 1,
            "channel_independence": 0,
            "embed": "fixed",
            "freq": "t",
            "dropout": 0.0,
            "world_model_stage": "process_pretrain"
        }))
        .map_err(|e| format!("process_pretrain 配置解析失败: {e}"))?;

        let spec = InitSpec::default();
        let m_pre = FutureCvAdapterTimeMixer::init(cfg.clone(), &spec, 401)
            .map_err(|e| e.to_string())?;
        assert!(!m_pre.has_quality_head());
        let p_keys: BTreeSet<String> = m_pre.named_parameters().keys().cloned().collect();
        let b_keys: BTreeSet<String> = m_pre
            .f32_buffers()
            .map_err(|e| e.to_string())?
            .keys()
            .cloned()
            .collect();
        assert!(p_keys.is_disjoint(&b_keys));
        assert!(!p_keys.iter().any(|k| k.starts_with("quality_head.")));
        assert!(!p_keys.iter().any(|k| k.contains("position_embedding")));
        assert!(!p_keys.iter().any(|k| k.contains("temporal_embedding")));
        assert_eq!(b_keys.len(), 6);
        assert!(b_keys.contains("inner.enc_embedding.position_embedding.pe"));
        assert!(
            b_keys.contains("inner.enc_embedding.temporal_embedding.minute_embed.emb.weight")
        );

        let xh = Tensor::zeros((1, 12, 2), DType::F32, &Device::Cpu).map_err(|e| e.to_string())?;
        let fcv = Tensor::ones((1, 4, 1), DType::F32, &Device::Cpu).map_err(|e| e.to_string())?;
        let qc = Tensor::zeros((1, 2), DType::F32, &Device::Cpu).map_err(|e| e.to_string())?;
        let out = m_pre
            .respond_forward(&FutureCvInputs::new(&xh, &qc, &fcv, None, None))
            .map_err(|e| e.to_string())?;
        assert!(matches!(out, FutureCvOutput::ProcessOnly { .. }));

        // safetensors 往返一致与 config_json 往返
        let bytes = m_pre.to_safetensors_bytes().map_err(|e| e.to_string())?;
        let reloaded = FutureCvAdapterTimeMixer::from_safetensors_bytes(cfg.clone(), &bytes)
            .map_err(|e| e.to_string())?;
        assert_eq!(
            m_pre.weights_sha256().map_err(|e| e.to_string())?,
            reloaded.weights_sha256().map_err(|e| e.to_string())?
        );
        let cfg_rt: FutureCvAdapterTimeMixerConfig =
            serde_json::from_value(m_pre.config_json().map_err(|e| e.to_string())?)
                .map_err(|e| format!("config_json 反序列化失败: {e}"))?;
        assert_eq!(cfg_rt, cfg);

        // strict from_named 拒绝缺失冻结缓冲与 joint 全缺 quality_head（无静默降级）
        let mut bad_bufs = m_pre.f32_buffers().map_err(|e| e.to_string())?;
        bad_bufs.remove("inner.enc_embedding.position_embedding.pe");
        let buf_err = FutureCvAdapterTimeMixer::from_named(
            cfg.clone(),
            &m_pre.named_parameters(),
            Some(&bad_bufs),
        )
        .err()
        .ok_or_else(|| "缺少 pe 缓冲应被 from_named 拒绝".to_owned())?;
        assert_eq!(buf_err.kind, GraphLfWorldErrorKind::IncompatibleCheckpoint);

        let mut joint_cfg = cfg.clone();
        joint_cfg.world_model_stage = "joint".to_owned();
        let strict_no_qh = FutureCvAdapterTimeMixer::from_named(
            joint_cfg.clone(),
            &m_pre.named_parameters(),
            Some(&m_pre.f32_buffers().map_err(|e| e.to_string())?),
        )
        .err()
        .ok_or_else(|| "strict from_named 应拒绝全缺 quality_head".to_owned())?;
        assert_eq!(
            strict_no_qh.kind,
            GraphLfWorldErrorKind::IncompatibleCheckpoint
        );

        // seq_len == pred_len (pad_steps == 0) 与 channel_independence=1 / embed=timeF 前向可达
        let mut eq_cfg = joint_cfg;
        eq_cfg.seq_len = 4;
        eq_cfg.pred_len = 4;
        eq_cfg.channel_independence = 1;
        eq_cfg.embed = "timeF".to_owned();
        let m_eq = FutureCvAdapterTimeMixer::init(eq_cfg, &spec, 401)
            .map_err(|e| e.to_string())?;
        assert!(m_eq.can_respond());
        let eq_bufs = m_eq.f32_buffers().map_err(|e| e.to_string())?;
        assert_eq!(eq_bufs.len(), 1);
        let xh4 = Tensor::zeros((1, 4, 2), DType::F32, &Device::Cpu).map_err(|e| e.to_string())?;
        let eq_out = m_eq
            .respond_forward(&FutureCvInputs::new(&xh4, &qc, &fcv, None, None))
            .map_err(|e| e.to_string())?;
        assert!(matches!(eq_out, FutureCvOutput::Joint { .. }));
        assert_eq!(eq_out.y_main().dims(), &[1, 4, 1]);

        // 未知字段拒绝
        let bad_cfg: Result<FutureCvAdapterTimeMixerConfig, _> = serde_json::from_value(json!({
            "seq_len": 12,
            "pred_len": 4,
            "n_hist_features": 2,
            "n_future_cv_features": 1,
            "n_quality_features": 2,
            "c_out": 1,
            "unknown_extra": true
        }));
        assert!(bad_cfg.is_err());

        // 非预测任务拒绝
        let mut bad_task = cfg.clone();
        bad_task.task_name = "classification".to_owned();
        let err = FutureCvAdapterTimeMixer::init(bad_task, &spec, 401)
            .err()
            .ok_or_else(|| "classification 任务应被拒绝".to_owned())?;
        assert_eq!(err.kind, GraphLfWorldErrorKind::UnsupportedTask);

        // 非响应配置（seq_len < pred_len）被 Respond 拒绝
        let mut short_cfg = cfg;
        short_cfg.seq_len = 4;
        short_cfg.pred_len = 6;
        let m_short = FutureCvAdapterTimeMixer::init(short_cfg, &spec, 401)
            .map_err(|e| e.to_string())?;
        assert!(!m_short.can_respond());
        let r_err = m_short
            .require_respond()
            .err()
            .ok_or_else(|| "非响应配置应被 require_respond 拒绝".to_owned())?;
        assert_eq!(r_err.kind, FutureCvErrorKind::UnsupportedCapability);

        // 未知分支拒载
        let ctx = RunContext::new(64 << 20, None);
        let b_err = run_branch("unknown_branch", &json!({}), &ctx)
            .err()
            .ok_or_else(|| "未知分支应拒载".to_owned())?;
        assert_eq!(b_err.kind, GraphLfWorldErrorKind::InvalidInput);
        Ok(())
    }
}
