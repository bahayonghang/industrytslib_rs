//! #20 候选响应模型、适配器与双输入训练（`direct:training:dual_input`）JSON 参考分派入口。

use std::collections::BTreeMap;

use candle_core::{DType, Device, Tensor, Var};
use its_core::RunContext;
use its_models::future_cv::{
    Buffers, FUTURE_CV_ADAPTER_ITRANSFORMER_ID, FUTURE_CV_ADAPTER_PATCHTST_ID,
    FUTURE_CV_GRU_CONCAT_ID, FutureCvConfig, FutureCvError, FutureCvErrorKind, FutureCvInputs,
    FutureCvModel, FutureCvOutput, Named, PositionSpec, build_adapter_inner_inputs,
};
use serde_json::{Map, Value, json};

use super::{
    DUAL_INPUT_TRAINER_ID, DualLossConfig, DualResumeCheckpoint, QualityLossType,
    QualitySupervisionMode, SgdMomentum, SplitMix64Rng, StepLr, TaskWeightingMode,
    clip_grad_norm_l2, combine_loss_components, compute_quality_loss, main_task_loss,
    pooled_masked_mse, run_masked_train_step, smoothness_loss, strict_resume_validate,
    validate_non_empty_val_mask,
};

fn req_err(field: &str, reason: impl Into<String>) -> FutureCvError {
    FutureCvError::new(
        FutureCvErrorKind::InvalidInput,
        field,
        "future_cv_reference",
        reason,
    )
}

fn j_err(e: serde_json::Error) -> FutureCvError {
    req_err("request", e.to_string())
}

fn req<'a>(v: &'a Value, k: &str) -> Result<&'a Value, FutureCvError> {
    v.get(k).ok_or_else(|| req_err(k, format!("缺少字段：{k}")))
}

fn json_shape(v: &Value) -> Vec<usize> {
    let mut shape = Vec::new();
    let mut cur = v;
    while let Some(arr) = cur.as_array() {
        shape.push(arr.len());
        if let Some(first) = arr.first() {
            cur = first;
        } else {
            break;
        }
    }
    shape
}

fn json_flatten_f32(v: &Value, out: &mut Vec<f32>) -> Result<(), FutureCvError> {
    match v {
        Value::Number(n) => {
            let x = n.as_f64().ok_or_else(|| req_err("tensor", "非数值"))? as f32;
            out.push(x);
            Ok(())
        }
        Value::Array(arr) => {
            for item in arr {
                json_flatten_f32(item, out)?;
            }
            Ok(())
        }
        _ => Err(req_err("tensor", "张量元素须为数字或数组")),
    }
}

fn parse_tensor(v: &Value, field: &str) -> Result<Tensor, FutureCvError> {
    let shape = json_shape(v);
    let mut data = Vec::new();
    json_flatten_f32(v, &mut data)?;
    Tensor::from_vec(data, shape.as_slice(), &Device::Cpu)
        .map_err(|e| req_err(field, e.to_string()))
}

fn parse_named(v: &Value, field: &str) -> Result<Named, FutureCvError> {
    let obj = v.as_object().ok_or_else(|| req_err(field, "须为对象"))?;
    let mut out = Named::new();
    for (k, val) in obj {
        out.insert(k.clone(), parse_tensor(val, k)?);
    }
    Ok(out)
}

fn parse_buffers(v: Option<&Value>) -> Result<Buffers, FutureCvError> {
    let mut out = Buffers::default();
    let Some(val) = v else { return Ok(out) };
    let obj = val
        .as_object()
        .ok_or_else(|| req_err("buffers", "须为对象"))?;
    for (k, item) in obj {
        if let Some(i) = item.as_i64() {
            out.ints.insert(k.clone(), i);
        } else if item.is_array() {
            out.floats.insert(k.clone(), parse_tensor(item, k)?);
        } else {
            return Err(req_err(k, "不支持的缓冲区类型"));
        }
    }
    Ok(out)
}

fn parse_positions(v: Option<&Value>) -> Result<BTreeMap<String, PositionSpec>, FutureCvError> {
    let mut out = BTreeMap::new();
    let Some(val) = v else { return Ok(out) };
    let obj = val
        .as_object()
        .ok_or_else(|| req_err("positions", "须为对象"))?;
    for (k, item) in obj {
        let shape: Vec<usize> =
            serde_json::from_value(req(item, "shape")?.clone()).map_err(j_err)?;
        let prefix: Vec<Vec<Vec<f32>>> =
            serde_json::from_value(req(item, "prefix")?.clone()).map_err(j_err)?;
        out.insert(k.clone(), PositionSpec { shape, prefix });
    }
    Ok(out)
}

fn tensor_to_json(t: &Tensor) -> Result<Value, FutureCvError> {
    let c = t
        .detach()
        .contiguous()
        .map_err(|e| req_err("tensor", e.to_string()))?;
    match c.rank() {
        0 => Ok(json!(
            c.to_scalar::<f32>()
                .map_err(|e| req_err("tensor", e.to_string()))?
        )),
        1 => Ok(json!(
            c.to_vec1::<f32>()
                .map_err(|e| req_err("tensor", e.to_string()))?
        )),
        2 => Ok(json!(
            c.to_vec2::<f32>()
                .map_err(|e| req_err("tensor", e.to_string()))?
        )),
        3 => Ok(json!(
            c.to_vec3::<f32>()
                .map_err(|e| req_err("tensor", e.to_string()))?
        )),
        r => Err(req_err("tensor", format!("不支持的张量秩：{r}"))),
    }
}

fn named_to_json(map: &Named) -> Result<Value, FutureCvError> {
    let mut out = Map::new();
    for (k, v) in map {
        out.insert(k.clone(), tensor_to_json(v)?);
    }
    Ok(Value::Object(out))
}

fn buffers_to_json(bufs: &Buffers) -> Result<Value, FutureCvError> {
    let mut out = Map::new();
    for (k, v) in &bufs.floats {
        out.insert(k.clone(), tensor_to_json(v)?);
    }
    for (k, &v) in &bufs.ints {
        out.insert(k.clone(), json!(v));
    }
    Ok(Value::Object(out))
}

fn max_abs_tensor(t: &Tensor) -> Result<f32, FutureCvError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|x| x.flatten_all())
        .and_then(|x| x.to_vec1::<f32>())
        .map_err(|e| req_err("tensor", e.to_string()))?;
    Ok(vals.into_iter().map(f32::abs).fold(0.0_f32, f32::max))
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32, FutureCvError> {
    let d = a.sub(b).map_err(|e| req_err("tensor", e.to_string()))?;
    max_abs_tensor(&d)
}

fn mse_mean(a: &Tensor, b: &Tensor) -> Result<Tensor, FutureCvError> {
    a.sub(b)
        .and_then(|d| d.sqr())
        .and_then(|s| s.mean_all())
        .map_err(|e| req_err("mse", e.to_string()))
}

fn slice_batch(t: &Tensor, start: usize, len: usize) -> Result<Tensor, FutureCvError> {
    t.narrow(0, start, len)
        .and_then(|x| x.contiguous())
        .map_err(|e| req_err("slice", e.to_string()))
}

fn gather_indices(t: &Tensor, indices: &[usize]) -> Result<Tensor, FutureCvError> {
    let idx: Vec<u32> = indices.iter().map(|&i| i as u32).collect();
    let idx_t = Tensor::from_vec(idx, (indices.len(),), &Device::Cpu)
        .map_err(|e| req_err("gather", e.to_string()))?;
    t.index_select(&idx_t, 0)
        .and_then(|x| x.contiguous())
        .map_err(|e| req_err("gather", e.to_string()))
}

fn parse_config(v: &Value) -> Result<FutureCvConfig, FutureCvError> {
    serde_json::from_value(v.clone()).map_err(j_err)
}

fn parse_dual_model_config(v: &Value) -> Result<FutureCvConfig, FutureCvError> {
    let obj = v
        .as_object()
        .ok_or_else(|| req_err("config", "配置须为对象"))?;
    let allowed = [
        "seq_len",
        "label_len",
        "pred_len",
        "n_hist_features",
        "n_future_cv_features",
        "n_quality_features",
        "n_process_context_features",
        "c_out",
        "d_model",
        "n_heads",
        "e_layers",
        "d_layers",
        "d_ff",
        "dropout",
        "task_name",
        "embed",
        "freq",
        "activation",
        "moving_avg",
        "factor",
        "distil",
        "patch_len",
        "stride",
        "world_model_stage",
        "gru_future_cv_residual_baseline_enabled",
        "main_residual_scale",
    ];
    let mut filtered = Map::new();
    for key in allowed {
        if let Some(val) = obj.get(key) {
            filtered.insert(key.to_owned(), val.clone());
        }
    }
    serde_json::from_value(Value::Object(filtered)).map_err(j_err)
}

fn population_mean_std(slice: &[f64]) -> Result<(f64, f64), FutureCvError> {
    if slice.is_empty() {
        return Err(req_err("values", "训练切片不能为空"));
    }
    let n = slice.len() as f64;
    let mean = slice.iter().copied().sum::<f64>() / n;
    let var = slice.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let std = var.sqrt();
    if !std.is_finite() || std == 0.0 {
        return Err(req_err("values", "训练段标准差须为正有限值"));
    }
    Ok((mean, std))
}

fn input_grad_probe(
    model: &FutureCvModel,
    x_hist: &Tensor,
    q_ctx: &Tensor,
    fcv: &Tensor,
    y_base: Option<&Tensor>,
    y_hist: Option<&Tensor>,
    y_target: Option<&Tensor>,
) -> Result<(&'static str, Tensor, Tensor, bool, f32), FutureCvError> {
    let x_var = Var::from_tensor(&x_hist.detach()).map_err(|e| req_err("x_hist", e.to_string()))?;
    let f_var = Var::from_tensor(&fcv.detach()).map_err(|e| req_err("future_cv", e.to_string()))?;
    let inputs = FutureCvInputs::new(x_var.as_tensor(), q_ctx, f_var.as_tensor(), y_base, y_hist);
    let out = match model {
        FutureCvModel::GruEncDec(_) | FutureCvModel::GruConcat(_) => {
            // GruLayer::forward 在 train=false 时会 detach 输入；在无层间 dropout 且无缓冲状态下克隆并保留求导图。
            let cfg = model.config();
            if cfg.dropout > 0.0 && cfg.e_layers > 1 {
                return Err(req_err(
                    "input_grad_probe",
                    "多层有 dropout 的 GRU 探测需要显式掩码",
                ));
            }
            let mut probe = model.clone();
            probe.forward(&inputs, true)?
        }
        _ => model.forward_eval(&inputs)?,
    };
    let FutureCvOutput::Joint {
        y_main, y_quality, ..
    } = out
    else {
        return Err(req_err("probe", "期望 joint 输出"));
    };
    let loss = match y_target {
        None => y_main
            .sum_all()
            .map_err(|e| req_err("probe", e.to_string()))?,
        Some(yt) => {
            let q_tgt = yt
                .narrow(2, 0, 1)
                .map_err(|e| req_err("probe", e.to_string()))?;
            let lm = mse_mean(&y_main, yt)?;
            let lq = mse_mean(&y_quality, &q_tgt)?;
            lm.add(
                &lq.affine(0.3, 0.0)
                    .map_err(|e| req_err("probe", e.to_string()))?,
            )
            .map_err(|e| req_err("probe", e.to_string()))?
        }
    };
    let grads = loss
        .backward()
        .map_err(|e| req_err("backward", e.to_string()))?;
    let gh = grads
        .get(x_var.as_tensor())
        .cloned()
        .unwrap_or_else(|| Tensor::zeros_like(x_hist).expect("zeros"));
    let gf_opt = grads.get(f_var.as_tensor()).cloned();
    let gf_none = gf_opt.is_none();
    let gf = gf_opt.unwrap_or_else(|| Tensor::zeros_like(fcv).expect("zeros"));
    let gf_max = if gf_none { 0.0 } else { max_abs_tensor(&gf)? };
    let status = if model.has_inplace_input_backward_error() {
        "inplace_version"
    } else {
        "ok"
    };
    Ok((status, gh, gf, gf_none, gf_max))
}

fn run_contract(id: &str, inputs: &Value) -> Result<Value, FutureCvError> {
    let cfg_joint = parse_config(req(inputs, "config")?)?;
    let cfg_proc = parse_config(req(inputs, "process_config")?)?;
    let weights = parse_named(req(inputs, "weights")?, "weights")?;
    let buffers = parse_buffers(inputs.get("buffers"))?;
    let positions = parse_positions(inputs.get("positions"))?;
    let x_hist = parse_tensor(req(inputs, "x_hist")?, "x_hist")?;
    let q_ctx = parse_tensor(req(inputs, "quality_ctx")?, "quality_ctx")?;
    let fcv = parse_tensor(req(inputs, "future_cv")?, "future_cv")?;
    let y_base = parse_tensor(req(inputs, "y_baseline")?, "y_baseline")?;
    let y_hist = parse_tensor(req(inputs, "y_history")?, "y_history")?;
    let fcv_alt = parse_tensor(req(inputs, "future_cv_alt")?, "future_cv_alt")?;
    let q_alt = parse_tensor(req(inputs, "quality_ctx_alt")?, "quality_ctx_alt")?;

    let model =
        FutureCvModel::from_named(id, cfg_joint.clone(), weights.clone(), &buffers, &positions)?;
    let mut shared = weights.clone();
    shared.retain(|k, _| !k.starts_with("quality_head."));
    let proc = FutureCvModel::from_named(id, cfg_proc, shared.clone(), &buffers, &BTreeMap::new())?;

    let joint_out = model.forward_eval(&FutureCvInputs::new(
        &x_hist,
        &q_ctx,
        &fcv,
        Some(&y_base),
        Some(&y_hist),
    ))?;
    let FutureCvOutput::Joint {
        y_main: jm,
        y_quality: jq,
        ..
    } = joint_out
    else {
        return Err(req_err("stage", "期望 joint 输出"));
    };
    let proc_out = proc.forward_eval(&FutureCvInputs::new(
        &x_hist,
        &q_ctx,
        &fcv,
        Some(&y_base),
        Some(&y_hist),
    ))?;
    let process_is_single = matches!(proc_out, FutureCvOutput::ProcessOnly { .. });
    let pm = proc_out.y_main().clone();
    let pf_m = model
        .forward_eval(&FutureCvInputs::new(
            &x_hist,
            &q_ctx,
            &fcv_alt,
            Some(&y_base),
            Some(&y_hist),
        ))?
        .y_main()
        .clone();
    let pq_m = model
        .forward_eval(&FutureCvInputs::new(
            &x_hist,
            &q_alt,
            &fcv,
            Some(&y_base),
            Some(&y_hist),
        ))?
        .y_main()
        .clone();
    let fut_diff = max_abs_diff(&pf_m, &jm)?;
    let qual_diff = max_abs_diff(&pq_m, &jm)?;
    let zero_init = max_abs_tensor(&jq)? == 0.0;

    let (ib_status, _, _, _, fut_grad) = input_grad_probe(
        &model,
        &x_hist,
        &q_ctx,
        &fcv,
        Some(&y_base),
        Some(&y_hist),
        None,
    )?;

    // quality_head 梯度隔离核验。
    let g_out = model.forward_eval(&FutureCvInputs::new(
        &x_hist,
        &q_ctx,
        &fcv,
        Some(&y_base),
        Some(&y_hist),
    ))?;
    let FutureCvOutput::Joint { y_quality: gq, .. } = g_out else {
        return Err(req_err("stage", "期望 joint 输出"));
    };
    let ones = Tensor::ones_like(&gq).map_err(|e| req_err("ones", e.to_string()))?;
    let q_loss = mse_mean(&gq, &ones)?;
    let q_grads = q_loss
        .backward()
        .map_err(|e| req_err("backward", e.to_string()))?;
    let mut proc_grad_max = 0.0_f32;
    let mut head_grad_max = 0.0_f32;
    for (name, p) in model.parameters() {
        if let Some(g) = q_grads.get(p) {
            let m = max_abs_tensor(g)?;
            if name.starts_with("quality_head.") {
                head_grad_max = head_grad_max.max(m);
            } else {
                proc_grad_max = proc_grad_max.max(m);
            }
        }
    }

    let _legacy = FutureCvModel::from_legacy_compat(
        id,
        cfg_joint.clone(),
        shared,
        &buffers,
        &BTreeMap::new(),
    )?;
    let mut partial = weights.clone();
    partial.remove("quality_head.network.4.bias");
    let partial_err = match FutureCvModel::from_legacy_compat(
        id,
        cfg_joint.clone(),
        partial,
        &buffers,
        &BTreeMap::new(),
    ) {
        Err(_) => "RuntimeError",
        Ok(_) => return Err(req_err("partial_quality_head", "未拒绝半缺质量头检查点")),
    };

    let can_respond_empirical = fut_diff > 1e-6 && fut_grad > 1e-6;
    if model.can_respond() != can_respond_empirical
        || model.require_respond().is_ok() != model.can_respond()
    {
        return Err(req_err(
            "Respond",
            format!("模型 {} 的 Respond 能力门禁与实测响应不一致", model.id()),
        ));
    }

    let mut out = Map::new();
    out.insert("resolved_id".into(), json!(model.id()));
    out.insert("implementation".into(), json!(model.implementation()));
    out.insert("joint_main".into(), tensor_to_json(&jm)?);
    out.insert("joint_quality".into(), tensor_to_json(&jq)?);
    out.insert("process_main".into(), tensor_to_json(&pm)?);
    out.insert("process_is_single".into(), json!(process_is_single));
    out.insert("perturbed_future_main".into(), tensor_to_json(&pf_m)?);
    out.insert("perturbed_quality_main".into(), tensor_to_json(&pq_m)?);
    out.insert("future_max_abs_diff".into(), json!(fut_diff));
    out.insert("quality_max_abs_diff".into(), json!(qual_diff));
    out.insert("future_cv_sensitive".into(), json!(fut_diff > 1e-6));
    out.insert("can_respond".into(), json!(model.can_respond()));
    out.insert("input_backward_status".into(), json!(ib_status));
    out.insert("quality_head_zero_init".into(), json!(zero_init));
    out.insert(
        "quality_loss_process_grad_max_abs".into(),
        json!(proc_grad_max),
    );
    out.insert(
        "quality_loss_head_grad_max_abs".into(),
        json!(head_grad_max),
    );
    out.insert("legacy_no_quality_head_loaded".into(), json!(true));
    out.insert("partial_quality_head_rejected".into(), json!(partial_err));
    if ib_status == "ok" {
        out.insert("future_cv_grad_max_abs".into(), json!(fut_grad));
    } else {
        out.insert("diagnostic_future_cv_grad_max_abs".into(), json!(fut_grad));
    }

    if id == FUTURE_CV_GRU_CONCAT_ID {
        let cfg_res = parse_config(req(inputs, "residual_config")?)?;
        let mut cfg_zero = cfg_res.clone();
        cfg_zero.main_residual_scale = 0.0;
        let res_w = parse_named(req(inputs, "residual_weights")?, "residual_weights")?;
        let m_res =
            FutureCvModel::from_named(id, cfg_res, res_w.clone(), &buffers, &BTreeMap::new())?;
        let m_zero = FutureCvModel::from_named(id, cfg_zero, res_w, &buffers, &BTreeMap::new())?;
        let zero_base =
            Tensor::zeros_like(&y_base).map_err(|e| req_err("y_baseline", e.to_string()))?;
        let shifted_base = Tensor::full(2.0_f32, y_base.dims(), &Device::Cpu)
            .map_err(|e| req_err("y_baseline", e.to_string()))?;
        let rz_out = m_res.forward_eval(&FutureCvInputs::new(
            &x_hist,
            &q_ctx,
            &fcv,
            Some(&zero_base),
            Some(&y_hist),
        ))?;
        let rs_out = m_res.forward_eval(&FutureCvInputs::new(
            &x_hist,
            &q_ctx,
            &fcv,
            Some(&shifted_base),
            Some(&y_hist),
        ))?;
        let zz_out = m_zero.forward_eval(&FutureCvInputs::new(
            &x_hist,
            &q_ctx,
            &fcv,
            Some(&shifted_base),
            Some(&y_hist),
        ))?;
        let aux = rs_out
            .aux()
            .ok_or_else(|| req_err("aux", "缺少残差辅助输出"))?;
        let miss_err = match m_res.forward_eval(&FutureCvInputs::new(
            &x_hist,
            &q_ctx,
            &fcv,
            None,
            Some(&y_hist),
        )) {
            Err(e) if e.kind == FutureCvErrorKind::InvalidInput => "ValueError",
            _ => return Err(req_err("residual_missing_baseline", "未拒绝缺失基线")),
        };
        let bad_base = Tensor::zeros((2, 1, 2), DType::F32, &Device::Cpu)
            .map_err(|e| req_err("y_baseline", e.to_string()))?;
        let bad_err = match m_res.forward_eval(&FutureCvInputs::new(
            &x_hist,
            &q_ctx,
            &fcv,
            Some(&bad_base),
            Some(&y_hist),
        )) {
            Err(e) if e.kind == FutureCvErrorKind::InvalidInput => "ValueError",
            _ => return Err(req_err("residual_bad_shape", "未拒绝错误形状基线")),
        };
        out.insert(
            "residual_zero_main".into(),
            tensor_to_json(rz_out.y_main())?,
        );
        out.insert(
            "residual_shifted_main".into(),
            tensor_to_json(rs_out.y_main())?,
        );
        out.insert(
            "residual_delta".into(),
            tensor_to_json(&aux.main_delta_output)?,
        );
        out.insert(
            "residual_direct".into(),
            tensor_to_json(&aux.main_direct_output)?,
        );
        out.insert(
            "residual_scale_zero_eq_baseline".into(),
            json!(max_abs_diff(zz_out.y_main(), &shifted_base)? == 0.0),
        );
        out.insert("residual_missing_baseline_error".into(), json!(miss_err));
        out.insert("residual_bad_shape_error".into(), json!(bad_err));
    } else if id == FUTURE_CV_ADAPTER_ITRANSFORMER_ID || id == FUTURE_CV_ADAPTER_PATCHTST_ID {
        let (x_enc, x_mark_enc, pad_steps) = model.build_inner_inputs(&x_hist, &fcv)?;
        let mut bad_cfg = cfg_joint;
        bad_cfg.seq_len = 2;
        bad_cfg.pred_len = 4;
        let x_hist_2 = x_hist
            .narrow(1, 0, 2)
            .map_err(|e| req_err("x_hist", e.to_string()))?;
        let fcv_4 = Tensor::zeros(
            (2, 4, bad_cfg.n_future_cv_features),
            DType::F32,
            &Device::Cpu,
        )
        .map_err(|e| req_err("future_cv", e.to_string()))?;
        let bad_err = match build_adapter_inner_inputs(&x_hist_2, &fcv_4, &bad_cfg, id) {
            Err(e) if e.kind == FutureCvErrorKind::InvalidInput => "ValueError",
            _ => {
                return Err(req_err(
                    "seq_lt_pred",
                    "build_adapter_inner_inputs 未拒绝 seq_len < pred_len",
                ));
            }
        };
        out.insert("padded_x_enc".into(), tensor_to_json(&x_enc)?);
        out.insert("pad_steps".into(), json!(pad_steps));
        out.insert("seq_lt_pred_error".into(), json!(bad_err));
        out.insert("x_mark_enc_shape".into(), json!(x_mark_enc.dims()));
        if id == FUTURE_CV_ADAPTER_PATCHTST_ID {
            let kw = model
                .inner_patch_kwargs()
                .ok_or_else(|| req_err("kwargs", "缺少 PatchKwargs"))?;
            out.insert("inner_patch_len".into(), json!(kw.patch_len));
            out.insert("inner_stride".into(), json!(kw.stride));
        }
    }
    Ok(Value::Object(out))
}

fn run_train(id: &str, inputs: &Value, ctx: &RunContext) -> Result<Value, FutureCvError> {
    ctx.check()?;
    let config = parse_config(req(inputs, "config")?)?;
    let init_weights = parse_named(req(inputs, "weights")?, "weights")?;
    let init_buffers = parse_buffers(inputs.get("buffers"))?;
    let positions = parse_positions(inputs.get("positions"))?;
    let xs = parse_tensor(req(inputs, "x_hist")?, "x_hist")?;
    let qctxs = parse_tensor(req(inputs, "quality_ctx")?, "quality_ctx")?;
    let fcvs = parse_tensor(req(inputs, "future_cv")?, "future_cv")?;
    let ybases = parse_tensor(req(inputs, "y_baseline")?, "y_baseline")?;
    let yhists = parse_tensor(req(inputs, "y_history")?, "y_history")?;
    let ys = parse_tensor(req(inputs, "y_target")?, "y_target")?;
    let split: Vec<usize> = serde_json::from_value(req(inputs, "split")?.clone()).map_err(j_err)?;
    let batch_size = req(inputs, "batch_size")?
        .as_u64()
        .ok_or_else(|| req_err("batch_size", "须为整数"))? as usize;
    let epochs = req(inputs, "epochs")?
        .as_u64()
        .ok_or_else(|| req_err("epochs", "须为整数"))? as usize;
    let lr = req(inputs, "optimizer")?
        .get("lr")
        .and_then(Value::as_f64)
        .ok_or_else(|| req_err("optimizer.lr", "须为数字"))?;
    let alpha_quality = inputs
        .get("alpha_quality")
        .and_then(Value::as_f64)
        .unwrap_or(0.3);
    let missing_key = req(inputs, "missing_key")?
        .as_str()
        .ok_or_else(|| req_err("missing_key", "须为字符串"))?;
    let values: Vec<f64> = serde_json::from_value(req(inputs, "values")?.clone()).map_err(j_err)?;
    if values.len() < 48 {
        return Err(req_err("values", "训练段 values 至少需要 48 个样本"));
    }
    if batch_size == 0 || epochs == 0 {
        return Err(req_err("train", "batch_size 与 epochs 必须为正整数"));
    }
    let (mean, scale) = population_mean_std(&values[..48])?;

    let (tr_start, tr_end, va_end, te_end) = (split[0], split[1], split[2], split[3]);
    let mut model =
        FutureCvModel::from_named(id, config.clone(), init_weights, &init_buffers, &positions)?;
    let param_order = model.param_order().to_vec();
    let mut weights_cur: Named = model
        .parameters()
        .iter()
        .map(|(k, v)| (k.clone(), v.detach()))
        .collect();
    let mut bufs_cur = model.buffers();

    let is_pt = id == FUTURE_CV_ADAPTER_PATCHTST_ID;
    let mut batch_losses = Vec::new();
    let mut epoch_weights = Vec::new();
    let mut epoch_buffers = Vec::new();
    let mut validation_loss = Vec::new();
    let mut first_main = None;
    let mut first_quality = None;
    let mut first_grads_json = None;
    let mut first_unused = Vec::new();
    let mut updated_weights_json = None;
    let mut updated_buffers_json = None;
    let mut tib_status = "ok";
    let mut ig_h = None;
    let mut ig_f = None;
    let mut ig_f_none = false;

    let mut best_loss = f64::INFINITY;
    let mut best_weights = weights_cur.clone();
    let mut best_buffers = bufs_cur.clone();
    let mut selected_epoch = 0usize;

    for epoch in 1..=epochs {
        ctx.check()?;
        let mut start = tr_start;
        while start < tr_end {
            let len = batch_size.min(tr_end - start);
            let x_b = slice_batch(&xs, start, len)?;
            let q_b = slice_batch(&qctxs, start, len)?;
            let f_b = slice_batch(&fcvs, start, len)?;
            let yb_b = slice_batch(&ybases, start, len)?;
            let yh_b = slice_batch(&yhists, start, len)?;
            let y_b = slice_batch(&ys, start, len)?;
            let first = batch_losses.is_empty();

            if first {
                let (st, gh, gf, gfn, _) = input_grad_probe(
                    &model,
                    &x_b,
                    &q_b,
                    &f_b,
                    Some(&yb_b),
                    Some(&yh_b),
                    Some(&y_b),
                )?;
                tib_status = st;
                ig_h = Some(gh);
                ig_f = Some(gf);
                ig_f_none = gfn;
            }

            let out = model.forward(
                &FutureCvInputs::new(&x_b, &q_b, &f_b, Some(&yb_b), Some(&yh_b)),
                true,
            )?;
            let FutureCvOutput::Joint {
                y_main, y_quality, ..
            } = out
            else {
                return Err(req_err("stage", "期望 joint 输出"));
            };
            let q_tgt = y_b
                .narrow(2, 0, 1)
                .map_err(|e| req_err("q_tgt", e.to_string()))?;
            let lm = mse_mean(&y_main, &y_b)?;
            let lq = mse_mean(&y_quality, &q_tgt)?;
            let loss = lm
                .add(
                    &lq.affine(alpha_quality, 0.0)
                        .map_err(|e| req_err("loss", e.to_string()))?,
                )
                .map_err(|e| req_err("loss", e.to_string()))?;
            let loss_val = loss
                .to_scalar::<f32>()
                .map_err(|e| req_err("loss", e.to_string()))?;
            let grads = loss
                .backward()
                .map_err(|e| req_err("backward", e.to_string()))?;
            batch_losses.push(loss_val);

            let mut grad_map = Named::new();
            let mut next_weights = Named::new();
            let mut unused = Vec::new();
            for name in &param_order {
                let p = &model.parameters()[name];
                if let Some(g) = grads.get(p) {
                    let gd = g.detach();
                    let next = p
                        .detach()
                        .sub(
                            &gd.affine(lr, 0.0)
                                .map_err(|e| req_err(name, e.to_string()))?,
                        )
                        .map_err(|e| req_err(name, e.to_string()))?;
                    grad_map.insert(name.clone(), gd);
                    next_weights.insert(name.clone(), next);
                } else {
                    unused.push(name.clone());
                    next_weights.insert(name.clone(), p.detach());
                }
            }
            bufs_cur = model.buffers();
            weights_cur = next_weights;
            if first {
                first_main = Some(tensor_to_json(&y_main)?);
                first_quality = Some(tensor_to_json(&y_quality)?);
                first_grads_json = Some(named_to_json(&grad_map)?);
                first_unused = unused;
                updated_weights_json = Some(named_to_json(&weights_cur)?);
                if is_pt {
                    updated_buffers_json = Some(buffers_to_json(&bufs_cur)?);
                }
            }
            model = FutureCvModel::from_named(
                id,
                config.clone(),
                weights_cur.clone(),
                &bufs_cur,
                &BTreeMap::new(),
            )?;
            start += batch_size;
        }
        epoch_weights.push(named_to_json(&weights_cur)?);
        if is_pt {
            epoch_buffers.push(buffers_to_json(&bufs_cur)?);
        }

        let va_len = va_end - tr_end;
        let v_out = model.forward_eval(&FutureCvInputs::new(
            &slice_batch(&xs, tr_end, va_len)?,
            &slice_batch(&qctxs, tr_end, va_len)?,
            &slice_batch(&fcvs, tr_end, va_len)?,
            Some(&slice_batch(&ybases, tr_end, va_len)?),
            Some(&slice_batch(&yhists, tr_end, va_len)?),
        ))?;
        let FutureCvOutput::Joint {
            y_main: vm,
            y_quality: vq,
            ..
        } = v_out
        else {
            return Err(req_err("stage", "期望 joint 输出"));
        };
        let vy = slice_batch(&ys, tr_end, va_len)?;
        let vqt = vy
            .narrow(2, 0, 1)
            .map_err(|e| req_err("q_tgt", e.to_string()))?;
        let vloss = mse_mean(&vm, &vy)?
            .to_scalar::<f32>()
            .map_err(|e| req_err("loss", e.to_string()))? as f64
            + alpha_quality
                * mse_mean(&vq, &vqt)?
                    .to_scalar::<f32>()
                    .map_err(|e| req_err("loss", e.to_string()))? as f64;
        validation_loss.push(vloss);
        if vloss < best_loss {
            best_loss = vloss;
            best_weights = weights_cur.clone();
            best_buffers = bufs_cur.clone();
            selected_epoch = epoch;
        }
    }

    let best = FutureCvModel::from_named(
        id,
        config.clone(),
        best_weights.clone(),
        &best_buffers,
        &BTreeMap::new(),
    )?;
    let te_len = te_end - va_end;
    let tx = slice_batch(&xs, va_end, te_len)?;
    let tq_ctx = slice_batch(&qctxs, va_end, te_len)?;
    let tf = slice_batch(&fcvs, va_end, te_len)?;
    let tyb = slice_batch(&ybases, va_end, te_len)?;
    let tyh = slice_batch(&yhists, va_end, te_len)?;
    let ty = slice_batch(&ys, va_end, te_len)?;
    let te_out = best.forward_eval(&FutureCvInputs::new(
        &tx,
        &tq_ctx,
        &tf,
        Some(&tyb),
        Some(&tyh),
    ))?;
    let FutureCvOutput::Joint {
        y_main: tm,
        y_quality: tq,
        ..
    } = te_out
    else {
        return Err(req_err("stage", "期望 joint 输出"));
    };
    let errs = tm
        .sub(&ty)
        .and_then(|d| d.affine(scale, 0.0))
        .map_err(|e| req_err("metrics", e.to_string()))?;
    let test_mae = errs
        .abs()
        .and_then(|x| x.mean_all())
        .and_then(|x| x.to_scalar::<f32>())
        .map_err(|e| req_err("metrics", e.to_string()))?;
    let test_rmse = errs
        .sqr()
        .and_then(|x| x.mean_all())
        .and_then(|x| x.sqrt())
        .and_then(|x| x.to_scalar::<f32>())
        .map_err(|e| req_err("metrics", e.to_string()))?;

    let blob = best.encode_safetensors()?;
    let reloaded = FutureCvModel::decode_safetensors(id, config.clone(), &blob)?;
    let rl_out = reloaded.forward_eval(&FutureCvInputs::new(
        &tx,
        &tq_ctx,
        &tf,
        Some(&tyb),
        Some(&tyh),
    ))?;
    let FutureCvOutput::Joint {
        y_main: rm,
        y_quality: rq,
        ..
    } = rl_out
    else {
        return Err(req_err("stage", "期望 joint 输出"));
    };
    let mut bad_weights = best_weights;
    bad_weights.remove(missing_key);
    let incompatible =
        match FutureCvModel::from_named(id, config, bad_weights, &best_buffers, &BTreeMap::new()) {
            Err(_) => "RuntimeError",
            Ok(_) => {
                return Err(req_err(
                    "incompatible_checkpoint",
                    "未拒绝缺失关键权重检查点",
                ));
            }
        };

    let mut out = Map::new();
    out.insert("mean".into(), json!(mean));
    out.insert("scale".into(), json!(scale));
    out.insert("first_main".into(), first_main.unwrap());
    out.insert("first_quality".into(), first_quality.unwrap());
    out.insert("batch_losses".into(), json!(batch_losses));
    out.insert("train_input_backward_status".into(), json!(tib_status));
    out.insert("gradients".into(), first_grads_json.unwrap());
    out.insert("unused".into(), json!(first_unused));
    out.insert("updated_weights".into(), updated_weights_json.unwrap());
    out.insert("epoch_weights".into(), json!(epoch_weights));
    out.insert("validation_loss".into(), json!(validation_loss));
    out.insert("selected_epoch".into(), json!(selected_epoch));
    out.insert("test_main".into(), tensor_to_json(&tm)?);
    out.insert("test_quality".into(), tensor_to_json(&tq)?);
    out.insert("test_mae".into(), json!(test_mae));
    out.insert("test_rmse".into(), json!(test_rmse));
    out.insert("reloaded_main".into(), tensor_to_json(&rm)?);
    out.insert("reloaded_quality".into(), tensor_to_json(&rq)?);
    out.insert("incompatible_checkpoint".into(), json!(incompatible));
    if tib_status == "ok" {
        out.insert(
            "input_gradient_hist".into(),
            tensor_to_json(ig_h.as_ref().unwrap())?,
        );
        out.insert(
            "input_gradient_future".into(),
            tensor_to_json(ig_f.as_ref().unwrap())?,
        );
        out.insert("input_gradient_future_is_none".into(), json!(ig_f_none));
    } else {
        out.insert(
            "diagnostic_input_gradient_hist".into(),
            tensor_to_json(ig_h.as_ref().unwrap())?,
        );
        out.insert(
            "diagnostic_input_gradient_future".into(),
            tensor_to_json(ig_f.as_ref().unwrap())?,
        );
        out.insert("updated_buffers".into(), updated_buffers_json.unwrap());
        out.insert("epoch_buffers".into(), json!(epoch_buffers));
    }
    Ok(Value::Object(out))
}

fn run_dual_loss_and_mask(inputs: &Value, ctx: &RunContext) -> Result<Value, FutureCvError> {
    ctx.check()?;
    let cfg_json = req(inputs, "config")?;
    let cfg = DualLossConfig::from_json(cfg_json)?;
    let model_cfg = parse_dual_model_config(cfg_json)?;
    let init_w = parse_named(req(inputs, "weights")?, "weights")?;
    let preds: Vec<Tensor> = req(inputs, "preds")?
        .as_array()
        .ok_or_else(|| req_err("preds", "须为数组"))?
        .iter()
        .map(|v| parse_tensor(v, "preds"))
        .collect::<Result<_, _>>()?;
    let tgts: Vec<Tensor> = req(inputs, "targets")?
        .as_array()
        .ok_or_else(|| req_err("targets", "须为数组"))?
        .iter()
        .map(|v| parse_tensor(v, "targets"))
        .collect::<Result<_, _>>()?;
    let masks: Vec<Tensor> = req(inputs, "masks")?
        .as_array()
        .ok_or_else(|| req_err("masks", "须为数组"))?
        .iter()
        .map(|v| parse_tensor(v, "masks"))
        .collect::<Result<_, _>>()?;
    let q_pred = parse_tensor(req(inputs, "q_pred")?, "q_pred")?;
    let q_pack = parse_tensor(req(inputs, "q_pack")?, "q_pack")?;
    let sigma = inputs
        .get("quality_correntropy_sigma")
        .and_then(Value::as_f64)
        .unwrap_or(0.2);
    let main_l = inputs
        .get("combine_main_loss")
        .and_then(Value::as_f64)
        .unwrap_or(0.5);
    let qual_l = inputs
        .get("combine_quality_loss")
        .and_then(Value::as_f64)
        .unwrap_or(0.4);

    if masks.len() < 3 || preds.len() != tgts.len() || preds.len() != masks.len() {
        return Err(req_err("masks", "preds/targets/masks 长度须一致且不少于 3"));
    }
    let mut masked_losses = Vec::with_capacity(preds.len());
    let mut triplets = Vec::with_capacity(preds.len());
    for ((p, t), m) in preds.iter().zip(&tgts).zip(&masks) {
        let l = main_task_loss(p, t, Some(m))?
            .to_scalar::<f32>()
            .map_err(|e| req_err("main_masked_losses", e.to_string()))?;
        masked_losses.push(l as f64);
        triplets.push((p, t, m));
    }
    let pooled = pooled_masked_mse(&triplets)?;
    let mean_of_means = masked_losses.iter().copied().sum::<f64>() / masked_losses.len() as f64;
    let zero_valid_err = validate_non_empty_val_mask(&masks[2]);
    let empty_val_rejected = match zero_valid_err {
        Err(_) => "ValueError",
        Ok(()) => return Err(req_err("empty_val_rejected", "未拒绝空验证掩码")),
    };

    // 真实执行零有效监督训练步，验证参数零变化且调度器未推进。
    let mut zero_model = FutureCvModel::from_named(
        FUTURE_CV_GRU_CONCAT_ID,
        model_cfg.clone(),
        init_w,
        &Buffers::default(),
        &BTreeMap::new(),
    )?;
    let before_w: Named = zero_model
        .parameters()
        .iter()
        .map(|(k, v)| (k.clone(), v.detach()))
        .collect();
    let mut cur_w = before_w.clone();
    let mut opt = SgdMomentum::new(0.05, 0.0);
    let mut sched = StepLr::new(0.05, 1, 0.5);
    let lr_before = sched.lr();
    let dummy_x = Tensor::zeros(
        (1, model_cfg.seq_len, model_cfg.n_hist_features),
        DType::F32,
        &Device::Cpu,
    )
    .map_err(|e| req_err("dummy_x", e.to_string()))?;
    let dummy_q = Tensor::zeros(
        (1, model_cfg.quality_dim(DUAL_INPUT_TRAINER_ID)?),
        DType::F32,
        &Device::Cpu,
    )
    .map_err(|e| req_err("dummy_q", e.to_string()))?;
    let dummy_f = Tensor::zeros(
        (1, model_cfg.pred_len, model_cfg.n_future_cv_features),
        DType::F32,
        &Device::Cpu,
    )
    .map_err(|e| req_err("dummy_f", e.to_string()))?;
    let outcome = run_masked_train_step(
        &mut zero_model,
        &mut cur_w,
        &mut opt,
        &mut sched,
        &FutureCvInputs::new(&dummy_x, &dummy_q, &dummy_f, None, None),
        &tgts[2],
        &masks[2],
        ctx,
    )?;
    let mut zero_valid_weight_diff = 0.0_f32;
    for (k, before_t) in &before_w {
        let d = max_abs_diff(&cur_w[k], before_t)?;
        zero_valid_weight_diff = zero_valid_weight_diff.max(d);
    }
    let zero_valid_lr_unchanged = lr_before == sched.lr();

    let mut by_type = Map::new();
    for (label, qt) in [
        ("mse", QualityLossType::Mse),
        ("smooth_l1", QualityLossType::SmoothL1),
        ("correntropy", QualityLossType::Correntropy),
    ] {
        let mut sc = cfg.clone();
        sc.quality_loss_type = qt;
        sc.quality_correntropy_sigma = sigma;
        let v = compute_quality_loss(&q_pred, &q_pack, &sc)?
            .to_scalar::<f32>()
            .map_err(|e| req_err("quality_loss", e.to_string()))?;
        by_type.insert(label.into(), json!(v));
    }
    let mut by_mode = Map::new();
    for (label, mode) in [
        ("teacher", QualitySupervisionMode::Teacher),
        ("anchor", QualitySupervisionMode::Anchor),
        ("none", QualitySupervisionMode::None),
    ] {
        let mut sc = DualLossConfig::from_json(cfg_json)?;
        sc.quality_supervision_mode = mode;
        sc.apply_mode_weights();
        let v = compute_quality_loss(&q_pred, &q_pack, &sc)?
            .to_scalar::<f32>()
            .map_err(|e| req_err("quality_loss", e.to_string()))?;
        by_mode.insert(label.into(), json!(v));
    }
    let smooth_l = smoothness_loss(&preds[0])?
        .to_scalar::<f32>()
        .map_err(|e| req_err("smooth", e.to_string()))? as f64;
    let comb_static = combine_loss_components(main_l, qual_l, smooth_l, true, &cfg, (0.0, 0.0))?;
    let mut ucfg = cfg;
    ucfg.task_weighting_mode = TaskWeightingMode::Uncertainty;
    let comb_unc = combine_loss_components(main_l, qual_l, smooth_l, true, &ucfg, (0.0, 0.0))?;

    let mut bad_guard = cfg_json.clone();
    bad_guard
        .as_object_mut()
        .unwrap()
        .insert("quality_task_enabled".into(), json!(false));
    bad_guard
        .as_object_mut()
        .unwrap()
        .insert("alpha_quality".into(), json!(0.3));
    let guard_err = match DualLossConfig::from_json(&bad_guard) {
        Err(_) => "ValueError",
        Ok(_) => return Err(req_err("guard", "未拒绝不一致质量门控")),
    };

    Ok(json!({
        "main_masked_losses": masked_losses,
        "pooled_element_mean_loss": pooled,
        "mean_of_batch_means_loss": mean_of_means,
        "zero_valid_batch_skipped": outcome.skipped,
        "zero_valid_weight_diff": zero_valid_weight_diff,
        "zero_valid_lr_unchanged": zero_valid_lr_unchanged,
        "empty_val_rejected": empty_val_rejected,
        "quality_losses_by_type": by_type,
        "quality_losses_by_mode": by_mode,
        "combined_static": comb_static,
        "combined_uncertainty": comb_unc,
        "guard_mismatch_rejected": guard_err,
    }))
}

fn run_dual_accum_clip_schedule(inputs: &Value, ctx: &RunContext) -> Result<Value, FutureCvError> {
    ctx.check()?;
    let config = parse_config(req(inputs, "config")?)?;
    let init_w = parse_named(req(inputs, "weights")?, "weights")?;
    let xs = parse_tensor(req(inputs, "x_hist")?, "x_hist")?;
    let qctxs = parse_tensor(req(inputs, "quality_ctx")?, "quality_ctx")?;
    let fcvs = parse_tensor(req(inputs, "future_cv")?, "future_cv")?;
    let ybases = parse_tensor(req(inputs, "y_baseline")?, "y_baseline")?;
    let yhists = parse_tensor(req(inputs, "y_history")?, "y_history")?;
    let ys = parse_tensor(req(inputs, "y_target")?, "y_target")?;
    let accum_steps = req(inputs, "accum_steps")?
        .as_u64()
        .ok_or_else(|| req_err("accum_steps", "须为整数"))? as usize;
    if accum_steps == 0 {
        return Err(req_err("accum_steps", "accum_steps 必须为正整数"));
    }
    let max_norm = req(inputs, "max_grad_norm")?
        .as_f64()
        .ok_or_else(|| req_err("max_grad_norm", "须为数字"))?;
    let alpha_quality = inputs
        .get("alpha_quality")
        .and_then(Value::as_f64)
        .unwrap_or(0.3);
    let opt_json = req(inputs, "optimizer")?;
    let lr0 = opt_json.get("lr").and_then(Value::as_f64).unwrap_or(0.05);
    let momentum = opt_json
        .get("momentum")
        .and_then(Value::as_f64)
        .unwrap_or(0.9);
    let sched_json = req(inputs, "scheduler")?;
    let step_size = sched_json
        .get("step_size")
        .and_then(Value::as_u64)
        .unwrap_or(1) as usize;
    let gamma = sched_json
        .get("gamma")
        .and_then(Value::as_f64)
        .unwrap_or(0.5);

    let mut model = FutureCvModel::from_named(
        FUTURE_CV_GRU_CONCAT_ID,
        config.clone(),
        init_w,
        &Buffers::default(),
        &BTreeMap::new(),
    )?;
    let param_order = model.param_order().to_vec();
    let mut weights_cur: Named = model
        .parameters()
        .iter()
        .map(|(k, v)| (k.clone(), v.detach()))
        .collect();
    let mut opt = SgdMomentum::new(lr0, momentum);
    let mut sched = StepLr::new(lr0, step_size, gamma);
    let mut accum_grads: BTreeMap<String, Tensor> = BTreeMap::new();
    let mut micro_losses = Vec::new();
    let mut norms_before = Vec::new();
    let mut norms_after = Vec::new();
    let mut lrs = Vec::new();

    for step in 0..4usize {
        let start = step * 2;
        let out = model.forward(
            &FutureCvInputs::new(
                &slice_batch(&xs, start, 2)?,
                &slice_batch(&qctxs, start, 2)?,
                &slice_batch(&fcvs, start, 2)?,
                Some(&slice_batch(&ybases, start, 2)?),
                Some(&slice_batch(&yhists, start, 2)?),
            ),
            true,
        )?;
        let FutureCvOutput::Joint {
            y_main, y_quality, ..
        } = out
        else {
            return Err(req_err("stage", "期望 joint 输出"));
        };
        let y_b = slice_batch(&ys, start, 2)?;
        let q_tgt = y_b
            .narrow(2, 0, 1)
            .map_err(|e| req_err("q_tgt", e.to_string()))?;
        let loss = mse_mean(&y_main, &y_b)?
            .add(
                &mse_mean(&y_quality, &q_tgt)?
                    .affine(alpha_quality, 0.0)
                    .map_err(|e| req_err("loss", e.to_string()))?,
            )
            .map_err(|e| req_err("loss", e.to_string()))?;
        micro_losses.push(
            loss.to_scalar::<f32>()
                .map_err(|e| req_err("loss", e.to_string()))? as f64,
        );
        let scaled = loss
            .affine(1.0 / accum_steps as f64, 0.0)
            .map_err(|e| req_err("loss", e.to_string()))?;
        let grads = scaled
            .backward()
            .map_err(|e| req_err("backward", e.to_string()))?;
        for name in &param_order {
            if let Some(g) = grads.get(&model.parameters()[name]) {
                let gd = g.detach();
                let next_g = match accum_grads.remove(name) {
                    Some(prev) => prev.add(&gd).map_err(|e| req_err(name, e.to_string()))?,
                    None => gd,
                };
                accum_grads.insert(name.clone(), next_g);
            }
        }
        if (step + 1).is_multiple_of(accum_steps) {
            let (before, after) = clip_grad_norm_l2(&mut accum_grads, &param_order, max_norm)?;
            norms_before.push(before);
            norms_after.push(after);
            lrs.push(sched.lr());
            opt.step(&mut weights_cur, &accum_grads, &param_order, sched.lr())?;
            sched.step();
            accum_grads.clear();
            model = FutureCvModel::from_named(
                FUTURE_CV_GRU_CONCAT_ID,
                config.clone(),
                weights_cur.clone(),
                &Buffers::default(),
                &BTreeMap::new(),
            )?;
        }
    }
    let clip_triggered = norms_before.iter().any(|&n| n > max_norm);
    Ok(json!({
        "micro_losses": micro_losses,
        "grad_norm_before_clip": norms_before,
        "grad_norm_after_clip": norms_after,
        "clip_triggered": clip_triggered,
        "lr_trace": lrs,
        "updated_weights": named_to_json(&weights_cur)?,
    }))
}

fn run_dual_stage_freeze_resume(inputs: &Value, ctx: &RunContext) -> Result<Value, FutureCvError> {
    ctx.check()?;
    let cfg_s1 = parse_config(req(inputs, "stage1_config")?)?;
    let cfg_s2 = parse_config(req(inputs, "stage2_config")?)?;
    let s1_init = parse_named(
        req(inputs, "stage1_initial_weights")?,
        "stage1_initial_weights",
    )?;
    let qhead_init = parse_named(
        req(inputs, "stage2_quality_head_initial_weights")?,
        "stage2_quality_head_initial_weights",
    )?;
    let s1_lr = req(inputs, "stage1_optimizer")?
        .get("lr")
        .and_then(Value::as_f64)
        .unwrap_or(0.02);
    let s2_opt = req(inputs, "stage2_optimizer")?;
    let s2_lr = s2_opt.get("lr").and_then(Value::as_f64).unwrap_or(0.04);
    let s2_mom = s2_opt
        .get("momentum")
        .and_then(Value::as_f64)
        .unwrap_or(0.9);
    let s2_sched = req(inputs, "stage2_scheduler")?;
    let step_size = s2_sched
        .get("step_size")
        .and_then(Value::as_u64)
        .unwrap_or(1) as usize;
    let gamma = s2_sched.get("gamma").and_then(Value::as_f64).unwrap_or(0.5);
    let batches: Vec<Vec<usize>> =
        serde_json::from_value(req(inputs, "batch_indices")?.clone()).map_err(j_err)?;
    if batches.len() < 4 {
        return Err(req_err("batch_indices", "至少需要 4 个批次索引"));
    }
    let seed = inputs.get("seed").and_then(Value::as_u64).unwrap_or(401);
    let xs = parse_tensor(req(inputs, "x_hist")?, "x_hist")?;
    let qctxs = parse_tensor(req(inputs, "quality_ctx")?, "quality_ctx")?;
    let fcvs = parse_tensor(req(inputs, "future_cv")?, "future_cv")?;
    let ybases = parse_tensor(req(inputs, "y_baseline")?, "y_baseline")?;
    let yhists = parse_tensor(req(inputs, "y_history")?, "y_history")?;
    let ys = parse_tensor(req(inputs, "y_target")?, "y_target")?;
    let vx = parse_tensor(req(inputs, "val_x_hist")?, "val_x_hist")?;
    let vq = parse_tensor(req(inputs, "val_quality_ctx")?, "val_quality_ctx")?;
    let vf = parse_tensor(req(inputs, "val_future_cv")?, "val_future_cv")?;
    let vyb = parse_tensor(req(inputs, "val_y_baseline")?, "val_y_baseline")?;
    let vyh = parse_tensor(req(inputs, "val_y_history")?, "val_y_history")?;
    let vy = parse_tensor(req(inputs, "val_y_target")?, "val_y_target")?;

    // Stage 1: process_pretrain。
    let mut s1 = FutureCvModel::from_named(
        FUTURE_CV_GRU_CONCAT_ID,
        cfg_s1.clone(),
        s1_init,
        &Buffers::default(),
        &BTreeMap::new(),
    )?;
    let s1_order = s1.param_order().to_vec();
    let mut s1_weights: Named = s1
        .parameters()
        .iter()
        .map(|(k, v)| (k.clone(), v.detach()))
        .collect();
    let mut opt1 = SgdMomentum::new(s1_lr, 0.0);
    for idx in &batches[..2] {
        let out = s1.forward(
            &FutureCvInputs::new(
                &gather_indices(&xs, idx)?,
                &gather_indices(&qctxs, idx)?,
                &gather_indices(&fcvs, idx)?,
                Some(&gather_indices(&ybases, idx)?),
                Some(&gather_indices(&yhists, idx)?),
            ),
            true,
        )?;
        let loss = mse_mean(out.y_main(), &gather_indices(&ys, idx)?)?;
        let grads = loss
            .backward()
            .map_err(|e| req_err("backward", e.to_string()))?;
        let mut gm = BTreeMap::new();
        for name in &s1_order {
            if let Some(g) = grads.get(&s1.parameters()[name]) {
                gm.insert(name.clone(), g.detach());
            }
        }
        opt1.step(&mut s1_weights, &gm, &s1_order, s1_lr)?;
        s1 = FutureCvModel::from_named(
            FUTURE_CV_GRU_CONCAT_ID,
            cfg_s1.clone(),
            s1_weights.clone(),
            &Buffers::default(),
            &BTreeMap::new(),
        )?;
    }

    let make_stage2 = || -> Result<(FutureCvModel, Vec<String>, Vec<String>, SgdMomentum, StepLr), FutureCvError> {
        let mut combined = s1_weights.clone();
        for (k, v) in &qhead_init {
            combined.insert(k.clone(), v.detach());
        }
        let m = FutureCvModel::from_named(
            FUTURE_CV_GRU_CONCAT_ID,
            cfg_s2.clone(),
            combined,
            &Buffers::default(),
            &BTreeMap::new(),
        )?;
        let frozen: Vec<String> = m
            .param_order()
            .iter()
            .filter(|k| !k.starts_with("quality_head."))
            .cloned()
            .collect();
        let trainable: Vec<String> = m
            .param_order()
            .iter()
            .filter(|k| k.starts_with("quality_head."))
            .cloned()
            .collect();
        Ok((m, frozen, trainable, SgdMomentum::new(s2_lr, s2_mom), StepLr::new(s2_lr, step_size, gamma)))
    };

    let run_s2_step = |m: &mut FutureCvModel,
                       opt: &mut SgdMomentum,
                       sched: &mut StepLr,
                       rng: &mut SplitMix64Rng,
                       frozen: &[String],
                       trainable: &[String],
                       idx: &[usize]|
     -> Result<(f64, f64, f32), FutureCvError> {
        let _draw = rng.next_u64();
        let out = m.forward(
            &FutureCvInputs::new(
                &gather_indices(&xs, idx)?,
                &gather_indices(&qctxs, idx)?,
                &gather_indices(&fcvs, idx)?,
                Some(&gather_indices(&ybases, idx)?),
                Some(&gather_indices(&yhists, idx)?),
            ),
            true,
        )?;
        let FutureCvOutput::Joint { y_quality, .. } = out else {
            return Err(req_err("stage", "期望 joint 输出"));
        };
        let yt = gather_indices(&ys, idx)?;
        let q_tgt = yt
            .narrow(2, 0, 1)
            .map_err(|e| req_err("q_tgt", e.to_string()))?;
        let loss = mse_mean(&y_quality, &q_tgt)?;
        let loss_val = loss
            .to_scalar::<f32>()
            .map_err(|e| req_err("loss", e.to_string()))? as f64;
        let grads = loss
            .backward()
            .map_err(|e| req_err("backward", e.to_string()))?;
        let mut gm = BTreeMap::new();
        for name in trainable {
            if let Some(g) = grads.get(&m.parameters()[name]) {
                gm.insert(name.clone(), g.detach());
            }
        }
        let mut frozen_grad = 0.0_f32;
        for name in frozen {
            if let Some(g) = grads.get(&m.parameters()[name]) {
                frozen_grad = frozen_grad.max(max_abs_tensor(g)?);
            }
        }
        let lr_val = sched.lr();
        let mut w_cur: Named = m
            .parameters()
            .iter()
            .map(|(k, v)| (k.clone(), v.detach()))
            .collect();
        opt.step(&mut w_cur, &gm, trainable, lr_val)?;
        sched.step();
        *m = FutureCvModel::from_named(
            FUTURE_CV_GRU_CONCAT_ID,
            cfg_s2.clone(),
            w_cur,
            &Buffers::default(),
            &BTreeMap::new(),
        )?;
        Ok((loss_val, lr_val, frozen_grad))
    };

    let eval_s2 = |m: &FutureCvModel| -> Result<f64, FutureCvError> {
        let out = m.forward_eval(&FutureCvInputs::new(&vx, &vq, &vf, Some(&vyb), Some(&vyh)))?;
        let FutureCvOutput::Joint { y_quality, .. } = out else {
            return Err(req_err("stage", "期望 joint 输出"));
        };
        let qt = vy
            .narrow(2, 0, 1)
            .map_err(|e| req_err("q_tgt", e.to_string()))?;
        Ok(mse_mean(&y_quality, &qt)?
            .to_scalar::<f32>()
            .map_err(|e| req_err("loss", e.to_string()))? as f64)
    };

    let (mut mu, frozen_names, trainable_names, mut ou, mut su) = make_stage2()?;
    let mut rng_u = SplitMix64Rng::new(seed);
    run_s2_step(
        &mut mu,
        &mut ou,
        &mut su,
        &mut rng_u,
        &frozen_names,
        &trainable_names,
        &batches[0],
    )?;
    let ckpt = DualResumeCheckpoint::capture(
        &mu,
        &ou,
        &su,
        frozen_names.clone(),
        1,
        1,
        "dual_s2_v1",
        rng_u.to_bytes(),
    )?;
    let ckpt_json = serde_json::to_value(&ckpt).map_err(j_err)?;
    let (unint_loss, unint_lr, fg1) = run_s2_step(
        &mut mu,
        &mut ou,
        &mut su,
        &mut rng_u,
        &frozen_names,
        &trainable_names,
        &batches[1],
    )?;
    let v1 = eval_s2(&mu)?;
    run_s2_step(
        &mut mu,
        &mut ou,
        &mut su,
        &mut rng_u,
        &frozen_names,
        &trainable_names,
        &batches[2],
    )?;
    run_s2_step(
        &mut mu,
        &mut ou,
        &mut su,
        &mut rng_u,
        &frozen_names,
        &trainable_names,
        &batches[3],
    )?;
    let v2 = eval_s2(&mu)?;
    let unint_sel = if v1 <= v2 { 1usize } else { 2usize };

    let restored = strict_resume_validate(&ckpt_json, "dual_s2_v1")?;
    if restored.epoch != 1 {
        return Err(req_err(
            "epoch",
            format!("续训轮次不符：{}", restored.epoch),
        ));
    }
    let mut mr_weights = Named::new();
    for (k, st) in &restored.model {
        mr_weights.insert(k.clone(), st.to_tensor()?);
    }
    let mut mr = FutureCvModel::from_named(
        FUTURE_CV_GRU_CONCAT_ID,
        cfg_s2.clone(),
        mr_weights,
        &Buffers::default(),
        &BTreeMap::new(),
    )?;
    let resumed_frozen = restored.frozen_names;
    let resumed_trainable: Vec<String> = mr
        .param_order()
        .iter()
        .filter(|k| !resumed_frozen.contains(k))
        .cloned()
        .collect();
    let mut or_ = SgdMomentum::new(restored.scheduler.lr(), s2_mom);
    for (k, st) in &restored.optimizer {
        or_.buffers.insert(k.clone(), st.to_tensor()?);
    }
    let mut sr = restored.scheduler;
    let mut rng_r = SplitMix64Rng::from_bytes(&restored.rng_state)?;
    let cursor = restored.cursor;
    let mut res_loss = 0.0_f64;
    let mut res_lr = 0.0_f64;
    let mut fg2 = 0.0_f32;
    let mut rv1 = 0.0_f64;
    let mut rv2 = 0.0_f64;
    for step_idx in cursor..batches.len() {
        let (l, lr_v, fg) = run_s2_step(
            &mut mr,
            &mut or_,
            &mut sr,
            &mut rng_r,
            &resumed_frozen,
            &resumed_trainable,
            &batches[step_idx],
        )?;
        if step_idx == cursor {
            res_loss = l;
            res_lr = lr_v;
        }
        fg2 = fg2.max(fg);
        if step_idx == 1 {
            rv1 = eval_s2(&mr)?;
        } else if step_idx == 3 {
            rv2 = eval_s2(&mr)?;
        }
    }
    if rng_u.state != rng_r.state {
        return Err(req_err("rng_state", "续训随机流状态与连续运行不一致"));
    }
    let res_sel = if rv1 <= rv2 { 1usize } else { 2usize };

    let mut frozen_diff = 0.0_f32;
    for name in &frozen_names {
        let d = max_abs_diff(&mr.parameters()[name], &s1_weights[name])?;
        frozen_diff = frozen_diff.max(d);
    }
    let mut incomplete = ckpt_json.clone();
    incomplete.as_object_mut().unwrap().remove("optimizer");
    let incomp_err = match strict_resume_validate(&incomplete, "dual_s2_v1") {
        Err(_) => "ValueError",
        Ok(_) => return Err(req_err("incomplete", "未拒绝残缺续训检查点")),
    };
    let mismatch_err = match strict_resume_validate(&ckpt_json, "wrong_tag") {
        Err(_) => "ValueError",
        Ok(_) => return Err(req_err("config_mismatch", "未拒绝标签不匹配的检查点")),
    };

    Ok(json!({
        "stage1_final_weights": named_to_json(&s1_weights)?,
        "frozen_names": frozen_names,
        "frozen_grad_max_abs": fg1.max(fg2),
        "frozen_weight_diff": frozen_diff,
        "uninterrupted_next_batch_indices": batches[1],
        "resumed_next_batch_indices": batches[cursor],
        "uninterrupted_lr": unint_lr,
        "resumed_lr": res_lr,
        "uninterrupted_loss": unint_loss,
        "resumed_loss": res_loss,
        "uninterrupted_weights": named_to_json(mu.parameters())?,
        "resumed_weights": named_to_json(mr.parameters())?,
        "uninterrupted_selected_epoch": unint_sel,
        "resumed_selected_epoch": res_sel,
        "incomplete_checkpoint_rejected": incomp_err,
        "config_mismatch_rejected": mismatch_err,
    }))
}

pub fn run_reference_json(raw: &str, ctx: &RunContext) -> Result<Value, FutureCvError> {
    ctx.check()?;
    let request: Value = serde_json::from_str(raw).map_err(j_err)?;
    let id = req(&request, "id")?
        .as_str()
        .ok_or_else(|| req_err("id", "须为字符串"))?;
    let branch = req(&request, "branch")?
        .as_str()
        .ok_or_else(|| req_err("branch", "须为字符串"))?;
    let inputs = req(&request, "inputs")?;
    if id == DUAL_INPUT_TRAINER_ID {
        return match branch {
            "loss_and_mask" => run_dual_loss_and_mask(inputs, ctx),
            "accum_clip_schedule" => run_dual_accum_clip_schedule(inputs, ctx),
            b if b.starts_with("stage_freeze_resume_") => run_dual_stage_freeze_resume(inputs, ctx),
            other => Err(req_err(
                "branch",
                format!("不支持的双输入训练分支：{other}"),
            )),
        };
    }
    let canonical = FutureCvModel::canonical_id_for(id)?;
    match branch {
        "contract" => run_contract(canonical, inputs),
        b if b.starts_with("train_") => run_train(canonical, inputs, ctx),
        other => Err(req_err("branch", format!("不支持的参考分支：{other}"))),
    }
}
