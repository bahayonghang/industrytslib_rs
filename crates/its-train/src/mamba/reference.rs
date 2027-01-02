//! `4.0.1-cpu-6`（#22，方案 A）Mamba-1 离线参考 JSON 分派实现。

use candle_core::{DType, Device, Tensor, Var};
use its_core::{Error, RunContext};
use its_models::mamba::its_nn;
use its_models::mamba::{
    ITRANSFORMER_MAMBA_MOE_ID, ITransformerMambaMoe, ITransformerMambaMoeConfig, MAMBA_ID,
    MAMBA_SIMPLE_ID, MAMBA_SOFT_ID, Mamba, MambaConfig, MambaError, MambaErrorKind, MambaModel,
    MambaSimple, MambaSimpleConfig, MambaSoftSensor, MambaSoftSensorConfig, NamedTensors,
    PINNED_MAMBA_SSM_REV, POWER_MAMBA_ID, PowerMamba, PowerMambaConfig,
};
use its_nn::mamba::{MambaBlock, selective_scan_f32};
use its_nn::revin::RevIN;
use its_nn::tensor_ops::var_along_dim;
use serde_json::{Map, Value, json};

use super::{
    AdamOptimizer, c_err, mse_loss, parse_bool_matrix, parse_f32_tensor, parse_init_spec,
    require_obj_field, require_str, require_u64, require_usize, run_train_branch,
    tensor_all_finite, tensor_l2_f64, tensor_to_json, tensors_bit_equal,
};

fn block_params_map(prefix: &str, block: &MambaBlock) -> NamedTensors {
    let mut m = NamedTensors::new();
    m.insert(
        format!("{prefix}.in_proj.weight"),
        block.in_proj_weight.clone(),
    );
    if let Some(b) = &block.in_proj_bias {
        m.insert(format!("{prefix}.in_proj.bias"), b.clone());
    }
    m.insert(
        format!("{prefix}.conv1d.weight"),
        block.conv1d_weight.clone(),
    );
    if let Some(b) = &block.conv1d_bias {
        m.insert(format!("{prefix}.conv1d.bias"), b.clone());
    }
    m.insert(
        format!("{prefix}.x_proj.weight"),
        block.x_proj_weight.clone(),
    );
    m.insert(
        format!("{prefix}.dt_proj.weight"),
        block.dt_proj_weight.clone(),
    );
    m.insert(format!("{prefix}.dt_proj.bias"), block.dt_proj_bias.clone());
    m.insert(format!("{prefix}.A_log"), block.a_log.clone());
    m.insert(format!("{prefix}.D"), block.d_skip.clone());
    m.insert(
        format!("{prefix}.out_proj.weight"),
        block.out_proj_weight.clone(),
    );
    if let Some(b) = &block.out_proj_bias {
        m.insert(format!("{prefix}.out_proj.bias"), b.clone());
    }
    m
}

fn block_with_vars(
    template: &MambaBlock,
    prefix: &str,
    opt: &AdamOptimizer,
    origin: &str,
) -> Result<MambaBlock, MambaError> {
    let m = opt.params_map();
    let get = |s: &str| -> Result<Tensor, MambaError> {
        let k = format!("{prefix}.{s}");
        m.get(&k).cloned().ok_or_else(|| {
            MambaError::new(
                MambaErrorKind::IncompatibleCheckpoint,
                k,
                origin,
                "缺少块变量",
            )
        })
    };
    Ok(MambaBlock {
        cfg: template.cfg.clone(),
        in_proj_weight: get("in_proj.weight")?,
        in_proj_bias: template
            .in_proj_bias
            .as_ref()
            .map(|_| get("in_proj.bias"))
            .transpose()?,
        conv1d_weight: get("conv1d.weight")?,
        conv1d_bias: template
            .conv1d_bias
            .as_ref()
            .map(|_| get("conv1d.bias"))
            .transpose()?,
        x_proj_weight: get("x_proj.weight")?,
        dt_proj_weight: get("dt_proj.weight")?,
        dt_proj_bias: get("dt_proj.bias")?,
        a_log: get("A_log")?,
        d_skip: get("D")?,
        out_proj_weight: get("out_proj.weight")?,
        out_proj_bias: template
            .out_proj_bias
            .as_ref()
            .map(|_| get("out_proj.bias"))
            .transpose()?,
    })
}

fn block_grad_l2(
    opt: &AdamOptimizer,
    prefix: &str,
    grads: &candle_core::backprop::GradStore,
    origin: &str,
) -> Result<Map<String, Value>, MambaError> {
    let full = opt.grad_l2_map(grads, origin)?;
    let strip = format!("{prefix}.");
    let mut out = Map::new();
    for (k, v) in full {
        let short = k.strip_prefix(&strip).unwrap_or(&k).to_owned();
        out.insert(short, v);
    }
    Ok(out)
}

pub(crate) fn check_module_scan_chunk(
    block: &MambaBlock,
    x_raw: &Tensor,
    split_at: usize,
    origin: &str,
) -> Result<Map<String, Value>, MambaError> {
    let (batch, seq_len, _dim) = x_raw.dims3().map_err(|e| c_err(origin, "x", e))?;
    if split_at == 0 || split_at >= seq_len {
        return Err(MambaError::new(
            MambaErrorKind::InvalidInput,
            "split_at",
            origin,
            "split_at 越界",
        ));
    }
    let prefix = "b";
    let pmap = block_params_map(prefix, block);
    let opt_w = AdamOptimizer::new(&pmap, 1e-3, origin)?;
    let bw = block_with_vars(block, prefix, &opt_w, origin)?;
    let xw_var = Var::from_tensor(x_raw).map_err(|e| c_err(origin, "xw", e))?;
    let w_res = bw
        .forward_with_state(xw_var.as_tensor(), None, None, false)
        .map_err(|e| c_err(origin, "whole", e))?;
    let w_loss = w_res
        .out
        .sum_all()
        .and_then(|s| s.add(&w_res.ssm_state.sum_all()?.affine(0.5, 0.0)?))
        .and_then(|s| s.add(&w_res.conv_state.sum_all()?.affine(0.25, 0.0)?))
        .map_err(|e| c_err(origin, "w_loss", e))?;
    let w_grads = w_loss.backward().map_err(|e| c_err(origin, "w_bwd", e))?;
    let w_ig = w_grads.get(xw_var.as_tensor()).ok_or_else(|| {
        MambaError::new(MambaErrorKind::Tensor, "w_ig", origin, "缺少整段输入梯度")
    })?;
    let w_pg = block_grad_l2(&opt_w, prefix, &w_grads, origin)?;

    let opt_c = AdamOptimizer::new(&pmap, 1e-3, origin)?;
    let bc = block_with_vars(block, prefix, &opt_c, origin)?;
    let xc_var = Var::from_tensor(x_raw).map_err(|e| c_err(origin, "xc", e))?;
    let c1 = bc
        .forward_with_state(
            &xc_var
                .as_tensor()
                .narrow(1, 0, split_at)
                .map_err(|e| c_err(origin, "c1_in", e))?,
            None,
            None,
            false,
        )
        .map_err(|e| c_err(origin, "c1", e))?;
    let c2 = bc
        .forward_with_state(
            &xc_var
                .as_tensor()
                .narrow(1, split_at, seq_len - split_at)
                .map_err(|e| c_err(origin, "c2_in", e))?,
            Some(&c1.conv_state),
            Some(&c1.ssm_state),
            false,
        )
        .map_err(|e| c_err(origin, "c2", e))?;
    let c_out = Tensor::cat(&[&c1.out, &c2.out], 1).map_err(|e| c_err(origin, "c_out", e))?;
    let c_loss = c_out
        .sum_all()
        .and_then(|s| s.add(&c2.ssm_state.sum_all()?.affine(0.5, 0.0)?))
        .and_then(|s| s.add(&c2.conv_state.sum_all()?.affine(0.25, 0.0)?))
        .map_err(|e| c_err(origin, "c_loss", e))?;
    let c_grads = c_loss.backward().map_err(|e| c_err(origin, "c_bwd", e))?;
    let c_ig = c_grads.get(xc_var.as_tensor()).ok_or_else(|| {
        MambaError::new(MambaErrorKind::Tensor, "c_ig", origin, "缺少分块输入梯度")
    })?;
    let c_pg = block_grad_l2(&opt_c, prefix, &c_grads, origin)?;

    let di = block.d_inner();
    let xa = x_raw.affine(2.0, 2.5).map_err(|e| c_err(origin, "xa", e))?;
    let xb = x_raw
        .affine(-1.0, 1.5)
        .map_err(|e| c_err(origin, "xb", e))?;
    let cold_b = block
        .forward_with_state(&xb, None, None, false)
        .map_err(|e| c_err(origin, "cold_b", e))?;
    let dirty_a = block
        .forward_with_state(&xa, None, None, false)
        .map_err(|e| c_err(origin, "dirty_a", e))?;
    let dirty_b = block
        .forward_with_state(
            &xb,
            Some(&dirty_a.conv_state),
            Some(&dirty_a.ssm_state),
            false,
        )
        .map_err(|e| c_err(origin, "dirty_b", e))?;
    let zc = Tensor::zeros((batch, di, block.cfg.d_conv), DType::F32, &Device::Cpu)
        .map_err(|e| c_err(origin, "zc", e))?;
    let zs = Tensor::zeros((batch, di, block.cfg.d_state), DType::F32, &Device::Cpu)
        .map_err(|e| c_err(origin, "zs", e))?;
    let reset_b = block
        .forward_with_state(&xb, Some(&zc), Some(&zs), false)
        .map_err(|e| c_err(origin, "reset_b", e))?;
    let reset_exact = tensors_bit_equal(&reset_b.out, &cold_b.out, origin, "reset_out")?
        && tensors_bit_equal(
            &reset_b.conv_state,
            &cold_b.conv_state,
            origin,
            "reset_conv",
        )?
        && tensors_bit_equal(&reset_b.ssm_state, &cold_b.ssm_state, origin, "reset_ssm")?;
    let unreset_diff = tensor_l2_f64(
        &dirty_b
            .out
            .sub(&cold_b.out)
            .map_err(|e| c_err(origin, "unreset", e))?,
        origin,
        "unreset_diff",
    )?;

    let mut out = Map::new();
    out.insert(
        "whole_out".into(),
        tensor_to_json(&w_res.out, origin, "whole_out")?,
    );
    out.insert(
        "chunked_out".into(),
        tensor_to_json(&c_out, origin, "chunked_out")?,
    );
    out.insert(
        "whole_conv_state".into(),
        tensor_to_json(&w_res.conv_state, origin, "whole_conv_state")?,
    );
    out.insert(
        "chunked_conv_state".into(),
        tensor_to_json(&c2.conv_state, origin, "chunked_conv_state")?,
    );
    out.insert(
        "whole_ssm_state".into(),
        tensor_to_json(&w_res.ssm_state, origin, "whole_ssm_state")?,
    );
    out.insert(
        "chunked_ssm_state".into(),
        tensor_to_json(&c2.ssm_state, origin, "chunked_ssm_state")?,
    );
    out.insert(
        "whole_input_grad".into(),
        tensor_to_json(w_ig, origin, "whole_input_grad")?,
    );
    out.insert(
        "chunked_input_grad".into(),
        tensor_to_json(c_ig, origin, "chunked_input_grad")?,
    );
    out.insert("whole_param_grad_l2".into(), Value::Object(w_pg));
    out.insert("chunked_param_grad_l2".into(), Value::Object(c_pg));
    out.insert("reset_vs_cold_exact_zero".into(), json!(reset_exact));
    out.insert("unreset_diff_norm".into(), json!(unreset_diff));
    Ok(out)
}

fn check_unsupported_tasks(
    is_simple: bool,
    cfg_json: &Value,
    origin: &str,
) -> Result<Map<String, Value>, MambaError> {
    let mut errs = Map::new();
    for bad in [
        "imputation",
        "classification",
        "anomaly_detection",
        "unknown",
    ] {
        let mut c = cfg_json.clone();
        if let Some(obj) = c.as_object_mut() {
            obj.insert("task_name".into(), Value::String(bad.to_owned()));
        }
        let res = if is_simple {
            let cfg: MambaSimpleConfig = serde_json::from_value(c).map_err(|_| {
                MambaError::new(
                    MambaErrorKind::InvalidConfig,
                    "config",
                    origin,
                    "MambaSimple 配置反序列化失败",
                )
            })?;
            cfg.validate()
        } else {
            let cfg: MambaConfig = serde_json::from_value(c).map_err(|_| {
                MambaError::new(
                    MambaErrorKind::InvalidConfig,
                    "config",
                    origin,
                    "Mamba 配置反序列化失败",
                )
            })?;
            cfg.validate()
        };
        let status = match res {
            Ok(()) => "accepted",
            Err(e) if e.kind == MambaErrorKind::UnsupportedTask => "returns_none",
            Err(e) => return Err(e),
        };
        errs.insert(bad.to_owned(), json!(status));
    }
    Ok(errs)
}

fn mamba_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, MambaError> {
    ctx.check().map_err(MambaError::from)?;
    let id = MAMBA_ID;
    let cfg_json = require_obj_field(inputs, "config", id)?;
    let cfg: MambaConfig = serde_json::from_value(cfg_json.clone()).map_err(|_| {
        MambaError::new(
            MambaErrorKind::InvalidConfig,
            "config",
            id,
            "Mamba 配置非法",
        )
    })?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id)?;
    let model = Mamba::init(cfg.clone(), &spec, seed)?;
    let x = parse_f32_tensor(require_obj_field(inputs, "x", id)?, "x", id)?;
    let mark = parse_f32_tensor(require_obj_field(inputs, "mark", id)?, "mark", id)?;
    let const_x = parse_f32_tensor(require_obj_field(inputs, "const_x", id)?, "const_x", id)?;

    let x_var = Var::from_tensor(&x).map_err(|e| c_err(id, "x_var", e))?;
    let (out_wm, mean_enc, std_enc) = model.forward_with_stats(x_var.as_tensor(), Some(&mark))?;
    let grads = out_wm
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| c_err(id, "bwd", e))?;
    let ig = grads
        .get(x_var.as_tensor())
        .ok_or_else(|| MambaError::new(MambaErrorKind::Tensor, "ig", id, "缺少输入梯度"))?;
    let bwd_ok = tensor_all_finite(ig, id, "ig")? && tensor_l2_f64(ig, id, "ig")? > 0.0;

    let out_nm = model.forward_default(&x, None)?;
    let perm_x = Tensor::cat(
        &[
            &x.narrow(0, 1, 1).map_err(|e| c_err(id, "p1", e))?,
            &x.narrow(0, 0, 1).map_err(|e| c_err(id, "p0", e))?,
        ],
        0,
    )
    .map_err(|e| c_err(id, "perm_x", e))?;
    let perm_m = Tensor::cat(
        &[
            &mark.narrow(0, 1, 1).map_err(|e| c_err(id, "pm1", e))?,
            &mark.narrow(0, 0, 1).map_err(|e| c_err(id, "pm0", e))?,
        ],
        0,
    )
    .map_err(|e| c_err(id, "perm_m", e))?;
    let perm_out = model.forward_default(&perm_x, Some(&perm_m))?;
    let const_out = model.forward_default(&const_x, None)?;
    let short_m = Mamba::init(
        MambaConfig {
            task_name: "short_term_forecast".into(),
            ..cfg
        },
        &spec,
        seed,
    )?;
    let short_out = short_m.forward_default(&x, Some(&mark))?;
    let unsup = check_unsupported_tasks(false, cfg_json, id)?;

    Ok(json!({
        "pinned_mamba_ssm_rev": PINNED_MAMBA_SSM_REV,
        "compute_layer": "mamba_ssm_cpu_ref",
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "output_no_mark": tensor_to_json(&out_nm, id, "output_no_mark")?,
        "output_with_mark": tensor_to_json(&out_wm, id, "output_with_mark")?,
        "short_term_output": tensor_to_json(&short_out, id, "short_term_output")?,
        "mean_enc": tensor_to_json(&mean_enc, id, "mean_enc")?,
        "std_enc": tensor_to_json(&std_enc, id, "std_enc")?,
        "permuted_output": tensor_to_json(&perm_out, id, "permuted_output")?,
        "const_output": tensor_to_json(&const_out, id, "const_output")?,
        "const_all_finite": tensor_all_finite(&const_out, id, "const_output")?,
        "unsupported_task_errors": unsup,
    }))
}

fn mamba_scan(inputs: &Value, ctx: &RunContext) -> Result<Value, MambaError> {
    ctx.check().map_err(MambaError::from)?;
    let id = MAMBA_ID;
    let cfg: MambaConfig = serde_json::from_value(require_obj_field(inputs, "config", id)?.clone())
        .map_err(|_| {
            MambaError::new(
                MambaErrorKind::InvalidConfig,
                "config",
                id,
                "Mamba 配置非法",
            )
        })?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id)?;
    let x = parse_f32_tensor(require_obj_field(inputs, "x", id)?, "x", id)?;
    let mark = parse_f32_tensor(require_obj_field(inputs, "mark", id)?, "mark", id)?;
    let split_at = require_usize(inputs, "split_at", id)?;
    let model = Mamba::init(cfg, &spec, seed)?;
    let emb = model
        .embedding
        .forward(&x, Some(&mark))
        .map_err(|e| c_err(id, "emb", e))?;
    let mut out = check_module_scan_chunk(&model.mamba, &emb, split_at, id)?;

    let (batch, seq_len, _dim) = emb.dims3().map_err(|e| c_err(id, "emb", e))?;
    let di = model.mamba.d_inner();
    let mut cs = Tensor::zeros(
        (batch, di, model.mamba.cfg.d_conv),
        DType::F32,
        &Device::Cpu,
    )
    .map_err(|e| c_err(id, "cs", e))?;
    let mut ss = Tensor::zeros(
        (batch, di, model.mamba.cfg.d_state),
        DType::F32,
        &Device::Cpu,
    )
    .map_err(|e| c_err(id, "ss", e))?;
    let mut outs = Vec::with_capacity(seq_len);
    for t in 0..seq_len {
        let xt = emb.narrow(1, t, 1).map_err(|e| c_err(id, "xt", e))?;
        let (so, ncs, nss) = model
            .mamba
            .step(&xt, &cs, &ss)
            .map_err(|e| c_err(id, "step", e))?;
        cs = ncs;
        ss = nss;
        outs.push(so);
    }
    let refs: Vec<&Tensor> = outs.iter().collect();
    let step_all = Tensor::cat(&refs, 1).map_err(|e| c_err(id, "step_all", e))?;
    out.insert(
        "step_out".into(),
        tensor_to_json(&step_all, id, "step_out")?,
    );
    out.insert(
        "step_conv_state".into(),
        tensor_to_json(&cs, id, "step_conv_state")?,
    );
    out.insert(
        "step_ssm_state".into(),
        tensor_to_json(&ss, id, "step_ssm_state")?,
    );
    Ok(Value::Object(out))
}

fn mamba_simple_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, MambaError> {
    ctx.check().map_err(MambaError::from)?;
    let id = MAMBA_SIMPLE_ID;
    let cfg_json = require_obj_field(inputs, "config", id)?;
    let cfg: MambaSimpleConfig = serde_json::from_value(cfg_json.clone()).map_err(|_| {
        MambaError::new(
            MambaErrorKind::InvalidConfig,
            "config",
            id,
            "MambaSimple 配置非法",
        )
    })?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id)?;
    let model = MambaSimple::init(cfg.clone(), &spec, seed)?;
    let x = parse_f32_tensor(require_obj_field(inputs, "x", id)?, "x", id)?;
    let mark = parse_f32_tensor(require_obj_field(inputs, "mark", id)?, "mark", id)?;
    let const_x = parse_f32_tensor(require_obj_field(inputs, "const_x", id)?, "const_x", id)?;

    let x_var = Var::from_tensor(&x).map_err(|e| c_err(id, "x_var", e))?;
    let (out_wm, mean_enc, std_enc) = model.forward_with_stats(x_var.as_tensor(), Some(&mark))?;
    let grads = out_wm
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| c_err(id, "bwd", e))?;
    let ig = grads
        .get(x_var.as_tensor())
        .ok_or_else(|| MambaError::new(MambaErrorKind::Tensor, "ig", id, "缺少输入梯度"))?;
    let bwd_ok = tensor_all_finite(ig, id, "ig")? && tensor_l2_f64(ig, id, "ig")? > 0.0;

    let out_nm = model.forward_default(&x, None)?;
    let perm_x = Tensor::cat(
        &[
            &x.narrow(0, 1, 1).map_err(|e| c_err(id, "p1", e))?,
            &x.narrow(0, 0, 1).map_err(|e| c_err(id, "p0", e))?,
        ],
        0,
    )
    .map_err(|e| c_err(id, "perm_x", e))?;
    let perm_m = Tensor::cat(
        &[
            &mark.narrow(0, 1, 1).map_err(|e| c_err(id, "pm1", e))?,
            &mark.narrow(0, 0, 1).map_err(|e| c_err(id, "pm0", e))?,
        ],
        0,
    )
    .map_err(|e| c_err(id, "perm_m", e))?;
    let perm_out = model.forward_default(&perm_x, Some(&perm_m))?;
    let const_out = model.forward_default(&const_x, None)?;
    let short_m = MambaSimple::init(
        MambaSimpleConfig {
            task_name: "short_term_forecast".into(),
            ..cfg
        },
        &spec,
        seed,
    )?;
    let short_out = short_m.forward_default(&x, Some(&mark))?;
    let unsup = check_unsupported_tasks(true, cfg_json, id)?;

    Ok(json!({
        "pinned_mamba_ssm_rev": PINNED_MAMBA_SSM_REV,
        "compute_layer": "mamba_simple_cpu_native",
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "output_no_mark": tensor_to_json(&out_nm, id, "output_no_mark")?,
        "output_with_mark": tensor_to_json(&out_wm, id, "output_with_mark")?,
        "short_term_output": tensor_to_json(&short_out, id, "short_term_output")?,
        "mean_enc": tensor_to_json(&mean_enc, id, "mean_enc")?,
        "std_enc": tensor_to_json(&std_enc, id, "std_enc")?,
        "permuted_output": tensor_to_json(&perm_out, id, "permuted_output")?,
        "const_output": tensor_to_json(&const_out, id, "const_output")?,
        "const_all_finite": tensor_all_finite(&const_out, id, "const_output")?,
        "unsupported_task_errors": unsup,
    }))
}

fn mamba_simple_scan(inputs: &Value, ctx: &RunContext) -> Result<Value, MambaError> {
    ctx.check().map_err(MambaError::from)?;
    let id = MAMBA_SIMPLE_ID;
    let cfg: MambaSimpleConfig =
        serde_json::from_value(require_obj_field(inputs, "config", id)?.clone()).map_err(|_| {
            MambaError::new(
                MambaErrorKind::InvalidConfig,
                "config",
                id,
                "MambaSimple 配置非法",
            )
        })?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id)?;
    let x = parse_f32_tensor(require_obj_field(inputs, "x", id)?, "x", id)?;
    let mark = parse_f32_tensor(require_obj_field(inputs, "mark", id)?, "mark", id)?;
    let split_at = require_usize(inputs, "split_at", id)?;
    let model = MambaSimple::init(cfg, &spec, seed)?;
    let emb_norm = model.layers[0]
        .norm
        .forward(
            &model
                .embedding
                .forward(&x, Some(&mark))
                .map_err(|e| c_err(id, "emb", e))?,
        )
        .map_err(|e| c_err(id, "emb_norm", e))?;
    let mixer = &model.layers[0].mixer;
    let mut out = check_module_scan_chunk(mixer, &emb_norm, split_at, id)?;

    // 提取逐步隐态、skip_term 与 selective_scan 反传梯度。
    let di = mixer.d_inner();
    let xz = its_nn::tensor_ops::linear_nd_f32(&emb_norm, &mixer.in_proj_weight, None)
        .and_then(|t| t.transpose(1, 2)?.contiguous())
        .map_err(|e| c_err(id, "xz", e))?;
    let x_part = xz.narrow(1, 0, di).map_err(|e| c_err(id, "x_part", e))?;
    let (u_raw, _) = its_nn::mamba::block::depthwise_conv1d_causal_f32(
        &x_part,
        &mixer.conv1d_weight,
        mixer.conv1d_bias.as_ref(),
        None,
    )
    .map_err(|e| c_err(id, "conv", e))?;
    let u_act = its_nn::mamba::silu_f32(&u_raw).map_err(|e| c_err(id, "silu", e))?;
    let x_dbl = its_nn::tensor_ops::linear_nd_f32(
        &u_act.transpose(1, 2).map_err(|e| c_err(id, "u_t", e))?,
        &mixer.x_proj_weight,
        None,
    )
    .map_err(|e| c_err(id, "x_dbl", e))?;
    let dt_raw = x_dbl
        .narrow(2, 0, mixer.cfg.dt_rank)
        .map_err(|e| c_err(id, "dt_raw", e))?;
    let b_raw = x_dbl
        .narrow(2, mixer.cfg.dt_rank, mixer.cfg.d_state)
        .map_err(|e| c_err(id, "b_raw", e))?;
    let c_raw = x_dbl
        .narrow(2, mixer.cfg.dt_rank + mixer.cfg.d_state, mixer.cfg.d_state)
        .map_err(|e| c_err(id, "c_raw", e))?;
    let dt = its_nn::mamba::softplus_f32(
        &its_nn::tensor_ops::linear_nd_f32(
            &dt_raw,
            &mixer.dt_proj_weight,
            Some(&mixer.dt_proj_bias),
        )
        .map_err(|e| c_err(id, "dt_proj", e))?,
    )
    .and_then(|t| t.transpose(1, 2)?.contiguous())
    .map_err(|e| c_err(id, "dt", e))?;
    let b_mat = b_raw
        .transpose(1, 2)
        .and_then(|t| t.contiguous())
        .map_err(|e| c_err(id, "b", e))?;
    let c_mat = c_raw
        .transpose(1, 2)
        .and_then(|t| t.contiguous())
        .map_err(|e| c_err(id, "c", e))?;

    let u_var = Var::from_tensor(&u_act).map_err(|e| c_err(id, "u_var", e))?;
    let dt_var = Var::from_tensor(&dt).map_err(|e| c_err(id, "dt_var", e))?;
    let a_log_var = Var::from_tensor(&mixer.a_log).map_err(|e| c_err(id, "a_var", e))?;
    let b_var = Var::from_tensor(&b_mat).map_err(|e| c_err(id, "b_var", e))?;
    let c_var = Var::from_tensor(&c_mat).map_err(|e| c_err(id, "c_var", e))?;
    let d_var = Var::from_tensor(&mixer.d_skip).map_err(|e| c_err(id, "d_var", e))?;
    let a_mat = a_log_var
        .as_tensor()
        .exp()
        .and_then(|t| t.neg())
        .map_err(|e| c_err(id, "a_mat", e))?;
    let scan_res = selective_scan_f32(
        u_var.as_tensor(),
        dt_var.as_tensor(),
        &a_mat,
        b_var.as_tensor(),
        c_var.as_tensor(),
        Some(d_var.as_tensor()),
        None,
        None,
        false,
        None,
        true,
    )
    .map_err(|e| c_err(id, "scan_ref", e))?;
    let grads = scan_res
        .out
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| c_err(id, "scan_bwd", e))?;
    let steps = scan_res.step_states.ok_or_else(|| {
        MambaError::new(MambaErrorKind::Tensor, "step_states", id, "缺少逐步隐态")
    })?;
    let skip = u_act
        .broadcast_mul(
            &mixer
                .d_skip
                .reshape((1, di, 1))
                .map_err(|e| c_err(id, "d_shape", e))?,
        )
        .map_err(|e| c_err(id, "skip_term", e))?;

    let get_g = |v: &Var, k: &str| -> Result<Value, MambaError> {
        let g = grads.get(v.as_tensor()).ok_or_else(|| {
            MambaError::new(MambaErrorKind::Tensor, k, id, format!("缺少扫描梯度 {k}"))
        })?;
        tensor_to_json(g, id, k)
    };
    out.insert(
        "step_states".into(),
        tensor_to_json(&steps, id, "step_states")?,
    );
    out.insert("skip_term".into(), tensor_to_json(&skip, id, "skip_term")?);
    out.insert(
        "scan_out_ref".into(),
        tensor_to_json(&scan_res.out, id, "scan_out_ref")?,
    );
    out.insert(
        "scan_out_native".into(),
        tensor_to_json(&scan_res.out, id, "scan_out_native")?,
    );
    out.insert("scan_grad_u".into(), get_g(&u_var, "scan_grad_u")?);
    out.insert("scan_grad_delta".into(), get_g(&dt_var, "scan_grad_delta")?);
    out.insert(
        "scan_grad_a_log".into(),
        get_g(&a_log_var, "scan_grad_a_log")?,
    );
    out.insert("scan_grad_b".into(), get_g(&b_var, "scan_grad_b")?);
    out.insert("scan_grad_c".into(), get_g(&c_var, "scan_grad_c")?);
    out.insert("scan_grad_d".into(), get_g(&d_var, "scan_grad_d")?);

    // 单步 Adam 更新 L2（剥离 "b." 前缀以匹配 Python mixer 参数键名）。
    let pmap = block_params_map("b", mixer);
    let mut opt = AdamOptimizer::new(&pmap, 1e-3, id)?;
    let bm = block_with_vars(mixer, "b", &opt, id)?;
    let cb_out = bm.forward(&emb_norm).map_err(|e| c_err(id, "cb_out", e))?;
    let loss = cb_out
        .sqr()
        .and_then(|t| t.mean_all())
        .map_err(|e| c_err(id, "cb_loss", e))?;
    let cb_grads = loss.backward().map_err(|e| c_err(id, "cb_bwd", e))?;
    opt.step(&cb_grads, id)?;
    let full_l2 = opt.param_l2_map(id)?;
    let mut short_l2 = Map::new();
    for (k, v) in full_l2 {
        short_l2.insert(k.strip_prefix("b.").unwrap_or(&k).to_owned(), v);
    }
    out.insert("one_step_updated_l2".into(), Value::Object(short_l2));
    Ok(Value::Object(out))
}

fn mamba_soft_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, MambaError> {
    ctx.check().map_err(MambaError::from)?;
    let id = MAMBA_SOFT_ID;
    let cfg: MambaSoftSensorConfig =
        serde_json::from_value(require_obj_field(inputs, "config", id)?.clone()).map_err(|_| {
            MambaError::new(
                MambaErrorKind::InvalidConfig,
                "config",
                id,
                "MambaSoftSensor 配置非法",
            )
        })?;
    let alt_cfg: MambaSoftSensorConfig = serde_json::from_value(
        require_obj_field(inputs, "alt_config", id)?.clone(),
    )
    .map_err(|_| {
        MambaError::new(
            MambaErrorKind::InvalidConfig,
            "alt_config",
            id,
            "alt_config 非法",
        )
    })?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id)?;
    let model = MambaSoftSensor::init(cfg, &spec, seed)?;
    let alt_model = MambaSoftSensor::init(alt_cfg, &spec, seed)?;
    let x = parse_f32_tensor(require_obj_field(inputs, "x", id)?, "x", id)?;
    let mask = parse_bool_matrix(
        require_obj_field(inputs, "src_key_padding_mask", id)?,
        "src_key_padding_mask",
        id,
    )?;
    let const_x = parse_f32_tensor(require_obj_field(inputs, "const_x", id)?, "const_x", id)?;

    let x_var = Var::from_tensor(&x).map_err(|e| c_err(id, "x_var", e))?;
    let det_nm = model.forward_detailed(x_var.as_tensor(), None)?;
    let grads = det_nm
        .output
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| c_err(id, "bwd", e))?;
    let ig = grads
        .get(x_var.as_tensor())
        .ok_or_else(|| MambaError::new(MambaErrorKind::Tensor, "ig", id, "缺少输入梯度"))?;
    let bwd_ok = tensor_all_finite(ig, id, "ig")? && tensor_l2_f64(ig, id, "ig")? > 0.0;

    let out_wm = model.predict_with_mask(&x, Some(&mask))?;
    let perm_x = Tensor::cat(
        &[
            &x.narrow(0, 1, 1).map_err(|e| c_err(id, "p1", e))?,
            &x.narrow(0, 0, 1).map_err(|e| c_err(id, "p0", e))?,
        ],
        0,
    )
    .map_err(|e| c_err(id, "perm_x", e))?;
    let perm_mask = vec![mask[1].clone(), mask[0].clone()];
    let perm_out = model.predict_with_mask(&perm_x, Some(&perm_mask))?;
    let const_out = model.predict_with_mask(&const_x, None)?;
    let alt_out = alt_model.predict_with_mask(&x, None)?;
    let bad_mask = vec![vec![false; 3], vec![false; 3]];
    // 上游 PyTorch 对非法掩码抛出 RuntimeError；Rust 归类为 InvalidInput，此处仅转换该预期错误。
    let invalid_mask_error = match model.predict_with_mask(&x, Some(&bad_mask)) {
        Ok(_) => "accepted",
        Err(e) if e.kind == MambaErrorKind::InvalidInput => "RuntimeError",
        Err(e) => return Err(e),
    };
    let mut layer_outputs = Vec::with_capacity(det_nm.layer_outputs.len());
    for (i, lo) in det_nm.layer_outputs.iter().enumerate() {
        layer_outputs.push(tensor_to_json(lo, id, &format!("layer_outputs.{i}"))?);
    }

    Ok(json!({
        "pinned_mamba_ssm_rev": PINNED_MAMBA_SSM_REV,
        "compute_layer": "mamba_ssm_cpu_ref",
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "output_no_mask": tensor_to_json(&det_nm.output, id, "output_no_mask")?,
        "output_with_mask": tensor_to_json(&out_wm, id, "output_with_mask")?,
        "layer_outputs": layer_outputs,
        "final_norm_out": tensor_to_json(&det_nm.final_norm_out, id, "final_norm_out")?,
        "pooled_out": tensor_to_json(&det_nm.pooled_out, id, "pooled_out")?,
        "permuted_output": tensor_to_json(&perm_out, id, "permuted_output")?,
        "alt_config_output": tensor_to_json(&alt_out, id, "alt_config_output")?,
        "const_output": tensor_to_json(&const_out, id, "const_output")?,
        "const_all_finite": tensor_all_finite(&const_out, id, "const_output")?,
        "invalid_mask_error": invalid_mask_error,
    }))
}

fn mamba_soft_scan(inputs: &Value, ctx: &RunContext) -> Result<Value, MambaError> {
    ctx.check().map_err(MambaError::from)?;
    let id = MAMBA_SOFT_ID;
    let cfg: MambaSoftSensorConfig =
        serde_json::from_value(require_obj_field(inputs, "config", id)?.clone()).map_err(|_| {
            MambaError::new(
                MambaErrorKind::InvalidConfig,
                "config",
                id,
                "MambaSoftSensor 配置非法",
            )
        })?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id)?;
    let split_at = require_usize(inputs, "split_at", id)?;
    let x = parse_f32_tensor(require_obj_field(inputs, "x", id)?, "x", id)?;
    let (batch, seq_len, _) = x.dims3().map_err(|e| c_err(id, "x", e))?;
    let model = MambaSoftSensor::init(cfg.clone(), &spec, seed)?;
    let base_params = model.named_parameters();
    let pe_buf = model.f32_buffers();

    let opt_w = AdamOptimizer::new(&base_params, 1e-3, id)?;
    let mw = MambaSoftSensor::from_state(cfg.clone(), &opt_w.params_map(), Some(&pe_buf))?;
    let xw_var = Var::from_tensor(&x).map_err(|e| c_err(id, "xw", e))?;
    let (hw, sw) = mw.forward_stack_with_state(xw_var.as_tensor(), 0, None)?;
    let pw_out = mw.pool_and_head(&hw)?;
    let mut w_loss = pw_out.sum_all().map_err(|e| c_err(id, "wl", e))?;
    for (c, s) in &sw {
        w_loss = w_loss
            .add(
                &s.sum_all()
                    .and_then(|t| t.affine(0.5, 0.0))
                    .map_err(|e| c_err(id, "ws", e))?,
            )
            .and_then(|acc| acc.add(&c.sum_all()?.affine(0.25, 0.0)?))
            .map_err(|e| c_err(id, "wc", e))?;
    }
    let w_grads = w_loss.backward().map_err(|e| c_err(id, "w_bwd", e))?;
    let w_ig = w_grads
        .get(xw_var.as_tensor())
        .ok_or_else(|| MambaError::new(MambaErrorKind::Tensor, "w_ig", id, "缺少整段输入梯度"))?;
    let w_pg = opt_w.grad_l2_map(&w_grads, id)?;

    let opt_c = AdamOptimizer::new(&base_params, 1e-3, id)?;
    let mc = MambaSoftSensor::from_state(cfg, &opt_c.params_map(), Some(&pe_buf))?;
    let xc_var = Var::from_tensor(&x).map_err(|e| c_err(id, "xc", e))?;
    let (hc1, sc1) = mc.forward_stack_with_state(
        &xc_var
            .as_tensor()
            .narrow(1, 0, split_at)
            .map_err(|e| c_err(id, "c1_x", e))?,
        0,
        None,
    )?;
    let (hc2, sc2) = mc.forward_stack_with_state(
        &xc_var
            .as_tensor()
            .narrow(1, split_at, seq_len - split_at)
            .map_err(|e| c_err(id, "c2_x", e))?,
        split_at,
        Some(&sc1),
    )?;
    let hc = Tensor::cat(&[&hc1, &hc2], 1).map_err(|e| c_err(id, "hc", e))?;
    let pc_out = mc.pool_and_head(&hc)?;
    let mut c_loss = pc_out.sum_all().map_err(|e| c_err(id, "cl", e))?;
    for (c, s) in &sc2 {
        c_loss = c_loss
            .add(
                &s.sum_all()
                    .and_then(|t| t.affine(0.5, 0.0))
                    .map_err(|e| c_err(id, "cs", e))?,
            )
            .and_then(|acc| acc.add(&c.sum_all()?.affine(0.25, 0.0)?))
            .map_err(|e| c_err(id, "cc", e))?;
    }
    let c_grads = c_loss.backward().map_err(|e| c_err(id, "c_bwd", e))?;
    let c_ig = c_grads
        .get(xc_var.as_tensor())
        .ok_or_else(|| MambaError::new(MambaErrorKind::Tensor, "c_ig", id, "缺少分块输入梯度"))?;
    let c_pg = opt_c.grad_l2_map(&c_grads, id)?;

    let emb0 = its_nn::tensor_ops::linear_nd_f32(
        &x,
        &model.input_embedding_weight,
        Some(&model.input_embedding_bias),
    )
    .and_then(|t| t.broadcast_add(&model.pe.narrow(0, 0, seq_len)?.permute((1, 0, 2))?))
    .map_err(|e| c_err(id, "emb0", e))?;
    let xa = emb0.affine(2.0, 2.5).map_err(|e| c_err(id, "xa", e))?;
    let xb = emb0.affine(-1.0, 1.5).map_err(|e| c_err(id, "xb", e))?;
    let n_a = model.norms[0]
        .forward(&xa)
        .map_err(|e| c_err(id, "na", e))?;
    let n_b = model.norms[0]
        .forward(&xb)
        .map_err(|e| c_err(id, "nb", e))?;
    let l0 = &model.mamba_layers[0];
    let cold_b = l0
        .forward_with_state(&n_b, None, None, false)
        .map_err(|e| c_err(id, "cold", e))?;
    let dirty_a = l0
        .forward_with_state(&n_a, None, None, false)
        .map_err(|e| c_err(id, "dirty_a", e))?;
    let dirty_b = l0
        .forward_with_state(
            &n_b,
            Some(&dirty_a.conv_state),
            Some(&dirty_a.ssm_state),
            false,
        )
        .map_err(|e| c_err(id, "dirty_b", e))?;
    let zc = Tensor::zeros(
        (batch, l0.d_inner(), l0.cfg.d_conv),
        DType::F32,
        &Device::Cpu,
    )
    .map_err(|e| c_err(id, "zc", e))?;
    let zs = Tensor::zeros(
        (batch, l0.d_inner(), l0.cfg.d_state),
        DType::F32,
        &Device::Cpu,
    )
    .map_err(|e| c_err(id, "zs", e))?;
    let reset_b = l0
        .forward_with_state(&n_b, Some(&zc), Some(&zs), false)
        .map_err(|e| c_err(id, "reset_b", e))?;
    let reset_exact = tensors_bit_equal(&reset_b.out, &cold_b.out, id, "reset_out")?
        && tensors_bit_equal(&reset_b.conv_state, &cold_b.conv_state, id, "reset_conv")?
        && tensors_bit_equal(&reset_b.ssm_state, &cold_b.ssm_state, id, "reset_ssm")?;
    let unreset_diff = tensor_l2_f64(
        &dirty_b
            .out
            .sub(&cold_b.out)
            .map_err(|e| c_err(id, "ud", e))?,
        id,
        "unreset",
    )?;

    let mut wc = Vec::new();
    let mut cc = Vec::new();
    let mut ws = Vec::new();
    let mut cs = Vec::new();
    for (i, ((c1, s1), (c2, s2))) in sw.iter().zip(&sc2).enumerate() {
        wc.push(tensor_to_json(c1, id, &format!("wc.{i}"))?);
        ws.push(tensor_to_json(s1, id, &format!("ws.{i}"))?);
        cc.push(tensor_to_json(c2, id, &format!("cc.{i}"))?);
        cs.push(tensor_to_json(s2, id, &format!("cs.{i}"))?);
    }

    Ok(json!({
        "whole_out": tensor_to_json(&pw_out, id, "whole_out")?,
        "chunked_out": tensor_to_json(&pc_out, id, "chunked_out")?,
        "whole_conv_state": wc,
        "chunked_conv_state": cc,
        "whole_ssm_state": ws,
        "chunked_ssm_state": cs,
        "whole_input_grad": tensor_to_json(w_ig, id, "whole_input_grad")?,
        "chunked_input_grad": tensor_to_json(c_ig, id, "chunked_input_grad")?,
        "whole_param_grad_l2": w_pg,
        "chunked_param_grad_l2": c_pg,
        "reset_vs_cold_exact_zero": reset_exact,
        "unreset_diff_norm": unreset_diff,
    }))
}

fn power_mamba_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, MambaError> {
    ctx.check().map_err(MambaError::from)?;
    let id = POWER_MAMBA_ID;
    let cfg: PowerMambaConfig =
        serde_json::from_value(require_obj_field(inputs, "config", id)?.clone()).map_err(|_| {
            MambaError::new(
                MambaErrorKind::InvalidConfig,
                "config",
                id,
                "PowerMamba 配置非法",
            )
        })?;
    let inc_cfg: PowerMambaConfig =
        serde_json::from_value(require_obj_field(inputs, "include_pred_config", id)?.clone())
            .map_err(|_| {
                MambaError::new(
                    MambaErrorKind::InvalidConfig,
                    "include_pred_config",
                    id,
                    "include_pred_config 非法",
                )
            })?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id)?;
    let inc_seed = require_u64(inputs, "include_pred_seed", id)?;
    let sl_seed = require_u64(inputs, "subtract_last_revin_seed", id)?;
    let model = PowerMamba::init(cfg.clone(), &spec, seed)?;
    let inc_model = PowerMamba::init(inc_cfg, &spec, inc_seed)?;
    let x = parse_f32_tensor(require_obj_field(inputs, "x", id)?, "x", id)?;
    let inc_x = parse_f32_tensor(
        require_obj_field(inputs, "include_pred_x", id)?,
        "include_pred_x",
        id,
    )?;
    let const_x = parse_f32_tensor(require_obj_field(inputs, "const_x", id)?, "const_x", id)?;

    let x_var = Var::from_tensor(&x).map_err(|e| c_err(id, "x_var", e))?;
    let det = model.forward_detailed_with_revin(x_var.as_tensor(), None)?;
    let grads = det
        .output
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| c_err(id, "bwd", e))?;
    let ig = grads
        .get(x_var.as_tensor())
        .ok_or_else(|| MambaError::new(MambaErrorKind::Tensor, "ig", id, "缺少输入梯度"))?;
    let bwd_ok = tensor_all_finite(ig, id, "ig")? && tensor_l2_f64(ig, id, "ig")? > 0.0;

    let perm_x = Tensor::cat(
        &[
            &x.narrow(0, 1, 1).map_err(|e| c_err(id, "p1", e))?,
            &x.narrow(0, 0, 1).map_err(|e| c_err(id, "p0", e))?,
        ],
        0,
    )
    .map_err(|e| c_err(id, "perm_x", e))?;
    let perm_out = model.forward_default(&perm_x, None)?;
    let const_out = model.forward_default(&const_x, None)?;
    let inc_out = inc_model.forward_default(&inc_x, None)?;

    let na_revin = RevIN {
        num_features: cfg.enc_in,
        eps: 1e-5,
        subtract_last: false,
        affine_weight: None,
        affine_bias: None,
    };
    let na_out = model
        .forward_detailed_with_revin(&x, Some(&na_revin))?
        .output;

    let sl_revin = RevIN {
        num_features: cfg.enc_in,
        eps: 1e-5,
        subtract_last: true,
        affine_weight: Some(spec.gen_tensor(sl_seed, "affine_weight", &[cfg.enc_in], id)?),
        affine_bias: Some(spec.gen_tensor(sl_seed, "affine_bias", &[cfg.enc_in], id)?),
    };
    let sl_out = model
        .forward_detailed_with_revin(&x, Some(&sl_revin))?
        .output;

    Ok(json!({
        "pinned_mamba_ssm_rev": PINNED_MAMBA_SSM_REV,
        "compute_layer": "mamba_ssm_cpu_ref",
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "output_std": tensor_to_json(&det.output, id, "output_std")?,
        "output_include_pred": tensor_to_json(&inc_out, id, "output_include_pred")?,
        "revin_norm_out": tensor_to_json(&det.revin_norm_out, id, "revin_norm_out")?,
        "seasonal_init": tensor_to_json(&det.seasonal_init, id, "seasonal_init")?,
        "trend_init": tensor_to_json(&det.trend_init, id, "trend_init")?,
        "x_e": tensor_to_json(&det.x_e, id, "x_e")?,
        "x_m": tensor_to_json(&det.x_m, id, "x_m")?,
        "x_im": tensor_to_json(&det.x_im, id, "x_im")?,
        "revin_no_affine_output": tensor_to_json(&na_out, id, "revin_no_affine_output")?,
        "revin_subtract_last_output": tensor_to_json(&sl_out, id, "revin_subtract_last_output")?,
        "permuted_output": tensor_to_json(&perm_out, id, "permuted_output")?,
        "const_output": tensor_to_json(&const_out, id, "const_output")?,
        "const_all_finite": tensor_all_finite(&const_out, id, "const_output")?,
    }))
}

fn power_mamba_scan(inputs: &Value, ctx: &RunContext) -> Result<Value, MambaError> {
    ctx.check().map_err(MambaError::from)?;
    let id = POWER_MAMBA_ID;
    let cfg: PowerMambaConfig =
        serde_json::from_value(require_obj_field(inputs, "config", id)?.clone()).map_err(|_| {
            MambaError::new(
                MambaErrorKind::InvalidConfig,
                "config",
                id,
                "PowerMamba 配置非法",
            )
        })?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id)?;
    let x = parse_f32_tensor(require_obj_field(inputs, "x", id)?, "x", id)?;
    let m1_split = require_usize(inputs, "mamba1_split_at", id)?;
    let m2_split = require_usize(inputs, "mamba2_split_at", id)?;
    let model = PowerMamba::init(cfg, &spec, seed)?;
    let det = model.forward_detailed_with_revin(&x, None)?;
    let mut out = check_module_scan_chunk(&model.mamba1, &det.x_e, m1_split, id)?;
    let xe_t = det
        .x_e
        .permute((0, 2, 1))
        .and_then(|t| t.contiguous())
        .map_err(|e| c_err(id, "xe_t", e))?;
    let s2 = check_module_scan_chunk(&model.mamba2, &xe_t, m2_split, id)?;
    for k in [
        "whole_out",
        "chunked_out",
        "whole_conv_state",
        "chunked_conv_state",
        "whole_ssm_state",
        "chunked_ssm_state",
        "whole_input_grad",
        "chunked_input_grad",
        "whole_param_grad_l2",
        "chunked_param_grad_l2",
    ] {
        if let Some(v) = s2.get(k) {
            out.insert(format!("mamba2_{k}"), v.clone());
        }
    }
    Ok(Value::Object(out))
}

fn immoe_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, MambaError> {
    ctx.check().map_err(MambaError::from)?;
    let id = ITRANSFORMER_MAMBA_MOE_ID;
    let cfg: ITransformerMambaMoeConfig =
        serde_json::from_value(require_obj_field(inputs, "config", id)?.clone()).map_err(|_| {
            MambaError::new(MambaErrorKind::InvalidConfig, "config", id, "config 非法")
        })?;
    let nn_cfg: ITransformerMambaMoeConfig = serde_json::from_value(
        require_obj_field(inputs, "no_norm_config", id)?.clone(),
    )
    .map_err(|_| {
        MambaError::new(
            MambaErrorKind::InvalidConfig,
            "no_norm_config",
            id,
            "no_norm_config 非法",
        )
    })?;
    let dv_cfg: ITransformerMambaMoeConfig = serde_json::from_value(
        require_obj_field(inputs, "dim_var_config", id)?.clone(),
    )
    .map_err(|_| {
        MambaError::new(
            MambaErrorKind::InvalidConfig,
            "dim_var_config",
            id,
            "dim_var_config 非法",
        )
    })?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id)?;
    let dv_seed = require_u64(inputs, "dim_var_seed", id)?;
    let model = ITransformerMambaMoe::init(cfg, &spec, seed)?;
    let m_nn = ITransformerMambaMoe::init(nn_cfg, &spec, seed)?;
    let m_dv = ITransformerMambaMoe::init(dv_cfg, &spec, dv_seed)?;

    let x = parse_f32_tensor(require_obj_field(inputs, "x", id)?, "x", id)?;
    let mark = parse_f32_tensor(require_obj_field(inputs, "mark", id)?, "mark", id)?;
    let const_x = parse_f32_tensor(require_obj_field(inputs, "const_x", id)?, "const_x", id)?;
    let rp3 = parse_f32_tensor(
        require_obj_field(inputs, "routing_probs_3", id)?,
        "routing_probs_3",
        id,
    )?;
    let rp7 = parse_f32_tensor(
        require_obj_field(inputs, "routing_probs_7", id)?,
        "routing_probs_7",
        id,
    )?;

    let opt = AdamOptimizer::new(&model.named_parameters(), 1e-3, id)?;
    let mv = ITransformerMambaMoe::from_state(
        model.config.clone(),
        &opt.params_map(),
        Some(&model.f32_buffers()),
    )?;
    let det_wm = mv.forward_detailed(&x, Some(&mark), false, Some(&rp7))?;
    let grads = det_wm
        .output
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| c_err(id, "bwd", e))?;
    let p_grads = opt.grad_l2_map(&grads, id)?;
    let mut bwd_ok = true;
    for (k, v) in &p_grads {
        let g = v
            .as_f64()
            .ok_or_else(|| MambaError::new(MambaErrorKind::Tensor, k, id, "梯度范数非有限数值"))?;
        if !g.is_finite() || (!k.starts_with("moe.experts.experts.") && g <= 0.0) {
            bwd_ok = false;
            break;
        }
    }

    let x_nn = Var::from_tensor(&x).map_err(|e| c_err(id, "x_nn", e))?;
    let out_nn = m_nn
        .forward_detailed(x_nn.as_tensor(), Some(&mark), false, Some(&rp7))?
        .output;
    let nn_grads = out_nn
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| c_err(id, "nn_bwd", e))?;
    let nn_ig = nn_grads.get(x_nn.as_tensor()).ok_or_else(|| {
        MambaError::new(
            MambaErrorKind::Tensor,
            "no_norm_ig",
            id,
            "缺少无归一化输入梯度",
        )
    })?;

    let out_nm = model.forward_detailed(&x, None, false, Some(&rp3))?.output;
    let perm_x = Tensor::cat(
        &[
            &x.narrow(0, 1, 1).map_err(|e| c_err(id, "p1", e))?,
            &x.narrow(0, 0, 1).map_err(|e| c_err(id, "p0", e))?,
        ],
        0,
    )
    .map_err(|e| c_err(id, "perm_x", e))?;
    let perm_out = model
        .forward_detailed(&perm_x, None, false, Some(&rp3))?
        .output;
    let const_out = model
        .forward_detailed(&const_x, None, false, Some(&rp3))?
        .output;
    let out_dv = m_dv
        .forward_detailed(&x, Some(&mark), false, Some(&rp7))?
        .output;

    Ok(json!({
        "pinned_mamba_ssm_rev": PINNED_MAMBA_SSM_REV,
        "compute_layer": "mamba_ssm_cpu_ref",
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "input_backward": if model.has_inplace_input_backward_error() {
            "inplace_version"
        } else {
            "ok"
        },
        "no_norm_input_gradient": tensor_to_json(nn_ig, id, "no_norm_input_gradient")?,
        "output_no_mark": tensor_to_json(&out_nm, id, "output_no_mark")?,
        "output_with_mark": tensor_to_json(&det_wm.output, id, "output_with_mark")?,
        "output_no_norm": tensor_to_json(&out_nn, id, "output_no_norm")?,
        "output_dim_var": tensor_to_json(&out_dv, id, "output_dim_var")?,
        "emb_out": tensor_to_json(&det_wm.emb_out, id, "emb_out")?,
        "enc_out": tensor_to_json(&det_wm.enc_out, id, "enc_out")?,
        "moe_out": tensor_to_json(&det_wm.moe_out, id, "moe_out")?,
        "permuted_output": tensor_to_json(&perm_out, id, "permuted_output")?,
        "const_output": tensor_to_json(&const_out, id, "const_output")?,
        "const_all_finite": tensor_all_finite(&const_out, id, "const_output")?,
    }))
}

fn immoe_scan_and_moe(inputs: &Value, ctx: &RunContext) -> Result<Value, MambaError> {
    ctx.check().map_err(MambaError::from)?;
    let id = ITRANSFORMER_MAMBA_MOE_ID;
    let cfg: ITransformerMambaMoeConfig =
        serde_json::from_value(require_obj_field(inputs, "config", id)?.clone()).map_err(|_| {
            MambaError::new(MambaErrorKind::InvalidConfig, "config", id, "config 非法")
        })?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id)?;
    let split_at = require_usize(inputs, "split_at", id)?;
    let ov_len = require_usize(inputs, "overflow_seq_len", id)?;
    let x = parse_f32_tensor(require_obj_field(inputs, "x", id)?, "x", id)?;
    let mark = parse_f32_tensor(require_obj_field(inputs, "mark", id)?, "mark", id)?;
    let rp7 = parse_f32_tensor(
        require_obj_field(inputs, "routing_probs_7", id)?,
        "routing_probs_7",
        id,
    )?;
    let model = ITransformerMambaMoe::init(cfg, &spec, seed)?;

    let means = x.mean_keepdim(1).map_err(|e| c_err(id, "means", e))?;
    let centered = x
        .broadcast_sub(&means)
        .map_err(|e| c_err(id, "centered", e))?;
    let stdev = var_along_dim(&centered, 1, false)
        .and_then(|v| v.affine(1.0, 1e-5)?.sqrt())
        .map_err(|e| c_err(id, "stdev", e))?;
    let x_norm = centered
        .broadcast_div(&stdev)
        .map_err(|e| c_err(id, "x_norm", e))?;
    let inv_x = Tensor::cat(
        &[
            &x_norm
                .permute((0, 2, 1))
                .and_then(|t| t.contiguous())
                .map_err(|e| c_err(id, "xp", e))?,
            &mark
                .permute((0, 2, 1))
                .and_then(|t| t.contiguous())
                .map_err(|e| c_err(id, "mp", e))?,
        ],
        1,
    )
    .map_err(|e| c_err(id, "inv_x", e))?;
    let mut out = check_module_scan_chunk(&model.embed_mamba, &inv_x, split_at, id)?;

    let det = model.forward_detailed(&x, Some(&mark), false, Some(&rp7))?;
    let tr_moe = model
        .moe_block
        .forward(&det.enc_out, true, Some(&rp7))
        .map_err(|e| c_err(id, "tr_moe", e))?;
    let ev_moe = model
        .moe_block
        .forward(&det.enc_out, false, Some(&rp7))
        .map_err(|e| c_err(id, "ev_moe", e))?;

    // 容量溢出核验：强制全部 ov_len 个 token 路由至专家 0。
    let mut ov_block = model.moe_block.clone();
    let num_e = ov_block.moe.num_experts;
    let dim = ov_block.moe.dim;
    let mut ov_w = vec![0.0_f32; num_e * dim];
    ov_w[0] = 8.0;
    ov_block.moe.gate.to_gates_weight =
        Tensor::from_vec(ov_w, (num_e, dim), &Device::Cpu).map_err(|e| c_err(id, "ov_w", e))?;
    let ov_x = det
        .enc_out
        .narrow(0, 0, 1)
        .and_then(|t| t.narrow(1, 0, 1))
        .and_then(|t| t.abs())
        .and_then(|t| t.repeat((1, ov_len, 1)))
        .and_then(|t| t.affine(1.0, 1.0))
        .map_err(|e| c_err(id, "ov_x", e))?;
    let ov_rp =
        Tensor::full(0.01_f32, (2, 1, ov_len), &Device::Cpu).map_err(|e| c_err(id, "ov_rp", e))?;
    let ov_gate = ov_block
        .moe
        .gate
        .forward(&ov_x, true, Some(&ov_rp))
        .map_err(|e| c_err(id, "ov_gate", e))?;
    let (db, dn, num_e, cap) = ov_gate
        .dispatch
        .dims4()
        .map_err(|e| c_err(id, "ov_disp", e))?;
    let d_vals = ov_gate
        .dispatch
        .detach()
        .contiguous()
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| c_err(id, "ov_disp", e))?;
    let mut ov_counts = vec![0u64; num_e];
    for b_idx in 0..db {
        for n_idx in 0..dn {
            for e in 0..num_e {
                let base = (((b_idx * dn + n_idx) * num_e) + e) * cap;
                for c_idx in 0..cap {
                    ov_counts[e] += d_vals[base + c_idx].round() as u64;
                }
            }
        }
    }
    let ov_dropped = (ov_len as u64).saturating_sub(ov_counts[0]);

    // 全零门控并列规则。
    let mut tie_block = model.moe_block.clone();
    tie_block.moe.gate.to_gates_weight =
        Tensor::zeros((num_e, dim), DType::F32, &Device::Cpu).map_err(|e| c_err(id, "tie_w", e))?;
    let tie_out = tie_block
        .forward(&det.enc_out, false, Some(&rp7))
        .map_err(|e| c_err(id, "tie", e))?
        .outputs;

    let tgt = det.output.zeros_like().map_err(|e| c_err(id, "tgt", e))?;
    let loss_no_aux = mse_loss(&det.output, &tgt, id)?
        .to_scalar::<f32>()
        .map_err(|e| c_err(id, "lna", e))? as f64;
    let tr_tot = tr_moe
        .total_aux_loss
        .to_scalar::<f32>()
        .map_err(|e| c_err(id, "tr_tot", e))? as f64;
    let tr_bal = tr_moe
        .balance_loss
        .to_scalar::<f32>()
        .map_err(|e| c_err(id, "tr_bal", e))? as f64;
    let tr_z = tr_moe
        .router_z_loss
        .to_scalar::<f32>()
        .map_err(|e| c_err(id, "tr_z", e))? as f64;
    let ev_tot = ev_moe
        .total_aux_loss
        .to_scalar::<f32>()
        .map_err(|e| c_err(id, "ev_tot", e))? as f64;
    let ev_bal = ev_moe
        .balance_loss
        .to_scalar::<f32>()
        .map_err(|e| c_err(id, "ev_bal", e))? as f64;
    let ev_z = ev_moe
        .router_z_loss
        .to_scalar::<f32>()
        .map_err(|e| c_err(id, "ev_z", e))? as f64;

    out.insert("moe_invoked".into(), json!(true));
    out.insert("aux_in_forward_loss".into(), json!(false));
    out.insert("balance_loss".into(), json!(tr_bal));
    out.insert("router_z_loss".into(), json!(tr_z));
    out.insert("total_aux_loss".into(), json!(tr_tot));
    out.insert("eval_balance_loss".into(), json!(ev_bal));
    out.insert("eval_router_z_loss".into(), json!(ev_z));
    out.insert("eval_total_aux_loss".into(), json!(ev_tot));
    out.insert(
        "train_out".into(),
        tensor_to_json(&tr_moe.outputs, id, "train_out")?,
    );
    out.insert(
        "eval_out".into(),
        tensor_to_json(&ev_moe.outputs, id, "eval_out")?,
    );
    out.insert("overflow_counts".into(), json!(ov_counts));
    out.insert("overflow_dropped".into(), json!(ov_dropped));
    out.insert("tie_out".into(), tensor_to_json(&tie_out, id, "tie_out")?);
    out.insert("loss_without_aux".into(), json!(loss_no_aux));
    out.insert("loss_with_aux".into(), json!(loss_no_aux + tr_tot));
    Ok(Value::Object(out))
}

pub fn resolve_model_name(name: &str) -> Result<&'static str, MambaError> {
    match name {
        MAMBA_ID | "Mamba" => Ok(MAMBA_ID),
        MAMBA_SIMPLE_ID | "MambaSimple" => Ok(MAMBA_SIMPLE_ID),
        MAMBA_SOFT_ID | "MambaSoftSensor" => Ok(MAMBA_SOFT_ID),
        POWER_MAMBA_ID | "PowerMamba" => Ok(POWER_MAMBA_ID),
        ITRANSFORMER_MAMBA_MOE_ID | "iTransformer_Mamba_MOE" => Ok(ITRANSFORMER_MAMBA_MOE_ID),
        other => {
            let _ = other;
            Err(MambaError::new(
                MambaErrorKind::InvalidConfig,
                "id",
                "mamba_reference",
                "未知 Mamba 模型 ID",
            ))
        }
    }
}

pub fn run_reference_json(request: &str, ctx: &RunContext) -> Result<Value, Error> {
    ctx.check()?;
    let req_bytes = request.len();
    let _req_permit = ctx.reserve(req_bytes.saturating_mul(2))?;
    let parsed: Value = serde_json::from_str(request).map_err(|_| {
        Error::new(
            "invalid_inputs",
            "request",
            "mamba_reference",
            "请求 JSON 无效",
        )
    })?;
    let id_raw = require_str(&parsed, "id", "mamba_reference").map_err(Error::from)?;
    let id = resolve_model_name(id_raw).map_err(Error::from)?;
    let branch = require_str(&parsed, "branch", id).map_err(Error::from)?;
    let inputs = require_obj_field(&parsed, "inputs", id).map_err(Error::from)?;

    let res = match (id, branch) {
        (MAMBA_ID, "contract") => mamba_contract(inputs, ctx),
        (MAMBA_ID, "scan_and_chunk") => mamba_scan(inputs, ctx),
        (MAMBA_SIMPLE_ID, "contract") => mamba_simple_contract(inputs, ctx),
        (MAMBA_SIMPLE_ID, "scan_and_chunk") => mamba_simple_scan(inputs, ctx),
        (MAMBA_SOFT_ID, "contract") => mamba_soft_contract(inputs, ctx),
        (MAMBA_SOFT_ID, "scan_and_chunk") => mamba_soft_scan(inputs, ctx),
        (POWER_MAMBA_ID, "contract") => power_mamba_contract(inputs, ctx),
        (POWER_MAMBA_ID, "scan_and_chunk") => power_mamba_scan(inputs, ctx),
        (ITRANSFORMER_MAMBA_MOE_ID, "contract") => immoe_contract(inputs, ctx),
        (ITRANSFORMER_MAMBA_MOE_ID, "scan_and_moe") => immoe_scan_and_moe(inputs, ctx),
        (_, "train_401" | "train_402" | "train_403") => run_train_branch(id, inputs, ctx),
        _ => Err(MambaError::new(
            MambaErrorKind::InvalidInput,
            "branch",
            id,
            "不支持的参考分支",
        )),
    };
    res.map_err(Error::from)
}
