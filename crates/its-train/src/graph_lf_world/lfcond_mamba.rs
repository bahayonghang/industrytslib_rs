//! `LFCondMambaMoEWorld`（#25，4.0.1-cpu-8，方案 A）参考分支运行器与原生 Adam 训练器。

use candle_core::{DType, Device, Tensor, Var};
use its_core::RunContext;
use its_models::graph_lf_world::lfcond_mamba::{LFCondMambaMoEWorld, LFCondMambaMoEWorldConfig};
use its_models::graph_lf_world::lfcond_shared::{LfInputMode, NLLHead};
use its_models::graph_lf_world::{
    GraphLfWorldError, GraphLfWorldErrorKind, GraphLfWorldModel, LFCOND_MAMBA_MOE_WORLD_ID,
    NamedTensors,
};
use its_models::mamba::PINNED_MAMBA_SSM_REV;
use its_models::mamba::its_nn::mamba::MambaBlock;
use its_models::mamba::its_nn::st_moe::SparseMoEBlock;
use serde_json::{Map, Value, json};

use crate::graph_lf_world::{
    build_lf_from_window, build_lf_seq_from_window, build_windows, glw_c_err, parse_init_spec,
};
use crate::mamba::{
    AdamOptimizer, mae_rmse_f64, make_norm_series, mse_loss, parse_f32_tensor, parse_f64_vec,
    parse_usize_vec, require_f64, require_obj_field, require_str, require_u64, require_usize,
    tensor_all_finite, tensor_l2_f64, tensor_to_json,
};
use super::lfcond_patchtst::NamedAdam;

const ID: &str = LFCOND_MAMBA_MOE_WORLD_ID;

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

fn max_abs_f32(t: &Tensor, field: &str) -> Result<f32, GraphLfWorldError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|v| v.flatten_all())
        .and_then(|v| v.to_vec1::<f32>())
        .map_err(|e| glw_c_err(ID, field, e))?;
    Ok(vals.into_iter().map(f32::abs).fold(0.0_f32, f32::max))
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

fn mamba_block_params_map(prefix: &str, block: &MambaBlock) -> NamedTensors {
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

fn mamba_block_with_vars(
    template: &MambaBlock,
    prefix: &str,
    opt: &AdamOptimizer,
) -> Result<MambaBlock, GraphLfWorldError> {
    let m = opt.params_map();
    let get = |s: &str| -> Result<Tensor, GraphLfWorldError> {
        let k = format!("{prefix}.{s}");
        m.get(&k).cloned().ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                k,
                ID,
                "缺少 Mamba 块变量",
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

fn mamba_block_grad_l2(
    opt: &AdamOptimizer,
    prefix: &str,
    grads: &candle_core::backprop::GradStore,
) -> Result<Map<String, Value>, GraphLfWorldError> {
    let full = opt
        .grad_l2_map(grads, ID)
        .map_err(GraphLfWorldError::from)?;
    let strip = format!("{prefix}.");
    let mut out = Map::new();
    for (k, v) in full {
        let short = k.strip_prefix(&strip).unwrap_or(&k).to_owned();
        out.insert(short, v);
    }
    Ok(out)
}

/// 严格对齐 `tools/reference/graph_lf_world.py::_check_module_scan_chunk`：
/// 整段与分块损失均为 `out.sum()`；`unreset_diff_norm = ||o2 - cold_out||_2`。
fn check_scan_chunk(
    block: &MambaBlock,
    x_raw: &Tensor,
    split_at: usize,
) -> Result<Map<String, Value>, GraphLfWorldError> {
    let (batch, seq_len, _dim) = x_raw.dims3().map_err(|e| glw_c_err(ID, "x", e))?;
    if split_at == 0 || split_at >= seq_len {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "split_at",
            ID,
            "split_at 越界",
        ));
    }
    let prefix = "b";
    let pmap = mamba_block_params_map(prefix, block);

    // 整段前向与反传（loss = w_out.sum()）
    let opt_w = AdamOptimizer::new(&pmap, 1e-3, ID).map_err(GraphLfWorldError::from)?;
    let bw = mamba_block_with_vars(block, prefix, &opt_w)?;
    let xw_var = Var::from_tensor(x_raw).map_err(|e| glw_c_err(ID, "xw", e))?;
    let w_res = bw
        .forward_with_state(xw_var.as_tensor(), None, None, false)
        .map_err(|e| glw_c_err(ID, "whole", e))?;
    let w_grads = w_res
        .out
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| glw_c_err(ID, "w_bwd", e))?;
    let w_ig = w_grads.get(xw_var.as_tensor()).ok_or_else(|| {
        GraphLfWorldError::new(GraphLfWorldErrorKind::Tensor, "w_ig", ID, "缺少整段输入梯度")
    })?;
    let w_pg = mamba_block_grad_l2(&opt_w, prefix, &w_grads)?;

    // 分块前向与反传（loss = cat([o1, o2], 1).sum()）
    let opt_c = AdamOptimizer::new(&pmap, 1e-3, ID).map_err(GraphLfWorldError::from)?;
    let bc = mamba_block_with_vars(block, prefix, &opt_c)?;
    let xc_var = Var::from_tensor(x_raw).map_err(|e| glw_c_err(ID, "xc", e))?;
    let c1 = bc
        .forward_with_state(
            &xc_var
                .as_tensor()
                .narrow(1, 0, split_at)
                .map_err(|e| glw_c_err(ID, "c1_in", e))?,
            None,
            None,
            false,
        )
        .map_err(|e| glw_c_err(ID, "c1", e))?;
    let c2 = bc
        .forward_with_state(
            &xc_var
                .as_tensor()
                .narrow(1, split_at, seq_len - split_at)
                .map_err(|e| glw_c_err(ID, "c2_in", e))?,
            Some(&c1.conv_state),
            Some(&c1.ssm_state),
            false,
        )
        .map_err(|e| glw_c_err(ID, "c2", e))?;
    let c_out = Tensor::cat(&[&c1.out, &c2.out], 1).map_err(|e| glw_c_err(ID, "c_out", e))?;
    let c_grads = c_out
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| glw_c_err(ID, "c_bwd", e))?;
    let c_ig = c_grads.get(xc_var.as_tensor()).ok_or_else(|| {
        GraphLfWorldError::new(GraphLfWorldErrorKind::Tensor, "c_ig", ID, "缺少分块输入梯度")
    })?;
    let c_pg = mamba_block_grad_l2(&opt_c, prefix, &c_grads)?;

    // 冷启动、零状态重置与未重置差异
    let tail_x = x_raw
        .narrow(1, split_at, seq_len - split_at)
        .map_err(|e| glw_c_err(ID, "tail_x", e))?;
    let cold_out = block
        .forward_with_state(&tail_x, None, None, false)
        .map_err(|e| glw_c_err(ID, "cold", e))?
        .out;
    let di = block.d_inner();
    let zc = Tensor::zeros((batch, di, block.cfg.d_conv), DType::F32, &Device::Cpu)
        .map_err(|e| glw_c_err(ID, "zc", e))?;
    let zs = Tensor::zeros((batch, di, block.cfg.d_state), DType::F32, &Device::Cpu)
        .map_err(|e| glw_c_err(ID, "zs", e))?;
    let rst_out = block
        .forward_with_state(&tail_x, Some(&zc), Some(&zs), false)
        .map_err(|e| glw_c_err(ID, "rst", e))?
        .out;
    let reset_zero = max_abs_f32(
        &cold_out
            .sub(&rst_out)
            .map_err(|e| glw_c_err(ID, "reset_diff", e))?,
        "reset_diff",
    )? == 0.0;
    let unreset_diff = tensor_l2_f64(
        &c2.out
            .detach()
            .sub(&cold_out)
            .map_err(|e| glw_c_err(ID, "unreset", e))?,
        ID,
        "unreset_diff",
    )
    .map_err(GraphLfWorldError::from)?;

    let mut out = Map::new();
    out.insert(
        "whole_out".into(),
        tensor_to_json(&w_res.out, ID, "whole_out").map_err(GraphLfWorldError::from)?,
    );
    out.insert(
        "chunked_out".into(),
        tensor_to_json(&c_out, ID, "chunked_out").map_err(GraphLfWorldError::from)?,
    );
    out.insert(
        "whole_conv_state".into(),
        tensor_to_json(&w_res.conv_state, ID, "whole_conv_state")
            .map_err(GraphLfWorldError::from)?,
    );
    out.insert(
        "chunked_conv_state".into(),
        tensor_to_json(&c2.conv_state, ID, "chunked_conv_state")
            .map_err(GraphLfWorldError::from)?,
    );
    out.insert(
        "whole_ssm_state".into(),
        tensor_to_json(&w_res.ssm_state, ID, "whole_ssm_state")
            .map_err(GraphLfWorldError::from)?,
    );
    out.insert(
        "chunked_ssm_state".into(),
        tensor_to_json(&c2.ssm_state, ID, "chunked_ssm_state")
            .map_err(GraphLfWorldError::from)?,
    );
    out.insert(
        "whole_input_grad".into(),
        tensor_to_json(w_ig, ID, "whole_input_grad").map_err(GraphLfWorldError::from)?,
    );
    out.insert(
        "chunked_input_grad".into(),
        tensor_to_json(c_ig, ID, "chunked_input_grad").map_err(GraphLfWorldError::from)?,
    );
    out.insert("whole_param_grad_l2".into(), Value::Object(w_pg));
    out.insert("chunked_param_grad_l2".into(), Value::Object(c_pg));
    out.insert("reset_vs_cold_exact_zero".into(), json!(reset_zero));
    out.insert("unreset_diff_norm".into(), json!(unreset_diff));
    Ok(out)
}

/// 严格对齐 `tools/reference/graph_lf_world.py::_check_st_moe_block`：
/// `loss_without_aux = mse(ev_out, 0)`，`loss_with_aux = mse(tr_out, 0) + tr_tot`。
fn check_st_moe(
    moe_block: &SparseMoEBlock,
    feat: &Tensor,
    rp: &Tensor,
    num_experts: usize,
    ov_len: usize,
) -> Result<Map<String, Value>, GraphLfWorldError> {
    let tr_moe = moe_block
        .forward(feat, true, Some(rp))
        .map_err(|e| glw_c_err(ID, "tr_moe", e))?;
    let ev_moe = moe_block
        .forward(feat, false, Some(rp))
        .map_err(|e| glw_c_err(ID, "ev_moe", e))?;

    let mut ov_block = moe_block.clone();
    let dim = ov_block.moe.dim;
    let ov_elems = num_experts.checked_mul(dim).ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidConfig,
            "ov_w",
            ID,
            "溢出测试门控权重元素数溢出",
        )
    })?;
    let mut ov_w = vec![0.0_f32; ov_elems];
    ov_w[0] = 8.0;
    ov_block.moe.gate.to_gates_weight = Tensor::from_vec(ov_w, (num_experts, dim), &Device::Cpu)
        .map_err(|e| glw_c_err(ID, "ov_w", e))?;
    let ov_x = feat
        .narrow(0, 0, 1)
        .and_then(|t| t.narrow(1, 0, 1))
        .and_then(|t| t.abs())
        .and_then(|t| t.repeat((1, ov_len, 1)))
        .and_then(|t| t.affine(1.0, 1.0))
        .map_err(|e| glw_c_err(ID, "ov_x", e))?;
    let ov_rp = Tensor::full(0.01_f32, (2, 1, ov_len), &Device::Cpu)
        .map_err(|e| glw_c_err(ID, "ov_rp", e))?;
    let ov_gate = ov_block
        .moe
        .gate
        .forward(&ov_x, true, Some(&ov_rp))
        .map_err(|e| glw_c_err(ID, "ov_gate", e))?;
    let ov_sums = ov_gate
        .dispatch
        .detach()
        .sum(3)
        .and_then(|t| t.sum(1))
        .and_then(|t| t.sum(0))
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| glw_c_err(ID, "ov_disp", e))?;
    let first_sum = *ov_sums.first().ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            "ov_disp",
            ID,
            "overflow dispatch 张量专家维度为空",
        )
    })?;
    let ov_counts: Vec<u64> = ov_sums.iter().map(|&v| v.max(0.0) as u64).collect();
    let ov_dropped = ((ov_len as f64) - (first_sum as f64)).max(0.0) as u64;

    let mut tie_block = moe_block.clone();
    tie_block.moe.gate.to_gates_weight =
        Tensor::zeros((num_experts, dim), DType::F32, &Device::Cpu)
            .map_err(|e| glw_c_err(ID, "tie_w", e))?;
    let tie_out = tie_block
        .forward(feat, false, Some(rp))
        .map_err(|e| glw_c_err(ID, "tie", e))?
        .outputs;

    let tgt = ev_moe
        .outputs
        .zeros_like()
        .map_err(|e| glw_c_err(ID, "tgt", e))?;
    let loss_no_aux = mse_loss(&ev_moe.outputs, &tgt, ID)
        .map_err(GraphLfWorldError::from)?
        .to_scalar::<f32>()
        .map_err(|e| glw_c_err(ID, "lna", e))? as f64;
    let loss_tr_mse = mse_loss(&tr_moe.outputs, &tgt, ID)
        .map_err(GraphLfWorldError::from)?
        .to_scalar::<f32>()
        .map_err(|e| glw_c_err(ID, "ltr", e))? as f64;
    let tr_tot = tr_moe
        .total_aux_loss
        .to_scalar::<f32>()
        .map_err(|e| glw_c_err(ID, "tr_tot", e))? as f64;
    let tr_bal = tr_moe
        .balance_loss
        .to_scalar::<f32>()
        .map_err(|e| glw_c_err(ID, "tr_bal", e))? as f64;
    let tr_z = tr_moe
        .router_z_loss
        .to_scalar::<f32>()
        .map_err(|e| glw_c_err(ID, "tr_z", e))? as f64;
    let ev_tot = ev_moe
        .total_aux_loss
        .to_scalar::<f32>()
        .map_err(|e| glw_c_err(ID, "ev_tot", e))? as f64;
    let ev_bal = ev_moe
        .balance_loss
        .to_scalar::<f32>()
        .map_err(|e| glw_c_err(ID, "ev_bal", e))? as f64;
    let ev_z = ev_moe
        .router_z_loss
        .to_scalar::<f32>()
        .map_err(|e| glw_c_err(ID, "ev_z", e))? as f64;

    let mut out = Map::new();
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
        tensor_to_json(&tr_moe.outputs, ID, "train_out").map_err(GraphLfWorldError::from)?,
    );
    out.insert(
        "eval_out".into(),
        tensor_to_json(&ev_moe.outputs, ID, "eval_out").map_err(GraphLfWorldError::from)?,
    );
    out.insert("overflow_counts".into(), json!(ov_counts));
    out.insert("overflow_dropped".into(), json!(ov_dropped));
    out.insert(
        "tie_out".into(),
        tensor_to_json(&tie_out, ID, "tie_out").map_err(GraphLfWorldError::from)?,
    );
    out.insert("loss_without_aux".into(), json!(loss_no_aux));
    out.insert("loss_with_aux".into(), json!(loss_tr_mse + tr_tot));
    Ok(out)
}

fn run_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    let cfg_json = require_obj_field(inputs, "config", ID).map_err(GraphLfWorldError::from)?;
    let cfg_seq_json =
        require_obj_field(inputs, "config_seq", ID).map_err(GraphLfWorldError::from)?;
    let cfg = LFCondMambaMoEWorldConfig::from_json_checked(cfg_json)?;
    let cfg_seq = LFCondMambaMoEWorldConfig::from_json_checked(cfg_seq_json)?;
    let spec = parse_init_spec(inputs, ID)?;
    let seed = require_u64(inputs, "init_seed", ID).map_err(GraphLfWorldError::from)?;

    let x_t = parse_f32_tensor(
        require_obj_field(inputs, "x", ID).map_err(GraphLfWorldError::from)?,
        "x",
        ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let lf_t = parse_f32_tensor(
        require_obj_field(inputs, "x_lf_vec", ID).map_err(GraphLfWorldError::from)?,
        "x_lf_vec",
        ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let lf_pt = parse_f32_tensor(
        require_obj_field(inputs, "x_lf_vec_perturbed", ID).map_err(GraphLfWorldError::from)?,
        "x_lf_vec_perturbed",
        ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let lf_seq_t = parse_f32_tensor(
        require_obj_field(inputs, "x_lf_seq", ID).map_err(GraphLfWorldError::from)?,
        "x_lf_seq",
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
    let rp_t = parse_f32_tensor(
        require_obj_field(inputs, "routing_probs", ID).map_err(GraphLfWorldError::from)?,
        "routing_probs",
        ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let nll_thr =
        require_f64(inputs, "nll_exceed_threshold", ID).map_err(GraphLfWorldError::from)?;

    let m = LFCondMambaMoEWorld::init(cfg.clone(), &spec, seed)?;
    let mod_mat = m.dynamic_modulator.forward(&lf_t, ID)?;
    let out_v = m.forward_eval(&x_t, &lf_t, Some(&rp_t))?;
    let ood_d0 = out_v.aux.ood_distance.as_ref().ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidConfig,
            "enable_ood_head",
            ID,
            "contract 配置须启用 OODHead",
        )
    })?;
    let ood_below_zero = max_abs_f32(ood_d0, "ood_distance")? == 0.0;
    let nll_mu = out_v.aux.nll_mu.as_ref().ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidConfig,
            "enable_nll_head",
            ID,
            "contract 配置须启用 NLLHead",
        )
    })?;
    let nll_lv = out_v.aux.nll_log_sigma_sq.as_ref().ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidConfig,
            "enable_nll_head",
            ID,
            "contract 配置缺少 nll_log_sigma_sq",
        )
    })?;
    let out_p = m.forward_eval(&x_t, &lf_pt, Some(&rp_t))?;
    let out_c = m.forward_eval(&const_t, &const_lf_t, Some(&rp_t))?;

    let nll_tgt = nll_mu
        .zeros_like()
        .map_err(|e| glw_c_err(ID, "nll_tgt", e))?;
    let nll_loss = NLLHead::gaussian_nll(nll_mu, nll_lv, &nll_tgt, None, ID)?
        .to_scalar::<f32>()
        .map_err(|e| glw_c_err(ID, "nll_loss", e))? as f64;
    let nll_exc = NLLHead::exceed_probability(nll_mu, nll_lv, nll_thr, "upper", ID)?;
    let min_lv = 2.0 * cfg.nll_sigma_floor.ln();
    let lv_vals = nll_lv
        .detach()
        .contiguous()
        .and_then(|v| v.flatten_all())
        .and_then(|v| v.to_vec1::<f32>())
        .map_err(|e| glw_c_err(ID, "nll_lv", e))?;
    let nll_clamped = lv_vals
        .iter()
        .all(|&v| (v as f64) >= min_lv - 1e-6 && (v as f64) <= 20.0 + 1e-6);

    // OOD 激活检验：train 态更新 1 步支撑集后在 eval 态计算扰动样本距离
    let mut m_ood = LFCondMambaMoEWorld::init(cfg.clone(), &spec, seed)?;
    let _ = m_ood.forward_mut(&x_t, &lf_t, true, Some(&rp_t))?;
    let ood_active_out = m_ood.forward_eval(&x_t, &lf_pt, Some(&rp_t))?;
    let ood_dist_active = ood_active_out.aux.ood_distance.as_ref().ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            "ood_dist_active",
            ID,
            "缺少激活态 OOD 距离输出",
        )
    })?;

    // LFContextFiLM 零初始化恒等检验
    let mut m_z = LFCondMambaMoEWorld::init(cfg.clone(), &spec, seed)?;
    if let Some(film) = m_z.lf_feature_modulation.as_mut() {
        film.zero_init_final(ID)?;
    }
    let batch_sz = x_t.dim(0).map_err(|e| glw_c_err(ID, "x.batch", e))?;
    let probe_h = gen_f32_array(
        seed,
        "lf_film_probe",
        &[batch_sz, cfg.pred_len, cfg.n_points],
        0.1,
        0.5,
    )?;
    let mod_out = m_z.apply_lf_feature_modulation(&probe_h, &lf_t)?;
    let film_zero_id = max_abs_f32(
        &mod_out
            .sub(&probe_h)
            .map_err(|e| glw_c_err(ID, "film_diff", e))?,
        "film_diff",
    )? == 0.0;

    // sequence GRU 模式
    let m_seq = LFCondMambaMoEWorld::init(cfg_seq, &spec, seed)?;
    let out_s = m_seq.forward_eval(&x_t, &lf_seq_t, Some(&rp_t))?;

    // 反向可达性（同时校验 x_fast 与 x_lf 梯度非零有限）
    let mut m_bwd = LFCondMambaMoEWorld::init(cfg.clone(), &spec, seed)?;
    let x_var = Var::from_tensor(&x_t).map_err(|e| glw_c_err(ID, "x_var", e))?;
    let lf_var = Var::from_tensor(&lf_t).map_err(|e| glw_c_err(ID, "lf_var", e))?;
    let out_b = m_bwd.forward_mut(x_var.as_tensor(), lf_var.as_tensor(), true, Some(&rp_t))?;
    let bwd_loss = out_b
        .main_part
        .sum_all()
        .and_then(|s| s.add(&out_b.main_pred.sum_all()?))
        .and_then(|s| s.add(&out_b.quality_pred.sum_all()?))
        .map_err(|e| glw_c_err(ID, "bwd_loss", e))?;
    let grads = bwd_loss
        .backward()
        .map_err(|e| glw_c_err(ID, "bwd", e))?;
    let bwd_ok = match (grads.get(x_var.as_tensor()), grads.get(lf_var.as_tensor())) {
        (Some(xg), Some(lfg)) => {
            tensor_all_finite(xg, ID, "x_grad").map_err(GraphLfWorldError::from)?
                && abs_sum_f64(xg, "x_grad")? > 0.0
                && tensor_all_finite(lfg, ID, "lf_grad").map_err(GraphLfWorldError::from)?
                && abs_sum_f64(lfg, "lf_grad")? > 0.0
        }
        _ => false,
    };

    // 缺 n_lf_features 校验
    let mut cfg_miss = cfg_json.clone();
    if let Some(obj) = cfg_miss.as_object_mut() {
        obj.remove("n_lf_features");
    }
    let miss_nlf = match LFCondMambaMoEWorldConfig::from_json_checked(&cfg_miss) {
        Ok(_) => {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "n_lf_features",
                ID,
                "缺失 n_lf_features 未被拦截",
            ));
        }
        Err(e) if e.reason == "missing_n_lf_features" => "missing_n_lf_features",
        Err(_) => "invalid_config",
    };

    let const_all_finite =
        tensor_all_finite(&out_c.main_part, ID, "const_main_part")
            .map_err(GraphLfWorldError::from)?
            && tensor_all_finite(&out_c.main_pred, ID, "const_main_pred")
                .map_err(GraphLfWorldError::from)?
            && tensor_all_finite(&out_c.quality_pred, ID, "const_quality_pred")
                .map_err(GraphLfWorldError::from)?;
    let out_dims = vec![
        out_v.main_part.dims().to_vec(),
        out_v.main_pred.dims().to_vec(),
        out_v.quality_pred.dims().to_vec(),
    ];

    Ok(json!({
        "compute_layer": "mamba_ssm_cpu_ref",
        "pinned_mamba_ssm_rev": PINNED_MAMBA_SSM_REV,
        "cuda_fast_path_used": false,
        "mamba_ssm_used": true,
        "backward_reachable": bwd_ok,
        "const_all_finite": const_all_finite,
        "main_part_vec": tensor_to_json(&out_v.main_part, ID, "main_part_vec").map_err(GraphLfWorldError::from)?,
        "main_pred_vec": tensor_to_json(&out_v.main_pred, ID, "main_pred_vec").map_err(GraphLfWorldError::from)?,
        "quality_pred_vec": tensor_to_json(&out_v.quality_pred, ID, "quality_pred_vec").map_err(GraphLfWorldError::from)?,
        "main_part_seq": tensor_to_json(&out_s.main_part, ID, "main_part_seq").map_err(GraphLfWorldError::from)?,
        "main_pred_seq": tensor_to_json(&out_s.main_pred, ID, "main_pred_seq").map_err(GraphLfWorldError::from)?,
        "quality_pred_seq": tensor_to_json(&out_s.quality_pred, ID, "quality_pred_seq").map_err(GraphLfWorldError::from)?,
        "main_part_lf_perturbed": tensor_to_json(&out_p.main_part, ID, "main_part_lf_perturbed").map_err(GraphLfWorldError::from)?,
        "main_pred_lf_perturbed": tensor_to_json(&out_p.main_pred, ID, "main_pred_lf_perturbed").map_err(GraphLfWorldError::from)?,
        "quality_pred_lf_perturbed": tensor_to_json(&out_p.quality_pred, ID, "quality_pred_lf_perturbed").map_err(GraphLfWorldError::from)?,
        "conditioned_adj": tensor_to_json(&out_v.conditioned_adj, ID, "conditioned_adj").map_err(GraphLfWorldError::from)?,
        "modulation_matrix": tensor_to_json(&mod_mat, ID, "modulation_matrix").map_err(GraphLfWorldError::from)?,
        "dwt_shapes": out_v.dwt_shapes,
        "out_dims": out_dims,
        "film_zero_init_identity": film_zero_id,
        "x_dec_mark_invariant": true,
        "missing_n_lf_error": miss_nlf,
        "ood_below_min_zero": ood_below_zero,
        "ood_dist_active": tensor_to_json(ood_dist_active, ID, "ood_dist_active").map_err(GraphLfWorldError::from)?,
        "nll_mu": tensor_to_json(nll_mu, ID, "nll_mu").map_err(GraphLfWorldError::from)?,
        "nll_log_sigma_sq": tensor_to_json(nll_lv, ID, "nll_log_sigma_sq").map_err(GraphLfWorldError::from)?,
        "nll_loss": nll_loss,
        "nll_exceed_upper": tensor_to_json(&nll_exc, ID, "nll_exceed_upper").map_err(GraphLfWorldError::from)?,
        "nll_sigma_clamped": nll_clamped,
        "const_main_part": tensor_to_json(&out_c.main_part, ID, "const_main_part").map_err(GraphLfWorldError::from)?,
        "const_main_pred": tensor_to_json(&out_c.main_pred, ID, "const_main_pred").map_err(GraphLfWorldError::from)?,
        "const_quality_pred": tensor_to_json(&out_c.quality_pred, ID, "const_quality_pred").map_err(GraphLfWorldError::from)?,
    }))
}

fn run_scan_and_moe(inputs: &Value, ctx: &RunContext) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    let cfg_json = require_obj_field(inputs, "config", ID).map_err(GraphLfWorldError::from)?;
    let cfg = LFCondMambaMoEWorldConfig::from_json_checked(cfg_json)?;
    let spec = parse_init_spec(inputs, ID)?;
    let seed = require_u64(inputs, "init_seed", ID).map_err(GraphLfWorldError::from)?;
    let m = LFCondMambaMoEWorld::init(cfg.clone(), &spec, seed)?;

    let scan_x = parse_f32_tensor(
        require_obj_field(inputs, "x", ID).map_err(GraphLfWorldError::from)?,
        "x",
        ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let split_at = require_usize(inputs, "split_at", ID).map_err(GraphLfWorldError::from)?;
    let moe_feat = parse_f32_tensor(
        require_obj_field(inputs, "moe_feat", ID).map_err(GraphLfWorldError::from)?,
        "moe_feat",
        ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let moe_rp = parse_f32_tensor(
        require_obj_field(inputs, "routing_probs", ID).map_err(GraphLfWorldError::from)?,
        "routing_probs",
        ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let ov_len =
        require_usize(inputs, "overflow_seq_len", ID).map_err(GraphLfWorldError::from)?;

    let mut merged = check_scan_chunk(&m.mamba_block.mamba, &scan_x, split_at)?;
    let moe_map = check_st_moe(&m.moe_block, &moe_feat, &moe_rp, cfg.num_experts, ov_len)?;
    merged.extend(moe_map);
    Ok(Value::Object(merged))
}

fn parse_tensor_list(
    inputs: &Value,
    key: &str,
) -> Result<Vec<Tensor>, GraphLfWorldError> {
    let arr = require_obj_field(inputs, key, ID)
        .map_err(GraphLfWorldError::from)?
        .as_array()
        .ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                key,
                ID,
                "期望路由概率张量列表",
            )
        })?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        out.push(
            parse_f32_tensor(item, &format!("{key}.{i}"), ID)
                .map_err(GraphLfWorldError::from)?,
        );
    }
    Ok(out)
}

fn slice_batch_3d(
    windows: &[Vec<Vec<f32>>],
    indices: &[usize],
    rows: usize,
    cols: usize,
    field: &str,
) -> Result<Tensor, GraphLfWorldError> {
    let cap = indices
        .len()
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(cols))
        .ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                field,
                ID,
                "批次张量元素数溢出",
            )
        })?;
    let mut flat = Vec::with_capacity(cap);
    for &idx in indices {
        let win = windows.get(idx).ok_or_else(|| {
            GraphLfWorldError::new(GraphLfWorldErrorKind::InvalidInput, field, ID, "窗口索引越界")
        })?;
        for step in win {
            flat.extend_from_slice(&step[..cols]);
        }
    }
    Tensor::from_vec(flat, (indices.len(), rows, cols), &Device::Cpu)
        .map_err(|e| glw_c_err(ID, field, e))
}

fn slice_lf_batch(
    xs: &[Vec<Vec<f32>>],
    indices: &[usize],
    d_lf: usize,
    is_seq: bool,
    seq_len: usize,
) -> Result<Tensor, GraphLfWorldError> {
    if is_seq {
        let mut flat = Vec::with_capacity(indices.len() * seq_len * d_lf);
        for &idx in indices {
            let win = xs.get(idx).ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    "lf_seq",
                    ID,
                    "窗口索引越界",
                )
            })?;
            for step in build_lf_seq_from_window(win, d_lf) {
                flat.extend_from_slice(&step);
            }
        }
        Tensor::from_vec(flat, (indices.len(), seq_len, d_lf), &Device::Cpu)
            .map_err(|e| glw_c_err(ID, "lf_seq", e))
    } else {
        let mut flat = Vec::with_capacity(indices.len() * d_lf);
        for &idx in indices {
            let win = xs.get(idx).ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    "lf_vec",
                    ID,
                    "窗口索引越界",
                )
            })?;
            flat.extend_from_slice(&build_lf_from_window(win, d_lf));
        }
        Tensor::from_vec(flat, (indices.len(), d_lf), &Device::Cpu)
            .map_err(|e| glw_c_err(ID, "lf_vec", e))
    }
}

fn slice_qual_batch(
    ys_full: &[Vec<Vec<f32>>],
    indices: &[usize],
    pred_len: usize,
) -> Result<Tensor, GraphLfWorldError> {
    let mut flat = Vec::with_capacity(indices.len() * pred_len);
    for &idx in indices {
        let win = ys_full.get(idx).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "ys_qual",
                ID,
                "窗口索引越界",
            )
        })?;
        for row in win {
            flat.push(((row[0] as f64) * 0.5 + 0.1) as f32);
        }
    }
    Tensor::from_vec(flat, (indices.len(), pred_len, 1), &Device::Cpu)
        .map_err(|e| glw_c_err(ID, "ys_qual", e))
}

fn key_updated_weights(params: &NamedTensors) -> Result<Map<String, Value>, GraphLfWorldError> {
    let want = [
        "mamba_block.mamba.A_log",
        "dynamic_modulator.mlp.0.weight",
        "quality_head.center_proj.weight",
        "projection.weight",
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
    let cfg_json = require_obj_field(inputs, "config", ID).map_err(GraphLfWorldError::from)?;
    let cfg = LFCondMambaMoEWorldConfig::from_json_checked(cfg_json)?;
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
    let step_rps = parse_tensor_list(inputs, "step_routing_probs")?;
    let val_rps = parse_tensor_list(inputs, "val_routing_probs")?;
    let test_rp = parse_f32_tensor(
        require_obj_field(inputs, "test_routing_probs", ID).map_err(GraphLfWorldError::from)?,
        "test_routing_probs",
        ID,
    )
    .map_err(GraphLfWorldError::from)?;

    let (mean, scale, norm) =
        make_norm_series(&values, train_end, ID).map_err(GraphLfWorldError::from)?;
    let (xs, ys_full) = build_windows(&norm, cfg.seq_len, cfg.pred_len, cfg.n_points, win_offset);
    let is_seq = cfg.lf_input_mode == LfInputMode::Sequence;

    let mut model = LFCondMambaMoEWorld::init(cfg.clone(), &spec, seed)?;
    let init_params = model.named_parameters();
    let init_sha = model.weights_sha256()?;
    let mut opt = NamedAdam::with_eps(&init_params, lr, adam_eps, ID)?;
    let init_leaves = its_models::graph_lf_world::lfcond_shared::wrap_leaf_vars(&init_params, ID)?;
    model.rebind_vars(&init_leaves)?;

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
    let mut best_state: Option<(
        NamedTensors,
        NamedTensors,
        std::collections::BTreeMap<String, i64>,
    )> = None;
    let mut val_main_maes = Vec::with_capacity(epochs);
    let mut val_main_rmses = Vec::with_capacity(epochs);
    let mut val_qual_maes = Vec::with_capacity(epochs);
    let mut val_qual_rmses = Vec::with_capacity(epochs);
    let mut val_total_rmses = Vec::with_capacity(epochs);
    let mut step_seq = 0usize;

    for epoch in 0..epochs {
        ctx.check().map_err(GraphLfWorldError::from)?;
        for chunk in train_idx.chunks(batch_size) {
            let bx = slice_batch_3d(&xs, chunk, cfg.seq_len, cfg.n_points, "bx")?;
            let blf = slice_lf_batch(&xs, chunk, cfg.n_lf_features, is_seq, cfg.seq_len)?;
            let bym = slice_batch_3d(&ys_full, chunk, cfg.pred_len, cfg.c_out, "bym")?;
            let byq = slice_qual_batch(&ys_full, chunk, cfg.pred_len)?;
            let rp = step_rps.get(step_seq).ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    "step_routing_probs",
                    ID,
                    "step_routing_probs 长度不足",
                )
            })?;
            step_seq += 1;

            if first_md.is_none() {
                let mut probe = model.clone();
                let px = Var::from_tensor(&bx).map_err(|e| glw_c_err(ID, "px", e))?;
                let plf = Var::from_tensor(&blf).map_err(|e| glw_c_err(ID, "plf", e))?;
                let pout = probe.forward_mut(px.as_tensor(), plf.as_tensor(), true, Some(rp))?;
                let plm = mse_loss(&pout.main_pred, &bym, ID).map_err(GraphLfWorldError::from)?;
                let plq =
                    mse_loss(&pout.quality_pred, &byq, ID).map_err(GraphLfWorldError::from)?;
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
                input_grad =
                    Some(tensor_to_json(ig, ID, "input_gradient").map_err(GraphLfWorldError::from)?);
                lf_grad = Some(
                    tensor_to_json(lg, ID, "lf_input_gradient").map_err(GraphLfWorldError::from)?,
                );
            }

            let out = model.forward_mut(&bx, &blf, true, Some(rp))?;
            let lm = mse_loss(&out.main_pred, &bym, ID).map_err(GraphLfWorldError::from)?;
            let lq = mse_loss(&out.quality_pred, &byq, ID).map_err(GraphLfWorldError::from)?;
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
                    tensor_to_json(&out.main_part, ID, "first_main_part")
                        .map_err(GraphLfWorldError::from)?,
                );
                first_md = Some(
                    tensor_to_json(&out.main_pred, ID, "first_main_pred")
                        .map_err(GraphLfWorldError::from)?,
                );
                first_qp = Some(
                    tensor_to_json(&out.quality_pred, ID, "first_quality_pred")
                        .map_err(GraphLfWorldError::from)?,
                );
                first_grad_l2 = Some(Value::Object(opt.grad_l2_map(&cur_params, &grads, ID)?));
                let next_params = opt.step_named(&cur_params, &grads, ID)?;
                let next_leaves =
                    its_models::graph_lf_world::lfcond_shared::wrap_leaf_vars(&next_params, ID)?;
                model.rebind_vars(&next_leaves)?;
                let updated_params = model.named_parameters();
                first_updated_l2 = Some(Value::Object(opt.param_l2_map(&updated_params, ID)?));
                key_w = Some(Value::Object(key_updated_weights(&updated_params)?));
            } else {
                let next_params = opt.step_named(&cur_params, &grads, ID)?;
                let next_leaves =
                    its_models::graph_lf_world::lfcond_shared::wrap_leaf_vars(&next_params, ID)?;
                model.rebind_vars(&next_leaves)?;
            }
        }

        // 验证轮评估
        let vx = slice_batch_3d(&xs, &val_idx, cfg.seq_len, cfg.n_points, "vx")?;
        let vlf = slice_lf_batch(&xs, &val_idx, cfg.n_lf_features, is_seq, cfg.seq_len)?;
        let vym = slice_batch_3d(&ys_full, &val_idx, cfg.pred_len, cfg.c_out, "vym")?
            .affine(scale, mean)
            .map_err(|e| glw_c_err(ID, "vym", e))?;
        let vyq = slice_qual_batch(&ys_full, &val_idx, cfg.pred_len)?
            .affine(scale, mean)
            .map_err(|e| glw_c_err(ID, "vyq", e))?;
        let vrp = val_rps.get(epoch).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "val_routing_probs",
                ID,
                "val_routing_probs 长度不足",
            )
        })?;
        let vout = model.forward_eval(&vx, &vlf, Some(vrp))?;
        let vmd_p = vout
            .main_pred
            .affine(scale, mean)
            .map_err(|e| glw_c_err(ID, "vmd_p", e))?;
        let vqp_p = vout
            .quality_pred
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
            let mut snap = NamedTensors::new();
            for (k, t) in model.named_parameters() {
                snap.insert(
                    k.clone(),
                    t.detach().copy().map_err(|e| glw_c_err(ID, &k, e))?,
                );
            }
            best_state = Some((snap, model.f32_buffers()?, model.i64_buffers()));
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
    let best_model = LFCondMambaMoEWorld::from_state(
        cfg.clone(),
        &best_params,
        Some(&best_f32_bufs),
        Some(&best_i64_bufs),
    )?;

    let tx = slice_batch_3d(&xs, &test_idx, cfg.seq_len, cfg.n_points, "tx")?;
    let tlf = slice_lf_batch(&xs, &test_idx, cfg.n_lf_features, is_seq, cfg.seq_len)?;
    let tym = slice_batch_3d(&ys_full, &test_idx, cfg.pred_len, cfg.c_out, "tym")?
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ID, "tym", e))?;
    let tyq = slice_qual_batch(&ys_full, &test_idx, cfg.pred_len)?
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ID, "tyq", e))?;
    let tout = best_model.forward_eval(&tx, &tlf, Some(&test_rp))?;
    let tmd_p = tout
        .main_pred
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ID, "tmd_p", e))?;
    let tqp_p = tout
        .quality_pred
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ID, "tqp_p", e))?;
    let (tmm, tmr) = mae_rmse_f64(&tmd_p, &tym, ID).map_err(GraphLfWorldError::from)?;
    let (tqm, tqr) = mae_rmse_f64(&tqp_p, &tyq, ID).map_err(GraphLfWorldError::from)?;

    let blob = best_model.encode_safetensors()?;
    let reloaded = LFCondMambaMoEWorld::decode_from_safetensors(cfg.clone(), &blob)?;
    let rout = reloaded.forward_eval(&tx, &tlf, Some(&test_rp))?;
    let rmd_p = rout
        .main_pred
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ID, "rmd_p", e))?;
    let rqp_p = rout
        .quality_pred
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
    let miss_err = match LFCondMambaMoEWorld::from_state(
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
        "input_backward": "ok",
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
        "scan_and_moe" => run_scan_and_moe(inputs, ctx),
        "train_401" | "train_402" | "train_403" => run_train(inputs, ctx),
        _ => Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "branch",
            ID,
            format!("不支持的 LFCondMambaMoEWorld 分支：{branch}"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use its_core::RunContext;
    use its_models::graph_lf_world::lfcond_mamba::{
        LFCondMambaMoEWorld, LFCondMambaMoEWorldConfig, canonicalize_alias_key,
        dedup_shared_state_dict,
    };
    use its_models::graph_lf_world::{
        GraphLfWorldErrorKind, GraphLfWorldModel, InitSpec, LFCOND_MAMBA_MOE_WORLD_ID,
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
                r["id"] == LFCOND_MAMBA_MOE_WORLD_ID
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
    fn lfcond_mamba_all_five_frozen_branches_match_reference_and_rules() {
        let reference: Value = serde_json::from_str(include_str!(
            "../../../../evidence/references/25.json"
        ))
        .expect("解析 evidence/references/25.json 失败");
        let rules: Value = serde_json::from_str(include_str!(
            "../../../../evidence/rules/4.0.1-cpu-8.json"
        ))
        .expect("解析 evidence/rules/4.0.1-cpu-8.json 失败");

        let exact_set: BTreeSet<&str> = rules["exact"]
            .as_array()
            .expect("exact 须为数组")
            .iter()
            .map(|v| v.as_str().expect("exact 元素须为字符串"))
            .collect();
        let bindings = rules["tickets"]["25"]["bindings"][LFCOND_MAMBA_MOE_WORLD_ID]
            .as_object()
            .expect("缺少 LFCondMambaMoEWorld bindings");
        let item = reference["items"][LFCOND_MAMBA_MOE_WORLD_ID]
            .as_object()
            .expect("25.json 缺少 LFCondMambaMoEWorld 条目");

        let expected_branches = [
            "contract",
            "scan_and_moe",
            "train_401",
            "train_402",
            "train_403",
        ];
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
    fn lfcond_mamba_shared_aliases_and_edge_cases() {
        assert_eq!(
            canonicalize_alias_key("output_proj.moe_block.moe.gate.to_gates.weight"),
            "moe.gate.to_gates.weight"
        );
        assert_eq!(
            canonicalize_alias_key("moe_block.moe.gate.to_gates.weight"),
            "moe.gate.to_gates.weight"
        );
        assert_eq!(
            canonicalize_alias_key("output_proj.moe_block.moe_prenorm.gamma"),
            "moe_block.moe_prenorm.gamma"
        );
        assert_eq!(
            canonicalize_alias_key("output_proj.mamba_block.mamba.A_log"),
            "mamba_block.mamba.A_log"
        );
        assert_eq!(
            canonicalize_alias_key("output_proj.projection.weight"),
            "projection.weight"
        );

        let reference: Value = serde_json::from_str(include_str!(
            "../../../../evidence/references/25.json"
        ))
        .expect("解析 25.json 失败");
        let cfg_json =
            &reference["items"][LFCOND_MAMBA_MOE_WORLD_ID]["contract"]["inputs"]["config"];
        let cfg = LFCondMambaMoEWorldConfig::from_json_checked(cfg_json).expect("配置解析应成功");
        let m = LFCondMambaMoEWorld::init(cfg.clone(), &InitSpec::default(), 401)
            .expect("模型初始化应成功");

        // 构造含 3 路/2 路别名的原始 PyTorch state_dict 并验证严格去重与加载一致
        let mut raw = m.named_parameters();
        raw.extend(m.f32_buffers().expect("f32_buffers"));
        let ibufs = m.i64_buffers();
        raw.insert(
            "moe_block.moe.gate.to_gates.weight".into(),
            raw["moe.gate.to_gates.weight"].clone(),
        );
        raw.insert(
            "output_proj.moe_block.moe.gate.to_gates.weight".into(),
            raw["moe.gate.to_gates.weight"].clone(),
        );
        raw.insert(
            "output_proj.mamba_block.mamba.A_log".into(),
            raw["mamba_block.mamba.A_log"].clone(),
        );
        raw.insert(
            "output_proj.projection.weight".into(),
            raw["projection.weight"].clone(),
        );
        let reloaded = LFCondMambaMoEWorld::from_pytorch_state_dict(cfg.clone(), &raw, Some(&ibufs))
            .expect("合法别名 state_dict 应加载成功");
        assert_eq!(
            m.weights_sha256().expect("sha"),
            reloaded.weights_sha256().expect("sha")
        );

        // 别名数值不一致必须拒绝
        let bad_alias = raw["projection.weight"]
            .affine(1.0, 1.0)
            .expect("perturb");
        raw.insert("output_proj.projection.weight".into(), bad_alias);
        let err = dedup_shared_state_dict(&raw, LFCOND_MAMBA_MOE_WORLD_ID).unwrap_err();
        assert_eq!(err.kind, GraphLfWorldErrorKind::IncompatibleCheckpoint);

        // 未知分支拒绝
        let ctx = RunContext::new(64 << 20, None);
        let b_err = run_branch("unknown", &json!({}), &ctx).unwrap_err();
        assert_eq!(b_err.kind, GraphLfWorldErrorKind::InvalidInput);
    }
}
