//! `4.0.1-cpu-7`（#24，方案 A）多尺度 Mamba 离线参考 JSON 分派实现。

use candle_core::{DType, Device, Tensor, Var};
use its_core::{Error, RunContext};
use its_models::mamba::PINNED_MAMBA_SSM_REV;
use its_models::mamba::its_nn;
use its_models::multiscale_mamba::{
    MTMAMBA_BASE_ID, MTMAMBA_DWT_ID, MTMAMBA_MOE_ID, MTMAMBA_REVIN_ID, MTWAVEMAMBA_ID,
    MTWAVEMAMBA_MOE_ID, MTWaveMamba, MTWaveMambaConfig, MTWaveMambaMoe, MTWaveMambaMoeConfig,
    MtMambaBase, MtMambaBaseConfig, MtMambaDwt, MtMambaDwtConfig, MtMambaMoe, MtMambaMoeConfig,
    MtMambaRevin, MtMambaRevinConfig, MultiscaleMambaError, MultiscaleMambaErrorKind,
    MultiscaleMambaModel, NamedTensors, QC_MTWAVE_SME_ID, QcMtWaveSme, QcMtWaveSmeConfig,
    WAVEMAMBA_ID, WaveMamba, WaveMambaConfig, WaveMambaOutput,
};
use its_nn::multiscale_mamba::{MambaExpert, SrSme};
use its_nn::revin::RevIN;
use its_nn::tensor_ops::linear_nd_f32;
use serde_json::{Map, Value, json};

use crate::mamba::reference::check_module_scan_chunk;
use crate::mamba::{
    AdamOptimizer, mse_loss, parse_f32_tensor, require_f64, require_obj_field, require_str,
    require_u64, require_usize, tensor_all_finite, tensor_l2_f64, tensor_to_json,
    tensors_bit_equal,
};

use super::{
    adj_matrix_for, check_st_moe_block, dwt_shapes_and_out_dims, err_name, masked_mse, ms_c_err,
    parse_init_spec, run_dual_train, run_qc_train, validate_quality_gate,
};

fn cfg_err(id: &str) -> MultiscaleMambaError {
    MultiscaleMambaError::new(
        MultiscaleMambaErrorKind::InvalidConfig,
        "config",
        id,
        "配置非法",
    )
}

fn require_grad_f64(
    map: &Map<String, Value>,
    key: &str,
    origin: &str,
) -> Result<f64, MultiscaleMambaError> {
    let val = map.get(key).and_then(Value::as_f64).ok_or_else(|| {
        MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::Tensor,
            key,
            origin,
            "缺少梯度范数字段或类型非法",
        )
    })?;
    if !val.is_finite() {
        return Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::Tensor,
            key,
            origin,
            "梯度范数含非有限值",
        ));
    }
    Ok(val)
}

fn permute_pair(x: &Tensor, id: &str) -> Result<Tensor, MultiscaleMambaError> {
    Tensor::cat(
        &[
            &x.narrow(0, 1, 1).map_err(|e| ms_c_err(id, "p1", e))?,
            &x.narrow(0, 0, 1).map_err(|e| ms_c_err(id, "p0", e))?,
        ],
        0,
    )
    .map_err(|e| ms_c_err(id, "perm", e))
}

fn copy_matching(dst: &NamedTensors, src: &NamedTensors, key_map: &[(&str, &str)]) -> NamedTensors {
    let mut out = dst.clone();
    for (dk, dv) in dst {
        let sk = key_map
            .iter()
            .find(|&&(k, _)| k == dk.as_str())
            .map_or(dk.as_str(), |&(_, v)| v);
        if let Some(sv) = src.get(sk)
            && sv.dims() == dv.dims()
        {
            out.insert(dk.clone(), sv.clone());
        }
    }
    out
}

fn max_abs_diff(
    a: &Tensor,
    b: &Tensor,
    id: &str,
    field: &str,
) -> Result<f64, MultiscaleMambaError> {
    let va = a
        .detach()
        .sub(&b.detach())
        .and_then(|d| d.abs())
        .and_then(|d| d.flatten_all())
        .and_then(|d| d.to_vec1::<f32>())
        .map_err(|e| ms_c_err(id, field, e))?;
    Ok(va
        .into_iter()
        .fold(0.0_f64, |acc, v| acc.max(v.abs() as f64)))
}

fn map_equal_bits(
    a: &NamedTensors,
    b: &NamedTensors,
    prefix: &str,
    id: &str,
) -> Result<bool, MultiscaleMambaError> {
    for (k, va) in a {
        if !k.starts_with(prefix) {
            continue;
        }
        let Some(vb) = b.get(k) else {
            return Ok(false);
        };
        if !tensors_bit_equal(va, vb, id, k).map_err(MultiscaleMambaError::from)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn srsme_from_params(
    template: &SrSme,
    params: &NamedTensors,
    id: &str,
) -> Result<SrSme, MultiscaleMambaError> {
    let get = |k: &str| -> Result<Tensor, MultiscaleMambaError> {
        params.get(k).cloned().ok_or_else(|| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::IncompatibleCheckpoint,
                k,
                id,
                "缺少 SRSME 变量",
            )
        })
    };
    let mut experts = Vec::with_capacity(template.experts.len());
    for (ei, exp) in template.experts.iter().enumerate() {
        let ep = format!("srsme.experts.{ei}");
        let mut core = exp.core.clone();
        core.in_proj_weight = get(&format!("{ep}.core.in_proj.weight"))?;
        core.conv1d_weight = get(&format!("{ep}.core.conv1d.weight"))?;
        if core.conv1d_bias.is_some() {
            core.conv1d_bias = Some(get(&format!("{ep}.core.conv1d.bias"))?);
        }
        core.x_proj_weight = get(&format!("{ep}.core.x_proj.weight"))?;
        core.dt_proj_weight = get(&format!("{ep}.core.dt_proj.weight"))?;
        core.dt_proj_bias = get(&format!("{ep}.core.dt_proj.bias"))?;
        core.a_log = get(&format!("{ep}.core.A_log"))?;
        core.d_skip = get(&format!("{ep}.core.D"))?;
        core.out_proj_weight = get(&format!("{ep}.core.out_proj.weight"))?;
        experts.push(MambaExpert {
            in_channels: exp.in_channels,
            norm: its_nn::mamba::LayerNorm {
                weight: get(&format!("{ep}.norm.weight"))?,
                bias: get(&format!("{ep}.norm.bias"))?,
                eps: exp.norm.eps,
            },
            in_proj_w: get(&format!("{ep}.in_proj.weight"))?,
            in_proj_b: get(&format!("{ep}.in_proj.bias"))?,
            core,
            out_proj_w: get(&format!("{ep}.out_proj.weight"))?,
            out_proj_b: get(&format!("{ep}.out_proj.bias"))?,
        });
    }
    Ok(SrSme {
        n_nodes: template.n_nodes,
        n_experts: template.n_experts,
        top_k: template.top_k,
        out_dim: template.out_dim,
        gate_w: get("srsme.gate.weight")?,
        gate_b: get("srsme.gate.bias")?,
        experts,
        quality_head_w: get("srsme.quality_head.weight")?,
        quality_head_b: get("srsme.quality_head.bias")?,
    })
}

fn wavemamba_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, MultiscaleMambaError> {
    ctx.check().map_err(MultiscaleMambaError::from)?;
    let id = WAVEMAMBA_ID;
    let cfg_d: WaveMambaConfig = serde_json::from_value(
        require_obj_field(inputs, "config", id)
            .map_err(MultiscaleMambaError::from)?
            .clone(),
    )
    .map_err(|_| cfg_err(id))?;
    let cfg_s: WaveMambaConfig = serde_json::from_value(
        require_obj_field(inputs, "single_config", id)
            .map_err(MultiscaleMambaError::from)?
            .clone(),
    )
    .map_err(|_| cfg_err(id))?;
    let cfg_nr: WaveMambaConfig = serde_json::from_value(
        require_obj_field(inputs, "no_revin_config", id)
            .map_err(MultiscaleMambaError::from)?
            .clone(),
    )
    .map_err(|_| cfg_err(id))?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id).map_err(MultiscaleMambaError::from)?;
    let x = parse_f32_tensor(
        require_obj_field(inputs, "x", id).map_err(MultiscaleMambaError::from)?,
        "x",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let const_x = parse_f32_tensor(
        require_obj_field(inputs, "const_x", id).map_err(MultiscaleMambaError::from)?,
        "const_x",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;

    let m_d = WaveMamba::init(cfg_d.clone(), &spec, seed)?;
    let m_s = WaveMamba::init(cfg_s, &spec, seed)?;
    let m_nr = WaveMamba::init(cfg_nr, &spec, seed)?;
    let dwt_bufs = m_d.f32_buffers()?;
    let opt = AdamOptimizer::new(&m_d.named_parameters(), 1e-3, id)
        .map_err(MultiscaleMambaError::from)?;
    let m_w = WaveMamba::from_state(cfg_d.clone(), &opt.params_map(), Some(&dwt_bufs))?;
    let xv = Var::from_tensor(&x).map_err(|e| ms_c_err(id, "xv", e))?;
    let (main_p, extra_p) = match m_w.forward(xv.as_tensor())?.0 {
        WaveMambaOutput::Dual {
            main_part,
            extra_out,
        } => (main_part, extra_out),
        WaveMambaOutput::Single(_) => {
            return Err(cfg_err(id));
        }
    };
    let grads = main_p
        .sum_all()
        .and_then(|s| s.add(&extra_p.sum_all()?))
        .and_then(|l| l.backward())
        .map_err(|e| ms_c_err(id, "bwd", e))?;
    let bwd_ok = grads
        .get(xv.as_tensor())
        .map(|g| {
            tensor_all_finite(g, id, "ig")
                .and_then(|fin| tensor_l2_f64(g, id, "ig").map(|n| fin && n > 0.0))
        })
        .transpose()
        .map_err(MultiscaleMambaError::from)?
        .unwrap_or(false);
    let gl2 = opt
        .grad_l2_map(&grads, id)
        .map_err(MultiscaleMambaError::from)?;
    let proj_zero = gl2
        .get("projection.weight")
        .and_then(Value::as_f64)
        .unwrap_or(1.0)
        == 0.0
        && gl2
            .get("projection.bias")
            .and_then(Value::as_f64)
            .unwrap_or(1.0)
            == 0.0;

    let out_s = match m_s.forward(&x)?.0 {
        WaveMambaOutput::Single(t) => t,
        WaveMambaOutput::Dual { .. } => return Err(cfg_err(id)),
    };
    let out_nr = match m_nr.forward(&x)?.0 {
        WaveMambaOutput::Single(t) => t,
        WaveMambaOutput::Dual { .. } => return Err(cfg_err(id)),
    };
    let (perm_m, perm_e) = match m_d.forward(&permute_pair(&x, id)?)?.0 {
        WaveMambaOutput::Dual {
            main_part,
            extra_out,
        } => (main_part, extra_out),
        WaveMambaOutput::Single(_) => return Err(cfg_err(id)),
    };
    let (cst_m, cst_e) = match m_d.forward(&const_x)?.0 {
        WaveMambaOutput::Dual {
            main_part,
            extra_out,
        } => (main_part, extra_out),
        WaveMambaOutput::Single(_) => return Err(cfg_err(id)),
    };
    let (dwt_shapes, out_dims) = dwt_shapes_and_out_dims(&m_d.dwt, &m_d.nets, &x, id)?;
    let adj = adj_matrix_for(&m_d.graph_constructor, cfg_d.n_points, id)?;
    let cst_ok = tensor_all_finite(&cst_m, id, "cm").map_err(MultiscaleMambaError::from)?
        && tensor_all_finite(&cst_e, id, "ce").map_err(MultiscaleMambaError::from)?;

    Ok(json!({
        "pinned_mamba_ssm_rev": PINNED_MAMBA_SSM_REV,
        "compute_layer": "mamba_ssm_cpu_ref",
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "unused_projection_grad_zero": proj_zero,
        "d_model_ignored_width_equals_points": m_d.mamba_block.mamba.cfg.d_model == cfg_d.n_points,
        "output_single": tensor_to_json(&out_s, id, "output_single").map_err(MultiscaleMambaError::from)?,
        "output_no_revin": tensor_to_json(&out_nr, id, "output_no_revin").map_err(MultiscaleMambaError::from)?,
        "main_part": tensor_to_json(&main_p, id, "main_part").map_err(MultiscaleMambaError::from)?,
        "extra_out": tensor_to_json(&extra_p, id, "extra_out").map_err(MultiscaleMambaError::from)?,
        "dwt_shapes": dwt_shapes,
        "out_dims": out_dims,
        "adj_matrix": tensor_to_json(&adj, id, "adj_matrix").map_err(MultiscaleMambaError::from)?,
        "const_main_output": tensor_to_json(&cst_m, id, "const_main_output").map_err(MultiscaleMambaError::from)?,
        "const_extra_output": tensor_to_json(&cst_e, id, "const_extra_output").map_err(MultiscaleMambaError::from)?,
        "const_all_finite": cst_ok,
        "permuted_main_output": tensor_to_json(&perm_m, id, "permuted_main_output").map_err(MultiscaleMambaError::from)?,
        "permuted_extra_output": tensor_to_json(&perm_e, id, "permuted_extra_output").map_err(MultiscaleMambaError::from)?,
    }))
}

fn mtwavemamba_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, MultiscaleMambaError> {
    ctx.check().map_err(MultiscaleMambaError::from)?;
    let id = MTWAVEMAMBA_ID;
    let cfg: MTWaveMambaConfig = serde_json::from_value(
        require_obj_field(inputs, "config", id)
            .map_err(MultiscaleMambaError::from)?
            .clone(),
    )
    .map_err(|_| cfg_err(id))?;
    let cfg_nr: MTWaveMambaConfig = serde_json::from_value(
        require_obj_field(inputs, "no_revin_config", id)
            .map_err(MultiscaleMambaError::from)?
            .clone(),
    )
    .map_err(|_| cfg_err(id))?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id).map_err(MultiscaleMambaError::from)?;
    let x = parse_f32_tensor(
        require_obj_field(inputs, "x", id).map_err(MultiscaleMambaError::from)?,
        "x",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let const_x = parse_f32_tensor(
        require_obj_field(inputs, "const_x", id).map_err(MultiscaleMambaError::from)?,
        "const_x",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;

    let m = MTWaveMamba::init(cfg.clone(), &spec, seed)?;
    let m_nr = MTWaveMamba::init(cfg_nr, &spec, seed)?;
    let xv = Var::from_tensor(&x).map_err(|e| ms_c_err(id, "xv", e))?;
    let (main_p, extra_p, _) = m.forward(xv.as_tensor())?;
    let grads = main_p
        .sum_all()
        .and_then(|s| s.add(&extra_p.sum_all()?))
        .and_then(|l| l.backward())
        .map_err(|e| ms_c_err(id, "bwd", e))?;
    let bwd_ok = grads
        .get(xv.as_tensor())
        .map(|g| {
            tensor_all_finite(g, id, "ig")
                .and_then(|fin| tensor_l2_f64(g, id, "ig").map(|n| fin && n > 0.0))
        })
        .transpose()
        .map_err(MultiscaleMambaError::from)?
        .unwrap_or(false);
    let (nr_m, nr_e, _) = m_nr.forward(&x)?;
    let (perm_m, perm_e, _) = m.forward(&permute_pair(&x, id)?)?;
    let (cst_m, cst_e, _) = m.forward(&const_x)?;
    let (dwt_shapes, out_dims) = dwt_shapes_and_out_dims(&m.dwt, &m.nets, &x, id)?;
    let adj = adj_matrix_for(&m.graph_constructor, cfg.n_points, id)?;
    let cst_ok = tensor_all_finite(&cst_m, id, "cm").map_err(MultiscaleMambaError::from)?
        && tensor_all_finite(&cst_e, id, "ce").map_err(MultiscaleMambaError::from)?;

    Ok(json!({
        "pinned_mamba_ssm_rev": PINNED_MAMBA_SSM_REV,
        "compute_layer": "mamba_ssm_cpu_ref",
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "main_part": tensor_to_json(&main_p, id, "main_part").map_err(MultiscaleMambaError::from)?,
        "extra_out": tensor_to_json(&extra_p, id, "extra_out").map_err(MultiscaleMambaError::from)?,
        "main_part_no_revin": tensor_to_json(&nr_m, id, "main_part_no_revin").map_err(MultiscaleMambaError::from)?,
        "extra_out_no_revin": tensor_to_json(&nr_e, id, "extra_out_no_revin").map_err(MultiscaleMambaError::from)?,
        "dwt_shapes": dwt_shapes,
        "out_dims": out_dims,
        "adj_matrix": tensor_to_json(&adj, id, "adj_matrix").map_err(MultiscaleMambaError::from)?,
        "const_main_output": tensor_to_json(&cst_m, id, "const_main_output").map_err(MultiscaleMambaError::from)?,
        "const_extra_output": tensor_to_json(&cst_e, id, "const_extra_output").map_err(MultiscaleMambaError::from)?,
        "const_all_finite": cst_ok,
        "permuted_main_output": tensor_to_json(&perm_m, id, "permuted_main_output").map_err(MultiscaleMambaError::from)?,
        "permuted_extra_output": tensor_to_json(&perm_e, id, "permuted_extra_output").map_err(MultiscaleMambaError::from)?,
    }))
}

fn mtwavemamba_moe_contract(
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, MultiscaleMambaError> {
    ctx.check().map_err(MultiscaleMambaError::from)?;
    let id = MTWAVEMAMBA_MOE_ID;
    let cfg: MTWaveMambaMoeConfig = serde_json::from_value(
        require_obj_field(inputs, "config", id)
            .map_err(MultiscaleMambaError::from)?
            .clone(),
    )
    .map_err(|_| cfg_err(id))?;
    let cfg_nr: MTWaveMambaMoeConfig = serde_json::from_value(
        require_obj_field(inputs, "no_revin_config", id)
            .map_err(MultiscaleMambaError::from)?
            .clone(),
    )
    .map_err(|_| cfg_err(id))?;
    let cfg_pair: MTWaveMambaConfig = serde_json::from_value(
        require_obj_field(inputs, "paired_config", id)
            .map_err(MultiscaleMambaError::from)?
            .clone(),
    )
    .map_err(|_| cfg_err(id))?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id).map_err(MultiscaleMambaError::from)?;
    let x = parse_f32_tensor(
        require_obj_field(inputs, "x", id).map_err(MultiscaleMambaError::from)?,
        "x",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let const_x = parse_f32_tensor(
        require_obj_field(inputs, "const_x", id).map_err(MultiscaleMambaError::from)?,
        "const_x",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let rp = parse_f32_tensor(
        require_obj_field(inputs, "routing_probs", id).map_err(MultiscaleMambaError::from)?,
        "routing_probs",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;

    let m = MTWaveMambaMoe::init(cfg.clone(), &spec, seed)?;
    let m_nr = MTWaveMambaMoe::init(cfg_nr, &spec, seed)?;
    let pair_tpl = MTWaveMamba::init(cfg_pair.clone(), &spec, seed)?;
    let pair_params = copy_matching(
        &pair_tpl.named_parameters(),
        &m.named_parameters(),
        &[
            ("output_proj.weight", "projection.weight"),
            ("output_proj.bias", "projection.bias"),
        ],
    );
    let m_pair = MTWaveMamba::from_state(cfg_pair, &pair_params, Some(&pair_tpl.f32_buffers()?))?;

    let xv = Var::from_tensor(&x).map_err(|e| ms_c_err(id, "xv", e))?;
    let (main_p, extra_p, _, _, _) = m.forward(xv.as_tensor(), false, Some(&rp))?;
    let grads = main_p
        .sum_all()
        .and_then(|s| s.add(&extra_p.sum_all()?))
        .and_then(|l| l.backward())
        .map_err(|e| ms_c_err(id, "bwd", e))?;
    let bwd_ok = grads
        .get(xv.as_tensor())
        .map(|g| {
            tensor_all_finite(g, id, "ig")
                .and_then(|fin| tensor_l2_f64(g, id, "ig").map(|n| fin && n > 0.0))
        })
        .transpose()
        .map_err(MultiscaleMambaError::from)?
        .unwrap_or(false);
    let (nr_m, nr_e, _, _, _) = m_nr.forward(&x, false, Some(&rp))?;
    let (perm_m, perm_e, _, _, _) = m.forward(&permute_pair(&x, id)?, false, Some(&rp))?;
    let (cst_m, cst_e, _, _, _) = m.forward(&const_x, false, Some(&rp))?;
    let (pair_m, pair_e, _) = m_pair.forward(&x)?;
    let main_diff = max_abs_diff(&main_p, &pair_m, id, "main_diff")?;
    let extra_diff = max_abs_diff(&extra_p, &pair_e, id, "extra_diff")?;
    let (dwt_shapes, out_dims) = dwt_shapes_and_out_dims(&m.dwt, &m.nets, &x, id)?;
    let adj = adj_matrix_for(&m.graph_constructor, cfg.n_points, id)?;
    let cst_ok = tensor_all_finite(&cst_m, id, "cm").map_err(MultiscaleMambaError::from)?
        && tensor_all_finite(&cst_e, id, "ce").map_err(MultiscaleMambaError::from)?;

    Ok(json!({
        "pinned_mamba_ssm_rev": PINNED_MAMBA_SSM_REV,
        "compute_layer": "mamba_ssm_cpu_ref",
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "main_part": tensor_to_json(&main_p, id, "main_part").map_err(MultiscaleMambaError::from)?,
        "extra_out": tensor_to_json(&extra_p, id, "extra_out").map_err(MultiscaleMambaError::from)?,
        "main_part_no_revin": tensor_to_json(&nr_m, id, "main_part_no_revin").map_err(MultiscaleMambaError::from)?,
        "extra_out_no_revin": tensor_to_json(&nr_e, id, "extra_out_no_revin").map_err(MultiscaleMambaError::from)?,
        "dwt_shapes": dwt_shapes,
        "out_dims": out_dims,
        "adj_matrix": tensor_to_json(&adj, id, "adj_matrix").map_err(MultiscaleMambaError::from)?,
        "paired_mtwavemamba_main": tensor_to_json(&pair_m, id, "paired_mtwavemamba_main").map_err(MultiscaleMambaError::from)?,
        "paired_mtwavemamba_extra": tensor_to_json(&pair_e, id, "paired_mtwavemamba_extra").map_err(MultiscaleMambaError::from)?,
        "main_diff_vs_mtwavemamba": main_diff,
        "extra_diff_vs_mtwavemamba": extra_diff,
        "const_main_output": tensor_to_json(&cst_m, id, "const_main_output").map_err(MultiscaleMambaError::from)?,
        "const_extra_output": tensor_to_json(&cst_e, id, "const_extra_output").map_err(MultiscaleMambaError::from)?,
        "const_all_finite": cst_ok,
        "permuted_main_output": tensor_to_json(&perm_m, id, "permuted_main_output").map_err(MultiscaleMambaError::from)?,
        "permuted_extra_output": tensor_to_json(&perm_e, id, "permuted_extra_output").map_err(MultiscaleMambaError::from)?,
    }))
}

fn mtmamba_base_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, MultiscaleMambaError> {
    ctx.check().map_err(MultiscaleMambaError::from)?;
    let id = MTMAMBA_BASE_ID;
    let cfg: MtMambaBaseConfig = serde_json::from_value(
        require_obj_field(inputs, "config", id)
            .map_err(MultiscaleMambaError::from)?
            .clone(),
    )
    .map_err(|_| cfg_err(id))?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id).map_err(MultiscaleMambaError::from)?;
    let x = parse_f32_tensor(
        require_obj_field(inputs, "x", id).map_err(MultiscaleMambaError::from)?,
        "x",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let const_x = parse_f32_tensor(
        require_obj_field(inputs, "const_x", id).map_err(MultiscaleMambaError::from)?,
        "const_x",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;

    let m = MtMambaBase::init(cfg, &spec, seed)?;
    let xv = Var::from_tensor(&x).map_err(|e| ms_c_err(id, "xv", e))?;
    let (main_p, extra_p, x_model) = m.forward(xv.as_tensor())?;
    let grads = main_p
        .sum_all()
        .and_then(|s| s.add(&extra_p.sum_all()?))
        .and_then(|l| l.backward())
        .map_err(|e| ms_c_err(id, "bwd", e))?;
    let bwd_ok = grads
        .get(xv.as_tensor())
        .map(|g| {
            tensor_all_finite(g, id, "ig")
                .and_then(|fin| tensor_l2_f64(g, id, "ig").map(|n| fin && n > 0.0))
        })
        .transpose()
        .map_err(MultiscaleMambaError::from)?
        .unwrap_or(false);
    let (perm_m, perm_e, _) = m.forward(&permute_pair(&x, id)?)?;
    let (cst_m, cst_e, _) = m.forward(&const_x)?;
    let cst_ok = tensor_all_finite(&cst_m, id, "cm").map_err(MultiscaleMambaError::from)?
        && tensor_all_finite(&cst_e, id, "ce").map_err(MultiscaleMambaError::from)?;

    Ok(json!({
        "pinned_mamba_ssm_rev": PINNED_MAMBA_SSM_REV,
        "compute_layer": "mamba_ssm_cpu_ref",
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "x_model": tensor_to_json(&x_model, id, "x_model").map_err(MultiscaleMambaError::from)?,
        "main_part": tensor_to_json(&main_p, id, "main_part").map_err(MultiscaleMambaError::from)?,
        "extra_out": tensor_to_json(&extra_p, id, "extra_out").map_err(MultiscaleMambaError::from)?,
        "const_main_output": tensor_to_json(&cst_m, id, "const_main_output").map_err(MultiscaleMambaError::from)?,
        "const_extra_output": tensor_to_json(&cst_e, id, "const_extra_output").map_err(MultiscaleMambaError::from)?,
        "const_all_finite": cst_ok,
        "permuted_main_output": tensor_to_json(&perm_m, id, "permuted_main_output").map_err(MultiscaleMambaError::from)?,
        "permuted_extra_output": tensor_to_json(&perm_e, id, "permuted_extra_output").map_err(MultiscaleMambaError::from)?,
    }))
}

fn mtmamba_revin_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, MultiscaleMambaError> {
    ctx.check().map_err(MultiscaleMambaError::from)?;
    let id = MTMAMBA_REVIN_ID;
    let cfg: MtMambaRevinConfig = serde_json::from_value(
        require_obj_field(inputs, "config", id)
            .map_err(MultiscaleMambaError::from)?
            .clone(),
    )
    .map_err(|_| cfg_err(id))?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id).map_err(MultiscaleMambaError::from)?;
    let x = parse_f32_tensor(
        require_obj_field(inputs, "x", id).map_err(MultiscaleMambaError::from)?,
        "x",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let const_x = parse_f32_tensor(
        require_obj_field(inputs, "const_x", id).map_err(MultiscaleMambaError::from)?,
        "const_x",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;

    let m = MtMambaRevin::init(cfg.clone(), &spec, seed)?;
    let base_tpl = MtMambaBase::init(cfg.clone(), &spec, seed)?;
    let base_p = copy_matching(&base_tpl.named_parameters(), &m.named_parameters(), &[]);
    let m_base = MtMambaBase::from_state(cfg.clone(), &base_p)?;

    let xv = Var::from_tensor(&x).map_err(|e| ms_c_err(id, "xv", e))?;
    let (main_p, extra_p, rev_norm) = m.forward(xv.as_tensor())?;
    let grads = main_p
        .sum_all()
        .and_then(|s| s.add(&extra_p.sum_all()?))
        .and_then(|l| l.backward())
        .map_err(|e| ms_c_err(id, "bwd", e))?;
    let bwd_ok = grads
        .get(xv.as_tensor())
        .map(|g| {
            tensor_all_finite(g, id, "ig")
                .and_then(|fin| tensor_l2_f64(g, id, "ig").map(|n| fin && n > 0.0))
        })
        .transpose()
        .map_err(MultiscaleMambaError::from)?
        .unwrap_or(false);

    let rv_unit = RevIN {
        num_features: cfg.n_points,
        eps: m.revin.eps,
        subtract_last: m.revin.subtract_last,
        affine_weight: Some(
            Tensor::ones(cfg.n_points, DType::F32, &Device::Cpu)
                .map_err(|e| ms_c_err(id, "rw", e))?,
        ),
        affine_bias: Some(
            Tensor::zeros(cfg.n_points, DType::F32, &Device::Cpu)
                .map_err(|e| ms_c_err(id, "rb", e))?,
        ),
    };
    let (rn, st) = rv_unit.norm(&x).map_err(|e| ms_c_err(id, "rn", e))?;
    let rt = rv_unit
        .denorm(&rn, &st)
        .map_err(|e| ms_c_err(id, "rt", e))?;
    let rt_max = max_abs_diff(&rt, &x, id, "rt_max")?;

    let (base_m, base_e, _) = m_base.forward(&x)?;
    let (perm_m, perm_e, _) = m.forward(&permute_pair(&x, id)?)?;
    let (cst_m, cst_e, _) = m.forward(&const_x)?;
    let cst_ok = tensor_all_finite(&cst_m, id, "cm").map_err(MultiscaleMambaError::from)?
        && tensor_all_finite(&cst_e, id, "ce").map_err(MultiscaleMambaError::from)?;

    Ok(json!({
        "pinned_mamba_ssm_rev": PINNED_MAMBA_SSM_REV,
        "compute_layer": "mamba_ssm_cpu_ref",
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "revin_norm_out": tensor_to_json(&rev_norm, id, "revin_norm_out").map_err(MultiscaleMambaError::from)?,
        "revin_denorm_roundtrip_max_abs": rt_max,
        "main_part": tensor_to_json(&main_p, id, "main_part").map_err(MultiscaleMambaError::from)?,
        "extra_out": tensor_to_json(&extra_p, id, "extra_out").map_err(MultiscaleMambaError::from)?,
        "paired_base_main": tensor_to_json(&base_m, id, "paired_base_main").map_err(MultiscaleMambaError::from)?,
        "paired_base_extra": tensor_to_json(&base_e, id, "paired_base_extra").map_err(MultiscaleMambaError::from)?,
        "main_diff_vs_base": max_abs_diff(&main_p, &base_m, id, "main_diff")?,
        "extra_diff_vs_base": max_abs_diff(&extra_p, &base_e, id, "extra_diff")?,
        "const_main_output": tensor_to_json(&cst_m, id, "const_main_output").map_err(MultiscaleMambaError::from)?,
        "const_extra_output": tensor_to_json(&cst_e, id, "const_extra_output").map_err(MultiscaleMambaError::from)?,
        "const_all_finite": cst_ok,
        "permuted_main_output": tensor_to_json(&perm_m, id, "permuted_main_output").map_err(MultiscaleMambaError::from)?,
        "permuted_extra_output": tensor_to_json(&perm_e, id, "permuted_extra_output").map_err(MultiscaleMambaError::from)?,
    }))
}

fn mtmamba_dwt_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, MultiscaleMambaError> {
    ctx.check().map_err(MultiscaleMambaError::from)?;
    let id = MTMAMBA_DWT_ID;
    let cfg: MtMambaDwtConfig = serde_json::from_value(
        require_obj_field(inputs, "config", id)
            .map_err(MultiscaleMambaError::from)?
            .clone(),
    )
    .map_err(|_| cfg_err(id))?;
    let cfg_base: MtMambaBaseConfig = serde_json::from_value(
        require_obj_field(inputs, "paired_config", id)
            .map_err(MultiscaleMambaError::from)?
            .clone(),
    )
    .map_err(|_| cfg_err(id))?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id).map_err(MultiscaleMambaError::from)?;
    let x = parse_f32_tensor(
        require_obj_field(inputs, "x", id).map_err(MultiscaleMambaError::from)?,
        "x",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let const_x = parse_f32_tensor(
        require_obj_field(inputs, "const_x", id).map_err(MultiscaleMambaError::from)?,
        "const_x",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;

    let m = MtMambaDwt::init(cfg.clone(), &spec, seed)?;
    let base_tpl = MtMambaBase::init(cfg_base.clone(), &spec, seed)?;
    let base_p = copy_matching(&base_tpl.named_parameters(), &m.named_parameters(), &[]);
    let m_base = MtMambaBase::from_state(cfg_base, &base_p)?;

    let xv = Var::from_tensor(&x).map_err(|e| ms_c_err(id, "xv", e))?;
    let (main_p, extra_p, _) = m.forward(xv.as_tensor())?;
    let grads = main_p
        .sum_all()
        .and_then(|s| s.add(&extra_p.sum_all()?))
        .and_then(|l| l.backward())
        .map_err(|e| ms_c_err(id, "bwd", e))?;
    let bwd_ok = grads
        .get(xv.as_tensor())
        .map(|g| {
            tensor_all_finite(g, id, "ig")
                .and_then(|fin| tensor_l2_f64(g, id, "ig").map(|n| fin && n > 0.0))
        })
        .transpose()
        .map_err(MultiscaleMambaError::from)?
        .unwrap_or(false);
    let (base_m, base_e, _) = m_base.forward(&x)?;
    let (perm_m, perm_e, _) = m.forward(&permute_pair(&x, id)?)?;
    let (cst_m, cst_e, _) = m.forward(&const_x)?;
    let (dwt_shapes, out_dims) = dwt_shapes_and_out_dims(&m.dwt, &m.nets, &x, id)?;
    let adj = adj_matrix_for(&m.graph_constructor, cfg.n_points, id)?;
    let cst_ok = tensor_all_finite(&cst_m, id, "cm").map_err(MultiscaleMambaError::from)?
        && tensor_all_finite(&cst_e, id, "ce").map_err(MultiscaleMambaError::from)?;

    Ok(json!({
        "pinned_mamba_ssm_rev": PINNED_MAMBA_SSM_REV,
        "compute_layer": "mamba_ssm_cpu_ref",
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "dwt_shapes": dwt_shapes,
        "out_dims": out_dims,
        "adj_matrix": tensor_to_json(&adj, id, "adj_matrix").map_err(MultiscaleMambaError::from)?,
        "main_part": tensor_to_json(&main_p, id, "main_part").map_err(MultiscaleMambaError::from)?,
        "extra_out": tensor_to_json(&extra_p, id, "extra_out").map_err(MultiscaleMambaError::from)?,
        "paired_base_main": tensor_to_json(&base_m, id, "paired_base_main").map_err(MultiscaleMambaError::from)?,
        "paired_base_extra": tensor_to_json(&base_e, id, "paired_base_extra").map_err(MultiscaleMambaError::from)?,
        "main_diff_vs_base": max_abs_diff(&main_p, &base_m, id, "main_diff")?,
        "const_main_output": tensor_to_json(&cst_m, id, "const_main_output").map_err(MultiscaleMambaError::from)?,
        "const_extra_output": tensor_to_json(&cst_e, id, "const_extra_output").map_err(MultiscaleMambaError::from)?,
        "const_all_finite": cst_ok,
        "permuted_main_output": tensor_to_json(&perm_m, id, "permuted_main_output").map_err(MultiscaleMambaError::from)?,
        "permuted_extra_output": tensor_to_json(&perm_e, id, "permuted_extra_output").map_err(MultiscaleMambaError::from)?,
    }))
}

fn mtmamba_moe_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, MultiscaleMambaError> {
    ctx.check().map_err(MultiscaleMambaError::from)?;
    let id = MTMAMBA_MOE_ID;
    let cfg: MtMambaMoeConfig = serde_json::from_value(
        require_obj_field(inputs, "config", id)
            .map_err(MultiscaleMambaError::from)?
            .clone(),
    )
    .map_err(|_| cfg_err(id))?;
    let cfg_base: MtMambaBaseConfig = serde_json::from_value(
        require_obj_field(inputs, "paired_config", id)
            .map_err(MultiscaleMambaError::from)?
            .clone(),
    )
    .map_err(|_| cfg_err(id))?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id).map_err(MultiscaleMambaError::from)?;
    let x = parse_f32_tensor(
        require_obj_field(inputs, "x", id).map_err(MultiscaleMambaError::from)?,
        "x",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let const_x = parse_f32_tensor(
        require_obj_field(inputs, "const_x", id).map_err(MultiscaleMambaError::from)?,
        "const_x",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let rp = parse_f32_tensor(
        require_obj_field(inputs, "routing_probs", id).map_err(MultiscaleMambaError::from)?,
        "routing_probs",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;

    let m = MtMambaMoe::init(cfg, &spec, seed)?;
    let base_tpl = MtMambaBase::init(cfg_base.clone(), &spec, seed)?;
    let base_p = copy_matching(&base_tpl.named_parameters(), &m.named_parameters(), &[]);
    let m_base = MtMambaBase::from_state(cfg_base, &base_p)?;

    let xv = Var::from_tensor(&x).map_err(|e| ms_c_err(id, "xv", e))?;
    let (main_p, extra_p, moe_out) = m.forward(xv.as_tensor(), false, Some(&rp))?;
    let grads = main_p
        .sum_all()
        .and_then(|s| s.add(&extra_p.sum_all()?))
        .and_then(|l| l.backward())
        .map_err(|e| ms_c_err(id, "bwd", e))?;
    let bwd_ok = grads
        .get(xv.as_tensor())
        .map(|g| {
            tensor_all_finite(g, id, "ig")
                .and_then(|fin| tensor_l2_f64(g, id, "ig").map(|n| fin && n > 0.0))
        })
        .transpose()
        .map_err(MultiscaleMambaError::from)?
        .unwrap_or(false);
    let (base_m, base_e, _) = m_base.forward(&x)?;
    let main_eq =
        tensors_bit_equal(&main_p, &base_m, id, "main_eq").map_err(MultiscaleMambaError::from)?;
    let (perm_m, perm_e, _) = m.forward(&permute_pair(&x, id)?, false, Some(&rp))?;
    let (cst_m, cst_e, _) = m.forward(&const_x, false, Some(&rp))?;
    let cst_ok = tensor_all_finite(&cst_m, id, "cm").map_err(MultiscaleMambaError::from)?
        && tensor_all_finite(&cst_e, id, "ce").map_err(MultiscaleMambaError::from)?;

    Ok(json!({
        "pinned_mamba_ssm_rev": PINNED_MAMBA_SSM_REV,
        "compute_layer": "mamba_ssm_cpu_ref",
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "main_part": tensor_to_json(&main_p, id, "main_part").map_err(MultiscaleMambaError::from)?,
        "extra_out": tensor_to_json(&extra_p, id, "extra_out").map_err(MultiscaleMambaError::from)?,
        "moe_out": tensor_to_json(&moe_out.outputs, id, "moe_out").map_err(MultiscaleMambaError::from)?,
        "paired_base_main": tensor_to_json(&base_m, id, "paired_base_main").map_err(MultiscaleMambaError::from)?,
        "paired_base_extra": tensor_to_json(&base_e, id, "paired_base_extra").map_err(MultiscaleMambaError::from)?,
        "main_exact_equal_to_base": main_eq,
        "extra_diff_vs_base": max_abs_diff(&extra_p, &base_e, id, "extra_diff")?,
        "const_main_output": tensor_to_json(&cst_m, id, "const_main_output").map_err(MultiscaleMambaError::from)?,
        "const_extra_output": tensor_to_json(&cst_e, id, "const_extra_output").map_err(MultiscaleMambaError::from)?,
        "const_all_finite": cst_ok,
        "permuted_main_output": tensor_to_json(&perm_m, id, "permuted_main_output").map_err(MultiscaleMambaError::from)?,
        "permuted_extra_output": tensor_to_json(&perm_e, id, "permuted_extra_output").map_err(MultiscaleMambaError::from)?,
    }))
}

fn qc_err_kind(base: &Value, key: &str, val: Value) -> &'static str {
    let mut m = base.clone();
    if let Some(obj) = m.as_object_mut() {
        obj.insert(key.into(), val);
    }
    let res: Result<QcMtWaveSmeConfig, _> = serde_json::from_value(m);
    match res {
        Ok(c) => match c.validate() {
            Ok(()) => "accepted",
            Err(ref e) => err_name(e),
        },
        Err(_) => "ValueError",
    }
}

fn qc_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, MultiscaleMambaError> {
    ctx.check().map_err(MultiscaleMambaError::from)?;
    let id = QC_MTWAVE_SME_ID;
    let cfg_val = require_obj_field(inputs, "config", id).map_err(MultiscaleMambaError::from)?;
    let cfg_ssm: QcMtWaveSmeConfig =
        serde_json::from_value(cfg_val.clone()).map_err(|_| cfg_err(id))?;
    let cfg_torch: QcMtWaveSmeConfig = serde_json::from_value(
        require_obj_field(inputs, "torch_config", id)
            .map_err(MultiscaleMambaError::from)?
            .clone(),
    )
    .map_err(|_| cfg_err(id))?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id).map_err(MultiscaleMambaError::from)?;
    let x = parse_f32_tensor(
        require_obj_field(inputs, "x", id).map_err(MultiscaleMambaError::from)?,
        "x",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let x_lf = parse_f32_tensor(
        require_obj_field(inputs, "x_lf", id).map_err(MultiscaleMambaError::from)?,
        "x_lf",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let x_lf_alt = parse_f32_tensor(
        require_obj_field(inputs, "x_lf_alt", id).map_err(MultiscaleMambaError::from)?,
        "x_lf_alt",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let x_lf_3d = parse_f32_tensor(
        require_obj_field(inputs, "x_lf_3d", id).map_err(MultiscaleMambaError::from)?,
        "x_lf_3d",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let const_x = parse_f32_tensor(
        require_obj_field(inputs, "const_x", id).map_err(MultiscaleMambaError::from)?,
        "const_x",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;

    let m_ssm = QcMtWaveSme::init(cfg_ssm.clone(), &spec, seed)?;
    let m_torch = QcMtWaveSme::init(cfg_torch, &spec, seed)?;
    let mut c_nr = cfg_ssm.clone();
    c_nr.use_revin = false;
    let m_nr = QcMtWaveSme::init(c_nr, &spec, seed)?;
    let mut c_nd_leg = cfg_ssm.clone();
    c_nd_leg.use_dwt = false;
    c_nd_leg.use_graph_propagation = Some(false);
    let m_nd_leg = QcMtWaveSme::init(c_nd_leg, &spec, seed)?;
    let mut c_nd_def = cfg_ssm.clone();
    c_nd_def.use_dwt = false;
    c_nd_def.use_graph_propagation = None;
    let m_nd_def = QcMtWaveSme::init(c_nd_def, &spec, seed)?;
    let mut c_gnd = cfg_ssm.clone();
    c_gnd.use_dwt = false;
    c_gnd.use_graph_propagation = Some(true);
    let m_gnd = QcMtWaveSme::init(c_gnd, &spec, seed)?;
    let mut c_ns = cfg_ssm.clone();
    c_ns.use_srsme = false;
    let m_ns = QcMtWaveSme::init(c_ns, &spec, seed)?;
    let mut c_st = cfg_ssm.clone();
    c_st.graph_adjacency_mode = "static_identity".into();
    let m_st = QcMtWaveSme::init(c_st, &spec, seed)?;
    let mut c_rz = cfg_ssm.clone();
    c_rz.main_output_mode = "residual".into();
    c_rz.main_residual_scale = 1.0;
    c_rz.residual_head_init = "zero".into();
    let mut m_rz = QcMtWaveSme::init(c_rz, &spec, seed)?;
    m_rz.zero_init_residual()?;
    let mut c_rnz = cfg_ssm.clone();
    c_rnz.main_output_mode = "residual".into();
    c_rnz.main_residual_scale = 0.5;
    c_rnz.residual_head_init = "default".into();
    let rnz_tpl = QcMtWaveSme::init(c_rnz.clone(), &spec, seed)?;
    let rnz_p = copy_matching(&rnz_tpl.named_parameters(), &m_ssm.named_parameters(), &[]);
    let m_rnz = QcMtWaveSme::from_state(c_rnz, &rnz_p, Some(&rnz_tpl.f32_buffers()?))?;

    let xv = Var::from_tensor(&x).map_err(|e| ms_c_err(id, "xv", e))?;
    let lfv = Var::from_tensor(&x_lf).map_err(|e| ms_c_err(id, "lfv", e))?;
    let ssm_out = m_ssm.forward(xv.as_tensor(), lfv.as_tensor())?;
    let ssm_q = ssm_out.quality_pred.as_ref().ok_or_else(|| cfg_err(id))?;
    let grads = ssm_out
        .main_output
        .sum_all()
        .and_then(|s| s.add(&ssm_q.sum_all()?))
        .and_then(|l| l.backward())
        .map_err(|e| ms_c_err(id, "bwd", e))?;
    let bwd_ok = grads
        .get(xv.as_tensor())
        .zip(grads.get(lfv.as_tensor()))
        .map(|(gx, gl)| -> Result<bool, MultiscaleMambaError> {
            Ok(
                tensor_all_finite(gx, id, "gx").map_err(MultiscaleMambaError::from)?
                    && tensor_all_finite(gl, id, "gl").map_err(MultiscaleMambaError::from)?
                    && tensor_l2_f64(gx, id, "gx").map_err(MultiscaleMambaError::from)? > 0.0
                    && tensor_l2_f64(gl, id, "gl").map_err(MultiscaleMambaError::from)? > 0.0,
            )
        })
        .transpose()?
        .unwrap_or(false);

    let torch_out = m_torch.forward(&x, &x_lf)?;
    let torch_q = torch_out.quality_pred.as_ref().ok_or_else(|| cfg_err(id))?;
    let out3d = m_ssm.forward(&x, &x_lf_3d)?;
    let q3d = out3d.quality_pred.as_ref().ok_or_else(|| cfg_err(id))?;
    let lf_3d_diff = max_abs_diff(&out3d.main_output, &ssm_out.main_output, id, "lf3d_m")?
        .max(max_abs_diff(q3d, ssm_q, id, "lf3d_q")?);

    let gm = m_ssm.graph_modulator.as_ref().ok_or_else(|| cfg_err(id))?;
    let adj = gm.forward(&x_lf).map_err(|e| ms_c_err(id, "adj", e))?;
    let adj_alt = gm
        .forward(&x_lf_alt)
        .map_err(|e| ms_c_err(id, "adj_alt", e))?;
    let adj_row_sums = adj.sum(2).map_err(|e| ms_c_err(id, "row_sums", e))?;
    let lf_adj_diff = tensor_l2_f64(
        &adj_alt.sub(&adj).map_err(|e| ms_c_err(id, "adj_d", e))?,
        id,
        "lf_adj_diff",
    )
    .map_err(MultiscaleMambaError::from)?;

    let st1 = m_st.forward(&x, &x_lf)?;
    let st2 = m_st.forward(&x, &x_lf_alt)?;
    let static_inv = tensors_bit_equal(&st1.main_output, &st2.main_output, id, "st_inv")
        .map_err(MultiscaleMambaError::from)?;
    let nr_out = m_nr.forward(&x, &x_lf)?;
    let nr_q = nr_out.quality_pred.as_ref().ok_or_else(|| cfg_err(id))?;
    let nd_out = m_nd_leg.forward(&x, &x_lf)?;
    let gd_out = m_gnd.forward(&x, &x_lf)?;
    let ns_out = m_ns.forward(&x, &x_lf)?;
    let ns_q = ns_out.quality_pred.as_ref().ok_or_else(|| cfg_err(id))?;
    let rz_out = m_rz.forward(&x, &x_lf)?;
    let baseline = x
        .narrow(1, cfg_ssm.seq_len - 1, 1)
        .and_then(|t| t.repeat((1, cfg_ssm.out_len(), 1)))
        .map_err(|e| ms_c_err(id, "baseline", e))?;
    let res_zero_eq = tensors_bit_equal(&rz_out.main_output, &baseline, id, "res_zero")
        .map_err(MultiscaleMambaError::from)?;
    let rnz_out = m_rnz.forward(&x, &x_lf)?;
    let cst_out = m_ssm.forward(&const_x, &x_lf)?;
    let cst_q = cst_out.quality_pred.as_ref().ok_or_else(|| cfg_err(id))?;
    let perm_out = m_ssm.forward(&permute_pair(&x, id)?, &permute_pair(&x_lf, id)?)?;
    let cst_ok = tensor_all_finite(&cst_out.main_output, id, "cm")
        .map_err(MultiscaleMambaError::from)?
        && tensor_all_finite(cst_q, id, "cq").map_err(MultiscaleMambaError::from)?;

    let mut meaningless_cfg = cfg_val.clone();
    if let Some(o) = meaningless_cfg.as_object_mut() {
        o.insert("use_graph_propagation".into(), json!(false));
        o.insert("graph_adjacency_mode".into(), json!("static_identity"));
    }
    let meaningless_err = match serde_json::from_value::<QcMtWaveSmeConfig>(meaningless_cfg) {
        Ok(c) => match c.validate() {
            Ok(()) => "accepted",
            Err(ref e) => err_name(e),
        },
        Err(_) => "ValueError",
    };
    let mut pretrain_no_q = cfg_val.clone();
    if let Some(o) = pretrain_no_q.as_object_mut() {
        o.insert("world_model_stage".into(), json!("process_pretrain"));
        o.insert("quality_task_enabled".into(), json!(false));
    }
    let pretrain_no_q_err = match serde_json::from_value::<QcMtWaveSmeConfig>(pretrain_no_q) {
        Ok(c) => match c.validate() {
            Ok(()) => "accepted",
            Err(ref e) => err_name(e),
        },
        Err(_) => "ValueError",
    };

    Ok(json!({
        "pinned_mamba_ssm_rev": PINNED_MAMBA_SSM_REV,
        "compute_layer": "mamba_ssm_cpu_ref",
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "ssm_main_out": tensor_to_json(&ssm_out.main_output, id, "ssm_main_out").map_err(MultiscaleMambaError::from)?,
        "ssm_quality_out": tensor_to_json(ssm_q, id, "ssm_quality_out").map_err(MultiscaleMambaError::from)?,
        "torch_main_out": tensor_to_json(&torch_out.main_output, id, "torch_main_out").map_err(MultiscaleMambaError::from)?,
        "torch_quality_out": tensor_to_json(torch_q, id, "torch_quality_out").map_err(MultiscaleMambaError::from)?,
        "lf_3d_max_diff": lf_3d_diff,
        "adj_matrix": tensor_to_json(&adj, id, "adj_matrix").map_err(MultiscaleMambaError::from)?,
        "adj_row_sums": tensor_to_json(&adj_row_sums, id, "adj_row_sums").map_err(MultiscaleMambaError::from)?,
        "lf_adj_diff_norm": lf_adj_diff,
        "static_identity_lf_invariant": static_inv,
        "static_identity_has_modulator": m_st.graph_modulator.is_some(),
        "no_revin_main": tensor_to_json(&nr_out.main_output, id, "no_revin_main").map_err(MultiscaleMambaError::from)?,
        "no_revin_quality": tensor_to_json(nr_q, id, "no_revin_quality").map_err(MultiscaleMambaError::from)?,
        "no_dwt_legacy_main": tensor_to_json(&nd_out.main_output, id, "no_dwt_legacy_main").map_err(MultiscaleMambaError::from)?,
        "no_dwt_legacy_has_graph": m_nd_def.config.eff_use_graph() || m_nd_def.graph_modulator.is_some() || m_nd_def.subband_prop.is_some(),
        "graph_without_dwt_main": tensor_to_json(&gd_out.main_output, id, "graph_without_dwt_main").map_err(MultiscaleMambaError::from)?,
        "no_srsme_quality": tensor_to_json(ns_q, id, "no_srsme_quality").map_err(MultiscaleMambaError::from)?,
        "no_srsme_aux_empty": ns_out.srsme_aux.is_none(),
        "residual_zero_equals_baseline": res_zero_eq,
        "residual_nonzero_main": tensor_to_json(&rnz_out.main_output, id, "residual_nonzero_main").map_err(MultiscaleMambaError::from)?,
        "invalid_graph_mode_error": qc_err_kind(cfg_val, "graph_adjacency_mode", json!("unknown")),
        "meaningless_graph_mode_error": meaningless_err,
        "invalid_main_mode_error": qc_err_kind(cfg_val, "main_output_mode", json!("unknown")),
        "negative_residual_scale_error": qc_err_kind(cfg_val, "main_residual_scale", json!(-0.1)),
        "invalid_residual_init_error": qc_err_kind(cfg_val, "residual_head_init", json!("unknown")),
        "pretrain_no_quality_error": pretrain_no_q_err,
        "trainer_gate_mismatch_error": match validate_quality_gate(false, 0.3, id) {
            Ok(()) => "accepted",
            Err(ref e) => err_name(e),
        },
        "const_main_output": tensor_to_json(&cst_out.main_output, id, "const_main_output").map_err(MultiscaleMambaError::from)?,
        "const_quality_output": tensor_to_json(cst_q, id, "const_quality_output").map_err(MultiscaleMambaError::from)?,
        "const_all_finite": cst_ok,
        "permuted_main_output": tensor_to_json(&perm_out.main_output, id, "permuted_main_output").map_err(MultiscaleMambaError::from)?,
    }))
}

fn qc_routing_and_gating(inputs: &Value, ctx: &RunContext) -> Result<Value, MultiscaleMambaError> {
    ctx.check().map_err(MultiscaleMambaError::from)?;
    let id = QC_MTWAVE_SME_ID;
    let cfg: QcMtWaveSmeConfig = serde_json::from_value(
        require_obj_field(inputs, "config", id)
            .map_err(MultiscaleMambaError::from)?
            .clone(),
    )
    .map_err(|_| cfg_err(id))?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id).map_err(MultiscaleMambaError::from)?;
    let split_at = require_usize(inputs, "split_at", id).map_err(MultiscaleMambaError::from)?;
    let lr = require_f64(inputs, "lr", id).map_err(MultiscaleMambaError::from)?;
    let x = parse_f32_tensor(
        require_obj_field(inputs, "x", id).map_err(MultiscaleMambaError::from)?,
        "x",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let x_lf = parse_f32_tensor(
        require_obj_field(inputs, "x_lf", id).map_err(MultiscaleMambaError::from)?,
        "x_lf",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let feat = parse_f32_tensor(
        require_obj_field(inputs, "srsme_feat", id).map_err(MultiscaleMambaError::from)?,
        "srsme_feat",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let scan_x = parse_f32_tensor(
        require_obj_field(inputs, "scan_x", id).map_err(MultiscaleMambaError::from)?,
        "scan_x",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let ym = parse_f32_tensor(
        require_obj_field(inputs, "y_main", id).map_err(MultiscaleMambaError::from)?,
        "y_main",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let yq = parse_f32_tensor(
        require_obj_field(inputs, "y_quality", id).map_err(MultiscaleMambaError::from)?,
        "y_quality",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let q_mask = parse_f32_tensor(
        require_obj_field(inputs, "quality_mask", id).map_err(MultiscaleMambaError::from)?,
        "quality_mask",
        id,
    )
    .map_err(MultiscaleMambaError::from)?;

    let m_ssm = QcMtWaveSme::init(cfg.clone(), &spec, seed)?;
    let srsme = m_ssm.srsme.as_ref().ok_or_else(|| cfg_err(id))?;
    let mut out = check_module_scan_chunk(&srsme.experts[0].core, &scan_x, split_at, id)
        .map_err(MultiscaleMambaError::from)?;

    let (q_sparse, aux_s) = srsme.forward(&feat).map_err(|e| ms_c_err(id, "srsme", e))?;
    let (batch, horizon, nodes) = feat.dims3().map_err(|e| ms_c_err(id, "feat", e))?;
    let mut exp_outs = Vec::with_capacity(srsme.n_experts);
    for exp in &srsme.experts {
        exp_outs.push(exp.forward(&feat).map_err(|e| ms_c_err(id, "exp", e))?);
    }
    let exp_refs: Vec<&Tensor> = exp_outs.iter().collect();
    let stacked = Tensor::stack(&exp_refs, 1).map_err(|e| ms_c_err(id, "stack", e))?;
    let rw_exp = aux_s
        .routing_weights
        .unsqueeze(2)
        .and_then(|t| t.unsqueeze(3))
        .map_err(|e| ms_c_err(id, "rw_exp", e))?;
    let h_dense = stacked
        .broadcast_mul(&rw_exp)
        .and_then(|t| t.sum(1))
        .map_err(|e| ms_c_err(id, "h_dense", e))?;
    let q_dense = linear_nd_f32(
        &h_dense
            .reshape((batch * horizon, nodes))
            .map_err(|e| ms_c_err(id, "hr", e))?,
        &srsme.quality_head_w,
        Some(&srsme.quality_head_b),
    )
    .and_then(|t| t.reshape((batch, horizon, srsme.out_dim)))
    .map_err(|e| ms_c_err(id, "q_dense", e))?;
    let sparse_dense_diff = max_abs_diff(&q_sparse, &q_dense, id, "sparse_vs_dense")?;

    let srsme_params: NamedTensors = m_ssm
        .named_parameters()
        .into_iter()
        .filter(|(k, _)| k.starts_with("srsme."))
        .collect();
    let opt_bal = AdamOptimizer::new(&srsme_params, lr, id).map_err(MultiscaleMambaError::from)?;
    let srsme_bal = srsme_from_params(srsme, &opt_bal.params_map(), id)?;
    let (_, aux_bal) = srsme_bal
        .forward(&feat)
        .map_err(|e| ms_c_err(id, "bal", e))?;
    let bal_grads = aux_bal
        .moe_balance_loss
        .backward()
        .map_err(|e| ms_c_err(id, "bal_bwd", e))?;
    let bal_grad_map = opt_bal
        .grad_l2_map(&bal_grads, id)
        .map_err(MultiscaleMambaError::from)?;
    let bal_gate_grad_l2 = require_grad_f64(&bal_grad_map, "srsme.gate.weight", id)?;

    let mut srsme_unr = srsme.clone();
    srsme_unr.gate_w = Tensor::zeros(srsme.gate_w.dims(), DType::F32, &Device::Cpu)
        .map_err(|e| ms_c_err(id, "ugw", e))?;
    let mut unr_bias = vec![0.0_f32; srsme.n_experts];
    if let Some(first) = unr_bias.first_mut() {
        *first = 10.0;
    }
    srsme_unr.gate_b = Tensor::from_vec(unr_bias, srsme.n_experts, &Device::Cpu)
        .map_err(|e| ms_c_err(id, "ugb", e))?;
    srsme_unr.top_k = 1;
    let feat3 = feat.narrow(0, 0, 3).map_err(|e| ms_c_err(id, "feat3", e))?;
    let (_, aux_unr) = srsme_unr
        .forward(&feat3)
        .map_err(|e| ms_c_err(id, "unr", e))?;

    let mut c_dis = cfg.clone();
    c_dis.quality_task_enabled = false;
    let m_dis = QcMtWaveSme::init(c_dis.clone(), &spec, seed)?;
    let dis_bufs = m_dis.f32_buffers()?;
    let mut opt_dis = AdamOptimizer::new(&m_dis.named_parameters(), lr, id)
        .map_err(MultiscaleMambaError::from)?;
    let m_dis_w = QcMtWaveSme::from_state(c_dis, &opt_dis.params_map(), Some(&dis_bufs))?;
    let dis_out = m_dis_w.forward(&x, &x_lf)?;
    let dis_loss = mse_loss(&dis_out.main_output, &ym, id).map_err(MultiscaleMambaError::from)?;
    let dis_loss_val = dis_loss
        .to_scalar::<f32>()
        .map_err(|e| ms_c_err(id, "dl", e))? as f64;
    let dis_grads = dis_loss.backward().map_err(|e| ms_c_err(id, "dbwd", e))?;
    opt_dis
        .step(&dis_grads, id)
        .map_err(MultiscaleMambaError::from)?;
    let dis_updated_l2 = opt_dis
        .param_l2_map(id)
        .map_err(MultiscaleMambaError::from)?;

    let bufs = m_ssm.f32_buffers()?;
    let yq_pert = q_mask
        .affine(-1.0, 1.0)
        .and_then(|inv| inv.affine(100.0, 0.0))
        .and_then(|off| yq.add(&off))
        .map_err(|e| ms_c_err(id, "yq_pert", e))?;
    let masked_step = |yq_in: &Tensor| -> Result<
        (f64, f64, f64, f64, Map<String, Value>),
        MultiscaleMambaError,
    > {
        let opt_m = AdamOptimizer::new(&m_ssm.named_parameters(), lr, id)
            .map_err(MultiscaleMambaError::from)?;
        let mm = QcMtWaveSme::from_state(cfg.clone(), &opt_m.params_map(), Some(&bufs))?;
        let mo = mm.forward(&x, &x_lf)?;
        let qp = mo.quality_pred.as_ref().ok_or_else(|| cfg_err(id))?;
        let bl = mo
            .srsme_aux
            .as_ref()
            .ok_or_else(|| cfg_err(id))?
            .moe_balance_loss
            .clone();
        let lm = mse_loss(&mo.main_output, &ym, id).map_err(MultiscaleMambaError::from)?;
        let lq = masked_mse(qp, yq_in, &q_mask, id)?;
        let tot = lm
            .add(&lq.affine(0.3, 0.0).map_err(|e| ms_c_err(id, "lqs", e))?)
            .and_then(|s| s.add(&bl.affine(0.01, 0.0)?))
            .map_err(|e| ms_c_err(id, "tot", e))?;
        let gs = tot.backward().map_err(|e| ms_c_err(id, "mbwd", e))?;
        Ok((
            lm.to_scalar::<f32>().map_err(|e| ms_c_err(id, "lm", e))? as f64,
            lq.to_scalar::<f32>().map_err(|e| ms_c_err(id, "lq", e))? as f64,
            bl.to_scalar::<f32>().map_err(|e| ms_c_err(id, "bl", e))? as f64,
            tot.to_scalar::<f32>().map_err(|e| ms_c_err(id, "tot", e))? as f64,
            opt_m
                .grad_l2_map(&gs, id)
                .map_err(MultiscaleMambaError::from)?,
        ))
    };
    let (lm1, lq1, bl1, tot1, g1) = masked_step(&yq)?;
    let (_, lq2, _, tot2, g2) = masked_step(&yq_pert)?;
    let masked_inv = (lq1 - lq2).abs() == 0.0
        && (tot1 - tot2).abs() == 0.0
        && g1.iter().all(|(k, v)| g2.get(k) == Some(v));

    let z_mask = q_mask.zeros_like().map_err(|e| ms_c_err(id, "zm", e))?;
    let mut opt_z = AdamOptimizer::new(&m_ssm.named_parameters(), lr, id)
        .map_err(MultiscaleMambaError::from)?;
    let before_z = opt_z.snapshot_map(id).map_err(MultiscaleMambaError::from)?;
    let mm_z = QcMtWaveSme::from_state(cfg.clone(), &opt_z.params_map(), Some(&bufs))?;
    let zm_o = mm_z.forward(&x, &x_lf)?;
    let zq_p = zm_o.quality_pred.as_ref().ok_or_else(|| cfg_err(id))?;
    let z_lq = masked_mse(zq_p, &yq, &z_mask, id)?;
    let z_tot = mse_loss(&zm_o.main_output, &ym, id)
        .map_err(MultiscaleMambaError::from)?
        .add(&z_lq.affine(0.3, 0.0).map_err(|e| ms_c_err(id, "zls", e))?)
        .map_err(|e| ms_c_err(id, "ztot", e))?;
    let z_gs = z_tot.backward().map_err(|e| ms_c_err(id, "zbwd", e))?;
    opt_z.step(&z_gs, id).map_err(MultiscaleMambaError::from)?;
    let zero_unchanged = map_equal_bits(
        &before_z,
        &opt_z.snapshot_map(id).map_err(MultiscaleMambaError::from)?,
        "srsme.",
        id,
    )?;

    let mut c_pre = cfg.clone();
    c_pre.world_model_stage = "process_pretrain".into();
    let mm_pre_init = QcMtWaveSme::init(c_pre.clone(), &spec, seed)?;
    let pre_bufs = mm_pre_init.f32_buffers()?;
    let pre_all = mm_pre_init.named_parameters();
    let pre_train: NamedTensors = pre_all
        .iter()
        .filter(|(k, _)| !k.starts_with("srsme."))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let mut opt_pre = AdamOptimizer::new(&pre_train, lr, id).map_err(MultiscaleMambaError::from)?;
    let mut pre_merged = pre_all.clone();
    for (k, v) in opt_pre.params_map() {
        pre_merged.insert(k, v);
    }
    let mm_pre = QcMtWaveSme::from_state(c_pre, &pre_merged, Some(&pre_bufs))?;
    let pre_o = mm_pre.forward(&x, &x_lf)?;
    let pq_p = pre_o.quality_pred.as_ref().ok_or_else(|| cfg_err(id))?;
    let pre_loss = pre_o
        .main_output
        .sqr()
        .and_then(|s| s.mean_all())
        .map_err(|e| ms_c_err(id, "ploss", e))?;
    let pre_gs = pre_loss.backward().map_err(|e| ms_c_err(id, "pbwd", e))?;
    let pq_gs = pq_p
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| ms_c_err(id, "pq_bwd", e))?;
    let pre_det = !pq_p.is_variable()
        && opt_pre
            .params_map()
            .values()
            .all(|t| pq_gs.get(t).is_none());
    opt_pre
        .step(&pre_gs, id)
        .map_err(MultiscaleMambaError::from)?;
    let pre_after = opt_pre
        .snapshot_map(id)
        .map_err(MultiscaleMambaError::from)?;
    let mut pre_after_full = pre_all.clone();
    for (k, v) in pre_after {
        pre_after_full.insert(k, v);
    }
    let pre_unchanged = map_equal_bits(&pre_all, &pre_after_full, "srsme.", id)?;

    let mut top_idx_json = Vec::with_capacity(aux_s.top_idx.len());
    for row in &aux_s.top_idx {
        top_idx_json.push(row.iter().map(|&v| json!(v)).collect::<Vec<_>>());
    }
    out.insert(
        "gate_probs".into(),
        tensor_to_json(&aux_s.gate_probs, id, "gate_probs").map_err(MultiscaleMambaError::from)?,
    );
    out.insert("top_idx".into(), json!(top_idx_json));
    out.insert(
        "routing_weights".into(),
        tensor_to_json(&aux_s.routing_weights, id, "routing_weights")
            .map_err(MultiscaleMambaError::from)?,
    );
    out.insert("sparse_vs_dense_max_diff".into(), json!(sparse_dense_diff));
    out.insert("unrouted_expert_calls".into(), json!(aux_unr.expert_calls));
    out.insert(
        "moe_balance_loss".into(),
        json!(
            aux_s
                .moe_balance_loss
                .to_scalar::<f32>()
                .map_err(|e| ms_c_err(id, "mbl", e))? as f64
        ),
    );
    out.insert(
        "router_entropy".into(),
        json!(
            aux_s
                .router_entropy
                .to_scalar::<f32>()
                .map_err(|e| ms_c_err(id, "re", e))? as f64
        ),
    );
    out.insert(
        "expert_load".into(),
        tensor_to_json(&aux_s.expert_load, id, "expert_load")
            .map_err(MultiscaleMambaError::from)?,
    );
    out.insert(
        "expert_importance".into(),
        tensor_to_json(&aux_s.expert_importance, id, "expert_importance")
            .map_err(MultiscaleMambaError::from)?,
    );
    out.insert("balance_gate_grad_l2".into(), json!(bal_gate_grad_l2));
    out.insert(
        "disabled_has_quality_modules".into(),
        json!(m_dis.srsme.is_some() || m_dis.quality_head.is_some()),
    );
    out.insert(
        "disabled_quality_is_none".into(),
        json!(dis_out.quality_pred.is_none()),
    );
    out.insert(
        "disabled_aux_empty".into(),
        json!(dis_out.srsme_aux.is_none()),
    );
    out.insert(
        "disabled_main_out".into(),
        tensor_to_json(&dis_out.main_output, id, "disabled_main_out")
            .map_err(MultiscaleMambaError::from)?,
    );
    out.insert("disabled_step_loss".into(), json!(dis_loss_val));
    out.insert("disabled_quality_loss_zero".into(), json!(true));
    out.insert(
        "disabled_step_updated_l2".into(),
        Value::Object(dis_updated_l2),
    );
    out.insert("masked_main_loss".into(), json!(lm1));
    out.insert("masked_quality_loss".into(), json!(lq1));
    out.insert("masked_balance_loss".into(), json!(bl1));
    out.insert("masked_total_loss".into(), json!(tot1));
    out.insert(
        "masked_main_grad_l2".into(),
        json!(require_grad_f64(&g1, "time_proj.weight", id)?),
    );
    out.insert(
        "masked_quality_grad_l2".into(),
        json!(require_grad_f64(&g1, "srsme.quality_head.weight", id)?),
    );
    out.insert("masked_out_target_invariant".into(), json!(masked_inv));
    out.insert(
        "zero_mask_quality_loss_zero".into(),
        json!(
            z_lq.to_scalar::<f32>()
                .map_err(|e| ms_c_err(id, "zlq", e))?
                == 0.0
        ),
    );
    out.insert("zero_mask_srsme_unchanged".into(), json!(zero_unchanged));
    out.insert("pretrain_quality_detached".into(), json!(pre_det));
    out.insert(
        "pretrain_aux_empty".into(),
        json!(pre_o.srsme_aux.is_none()),
    );
    out.insert("pretrain_srsme_unchanged".into(), json!(pre_unchanged));
    Ok(Value::Object(out))
}

fn scan_branch(inputs: &Value, id: &str, ctx: &RunContext) -> Result<Value, MultiscaleMambaError> {
    ctx.check().map_err(MultiscaleMambaError::from)?;
    let cfg_val = require_obj_field(inputs, "config", id).map_err(MultiscaleMambaError::from)?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id).map_err(MultiscaleMambaError::from)?;
    let split_at = require_usize(inputs, "split_at", id).map_err(MultiscaleMambaError::from)?;

    let out = match id {
        WAVEMAMBA_ID => {
            let cfg: WaveMambaConfig =
                serde_json::from_value(cfg_val.clone()).map_err(|_| cfg_err(id))?;
            let x = parse_f32_tensor(
                require_obj_field(inputs, "x", id).map_err(MultiscaleMambaError::from)?,
                "x",
                id,
            )
            .map_err(MultiscaleMambaError::from)?;
            let m = WaveMamba::init(cfg, &spec, seed)?;
            check_module_scan_chunk(&m.mamba_block.mamba, &x, split_at, id)
                .map_err(MultiscaleMambaError::from)?
        }
        MTWAVEMAMBA_ID => {
            let cfg: MTWaveMambaConfig =
                serde_json::from_value(cfg_val.clone()).map_err(|_| cfg_err(id))?;
            let x = parse_f32_tensor(
                require_obj_field(inputs, "x", id).map_err(MultiscaleMambaError::from)?,
                "x",
                id,
            )
            .map_err(MultiscaleMambaError::from)?;
            let m = MTWaveMamba::init(cfg, &spec, seed)?;
            check_module_scan_chunk(&m.mamba_block.mamba, &x, split_at, id)
                .map_err(MultiscaleMambaError::from)?
        }
        MTWAVEMAMBA_MOE_ID => {
            let cfg: MTWaveMambaMoeConfig =
                serde_json::from_value(cfg_val.clone()).map_err(|_| cfg_err(id))?;
            let x = parse_f32_tensor(
                require_obj_field(inputs, "x", id).map_err(MultiscaleMambaError::from)?,
                "x",
                id,
            )
            .map_err(MultiscaleMambaError::from)?;
            let scan_x = parse_f32_tensor(
                require_obj_field(inputs, "scan_x", id).map_err(MultiscaleMambaError::from)?,
                "scan_x",
                id,
            )
            .map_err(MultiscaleMambaError::from)?;
            let rp = parse_f32_tensor(
                require_obj_field(inputs, "routing_probs", id)
                    .map_err(MultiscaleMambaError::from)?,
                "routing_probs",
                id,
            )
            .map_err(MultiscaleMambaError::from)?;
            let ov_len = require_usize(inputs, "overflow_seq_len", id)
                .map_err(MultiscaleMambaError::from)?;
            let m = MTWaveMambaMoe::init(cfg.clone(), &spec, seed)?;
            let mut map = check_module_scan_chunk(&m.mamba_block.mamba, &scan_x, split_at, id)
                .map_err(MultiscaleMambaError::from)?;
            let (_, _, _, moe_feat, _) = m.forward(&x, false, Some(&rp))?;
            let moe_map =
                check_st_moe_block(&m.moe_block, &moe_feat, &rp, cfg.num_experts, ov_len, id)?;
            map.extend(moe_map);
            map
        }
        MTMAMBA_BASE_ID => {
            let cfg: MtMambaBaseConfig =
                serde_json::from_value(cfg_val.clone()).map_err(|_| cfg_err(id))?;
            let x = parse_f32_tensor(
                require_obj_field(inputs, "x", id).map_err(MultiscaleMambaError::from)?,
                "x",
                id,
            )
            .map_err(MultiscaleMambaError::from)?;
            let m = MtMambaBase::init(cfg, &spec, seed)?;
            check_module_scan_chunk(&m.mamba_block.mamba, &x, split_at, id)
                .map_err(MultiscaleMambaError::from)?
        }
        MTMAMBA_REVIN_ID => {
            let cfg: MtMambaRevinConfig =
                serde_json::from_value(cfg_val.clone()).map_err(|_| cfg_err(id))?;
            let x = parse_f32_tensor(
                require_obj_field(inputs, "x", id).map_err(MultiscaleMambaError::from)?,
                "x",
                id,
            )
            .map_err(MultiscaleMambaError::from)?;
            let m = MtMambaRevin::init(cfg, &spec, seed)?;
            check_module_scan_chunk(&m.mamba_block.mamba, &x, split_at, id)
                .map_err(MultiscaleMambaError::from)?
        }
        MTMAMBA_DWT_ID => {
            let cfg: MtMambaDwtConfig =
                serde_json::from_value(cfg_val.clone()).map_err(|_| cfg_err(id))?;
            let x = parse_f32_tensor(
                require_obj_field(inputs, "x", id).map_err(MultiscaleMambaError::from)?,
                "x",
                id,
            )
            .map_err(MultiscaleMambaError::from)?;
            let m = MtMambaDwt::init(cfg, &spec, seed)?;
            check_module_scan_chunk(&m.mamba_block.mamba, &x, split_at, id)
                .map_err(MultiscaleMambaError::from)?
        }
        MTMAMBA_MOE_ID => {
            let cfg: MtMambaMoeConfig =
                serde_json::from_value(cfg_val.clone()).map_err(|_| cfg_err(id))?;
            let x = parse_f32_tensor(
                require_obj_field(inputs, "x", id).map_err(MultiscaleMambaError::from)?,
                "x",
                id,
            )
            .map_err(MultiscaleMambaError::from)?;
            let scan_x = parse_f32_tensor(
                require_obj_field(inputs, "scan_x", id).map_err(MultiscaleMambaError::from)?,
                "scan_x",
                id,
            )
            .map_err(MultiscaleMambaError::from)?;
            let rp = parse_f32_tensor(
                require_obj_field(inputs, "routing_probs", id)
                    .map_err(MultiscaleMambaError::from)?,
                "routing_probs",
                id,
            )
            .map_err(MultiscaleMambaError::from)?;
            let ov_len = require_usize(inputs, "overflow_seq_len", id)
                .map_err(MultiscaleMambaError::from)?;
            let m = MtMambaMoe::init(cfg.clone(), &spec, seed)?;
            let mut map = check_module_scan_chunk(&m.mamba_block.mamba, &scan_x, split_at, id)
                .map_err(MultiscaleMambaError::from)?;
            let (main_part, _, _) = m.forward(&x, false, Some(&rp))?;
            let moe_map =
                check_st_moe_block(&m.moe_block, &main_part, &rp, cfg.num_experts, ov_len, id)?;
            map.extend(moe_map);
            map
        }
        _ => return Err(cfg_err(id)),
    };
    Ok(Value::Object(out))
}

pub fn resolve_model_name(name: &str) -> Result<&'static str, MultiscaleMambaError> {
    match name {
        WAVEMAMBA_ID | "WaveMamba" => Ok(WAVEMAMBA_ID),
        MTWAVEMAMBA_ID | "MTWaveMamba" => Ok(MTWAVEMAMBA_ID),
        MTWAVEMAMBA_MOE_ID | "MTWaveMambaMOE" => Ok(MTWAVEMAMBA_MOE_ID),
        MTMAMBA_BASE_ID | "MTMambaBase" => Ok(MTMAMBA_BASE_ID),
        MTMAMBA_REVIN_ID | "MTMambaRevIN" => Ok(MTMAMBA_REVIN_ID),
        MTMAMBA_DWT_ID | "MTMambaDWT" => Ok(MTMAMBA_DWT_ID),
        MTMAMBA_MOE_ID | "MTMambaMoE" => Ok(MTMAMBA_MOE_ID),
        QC_MTWAVE_SME_ID | "QCMTWaveSME" => Ok(QC_MTWAVE_SME_ID),
        _ => Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidConfig,
            "id",
            "multiscale_mamba_reference",
            "未知多尺度 Mamba 模型 ID",
        )),
    }
}

pub fn run_reference_json(request: &str, ctx: &RunContext) -> Result<Value, Error> {
    ctx.check()?;
    let _req_permit = ctx.reserve(request.len().saturating_mul(2))?;
    let parsed: Value = serde_json::from_str(request).map_err(|_| {
        Error::new(
            "invalid_inputs",
            "request",
            "multiscale_mamba_reference",
            "请求 JSON 无效",
        )
    })?;
    let id_raw = require_str(&parsed, "id", "multiscale_mamba_reference")
        .map_err(MultiscaleMambaError::from)
        .map_err(Error::from)?;
    let id = resolve_model_name(id_raw).map_err(Error::from)?;
    let branch = require_str(&parsed, "branch", id)
        .map_err(MultiscaleMambaError::from)
        .map_err(Error::from)?;
    let inputs = require_obj_field(&parsed, "inputs", id)
        .map_err(MultiscaleMambaError::from)
        .map_err(Error::from)?;

    let res = match (id, branch) {
        (WAVEMAMBA_ID, "contract") => wavemamba_contract(inputs, ctx),
        (MTWAVEMAMBA_ID, "contract") => mtwavemamba_contract(inputs, ctx),
        (MTWAVEMAMBA_MOE_ID, "contract") => mtwavemamba_moe_contract(inputs, ctx),
        (MTMAMBA_BASE_ID, "contract") => mtmamba_base_contract(inputs, ctx),
        (MTMAMBA_REVIN_ID, "contract") => mtmamba_revin_contract(inputs, ctx),
        (MTMAMBA_DWT_ID, "contract") => mtmamba_dwt_contract(inputs, ctx),
        (MTMAMBA_MOE_ID, "contract") => mtmamba_moe_contract(inputs, ctx),
        (QC_MTWAVE_SME_ID, "contract") => qc_contract(inputs, ctx),
        (QC_MTWAVE_SME_ID, "routing_and_gating") => qc_routing_and_gating(inputs, ctx),
        (
            WAVEMAMBA_ID | MTWAVEMAMBA_ID | MTMAMBA_BASE_ID | MTMAMBA_REVIN_ID | MTMAMBA_DWT_ID,
            "scan_and_chunk",
        )
        | (MTWAVEMAMBA_MOE_ID | MTMAMBA_MOE_ID, "scan_and_moe") => scan_branch(inputs, id, ctx),
        (QC_MTWAVE_SME_ID, "train_401" | "train_402" | "train_403") => run_qc_train(inputs, ctx),
        (_, "train_401" | "train_402" | "train_403") => run_dual_train(id, inputs, ctx),
        _ => Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidInput,
            "branch",
            id,
            "不支持的参考分支",
        )),
    };
    res.map_err(Error::from)
}
