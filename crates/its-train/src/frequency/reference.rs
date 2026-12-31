//! `#23` 离线参考 JSON 分派（6 规范 ID × 5 分支 = 30 分支真实计算，零硬编码输出）。

use candle_core::{DType, Device, Tensor, Var};
use its_core::{Error, RunContext};
use its_models::frequency::wavemoe::build_moe_block_from_state;
use its_models::frequency::wavemoe::init_moe_block_params;
use its_models::frequency::{
    FREQMOE_ID, FreqMoE, FreqMoEConfig, FrequencyError, FrequencyErrorKind, MTWAVEMOE_ID,
    NamedTensors, WAVEFORM_ID, WAVEFORM_SHARED_ID, WAVEMOE_ID, WPMIXER_ID, WPMixer, WPMixerConfig,
    WaveForM, WaveForMConfig, WaveMoe, WaveMoeConfig, WaveMoeOutput, resolve_model_name,
};
use serde_json::{Value, json};

use super::{parse_init_spec, run_train_branch};

fn c_err(origin: &str, field: &str, e: candle_core::Error) -> FrequencyError {
    FrequencyError::new(FrequencyErrorKind::Tensor, field, origin, e.to_string())
}

fn req<'a>(obj: &'a Value, key: &str, origin: &str) -> Result<&'a Value, FrequencyError> {
    obj.get(key).ok_or_else(|| {
        FrequencyError::new(
            FrequencyErrorKind::InvalidInput,
            key,
            origin,
            format!("缺少字段 {key}"),
        )
    })
}

fn req_u64(obj: &Value, key: &str, origin: &str) -> Result<u64, FrequencyError> {
    req(obj, key, origin)?.as_u64().ok_or_else(|| {
        FrequencyError::new(
            FrequencyErrorKind::InvalidInput,
            key,
            origin,
            format!("{key} 期望非负整数"),
        )
    })
}

fn req_usize(obj: &Value, key: &str, origin: &str) -> Result<usize, FrequencyError> {
    usize::try_from(req_u64(obj, key, origin)?).map_err(|_| {
        FrequencyError::new(
            FrequencyErrorKind::InvalidInput,
            key,
            origin,
            format!("{key} 超出 usize 范围"),
        )
    })
}

fn parse_tensor(v: &Value, field: &str, origin: &str) -> Result<Tensor, FrequencyError> {
    fn walk(
        v: &Value,
        shape: &mut Vec<usize>,
        data: &mut Vec<f32>,
        depth: usize,
    ) -> Result<(), String> {
        match v {
            Value::Array(arr) => {
                if shape.len() == depth {
                    shape.push(arr.len());
                } else if shape[depth] != arr.len() {
                    return Err("锯齿数组".into());
                }
                for item in arr {
                    walk(item, shape, data, depth + 1)?;
                }
                Ok(())
            }
            Value::Number(n) => {
                let x = n.as_f64().ok_or_else(|| "非有限数字".to_owned())?;
                if !x.is_finite() {
                    return Err("非有限数字".into());
                }
                data.push(x as f32);
                Ok(())
            }
            _ => Err("张量元素类型非法".into()),
        }
    }
    let mut shape = Vec::new();
    let mut data = Vec::new();
    walk(v, &mut shape, &mut data, 0)
        .map_err(|r| FrequencyError::new(FrequencyErrorKind::InvalidInput, field, origin, r))?;
    Tensor::from_vec(data, shape.as_slice(), &Device::Cpu).map_err(|e| c_err(origin, field, e))
}

fn parse_usize_list(v: &Value, field: &str, origin: &str) -> Result<Vec<usize>, FrequencyError> {
    v.as_array()
        .ok_or_else(|| {
            FrequencyError::new(FrequencyErrorKind::InvalidInput, field, origin, "期望数组")
        })?
        .iter()
        .map(|item| {
            item.as_u64().map(|u| u as usize).ok_or_else(|| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidInput,
                    field,
                    origin,
                    "期望非负整数",
                )
            })
        })
        .collect()
}

fn to_json(t: &Tensor, origin: &str, field: &str) -> Result<Value, FrequencyError> {
    let shape = t.dims().to_vec();
    let data = t
        .detach()
        .contiguous()
        .and_then(|c| c.flatten_all())
        .and_then(|c| c.to_vec1::<f32>())
        .map_err(|e| c_err(origin, field, e))?;
    fn nest(data: &[f32], shape: &[usize]) -> Value {
        if shape.is_empty() {
            return json!(data[0] as f64);
        }
        if shape.len() == 1 {
            return Value::Array(data.iter().map(|&x| json!(x as f64)).collect());
        }
        let stride: usize = shape[1..].iter().product();
        Value::Array(
            (0..shape[0])
                .map(|i| nest(&data[i * stride..(i + 1) * stride], &shape[1..]))
                .collect(),
        )
    }
    Ok(nest(&data, &shape))
}

fn max_abs_diff(a: &Tensor, b: &Tensor, origin: &str) -> Result<f64, FrequencyError> {
    let vals = a
        .detach()
        .sub(&b.detach())
        .and_then(|d| d.abs())
        .and_then(|d| d.flatten_all())
        .and_then(|d| d.to_vec1::<f32>())
        .map_err(|e| c_err(origin, "diff", e))?;
    Ok(vals.into_iter().fold(0.0_f64, |acc, v| acc.max(v as f64)))
}

fn grad_reachable(ig: &Tensor, origin: &str) -> Result<bool, FrequencyError> {
    let vals = ig
        .detach()
        .contiguous()
        .and_then(|c| c.flatten_all())
        .and_then(|c| c.to_vec1::<f32>())
        .map_err(|e| c_err(origin, "grad", e))?;
    let mut max_v = 0.0_f64;
    for v in vals {
        if !v.is_finite() {
            return Ok(false);
        }
        max_v = max_v.max((v as f64).abs());
    }
    Ok(max_v > 0.0)
}

fn mse_scalar(a: &Tensor, b: &Tensor, origin: &str) -> Result<f64, FrequencyError> {
    a.sub(b)
        .and_then(|d| d.sqr())
        .and_then(|s| s.mean_all())
        .and_then(|m| m.to_scalar::<f32>())
        .map(|v| v as f64)
        .map_err(|e| c_err(origin, "mse", e))
}

fn run_freqmoe(branch: &str, inputs: &Value, ctx: &RunContext) -> Result<Value, FrequencyError> {
    let id = FREQMOE_ID;
    match branch {
        "contract" => {
            let cfg: FreqMoEConfig = serde_json::from_value(req(inputs, "config", id)?.clone())
                .map_err(|e| {
                    FrequencyError::new(
                        FrequencyErrorKind::InvalidConfig,
                        "config",
                        id,
                        e.to_string(),
                    )
                })?;
            let odd_cfg: FreqMoEConfig = serde_json::from_value(
                req(inputs, "odd_sum_config", id)?.clone(),
            )
            .map_err(|e| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidConfig,
                    "odd_sum_config",
                    id,
                    e.to_string(),
                )
            })?;
            let seed = req(inputs, "init_seed", id)?.as_u64().ok_or_else(|| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidInput,
                    "init_seed",
                    id,
                    "期望整数",
                )
            })?;
            let spec = parse_init_spec(inputs, id)?;
            let m = FreqMoE::from_init_spec(cfg, seed, &spec)?;
            let sha = its_models::frequency::compute_weights_sha256(
                &m.named_parameters(),
                &m.complex_bases(),
                id,
            )?;
            let x_raw = parse_tensor(req(inputs, "x_enc", id)?, "x_enc", id)?;
            let x_var = Var::from_tensor(&x_raw).map_err(|e| c_err(id, "x_var", e))?;
            let (y, bnd, wgt, indices) = m.forward(x_var.as_tensor())?;
            let grads = y
                .sum_all()
                .and_then(|s| s.backward())
                .map_err(|e| c_err(id, "backward", e))?;
            let ig = grads.get(x_var.as_tensor()).ok_or_else(|| {
                FrequencyError::new(
                    FrequencyErrorKind::Tensor,
                    "input_gradient",
                    id,
                    "缺少输入梯度",
                )
            })?;
            let (imp_y, _, _, _) = m.forward(&parse_tensor(
                req(inputs, "x_impulse", id)?,
                "x_impulse",
                id,
            )?)?;
            let (cst_y, _, _, _) =
                m.forward(&parse_tensor(req(inputs, "x_const", id)?, "x_const", id)?)?;
            let m_odd = FreqMoE::from_init_spec(odd_cfg, seed, &spec)?;
            let odd_err = match m_odd.forward(&x_raw) {
                Ok(_) => "accepted",
                Err(e) => e.python_error_name(),
            };
            Ok(json!({
                "initial_weights_sha256": sha,
                "output": to_json(&y, id, "output")?,
                "bound": to_json(&bnd, id, "bound")?,
                "weight": to_json(&wgt, id, "weight")?,
                "band_indices": indices,
                "impulse_output": to_json(&imp_y, id, "impulse_output")?,
                "const_output": to_json(&cst_y, id, "const_output")?,
                "odd_sum_error": odd_err,
                "input_gradient": to_json(ig, id, "input_gradient")?,
                "backward_reachable": grad_reachable(ig, id)?,
            }))
        }
        "reconstruct_and_bands" => {
            let cfg: FreqMoEConfig = serde_json::from_value(req(inputs, "config", id)?.clone())
                .map_err(|e| {
                    FrequencyError::new(
                        FrequencyErrorKind::InvalidConfig,
                        "config",
                        id,
                        e.to_string(),
                    )
                })?;
            let seed = req(inputs, "init_seed", id)?.as_u64().ok_or_else(|| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidInput,
                    "init_seed",
                    id,
                    "期望整数",
                )
            })?;
            let spec = parse_init_spec(inputs, id)?;
            let mr = FreqMoE::from_init_spec(cfg, seed, &spec)?;
            let sha = its_models::frequency::compute_weights_sha256(
                &mr.named_parameters(),
                &mr.complex_bases(),
                id,
            )?;
            let xr = parse_tensor(req(inputs, "x_enc", id)?, "x_enc", id)?;
            let xrt = xr
                .permute((0, 2, 1))
                .and_then(|t| t.contiguous())
                .map_err(|e| c_err(id, "xrt", e))?;
            let (decomp, br, wr, indices) = mr.decomp_forward(&xrt)?;
            let decomp_out = decomp
                .permute((0, 2, 1))
                .and_then(|t| t.contiguous())
                .map_err(|e| c_err(id, "decomp_out", e))?;
            let (out_r, _, _, _) = mr.forward(&xr)?;
            Ok(json!({
                "initial_weights_sha256": sha,
                "decomp_output": to_json(&decomp_out, id, "decomp_output")?,
                "bound": to_json(&br, id, "bound")?,
                "weight": to_json(&wr, id, "weight")?,
                "band_indices": indices,
                "output": to_json(&out_r, id, "output")?,
            }))
        }
        b if b.starts_with("train_") => run_train_branch(id, inputs, ctx),
        other => Err(FrequencyError::new(
            FrequencyErrorKind::InvalidInput,
            "branch",
            id,
            format!("未知分支 {other}"),
        )),
    }
}

fn run_waveform(
    id: &str,
    branch: &str,
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, FrequencyError> {
    let shared = id == WAVEFORM_SHARED_ID;
    match branch {
        "contract" => {
            let mut cfg: WaveForMConfig =
                serde_json::from_value(req(inputs, "config", id)?.clone()).map_err(|e| {
                    FrequencyError::new(
                        FrequencyErrorKind::InvalidConfig,
                        "config",
                        id,
                        e.to_string(),
                    )
                })?;
            cfg.shared_adjacency = shared;
            let seed = req(inputs, "init_seed", id)?.as_u64().ok_or_else(|| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidInput,
                    "init_seed",
                    id,
                    "期望整数",
                )
            })?;
            let spec = parse_init_spec(inputs, id)?;
            let m = WaveForM::from_init_spec(cfg.clone(), seed, &spec)?;
            let sha = its_models::frequency::compute_weights_sha256(
                &m.named_parameters(),
                &std::collections::BTreeSet::new(),
                id,
            )?;
            let x_raw = parse_tensor(req(inputs, "x_enc", id)?, "x_enc", id)?;
            let x_var = Var::from_tensor(&x_raw).map_err(|e| c_err(id, "x_var", e))?;
            let y = m.forward(x_var.as_tensor())?;
            let adj_calls = m.last_adj_build_calls();
            let grads = y
                .sum_all()
                .and_then(|s| s.backward())
                .map_err(|e| c_err(id, "backward", e))?;
            let ig = grads.get(x_var.as_tensor()).ok_or_else(|| {
                FrequencyError::new(
                    FrequencyErrorKind::Tensor,
                    "input_gradient",
                    id,
                    "缺少输入梯度",
                )
            })?;
            let idx: Vec<usize> = (0..cfg.n_points).collect();
            let adj = m.graph_adj(&idx)?;
            let dwt_shapes = m.dwt_shapes(&x_raw)?;
            let imp_y = m.forward(&parse_tensor(
                req(inputs, "x_impulse", id)?,
                "x_impulse",
                id,
            )?)?;
            let cst_y = m.forward(&parse_tensor(req(inputs, "x_const", id)?, "x_const", id)?)?;
            if !shared {
                let hand_adj = parse_tensor(req(inputs, "hand_adj", id)?, "hand_adj", id)?;
                let mix_x = parse_tensor(req(inputs, "mixprop_x", id)?, "mixprop_x", id)?;
                let mix_fwd = m.mixprop_probe(&mix_x, &hand_adj)?;
                let mix_trn = m.mixprop_probe(
                    &mix_x,
                    &hand_adj
                        .t()
                        .and_then(|t| t.contiguous())
                        .map_err(|e| c_err(id, "adj_t", e))?,
                )?;
                Ok(json!({
                    "initial_weights_sha256": sha,
                    "dwt_shapes": dwt_shapes,
                    "out_dims": m.out_dims,
                    "adj_matrix": to_json(&adj, id, "adj_matrix")?,
                    "adj_build_calls": adj_calls,
                    "mixprop_forward_out": to_json(&mix_fwd, id, "mixprop_forward_out")?,
                    "mixprop_transpose_out": to_json(&mix_trn, id, "mixprop_transpose_out")?,
                    "output": to_json(&y, id, "output")?,
                    "impulse_output": to_json(&imp_y, id, "impulse_output")?,
                    "const_output": to_json(&cst_y, id, "const_output")?,
                    "input_gradient": to_json(ig, id, "input_gradient")?,
                    "backward_reachable": grad_reachable(ig, id)?,
                }))
            } else {
                let mut base_cfg = cfg.clone();
                base_cfg.shared_adjacency = false;
                let base_m = WaveForM::from_state(base_cfg, &m.named_parameters(), None)?;
                let base_y = base_m.forward(&x_raw)?;
                let diff = max_abs_diff(&y, &base_y, id)?;
                let perm_idx = parse_usize_list(req(inputs, "perm_idx", id)?, "perm_idx", id)?;
                let perm_adj = m.graph_adj(&perm_idx)?;
                let pi_u32: Vec<u32> = perm_idx.iter().map(|&i| i as u32).collect();
                let pi_t = Tensor::from_vec(pi_u32, perm_idx.len(), &Device::Cpu)
                    .map_err(|e| c_err(id, "pi", e))?;
                let x_perm = x_raw
                    .index_select(&pi_t, 2)
                    .map_err(|e| c_err(id, "x_perm", e))?;
                let perm_out = m.forward(&x_perm)?;
                Ok(json!({
                    "alias_resolved": resolve_model_name("WaveForMOptimized")?,
                    "initial_weights_sha256": sha,
                    "dwt_shapes": dwt_shapes,
                    "out_dims": m.out_dims,
                    "adj_matrix": to_json(&adj, id, "adj_matrix")?,
                    "adj_build_calls": adj_calls,
                    "max_diff_vs_waveform": diff,
                    "permuted_adj": to_json(&perm_adj, id, "permuted_adj")?,
                    "permuted_output": to_json(&perm_out, id, "permuted_output")?,
                    "output": to_json(&y, id, "output")?,
                    "impulse_output": to_json(&imp_y, id, "impulse_output")?,
                    "const_output": to_json(&cst_y, id, "const_output")?,
                    "input_gradient": to_json(ig, id, "input_gradient")?,
                    "backward_reachable": grad_reachable(ig, id)?,
                }))
            }
        }
        "zero_growth" => {
            let mut cfg: WaveForMConfig =
                serde_json::from_value(req(inputs, "config", id)?.clone()).map_err(|e| {
                    FrequencyError::new(
                        FrequencyErrorKind::InvalidConfig,
                        "config",
                        id,
                        e.to_string(),
                    )
                })?;
            cfg.shared_adjacency = shared;
            let seed = req(inputs, "init_seed", id)?.as_u64().ok_or_else(|| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidInput,
                    "init_seed",
                    id,
                    "期望整数",
                )
            })?;
            let spec = parse_init_spec(inputs, id)?;
            let mz = WaveForM::from_init_spec(cfg.clone(), seed, &spec)?;
            let sha = its_models::frequency::compute_weights_sha256(
                &mz.named_parameters(),
                &std::collections::BTreeSet::new(),
                id,
            )?;
            let xz_raw = parse_tensor(req(inputs, "x_enc", id)?, "x_enc", id)?;
            if !shared {
                let xz_var = Var::from_tensor(&xz_raw).map_err(|e| c_err(id, "xz_var", e))?;
                let yz = mz.forward(xz_var.as_tensor())?;
                let loss = match inputs.get("grad_weights") {
                    Some(gw_val) => {
                        let gw_vec: Vec<f32> = gw_val
                            .as_array()
                            .ok_or_else(|| {
                                FrequencyError::new(
                                    FrequencyErrorKind::InvalidInput,
                                    "grad_weights",
                                    id,
                                    "期望数组",
                                )
                            })?
                            .iter()
                            .map(|x| {
                                x.as_f64().map(|v| v as f32).ok_or_else(|| {
                                    FrequencyError::new(
                                        FrequencyErrorKind::InvalidInput,
                                        "grad_weights",
                                        id,
                                        "非有限值",
                                    )
                                })
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        let gw =
                            Tensor::from_vec(gw_vec.clone(), (1, gw_vec.len(), 1), &Device::Cpu)
                                .map_err(|e| c_err(id, "grad_weights", e))?;
                        yz.broadcast_mul(&gw)
                            .and_then(|t| t.sum_all())
                            .map_err(|e| c_err(id, "weighted_loss", e))?
                    }
                    None => yz.sum_all().map_err(|e| c_err(id, "sum_loss", e))?,
                };
                let grads = loss.backward().map_err(|e| c_err(id, "backward", e))?;
                let igz = grads.get(xz_var.as_tensor()).ok_or_else(|| {
                    FrequencyError::new(
                        FrequencyErrorKind::Tensor,
                        "input_gradient",
                        id,
                        "缺少输入梯度",
                    )
                })?;
                Ok(json!({
                    "initial_weights_sha256": sha,
                    "out_dims": mz.out_dims,
                    "output": to_json(&yz, id, "output")?,
                    "input_gradient": to_json(igz, id, "input_gradient")?,
                    "backward_reachable": grad_reachable(igz, id)?,
                }))
            } else {
                let yzs = mz.forward(&xz_raw)?;
                let calls = mz.last_adj_build_calls();
                let mut base_cfg = cfg;
                base_cfg.shared_adjacency = false;
                let base_z = WaveForM::from_state(base_cfg, &mz.named_parameters(), None)?;
                let yz = base_z.forward(&xz_raw)?;
                Ok(json!({
                    "initial_weights_sha256": sha,
                    "out_dims": mz.out_dims,
                    "adj_build_calls": calls,
                    "max_diff_vs_waveform": max_abs_diff(&yzs, &yz, id)?,
                    "output": to_json(&yzs, id, "output")?,
                }))
            }
        }
        b if b.starts_with("train_") => run_train_branch(id, inputs, ctx),
        other => Err(FrequencyError::new(
            FrequencyErrorKind::InvalidInput,
            "branch",
            id,
            format!("未知分支 {other}"),
        )),
    }
}

fn run_wavemoe(
    id: &str,
    branch: &str,
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, FrequencyError> {
    let is_mt = id == MTWAVEMOE_ID;
    match branch {
        "contract" => {
            let mut cfg_s: WaveMoeConfig =
                serde_json::from_value(req(inputs, "config_single", id)?.clone()).map_err(|e| {
                    FrequencyError::new(
                        FrequencyErrorKind::InvalidConfig,
                        "config_single",
                        id,
                        e.to_string(),
                    )
                })?;
            let mut cfg_d: WaveMoeConfig =
                serde_json::from_value(req(inputs, "config_dual", id)?.clone()).map_err(|e| {
                    FrequencyError::new(
                        FrequencyErrorKind::InvalidConfig,
                        "config_dual",
                        id,
                        e.to_string(),
                    )
                })?;
            cfg_s.is_mt = is_mt;
            cfg_d.is_mt = is_mt;
            let seed = req(inputs, "init_seed", id)?.as_u64().ok_or_else(|| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidInput,
                    "init_seed",
                    id,
                    "期望整数",
                )
            })?;
            let spec = parse_init_spec(inputs, id)?;
            let ms = WaveMoe::from_init_spec(cfg_s, seed, &spec)?;
            let md = WaveMoe::from_init_spec(cfg_d.clone(), seed, &spec)?;
            let sha = its_models::frequency::compute_weights_sha256(
                &md.named_parameters(),
                &std::collections::BTreeSet::new(),
                id,
            )?;
            let rp = parse_tensor(req(inputs, "routing_probs", id)?, "routing_probs", id)?;
            let x_raw = parse_tensor(req(inputs, "x_enc", id)?, "x_enc", id)?;
            let x_var = Var::from_tensor(&x_raw).map_err(|e| c_err(id, "x_var", e))?;
            let WaveMoeOutput::Single(out_s) = ms.forward(&x_raw, false, None)? else {
                return Err(FrequencyError::new(
                    FrequencyErrorKind::Tensor,
                    "single",
                    id,
                    "预期单输出",
                ));
            };
            let WaveMoeOutput::Dual {
                main_part,
                extra_out,
                ..
            } = md.forward(x_var.as_tensor(), false, Some(&rp))?
            else {
                return Err(FrequencyError::new(
                    FrequencyErrorKind::Tensor,
                    "dual",
                    id,
                    "预期双输出",
                ));
            };
            let loss = main_part
                .sum_all()
                .and_then(|a| extra_out.sum_all().and_then(|b| a.add(&b)))
                .map_err(|e| c_err(id, "loss", e))?;
            let grads = loss.backward().map_err(|e| c_err(id, "backward", e))?;
            let ig = grads.get(x_var.as_tensor()).ok_or_else(|| {
                FrequencyError::new(
                    FrequencyErrorKind::Tensor,
                    "input_gradient",
                    id,
                    "缺少输入梯度",
                )
            })?;
            let imp_pair = match md.forward(
                &parse_tensor(req(inputs, "x_impulse", id)?, "x_impulse", id)?,
                false,
                Some(&rp),
            )? {
                WaveMoeOutput::Dual {
                    main_part: m,
                    extra_out: e,
                    ..
                } => json!([to_json(&m, id, "imp_m")?, to_json(&e, id, "imp_e")?]),
                _ => {
                    return Err(FrequencyError::new(
                        FrequencyErrorKind::Tensor,
                        "imp",
                        id,
                        "预期双输出",
                    ));
                }
            };
            let cst_pair = match md.forward(
                &parse_tensor(req(inputs, "x_const", id)?, "x_const", id)?,
                false,
                Some(&rp),
            )? {
                WaveMoeOutput::Dual {
                    main_part: m,
                    extra_out: e,
                    ..
                } => json!([to_json(&m, id, "cst_m")?, to_json(&e, id, "cst_e")?]),
                _ => {
                    return Err(FrequencyError::new(
                        FrequencyErrorKind::Tensor,
                        "cst",
                        id,
                        "预期双输出",
                    ));
                }
            };
            if !is_mt {
                let moe_tr = md
                    .moe_block
                    .forward(&main_part.detach(), true, Some(&rp))
                    .map_err(|e| c_err(id, "moe_tr", e))?;
                Ok(json!({
                    "initial_weights_sha256": sha,
                    "output_single": to_json(&out_s, id, "output_single")?,
                    "main_part": to_json(&main_part, id, "main_part")?,
                    "extra_out": to_json(&extra_out, id, "extra_out")?,
                    "moe_invoked": true,
                    "aux_in_forward_loss": false,
                    "balance_loss": moe_tr.balance_loss.to_scalar::<f32>().map_err(|e| c_err(id, "bal", e))? as f64,
                    "router_z_loss": moe_tr.router_z_loss.to_scalar::<f32>().map_err(|e| c_err(id, "rz", e))? as f64,
                    "total_aux_loss": moe_tr.total_aux_loss.to_scalar::<f32>().map_err(|e| c_err(id, "tot", e))? as f64,
                    "impulse_output": imp_pair,
                    "const_output": cst_pair,
                    "input_gradient": to_json(ig, id, "input_gradient")?,
                    "backward_reachable": grad_reachable(ig, id)?,
                }))
            } else {
                let mut wm_cfg = cfg_d;
                wm_cfg.is_mt = false;
                let wm_m = WaveMoe::from_state(wm_cfg, &md.named_parameters(), None)?;
                let extra_col_err = match wm_m.forward(&x_raw, false, Some(&rp)) {
                    Ok(_) => "accepted",
                    Err(e) => e.python_error_name(),
                };
                Ok(json!({
                    "initial_weights_sha256": sha,
                    "output_single": to_json(&out_s, id, "output_single")?,
                    "main_part": to_json(&main_part, id, "main_part")?,
                    "extra_out": to_json(&extra_out, id, "extra_out")?,
                    "moe_invoked": true,
                    "aux_in_forward_loss": false,
                    "wavemoe_extra_col_error": extra_col_err,
                    "impulse_output": imp_pair,
                    "const_output": cst_pair,
                    "input_gradient": to_json(ig, id, "input_gradient")?,
                    "backward_reachable": grad_reachable(ig, id)?,
                }))
            }
        }
        "moe_primitive" if !is_mt => {
            let seed = req(inputs, "init_seed", id)?.as_u64().ok_or_else(|| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidInput,
                    "init_seed",
                    id,
                    "期望整数",
                )
            })?;
            let dim = req_usize(inputs, "dim", id)?;
            let num_experts = req_usize(inputs, "num_experts", id)?;
            let gating_top_n = req_usize(inputs, "gating_top_n", id)?;
            let spec = parse_init_spec(inputs, id)?;
            let mut params = NamedTensors::new();
            init_moe_block_params(&spec, seed, dim, num_experts, &mut params, id)?;
            // 独立 SparseMoEBlock 的 named_parameters() 不含 "moe_block." 前缀，需按无前缀键重新初始化以匹配 FNV-1a 种子。
            let mut bare_params = NamedTensors::new();
            for (k, t) in &params {
                let bare = k.strip_prefix("moe_block.").unwrap_or(k.as_str());
                bare_params.insert(
                    bare.to_owned(),
                    its_models::frequency::init_param_tensor(
                        &spec,
                        seed,
                        bare,
                        t.dims(),
                        false,
                        bare,
                        id,
                    )?,
                );
            }
            let mut prefixed_from_bare = NamedTensors::new();
            for (bare, t) in bare_params {
                let mapped = if bare.starts_with("moe.") {
                    bare
                } else {
                    format!("moe_block.{bare}")
                };
                prefixed_from_bare.insert(mapped, t);
            }
            let moe_p = build_moe_block_from_state(
                dim,
                num_experts,
                gating_top_n,
                &prefixed_from_bare,
                None,
                id,
            )?;
            let params = prefixed_from_bare;
            let mp_x = parse_tensor(req(inputs, "x", id)?, "x", id)?;
            let mp_rp = parse_tensor(req(inputs, "routing_probs", id)?, "routing_probs", id)?;
            let tr = moe_p
                .forward(&mp_x, true, Some(&mp_rp))
                .map_err(|e| c_err(id, "tr", e))?;
            let ev = moe_p
                .forward(&mp_x, false, Some(&mp_rp))
                .map_err(|e| c_err(id, "ev", e))?;

            let mut ov_params = params.clone();
            let mut w0 = vec![0.0_f32; num_experts * dim];
            w0[0] = 8.0;
            ov_params.insert(
                "moe.gate.to_gates.weight".into(),
                Tensor::from_vec(w0, (num_experts, dim), &Device::Cpu)
                    .map_err(|e| c_err(id, "w0", e))?,
            );
            let moe_ov =
                build_moe_block_from_state(dim, num_experts, gating_top_n, &ov_params, None, id)?;
            let ov_x = parse_tensor(req(inputs, "overflow_x", id)?, "overflow_x", id)?;
            let ov_rp = parse_tensor(
                req(inputs, "overflow_routing_probs", id)?,
                "overflow_routing_probs",
                id,
            )?;
            let ov_gate = moe_ov
                .moe
                .gate
                .forward(&ov_x, true, Some(&ov_rp))
                .map_err(|e| c_err(id, "ov_gate", e))?;
            let d_vals = ov_gate
                .dispatch
                .detach()
                .contiguous()
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| c_err(id, "disp", e))?;
            let (_b, n, e_cnt, cap) = ov_gate
                .dispatch
                .dims4()
                .map_err(|e| c_err(id, "disp_d", e))?;
            let mut ov_counts = vec![0i64; e_cnt];
            for pos in 0..n {
                for e in 0..e_cnt {
                    for c in 0..cap {
                        ov_counts[e] += d_vals[(pos * e_cnt + e) * cap + c].round() as i64;
                    }
                }
            }
            let ov_dropped = (n as i64) - ov_counts[0];

            let mut tie_params = params;
            tie_params.insert(
                "moe.gate.to_gates.weight".into(),
                Tensor::zeros((num_experts, dim), DType::F32, &Device::Cpu)
                    .map_err(|e| c_err(id, "tie_w", e))?,
            );
            let moe_tie =
                build_moe_block_from_state(dim, num_experts, gating_top_n, &tie_params, None, id)?;
            let tie_out = moe_tie
                .forward(&mp_x, false, Some(&mp_rp))
                .map_err(|e| c_err(id, "tie", e))?;

            let l_no_aux = mse_scalar(
                &tr.outputs,
                &Tensor::zeros_like(&tr.outputs).map_err(|e| c_err(id, "z", e))?,
                id,
            )?;
            let tot = tr
                .total_aux_loss
                .to_scalar::<f32>()
                .map_err(|e| c_err(id, "tot", e))? as f64;
            Ok(json!({
                "train_out": to_json(&tr.outputs, id, "train_out")?,
                "eval_out": to_json(&ev.outputs, id, "eval_out")?,
                "balance_loss": tr.balance_loss.to_scalar::<f32>().map_err(|e| c_err(id, "bal", e))? as f64,
                "router_z_loss": tr.router_z_loss.to_scalar::<f32>().map_err(|e| c_err(id, "rz", e))? as f64,
                "total_aux_loss": tot,
                "eval_balance_loss": ev.balance_loss.to_scalar::<f32>().map_err(|e| c_err(id, "ebal", e))? as f64,
                "eval_router_z_loss": ev.router_z_loss.to_scalar::<f32>().map_err(|e| c_err(id, "erz", e))? as f64,
                "eval_total_aux_loss": ev.total_aux_loss.to_scalar::<f32>().map_err(|e| c_err(id, "etot", e))? as f64,
                "overflow_counts": ov_counts,
                "overflow_dropped": ov_dropped,
                "tie_out": to_json(&tie_out.outputs, id, "tie_out")?,
                "loss_without_aux": l_no_aux,
                "loss_with_aux": l_no_aux + tot,
            }))
        }
        "tasks_and_subbands" if is_mt => {
            let mut cfg_d: WaveMoeConfig =
                serde_json::from_value(req(inputs, "config_dual", id)?.clone()).map_err(|e| {
                    FrequencyError::new(
                        FrequencyErrorKind::InvalidConfig,
                        "config_dual",
                        id,
                        e.to_string(),
                    )
                })?;
            let mut cfg_nr: WaveMoeConfig = serde_json::from_value(
                req(inputs, "config_no_revin", id)?.clone(),
            )
            .map_err(|e| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidConfig,
                    "config_no_revin",
                    id,
                    e.to_string(),
                )
            })?;
            cfg_d.is_mt = true;
            cfg_nr.is_mt = true;
            let seed = req_u64(inputs, "init_seed", id)?;
            let spec = parse_init_spec(inputs, id)?;
            let md = WaveMoe::from_init_spec(cfg_d.clone(), seed, &spec)?;
            let mnr = WaveMoe::from_init_spec(cfg_nr, seed, &spec)?;
            let x5 = parse_tensor(req(inputs, "x_enc", id)?, "x_enc", id)?;
            let x4 = parse_tensor(req(inputs, "x_enc_4col", id)?, "x_enc_4col", id)?;
            let rp = parse_tensor(req(inputs, "routing_probs", id)?, "routing_probs", id)?;
            let WaveMoeOutput::Dual {
                main_part,
                extra_out,
                ..
            } = md.forward(&x5, false, Some(&rp))?
            else {
                return Err(FrequencyError::new(
                    FrequencyErrorKind::Tensor,
                    "dual",
                    id,
                    "预期双输出",
                ));
            };
            let WaveMoeOutput::Dual {
                main_part: nr_m,
                extra_out: nr_e,
                ..
            } = mnr.forward(&x4, false, Some(&rp))?
            else {
                return Err(FrequencyError::new(
                    FrequencyErrorKind::Tensor,
                    "dual_nr",
                    id,
                    "预期双输出",
                ));
            };
            let moe_tr = md
                .moe_block
                .forward(&main_part.detach(), true, Some(&rp))
                .map_err(|e| c_err(id, "moe_tr", e))?;
            let x5_tail = x5
                .narrow(
                    1,
                    x5.dim(1).map_err(|e| c_err(id, "d1", e))? - cfg_d.pred_len,
                    cfg_d.pred_len,
                )
                .and_then(|t| t.narrow(2, 0, cfg_d.in_channels))
                .map_err(|e| c_err(id, "tail", e))?;
            let zeros_e = Tensor::zeros_like(&extra_out).map_err(|e| c_err(id, "ze", e))?;
            let l_no_aux =
                mse_scalar(&main_part, &x5_tail, id)? + mse_scalar(&extra_out, &zeros_e, id)?;
            let tot = moe_tr
                .total_aux_loss
                .to_scalar::<f32>()
                .map_err(|e| c_err(id, "tot", e))? as f64;
            Ok(json!({
                "dwt_shapes": md.dwt_shapes(&x5)?,
                "main_part": to_json(&main_part, id, "main_part")?,
                "extra_out": to_json(&extra_out, id, "extra_out")?,
                "main_part_no_revin": to_json(&nr_m, id, "main_part_no_revin")?,
                "extra_out_no_revin": to_json(&nr_e, id, "extra_out_no_revin")?,
                "balance_loss": moe_tr.balance_loss.to_scalar::<f32>().map_err(|e| c_err(id, "bal", e))? as f64,
                "router_z_loss": moe_tr.router_z_loss.to_scalar::<f32>().map_err(|e| c_err(id, "rz", e))? as f64,
                "total_aux_loss": tot,
                "loss_without_aux": l_no_aux,
                "loss_with_aux": l_no_aux + tot,
            }))
        }
        b if b.starts_with("train_") => run_train_branch(id, inputs, ctx),
        other => Err(FrequencyError::new(
            FrequencyErrorKind::InvalidInput,
            "branch",
            id,
            format!("未知分支 {other}"),
        )),
    }
}

fn run_wpmixer(branch: &str, inputs: &Value, ctx: &RunContext) -> Result<Value, FrequencyError> {
    let id = WPMIXER_ID;
    match branch {
        "contract" => {
            let cfg: WPMixerConfig = serde_json::from_value(req(inputs, "config", id)?.clone())
                .map_err(|e| {
                    FrequencyError::new(
                        FrequencyErrorKind::InvalidConfig,
                        "config",
                        id,
                        e.to_string(),
                    )
                })?;
            let seed = req_u64(inputs, "init_seed", id)?;
            let spec = parse_init_spec(inputs, id)?;
            let mut m = WPMixer::from_init_spec(cfg.clone(), seed, &spec)?;
            let mut cfg_s = cfg.clone();
            cfg_s.task_name = "short_term_forecast".into();
            let mut ms = WPMixer::from_init_spec(cfg_s, seed, &spec)?;
            let sha = its_models::frequency::compute_weights_sha256(
                &m.named_parameters(),
                &std::collections::BTreeSet::new(),
                id,
            )?;
            let x_raw = parse_tensor(req(inputs, "x_enc", id)?, "x_enc", id)?;
            let x_var = Var::from_tensor(&x_raw).map_err(|e| c_err(id, "x_var", e))?;
            let y = m.forward(x_var.as_tensor(), false)?;
            let grads = y
                .sum_all()
                .and_then(|s| s.backward())
                .map_err(|e| c_err(id, "backward", e))?;
            let ig = grads.get(x_var.as_tensor()).ok_or_else(|| {
                FrequencyError::new(
                    FrequencyErrorKind::Tensor,
                    "input_gradient",
                    id,
                    "缺少输入梯度",
                )
            })?;
            let ys = ms.forward(&x_raw, false)?;
            let imp_y = m.forward(
                &parse_tensor(req(inputs, "x_impulse", id)?, "x_impulse", id)?,
                false,
            )?;
            let cst_y = m.forward(
                &parse_tensor(req(inputs, "x_const", id)?, "x_const", id)?,
                false,
            )?;
            let mut err_map = serde_json::Map::new();
            for (k, task) in [
                ("imputation_error", "imputation"),
                ("anomaly_error", "anomaly_detection"),
                ("classification_error", "classification"),
                ("unknown_task_error", "bad_task"),
            ] {
                let mut ec = cfg.clone();
                ec.task_name = task.into();
                let mut em = WPMixer::from_init_spec(ec, seed, &spec)?;
                let name = match em.forward(&x_raw, false) {
                    Ok(_) => "accepted",
                    Err(e) => e.python_error_name(),
                };
                err_map.insert(k.into(), json!(name));
            }
            let mut obj = json!({
                "initial_weights_sha256": sha,
                "input_backward": if m.has_inplace_input_backward_error() { "inplace_version" } else { "ok" },
                "input_w_dim": m.input_w_dim,
                "pred_w_dim": m.pred_w_dim,
                "patch_nums": m.patch_nums,
                "output": to_json(&y, id, "output")?,
                "short_term_output": to_json(&ys, id, "short_term_output")?,
                "impulse_output": to_json(&imp_y, id, "impulse_output")?,
                "const_output": to_json(&cst_y, id, "const_output")?,
                "input_gradient": to_json(ig, id, "input_gradient")?,
                "backward_reachable": grad_reachable(ig, id)?,
            });
            obj.as_object_mut().expect("obj").extend(err_map);
            Ok(obj)
        }
        "no_decomp_and_levels" => {
            let cfg_nd: WPMixerConfig = serde_json::from_value(
                req(inputs, "config_no_decomp", id)?.clone(),
            )
            .map_err(|e| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidConfig,
                    "config_no_decomp",
                    id,
                    e.to_string(),
                )
            })?;
            let cfg_h1: WPMixerConfig = serde_json::from_value(
                req(inputs, "config_haar_l1", id)?.clone(),
            )
            .map_err(|e| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidConfig,
                    "config_haar_l1",
                    id,
                    e.to_string(),
                )
            })?;
            let s_nd = req_u64(inputs, "init_seed_no_decomp", id)?;
            let s_h1 = req_u64(inputs, "init_seed_haar_l1", id)?;
            let spec = parse_init_spec(inputs, id)?;
            let mut m_nd = WPMixer::from_init_spec(cfg_nd, s_nd, &spec)?;
            let mut m_h1 = WPMixer::from_init_spec(cfg_h1, s_h1, &spec)?;
            let x = parse_tensor(req(inputs, "x_enc", id)?, "x_enc", id)?;
            let y_nd = m_nd.forward(&x, false)?;
            let y_h1 = m_h1.forward(&x, false)?;
            Ok(json!({
                "no_decomp_in_w_dim": m_nd.input_w_dim,
                "no_decomp_pred_w_dim": m_nd.pred_w_dim,
                "no_decomp_output": to_json(&y_nd, id, "no_decomp_output")?,
                "haar_l1_in_w_dim": m_h1.input_w_dim,
                "haar_l1_pred_w_dim": m_h1.pred_w_dim,
                "haar_l1_output": to_json(&y_h1, id, "haar_l1_output")?,
            }))
        }
        b if b.starts_with("train_") => run_train_branch(id, inputs, ctx),
        other => Err(FrequencyError::new(
            FrequencyErrorKind::InvalidInput,
            "branch",
            id,
            format!("未知分支 {other}"),
        )),
    }
}

pub fn run_reference_value(req_val: &Value, ctx: &RunContext) -> Result<Value, FrequencyError> {
    ctx.check().map_err(FrequencyError::from)?;
    let raw_id = req_val.get("id").and_then(Value::as_str).ok_or_else(|| {
        FrequencyError::new(
            FrequencyErrorKind::InvalidInput,
            "id",
            "frequency",
            "缺少 id",
        )
    })?;
    let id = resolve_model_name(raw_id)?;
    let branch = req_val
        .get("branch")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            FrequencyError::new(
                FrequencyErrorKind::InvalidInput,
                "branch",
                id,
                "缺少 branch",
            )
        })?;
    let inputs = req_val.get("inputs").ok_or_else(|| {
        FrequencyError::new(
            FrequencyErrorKind::InvalidInput,
            "inputs",
            id,
            "缺少 inputs",
        )
    })?;
    match id {
        FREQMOE_ID => run_freqmoe(branch, inputs, ctx),
        WAVEFORM_ID | WAVEFORM_SHARED_ID => run_waveform(id, branch, inputs, ctx),
        WAVEMOE_ID | MTWAVEMOE_ID => run_wavemoe(id, branch, inputs, ctx),
        WPMIXER_ID => run_wpmixer(branch, inputs, ctx),
        other => Err(FrequencyError::new(
            FrequencyErrorKind::InvalidConfig,
            "id",
            other,
            "未知模型",
        )),
    }
}

pub fn run_reference_json(request: &str, ctx: &RunContext) -> Result<Value, Error> {
    ctx.check()?;
    let val: Value = serde_json::from_str(request).map_err(|e| {
        Error::new(
            "invalid_inputs",
            "request",
            "frequency_reference",
            e.to_string(),
        )
    })?;
    run_reference_value(&val, ctx).map_err(|e| e.to_core_error())
}
