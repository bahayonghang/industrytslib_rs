//! 多尺度 Mamba 模型族（#24，方案 A）原生 Adam 训练器与辅助检查。

use std::collections::BTreeMap;

use candle_core::{DType, Device, Tensor, Var};
use its_core::RunContext;
use its_models::mamba::its_nn;
use its_models::multiscale_mamba::package::AnyMultiscaleMambaModel;
use its_models::multiscale_mamba::{
    InitSpec, MTMAMBA_BASE_ID, MTMAMBA_DWT_ID, MTMAMBA_MOE_ID, MTMAMBA_REVIN_ID, MTWAVEMAMBA_ID,
    MTWAVEMAMBA_MOE_ID, MTWaveMamba, MTWaveMambaConfig, MTWaveMambaMoe, MTWaveMambaMoeConfig,
    MtMambaBase, MtMambaBaseConfig, MtMambaDwt, MtMambaDwtConfig, MtMambaMoe, MtMambaMoeConfig,
    MtMambaRevin, MtMambaRevinConfig, MultiscaleMambaError, MultiscaleMambaErrorKind,
    MultiscaleMambaModel, NamedTensors, QC_MTWAVE_SME_ID, QcMtWaveSme, QcMtWaveSmeConfig,
    WAVEMAMBA_ID, WaveMamba, WaveMambaConfig, WaveMambaOutput, weights_sha256,
};
use its_nn::frequency::graph::{GpModule, GraphConstructor};
use its_nn::frequency::wavelet::Dwt1dForward;
use its_nn::st_moe::SparseMoEBlock;
use serde_json::{Map, Value, json};

use crate::mamba::{
    AdamOptimizer, c_err, mae_rmse_f64, make_norm_series, mse_loss, multichannel, parse_f32_tensor,
    parse_f64_vec, parse_usize_vec, require_f64, require_obj_field, require_str, require_u64,
    require_usize, tensor_to_json,
};

pub mod reference;

pub(crate) fn ms_c_err(origin: &str, field: &str, e: candle_core::Error) -> MultiscaleMambaError {
    c_err(origin, field, e).into()
}

pub(crate) fn err_name(err: &MultiscaleMambaError) -> &'static str {
    match err.kind {
        MultiscaleMambaErrorKind::InvalidConfig => "ValueError",
        MultiscaleMambaErrorKind::IncompatibleCheckpoint => "missing_key",
        _ => "error",
    }
}

pub(crate) fn parse_init_spec(
    inputs: &Value,
    origin: &str,
) -> Result<InitSpec, MultiscaleMambaError> {
    match inputs.get("init_spec") {
        Some(v) => {
            let spec: InitSpec = serde_json::from_value(v.clone()).map_err(|_| {
                MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::InvalidConfig,
                    "init_spec",
                    origin,
                    "init_spec 字段类型无效或含未知字段",
                )
            })?;
            spec.validate(origin)?;
            Ok(spec)
        }
        None => Ok(InitSpec::default()),
    }
}

pub(crate) fn parse_routing_table(
    inputs: &Value,
    id: &str,
) -> Result<BTreeMap<String, Tensor>, MultiscaleMambaError> {
    let obj = require_obj_field(inputs, "routing_probs", id)
        .map_err(MultiscaleMambaError::from)?
        .as_object()
        .ok_or_else(|| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidInput,
                "routing_probs",
                id,
                "routing_probs 须为对象",
            )
        })?;
    let mut map = BTreeMap::new();
    for (k, v) in obj {
        map.insert(
            k.clone(),
            parse_f32_tensor(v, k, id).map_err(MultiscaleMambaError::from)?,
        );
    }
    Ok(map)
}

pub(crate) fn build_lf_from_window(win: &[Vec<f32>], d_lf: usize) -> Vec<f32> {
    let n_steps = win.len();
    let n_cols = if n_steps > 0 { win[0].len() } else { 0 };
    if n_steps == 0 || n_cols == 0 {
        return vec![0.0; d_lf];
    }
    let mut out = Vec::with_capacity(d_lf);
    for j in 0..d_lf {
        let col = j % n_cols;
        let mean_v: f64 = win.iter().map(|r| r[col] as f64).sum::<f64>() / (n_steps as f64);
        if j == 0 {
            out.push(mean_v as f32);
        } else if j == 1 {
            let half = (n_steps / 2).max(1);
            let m_tail: f64 = win[half..].iter().map(|r| r[col] as f64).sum::<f64>()
                / ((n_steps - half).max(1) as f64);
            let m_head: f64 =
                win[..half].iter().map(|r| r[col] as f64).sum::<f64>() / (half as f64);
            out.push((m_tail - m_head) as f32);
        } else {
            let var: f64 = win
                .iter()
                .map(|r| {
                    let d = (r[col] as f64) - mean_v;
                    d * d
                })
                .sum::<f64>()
                / (n_steps as f64);
            out.push(var.sqrt() as f32);
        }
    }
    out
}

pub(crate) fn dwt_shapes_and_out_dims(
    dwt: &Dwt1dForward,
    nets: &[GpModule],
    x_in: &Tensor,
    origin: &str,
) -> Result<(Vec<Vec<usize>>, Vec<usize>), MultiscaleMambaError> {
    let x_p = x_in
        .permute((0, 2, 1))
        .and_then(|t| t.contiguous())
        .map_err(|e| ms_c_err(origin, "dwt_in", e))?;
    let (yl, yhs) = dwt.forward(&x_p).map_err(|e| ms_c_err(origin, "dwt", e))?;
    let mut shapes = Vec::with_capacity(yhs.len() + 1);
    shapes.push(yl.dims().to_vec());
    for h in yhs {
        shapes.push(h.dims().to_vec());
    }
    let out_dims = nets.iter().map(|n| n.config.out_dim).collect();
    Ok((shapes, out_dims))
}

pub(crate) fn adj_matrix_for(
    gc: &GraphConstructor,
    n_points: usize,
    origin: &str,
) -> Result<Tensor, MultiscaleMambaError> {
    let idx: Vec<usize> = (0..n_points).collect();
    gc.forward(&idx)
        .map_err(|e| ms_c_err(origin, "adj_matrix", e))
}

pub fn validate_quality_gate(
    quality_task_enabled: bool,
    alpha_quality: f64,
    origin: &str,
) -> Result<(), MultiscaleMambaError> {
    if !alpha_quality.is_finite() {
        return Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidConfig,
            "alpha_quality",
            origin,
            "alpha_quality 须为有限数值",
        ));
    }
    if (!quality_task_enabled && alpha_quality > 0.0)
        || (quality_task_enabled && alpha_quality <= 0.0)
    {
        return Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidConfig,
            "alpha_quality",
            origin,
            "quality_task_enabled 与 alpha_quality 门控不一致",
        ));
    }
    Ok(())
}

fn checked_mul2(
    a: usize,
    b: usize,
    field: &str,
    origin: &str,
) -> Result<usize, MultiscaleMambaError> {
    a.checked_mul(b).ok_or_else(|| {
        MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidConfig,
            field,
            origin,
            "张量元素数溢出",
        )
    })
}

fn checked_mul3(
    a: usize,
    b: usize,
    c: usize,
    field: &str,
    origin: &str,
) -> Result<usize, MultiscaleMambaError> {
    a.checked_mul(b)
        .and_then(|v| v.checked_mul(c))
        .ok_or_else(|| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                field,
                origin,
                "张量元素数溢出",
            )
        })
}

pub(crate) fn check_st_moe_block(
    moe_block: &SparseMoEBlock,
    feat: &Tensor,
    rp: &Tensor,
    num_experts: usize,
    ov_len: usize,
    origin: &str,
) -> Result<Map<String, Value>, MultiscaleMambaError> {
    let tr_moe = moe_block
        .forward(feat, true, Some(rp))
        .map_err(|e| ms_c_err(origin, "tr_moe", e))?;
    let ev_moe = moe_block
        .forward(feat, false, Some(rp))
        .map_err(|e| ms_c_err(origin, "ev_moe", e))?;

    let mut ov_block = moe_block.clone();
    let dim = ov_block.moe.dim;
    let ov_elems = checked_mul2(num_experts, dim, "ov_w", origin)?;
    let mut ov_w = vec![0.0_f32; ov_elems];
    ov_w[0] = 8.0;
    ov_block.moe.gate.to_gates_weight = Tensor::from_vec(ov_w, (num_experts, dim), &Device::Cpu)
        .map_err(|e| ms_c_err(origin, "ov_w", e))?;
    let ov_x = feat
        .narrow(0, 0, 1)
        .and_then(|t| t.narrow(1, 0, 1))
        .and_then(|t| t.abs())
        .and_then(|t| t.repeat((1, ov_len, 1)))
        .and_then(|t| t.affine(1.0, 1.0))
        .map_err(|e| ms_c_err(origin, "ov_x", e))?;
    let ov_rp = Tensor::full(0.01_f32, (2, 1, ov_len), &Device::Cpu)
        .map_err(|e| ms_c_err(origin, "ov_rp", e))?;
    let ov_gate = ov_block
        .moe
        .gate
        .forward(&ov_x, true, Some(&ov_rp))
        .map_err(|e| ms_c_err(origin, "ov_gate", e))?;
    let (db, dn, ne, cap) = ov_gate
        .dispatch
        .dims4()
        .map_err(|e| ms_c_err(origin, "ov_disp", e))?;
    let d_vals = ov_gate
        .dispatch
        .detach()
        .contiguous()
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| ms_c_err(origin, "ov_disp", e))?;
    let mut ov_counts = vec![0u64; ne];
    for b_idx in 0..db {
        for n_idx in 0..dn {
            for e in 0..ne {
                let base = (((b_idx * dn + n_idx) * ne) + e) * cap;
                for c_idx in 0..cap {
                    ov_counts[e] += d_vals[base + c_idx].round() as u64;
                }
            }
        }
    }
    let ov_dropped = (ov_len as u64).saturating_sub(ov_counts[0]);

    let mut tie_block = moe_block.clone();
    tie_block.moe.gate.to_gates_weight =
        Tensor::zeros((num_experts, dim), DType::F32, &Device::Cpu)
            .map_err(|e| ms_c_err(origin, "tie_w", e))?;
    let tie_out = tie_block
        .forward(feat, false, Some(rp))
        .map_err(|e| ms_c_err(origin, "tie", e))?
        .outputs;

    let tgt = ev_moe
        .outputs
        .zeros_like()
        .map_err(|e| ms_c_err(origin, "tgt", e))?;
    let loss_no_aux = mse_loss(&ev_moe.outputs, &tgt, origin)
        .map_err(MultiscaleMambaError::from)?
        .to_scalar::<f32>()
        .map_err(|e| ms_c_err(origin, "lna", e))? as f64;
    let tr_tot = tr_moe
        .total_aux_loss
        .to_scalar::<f32>()
        .map_err(|e| ms_c_err(origin, "tr_tot", e))? as f64;
    let tr_bal = tr_moe
        .balance_loss
        .to_scalar::<f32>()
        .map_err(|e| ms_c_err(origin, "tr_bal", e))? as f64;
    let tr_z = tr_moe
        .router_z_loss
        .to_scalar::<f32>()
        .map_err(|e| ms_c_err(origin, "tr_z", e))? as f64;
    let ev_tot = ev_moe
        .total_aux_loss
        .to_scalar::<f32>()
        .map_err(|e| ms_c_err(origin, "ev_tot", e))? as f64;
    let ev_bal = ev_moe
        .balance_loss
        .to_scalar::<f32>()
        .map_err(|e| ms_c_err(origin, "ev_bal", e))? as f64;
    let ev_z = ev_moe
        .router_z_loss
        .to_scalar::<f32>()
        .map_err(|e| ms_c_err(origin, "ev_z", e))? as f64;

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
        tensor_to_json(&tr_moe.outputs, origin, "train_out").map_err(MultiscaleMambaError::from)?,
    );
    out.insert(
        "eval_out".into(),
        tensor_to_json(&ev_moe.outputs, origin, "eval_out").map_err(MultiscaleMambaError::from)?,
    );
    out.insert("overflow_counts".into(), json!(ov_counts));
    out.insert("overflow_dropped".into(), json!(ov_dropped));
    out.insert(
        "tie_out".into(),
        tensor_to_json(&tie_out, origin, "tie_out").map_err(MultiscaleMambaError::from)?,
    );
    out.insert("loss_without_aux".into(), json!(loss_no_aux));
    out.insert("loss_with_aux".into(), json!(loss_no_aux + tr_tot));
    Ok(out)
}

fn cfg_err(id: &str) -> MultiscaleMambaError {
    MultiscaleMambaError::new(
        MultiscaleMambaErrorKind::InvalidConfig,
        "config",
        id,
        "模型配置非法",
    )
}

pub(crate) fn init_any_model(
    id: &str,
    cfg_json: &Value,
    spec: &InitSpec,
    seed: u64,
) -> Result<AnyMultiscaleMambaModel, MultiscaleMambaError> {
    match id {
        WAVEMAMBA_ID => {
            let cfg: WaveMambaConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| cfg_err(id))?;
            Ok(AnyMultiscaleMambaModel::WaveMamba(WaveMamba::init(
                cfg, spec, seed,
            )?))
        }
        MTWAVEMAMBA_ID => {
            let cfg: MTWaveMambaConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| cfg_err(id))?;
            Ok(AnyMultiscaleMambaModel::MTWaveMamba(MTWaveMamba::init(
                cfg, spec, seed,
            )?))
        }
        MTWAVEMAMBA_MOE_ID => {
            let cfg: MTWaveMambaMoeConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| cfg_err(id))?;
            Ok(AnyMultiscaleMambaModel::MTWaveMambaMoe(
                MTWaveMambaMoe::init(cfg, spec, seed)?,
            ))
        }
        MTMAMBA_BASE_ID => {
            let cfg: MtMambaBaseConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| cfg_err(id))?;
            Ok(AnyMultiscaleMambaModel::MtMambaBase(MtMambaBase::init(
                cfg, spec, seed,
            )?))
        }
        MTMAMBA_REVIN_ID => {
            let cfg: MtMambaRevinConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| cfg_err(id))?;
            Ok(AnyMultiscaleMambaModel::MtMambaRevin(MtMambaRevin::init(
                cfg, spec, seed,
            )?))
        }
        MTMAMBA_DWT_ID => {
            let cfg: MtMambaDwtConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| cfg_err(id))?;
            Ok(AnyMultiscaleMambaModel::MtMambaDwt(MtMambaDwt::init(
                cfg, spec, seed,
            )?))
        }
        MTMAMBA_MOE_ID => {
            let cfg: MtMambaMoeConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| cfg_err(id))?;
            Ok(AnyMultiscaleMambaModel::MtMambaMoe(MtMambaMoe::init(
                cfg, spec, seed,
            )?))
        }
        QC_MTWAVE_SME_ID => {
            let cfg: QcMtWaveSmeConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| cfg_err(id))?;
            Ok(AnyMultiscaleMambaModel::QcMtWaveSme(QcMtWaveSme::init(
                cfg, spec, seed,
            )?))
        }
        _ => Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidConfig,
            "id",
            id,
            "未知多尺度 Mamba 模型 ID",
        )),
    }
}

pub(crate) fn rebuild_any_model(
    id: &str,
    cfg_json: &Value,
    params: &NamedTensors,
    buffers: Option<&NamedTensors>,
) -> Result<AnyMultiscaleMambaModel, MultiscaleMambaError> {
    match id {
        WAVEMAMBA_ID => {
            let cfg: WaveMambaConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| cfg_err(id))?;
            Ok(AnyMultiscaleMambaModel::WaveMamba(WaveMamba::from_state(
                cfg, params, buffers,
            )?))
        }
        MTWAVEMAMBA_ID => {
            let cfg: MTWaveMambaConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| cfg_err(id))?;
            Ok(AnyMultiscaleMambaModel::MTWaveMamba(
                MTWaveMamba::from_state(cfg, params, buffers)?,
            ))
        }
        MTWAVEMAMBA_MOE_ID => {
            let cfg: MTWaveMambaMoeConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| cfg_err(id))?;
            Ok(AnyMultiscaleMambaModel::MTWaveMambaMoe(
                MTWaveMambaMoe::from_state(cfg, params, buffers)?,
            ))
        }
        MTMAMBA_BASE_ID => {
            let cfg: MtMambaBaseConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| cfg_err(id))?;
            if buffers.is_some_and(|b| !b.is_empty()) {
                return Err(MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::IncompatibleCheckpoint,
                    "buffers",
                    id,
                    "MTMambaBase 不含缓冲区",
                ));
            }
            Ok(AnyMultiscaleMambaModel::MtMambaBase(
                MtMambaBase::from_state(cfg, params)?,
            ))
        }
        MTMAMBA_REVIN_ID => {
            let cfg: MtMambaRevinConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| cfg_err(id))?;
            if buffers.is_some_and(|b| !b.is_empty()) {
                return Err(MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::IncompatibleCheckpoint,
                    "buffers",
                    id,
                    "MTMambaRevIN 不含缓冲区",
                ));
            }
            Ok(AnyMultiscaleMambaModel::MtMambaRevin(
                MtMambaRevin::from_state(cfg, params)?,
            ))
        }
        MTMAMBA_DWT_ID => {
            let cfg: MtMambaDwtConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| cfg_err(id))?;
            Ok(AnyMultiscaleMambaModel::MtMambaDwt(MtMambaDwt::from_state(
                cfg, params, buffers,
            )?))
        }
        MTMAMBA_MOE_ID => {
            let cfg: MtMambaMoeConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| cfg_err(id))?;
            Ok(AnyMultiscaleMambaModel::MtMambaMoe(MtMambaMoe::from_state(
                cfg, params, buffers,
            )?))
        }
        QC_MTWAVE_SME_ID => {
            let cfg: QcMtWaveSmeConfig =
                serde_json::from_value(cfg_json.clone()).map_err(|_| cfg_err(id))?;
            Ok(AnyMultiscaleMambaModel::QcMtWaveSme(
                QcMtWaveSme::from_state(cfg, params, buffers)?,
            ))
        }
        _ => Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidConfig,
            "id",
            id,
            "未知多尺度 Mamba 模型 ID",
        )),
    }
}

fn key_weights_for(
    id: &str,
    params: &NamedTensors,
) -> Result<Map<String, Value>, MultiscaleMambaError> {
    let want: &[&str] = match id {
        WAVEMAMBA_ID => &[
            "mamba_block.mamba.A_log",
            "mamba_block.mamba.D",
            "output_proj.weight",
            "projection.weight",
        ],
        MTWAVEMAMBA_ID => &[
            "mamba_block.mamba.A_log",
            "mamba_block.mamba.D",
            "output_proj.weight",
            "output_proj.bias",
        ],
        MTWAVEMAMBA_MOE_ID => &[
            "mamba_block.mamba.A_log",
            "moe.gate.to_gates.weight",
            "projection.weight",
            "projection.bias",
        ],
        MTMAMBA_BASE_ID => &[
            "mamba_block.mamba.A_log",
            "forecaster.weight",
            "projection.weight",
            "projection.bias",
        ],
        MTMAMBA_REVIN_ID => &[
            "revin_layer.affine_weight",
            "mamba_block.mamba.A_log",
            "forecaster.weight",
            "projection.weight",
        ],
        MTMAMBA_DWT_ID => &[
            "_graph_constructor._linear1.weight",
            "mamba_block.mamba.A_log",
            "projection.weight",
            "projection.bias",
        ],
        MTMAMBA_MOE_ID => &[
            "mamba_block.mamba.A_log",
            "moe.gate.to_gates.weight",
            "forecaster.weight",
            "projection.weight",
        ],
        QC_MTWAVE_SME_ID => &[
            "time_proj.weight",
            "graph_modulator.proj_p.weight",
            "srsme.gate.weight",
            "srsme.quality_head.weight",
        ],
        _ => {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "id",
                id,
                "未知模型 ID",
            ));
        }
    };
    let mut out = Map::new();
    for &k in want {
        let t = params.get(k).ok_or_else(|| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::IncompatibleCheckpoint,
                k,
                id,
                "缺少关键权重",
            )
        })?;
        out.insert(
            k.to_owned(),
            tensor_to_json(t, id, k).map_err(MultiscaleMambaError::from)?,
        );
    }
    Ok(out)
}

fn check_indices(
    indices: &[usize],
    win_count: usize,
    label: &str,
    id: &str,
) -> Result<(), MultiscaleMambaError> {
    if indices.is_empty() || indices.iter().any(|&i| i >= win_count) {
        return Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidInput,
            label,
            id,
            "窗口索引为空或越界",
        ));
    }
    Ok(())
}

fn test_missing_key(
    id: &str,
    cfg_json: &Value,
    best_params: &NamedTensors,
    bufs: &NamedTensors,
    missing_key: &str,
) -> Result<&'static str, MultiscaleMambaError> {
    let mut bad_params = best_params.clone();
    let mut bad_bufs = bufs.clone();
    let removed_p = bad_params.remove(missing_key).is_some();
    let removed_b = bad_bufs.remove(missing_key).is_some();
    if !removed_p && !removed_b {
        return Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidInput,
            "missing_key",
            id,
            "missing_key 不存在于模型状态字典",
        ));
    }
    let buf_opt = if bufs.is_empty() {
        None
    } else {
        Some(&bad_bufs)
    };
    Ok(
        match rebuild_any_model(id, cfg_json, &bad_params, buf_opt) {
            Ok(_) => "accepted",
            Err(ref e) => err_name(e),
        },
    )
}

pub(crate) fn run_dual_train(
    id: &str,
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, MultiscaleMambaError> {
    ctx.check().map_err(MultiscaleMambaError::from)?;
    let opt_name = require_str(inputs, "optimizer", id).map_err(MultiscaleMambaError::from)?;
    if opt_name != "adam" {
        return Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidConfig,
            "optimizer",
            id,
            "仅支持 adam 优化器",
        ));
    }
    let cfg_json = require_obj_field(inputs, "config", id).map_err(MultiscaleMambaError::from)?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id).map_err(MultiscaleMambaError::from)?;
    let values = parse_f64_vec(inputs, "values", id).map_err(MultiscaleMambaError::from)?;
    let train_end = require_usize(inputs, "train_end", id).map_err(MultiscaleMambaError::from)?;
    let seq_len = require_usize(inputs, "seq_len", id).map_err(MultiscaleMambaError::from)?;
    let pred_len = require_usize(inputs, "pred_len", id).map_err(MultiscaleMambaError::from)?;
    let n_points = require_usize(inputs, "n_points", id).map_err(MultiscaleMambaError::from)?;
    let extra_width =
        require_usize(inputs, "extra_width", id).map_err(MultiscaleMambaError::from)?;
    let extra_weight =
        require_f64(inputs, "extra_weight", id).map_err(MultiscaleMambaError::from)?;
    let train_idx = parse_usize_vec(inputs, "train_idx", id).map_err(MultiscaleMambaError::from)?;
    let val_idx = parse_usize_vec(inputs, "val_idx", id).map_err(MultiscaleMambaError::from)?;
    let test_idx = parse_usize_vec(inputs, "test_idx", id).map_err(MultiscaleMambaError::from)?;
    let epochs = require_usize(inputs, "epochs", id).map_err(MultiscaleMambaError::from)?;
    let batch_size = require_usize(inputs, "batch_size", id).map_err(MultiscaleMambaError::from)?;
    let lr = require_f64(inputs, "lr", id).map_err(MultiscaleMambaError::from)?;
    let missing_key = require_str(inputs, "missing_key", id).map_err(MultiscaleMambaError::from)?;
    if epochs == 0 || batch_size == 0 || !extra_weight.is_finite() {
        return Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidInput,
            "train",
            id,
            "epochs、batch_size 须为正且 extra_weight 须有限",
        ));
    }

    let use_moe = matches!(id, MTWAVEMAMBA_MOE_ID | MTMAMBA_MOE_ID);
    let routing_table = if use_moe {
        Some(parse_routing_table(inputs, id)?)
    } else {
        None
    };

    let (mean, scale, norm) =
        make_norm_series(&values, train_end, id).map_err(MultiscaleMambaError::from)?;
    let mc = multichannel(&norm, n_points.max(extra_width), 0.19);
    let win_count = mc
        .len()
        .checked_sub(seq_len)
        .and_then(|v| v.checked_sub(pred_len))
        .map(|v| v + 1)
        .ok_or_else(|| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidInput,
                "values",
                id,
                "序列长度不足以切窗",
            )
        })?;
    check_indices(&train_idx, win_count, "train_idx", id)?;
    check_indices(&val_idx, win_count, "val_idx", id)?;
    check_indices(&test_idx, win_count, "test_idx", id)?;

    let slice_x = |indices: &[usize]| -> Result<Tensor, MultiscaleMambaError> {
        let cap = checked_mul3(indices.len(), seq_len, n_points, "batch_x", id)?;
        let mut flat = Vec::with_capacity(cap);
        for &i in indices {
            for t in 0..seq_len {
                flat.extend_from_slice(&mc[i + t][..n_points]);
            }
        }
        Tensor::from_vec(flat, (indices.len(), seq_len, n_points), &Device::Cpu)
            .map_err(|e| ms_c_err(id, "batch_x", e))
    };
    let slice_ym = |indices: &[usize]| -> Result<Tensor, MultiscaleMambaError> {
        let cap = checked_mul3(indices.len(), pred_len, n_points, "batch_ym", id)?;
        let mut flat = Vec::with_capacity(cap);
        for &i in indices {
            for t in 0..pred_len {
                flat.extend_from_slice(&mc[i + seq_len + t][..n_points]);
            }
        }
        Tensor::from_vec(flat, (indices.len(), pred_len, n_points), &Device::Cpu)
            .map_err(|e| ms_c_err(id, "batch_ym", e))
    };
    let slice_ye = |indices: &[usize]| -> Result<Tensor, MultiscaleMambaError> {
        let cap = checked_mul3(indices.len(), pred_len, extra_width, "batch_ye", id)?;
        let mut flat = Vec::with_capacity(cap);
        for &i in indices {
            for h in 0..pred_len {
                let row = &mc[i + seq_len + h];
                for c in 0..extra_width {
                    let base = row[c % row.len()] as f64;
                    let delta = 0.15 * (0.37 * ((i + h + c + 1) as f64)).cos();
                    flat.push((base + delta) as f32);
                }
            }
        }
        Tensor::from_vec(flat, (indices.len(), pred_len, extra_width), &Device::Cpu)
            .map_err(|e| ms_c_err(id, "batch_ye", e))
    };

    let init_model = init_any_model(id, cfg_json, &spec, seed)?;
    let bufs = init_model.as_model().f32_buffers()?;
    let buf_opt = if bufs.is_empty() { None } else { Some(&bufs) };
    let init_params = init_model.as_model().named_parameters();
    let init_sha = weights_sha256(&init_params, id)?;
    let mut opt = AdamOptimizer::new(&init_params, lr, id).map_err(MultiscaleMambaError::from)?;

    let forward_dual = |model: &AnyMultiscaleMambaModel,
                        x: &Tensor,
                        step_key: &str,
                        training: bool|
     -> Result<(Tensor, Tensor), MultiscaleMambaError> {
        let rp = routing_table.as_ref().and_then(|m| m.get(step_key));
        match model {
            AnyMultiscaleMambaModel::WaveMamba(m) => match m.forward(x)?.0 {
                WaveMambaOutput::Dual {
                    main_part,
                    extra_out,
                } => Ok((main_part, extra_out)),
                WaveMambaOutput::Single(_) => Err(MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::InvalidConfig,
                    "c_out",
                    id,
                    "WaveMamba 双输出训练需要 dual 配置",
                )),
            },
            AnyMultiscaleMambaModel::MTWaveMamba(m) => {
                let (mp, eo, _) = m.forward(x)?;
                Ok((mp, eo))
            }
            AnyMultiscaleMambaModel::MTWaveMambaMoe(m) => {
                let (mp, eo, _, _, _) = m.forward(x, training, rp)?;
                Ok((mp, eo))
            }
            AnyMultiscaleMambaModel::MtMambaBase(m) => {
                let (mp, eo, _) = m.forward(x)?;
                Ok((mp, eo))
            }
            AnyMultiscaleMambaModel::MtMambaRevin(m) => {
                let (mp, eo, _) = m.forward(x)?;
                Ok((mp, eo))
            }
            AnyMultiscaleMambaModel::MtMambaDwt(m) => {
                let (mp, eo, _) = m.forward(x)?;
                Ok((mp, eo))
            }
            AnyMultiscaleMambaModel::MtMambaMoe(m) => {
                let (mp, eo, _) = m.forward(x, training, rp)?;
                Ok((mp, eo))
            }
            AnyMultiscaleMambaModel::QcMtWaveSme(_) => Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "id",
                id,
                "QCMTWaveSME 请使用 run_qc_train",
            )),
        }
    };

    let mut batch_losses = Vec::new();
    let mut batch_main_losses = Vec::new();
    let mut batch_extra_losses = Vec::new();
    let mut first_main_pred = Value::Null;
    let mut first_extra_pred = Value::Null;
    let mut input_grad = Value::Null;
    let mut first_grad_l2 = Value::Null;
    let mut first_updated_l2 = Value::Null;
    let mut key_updated = Value::Null;
    let mut val_main_maes = Vec::new();
    let mut val_main_rmses = Vec::new();
    let mut val_extra_maes = Vec::new();
    let mut val_extra_rmses = Vec::new();
    let mut val_total_rmses = Vec::new();
    let mut best_score = f64::INFINITY;
    let mut selected_epoch = 1usize;
    let mut best_params = opt.snapshot_map(id).map_err(MultiscaleMambaError::from)?;
    let mut step = 0usize;

    for epoch in 1..=epochs {
        ctx.check().map_err(MultiscaleMambaError::from)?;
        for chunk in train_idx.chunks(batch_size) {
            ctx.check().map_err(MultiscaleMambaError::from)?;
            let step_key = format!("{id}.train.{seed}.s{step}");
            let x_raw = slice_x(chunk)?;
            let ym = slice_ym(chunk)?;
            let ye = slice_ye(chunk)?;
            let x_var = if step == 0 {
                Some(Var::from_tensor(&x_raw).map_err(|e| ms_c_err(id, "x_var", e))?)
            } else {
                None
            };
            let x_in = match &x_var {
                Some(v) => v.as_tensor().clone(),
                None => x_raw,
            };
            let cur = rebuild_any_model(id, cfg_json, &opt.params_map(), buf_opt)?;
            let (mp, eo) = forward_dual(&cur, &x_in, &step_key, true)?;
            let lm = mse_loss(&mp, &ym, id).map_err(MultiscaleMambaError::from)?;
            let le = mse_loss(&eo, &ye, id).map_err(MultiscaleMambaError::from)?;
            let loss = lm
                .add(
                    &le.affine(extra_weight, 0.0)
                        .map_err(|e| ms_c_err(id, "le_s", e))?,
                )
                .map_err(|e| ms_c_err(id, "loss", e))?;
            let loss_val = loss
                .to_scalar::<f32>()
                .map_err(|e| ms_c_err(id, "loss", e))? as f64;
            let lm_val = lm.to_scalar::<f32>().map_err(|e| ms_c_err(id, "lm", e))? as f64;
            let le_val = le.to_scalar::<f32>().map_err(|e| ms_c_err(id, "le", e))? as f64;
            if !loss_val.is_finite() {
                return Err(MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::Tensor,
                    "loss",
                    id,
                    "训练损失出现非有限值",
                ));
            }
            let grads = loss.backward().map_err(|e| ms_c_err(id, "backward", e))?;
            if step == 0 {
                first_main_pred = tensor_to_json(&mp, id, "first_main_pred")
                    .map_err(MultiscaleMambaError::from)?;
                first_extra_pred = tensor_to_json(&eo, id, "first_extra_pred")
                    .map_err(MultiscaleMambaError::from)?;
                if let Some(xv) = &x_var {
                    let ig = grads.get(xv.as_tensor()).ok_or_else(|| {
                        MultiscaleMambaError::new(
                            MultiscaleMambaErrorKind::Tensor,
                            "input_gradient",
                            id,
                            "缺少输入梯度",
                        )
                    })?;
                    input_grad = tensor_to_json(ig, id, "input_gradient")
                        .map_err(MultiscaleMambaError::from)?;
                }
                first_grad_l2 = Value::Object(
                    opt.grad_l2_map(&grads, id)
                        .map_err(MultiscaleMambaError::from)?,
                );
            }
            opt.step(&grads, id).map_err(MultiscaleMambaError::from)?;
            if step == 0 {
                first_updated_l2 =
                    Value::Object(opt.param_l2_map(id).map_err(MultiscaleMambaError::from)?);
                key_updated = Value::Object(key_weights_for(
                    id,
                    &opt.snapshot_map(id).map_err(MultiscaleMambaError::from)?,
                )?);
            }
            batch_losses.push(loss_val);
            batch_main_losses.push(lm_val);
            batch_extra_losses.push(le_val);
            step += 1;
        }
        let vkey = format!("{id}.val.{seed}.e{epoch}");
        let vx = slice_x(&val_idx)?;
        let vym = slice_ym(&val_idx)?;
        let vye = slice_ye(&val_idx)?;
        let v_model = rebuild_any_model(
            id,
            cfg_json,
            &opt.snapshot_map(id).map_err(MultiscaleMambaError::from)?,
            buf_opt,
        )?;
        let (vm, ve) = forward_dual(&v_model, &vx, &vkey, false)?;
        let (mm, mr) = mae_rmse_f64(
            &vm.affine(scale, mean).map_err(|e| ms_c_err(id, "vm", e))?,
            &vym.affine(scale, mean)
                .map_err(|e| ms_c_err(id, "vym", e))?,
            id,
        )
        .map_err(MultiscaleMambaError::from)?;
        let (em, er) = mae_rmse_f64(
            &ve.affine(scale, mean).map_err(|e| ms_c_err(id, "ve", e))?,
            &vye.affine(scale, mean)
                .map_err(|e| ms_c_err(id, "vye", e))?,
            id,
        )
        .map_err(MultiscaleMambaError::from)?;
        let score = mr + extra_weight * er;
        val_main_maes.push(mm);
        val_main_rmses.push(mr);
        val_extra_maes.push(em);
        val_extra_rmses.push(er);
        val_total_rmses.push(score);
        if score < best_score {
            best_score = score;
            selected_epoch = epoch;
            best_params = opt.snapshot_map(id).map_err(MultiscaleMambaError::from)?;
        }
    }

    let best_model = rebuild_any_model(id, cfg_json, &best_params, buf_opt)?;
    let tkey = format!("{id}.test.{seed}");
    let tx = slice_x(&test_idx)?;
    let tym = slice_ym(&test_idx)?;
    let tye = slice_ye(&test_idx)?;
    let (tm, te) = forward_dual(&best_model, &tx, &tkey, false)?;
    let tm_s = tm
        .affine(scale, mean)
        .map_err(|e| ms_c_err(id, "tm_s", e))?;
    let te_s = te
        .affine(scale, mean)
        .map_err(|e| ms_c_err(id, "te_s", e))?;
    let (t_mm, t_mr) = mae_rmse_f64(
        &tm_s,
        &tym.affine(scale, mean)
            .map_err(|e| ms_c_err(id, "tym", e))?,
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let (t_em, t_er) = mae_rmse_f64(
        &te_s,
        &tye.affine(scale, mean)
            .map_err(|e| ms_c_err(id, "tye", e))?,
        id,
    )
    .map_err(MultiscaleMambaError::from)?;

    let blob = best_model.encode_safetensors()?;
    let reloaded = AnyMultiscaleMambaModel::decode_from_safetensors(id, cfg_json, &blob)?;
    let (rm, re_) = forward_dual(&reloaded, &tx, &tkey, false)?;
    let rm_s = rm
        .affine(scale, mean)
        .map_err(|e| ms_c_err(id, "rm_s", e))?;
    let re_s = re_
        .affine(scale, mean)
        .map_err(|e| ms_c_err(id, "re_s", e))?;
    let missing_err = test_missing_key(id, cfg_json, &best_params, &bufs, missing_key)?;

    Ok(json!({
        "mean": mean,
        "scale": scale,
        "initial_weights_sha256": init_sha,
        "batch_losses": batch_losses,
        "batch_main_losses": batch_main_losses,
        "batch_extra_losses": batch_extra_losses,
        "first_main_pred": first_main_pred,
        "first_extra_pred": first_extra_pred,
        "input_gradient": input_grad,
        "first_grad_l2": first_grad_l2,
        "first_updated_l2": first_updated_l2,
        "key_updated_weights": key_updated,
        "selected_epoch": selected_epoch,
        "val_main_maes": val_main_maes,
        "val_main_rmses": val_main_rmses,
        "val_extra_maes": val_extra_maes,
        "val_extra_rmses": val_extra_rmses,
        "val_total_rmses": val_total_rmses,
        "test_main_pred": tensor_to_json(&tm_s, id, "test_main_pred").map_err(MultiscaleMambaError::from)?,
        "test_extra_pred": tensor_to_json(&te_s, id, "test_extra_pred").map_err(MultiscaleMambaError::from)?,
        "test_main_mae": t_mm,
        "test_main_rmse": t_mr,
        "test_extra_mae": t_em,
        "test_extra_rmse": t_er,
        "reloaded_test_main_pred": tensor_to_json(&rm_s, id, "reloaded_test_main_pred").map_err(MultiscaleMambaError::from)?,
        "reloaded_test_extra_pred": tensor_to_json(&re_s, id, "reloaded_test_extra_pred").map_err(MultiscaleMambaError::from)?,
        "missing_key_error": missing_err,
    }))
}

pub(crate) fn masked_mse(
    pred: &Tensor,
    target: &Tensor,
    mask: &Tensor,
    origin: &str,
) -> Result<Tensor, MultiscaleMambaError> {
    let denom = mask
        .sum_all()
        .map_err(|e| ms_c_err(origin, "mask_sum", e))?
        .to_scalar::<f32>()
        .map_err(|e| ms_c_err(origin, "mask_sum", e))? as f64;
    if denom <= 0.0 {
        return pred
            .sum_all()
            .and_then(|s| s.affine(0.0, 0.0))
            .map_err(|e| ms_c_err(origin, "zero_mse", e));
    }
    pred.sub(target)
        .and_then(|d| d.sqr())
        .and_then(|s| s.mul(mask))
        .and_then(|m| m.sum_all())
        .and_then(|tot| tot.affine(1.0 / denom, 0.0))
        .map_err(|e| ms_c_err(origin, "masked_mse", e))
}

fn masked_mae_rmse(
    pred: &Tensor,
    target: &Tensor,
    mask: &Tensor,
    origin: &str,
) -> Result<(f64, f64), MultiscaleMambaError> {
    let p = pred
        .detach()
        .contiguous()
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| ms_c_err(origin, "p", e))?;
    let y = target
        .detach()
        .contiguous()
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| ms_c_err(origin, "y", e))?;
    let m = mask
        .detach()
        .contiguous()
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| ms_c_err(origin, "m", e))?;
    if p.len() != y.len() || p.len() != m.len() {
        return Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidInput,
            "mask",
            origin,
            "掩码指标元素数不一致",
        ));
    }
    let denom: f64 = m.iter().map(|&v| v as f64).sum();
    if denom <= 0.0 {
        return Ok((0.0, 0.0));
    }
    let mut abs_sum = 0.0_f64;
    let mut sq_sum = 0.0_f64;
    for i in 0..p.len() {
        let d = ((p[i] as f64) - (y[i] as f64)) * (m[i] as f64);
        abs_sum += d.abs();
        sq_sum += d * d;
    }
    Ok((abs_sum / denom, (sq_sum / denom).sqrt()))
}

pub(crate) fn run_qc_train(
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, MultiscaleMambaError> {
    ctx.check().map_err(MultiscaleMambaError::from)?;
    let id = QC_MTWAVE_SME_ID;
    let opt_name = require_str(inputs, "optimizer", id).map_err(MultiscaleMambaError::from)?;
    if opt_name != "adam" {
        return Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidConfig,
            "optimizer",
            id,
            "仅支持 adam 优化器",
        ));
    }
    let cfg_json = require_obj_field(inputs, "config", id).map_err(MultiscaleMambaError::from)?;
    let cfg: QcMtWaveSmeConfig =
        serde_json::from_value(cfg_json.clone()).map_err(|_| cfg_err(id))?;
    cfg.validate()?;
    let spec = parse_init_spec(inputs, id)?;
    let seed = require_u64(inputs, "init_seed", id).map_err(MultiscaleMambaError::from)?;
    let values = parse_f64_vec(inputs, "values", id).map_err(MultiscaleMambaError::from)?;
    let train_end = require_usize(inputs, "train_end", id).map_err(MultiscaleMambaError::from)?;
    let seq_len = require_usize(inputs, "seq_len", id).map_err(MultiscaleMambaError::from)?;
    let pred_len = require_usize(inputs, "pred_len", id).map_err(MultiscaleMambaError::from)?;
    let label_len = require_usize(inputs, "label_len", id).map_err(MultiscaleMambaError::from)?;
    let n_vars = require_usize(inputs, "n_vars", id).map_err(MultiscaleMambaError::from)?;
    let d_lf = require_usize(inputs, "d_lf", id).map_err(MultiscaleMambaError::from)?;
    let alpha_quality =
        require_f64(inputs, "alpha_quality", id).map_err(MultiscaleMambaError::from)?;
    let lambda_moe_balance =
        require_f64(inputs, "lambda_moe_balance", id).map_err(MultiscaleMambaError::from)?;
    let train_idx = parse_usize_vec(inputs, "train_idx", id).map_err(MultiscaleMambaError::from)?;
    let val_idx = parse_usize_vec(inputs, "val_idx", id).map_err(MultiscaleMambaError::from)?;
    let test_idx = parse_usize_vec(inputs, "test_idx", id).map_err(MultiscaleMambaError::from)?;
    let epochs = require_usize(inputs, "epochs", id).map_err(MultiscaleMambaError::from)?;
    let batch_size = require_usize(inputs, "batch_size", id).map_err(MultiscaleMambaError::from)?;
    let lr = require_f64(inputs, "lr", id).map_err(MultiscaleMambaError::from)?;
    let missing_key = require_str(inputs, "missing_key", id).map_err(MultiscaleMambaError::from)?;
    let out_len = label_len.checked_add(pred_len).ok_or_else(|| {
        MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidConfig,
            "out_len",
            id,
            "label_len + pred_len 溢出",
        )
    })?;
    validate_quality_gate(cfg.quality_task_enabled, alpha_quality, id)?;
    if epochs == 0 || batch_size == 0 || !lambda_moe_balance.is_finite() {
        return Err(MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidInput,
            "train",
            id,
            "训练超参非法",
        ));
    }

    let (mean, scale, norm) =
        make_norm_series(&values, train_end, id).map_err(MultiscaleMambaError::from)?;
    let mc = multichannel(&norm, n_vars, 0.29);
    let win_count = mc
        .len()
        .checked_sub(seq_len)
        .and_then(|v| v.checked_sub(out_len))
        .map(|v| v + 1)
        .ok_or_else(|| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidInput,
                "values",
                id,
                "序列长度不足以切窗",
            )
        })?;
    check_indices(&train_idx, win_count, "train_idx", id)?;
    check_indices(&val_idx, win_count, "val_idx", id)?;
    check_indices(&test_idx, win_count, "test_idx", id)?;

    let lfs_all: Vec<Vec<f32>> = (0..win_count)
        .map(|i| build_lf_from_window(&mc[i..i + seq_len], d_lf))
        .collect();
    let q_targets_all: Vec<Vec<f32>> = (0..win_count)
        .map(|i| {
            let s_off = (i % 3) as f64;
            (0..pred_len)
                .map(|h| {
                    let v = 0.25
                        + 0.3 * (0.41 * ((i + h + 1) as f64) + 0.13 * s_off).sin()
                        + 0.1 * (mc[i + seq_len + label_len + h][0] as f64);
                    v as f32
                })
                .collect()
        })
        .collect();
    let q_masks_all: Vec<Vec<f32>> = (0..win_count)
        .map(|i| {
            (0..pred_len)
                .map(|h| if (i + h) % 3 != 0 { 1.0 } else { 0.0 })
                .collect()
        })
        .collect();

    let batch = |indices: &[usize]| -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor), MultiscaleMambaError> {
        let mut xf = Vec::with_capacity(checked_mul3(indices.len(), seq_len, n_vars, "xf", id)?);
        let mut xlf = Vec::with_capacity(checked_mul2(indices.len(), d_lf, "xlf", id)?);
        let mut ym = Vec::with_capacity(checked_mul3(indices.len(), out_len, n_vars, "ym", id)?);
        let q_cap = checked_mul2(indices.len(), pred_len, "yq", id)?;
        let mut yq = Vec::with_capacity(q_cap);
        let mut qm = Vec::with_capacity(q_cap);
        for &i in indices {
            for t in 0..seq_len {
                xf.extend_from_slice(&mc[i + t][..n_vars]);
            }
            xlf.extend_from_slice(&lfs_all[i]);
            for t in 0..out_len {
                ym.extend_from_slice(&mc[i + seq_len + t][..n_vars]);
            }
            yq.extend_from_slice(&q_targets_all[i]);
            qm.extend_from_slice(&q_masks_all[i]);
        }
        Ok((
            Tensor::from_vec(xf, (indices.len(), seq_len, n_vars), &Device::Cpu)
                .map_err(|e| ms_c_err(id, "xf", e))?,
            Tensor::from_vec(xlf, (indices.len(), d_lf), &Device::Cpu)
                .map_err(|e| ms_c_err(id, "xlf", e))?,
            Tensor::from_vec(ym, (indices.len(), out_len, n_vars), &Device::Cpu)
                .map_err(|e| ms_c_err(id, "ym", e))?,
            Tensor::from_vec(yq, (indices.len(), pred_len, 1), &Device::Cpu)
                .map_err(|e| ms_c_err(id, "yq", e))?,
            Tensor::from_vec(qm, (indices.len(), pred_len, 1), &Device::Cpu)
                .map_err(|e| ms_c_err(id, "qm", e))?,
        ))
    };

    let init_model = QcMtWaveSme::init(cfg.clone(), &spec, seed)?;
    let bufs = init_model.f32_buffers()?;
    let buf_opt = if bufs.is_empty() { None } else { Some(&bufs) };
    let init_params = init_model.named_parameters();
    let init_sha = weights_sha256(&init_params, id)?;
    let mut opt = AdamOptimizer::new(&init_params, lr, id).map_err(MultiscaleMambaError::from)?;

    let mut batch_losses = Vec::new();
    let mut batch_main_losses = Vec::new();
    let mut batch_quality_losses = Vec::new();
    let mut batch_balance_losses = Vec::new();
    let mut first_main_pred = Value::Null;
    let mut first_quality_pred = Value::Null;
    let mut ig_json = Value::Null;
    let mut lfig_json = Value::Null;
    let mut first_grad_l2 = Value::Null;
    let mut first_updated_l2 = Value::Null;
    let mut key_updated = Value::Null;
    let mut val_main_maes = Vec::new();
    let mut val_main_rmses = Vec::new();
    let mut val_q_maes = Vec::new();
    let mut val_q_rmses = Vec::new();
    let mut val_total_rmses = Vec::new();
    let mut best_score = f64::INFINITY;
    let mut selected_epoch = 1usize;
    let mut best_params = opt.snapshot_map(id).map_err(MultiscaleMambaError::from)?;
    let mut step = 0usize;

    for epoch in 1..=epochs {
        ctx.check().map_err(MultiscaleMambaError::from)?;
        for chunk in train_idx.chunks(batch_size) {
            ctx.check().map_err(MultiscaleMambaError::from)?;
            let (xf_raw, xlf_raw, ym, yq, qm) = batch(chunk)?;
            let (xf_var, xlf_var) = if step == 0 {
                (
                    Some(Var::from_tensor(&xf_raw).map_err(|e| ms_c_err(id, "xf_v", e))?),
                    Some(Var::from_tensor(&xlf_raw).map_err(|e| ms_c_err(id, "xlf_v", e))?),
                )
            } else {
                (None, None)
            };
            let xf_in = xf_var.as_ref().map_or(xf_raw, |v| v.as_tensor().clone());
            let xlf_in = xlf_var.as_ref().map_or(xlf_raw, |v| v.as_tensor().clone());
            let cur = QcMtWaveSme::from_state(cfg.clone(), &opt.params_map(), buf_opt)?;
            let out = cur.forward(&xf_in, &xlf_in)?;
            let qp = out.quality_pred.ok_or_else(|| {
                MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::InvalidConfig,
                    "quality_pred",
                    id,
                    "质量输出缺失",
                )
            })?;
            let bal = out
                .srsme_aux
                .ok_or_else(|| {
                    MultiscaleMambaError::new(
                        MultiscaleMambaErrorKind::InvalidConfig,
                        "srsme_aux",
                        id,
                        "SRSME 辅助输出缺失",
                    )
                })?
                .moe_balance_loss;
            let lm = mse_loss(&out.main_output, &ym, id).map_err(MultiscaleMambaError::from)?;
            let lq = masked_mse(&qp, &yq, &qm, id)?;
            let loss = lm
                .add(
                    &lq.affine(alpha_quality, 0.0)
                        .map_err(|e| ms_c_err(id, "lq_s", e))?,
                )
                .and_then(|s| s.add(&bal.affine(lambda_moe_balance, 0.0)?))
                .map_err(|e| ms_c_err(id, "loss", e))?;
            let loss_val = loss
                .to_scalar::<f32>()
                .map_err(|e| ms_c_err(id, "loss", e))? as f64;
            let lm_val = lm.to_scalar::<f32>().map_err(|e| ms_c_err(id, "lm", e))? as f64;
            let lq_val = lq.to_scalar::<f32>().map_err(|e| ms_c_err(id, "lq", e))? as f64;
            let bal_val = bal.to_scalar::<f32>().map_err(|e| ms_c_err(id, "bal", e))? as f64;
            if !loss_val.is_finite() {
                return Err(MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::Tensor,
                    "loss",
                    id,
                    "训练损失出现非有限值",
                ));
            }
            let grads = loss.backward().map_err(|e| ms_c_err(id, "backward", e))?;
            if step == 0 {
                first_main_pred = tensor_to_json(&out.main_output, id, "first_main_pred")
                    .map_err(MultiscaleMambaError::from)?;
                first_quality_pred = tensor_to_json(&qp, id, "first_quality_pred")
                    .map_err(MultiscaleMambaError::from)?;
                if let (Some(xv), Some(lfv)) = (&xf_var, &xlf_var) {
                    let ig = grads.get(xv.as_tensor()).ok_or_else(|| {
                        MultiscaleMambaError::new(
                            MultiscaleMambaErrorKind::Tensor,
                            "input_gradient",
                            id,
                            "缺少主输入梯度",
                        )
                    })?;
                    let lfig = grads.get(lfv.as_tensor()).ok_or_else(|| {
                        MultiscaleMambaError::new(
                            MultiscaleMambaErrorKind::Tensor,
                            "lf_input_gradient",
                            id,
                            "缺少低频输入梯度",
                        )
                    })?;
                    ig_json = tensor_to_json(ig, id, "input_gradient")
                        .map_err(MultiscaleMambaError::from)?;
                    lfig_json = tensor_to_json(lfig, id, "lf_input_gradient")
                        .map_err(MultiscaleMambaError::from)?;
                }
                first_grad_l2 = Value::Object(
                    opt.grad_l2_map(&grads, id)
                        .map_err(MultiscaleMambaError::from)?,
                );
            }
            opt.step(&grads, id).map_err(MultiscaleMambaError::from)?;
            if step == 0 {
                first_updated_l2 =
                    Value::Object(opt.param_l2_map(id).map_err(MultiscaleMambaError::from)?);
                key_updated = Value::Object(key_weights_for(
                    id,
                    &opt.snapshot_map(id).map_err(MultiscaleMambaError::from)?,
                )?);
            }
            batch_losses.push(loss_val);
            batch_main_losses.push(lm_val);
            batch_quality_losses.push(lq_val);
            batch_balance_losses.push(bal_val);
            step += 1;
        }
        let (vx, vlf, vym, vyq, vqm) = batch(&val_idx)?;
        let v_model = QcMtWaveSme::from_state(
            cfg.clone(),
            &opt.snapshot_map(id).map_err(MultiscaleMambaError::from)?,
            buf_opt,
        )?;
        let vo = v_model.forward(&vx, &vlf)?;
        let vq = vo.quality_pred.ok_or_else(|| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "quality_pred",
                id,
                "验证质量输出缺失",
            )
        })?;
        let (mm, mr) = mae_rmse_f64(
            &vo.main_output
                .affine(scale, mean)
                .map_err(|e| ms_c_err(id, "vm", e))?,
            &vym.affine(scale, mean)
                .map_err(|e| ms_c_err(id, "vym", e))?,
            id,
        )
        .map_err(MultiscaleMambaError::from)?;
        let (qm_mae, qm_rmse) = masked_mae_rmse(
            &vq.affine(scale, mean).map_err(|e| ms_c_err(id, "vq", e))?,
            &vyq.affine(scale, mean)
                .map_err(|e| ms_c_err(id, "vyq", e))?,
            &vqm,
            id,
        )?;
        let score = mr + alpha_quality * qm_rmse;
        val_main_maes.push(mm);
        val_main_rmses.push(mr);
        val_q_maes.push(qm_mae);
        val_q_rmses.push(qm_rmse);
        val_total_rmses.push(score);
        if score < best_score {
            best_score = score;
            selected_epoch = epoch;
            best_params = opt.snapshot_map(id).map_err(MultiscaleMambaError::from)?;
        }
    }

    let best_model = QcMtWaveSme::from_state(cfg.clone(), &best_params, buf_opt)?;
    let (tx, tlf, tym, tyq, tqm) = batch(&test_idx)?;
    let to = best_model.forward(&tx, &tlf)?;
    let tq = to.quality_pred.ok_or_else(|| {
        MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::InvalidConfig,
            "quality_pred",
            id,
            "测试质量输出缺失",
        )
    })?;
    let tm_s = to
        .main_output
        .affine(scale, mean)
        .map_err(|e| ms_c_err(id, "tm_s", e))?;
    let tq_s = tq
        .affine(scale, mean)
        .map_err(|e| ms_c_err(id, "tq_s", e))?;
    let (t_mm, t_mr) = mae_rmse_f64(
        &tm_s,
        &tym.affine(scale, mean)
            .map_err(|e| ms_c_err(id, "tym", e))?,
        id,
    )
    .map_err(MultiscaleMambaError::from)?;
    let (t_qm, t_qr) = masked_mae_rmse(
        &tq_s,
        &tyq.affine(scale, mean)
            .map_err(|e| ms_c_err(id, "tyq", e))?,
        &tqm,
        id,
    )?;

    let wrapped = AnyMultiscaleMambaModel::QcMtWaveSme(best_model);
    let blob = wrapped.encode_safetensors()?;
    let reloaded = AnyMultiscaleMambaModel::decode_from_safetensors(id, cfg_json, &blob)?;
    let (rm_s, rq_s) = match reloaded {
        AnyMultiscaleMambaModel::QcMtWaveSme(m) => {
            let ro = m.forward(&tx, &tlf)?;
            let rq = ro.quality_pred.ok_or_else(|| {
                MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::InvalidConfig,
                    "quality_pred",
                    id,
                    "重载质量输出缺失",
                )
            })?;
            (
                ro.main_output
                    .affine(scale, mean)
                    .map_err(|e| ms_c_err(id, "rm_s", e))?,
                rq.affine(scale, mean)
                    .map_err(|e| ms_c_err(id, "rq_s", e))?,
            )
        }
        _ => {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "id",
                id,
                "重载模型类型不符",
            ));
        }
    };
    let missing_err = test_missing_key(id, cfg_json, &best_params, &bufs, missing_key)?;

    Ok(json!({
        "mean": mean,
        "scale": scale,
        "initial_weights_sha256": init_sha,
        "batch_losses": batch_losses,
        "batch_main_losses": batch_main_losses,
        "batch_quality_losses": batch_quality_losses,
        "batch_balance_losses": batch_balance_losses,
        "first_main_pred": first_main_pred,
        "first_quality_pred": first_quality_pred,
        "input_gradient": ig_json,
        "lf_input_gradient": lfig_json,
        "first_grad_l2": first_grad_l2,
        "first_updated_l2": first_updated_l2,
        "key_updated_weights": key_updated,
        "selected_epoch": selected_epoch,
        "val_main_maes": val_main_maes,
        "val_main_rmses": val_main_rmses,
        "val_quality_maes": val_q_maes,
        "val_quality_rmses": val_q_rmses,
        "val_total_rmses": val_total_rmses,
        "test_main_pred": tensor_to_json(&tm_s, id, "test_main_pred").map_err(MultiscaleMambaError::from)?,
        "test_quality_pred": tensor_to_json(&tq_s, id, "test_quality_pred").map_err(MultiscaleMambaError::from)?,
        "test_main_mae": t_mm,
        "test_main_rmse": t_mr,
        "test_quality_mae": t_qm,
        "test_quality_rmse": t_qr,
        "reloaded_test_main_pred": tensor_to_json(&rm_s, id, "reloaded_test_main_pred").map_err(MultiscaleMambaError::from)?,
        "reloaded_test_quality_pred": tensor_to_json(&rq_s, id, "reloaded_test_quality_pred").map_err(MultiscaleMambaError::from)?,
        "missing_key_error": missing_err,
    }))
}
