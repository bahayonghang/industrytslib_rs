//! `LFCondTimeMixerWorld`（#25，4.0.1-cpu-8，`mamba_ssm_used=false`）参考分支运行器与原生 Adam 训练器。

use candle_core::{DType, Device, Tensor, Var};
use its_core::RunContext;
use its_models::graph_lf_world::lfcond_shared::LfInputMode;
use its_models::graph_lf_world::lfcond_timemixer::{
    LfCondTimeMixerWorld, LfCondTimeMixerWorldConfig,
};
use its_models::graph_lf_world::{
    GraphLfWorldError, GraphLfWorldErrorKind, GraphLfWorldModel, LFCOND_TIMEMIXER_WORLD_ID,
    NamedTensors,
};
use serde_json::{Map, Value, json};

use crate::graph_lf_world::lfcond_patchtst::NamedAdam;
use crate::graph_lf_world::{
    build_lf_from_window, build_lf_seq_from_window, build_timef_marks_tensor, build_windows,
    glw_c_err, parse_init_spec,
};
use crate::mamba::{
    mae_rmse_f64, make_norm_series, mse_loss, parse_f32_tensor, parse_f64_vec, parse_usize_vec,
    require_f64, require_obj_field, require_str, require_u64, require_usize, tensor_all_finite,
    tensor_to_json,
};

const ID: &str = LFCOND_TIMEMIXER_WORLD_ID;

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

fn max_abs_diff(a: &Tensor, b: &Tensor, field: &str) -> Result<f32, GraphLfWorldError> {
    let vals = a
        .sub(b)
        .and_then(|d| d.abs())
        .and_then(|d| d.flatten_all())
        .and_then(|d| d.to_vec1::<f32>())
        .map_err(|e| glw_c_err(ID, field, e))?;
    Ok(vals.into_iter().fold(0.0_f32, f32::max))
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

fn parse_config(raw: &Value) -> Result<LfCondTimeMixerWorldConfig, GraphLfWorldError> {
    let cfg: LfCondTimeMixerWorldConfig = serde_json::from_value(raw.clone()).map_err(|_| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidConfig,
            "config",
            ID,
            "LFCondTimeMixerWorld 配置字段非法或含未知字段",
        )
    })?;
    cfg.validate()?;
    Ok(cfg)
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
            ID,
            "窗口索引为空或越界",
        ));
    }
    Ok(())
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
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                field,
                ID,
                "窗口索引越界",
            )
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
        let cap = indices
            .len()
            .checked_mul(seq_len)
            .and_then(|v| v.checked_mul(d_lf))
            .ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    "lf_seq",
                    ID,
                    "低频序列张量元素数溢出",
                )
            })?;
        let mut flat = Vec::with_capacity(cap);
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
        let cap = indices.len().checked_mul(d_lf).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "lf_vec",
                ID,
                "低频向量张量元素数溢出",
            )
        })?;
        let mut flat = Vec::with_capacity(cap);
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
    let cap = indices.len().checked_mul(pred_len).ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "ys_qual",
            ID,
            "质量目标张量元素数溢出",
        )
    })?;
    let mut flat = Vec::with_capacity(cap);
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

fn slice_marks(marks_all: &Tensor, indices: &[usize]) -> Result<Tensor, GraphLfWorldError> {
    let idx_u32: Vec<u32> = indices
        .iter()
        .map(|&i| {
            u32::try_from(i).map_err(|_| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    "marks",
                    ID,
                    "时间标记索引超出范围",
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let idx = Tensor::from_vec(idx_u32, (indices.len(),), &Device::Cpu)
        .map_err(|e| glw_c_err(ID, "marks_idx", e))?;
    marks_all
        .index_select(&idx, 0)
        .map_err(|e| glw_c_err(ID, "marks_select", e))
}

fn snapshot_tensors(map: &NamedTensors) -> Result<NamedTensors, GraphLfWorldError> {
    let mut out = NamedTensors::new();
    for (k, t) in map {
        out.insert(
            k.clone(),
            t.detach().copy().map_err(|e| glw_c_err(ID, k, e))?,
        );
    }
    Ok(out)
}

fn key_updated_weights(params: &NamedTensors) -> Result<Map<String, Value>, GraphLfWorldError> {
    const WANT: [&str; 4] = [
        "lf_feature_modulation.mlp.2.weight",
        "quality_head.center_proj.weight",
        "output_projection.weight",
        "backbone.projection_layer.weight",
    ];
    let mut out = Map::new();
    for k in WANT {
        let t = params.get(k).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                k,
                ID,
                "缺少 LFCondTimeMixerWorld 关键权重",
            )
        })?;
        out.insert(
            k.to_owned(),
            tensor_to_json(t, ID, k).map_err(GraphLfWorldError::from)?,
        );
    }
    Ok(out)
}

fn run_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    let cfg_nm =
        parse_config(require_obj_field(inputs, "config", ID).map_err(GraphLfWorldError::from)?)?;
    let cfg_mod = parse_config(
        require_obj_field(inputs, "config_mod", ID).map_err(GraphLfWorldError::from)?,
    )?;
    let spec = parse_init_spec(inputs, ID)?;
    let seed = require_u64(inputs, "init_seed", ID).map_err(GraphLfWorldError::from)?;

    let x_t = parse_f32_tensor(
        require_obj_field(inputs, "x", ID).map_err(GraphLfWorldError::from)?,
        "x",
        ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let lf1_t = parse_f32_tensor(
        require_obj_field(inputs, "x_lf", ID).map_err(GraphLfWorldError::from)?,
        "x_lf",
        ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let lf2_t = parse_f32_tensor(
        require_obj_field(inputs, "x_lf_perturbed", ID).map_err(GraphLfWorldError::from)?,
        "x_lf_perturbed",
        ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let mk_t = parse_f32_tensor(
        require_obj_field(inputs, "x_mark_enc", ID).map_err(GraphLfWorldError::from)?,
        "x_mark_enc",
        ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let md_t = parse_f32_tensor(
        require_obj_field(inputs, "x_mark_dec", ID).map_err(GraphLfWorldError::from)?,
        "x_mark_dec",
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

    let batch_sz = x_t.dim(0).map_err(|e| glw_c_err(ID, "x.batch", e))?;
    let dec_len = cfg_nm.eff_label_len() + cfg_nm.pred_len;
    let dec_z = Tensor::zeros(
        (batch_sz, dec_len, cfg_nm.n_points),
        DType::F32,
        &Device::Cpu,
    )
    .map_err(|e| glw_c_err(ID, "dec_z", e))?;
    let dec_ones = dec_z
        .ones_like()
        .map_err(|e| glw_c_err(ID, "dec_ones", e))?;
    let md_ones = md_t.ones_like().map_err(|e| glw_c_err(ID, "md_ones", e))?;

    let m_nm = LfCondTimeMixerWorld::init(cfg_nm.clone(), &spec, seed)?;
    let aligned_mk = m_nm.align_time_marks(&mk_t)?;
    let aligned_md = m_nm.align_time_marks(&md_t)?;
    let aligned_mark_width = aligned_mk
        .dim(2)
        .map_err(|e| glw_c_err(ID, "aligned_mark_width", e))?;
    let aligned_dec_width = aligned_md
        .dim(2)
        .map_err(|e| glw_c_err(ID, "aligned_dec_width", e))?;
    if aligned_mark_width != aligned_dec_width {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            "aligned_mark_width",
            ID,
            "编码与解码时间标记对齐后宽度不一致",
        ));
    }

    let (mp_nm, md_nm, qp_nm) =
        m_nm.forward(&x_t, &lf1_t, Some(&mk_t), Some(&dec_z), Some(&md_t))?;
    let (mp_nm2, md_nm2, qp_nm2) =
        m_nm.forward(&x_t, &lf2_t, Some(&mk_t), Some(&dec_z), Some(&md_t))?;
    let (mp_d, md_d, qp_d) =
        m_nm.forward(&x_t, &lf1_t, Some(&mk_t), Some(&dec_ones), Some(&md_ones))?;
    let (cmp_p, cmp_d, cmp_q) = m_nm.forward(
        &const_t,
        &const_lf_t,
        Some(&mk_t),
        Some(&dec_z),
        Some(&md_t),
    )?;

    let main_inv = max_abs_diff(&mp_nm, &mp_nm2, "mp_nm")? == 0.0
        && max_abs_diff(&md_nm, &md_nm2, "md_nm")? == 0.0;
    let q_sens = max_abs_diff(&qp_nm, &qp_nm2, "qp_nm")? > 1e-4;
    let dec_inv = max_abs_diff(&mp_nm, &mp_d, "mp_dec")? == 0.0
        && max_abs_diff(&md_nm, &md_d, "md_dec")? == 0.0
        && max_abs_diff(&qp_nm, &qp_d, "qp_dec")? == 0.0;

    let m_mod = LfCondTimeMixerWorld::init(cfg_mod.clone(), &spec, seed)?;
    let (mp_m1, md_m1, qp_m1) =
        m_mod.forward(&x_t, &lf1_t, Some(&mk_t), Some(&dec_z), Some(&md_t))?;
    let (mp_m2, md_m2, qp_m2) =
        m_mod.forward(&x_t, &lf2_t, Some(&mk_t), Some(&dec_z), Some(&md_t))?;
    let main_sens = max_abs_diff(&mp_m1, &mp_m2, "mp_m")? > 1e-4
        && max_abs_diff(&md_m1, &md_m2, "md_m")? > 1e-4
        && max_abs_diff(&qp_m1, &qp_m2, "qp_m")? > 1e-4;

    // 零初始化 FiLM 恒等性
    let mut m_z = LfCondTimeMixerWorld::init(cfg_mod.clone(), &spec, seed)?;
    if let Some(film) = m_z.lf_feature_modulation.as_mut() {
        film.zero_init_final(ID)?;
    }
    let probe_h = gen_f32_array(
        seed,
        &format!("{ID}.probe"),
        &[batch_sz, cfg_mod.pred_len, cfg_mod.n_points],
        0.1,
        0.5,
    )?;
    let lf_ctx = m_z.encode_lf_context(&lf1_t, batch_sz)?;
    let film_out = m_z.apply_lf_feature_modulation(&probe_h, &lf_ctx)?;
    let film_zero_id = max_abs_diff(&film_out, &probe_h, "film_zero")? == 0.0;

    // 反向可达性（x_fast 与 x_lf 均须获得有限且非零梯度）
    let xr = Var::from_tensor(&x_t).map_err(|e| glw_c_err(ID, "xr", e))?;
    let lfr = Var::from_tensor(&lf1_t).map_err(|e| glw_c_err(ID, "lfr", e))?;
    let (bp, bd, bq) = m_mod.forward(
        xr.as_tensor(),
        lfr.as_tensor(),
        Some(&mk_t),
        Some(&dec_z),
        Some(&md_t),
    )?;
    let grads = bp
        .sum_all()
        .and_then(|s| s.add(&bd.sum_all()?))
        .and_then(|s| s.add(&bq.sum_all()?))
        .and_then(|l| l.backward())
        .map_err(|e| glw_c_err(ID, "bwd", e))?;
    let bwd_ok = match (grads.get(xr.as_tensor()), grads.get(lfr.as_tensor())) {
        (Some(xg), Some(lfg)) => {
            tensor_all_finite(xg, ID, "x_grad").map_err(GraphLfWorldError::from)?
                && abs_sum_f64(xg, "x_grad")? > 0.0
                && tensor_all_finite(lfg, ID, "lf_grad").map_err(GraphLfWorldError::from)?
                && abs_sum_f64(lfg, "lf_grad")? > 0.0
        }
        _ => false,
    };

    let const_all_finite = tensor_all_finite(&cmp_p, ID, "const_main_part")
        .map_err(GraphLfWorldError::from)?
        && tensor_all_finite(&cmp_d, ID, "const_main_pred").map_err(GraphLfWorldError::from)?
        && tensor_all_finite(&cmp_q, ID, "const_quality_pred").map_err(GraphLfWorldError::from)?;

    Ok(json!({
        "compute_layer": "native_pytorch_cpu",
        "cuda_fast_path_used": false,
        "mamba_ssm_used": false,
        "input_backward": "ok",
        "backward_reachable": bwd_ok,
        "const_all_finite": const_all_finite,
        "aligned_mark_width": aligned_mark_width,
        "main_part_nomod": tensor_to_json(&mp_nm, ID, "main_part_nomod").map_err(GraphLfWorldError::from)?,
        "main_pred_nomod": tensor_to_json(&md_nm, ID, "main_pred_nomod").map_err(GraphLfWorldError::from)?,
        "quality_pred_nomod": tensor_to_json(&qp_nm, ID, "quality_pred_nomod").map_err(GraphLfWorldError::from)?,
        "main_lf_invariant_when_no_mod": main_inv,
        "quality_lf_sensitive": q_sens,
        "main_part_mod": tensor_to_json(&mp_m1, ID, "main_part_mod").map_err(GraphLfWorldError::from)?,
        "main_pred_mod": tensor_to_json(&md_m1, ID, "main_pred_mod").map_err(GraphLfWorldError::from)?,
        "quality_pred_mod": tensor_to_json(&qp_m1, ID, "quality_pred_mod").map_err(GraphLfWorldError::from)?,
        "main_part_mod_lf2": tensor_to_json(&mp_m2, ID, "main_part_mod_lf2").map_err(GraphLfWorldError::from)?,
        "main_pred_mod_lf2": tensor_to_json(&md_m2, ID, "main_pred_mod_lf2").map_err(GraphLfWorldError::from)?,
        "quality_pred_mod_lf2": tensor_to_json(&qp_m2, ID, "quality_pred_mod_lf2").map_err(GraphLfWorldError::from)?,
        "main_lf_sensitive_when_mod": main_sens,
        "film_zero_init_identity": film_zero_id,
        "x_dec_mark_invariant": dec_inv,
        "const_main_part": tensor_to_json(&cmp_p, ID, "const_main_part").map_err(GraphLfWorldError::from)?,
        "const_main_pred": tensor_to_json(&cmp_d, ID, "const_main_pred").map_err(GraphLfWorldError::from)?,
        "const_quality_pred": tensor_to_json(&cmp_q, ID, "const_quality_pred").map_err(GraphLfWorldError::from)?,
    }))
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
    let cfg =
        parse_config(require_obj_field(inputs, "config", ID).map_err(GraphLfWorldError::from)?)?;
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

    let (mean, scale, norm) =
        make_norm_series(&values, train_end, ID).map_err(GraphLfWorldError::from)?;
    let (xs, ys_full) = build_windows(&norm, cfg.seq_len, cfg.pred_len, cfg.n_points, win_offset);
    check_indices(&train_idx, xs.len(), "train_idx")?;
    check_indices(&val_idx, xs.len(), "val_idx")?;
    check_indices(&test_idx, xs.len(), "test_idx")?;

    let is_seq = cfg.lf_input_mode == LfInputMode::Sequence;
    let marks_all = build_timef_marks_tensor(xs.len(), cfg.seq_len, 5, 0.15, ID)?;
    let dec_len = cfg.eff_label_len() + cfg.pred_len;

    let mut model = LfCondTimeMixerWorld::init(cfg.clone(), &spec, seed)?;
    let init_params = model.named_parameters();
    let init_sha = model.weights_sha256()?;
    let mut opt = NamedAdam::with_eps(&init_params, lr, adam_eps, ID)?;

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
    let mut best_state: Option<(NamedTensors, NamedTensors)> = None;
    let mut val_main_maes = Vec::with_capacity(epochs);
    let mut val_main_rmses = Vec::with_capacity(epochs);
    let mut val_qual_maes = Vec::with_capacity(epochs);
    let mut val_qual_rmses = Vec::with_capacity(epochs);
    let mut val_total_rmses = Vec::with_capacity(epochs);

    for epoch in 0..epochs {
        ctx.check().map_err(GraphLfWorldError::from)?;
        for chunk in train_idx.chunks(batch_size) {
            let bs = chunk.len();
            let bx = slice_batch_3d(&xs, chunk, cfg.seq_len, cfg.n_points, "bx")?;
            let blf = slice_lf_batch(&xs, chunk, cfg.n_lf_features, is_seq, cfg.seq_len)?;
            let bym = slice_batch_3d(&ys_full, chunk, cfg.pred_len, cfg.c_out, "bym")?;
            let byq = slice_qual_batch(&ys_full, chunk, cfg.pred_len)?;
            let bmk = slice_marks(&marks_all, chunk)?;
            let bdec = Tensor::zeros((bs, dec_len, cfg.n_points), DType::F32, &Device::Cpu)
                .map_err(|e| glw_c_err(ID, "bdec", e))?;
            let bmd = Tensor::zeros((bs, dec_len, 5), DType::F32, &Device::Cpu)
                .map_err(|e| glw_c_err(ID, "bmd", e))?;

            if first_md.is_none() {
                let px = Var::from_tensor(&bx).map_err(|e| glw_c_err(ID, "px", e))?;
                let plf = Var::from_tensor(&blf).map_err(|e| glw_c_err(ID, "plf", e))?;
                let (_pmp, pmd, pqp) = model.forward(
                    px.as_tensor(),
                    plf.as_tensor(),
                    Some(&bmk),
                    Some(&bdec),
                    Some(&bmd),
                )?;
                let plm = mse_loss(&pmd, &bym, ID).map_err(GraphLfWorldError::from)?;
                let plq = mse_loss(&pqp, &byq, ID).map_err(GraphLfWorldError::from)?;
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
                input_grad = Some(
                    tensor_to_json(ig, ID, "input_gradient").map_err(GraphLfWorldError::from)?,
                );
                lf_grad = Some(
                    tensor_to_json(lg, ID, "lf_input_gradient").map_err(GraphLfWorldError::from)?,
                );
            }

            let (mp, md, qp) = model.forward(&bx, &blf, Some(&bmk), Some(&bdec), Some(&bmd))?;
            let lm = mse_loss(&md, &bym, ID).map_err(GraphLfWorldError::from)?;
            let lq = mse_loss(&qp, &byq, ID).map_err(GraphLfWorldError::from)?;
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
                    tensor_to_json(&mp, ID, "first_main_part").map_err(GraphLfWorldError::from)?,
                );
                first_md = Some(
                    tensor_to_json(&md, ID, "first_main_pred").map_err(GraphLfWorldError::from)?,
                );
                first_qp = Some(
                    tensor_to_json(&qp, ID, "first_quality_pred")
                        .map_err(GraphLfWorldError::from)?,
                );
                first_grad_l2 = Some(Value::Object(opt.grad_l2_map(&cur_params, &grads, ID)?));
                let next_params = opt.step_named(&cur_params, &grads, ID)?;
                model.rebind_vars(&next_params)?;
                let updated_params = model.named_parameters();
                first_updated_l2 = Some(Value::Object(opt.param_l2_map(&updated_params, ID)?));
                key_w = Some(Value::Object(key_updated_weights(&updated_params)?));
            } else {
                let next_params = opt.step_named(&cur_params, &grads, ID)?;
                model.rebind_vars(&next_params)?;
            }
        }

        // 验证轮评估
        let vbs = val_idx.len();
        let vx = slice_batch_3d(&xs, &val_idx, cfg.seq_len, cfg.n_points, "vx")?;
        let vlf = slice_lf_batch(&xs, &val_idx, cfg.n_lf_features, is_seq, cfg.seq_len)?;
        let vym = slice_batch_3d(&ys_full, &val_idx, cfg.pred_len, cfg.c_out, "vym")?
            .affine(scale, mean)
            .map_err(|e| glw_c_err(ID, "vym", e))?;
        let vyq = slice_qual_batch(&ys_full, &val_idx, cfg.pred_len)?
            .affine(scale, mean)
            .map_err(|e| glw_c_err(ID, "vyq", e))?;
        let vmk = slice_marks(&marks_all, &val_idx)?;
        let vdec = Tensor::zeros((vbs, dec_len, cfg.n_points), DType::F32, &Device::Cpu)
            .map_err(|e| glw_c_err(ID, "vdec", e))?;
        let vmd = Tensor::zeros((vbs, dec_len, 5), DType::F32, &Device::Cpu)
            .map_err(|e| glw_c_err(ID, "vmd", e))?;
        let (_vmp, vmd_out, vqp_out) =
            model.forward(&vx, &vlf, Some(&vmk), Some(&vdec), Some(&vmd))?;
        let vmd_p = vmd_out
            .affine(scale, mean)
            .map_err(|e| glw_c_err(ID, "vmd_p", e))?;
        let vqp_p = vqp_out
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
            best_state = Some((
                snapshot_tensors(&model.named_parameters())?,
                snapshot_tensors(&model.f32_buffers()?)?,
            ));
        }
    }

    let (best_params, best_f32_bufs) = best_state.ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            "best_state",
            ID,
            "训练未产生有效验证检查点",
        )
    })?;
    let best_model =
        LfCondTimeMixerWorld::from_named(cfg.clone(), &best_params, Some(&best_f32_bufs))?;

    let tbs = test_idx.len();
    let tx = slice_batch_3d(&xs, &test_idx, cfg.seq_len, cfg.n_points, "tx")?;
    let tlf = slice_lf_batch(&xs, &test_idx, cfg.n_lf_features, is_seq, cfg.seq_len)?;
    let tym = slice_batch_3d(&ys_full, &test_idx, cfg.pred_len, cfg.c_out, "tym")?
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ID, "tym", e))?;
    let tyq = slice_qual_batch(&ys_full, &test_idx, cfg.pred_len)?
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ID, "tyq", e))?;
    let tmk = slice_marks(&marks_all, &test_idx)?;
    let tdec = Tensor::zeros((tbs, dec_len, cfg.n_points), DType::F32, &Device::Cpu)
        .map_err(|e| glw_c_err(ID, "tdec", e))?;
    let tmd = Tensor::zeros((tbs, dec_len, 5), DType::F32, &Device::Cpu)
        .map_err(|e| glw_c_err(ID, "tmd", e))?;
    let (_tmp, tmd_out, tqp_out) =
        best_model.forward(&tx, &tlf, Some(&tmk), Some(&tdec), Some(&tmd))?;
    let tmd_p = tmd_out
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ID, "tmd_p", e))?;
    let tqp_p = tqp_out
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ID, "tqp_p", e))?;
    let (tmm, tmr) = mae_rmse_f64(&tmd_p, &tym, ID).map_err(GraphLfWorldError::from)?;
    let (tqm, tqr) = mae_rmse_f64(&tqp_p, &tyq, ID).map_err(GraphLfWorldError::from)?;

    let blob = best_model.encode_safetensors()?;
    let reloaded = LfCondTimeMixerWorld::decode_from_safetensors(cfg.clone(), &blob)?;
    let (_rmp, rmd_out, rqp_out) =
        reloaded.forward(&tx, &tlf, Some(&tmk), Some(&tdec), Some(&tmd))?;
    let rmd_p = rmd_out
        .affine(scale, mean)
        .map_err(|e| glw_c_err(ID, "rmd_p", e))?;
    let rqp_p = rqp_out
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
    let miss_err = match LfCondTimeMixerWorld::from_named(cfg, &bad_params, Some(&best_f32_bufs)) {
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
        "train_401" | "train_402" | "train_403" => run_train(inputs, ctx),
        _ => Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "branch",
            ID,
            format!("不支持的 LFCondTimeMixerWorld 分支：{branch}"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use candle_core::{DType, Device, Tensor};
    use its_core::RunContext;
    use its_models::graph_lf_world::lfcond_timemixer::{
        LfCondTimeMixerWorld, LfCondTimeMixerWorldConfig,
    };
    use its_models::graph_lf_world::{
        GraphLfWorldErrorKind, GraphLfWorldModel, InitSpec, LFCOND_TIMEMIXER_WORLD_ID,
    };
    use serde_json::{Value, json};

    use super::run_branch;

    fn collect_numeric_mismatches(
        path: &str,
        expected: &Value,
        actual: &Value,
        atol: f64,
        rtol: f64,
        failures: &mut Vec<String>,
    ) {
        match (expected, actual) {
            (Value::Number(e), Value::Number(a)) => {
                let ev = e.as_f64().expect("expected 须为有限 f64");
                let av = a.as_f64().expect("actual 须为有限 f64");
                if !av.is_finite() {
                    failures.push(format!("{path}: actual 非有限值"));
                    return;
                }
                let diff = (av - ev).abs();
                let limit = atol + rtol * ev.abs();
                if diff > limit {
                    failures.push(format!(
                        "{path}: 超出容差 diff={diff:.6e} > limit={limit:.6e} (expected={ev:.8e}, actual={av:.8e}, atol={atol}, rtol={rtol})"
                    ));
                }
            }
            (Value::Array(ea), Value::Array(aa)) => {
                if ea.len() != aa.len() {
                    failures.push(format!(
                        "{path}: 数组长度不匹配 expected={} actual={}",
                        ea.len(),
                        aa.len()
                    ));
                    return;
                }
                for (i, (ev, av)) in ea.iter().zip(aa.iter()).enumerate() {
                    collect_numeric_mismatches(
                        &format!("{path}[{i}]"),
                        ev,
                        av,
                        atol,
                        rtol,
                        failures,
                    );
                }
            }
            (Value::Object(eo), Value::Object(ao)) => {
                let ek: BTreeSet<&str> = eo.keys().map(String::as_str).collect();
                let ak: BTreeSet<&str> = ao.keys().map(String::as_str).collect();
                if ek != ak {
                    failures.push(format!("{path}: 映射键集合不匹配"));
                    return;
                }
                for (k, ev) in eo {
                    collect_numeric_mismatches(
                        &format!("{path}.{k}"),
                        ev,
                        &ao[k],
                        atol,
                        rtol,
                        failures,
                    );
                }
            }
            _ => failures.push(format!(
                "{path}: 数值节点类型不匹配 expected={expected} actual={actual}"
            )),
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
                r["id"] == LFCOND_TIMEMIXER_WORLD_ID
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

    fn check_branch_collect_failures(
        reference: &Value,
        rules: &Value,
        branch: &str,
        failures: &mut Vec<String>,
    ) {
        let exact_set: BTreeSet<&str> = rules["exact"]
            .as_array()
            .expect("exact 须为数组")
            .iter()
            .map(|v| v.as_str().expect("exact 元素须为字符串"))
            .collect();
        let bindings = rules["tickets"]["25"]["bindings"][LFCOND_TIMEMIXER_WORLD_ID]
            .as_object()
            .expect("缺少 LFCondTimeMixerWorld bindings");
        let case = &reference["items"][LFCOND_TIMEMIXER_WORLD_ID][branch];

        let ctx = RunContext::new(256 << 20, None);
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
                if act_val != exp_val {
                    failures.push(format!(
                        "{path}: 精确项不匹配 expected={exp_val} actual={act_val}"
                    ));
                }
            } else {
                let rule = find_rule(rules, key, binding_unit);
                let atol = rule["atol"].as_f64().expect("atol 缺失");
                let rtol = rule["rtol"].as_f64().expect("rtol 缺失");
                collect_numeric_mismatches(&path, exp_val, act_val, atol, rtol, failures);
            }
        }

        if branch.starts_with("train_") {
            assert_eq!(
                actual_obj["initial_weights_sha256"],
                expected_obj["initial_weights_sha256"]
            );
            assert_eq!(actual_obj["input_backward"], Value::String("ok".to_owned()));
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

    #[test]
    fn lfcond_timemixer_contract_matches_reference_and_rules() {
        let reference: Value =
            serde_json::from_str(include_str!("../../../../evidence/references/25.json"))
                .expect("解析 evidence/references/25.json 失败");
        let rules: Value =
            serde_json::from_str(include_str!("../../../../evidence/rules/4.0.1-cpu-8.json"))
                .expect("解析 evidence/rules/4.0.1-cpu-8.json 失败");
        let item = reference["items"][LFCOND_TIMEMIXER_WORLD_ID]
            .as_object()
            .expect("25.json 缺少 LFCondTimeMixerWorld 条目");
        assert_eq!(item.len(), 4, "分支总数不符");
        let mut failures = Vec::new();
        check_branch_collect_failures(&reference, &rules, "contract", &mut failures);
        assert!(
            failures.is_empty(),
            "contract 分支存在 {} 处不匹配:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    #[test]
    fn lfcond_timemixer_all_train_branches_match_reference_and_rules() {
        let reference: Value =
            serde_json::from_str(include_str!("../../../../evidence/references/25.json"))
                .expect("解析 evidence/references/25.json 失败");
        let rules: Value =
            serde_json::from_str(include_str!("../../../../evidence/rules/4.0.1-cpu-8.json"))
                .expect("解析 evidence/rules/4.0.1-cpu-8.json 失败");
        let mut failures = Vec::new();
        for branch in ["train_401", "train_402", "train_403"] {
            check_branch_collect_failures(&reference, &rules, branch, &mut failures);
        }
        assert!(
            failures.is_empty(),
            "train_401..403 存在 {} 处不匹配:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    #[test]
    fn lfcond_timemixer_structure_alignment_buffers_and_edge_cases() {
        let reference: Value =
            serde_json::from_str(include_str!("../../../../evidence/references/25.json"))
                .expect("解析 25.json 失败");
        let cfg_json =
            &reference["items"][LFCOND_TIMEMIXER_WORLD_ID]["contract"]["inputs"]["config_mod"];
        let cfg: LfCondTimeMixerWorldConfig =
            serde_json::from_value(cfg_json.clone()).expect("配置解析应成功");

        let mut model = LfCondTimeMixerWorld::init(cfg.clone(), &InitSpec::default(), 401)
            .expect("初始化应成功");

        // 核对 84 可训练参数 + 1 冻结缓冲（pe[1,5000,8]），且 pe 严禁进入 named_parameters()
        let params = model.named_parameters();
        let bufs = model.f32_buffers().expect("f32_buffers");
        assert_eq!(params.len(), 84, "train_401 可训练参数总数应为 84");
        assert_eq!(bufs.len(), 1, "timeF 冻结缓冲总数应为 1");
        assert!(
            !params.contains_key("backbone.enc_embedding.position_embedding.pe"),
            "pe 严禁进入 named_parameters"
        );
        let pe = bufs
            .get("backbone.enc_embedding.position_embedding.pe")
            .expect("缺少 backbone.enc_embedding.position_embedding.pe");
        assert_eq!(pe.dims(), &[1, 5000, 8]);
        assert!(model.i64_buffers().is_empty());

        // 对照 25.json 核验 initial_weights_sha256 精确一致
        let exp_sha = reference["items"][LFCOND_TIMEMIXER_WORLD_ID]["train_401"]["outputs"]
            ["initial_weights_sha256"]
            .as_str()
            .expect("initial_weights_sha256");
        assert_eq!(model.weights_sha256().expect("sha"), exp_sha);

        // 时间标记补零（3 -> 5）、截断（7 -> 5）与精确宽度（5 -> 5）
        let mk3 = Tensor::ones((2, 12, 3), DType::F32, &Device::Cpu).expect("mk3");
        let mk5 = Tensor::ones((2, 12, 5), DType::F32, &Device::Cpu).expect("mk5");
        let mk7 = Tensor::ones((2, 12, 7), DType::F32, &Device::Cpu).expect("mk7");
        let a3 = model.align_time_marks(&mk3).expect("align 3->5");
        let a5 = model.align_time_marks(&mk5).expect("align 5->5");
        let a7 = model.align_time_marks(&mk7).expect("align 7->5");
        assert_eq!(a3.dims(), &[2, 12, 5]);
        assert_eq!(a5.dims(), &[2, 12, 5]);
        assert_eq!(a7.dims(), &[2, 12, 5]);
        let a3_last2 = a3
            .narrow(2, 3, 2)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .expect("a3 pad");
        assert!(a3_last2.iter().all(|&v| v == 0.0), "补零列必须严格为 0");

        // fixed 嵌入模式：冻结 FixedEmbedding 必须进入 f32_buffers，严禁进入 named_parameters
        let mut cfg_fixed = cfg.clone();
        cfg_fixed.embed = "fixed".to_owned();
        assert_eq!(cfg_fixed.inferred_time_mark_dim(), None);
        let m_fixed = LfCondTimeMixerWorld::init(cfg_fixed.clone(), &InitSpec::default(), 401)
            .expect("fixed");
        let f_params = m_fixed.named_parameters();
        let f_bufs = m_fixed.f32_buffers().expect("fixed bufs");
        assert_eq!(
            f_bufs.len(),
            6,
            "fixed+freq=t 须含 pe + 5 份冻结 FixedEmbedding"
        );
        for k in f_bufs.keys() {
            assert!(
                !f_params.contains_key(k),
                "冻结缓冲 {k} 严禁进入 named_parameters"
            );
        }
        let f_blob = m_fixed.encode_safetensors().expect("fixed encode");
        let f_reloaded = LfCondTimeMixerWorld::decode_from_safetensors(cfg_fixed, &f_blob)
            .expect("fixed decode");
        assert_eq!(
            m_fixed.weights_sha256().expect("sha"),
            f_reloaded.weights_sha256().expect("sha")
        );

        // rebind_vars 失败原子回滚 & 成功保留缓冲
        let sha_before = model.weights_sha256().expect("sha");
        let mut bad_params = model.named_parameters();
        bad_params.remove("output_projection.weight");
        let err = model.rebind_vars(&bad_params).unwrap_err();
        assert_eq!(err.kind, GraphLfWorldErrorKind::IncompatibleCheckpoint);
        assert_eq!(model.weights_sha256().expect("sha"), sha_before);

        // safetensors 往返与缺/多键及非法 I64 缓冲拒绝
        let blob = model.encode_safetensors().expect("encode");
        let reloaded =
            LfCondTimeMixerWorld::decode_from_safetensors(cfg.clone(), &blob).expect("decode");
        assert_eq!(
            model.weights_sha256().expect("sha"),
            reloaded.weights_sha256().expect("sha")
        );

        let mut extra_i64 = std::collections::BTreeMap::new();
        extra_i64.insert("unexpected.i64_buf".to_owned(), 1i64);
        let bad_i64_blob = its_models::graph_lf_world::lfcond_shared::encode_glw_safetensors(
            &model.named_parameters(),
            &model.f32_buffers().expect("bufs"),
            &extra_i64,
            LFCOND_TIMEMIXER_WORLD_ID,
        )
        .expect("encode bad i64");
        let i64_err =
            LfCondTimeMixerWorld::decode_from_safetensors(cfg.clone(), &bad_i64_blob).unwrap_err();
        assert_eq!(i64_err.kind, GraphLfWorldErrorKind::IncompatibleCheckpoint);

        // 缺少冻结缓冲 pe 时 from_named 拒绝
        let empty_bufs = its_models::graph_lf_world::NamedTensors::new();
        let miss_buf_err = LfCondTimeMixerWorld::from_named(
            cfg.clone(),
            &model.named_parameters(),
            Some(&empty_bufs),
        )
        .unwrap_err();
        assert_eq!(
            miss_buf_err.kind,
            GraphLfWorldErrorKind::IncompatibleCheckpoint
        );

        // vector 模式（2D 与 3D 均值池化）与非 timeF/freq=h 推断宽度
        let mut cfg_vec = cfg.clone();
        cfg_vec.lf_input_mode = its_models::graph_lf_world::lfcond_shared::LfInputMode::Vector;
        cfg_vec.lf_encoder_hidden_dim = None;
        cfg_vec.lf_feature_modulation = false;
        cfg_vec.freq = "h".to_owned();
        assert_eq!(cfg_vec.inferred_time_mark_dim(), Some(4));
        let m_vec = LfCondTimeMixerWorld::init(cfg_vec, &InitSpec::default(), 401).expect("vec");
        let x_v = Tensor::ones((2, 12, 3), DType::F32, &Device::Cpu).expect("x_v");
        let lf_2d = Tensor::ones((2, 3), DType::F32, &Device::Cpu).expect("lf_2d");
        let lf_3d = Tensor::ones((2, 12, 3), DType::F32, &Device::Cpu).expect("lf_3d");
        let mk_h = Tensor::ones((2, 12, 2), DType::F32, &Device::Cpu).expect("mk_h");
        let (vp1, vd1, vq1) = m_vec
            .forward(&x_v, &lf_2d, Some(&mk_h), None, None)
            .expect("vec 2d");
        let (vp2, vd2, vq2) = m_vec
            .forward(&x_v, &lf_3d, Some(&mk_h), None, None)
            .expect("vec 3d");
        assert_eq!(vp1.dims(), &[2, 4, 3]);
        assert_eq!(vd1.dims(), &[2, 4, 1]);
        assert_eq!(vq1.dims(), &[2, 4, 1]);
        assert_eq!(super::max_abs_diff(&vp1, &vp2, "vp").expect("diff"), 0.0);
        assert_eq!(super::max_abs_diff(&vd1, &vd2, "vd").expect("diff"), 0.0);
        assert_eq!(super::max_abs_diff(&vq1, &vq2, "vq").expect("diff"), 0.0);

        // 非预测任务、非零 dropout、deny_unknown_fields 与非法输入校验
        let mut bad_task = cfg.clone();
        bad_task.task_name = "imputation".to_owned();
        assert_eq!(
            bad_task.validate().unwrap_err().kind,
            GraphLfWorldErrorKind::UnsupportedTask
        );
        let mut bad_drop = cfg.clone();
        bad_drop.dropout = 0.1;
        assert_eq!(
            bad_drop.validate().unwrap_err().kind,
            GraphLfWorldErrorKind::InvalidConfig
        );
        let bad_x = Tensor::ones((2, 10, 3), DType::F32, &Device::Cpu).expect("bad_x");
        assert_eq!(
            model
                .forward(&bad_x, &lf_3d, Some(&mk5), None, None)
                .unwrap_err()
                .kind,
            GraphLfWorldErrorKind::InvalidInput
        );

        let mut unknown_cfg = cfg_json.clone();
        unknown_cfg
            .as_object_mut()
            .expect("obj")
            .insert("unknown_extra_field".to_owned(), json!(1));
        assert!(serde_json::from_value::<LfCondTimeMixerWorldConfig>(unknown_cfg).is_err());

        // 可选 inputs["adam_eps"]（1e-5 衔接 v2 重冻；非法值拒绝）
        let ctx = RunContext::new(256 << 20, None);
        let b_err = run_branch("unknown", &json!({}), &ctx).unwrap_err();
        assert_eq!(b_err.kind, GraphLfWorldErrorKind::InvalidInput);

        let mut train_in_eps =
            reference["items"][LFCOND_TIMEMIXER_WORLD_ID]["train_401"]["inputs"].clone();
        train_in_eps
            .as_object_mut()
            .expect("obj")
            .insert("adam_eps".to_owned(), json!(1e-5));
        let out_eps = run_branch("train_401", &train_in_eps, &ctx).expect("adam_eps=1e-5 应成功");
        assert_eq!(out_eps["initial_weights_sha256"].as_str(), Some(exp_sha));
        assert_eq!(out_eps["input_backward"].as_str(), Some("ok"));
        assert_eq!(
            out_eps["test_main_pred"],
            out_eps["reloaded_test_main_pred"]
        );
        assert_eq!(
            out_eps["test_quality_pred"],
            out_eps["reloaded_test_quality_pred"]
        );

        let mut train_bad_eps = train_in_eps;
        train_bad_eps
            .as_object_mut()
            .expect("obj")
            .insert("adam_eps".to_owned(), json!(0.0));
        let eps_err = run_branch("train_401", &train_bad_eps, &ctx).unwrap_err();
        assert_eq!(eps_err.kind, GraphLfWorldErrorKind::InvalidConfig);
    }
}
