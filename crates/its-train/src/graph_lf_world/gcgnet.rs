//! GCGNet（#25，4.0.1-cpu-8）参考分支运行器与原生 Adam 训练器。

use candle_core::{Device, Tensor, Var};
use its_core::RunContext;
use its_models::graph_lf_world::gcgnet::{GcgNet, GcgNetConfig, NoiseReplay};
use its_models::graph_lf_world::{
    GCGNET_ID, GraphLfWorldError, GraphLfWorldErrorKind, GraphLfWorldModel, NamedTensors,
    weights_sha256,
};
use serde_json::{Map, Value, json};

use crate::graph_lf_world::{build_windows, parse_init_spec};
use crate::mamba::{
    AdamOptimizer, mae_rmse_f64, make_norm_series, mse_loss, parse_f32_tensor, parse_f64_vec,
    parse_usize_vec, require_f64, require_obj_field, require_str, require_u64, require_usize,
    tensor_all_finite, tensor_l2_f64, tensor_to_json,
};

fn train_tensor_err(field: &str, err: candle_core::Error) -> GraphLfWorldError {
    let _ = err;
    GraphLfWorldError::new(
        GraphLfWorldErrorKind::Tensor,
        field,
        GCGNET_ID,
        "张量计算失败",
    )
}

fn cfg_err(field: &str) -> GraphLfWorldError {
    GraphLfWorldError::new(
        GraphLfWorldErrorKind::InvalidConfig,
        field,
        GCGNET_ID,
        "GCGNet 配置解析失败",
    )
}

fn parse_config(inputs: &Value, key: &str) -> Result<GcgNetConfig, GraphLfWorldError> {
    let raw = require_obj_field(inputs, key, GCGNET_ID).map_err(GraphLfWorldError::from)?;
    let cfg: GcgNetConfig = serde_json::from_value(raw.clone()).map_err(|_| cfg_err(key))?;
    cfg.validate()?;
    Ok(cfg)
}

fn parse_draw_list(v: &Value, field: &str) -> Result<Vec<Tensor>, GraphLfWorldError> {
    let arr = v.as_array().ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            field,
            GCGNET_ID,
            "噪声抽样列表须为数组",
        )
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let name = format!("{field}[{idx}]");
        out.push(parse_f32_tensor(item, &name, GCGNET_ID).map_err(GraphLfWorldError::from)?);
    }
    Ok(out)
}

fn parse_draw_groups(inputs: &Value, key: &str) -> Result<Vec<Vec<Tensor>>, GraphLfWorldError> {
    let arr = require_obj_field(inputs, key, GCGNET_ID)
        .map_err(GraphLfWorldError::from)?
        .as_array()
        .ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                key,
                GCGNET_ID,
                "分层噪声抽样须为二维数组",
            )
        })?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        out.push(parse_draw_list(item, &format!("{key}[{idx}]"))?);
    }
    Ok(out)
}

fn permute_exog_columns(
    x: &Tensor,
    exo: &Tensor,
    endo_num: usize,
    var_num: usize,
) -> Result<(Tensor, Tensor), GraphLfWorldError> {
    let exog_num = var_num.saturating_sub(endo_num);
    if exog_num < 2 {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "enc_in",
            GCGNET_ID,
            "变量置换检查至少需要 2 个外生通道",
        ));
    }
    let mut x_idx: Vec<u32> = (0..endo_num as u32).collect();
    let mut exo_idx: Vec<u32> = (0..exog_num as u32).collect();
    exo_idx.swap(0, 1);
    for &j in &exo_idx {
        x_idx.push((endo_num as u32) + j);
    }
    let x_idx_t = Tensor::from_vec(x_idx, (var_num,), &Device::Cpu)
        .map_err(|e| train_tensor_err("x_perm_idx", e))?;
    let exo_idx_t = Tensor::from_vec(exo_idx, (exog_num,), &Device::Cpu)
        .map_err(|e| train_tensor_err("exo_perm_idx", e))?;
    let x_perm = x
        .index_select(&x_idx_t, 2)
        .and_then(|t| t.contiguous())
        .map_err(|e| train_tensor_err("x_perm", e))?;
    let exo_perm = exo
        .index_select(&exo_idx_t, 2)
        .and_then(|t| t.contiguous())
        .map_err(|e| train_tensor_err("exo_perm", e))?;
    Ok((x_perm, exo_perm))
}

fn scalar_f64(t: &Tensor, field: &str) -> Result<f64, GraphLfWorldError> {
    let v = t
        .detach()
        .to_scalar::<f32>()
        .map_err(|e| train_tensor_err(field, e))? as f64;
    if !v.is_finite() {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            field,
            GCGNET_ID,
            "标量结果含非有限值",
        ));
    }
    Ok(v)
}

fn check_adj_symmetry_exact(adj: &Tensor) -> Result<bool, GraphLfWorldError> {
    let adj_t = adj
        .transpose(2, 3)
        .and_then(|t| t.contiguous())
        .map_err(|e| train_tensor_err("adj_sym_t", e))?;
    let diff = adj
        .detach()
        .sub(&adj_t.detach())
        .and_then(|d| d.abs())
        .and_then(|d| d.flatten_all())
        .and_then(|d| d.to_vec1::<f32>())
        .map_err(|e| train_tensor_err("adj_sym_diff", e))?;
    Ok(diff.iter().all(|&v| v == 0.0))
}

fn check_row_l1_norm(sparse_adj: &Tensor) -> Result<bool, GraphLfWorldError> {
    let adj_norm = GcgNet::l1_row_normalize(sparse_adj)?;
    let row_sums = adj_norm
        .detach()
        .abs()
        .and_then(|t| t.sum(3))
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| train_tensor_err("row_l1_sums", e))?;
    Ok(row_sums
        .iter()
        .all(|&s| s.is_finite() && (s == 0.0 || (s - 1.0).abs() < 1e-5)))
}

fn key_weights_for(params: &NamedTensors) -> Result<Map<String, Value>, GraphLfWorldError> {
    const WANT: [&str; 4] = [
        "patch_embedding.value_embedding.weight",
        "vae.fc_mu.weight",
        "gcn.layers.0.proj.weight",
        "head.linear.weight",
    ];
    let mut out = Map::new();
    for key in WANT {
        let t = params.get(key).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                key,
                GCGNET_ID,
                "缺少关键权重键",
            )
        })?;
        out.insert(
            key.to_owned(),
            tensor_to_json(t, GCGNET_ID, key).map_err(GraphLfWorldError::from)?,
        );
    }
    Ok(out)
}

fn run_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    let cfg = parse_config(inputs, "config")?;
    let cfg_no = parse_config(inputs, "config_no_exog")?;
    let spec = parse_init_spec(inputs, GCGNET_ID)?;
    let seed = require_u64(inputs, "init_seed", GCGNET_ID).map_err(GraphLfWorldError::from)?;

    let x = parse_f32_tensor(
        require_obj_field(inputs, "x", GCGNET_ID).map_err(GraphLfWorldError::from)?,
        "x",
        GCGNET_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let exo = parse_f32_tensor(
        require_obj_field(inputs, "exog_future", GCGNET_ID).map_err(GraphLfWorldError::from)?,
        "exog_future",
        GCGNET_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let const_x = parse_f32_tensor(
        require_obj_field(inputs, "const_x", GCGNET_ID).map_err(GraphLfWorldError::from)?,
        "const_x",
        GCGNET_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let const_exo = parse_f32_tensor(
        require_obj_field(inputs, "const_exog_future", GCGNET_ID)
            .map_err(GraphLfWorldError::from)?,
        "const_exog_future",
        GCGNET_ID,
    )
    .map_err(GraphLfWorldError::from)?;

    let mut draws_with = NoiseReplay::from_draws(parse_draw_list(
        require_obj_field(inputs, "draws_with_exog", GCGNET_ID).map_err(GraphLfWorldError::from)?,
        "draws_with_exog",
    )?);
    let mut draws_no = NoiseReplay::from_draws(parse_draw_list(
        require_obj_field(inputs, "draws_no_exog", GCGNET_ID).map_err(GraphLfWorldError::from)?,
        "draws_no_exog",
    )?);
    let mut draws_perm = NoiseReplay::from_draws(parse_draw_list(
        require_obj_field(inputs, "draws_perm", GCGNET_ID).map_err(GraphLfWorldError::from)?,
        "draws_perm",
    )?);
    let mut draws_const = NoiseReplay::from_draws(parse_draw_list(
        require_obj_field(inputs, "draws_const", GCGNET_ID).map_err(GraphLfWorldError::from)?,
        "draws_const",
    )?);

    let m = GcgNet::init(cfg.clone(), &spec, seed)?;
    let (p_ex, a_ex) = m.forward_with_noise(&x, Some(&exo), None, false, Some(&mut draws_with))?;
    draws_with.ensure_exhausted(GCGNET_ID, "draws_with_exog")?;

    let (const_out, _) = m.forward_with_noise(
        &const_x,
        Some(&const_exo),
        None,
        false,
        Some(&mut draws_const),
    )?;
    draws_const.ensure_exhausted(GCGNET_ID, "draws_const")?;
    let const_ok = tensor_all_finite(&const_out, GCGNET_ID, "const_output")
        .map_err(GraphLfWorldError::from)?;

    let (x_perm, exo_perm) = permute_exog_columns(&x, &exo, cfg.series_dim, cfg.enc_in)?;
    let (p_perm, _) =
        m.forward_with_noise(&x_perm, Some(&exo_perm), None, false, Some(&mut draws_perm))?;
    draws_perm.ensure_exhausted(GCGNET_ID, "draws_perm")?;

    let m_no = GcgNet::init(cfg_no, &spec, seed)?;
    let (p_no, a_no) = m_no.forward_with_noise(&x, Some(&exo), None, false, Some(&mut draws_no))?;
    draws_no.ensure_exhausted(GCGNET_ID, "draws_no_exog")?;

    // 校验 GraphLearner 对称性
    let batch = x.dim(0).map_err(|e| train_tensor_err("x.batch", e))?;
    let mut sym_spec = spec.clone();
    sym_spec.weight_center = 0.0;
    sym_spec.weight_scale = 0.5;
    let node_feat = sym_spec
        .gen_tensor(
            seed,
            "gcg.sym",
            &[batch, cfg.nodes_num(), cfg.d_model],
            GCGNET_ID,
        )
        .map_err(GraphLfWorldError::from)?;
    let adj_sym = m.graph_learner_forward(&node_feat)?;
    let sym_exact = check_adj_symmetry_exact(&adj_sym)?;

    // 校验反向可达且未调用的 ffn.{0,3}.* 梯度严格为 0.0
    let mut m_bwd = m.clone();
    let opt = AdamOptimizer::new(&m.named_parameters(), 1e-3, GCGNET_ID)
        .map_err(GraphLfWorldError::from)?;
    let param_vars = opt.params_map();
    m_bwd.rebind_vars(&param_vars)?;
    let x_var = Var::from_tensor(&x).map_err(|e| train_tensor_err("x_var", e))?;
    let endo_bwd = x
        .narrow(1, cfg.seq_len - cfg.pred_len, cfg.pred_len)
        .and_then(|t| t.narrow(2, 0, cfg.series_dim))
        .and_then(|t| t.affine(1.0, 0.02))
        .map_err(|e| train_tensor_err("endo_bwd", e))?;
    let bwd_draws = vec![
        spec.gen_tensor(
            seed,
            "gcg.bwd.vae",
            &[batch, cfg.enc_in, cfg.latent_dim()],
            GCGNET_ID,
        )
        .map_err(GraphLfWorldError::from)?,
        spec.gen_tensor(
            seed,
            "gcg.bwd.gd_pred",
            &[batch * cfg.n_heads, cfg.latent_dim()],
            GCGNET_ID,
        )
        .map_err(GraphLfWorldError::from)?,
        spec.gen_tensor(
            seed,
            "gcg.bwd.gd_tgt",
            &[batch * cfg.n_heads, cfg.latent_dim()],
            GCGNET_ID,
        )
        .map_err(GraphLfWorldError::from)?,
        spec.gen_tensor(
            seed,
            "gcg.bwd.moe",
            &[batch * cfg.n_heads, cfg.nodes_num(), 3],
            GCGNET_ID,
        )
        .map_err(GraphLfWorldError::from)?,
    ];
    let mut bwd_replay = NoiseReplay::from_draws(bwd_draws);
    let (pb, ab) = m_bwd.forward_with_noise(
        x_var.as_tensor(),
        Some(&exo),
        Some(&endo_bwd),
        true,
        Some(&mut bwd_replay),
    )?;
    bwd_replay.ensure_exhausted(GCGNET_ID, "bwd_replay")?;
    let grads = pb
        .sum_all()
        .and_then(|s| s.add(&ab))
        .and_then(|l| l.backward())
        .map_err(|e| train_tensor_err("contract.backward", e))?;
    let bwd_ok = match grads.get(x_var.as_tensor()) {
        Some(g) => {
            let fin = tensor_all_finite(g, GCGNET_ID, "x_grad").map_err(GraphLfWorldError::from)?;
            let l2 = tensor_l2_f64(g, GCGNET_ID, "x_grad").map_err(GraphLfWorldError::from)?;
            fin && l2 > 0.0
        }
        None => false,
    };
    let mut ffn_zero = true;
    for ffn_key in ["ffn.0.weight", "ffn.0.bias", "ffn.3.weight", "ffn.3.bias"] {
        let Some(p) = param_vars.get(ffn_key) else {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                ffn_key,
                GCGNET_ID,
                "缺少 ffn 参数键",
            ));
        };
        if let Some(g) = grads.get(p) {
            let norm = tensor_l2_f64(g, GCGNET_ID, ffn_key).map_err(GraphLfWorldError::from)?;
            if norm != 0.0 {
                ffn_zero = false;
            }
        }
    }

    // 校验不支持的任务类型报错
    let mut cfg_unk = cfg.clone();
    cfg_unk.task_name = "classification".to_owned();
    let m_unk = GcgNet::init(cfg_unk, &spec, seed)?;
    let unsup_err = match m_unk.forward_with_noise(&x, Some(&exo), None, false, None) {
        Err(e) if e.kind == GraphLfWorldErrorKind::UnsupportedTask => "unsupported_task",
        Err(_) => "unexpected_error",
        Ok(_) => "accepted",
    };

    Ok(json!({
        "compute_layer": "native_pytorch_cpu",
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "const_all_finite": const_ok,
        "pred_with_exog": tensor_to_json(&p_ex, GCGNET_ID, "pred_with_exog").map_err(GraphLfWorldError::from)?,
        "aux_with_exog": scalar_f64(&a_ex, "aux_with_exog")?,
        "pred_no_exog": tensor_to_json(&p_no, GCGNET_ID, "pred_no_exog").map_err(GraphLfWorldError::from)?,
        "aux_no_exog": scalar_f64(&a_no, "aux_no_exog")?,
        "permuted_pred": tensor_to_json(&p_perm, GCGNET_ID, "permuted_pred").map_err(GraphLfWorldError::from)?,
        "adj_symmetry_exact": sym_exact,
        "ffn_grad_exact_zero": ffn_zero,
        "unsupported_task_error": unsup_err,
        "const_output": tensor_to_json(&const_out, GCGNET_ID, "const_output").map_err(GraphLfWorldError::from)?,
    }))
}

fn run_graph_and_moe(inputs: &Value, ctx: &RunContext) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    let cfg = parse_config(inputs, "config")?;
    let spec = parse_init_spec(inputs, GCGNET_ID)?;
    let seed = require_u64(inputs, "init_seed", GCGNET_ID).map_err(GraphLfWorldError::from)?;

    let adj_in = parse_f32_tensor(
        require_obj_field(inputs, "adj_in", GCGNET_ID).map_err(GraphLfWorldError::from)?,
        "adj_in",
        GCGNET_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let node_in = parse_f32_tensor(
        require_obj_field(inputs, "node_in", GCGNET_ID).map_err(GraphLfWorldError::from)?,
        "node_in",
        GCGNET_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let x = parse_f32_tensor(
        require_obj_field(inputs, "x", GCGNET_ID).map_err(GraphLfWorldError::from)?,
        "x",
        GCGNET_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let exo = parse_f32_tensor(
        require_obj_field(inputs, "exog_future", GCGNET_ID).map_err(GraphLfWorldError::from)?,
        "exog_future",
        GCGNET_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let endo = parse_f32_tensor(
        require_obj_field(inputs, "endo_future", GCGNET_ID).map_err(GraphLfWorldError::from)?,
        "endo_future",
        GCGNET_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let mut draws_tr = NoiseReplay::from_draws(parse_draw_list(
        require_obj_field(inputs, "draws_train_graph", GCGNET_ID)
            .map_err(GraphLfWorldError::from)?,
        "draws_train_graph",
    )?);

    let m = GcgNet::init(cfg, &spec, seed)?;
    let (sp_adj, sp_loss) = m.sparsifier_forward(&adj_in, false, None)?;
    let gcn_out = m.gcn_forward(&sp_adj, &node_in)?;
    let row_l1_ok = check_row_l1_norm(&sp_adj)?;

    let (tr_pred, tr_aux) =
        m.forward_with_noise(&x, Some(&exo), Some(&endo), true, Some(&mut draws_tr))?;
    draws_tr.ensure_exhausted(GCGNET_ID, "draws_train_graph")?;

    let miss_exog_err = match m.forward_with_noise(&x, None, Some(&endo), true, None) {
        Err(e) if e.kind == GraphLfWorldErrorKind::InvalidInput => "channel_mismatch",
        Err(_) => "unexpected_error",
        Ok(_) => "accepted",
    };

    Ok(json!({
        "sparse_adj": tensor_to_json(&sp_adj, GCGNET_ID, "sparse_adj").map_err(GraphLfWorldError::from)?,
        "moe_loss_eval": scalar_f64(&sp_loss, "moe_loss_eval")?,
        "gcn_out": tensor_to_json(&gcn_out, GCGNET_ID, "gcn_out").map_err(GraphLfWorldError::from)?,
        "row_l1_norm_holds": row_l1_ok,
        "train_pred_graph": tensor_to_json(&tr_pred, GCGNET_ID, "train_pred_graph").map_err(GraphLfWorldError::from)?,
        "train_aux_graph": scalar_f64(&tr_aux, "train_aux_graph")?,
        "missing_exog_train_error": miss_exog_err,
    }))
}

fn batch_from_windows(
    xs: &[Vec<Vec<f32>>],
    ys: &[Vec<Vec<f32>>],
    indices: &[usize],
    seq_len: usize,
    pred_len: usize,
    channels: usize,
) -> Result<(Tensor, Tensor), GraphLfWorldError> {
    let x_cap = indices
        .len()
        .checked_mul(seq_len)
        .and_then(|v| v.checked_mul(channels))
        .ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "batch_x",
                GCGNET_ID,
                "批量输入元素数溢出",
            )
        })?;
    let y_cap = indices
        .len()
        .checked_mul(pred_len)
        .and_then(|v| v.checked_mul(channels))
        .ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "batch_y",
                GCGNET_ID,
                "批量目标元素数溢出",
            )
        })?;
    let mut xf = Vec::with_capacity(x_cap);
    let mut yf = Vec::with_capacity(y_cap);
    for &idx in indices {
        for row in &xs[idx] {
            xf.extend_from_slice(row);
        }
        for row in &ys[idx] {
            yf.extend_from_slice(row);
        }
    }
    let bx = Tensor::from_vec(xf, (indices.len(), seq_len, channels), &Device::Cpu)
        .map_err(|e| train_tensor_err("batch_x", e))?;
    let by = Tensor::from_vec(yf, (indices.len(), pred_len, channels), &Device::Cpu)
        .map_err(|e| train_tensor_err("batch_y", e))?;
    Ok((bx, by))
}

fn split_future_targets(
    by: &Tensor,
    endo_num: usize,
    exog_num: usize,
) -> Result<(Option<Tensor>, Tensor), GraphLfWorldError> {
    let b_endo = by
        .narrow(2, 0, endo_num)
        .and_then(|t| t.contiguous())
        .map_err(|e| train_tensor_err("b_endo", e))?;
    let b_exo = if exog_num > 0 {
        Some(
            by.narrow(2, endo_num, exog_num)
                .and_then(|t| t.contiguous())
                .map_err(|e| train_tensor_err("b_exo", e))?,
        )
    } else {
        None
    };
    Ok((b_exo, b_endo))
}

fn run_train(inputs: &Value, ctx: &RunContext) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    let opt_name = require_str(inputs, "optimizer", GCGNET_ID).map_err(GraphLfWorldError::from)?;
    if opt_name != "adam" {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidConfig,
            "optimizer",
            GCGNET_ID,
            "仅支持 adam 优化器",
        ));
    }
    let cfg = parse_config(inputs, "config")?;
    let spec = parse_init_spec(inputs, GCGNET_ID)?;
    let seed = require_u64(inputs, "init_seed", GCGNET_ID).map_err(GraphLfWorldError::from)?;
    let values = parse_f64_vec(inputs, "values", GCGNET_ID).map_err(GraphLfWorldError::from)?;
    let train_end =
        require_usize(inputs, "train_end", GCGNET_ID).map_err(GraphLfWorldError::from)?;
    let train_idx =
        parse_usize_vec(inputs, "train_idx", GCGNET_ID).map_err(GraphLfWorldError::from)?;
    let val_idx = parse_usize_vec(inputs, "val_idx", GCGNET_ID).map_err(GraphLfWorldError::from)?;
    let test_idx =
        parse_usize_vec(inputs, "test_idx", GCGNET_ID).map_err(GraphLfWorldError::from)?;
    let batch_size =
        require_usize(inputs, "batch_size", GCGNET_ID).map_err(GraphLfWorldError::from)?;
    let epochs = require_usize(inputs, "epochs", GCGNET_ID).map_err(GraphLfWorldError::from)?;
    let lr = require_f64(inputs, "lr", GCGNET_ID).map_err(GraphLfWorldError::from)?;
    let window_seed_offset =
        require_f64(inputs, "window_seed_offset", GCGNET_ID).map_err(GraphLfWorldError::from)?;
    let missing_key =
        require_str(inputs, "missing_key", GCGNET_ID).map_err(GraphLfWorldError::from)?;

    if train_idx.is_empty()
        || val_idx.is_empty()
        || test_idx.is_empty()
        || epochs == 0
        || batch_size == 0
    {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "train",
            GCGNET_ID,
            "训练索引、epochs 与 batch_size 均须非空且为正",
        ));
    }

    let step_draws = parse_draw_groups(inputs, "step_draws")?;
    let val_draws = parse_draw_groups(inputs, "val_draws")?;
    let test_draws = parse_draw_list(
        require_obj_field(inputs, "test_draws", GCGNET_ID).map_err(GraphLfWorldError::from)?,
        "test_draws",
    )?;

    let (mean, scale, norm) =
        make_norm_series(&values, train_end, GCGNET_ID).map_err(GraphLfWorldError::from)?;
    let (xs, ys) = build_windows(
        &norm,
        cfg.seq_len,
        cfg.pred_len,
        cfg.enc_in,
        window_seed_offset,
    );
    let win_count = xs.len();
    for (label, idxs) in [
        ("train_idx", &train_idx),
        ("val_idx", &val_idx),
        ("test_idx", &test_idx),
    ] {
        if idxs.iter().any(|&i| i >= win_count) {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                label,
                GCGNET_ID,
                "窗口索引越界",
            ));
        }
    }

    let steps_per_epoch = train_idx.len().div_ceil(batch_size);
    let expected_steps = epochs.checked_mul(steps_per_epoch).ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "epochs",
            GCGNET_ID,
            "总训练步数溢出",
        )
    })?;
    if step_draws.len() != expected_steps || val_draws.len() != epochs {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "step_draws",
            GCGNET_ID,
            "确定性噪声抽样组数与训练/验证步数不匹配",
        ));
    }

    let init_model = GcgNet::init(cfg.clone(), &spec, seed)?;
    let bufs = init_model.f32_buffers()?;
    let init_params = init_model.named_parameters();
    let init_sha = weights_sha256(&init_params, GCGNET_ID).map_err(GraphLfWorldError::from)?;
    let mut opt =
        AdamOptimizer::new(&init_params, lr, GCGNET_ID).map_err(GraphLfWorldError::from)?;

    let mut cur_model = init_model;
    let mut batch_losses = Vec::with_capacity(expected_steps);
    let mut batch_main_losses = Vec::with_capacity(expected_steps);
    let mut batch_aux_losses = Vec::with_capacity(expected_steps);
    let mut first_pred = Value::Null;
    let mut input_grad = Value::Null;
    let mut first_grad_l2 = Value::Null;
    let mut first_updated_l2 = Value::Null;
    let mut key_updated = Value::Null;
    let mut val_maes = Vec::with_capacity(epochs);
    let mut val_rmses = Vec::with_capacity(epochs);
    let mut best_rmse = f64::INFINITY;
    let mut selected_epoch = 1usize;
    let mut best_params = opt
        .snapshot_map(GCGNET_ID)
        .map_err(GraphLfWorldError::from)?;
    let mut step = 0usize;

    let endo_num = cfg.series_dim;
    let exog_num = cfg.exog_num();

    for epoch in 1..=epochs {
        ctx.check().map_err(GraphLfWorldError::from)?;
        for chunk in train_idx.chunks(batch_size) {
            ctx.check().map_err(GraphLfWorldError::from)?;
            let (bx_raw, by) =
                batch_from_windows(&xs, &ys, chunk, cfg.seq_len, cfg.pred_len, cfg.enc_in)?;
            let (b_exo, b_endo) = split_future_targets(&by, endo_num, exog_num)?;
            let x_var = if step == 0 {
                Some(Var::from_tensor(&bx_raw).map_err(|e| train_tensor_err("bx_var", e))?)
            } else {
                None
            };
            let bx_in = match &x_var {
                Some(v) => v.as_tensor().clone(),
                None => bx_raw,
            };

            cur_model.rebind_vars(&opt.params_map())?;
            let mut replay = NoiseReplay::from_draws(step_draws[step].clone());
            let (pred, aux) = cur_model.forward_with_noise(
                &bx_in,
                b_exo.as_ref(),
                Some(&b_endo),
                true,
                Some(&mut replay),
            )?;
            replay.ensure_exhausted(GCGNET_ID, "step_draws")?;

            let main_loss = mse_loss(&pred, &b_endo, GCGNET_ID).map_err(GraphLfWorldError::from)?;
            let loss = main_loss
                .add(&aux)
                .map_err(|e| train_tensor_err("total_loss", e))?;
            let main_val = scalar_f64(&main_loss, "main_loss")?;
            let aux_val = scalar_f64(&aux, "aux_loss")?;
            let loss_val = scalar_f64(&loss, "loss")?;

            let grads = loss
                .backward()
                .map_err(|e| train_tensor_err("backward", e))?;
            if step == 0 {
                first_pred = tensor_to_json(&pred, GCGNET_ID, "first_pred")
                    .map_err(GraphLfWorldError::from)?;
                if let Some(xv) = &x_var {
                    let ig = grads.get(xv.as_tensor()).ok_or_else(|| {
                        GraphLfWorldError::new(
                            GraphLfWorldErrorKind::Tensor,
                            "input_gradient",
                            GCGNET_ID,
                            "缺少输入梯度",
                        )
                    })?;
                    input_grad = tensor_to_json(ig, GCGNET_ID, "input_gradient")
                        .map_err(GraphLfWorldError::from)?;
                }
                first_grad_l2 = Value::Object(
                    opt.grad_l2_map(&grads, GCGNET_ID)
                        .map_err(GraphLfWorldError::from)?,
                );
            }
            opt.step(&grads, GCGNET_ID)
                .map_err(GraphLfWorldError::from)?;
            if step == 0 {
                first_updated_l2 = Value::Object(
                    opt.param_l2_map(GCGNET_ID)
                        .map_err(GraphLfWorldError::from)?,
                );
                let snap = opt
                    .snapshot_map(GCGNET_ID)
                    .map_err(GraphLfWorldError::from)?;
                key_updated = Value::Object(key_weights_for(&snap)?);
            }
            batch_main_losses.push(main_val);
            batch_aux_losses.push(aux_val);
            batch_losses.push(loss_val);
            step += 1;
        }

        let (vx, vy) =
            batch_from_windows(&xs, &ys, &val_idx, cfg.seq_len, cfg.pred_len, cfg.enc_in)?;
        let (v_exo, v_endo) = split_future_targets(&vy, endo_num, exog_num)?;
        let snap = opt
            .snapshot_map(GCGNET_ID)
            .map_err(GraphLfWorldError::from)?;
        cur_model.rebind_vars(&snap)?;
        let mut val_replay = NoiseReplay::from_draws(val_draws[epoch - 1].clone());
        let (vp, _) = cur_model.forward_with_noise(
            &vx,
            v_exo.as_ref(),
            None,
            false,
            Some(&mut val_replay),
        )?;
        val_replay.ensure_exhausted(GCGNET_ID, "val_draws")?;

        let vp_s = vp
            .affine(scale, mean)
            .map_err(|e| train_tensor_err("val_pred", e))?;
        let vt_s = v_endo
            .affine(scale, mean)
            .map_err(|e| train_tensor_err("val_target", e))?;
        let (vmae, vrmse) =
            mae_rmse_f64(&vp_s, &vt_s, GCGNET_ID).map_err(GraphLfWorldError::from)?;
        val_maes.push(vmae);
        val_rmses.push(vrmse);
        if vrmse < best_rmse {
            best_rmse = vrmse;
            selected_epoch = epoch;
            best_params = snap;
        }
    }

    let best_model = GcgNet::from_named(cfg.clone(), &best_params, Some(&bufs))?;
    let (tx, ty) = batch_from_windows(&xs, &ys, &test_idx, cfg.seq_len, cfg.pred_len, cfg.enc_in)?;
    let (t_exo, t_endo) = split_future_targets(&ty, endo_num, exog_num)?;

    let mut test_replay = NoiseReplay::from_draws(test_draws.clone());
    let (tp, _) =
        best_model.forward_with_noise(&tx, t_exo.as_ref(), None, false, Some(&mut test_replay))?;
    test_replay.ensure_exhausted(GCGNET_ID, "test_draws")?;
    let tp_s = tp
        .affine(scale, mean)
        .map_err(|e| train_tensor_err("test_pred", e))?;
    let tt_s = t_endo
        .affine(scale, mean)
        .map_err(|e| train_tensor_err("test_target", e))?;
    let (test_mae, test_rmse) =
        mae_rmse_f64(&tp_s, &tt_s, GCGNET_ID).map_err(GraphLfWorldError::from)?;

    let blob = best_model.encode_safetensors()?;
    let reloaded = GcgNet::decode_from_safetensors(cfg.clone(), &blob)?;
    let mut reload_replay = NoiseReplay::from_draws(test_draws);
    let (rtp, _) =
        reloaded.forward_with_noise(&tx, t_exo.as_ref(), None, false, Some(&mut reload_replay))?;
    reload_replay.ensure_exhausted(GCGNET_ID, "reload_draws")?;
    let rtp_s = rtp
        .affine(scale, mean)
        .map_err(|e| train_tensor_err("reloaded_test_pred", e))?;

    let mut bad_params = best_params;
    let mut bad_bufs = bufs;
    let removed_p = bad_params.remove(missing_key).is_some();
    let removed_b = bad_bufs.remove(missing_key).is_some();
    if !removed_p && !removed_b {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "missing_key",
            GCGNET_ID,
            "missing_key 不存在于模型状态字典",
        ));
    }
    let missing_err = match GcgNet::from_named(cfg, &bad_params, Some(&bad_bufs)) {
        Err(e) if e.kind == GraphLfWorldErrorKind::IncompatibleCheckpoint => "missing_key",
        Err(_) => "unexpected_error",
        Ok(_) => "accepted",
    };

    Ok(json!({
        "mean": mean,
        "scale": scale,
        "initial_weights_sha256": init_sha,
        "batch_losses": batch_losses,
        "batch_main_losses": batch_main_losses,
        "batch_aux_losses": batch_aux_losses,
        "first_pred": first_pred,
        "input_gradient": input_grad,
        "first_grad_l2": first_grad_l2,
        "first_updated_l2": first_updated_l2,
        "key_updated_weights": key_updated,
        "selected_epoch": selected_epoch,
        "val_maes": val_maes,
        "val_rmses": val_rmses,
        "test_pred": tensor_to_json(&tp_s, GCGNET_ID, "test_pred").map_err(GraphLfWorldError::from)?,
        "test_mae": test_mae,
        "test_rmse": test_rmse,
        "reloaded_test_pred": tensor_to_json(&rtp_s, GCGNET_ID, "reloaded_test_pred").map_err(GraphLfWorldError::from)?,
        "missing_key_error": missing_err,
    }))
}

pub fn run_branch(
    branch: &str,
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    match branch {
        "contract" => run_contract(inputs, ctx),
        "graph_and_moe" => run_graph_and_moe(inputs, ctx),
        "train_401" | "train_402" | "train_403" => run_train(inputs, ctx),
        _ => Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "branch",
            GCGNET_ID,
            "不支持的 GCGNet 参考分支",
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use its_core::RunContext;
    use its_models::graph_lf_world::GCGNET_ID;
    use serde_json::Value;

    use super::run_branch;

    fn compare_numeric(path: &str, expected: &Value, actual: &Value, atol: f64, rtol: f64) {
        match (expected, actual) {
            (Value::Array(a), Value::Array(b)) => {
                assert_eq!(a.len(), b.len(), "{path} 数组长度不符");
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    compare_numeric(&format!("{path}[{i}]"), x, y, atol, rtol);
                }
            }
            (Value::Object(a), Value::Object(b)) => {
                let a_keys: BTreeSet<&str> = a.keys().map(String::as_str).collect();
                let b_keys: BTreeSet<&str> = b.keys().map(String::as_str).collect();
                assert_eq!(a_keys, b_keys, "{path} 对象键集合不符");
                for (k, v) in a {
                    compare_numeric(&format!("{path}.{k}"), v, &b[k], atol, rtol);
                }
            }
            (Value::Number(a), Value::Number(b)) => {
                let x = a.as_f64().expect("参考数值须为有限浮点数");
                let y = b.as_f64().expect("实测数值须为有限浮点数");
                assert!(
                    x.is_finite() && y.is_finite(),
                    "{path} 含非有限数值：ref={x}, actual={y}"
                );
                let delta = (x - y).abs();
                let bound = atol + rtol * x.abs();
                assert!(
                    delta <= bound,
                    "{path} 超差：ref={x}, actual={y}, delta={delta:.3e}, bound={bound:.3e} (atol={atol:.1e}, rtol={rtol:.1e})"
                );
            }
            _ => panic!("{path} 类型不匹配：ref={expected}, actual={actual}"),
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
                r["id"] == GCGNET_ID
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
    fn gcgnet_all_five_frozen_branches_match_reference_and_rules() {
        let reference: Value =
            serde_json::from_str(include_str!("../../../../evidence/references/25.json"))
                .expect("解析 evidence/references/25.json 失败");
        let rules: Value =
            serde_json::from_str(include_str!("../../../../evidence/rules/4.0.1-cpu-8.json"))
                .expect("解析 evidence/rules/4.0.1-cpu-8.json 失败");

        let exact_set: BTreeSet<&str> = rules["exact"]
            .as_array()
            .expect("exact 须为数组")
            .iter()
            .map(|v| v.as_str().expect("exact 元素须为字符串"))
            .collect();
        let bindings = rules["tickets"]["25"]["bindings"][GCGNET_ID]
            .as_object()
            .expect("缺少 GCGNet bindings");
        let item = reference["items"][GCGNET_ID]
            .as_object()
            .expect("25.json 缺少 GCGNet 条目");

        let expected_branches = [
            "contract",
            "graph_and_moe",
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

            if branch == "contract" {
                assert_eq!(actual_obj["adj_symmetry_exact"], Value::Bool(true));
                assert_eq!(actual_obj["ffn_grad_exact_zero"], Value::Bool(true));
                assert_eq!(actual_obj["backward_reachable"], Value::Bool(true));
                assert_eq!(actual_obj["const_all_finite"], Value::Bool(true));
                assert_eq!(
                    actual_obj["unsupported_task_error"],
                    Value::String("unsupported_task".to_owned())
                );
            } else if branch == "graph_and_moe" {
                assert_eq!(actual_obj["row_l1_norm_holds"], Value::Bool(true));
                assert_eq!(
                    actual_obj["missing_exog_train_error"],
                    Value::String("channel_mismatch".to_owned())
                );
            } else {
                assert_eq!(
                    actual_obj["initial_weights_sha256"],
                    expected_obj["initial_weights_sha256"]
                );
                assert_eq!(actual_obj["test_pred"], actual_obj["reloaded_test_pred"]);
                for ffn_k in ["ffn.0.weight", "ffn.0.bias", "ffn.3.weight", "ffn.3.bias"] {
                    assert_eq!(
                        actual_obj["first_grad_l2"][ffn_k].as_f64(),
                        Some(0.0),
                        "{branch}.first_grad_l2.{ffn_k} 须严格为 0.0"
                    );
                }
            }
        }
    }

    #[test]
    fn gcgnet_config_and_contract_edge_cases() {
        use candle_core::{Device, Tensor};
        use its_models::graph_lf_world::gcgnet::{GcgNet, GcgNetConfig, NoiseReplay};
        use its_models::graph_lf_world::{GraphLfWorldErrorKind, GraphLfWorldModel, InitSpec};
        use serde_json::json;

        // deny_unknown_fields 校验
        let unknown_cfg = json!({
            "seq_len": 12,
            "pred_len": 4,
            "enc_in": 3,
            "series_dim": 1,
            "patch_len": 4,
            "d_model": 8,
            "d_ff": 16,
            "n_heads": 2,
            "unexpected_field": 1
        });
        assert!(serde_json::from_value::<GcgNetConfig>(unknown_cfg).is_err());

        // 非整除 pred_len 触发 replicate 填充，同时验证默认零噪声与 safetensors 往返一致
        let cfg = GcgNetConfig {
            task_name: "short_term_forecast".to_owned(),
            seq_len: 12,
            pred_len: 5,
            enc_in: 3,
            series_dim: 1,
            patch_len: 4,
            d_model: 8,
            d_ff: 16,
            n_heads: 2,
            e_layers: 2,
            rank: 4,
            dropout: 0.0,
            use_norm: true,
            use_future_exog: true,
        };
        let spec = InitSpec::default();
        let mut model = GcgNet::init(cfg.clone(), &spec, 401).expect("初始化应成功");
        let x = Tensor::ones((2, 12, 3), candle_core::DType::F32, &Device::Cpu).unwrap();
        let exo = Tensor::ones((2, 5, 2), candle_core::DType::F32, &Device::Cpu).unwrap();
        let (p_zero, _) = model.forward(&x, Some(&exo)).expect("默认零噪声前向应成功");
        assert_eq!(p_zero.dims(), &[2, 5, 1]);

        let blob = model.encode_safetensors().expect("编码 safetensors 应成功");
        let reloaded = GcgNet::decode_from_safetensors(cfg.clone(), &blob).expect("解码应成功");
        assert_eq!(
            model.weights_sha256().unwrap(),
            reloaded.weights_sha256().unwrap()
        );
        let (p_reload, _) = reloaded.forward(&x, Some(&exo)).expect("重载推理应成功");
        assert_eq!(
            p_zero.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            p_reload.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );

        // rebind_vars 失败时保持原模型完整，成功时保留 pe 缓冲
        let mut bad_params = model.named_parameters();
        bad_params.remove("ffn.0.weight");
        let err = model.rebind_vars(&bad_params).unwrap_err();
        assert_eq!(err.kind, GraphLfWorldErrorKind::IncompatibleCheckpoint);
        let (p_after_err, _) = model.forward(&x, Some(&exo)).expect("失败回滚后模型仍可用");
        assert_eq!(
            p_zero.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            p_after_err.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );

        // 噪声列表耗尽/形状错位报错
        let mut short_noise = NoiseReplay::from_draws(vec![]);
        let noise_err = model
            .forward_with_noise(&x, Some(&exo), None, false, Some(&mut short_noise))
            .unwrap_err();
        assert_eq!(noise_err.kind, GraphLfWorldErrorKind::InvalidInput);

        // 纯内生变量（exog_num == 0）支持训练与评估
        let mut endo_only_cfg = cfg;
        endo_only_cfg.enc_in = 2;
        endo_only_cfg.series_dim = 2;
        endo_only_cfg.use_future_exog = false;
        let endo_model = GcgNet::init(endo_only_cfg, &spec, 401).expect("纯内生配置应成功");
        let x2 = Tensor::ones((2, 12, 2), candle_core::DType::F32, &Device::Cpu).unwrap();
        let y2 = Tensor::ones((2, 5, 2), candle_core::DType::F32, &Device::Cpu).unwrap();
        let (pe, _) = endo_model
            .forward_with_noise(&x2, None, Some(&y2), true, None)
            .expect("纯内生训练前向应成功");
        assert_eq!(pe.dims(), &[2, 5, 2]);

        // 未知分支拒绝
        let ctx = RunContext::new(64 << 20, None);
        let b_err = run_branch("unknown_branch", &json!({}), &ctx).unwrap_err();
        assert_eq!(b_err.kind, GraphLfWorldErrorKind::InvalidInput);
    }
}
