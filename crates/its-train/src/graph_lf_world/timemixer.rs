//! TimeMixer 训练与离线参考运行器（#25，4.0.1-cpu-8）。

use candle_core::{Device, Tensor, Var};
use its_core::RunContext;
use its_models::graph_lf_world::timemixer::{TimeMixer, TimeMixerConfig};
use its_models::graph_lf_world::{
    GraphLfWorldError, GraphLfWorldErrorKind, GraphLfWorldModel, NamedTensors, TIMEMIXER_ID,
};
use serde_json::{Map, Value, json};

use crate::mamba::{
    AdamOptimizer, mae_rmse_f64, make_norm_series, mse_loss, parse_f32_tensor, parse_f64_vec,
    parse_usize_vec, require_f64, require_obj_field, require_str, require_u64, require_usize,
    tensor_all_finite, tensor_l2_f64, tensor_to_json,
};

use super::{build_timef_marks_tensor, build_windows, glw_c_err, parse_init_spec};

fn parse_config(inputs: &Value, key: &str) -> Result<TimeMixerConfig, GraphLfWorldError> {
    let val = require_obj_field(inputs, key, TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;
    serde_json::from_value(val.clone()).map_err(|_| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidConfig,
            key,
            TIMEMIXER_ID,
            "TimeMixer 配置字段非法或含未知字段",
        )
    })
}

fn require_bool(inputs: &Value, key: &str) -> Result<bool, GraphLfWorldError> {
    require_obj_field(inputs, key, TIMEMIXER_ID)
        .map_err(GraphLfWorldError::from)?
        .as_bool()
        .ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                key,
                TIMEMIXER_ID,
                "期望布尔字段",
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
                TIMEMIXER_ID,
                "批张量元素数溢出",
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
            TIMEMIXER_ID,
            "窗口索引为空或越界",
        ));
    }
    Ok(())
}

fn slice_windows(
    windows: &[Vec<Vec<f32>>],
    indices: &[usize],
    steps: usize,
    channels: usize,
    field: &str,
) -> Result<Tensor, GraphLfWorldError> {
    let cap = checked_mul3(indices.len(), steps, channels, field)?;
    let mut flat = Vec::with_capacity(cap);
    for &i in indices {
        let win = windows.get(i).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                field,
                TIMEMIXER_ID,
                "窗口索引越界",
            )
        })?;
        if win.len() != steps {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                field,
                TIMEMIXER_ID,
                "窗口时间步长度与配置不符",
            ));
        }
        for row in win {
            if row.len() < channels {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    field,
                    TIMEMIXER_ID,
                    "窗口通道宽不足以切片目标通道数",
                ));
            }
            flat.extend_from_slice(&row[..channels]);
        }
    }
    Tensor::from_vec(flat, (indices.len(), steps, channels), &Device::Cpu)
        .map_err(|e| glw_c_err(TIMEMIXER_ID, field, e))
}

fn slice_marks(marks_all: &Tensor, indices: &[usize]) -> Result<Tensor, GraphLfWorldError> {
    let idx_u32: Vec<u32> = indices
        .iter()
        .map(|&i| {
            u32::try_from(i).map_err(|_| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    "marks",
                    TIMEMIXER_ID,
                    "时间标记索引超出范围",
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let idx = Tensor::from_vec(idx_u32, (indices.len(),), &Device::Cpu)
        .map_err(|e| glw_c_err(TIMEMIXER_ID, "marks_idx", e))?;
    marks_all
        .index_select(&idx, 0)
        .map_err(|e| glw_c_err(TIMEMIXER_ID, "marks_select", e))
}

fn key_updated_weights(params: &NamedTensors) -> Result<Map<String, Value>, GraphLfWorldError> {
    const KEYS: [&str; 4] = [
        "enc_embedding.value_embedding.tokenConv.weight",
        "pdm_blocks.0.out_cross_layer.0.weight",
        "predict_layers.0.weight",
        "projection_layer.weight",
    ];
    let mut out = Map::new();
    for key in KEYS {
        let t = params.get(key).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                key,
                TIMEMIXER_ID,
                "缺少 TimeMixer 关键权重",
            )
        })?;
        out.insert(
            key.to_owned(),
            tensor_to_json(t, TIMEMIXER_ID, key).map_err(GraphLfWorldError::from)?,
        );
    }
    Ok(out)
}

fn run_contract(inputs: &Value, ctx: &RunContext) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    let cfg = parse_config(inputs, "config")?;
    let cfg_ci = parse_config(inputs, "config_ci")?;
    let cfg_max = parse_config(inputs, "config_max")?;
    let cfg_fixed = parse_config(inputs, "config_fixed")?;
    let cfg_no_norm = parse_config(inputs, "config_no_norm")?;
    let spec = parse_init_spec(inputs, TIMEMIXER_ID)?;
    let seed = require_u64(inputs, "init_seed", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;
    let x = parse_f32_tensor(
        require_obj_field(inputs, "x", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?,
        "x",
        TIMEMIXER_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let const_x = parse_f32_tensor(
        require_obj_field(inputs, "const_x", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?,
        "const_x",
        TIMEMIXER_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let mt = parse_f32_tensor(
        require_obj_field(inputs, "x_mark_timef", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?,
        "x_mark_timef",
        TIMEMIXER_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let mf = parse_f32_tensor(
        require_obj_field(inputs, "x_mark_fixed", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?,
        "x_mark_fixed",
        TIMEMIXER_ID,
    )
    .map_err(GraphLfWorldError::from)?;

    let m_avg = TimeMixer::init(cfg.clone(), &spec, seed)?;
    let out_avg = m_avg.forward(&x, Some(&mt), None, None, None)?;
    // 对齐 graph_lf_world.py:1016-1022：pdm_blocks.0 前向钩子在连续调用 x_t 与 const_t 后保留 const_t 的捕获结果。
    let (const_out, pdm_cap) =
        m_avg.forward_with_pdm_capture(&const_x, Some(&mt), None, None, None)?;
    let const_ok = tensor_all_finite(&const_out, TIMEMIXER_ID, "const_output")
        .map_err(GraphLfWorldError::from)?;

    let x_var = Var::from_tensor(&x).map_err(|e| glw_c_err(TIMEMIXER_ID, "x_var", e))?;
    let bwd_out = m_avg.forward(x_var.as_tensor(), Some(&mt), None, None, None)?;
    let grads = bwd_out
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| glw_c_err(TIMEMIXER_ID, "backward", e))?;
    let bwd_ok = match grads.get(x_var.as_tensor()) {
        Some(g) => {
            let fin = tensor_all_finite(g, TIMEMIXER_ID, "input_grad")
                .map_err(GraphLfWorldError::from)?;
            let l2 =
                tensor_l2_f64(g, TIMEMIXER_ID, "input_grad").map_err(GraphLfWorldError::from)?;
            fin && l2 > 0.0
        }
        None => false,
    };

    let m_ci = TimeMixer::init(cfg_ci, &spec, seed)?;
    let out_ci = m_ci.forward(&x, Some(&mt), None, None, None)?;
    let m_max = TimeMixer::init(cfg_max, &spec, seed)?;
    let out_max = m_max.forward(&x, Some(&mt), None, None, None)?;
    let m_fix = TimeMixer::init(cfg_fixed, &spec, seed)?;
    let out_fix = m_fix.forward(&x, Some(&mf), None, None, None)?;
    let m_nn = TimeMixer::init(cfg_no_norm, &spec, seed)?;
    let out_nn = m_nn.forward(&x, Some(&mt), None, None, None)?;

    let mut cfg_conv = cfg.clone();
    cfg_conv.down_sampling_method = "conv".to_owned();
    let conv_err = match TimeMixer::init(cfg_conv, &spec, seed) {
        Err(e)
            if e.kind == GraphLfWorldErrorKind::InvalidConfig
                && e.field == "down_sampling_method" =>
        {
            "unregistered_conv_downsample"
        }
        _ => {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "down_sampling_method",
                TIMEMIXER_ID,
                "conv 下采样方式未被预期拒载",
            ));
        }
    };

    let mut cfg_zl = cfg.clone();
    cfg_zl.down_sampling_layers = 0;
    let zl_err = match TimeMixer::init(cfg_zl, &spec, seed) {
        Err(e)
            if e.kind == GraphLfWorldErrorKind::InvalidConfig
                && e.field == "down_sampling_layers" =>
        {
            "down_sampling_layers_zero"
        }
        _ => {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "down_sampling_layers",
                TIMEMIXER_ID,
                "down_sampling_layers=0 未被预期拒载",
            ));
        }
    };

    let mut cfg_unk = cfg;
    cfg_unk.task_name = "bad_task".to_owned();
    let unk_err = match TimeMixer::init(cfg_unk, &spec, seed) {
        Err(e) if e.kind == GraphLfWorldErrorKind::UnsupportedTask && e.field == "task_name" => {
            "unsupported_task"
        }
        _ => {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::UnsupportedTask,
                "task_name",
                TIMEMIXER_ID,
                "未知任务类型未被预期拒载",
            ));
        }
    };

    Ok(json!({
        "compute_layer": "native_pytorch_cpu",
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "const_all_finite": const_ok,
        "out_avg_dep": tensor_to_json(&out_avg, TIMEMIXER_ID, "out_avg_dep").map_err(GraphLfWorldError::from)?,
        "out_ci_avg": tensor_to_json(&out_ci, TIMEMIXER_ID, "out_ci_avg").map_err(GraphLfWorldError::from)?,
        "out_max_dep": tensor_to_json(&out_max, TIMEMIXER_ID, "out_max_dep").map_err(GraphLfWorldError::from)?,
        "out_fixed_embed": tensor_to_json(&out_fix, TIMEMIXER_ID, "out_fixed_embed").map_err(GraphLfWorldError::from)?,
        "out_no_norm": tensor_to_json(&out_nn, TIMEMIXER_ID, "out_no_norm").map_err(GraphLfWorldError::from)?,
        "pdm_season_l0": tensor_to_json(&pdm_cap.pdm_season_l0, TIMEMIXER_ID, "pdm_season_l0").map_err(GraphLfWorldError::from)?,
        "pdm_trend_l0": tensor_to_json(&pdm_cap.pdm_trend_l0, TIMEMIXER_ID, "pdm_trend_l0").map_err(GraphLfWorldError::from)?,
        "pdm_out_l0": tensor_to_json(&pdm_cap.pdm_out_l0, TIMEMIXER_ID, "pdm_out_l0").map_err(GraphLfWorldError::from)?,
        "const_output": tensor_to_json(&const_out, TIMEMIXER_ID, "const_output").map_err(GraphLfWorldError::from)?,
        "conv_downsample_error": conv_err,
        "zero_layers_error": zl_err,
        "unknown_task_error": unk_err,
    }))
}

fn run_tasks(inputs: &Value, ctx: &RunContext) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    let cfg_short = parse_config(inputs, "config_short")?;
    let cfg_imp = parse_config(inputs, "config_imputation")?;
    let cfg_ano = parse_config(inputs, "config_anomaly")?;
    let cfg_cls = parse_config(inputs, "config_classification")?;
    let num_classes = cfg_cls.num_class;
    let spec = parse_init_spec(inputs, TIMEMIXER_ID)?;
    let seed = require_u64(inputs, "init_seed", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;
    let x = parse_f32_tensor(
        require_obj_field(inputs, "x", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?,
        "x",
        TIMEMIXER_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let mt = parse_f32_tensor(
        require_obj_field(inputs, "x_mark_timef", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?,
        "x_mark_timef",
        TIMEMIXER_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let imp_mask = parse_f32_tensor(
        require_obj_field(inputs, "imputation_mask", TIMEMIXER_ID)
            .map_err(GraphLfWorldError::from)?,
        "imputation_mask",
        TIMEMIXER_ID,
    )
    .map_err(GraphLfWorldError::from)?;
    let cls_mask = parse_f32_tensor(
        require_obj_field(inputs, "class_mask", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?,
        "class_mask",
        TIMEMIXER_ID,
    )
    .map_err(GraphLfWorldError::from)?;

    let st_out =
        TimeMixer::init(cfg_short, &spec, seed)?.forward(&x, Some(&mt), None, None, None)?;
    let imp_out = TimeMixer::init(cfg_imp, &spec, seed)?.forward(
        &x,
        Some(&mt),
        None,
        None,
        Some(&imp_mask),
    )?;
    let ano_out =
        TimeMixer::init(cfg_ano, &spec, seed)?.forward(&x, Some(&mt), None, None, None)?;
    let cls_out =
        TimeMixer::init(cfg_cls, &spec, seed)?.forward(&x, Some(&cls_mask), None, None, None)?;

    Ok(json!({
        "short_forecast_out": tensor_to_json(&st_out, TIMEMIXER_ID, "short_forecast_out").map_err(GraphLfWorldError::from)?,
        "imputation_out": tensor_to_json(&imp_out, TIMEMIXER_ID, "imputation_out").map_err(GraphLfWorldError::from)?,
        "anomaly_out": tensor_to_json(&ano_out, TIMEMIXER_ID, "anomaly_out").map_err(GraphLfWorldError::from)?,
        "classification_out": tensor_to_json(&cls_out, TIMEMIXER_ID, "classification_out").map_err(GraphLfWorldError::from)?,
        "num_classes": num_classes,
    }))
}

fn run_train(inputs: &Value, ctx: &RunContext) -> Result<Value, GraphLfWorldError> {
    ctx.check().map_err(GraphLfWorldError::from)?;
    let opt_name =
        require_str(inputs, "optimizer", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;
    if opt_name != "adam" {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidConfig,
            "optimizer",
            TIMEMIXER_ID,
            "仅支持 adam 优化器",
        ));
    }
    let cfg = parse_config(inputs, "config")?;
    cfg.validate(TIMEMIXER_ID)?;
    let spec = parse_init_spec(inputs, TIMEMIXER_ID)?;
    let seed = require_u64(inputs, "init_seed", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;
    let values = parse_f64_vec(inputs, "values", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;
    let train_end =
        require_usize(inputs, "train_end", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;
    let train_idx =
        parse_usize_vec(inputs, "train_idx", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;
    let val_idx =
        parse_usize_vec(inputs, "val_idx", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;
    let test_idx =
        parse_usize_vec(inputs, "test_idx", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;
    let batch_size =
        require_usize(inputs, "batch_size", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;
    let epochs = require_usize(inputs, "epochs", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;
    let lr = require_f64(inputs, "lr", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;
    let use_marks = require_bool(inputs, "use_marks")?;
    let marks_seed_offset =
        require_f64(inputs, "marks_seed_offset", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;
    let window_seed_offset =
        require_f64(inputs, "window_seed_offset", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;
    let missing_key =
        require_str(inputs, "missing_key", TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;

    if epochs == 0 || batch_size == 0 {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "train",
            TIMEMIXER_ID,
            "epochs 与 batch_size 须为正整数",
        ));
    }

    let (mean, scale, norm) =
        make_norm_series(&values, train_end, TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;
    let (xs, ys) = build_windows(
        &norm,
        cfg.seq_len,
        cfg.pred_len,
        cfg.enc_in,
        window_seed_offset,
    );
    let win_count = xs.len();
    check_indices(&train_idx, win_count, "train_idx")?;
    check_indices(&val_idx, win_count, "val_idx")?;
    check_indices(&test_idx, win_count, "test_idx")?;

    let marks_all = if use_marks {
        let mark_width = cfg.time_mark_width(TIMEMIXER_ID)?;
        Some(build_timef_marks_tensor(
            win_count,
            cfg.seq_len,
            mark_width,
            marks_seed_offset,
            TIMEMIXER_ID,
        )?)
    } else {
        None
    };

    let init_model = TimeMixer::init(cfg.clone(), &spec, seed)?;
    let init_sha = init_model.weights_sha256()?;
    let init_params = init_model.named_parameters();
    let init_bufs = init_model.f32_buffers()?;
    let mut opt =
        AdamOptimizer::new(&init_params, lr, TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;

    let mut batch_losses = Vec::new();
    let mut first_pred = None;
    let mut input_gradient = None;
    let mut first_grad_l2 = None;
    let mut first_updated_l2 = None;
    let mut key_w = None;
    let mut val_maes = Vec::with_capacity(epochs);
    let mut val_rmses = Vec::with_capacity(epochs);
    let mut best_rmse = f64::INFINITY;
    let mut selected_epoch = 1usize;
    let mut best_params = opt
        .snapshot_map(TIMEMIXER_ID)
        .map_err(GraphLfWorldError::from)?;

    for epoch in 1..=epochs {
        ctx.check().map_err(GraphLfWorldError::from)?;
        for chunk in train_idx.chunks(batch_size) {
            ctx.check().map_err(GraphLfWorldError::from)?;
            let bx_raw = slice_windows(&xs, chunk, cfg.seq_len, cfg.enc_in, "batch_x")?;
            let by = slice_windows(&ys, chunk, cfg.pred_len, cfg.c_out, "batch_y")?;
            let bm = marks_all
                .as_ref()
                .map(|m| slice_marks(m, chunk))
                .transpose()?;
            let model = init_model.rebind_vars(&opt.params_map())?;
            let is_first = first_pred.is_none();
            let bx_var = if is_first {
                Some(Var::from_tensor(&bx_raw).map_err(|e| glw_c_err(TIMEMIXER_ID, "bx_var", e))?)
            } else {
                None
            };
            let bx_in = match &bx_var {
                Some(v) => v.as_tensor().clone(),
                None => bx_raw,
            };
            let pred = model.forward(&bx_in, bm.as_ref(), None, None, None)?;
            let loss = mse_loss(&pred, &by, TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;
            let loss_val = loss
                .to_scalar::<f32>()
                .map_err(|e| glw_c_err(TIMEMIXER_ID, "loss", e))? as f64;
            if !loss_val.is_finite() {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::Tensor,
                    "loss",
                    TIMEMIXER_ID,
                    "训练损失含非有限值",
                ));
            }
            let grads = loss
                .backward()
                .map_err(|e| glw_c_err(TIMEMIXER_ID, "backward", e))?;
            batch_losses.push(loss_val);
            if is_first {
                first_pred = Some(
                    tensor_to_json(&pred, TIMEMIXER_ID, "first_pred")
                        .map_err(GraphLfWorldError::from)?,
                );
                if let Some(v) = &bx_var {
                    let ig = grads.get(v.as_tensor()).ok_or_else(|| {
                        GraphLfWorldError::new(
                            GraphLfWorldErrorKind::Tensor,
                            "input_gradient",
                            TIMEMIXER_ID,
                            "首步反传缺少输入梯度",
                        )
                    })?;
                    input_gradient = Some(
                        tensor_to_json(ig, TIMEMIXER_ID, "input_gradient")
                            .map_err(GraphLfWorldError::from)?,
                    );
                }
                first_grad_l2 = Some(Value::Object(
                    opt.grad_l2_map(&grads, TIMEMIXER_ID)
                        .map_err(GraphLfWorldError::from)?,
                ));
                opt.step(&grads, TIMEMIXER_ID)
                    .map_err(GraphLfWorldError::from)?;
                first_updated_l2 = Some(Value::Object(
                    opt.param_l2_map(TIMEMIXER_ID)
                        .map_err(GraphLfWorldError::from)?,
                ));
                let snap = opt
                    .snapshot_map(TIMEMIXER_ID)
                    .map_err(GraphLfWorldError::from)?;
                key_w = Some(Value::Object(key_updated_weights(&snap)?));
            } else {
                opt.step(&grads, TIMEMIXER_ID)
                    .map_err(GraphLfWorldError::from)?;
            }
        }

        let vx = slice_windows(&xs, &val_idx, cfg.seq_len, cfg.enc_in, "val_x")?;
        let vy = slice_windows(&ys, &val_idx, cfg.pred_len, cfg.c_out, "val_y")?
            .affine(scale, mean)
            .map_err(|e| glw_c_err(TIMEMIXER_ID, "val_y", e))?;
        let vm = marks_all
            .as_ref()
            .map(|m| slice_marks(m, &val_idx))
            .transpose()?;
        let snap = opt
            .snapshot_map(TIMEMIXER_ID)
            .map_err(GraphLfWorldError::from)?;
        let val_model = TimeMixer::from_named(cfg.clone(), &snap, Some(&init_bufs))?;
        let vp = val_model
            .forward(&vx, vm.as_ref(), None, None, None)?
            .affine(scale, mean)
            .map_err(|e| glw_c_err(TIMEMIXER_ID, "val_pred", e))?;
        let (vmae, vrmse) =
            mae_rmse_f64(&vp, &vy, TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;
        val_maes.push(vmae);
        val_rmses.push(vrmse);
        if vrmse < best_rmse {
            best_rmse = vrmse;
            selected_epoch = epoch;
            best_params = snap;
        }
    }

    let best_model = TimeMixer::from_named(cfg.clone(), &best_params, Some(&init_bufs))?;
    let tx = slice_windows(&xs, &test_idx, cfg.seq_len, cfg.enc_in, "test_x")?;
    let ty = slice_windows(&ys, &test_idx, cfg.pred_len, cfg.c_out, "test_y")?
        .affine(scale, mean)
        .map_err(|e| glw_c_err(TIMEMIXER_ID, "test_y", e))?;
    let tm = marks_all
        .as_ref()
        .map(|m| slice_marks(m, &test_idx))
        .transpose()?;
    let tp = best_model
        .forward(&tx, tm.as_ref(), None, None, None)?
        .affine(scale, mean)
        .map_err(|e| glw_c_err(TIMEMIXER_ID, "test_pred", e))?;
    let (test_mae, test_rmse) =
        mae_rmse_f64(&tp, &ty, TIMEMIXER_ID).map_err(GraphLfWorldError::from)?;

    let st_bytes = best_model.to_safetensors_bytes()?;
    let reloaded = TimeMixer::from_safetensors_bytes(cfg.clone(), &st_bytes)?;
    let rtp = reloaded
        .forward(&tx, tm.as_ref(), None, None, None)?
        .affine(scale, mean)
        .map_err(|e| glw_c_err(TIMEMIXER_ID, "reloaded_test_pred", e))?;

    let mut bad_params = best_params;
    let mut bad_bufs = init_bufs;
    let removed_p = bad_params.remove(missing_key).is_some();
    let removed_b = bad_bufs.remove(missing_key).is_some();
    if !removed_p && !removed_b {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "missing_key",
            TIMEMIXER_ID,
            "missing_key 不存在于模型状态字典",
        ));
    }
    let missing_key_error = match TimeMixer::from_named(cfg, &bad_params, Some(&bad_bufs)) {
        Err(e) if e.kind == GraphLfWorldErrorKind::IncompatibleCheckpoint => "missing_key",
        Ok(_) => {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                "missing_key",
                TIMEMIXER_ID,
                "缺失关键权重未被严格加载拦截",
            ));
        }
        Err(e) => return Err(e),
    };

    let first_pred = first_pred.ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "train_idx",
            TIMEMIXER_ID,
            "训练未执行任何批次",
        )
    })?;
    let input_gradient = input_gradient.ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            "input_gradient",
            TIMEMIXER_ID,
            "缺少首步输入梯度",
        )
    })?;
    let first_grad_l2 = first_grad_l2.ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            "first_grad_l2",
            TIMEMIXER_ID,
            "缺少首步梯度范数",
        )
    })?;
    let first_updated_l2 = first_updated_l2.ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            "first_updated_l2",
            TIMEMIXER_ID,
            "缺少首步更新后参数范数",
        )
    })?;
    let key_w = key_w.ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::Tensor,
            "key_updated_weights",
            TIMEMIXER_ID,
            "缺少首步关键权重快照",
        )
    })?;

    Ok(json!({
        "mean": mean,
        "scale": scale,
        "initial_weights_sha256": init_sha,
        "batch_losses": batch_losses,
        "first_pred": first_pred,
        "input_gradient": input_gradient,
        "first_grad_l2": first_grad_l2,
        "first_updated_l2": first_updated_l2,
        "key_updated_weights": key_w,
        "selected_epoch": selected_epoch,
        "val_maes": val_maes,
        "val_rmses": val_rmses,
        "test_pred": tensor_to_json(&tp, TIMEMIXER_ID, "test_pred").map_err(GraphLfWorldError::from)?,
        "test_mae": test_mae,
        "test_rmse": test_rmse,
        "reloaded_test_pred": tensor_to_json(&rtp, TIMEMIXER_ID, "reloaded_test_pred").map_err(GraphLfWorldError::from)?,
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
        "tasks" => run_tasks(inputs, ctx),
        "train_401" | "train_402" | "train_403" => run_train(inputs, ctx),
        _ => Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "branch",
            TIMEMIXER_ID,
            "不支持的 TimeMixer 参考分支",
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::path::Path;

    use candle_core::{Device, Tensor};
    use its_core::RunContext;
    use its_models::graph_lf_world::timemixer::{TimeMixer, TimeMixerConfig};
    use its_models::graph_lf_world::{
        GraphLfWorldErrorKind, GraphLfWorldModel, InitSpec, TIMEMIXER_ID,
    };
    use serde_json::{Value, json};

    use super::run_branch;

    fn load_json(rel: &str) -> Result<Value, String> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(rel);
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
                    let av = a.get(k).ok_or_else(|| format!("{path}.{k}: 缺少键"))?;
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
    fn timemixer_matches_frozen_reference_25_and_rules_cpu8() -> Result<(), String> {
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
            if rule["id"].as_str() != Some(TIMEMIXER_ID) {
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

        let item = ref_doc["items"][TIMEMIXER_ID]
            .as_object()
            .ok_or_else(|| "25.json 缺少 TimeMixer 条目".to_owned())?;

        let branch_tasks = [
            ("contract", "long_term_forecast"),
            ("tasks", "multi_task"),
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
    fn timemixer_wave_b_reuse_prefix_buffers_and_error_checks() -> Result<(), String> {
        let cfg: TimeMixerConfig = serde_json::from_value(json!({
            "task_name": "long_term_forecast",
            "seq_len": 12,
            "label_len": 4,
            "pred_len": 4,
            "down_sampling_window": 2,
            "down_sampling_layers": 1,
            "down_sampling_method": "avg",
            "channel_independence": 0,
            "e_layers": 1,
            "d_model": 8,
            "d_ff": 16,
            "enc_in": 3,
            "c_out": 3,
            "embed": "fixed",
            "freq": "t",
            "dropout": 0.0,
            "use_norm": 1,
            "decomp_method": "moving_avg",
            "moving_avg": 3,
            "top_k": 5,
            "num_class": 2
        }))
        .map_err(|e| format!("配置反序列化失败: {e}"))?;

        let spec = InitSpec::default();
        let p_specs = TimeMixer::param_specs(&cfg).map_err(|e| e.to_string())?;
        let b_specs = TimeMixer::buffer_specs(&cfg).map_err(|e| e.to_string())?;
        let p_set: BTreeSet<String> = p_specs.iter().map(|(k, _)| k.clone()).collect();
        let b_set: BTreeSet<String> = b_specs.iter().map(|(k, _)| k.clone()).collect();
        // 参数与冻结缓冲键严格互斥；embed=fixed 含 pe 与 5 张固定查表
        assert!(p_set.is_disjoint(&b_set));
        assert_eq!(b_set.len(), 6);
        assert!(b_set.contains("enc_embedding.position_embedding.pe"));
        assert!(b_set.contains("enc_embedding.temporal_embedding.minute_embed.emb.weight"));
        assert!(!p_set.iter().any(|k| k.contains("temporal_embedding")));
        assert!(!p_set.iter().any(|k| k.contains("position_embedding")));

        // 带前缀初始化与重载（模拟 FutureCVAdapterTimeMixer 的 inner.* 前缀）
        let model = TimeMixer::init_with_prefix(cfg.clone(), &spec, 401, "inner", TIMEMIXER_ID)
            .map_err(|e| e.to_string())?;
        let mut parent_params = BTreeMap::new();
        model.insert_named_parameters_with_prefix("inner", &mut parent_params);
        parent_params.insert(
            "output_head.weight".to_owned(),
            Tensor::zeros((1, 3), candle_core::DType::F32, &Device::Cpu)
                .map_err(|e| e.to_string())?,
        );
        let mut parent_bufs = BTreeMap::new();
        model
            .insert_f32_buffers_with_prefix("inner", &mut parent_bufs)
            .map_err(|e| e.to_string())?;
        let reloaded = TimeMixer::from_prefixed(
            cfg.clone(),
            &parent_params,
            Some(&parent_bufs),
            "inner",
            TIMEMIXER_ID,
        )
        .map_err(|e| e.to_string())?;
        assert_eq!(
            model.weights_sha256().map_err(|e| e.to_string())?,
            reloaded.weights_sha256().map_err(|e| e.to_string())?
        );

        let rebound = model
            .rebind_prefixed_vars(&parent_params, "inner", TIMEMIXER_ID)
            .map_err(|e| e.to_string())?;
        assert_eq!(
            model.weights_sha256().map_err(|e| e.to_string())?,
            rebound.weights_sha256().map_err(|e| e.to_string())?
        );

        // safetensors 往返与缺键校验
        let bytes = model.to_safetensors_bytes().map_err(|e| e.to_string())?;
        let st_reloaded =
            TimeMixer::from_safetensors_bytes(cfg.clone(), &bytes).map_err(|e| e.to_string())?;
        assert_eq!(
            model.weights_sha256().map_err(|e| e.to_string())?,
            st_reloaded.weights_sha256().map_err(|e| e.to_string())?
        );

        let mut bad_bufs = model.f32_buffers().map_err(|e| e.to_string())?;
        bad_bufs.remove("enc_embedding.position_embedding.pe");
        let err = TimeMixer::from_named(cfg.clone(), &model.named_parameters(), Some(&bad_bufs))
            .err()
            .ok_or_else(|| "缺少 pe 缓冲应报错".to_owned())?;
        assert_eq!(err.kind, GraphLfWorldErrorKind::IncompatibleCheckpoint);

        // deny_unknown_fields 拒绝未知字段
        let unknown_cfg: Result<TimeMixerConfig, _> = serde_json::from_value(json!({
            "seq_len": 12,
            "enc_in": 3,
            "unexpected_field": 1
        }));
        assert!(unknown_cfg.is_err());

        // 未知分支拒载
        let ctx = RunContext::new(64 << 20, None);
        let br_err = run_branch("unknown_branch", &json!({}), &ctx)
            .err()
            .ok_or_else(|| "未知分支应报错".to_owned())?;
        assert_eq!(br_err.kind, GraphLfWorldErrorKind::InvalidInput);
        Ok(())
    }

    #[test]
    fn timemixer_ci_grad_max_pool_backward_and_learned_embed() -> Result<(), String> {
        use crate::mamba::AdamOptimizer;
        use candle_core::Var;

        let make_cfg = |ci: usize, method: &str, embed: &str| -> Result<TimeMixerConfig, String> {
            serde_json::from_value(json!({
                "task_name": "long_term_forecast",
                "seq_len": 12,
                "label_len": 4,
                "pred_len": 4,
                "down_sampling_window": 2,
                "down_sampling_layers": 2,
                "down_sampling_method": method,
                "channel_independence": ci,
                "e_layers": 1,
                "d_model": 8,
                "d_ff": 16,
                "enc_in": 3,
                "c_out": 3,
                "embed": embed,
                "freq": "t",
                "dropout": 0.0,
                "use_norm": 1,
                "decomp_method": "moving_avg",
                "moving_avg": 3,
                "top_k": 5,
                "num_class": 2
            }))
            .map_err(|e| format!("配置反序列化失败: {e}"))
        };

        let spec = InitSpec::default();
        let x_data: Vec<f32> = (0..(2 * 12 * 3))
            .map(|i| ((i as f32) * 0.17).sin() + 0.05 * (i as f32))
            .collect();
        let x = Tensor::from_vec(x_data, (2, 12, 3), &Device::Cpu).map_err(|e| e.to_string())?;
        let marks_f = crate::graph_lf_world::build_fixed_marks_tensor(2, 12, 1, TIMEMIXER_ID)
            .map_err(|e| e.to_string())?;
        let marks_tf = crate::graph_lf_world::build_timef_marks_tensor(2, 12, 5, 0.3, TIMEMIXER_ID)
            .map_err(|e| e.to_string())?;

        // channel_independence=1 时 out_cross_layer 获得非零梯度，且 max 下采样反传可达
        let cfg_ci_max = make_cfg(1, "max", "timeF")?;
        let m_ci = TimeMixer::init(cfg_ci_max, &spec, 401).map_err(|e| e.to_string())?;
        let opt_ci = AdamOptimizer::new(&m_ci.named_parameters(), 1e-3, TIMEMIXER_ID)
            .map_err(|e| e.to_string())?;
        let m_ci_w = m_ci
            .rebind_vars(&opt_ci.params_map())
            .map_err(|e| e.to_string())?;
        let x_var = Var::from_tensor(&x).map_err(|e| e.to_string())?;
        let out_ci = m_ci_w
            .forward(x_var.as_tensor(), Some(&marks_tf), None, None, None)
            .map_err(|e| e.to_string())?;
        let grads_ci = out_ci
            .sum_all()
            .and_then(|s| s.backward())
            .map_err(|e| e.to_string())?;
        let gl2 = opt_ci
            .grad_l2_map(&grads_ci, TIMEMIXER_ID)
            .map_err(|e| e.to_string())?;
        let out_cross_grad = gl2
            .get("pdm_blocks.0.out_cross_layer.0.weight")
            .and_then(Value::as_f64)
            .ok_or_else(|| "缺少 out_cross_layer 梯度".to_owned())?;
        assert!(out_cross_grad > 0.0);
        let x_grad = grads_ci
            .get(x_var.as_tensor())
            .ok_or_else(|| "max 池化缺少输入梯度".to_owned())?;
        assert!(
            crate::mamba::tensor_l2_f64(x_grad, TIMEMIXER_ID, "xg").map_err(|e| e.to_string())?
                > 0.0
        );

        // embed="learned" 可训练时间嵌入表支持反向传播
        let cfg_learn = make_cfg(0, "avg", "learned")?;
        let m_learn = TimeMixer::init(cfg_learn, &spec, 401).map_err(|e| e.to_string())?;
        let opt_l = AdamOptimizer::new(&m_learn.named_parameters(), 1e-3, TIMEMIXER_ID)
            .map_err(|e| e.to_string())?;
        let m_learn_w = m_learn
            .rebind_vars(&opt_l.params_map())
            .map_err(|e| e.to_string())?;
        let out_l = m_learn_w
            .forward(&x, Some(&marks_f), None, None, None)
            .map_err(|e| e.to_string())?;
        let grads_l = out_l
            .sum_all()
            .and_then(|s| s.backward())
            .map_err(|e| e.to_string())?;
        let gl2_l = opt_l
            .grad_l2_map(&grads_l, TIMEMIXER_ID)
            .map_err(|e| e.to_string())?;
        for k in [
            "enc_embedding.temporal_embedding.minute_embed.weight",
            "enc_embedding.temporal_embedding.hour_embed.weight",
            "enc_embedding.temporal_embedding.weekday_embed.weight",
            "enc_embedding.temporal_embedding.day_embed.weight",
            "enc_embedding.temporal_embedding.month_embed.weight",
        ] {
            let g = gl2_l
                .get(k)
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("缺少 {k} 梯度"))?;
            assert!(g > 0.0, "{k} 梯度应为正");
        }

        // 校验 from_named 对多键与形状不符的严格拦截
        let cfg_check = make_cfg(0, "avg", "timeF")?;
        let m_check = TimeMixer::init(cfg_check.clone(), &spec, 401).map_err(|e| e.to_string())?;
        let mut extra_params = m_check.named_parameters();
        extra_params.insert(
            "unexpected.weight".to_owned(),
            Tensor::zeros((1,), candle_core::DType::F32, &Device::Cpu)
                .map_err(|e| e.to_string())?,
        );
        let extra_err = TimeMixer::from_named(cfg_check.clone(), &extra_params, None)
            .err()
            .ok_or_else(|| "多键应报错".to_owned())?;
        assert_eq!(
            extra_err.kind,
            GraphLfWorldErrorKind::IncompatibleCheckpoint
        );

        let mut bad_shape = m_check.named_parameters();
        bad_shape.insert(
            "projection_layer.bias".to_owned(),
            Tensor::zeros((99,), candle_core::DType::F32, &Device::Cpu)
                .map_err(|e| e.to_string())?,
        );
        let shape_err = TimeMixer::from_named(cfg_check, &bad_shape, None)
            .err()
            .ok_or_else(|| "错误形状应报错".to_owned())?;
        assert_eq!(
            shape_err.kind,
            GraphLfWorldErrorKind::IncompatibleCheckpoint
        );

        // slice_windows 在 c_out > row.len() 时返回 InvalidInput 而非越界 panic
        let narrow_win = vec![vec![vec![1.0_f32, 2.0]; 4]];
        let slice_err = super::slice_windows(&narrow_win, &[0], 4, 3, "batch_y")
            .err()
            .ok_or_else(|| "超宽切片应报错".to_owned())?;
        assert_eq!(slice_err.kind, GraphLfWorldErrorKind::InvalidInput);
        Ok(())
    }
}
