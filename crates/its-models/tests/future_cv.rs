#![cfg(feature = "future-cv")]
//! #20 候选响应模型、适配器与独立质量头的公共边界集成测试。

use std::collections::BTreeMap;

use candle_core::{DType, Device, Tensor, Var};
use its_core::RunContext;
use its_models::attention::PatchKwargs;
use its_models::future_cv::package::{load_inference, save_inference};
use its_models::future_cv::{
    Buffers, FUTURE_CV_ADAPTER_ITRANSFORMER_ID, FUTURE_CV_ADAPTER_PATCHTST_ID,
    FUTURE_CV_GRU_CONCAT_ID, FUTURE_CV_GRU_ENC_DEC_ID, FutureCvConfig, FutureCvErrorKind,
    FutureCvInputs, FutureCvModel, FutureCvOutput, Named, PositionSpec, Respond,
};

fn base_config(seq_len: usize, stage: &str) -> FutureCvConfig {
    FutureCvConfig {
        seq_len,
        label_len: 3,
        pred_len: 3,
        n_hist_features: 3,
        n_future_cv_features: 2,
        n_quality_features: (stage != "process_pretrain").then_some(2),
        n_process_context_features: (stage == "process_pretrain").then_some(2),
        c_out: 2,
        d_model: 4,
        n_heads: 2,
        e_layers: 1,
        d_layers: 1,
        d_ff: 8,
        dropout: 0.0,
        task_name: "long_term_forecast".to_owned(),
        embed: "fixed".to_owned(),
        freq: "t".to_owned(),
        activation: "gelu".to_owned(),
        moving_avg: 3,
        factor: 3,
        distil: true,
        patch_len: 4,
        stride: 2,
        world_model_stage: stage.to_owned(),
        gru_future_cv_residual_baseline_enabled: false,
        main_residual_scale: 0.5,
    }
}

fn fill_tensor(shape: &[usize], seed: f32) -> Tensor {
    let total: usize = shape.iter().product();
    let data: Vec<f32> = (0..total)
        .map(|i| (((i as f32 * 0.173) + seed).sin()) * 0.25)
        .collect();
    Tensor::from_vec(data, shape, &Device::Cpu).expect("tensor")
}

fn quality_head_params(
    process_dim: usize,
    quality_dim: usize,
    d_model: usize,
    zero_out: bool,
) -> Named {
    let h = d_model.max(16);
    let mut m = Named::new();
    m.insert(
        "quality_head.network.0.weight".into(),
        Tensor::ones(&[process_dim + quality_dim], DType::F32, &Device::Cpu).unwrap(),
    );
    m.insert(
        "quality_head.network.0.bias".into(),
        Tensor::zeros(&[process_dim + quality_dim], DType::F32, &Device::Cpu).unwrap(),
    );
    m.insert(
        "quality_head.network.1.weight".into(),
        fill_tensor(&[h, process_dim + quality_dim], 0.3),
    );
    m.insert("quality_head.network.1.bias".into(), fill_tensor(&[h], 0.4));
    if zero_out {
        m.insert(
            "quality_head.network.4.weight".into(),
            Tensor::zeros(&[1, h], DType::F32, &Device::Cpu).unwrap(),
        );
        m.insert(
            "quality_head.network.4.bias".into(),
            Tensor::zeros(&[1], DType::F32, &Device::Cpu).unwrap(),
        );
    } else {
        m.insert(
            "quality_head.network.4.weight".into(),
            fill_tensor(&[1, h], 0.5),
        );
        m.insert("quality_head.network.4.bias".into(), fill_tensor(&[1], 0.6));
    }
    m
}

fn enc_dec_params(with_quality: bool, zero_out: bool) -> Named {
    let mut m = Named::new();
    m.insert("encoder.weight_ih_l0".into(), fill_tensor(&[12, 3], 0.1));
    m.insert("encoder.weight_hh_l0".into(), fill_tensor(&[12, 4], 0.2));
    m.insert("encoder.bias_ih_l0".into(), fill_tensor(&[12], 0.3));
    m.insert("encoder.bias_hh_l0".into(), fill_tensor(&[12], 0.4));
    m.insert("head.0.weight".into(), fill_tensor(&[4], 0.5));
    m.insert("head.0.bias".into(), fill_tensor(&[4], 0.6));
    m.insert("head.1.weight".into(), fill_tensor(&[8, 4], 0.7));
    m.insert("head.1.bias".into(), fill_tensor(&[8], 0.8));
    m.insert("head.4.weight".into(), fill_tensor(&[6, 8], 0.9));
    m.insert("head.4.bias".into(), fill_tensor(&[6], 1.0));
    if with_quality {
        m.extend(quality_head_params(2, 2, 4, zero_out));
    }
    m
}

fn concat_params(with_quality: bool, zero_out: bool) -> Named {
    let mut m = Named::new();
    m.insert("encoder.weight_ih_l0".into(), fill_tensor(&[12, 3], 0.1));
    m.insert("encoder.weight_hh_l0".into(), fill_tensor(&[12, 4], 0.2));
    m.insert("encoder.bias_ih_l0".into(), fill_tensor(&[12], 0.3));
    m.insert("encoder.bias_hh_l0".into(), fill_tensor(&[12], 0.4));
    m.insert("decoder.0.weight".into(), fill_tensor(&[6], 0.5));
    m.insert("decoder.0.bias".into(), fill_tensor(&[6], 0.6));
    m.insert("decoder.1.weight".into(), fill_tensor(&[8, 6], 0.7));
    m.insert("decoder.1.bias".into(), fill_tensor(&[8], 0.8));
    m.insert("decoder.4.weight".into(), fill_tensor(&[2, 8], 0.9));
    m.insert("decoder.4.bias".into(), fill_tensor(&[2], 1.0));
    m.insert("quality_bias.weight".into(), fill_tensor(&[2, 2], 1.1));
    m.insert("quality_bias.bias".into(), fill_tensor(&[2], 1.2));
    if with_quality {
        m.extend(quality_head_params(2, 2, 4, zero_out));
    }
    m
}

fn encoder_layer_params(prefix: &str, seed: f32) -> Named {
    let mut m = Named::new();
    for proj in [
        "query_projection",
        "key_projection",
        "value_projection",
        "out_projection",
    ] {
        m.insert(
            format!("{prefix}.attention.{proj}.weight"),
            fill_tensor(&[4, 4], seed + 0.1),
        );
        m.insert(
            format!("{prefix}.attention.{proj}.bias"),
            fill_tensor(&[4], seed + 0.2),
        );
    }
    m.insert(
        format!("{prefix}.conv1.weight"),
        fill_tensor(&[8, 4, 1], seed + 0.3),
    );
    m.insert(
        format!("{prefix}.conv1.bias"),
        fill_tensor(&[8], seed + 0.4),
    );
    m.insert(
        format!("{prefix}.conv2.weight"),
        fill_tensor(&[4, 8, 1], seed + 0.5),
    );
    m.insert(
        format!("{prefix}.conv2.bias"),
        fill_tensor(&[4], seed + 0.6),
    );
    m.insert(
        format!("{prefix}.norm1.weight"),
        Tensor::ones(&[4], DType::F32, &Device::Cpu).unwrap(),
    );
    m.insert(
        format!("{prefix}.norm1.bias"),
        Tensor::zeros(&[4], DType::F32, &Device::Cpu).unwrap(),
    );
    m.insert(
        format!("{prefix}.norm2.weight"),
        Tensor::ones(&[4], DType::F32, &Device::Cpu).unwrap(),
    );
    m.insert(
        format!("{prefix}.norm2.bias"),
        Tensor::zeros(&[4], DType::F32, &Device::Cpu).unwrap(),
    );
    m
}

fn adapter_it_params(with_quality: bool, zero_out: bool) -> Named {
    let mut m = Named::new();
    m.insert(
        "inner.enc_embedding.value_embedding.weight".into(),
        fill_tensor(&[4, 6], 0.2),
    );
    m.insert(
        "inner.enc_embedding.value_embedding.bias".into(),
        fill_tensor(&[4], 0.3),
    );
    m.extend(encoder_layer_params("inner.encoder.attn_layers.0", 0.5));
    m.insert(
        "inner.encoder.norm.weight".into(),
        Tensor::ones(&[4], DType::F32, &Device::Cpu).unwrap(),
    );
    m.insert(
        "inner.encoder.norm.bias".into(),
        Tensor::zeros(&[4], DType::F32, &Device::Cpu).unwrap(),
    );
    m.insert("inner.projection.weight".into(), fill_tensor(&[3, 4], 0.7));
    m.insert("inner.projection.bias".into(), fill_tensor(&[3], 0.8));
    m.insert("output_head.weight".into(), fill_tensor(&[2, 5], 0.9));
    m.insert("output_head.bias".into(), fill_tensor(&[2], 1.0));
    m.insert("quality_bias.weight".into(), fill_tensor(&[2, 2], 1.1));
    m.insert("quality_bias.bias".into(), fill_tensor(&[2], 1.2));
    if with_quality {
        m.extend(quality_head_params(2, 2, 4, zero_out));
    }
    m
}

fn adapter_pt_params_and_buffers(with_quality: bool, zero_out: bool) -> (Named, Buffers) {
    let mut m = Named::new();
    m.insert(
        "inner.patch_embedding.value_embedding.weight".into(),
        fill_tensor(&[4, 16], 0.2),
    );
    m.extend(encoder_layer_params("inner.encoder.attn_layers.0", 0.6));
    m.insert(
        "inner.encoder.norm.1.weight".into(),
        Tensor::ones(&[4], DType::F32, &Device::Cpu).unwrap(),
    );
    m.insert(
        "inner.encoder.norm.1.bias".into(),
        Tensor::zeros(&[4], DType::F32, &Device::Cpu).unwrap(),
    );
    m.insert("inner.head.linear.weight".into(), fill_tensor(&[3, 8], 0.7));
    m.insert("inner.head.linear.bias".into(), fill_tensor(&[3], 0.8));
    m.insert("output_head.weight".into(), fill_tensor(&[2, 5], 0.9));
    m.insert("output_head.bias".into(), fill_tensor(&[2], 1.0));
    m.insert("quality_bias.weight".into(), fill_tensor(&[2, 2], 1.1));
    m.insert("quality_bias.bias".into(), fill_tensor(&[2], 1.2));
    if with_quality {
        m.extend(quality_head_params(2, 2, 4, zero_out));
    }
    let mut buffers = Buffers::default();
    buffers.floats.insert(
        "inner.encoder.norm.1.running_mean".into(),
        Tensor::zeros(&[4], DType::F32, &Device::Cpu).unwrap(),
    );
    buffers.floats.insert(
        "inner.encoder.norm.1.running_var".into(),
        Tensor::ones(&[4], DType::F32, &Device::Cpu).unwrap(),
    );
    buffers
        .ints
        .insert("inner.encoder.norm.1.num_batches_tracked".into(), 0);
    (m, buffers)
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    a.sub(b)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .into_iter()
        .fold(0.0_f32, f32::max)
}

#[test]
fn respond_capability_and_negative_vs_positive_control() {
    let x_hist = fill_tensor(&[2, 6, 3], 1.5);
    let q_ctx = fill_tensor(&[2, 2], 2.0);
    let fcv = fill_tensor(&[2, 3, 2], 2.5);
    let fcv_alt = (&fcv + 1.5).unwrap();
    let y_base = Tensor::zeros(&[2, 3, 2], DType::F32, &Device::Cpu).unwrap();

    let enc = FutureCvModel::from_named(
        FUTURE_CV_GRU_ENC_DEC_ID,
        base_config(6, "joint"),
        enc_dec_params(true, true),
        &Buffers::default(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(!enc.can_respond());
    assert_eq!(
        enc.require_respond().err().unwrap().kind,
        FutureCvErrorKind::UnsupportedCapability
    );
    let out1 = enc
        .forward_eval(&FutureCvInputs::new(
            &x_hist,
            &q_ctx,
            &fcv,
            Some(&y_base),
            None,
        ))
        .unwrap();
    let out2 = enc
        .forward_eval(&FutureCvInputs::new(
            &x_hist,
            &q_ctx,
            &fcv_alt,
            Some(&y_base),
            None,
        ))
        .unwrap();
    let (m1, q1) = match out1 {
        FutureCvOutput::Joint {
            y_main, y_quality, ..
        } => (y_main, y_quality),
        _ => panic!("expected joint"),
    };
    let m2 = out2.y_main().clone();
    assert_eq!(max_abs_diff(&m1, &m2), 0.0);
    assert_eq!(max_abs_diff(&q1, &Tensor::zeros_like(&q1).unwrap()), 0.0);

    // 确认 future_cv 输入梯度在负对照模型中为 None。
    let fcv_var = Var::from_tensor(&fcv).unwrap();
    let enc_out = enc
        .forward_eval(&FutureCvInputs::new(
            &x_hist,
            &q_ctx,
            fcv_var.as_tensor(),
            None,
            None,
        ))
        .unwrap();
    let grads = enc_out.y_main().sum_all().unwrap().backward().unwrap();
    assert!(grads.get(fcv_var.as_tensor()).is_none());

    // 正对照 + 残差模式校验。
    let concat = FutureCvModel::from_named(
        FUTURE_CV_GRU_CONCAT_ID,
        base_config(6, "joint"),
        concat_params(true, true),
        &Buffers::default(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(concat.can_respond());
    let responder = concat.require_respond().unwrap();
    let c1 = responder
        .respond_forward(&FutureCvInputs::new(&x_hist, &q_ctx, &fcv, None, None))
        .unwrap();
    let c2 = responder
        .respond_forward(&FutureCvInputs::new(&x_hist, &q_ctx, &fcv_alt, None, None))
        .unwrap();
    assert!(max_abs_diff(c1.y_main(), c2.y_main()) > 1e-5);

    let mut res_cfg = base_config(6, "joint");
    res_cfg.gru_future_cv_residual_baseline_enabled = true;
    res_cfg.main_residual_scale = 0.0;
    let res_zero = FutureCvModel::from_named(
        FUTURE_CV_GRU_CONCAT_ID,
        res_cfg,
        concat_params(true, true),
        &Buffers::default(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert_eq!(
        res_zero
            .forward_eval(&FutureCvInputs::new(&x_hist, &q_ctx, &fcv, None, None))
            .unwrap_err()
            .kind,
        FutureCvErrorKind::InvalidInput
    );
    assert_eq!(
        res_zero
            .forward_eval(&FutureCvInputs::new(
                &x_hist,
                &q_ctx,
                &fcv,
                Some(&Tensor::zeros(&[2, 1, 2], DType::F32, &Device::Cpu).unwrap()),
                None
            ))
            .unwrap_err()
            .kind,
        FutureCvErrorKind::InvalidInput
    );
    let shifted = Tensor::full(2.0_f32, &[2, 3, 2], &Device::Cpu).unwrap();
    let rz = res_zero
        .forward_eval(&FutureCvInputs::new(
            &x_hist,
            &q_ctx,
            &fcv,
            Some(&shifted),
            None,
        ))
        .unwrap();
    assert_eq!(max_abs_diff(rz.y_main(), &shifted), 0.0);
    assert!(rz.aux().is_some());
}

#[test]
fn quality_head_isolation_legacy_compat_and_process_pretrain() {
    let x_hist = fill_tensor(&[2, 6, 3], 1.5);
    let q_ctx = fill_tensor(&[2, 2], 2.0);
    let fcv = fill_tensor(&[2, 3, 2], 2.5);

    let concat = FutureCvModel::from_named(
        FUTURE_CV_GRU_CONCAT_ID,
        base_config(6, "joint"),
        concat_params(true, false),
        &Buffers::default(),
        &BTreeMap::new(),
    )
    .unwrap();
    let out = concat
        .forward_eval(&FutureCvInputs::new(&x_hist, &q_ctx, &fcv, None, None))
        .unwrap();
    let FutureCvOutput::Joint { y_quality, .. } = out else {
        panic!("expected joint");
    };
    let loss = y_quality
        .sub(&Tensor::ones_like(&y_quality).unwrap())
        .unwrap()
        .sqr()
        .unwrap()
        .mean_all()
        .unwrap();
    let grads = loss.backward().unwrap();
    let mut proc_max = 0.0_f32;
    let mut head_max = 0.0_f32;
    for (name, p) in concat.parameters() {
        if let Some(g) = grads.get(p) {
            let m = g
                .abs()
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .into_iter()
                .fold(0.0_f32, f32::max);
            if name.starts_with("quality_head.") {
                head_max = head_max.max(m);
            } else {
                proc_max = proc_max.max(m);
            }
        }
    }
    assert_eq!(proc_max, 0.0);
    assert!(head_max > 0.0);

    // 旧检查点（全缺 quality_head）可兼容加载，半缺必须拒绝。
    let legacy_params = concat_params(false, true);
    let loaded = FutureCvModel::from_legacy_compat(
        FUTURE_CV_GRU_CONCAT_ID,
        base_config(6, "joint"),
        legacy_params.clone(),
        &Buffers::default(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert_eq!(loaded.param_order().len(), concat.param_order().len());

    let mut partial = concat_params(true, true);
    partial.remove("quality_head.network.4.bias");
    assert_eq!(
        FutureCvModel::from_legacy_compat(
            FUTURE_CV_GRU_CONCAT_ID,
            base_config(6, "joint"),
            partial,
            &Buffers::default(),
            &BTreeMap::new(),
        )
        .err()
        .unwrap()
        .kind,
        FutureCvErrorKind::IncompatibleCheckpoint
    );

    // process_pretrain 不含 quality_head 且返回单张量。
    let proc = FutureCvModel::from_named(
        FUTURE_CV_GRU_CONCAT_ID,
        base_config(6, "process_pretrain"),
        legacy_params,
        &Buffers::default(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(matches!(
        proc.forward_eval(&FutureCvInputs::new(&x_hist, &q_ctx, &fcv, None, None))
            .unwrap(),
        FutureCvOutput::ProcessOnly { .. }
    ));
}

#[test]
fn adapters_padding_defaults_and_safetensors_package_roundtrip() {
    let x_hist_it = fill_tensor(&[2, 6, 3], 0.9);
    let q_ctx = fill_tensor(&[2, 2], 1.1);
    let fcv = fill_tensor(&[2, 3, 2], 1.3);

    let it = FutureCvModel::from_named(
        FUTURE_CV_ADAPTER_ITRANSFORMER_ID,
        base_config(6, "joint"),
        adapter_it_params(true, true),
        &Buffers::default(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(it.can_respond());
    assert!(!it.has_inplace_input_backward_error());
    let (x_enc, x_mark, pad_steps) = it.build_inner_inputs(&x_hist_it, &fcv).unwrap();
    assert_eq!(pad_steps, 3);
    assert_eq!(x_enc.dims(), &[2, 6, 5]);
    assert_eq!(x_mark.dims(), &[2, 6, 5]);

    let mut bad_cfg = base_config(2, "joint");
    bad_cfg.pred_len = 4;
    let bad_it = FutureCvModel::from_named(
        FUTURE_CV_ADAPTER_ITRANSFORMER_ID,
        bad_cfg,
        {
            let mut p = adapter_it_params(true, true);
            p.insert(
                "inner.enc_embedding.value_embedding.weight".into(),
                fill_tensor(&[4, 2], 0.2),
            );
            p.insert("inner.projection.weight".into(), fill_tensor(&[4, 4], 0.7));
            p.insert("inner.projection.bias".into(), fill_tensor(&[4], 0.8));
            p
        },
        &Buffers::default(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(!bad_it.can_respond());
    assert_eq!(
        bad_it.require_respond().err().unwrap().kind,
        FutureCvErrorKind::UnsupportedCapability
    );
    assert_eq!(
        bad_it
            .forward_eval(&FutureCvInputs::new(
                &fill_tensor(&[2, 2, 3], 0.1),
                &q_ctx,
                &fill_tensor(&[2, 4, 2], 0.2),
                None,
                None,
            ))
            .unwrap_err()
            .kind,
        FutureCvErrorKind::InvalidInput
    );

    // PatchTST 适配器忽略配置 patch_len=4/stride=2，固定使用 PatchKwargs::default() (16, 8)。
    let (pt_params, pt_bufs) = adapter_pt_params_and_buffers(true, true);
    let mut pt = FutureCvModel::from_named(
        FUTURE_CV_ADAPTER_PATCHTST_ID,
        base_config(16, "joint"),
        pt_params,
        &pt_bufs,
        &BTreeMap::<String, PositionSpec>::new(),
    )
    .unwrap();
    assert_eq!(
        pt.inner_patch_kwargs(),
        Some(PatchKwargs {
            patch_len: 16,
            stride: 8
        })
    );
    assert!(pt.has_inplace_input_backward_error());
    assert!(pt.can_respond());
    let x_hist_pt = fill_tensor(&[2, 16, 3], 0.7);
    let out_before = pt
        .forward(
            &FutureCvInputs::new(&x_hist_pt, &q_ctx, &fcv, None, None),
            false,
        )
        .unwrap();

    // safetensors 编解码精确还原 + 推理包往返。
    let bytes = pt.encode_safetensors().unwrap();
    let decoded = FutureCvModel::decode_safetensors(
        FUTURE_CV_ADAPTER_PATCHTST_ID,
        base_config(16, "joint"),
        &bytes,
    )
    .unwrap();
    let out_after = decoded
        .forward_eval(&FutureCvInputs::new(&x_hist_pt, &q_ctx, &fcv, None, None))
        .unwrap();
    assert_eq!(max_abs_diff(out_before.y_main(), out_after.y_main()), 0.0);

    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let ctx = RunContext::new(32 << 20, None);
    save_inference(&pt, &pkg, &ctx).unwrap();
    let pin = its_models::PackagePin::capture(&pkg, &ctx).unwrap();
    let reloaded = load_inference(
        &pkg,
        FUTURE_CV_ADAPTER_PATCHTST_ID,
        base_config(16, "joint"),
        &pin,
        &ctx,
    )
    .unwrap();
    let out_pkg = reloaded
        .forward_eval(&FutureCvInputs::new(&x_hist_pt, &q_ctx, &fcv, None, None))
        .unwrap();
    assert_eq!(max_abs_diff(out_before.y_main(), out_pkg.y_main()), 0.0);

    // 确认 exact param_order 与 PyTorch declared order 一致（frozen_names）。
    let concat = FutureCvModel::from_named(
        FUTURE_CV_GRU_CONCAT_ID,
        base_config(6, "joint"),
        concat_params(true, true),
        &Buffers::default(),
        &BTreeMap::new(),
    )
    .unwrap();
    let frozen: Vec<&str> = concat
        .param_order()
        .iter()
        .filter(|k| !k.starts_with("quality_head."))
        .map(String::as_str)
        .collect();
    assert_eq!(
        frozen,
        vec![
            "encoder.weight_ih_l0",
            "encoder.weight_hh_l0",
            "encoder.bias_ih_l0",
            "encoder.bias_hh_l0",
            "decoder.0.weight",
            "decoder.0.bias",
            "decoder.1.weight",
            "decoder.1.bias",
            "decoder.4.weight",
            "decoder.4.bias",
            "quality_bias.weight",
            "quality_bias.bias",
        ]
    );
}

#[test]
fn strict_config_residual_respond_dropout_and_legacy_hidden_weights() {
    let x_hist = fill_tensor(&[2, 6, 3], 1.5);
    let q_ctx = fill_tensor(&[2, 2], 2.0);
    let fcv = fill_tensor(&[2, 3, 2], 2.5);
    let y_base = Tensor::zeros(&[2, 3, 2], DType::F32, &Device::Cpu).unwrap();

    // 残差模式且缩放为 0 时不得声明 Respond。
    let mut res_cfg = base_config(6, "joint");
    res_cfg.gru_future_cv_residual_baseline_enabled = true;
    res_cfg.main_residual_scale = 0.0;
    let res_zero = FutureCvModel::from_named(
        FUTURE_CV_GRU_CONCAT_ID,
        res_cfg,
        concat_params(true, true),
        &Buffers::default(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(!res_zero.can_respond());
    assert_eq!(
        res_zero.require_respond().err().unwrap().kind,
        FutureCvErrorKind::UnsupportedCapability
    );
    match &res_zero {
        FutureCvModel::GruConcat(m) => {
            assert_eq!(
                Respond::respond_forward(
                    m,
                    &FutureCvInputs::new(&x_hist, &q_ctx, &fcv, Some(&y_base), None),
                )
                .unwrap_err()
                .kind,
                FutureCvErrorKind::UnsupportedCapability
            );
        }
        _ => panic!("expected GruConcat"),
    }

    // 训练态非零 dropout 必须在全部 4 类模型上显式拒绝。
    let mut drop_cfg = base_config(6, "joint");
    drop_cfg.dropout = 0.1;
    let mut drop_pt_cfg = base_config(16, "joint");
    drop_pt_cfg.dropout = 0.1;
    let (pt_params, pt_bufs) = adapter_pt_params_and_buffers(true, true);
    let mut models = [
        FutureCvModel::from_named(
            FUTURE_CV_GRU_ENC_DEC_ID,
            drop_cfg.clone(),
            enc_dec_params(true, true),
            &Buffers::default(),
            &BTreeMap::new(),
        )
        .unwrap(),
        FutureCvModel::from_named(
            FUTURE_CV_GRU_CONCAT_ID,
            drop_cfg.clone(),
            concat_params(true, true),
            &Buffers::default(),
            &BTreeMap::new(),
        )
        .unwrap(),
        FutureCvModel::from_named(
            FUTURE_CV_ADAPTER_ITRANSFORMER_ID,
            drop_cfg,
            adapter_it_params(true, true),
            &Buffers::default(),
            &BTreeMap::new(),
        )
        .unwrap(),
        FutureCvModel::from_named(
            FUTURE_CV_ADAPTER_PATCHTST_ID,
            drop_pt_cfg,
            pt_params,
            &pt_bufs,
            &BTreeMap::new(),
        )
        .unwrap(),
    ];
    for model in &mut models {
        let x = if model.id() == FUTURE_CV_ADAPTER_PATCHTST_ID {
            fill_tensor(&[2, 16, 3], 0.7)
        } else {
            x_hist.clone()
        };
        let err = model
            .forward(
                &FutureCvInputs::new(&x, &q_ctx, &fcv, Some(&y_base), None),
                true,
            )
            .unwrap_err();
        assert_eq!(err.kind, FutureCvErrorKind::InvalidConfig, "{}", model.id());
    }

    // 非法 world_model_stage 与未知 JSON 字段必须拒绝。
    let mut bad_stage = base_config(6, "joint");
    bad_stage.world_model_stage = "unknown_stage".to_owned();
    assert_eq!(
        bad_stage.stage().unwrap_err().kind,
        FutureCvErrorKind::InvalidConfig
    );
    assert_eq!(
        FutureCvModel::from_legacy_compat(
            FUTURE_CV_GRU_CONCAT_ID,
            bad_stage.clone(),
            concat_params(false, true),
            &Buffers::default(),
            &BTreeMap::new(),
        )
        .err()
        .unwrap()
        .kind,
        FutureCvErrorKind::InvalidConfig
    );
    assert_eq!(
        FutureCvModel::from_named(
            FUTURE_CV_GRU_CONCAT_ID,
            bad_stage,
            concat_params(true, true),
            &Buffers::default(),
            &BTreeMap::new(),
        )
        .err()
        .unwrap()
        .kind,
        FutureCvErrorKind::InvalidConfig
    );
    let mut raw_cfg = serde_json::to_value(base_config(6, "joint")).unwrap();
    raw_cfg
        .as_object_mut()
        .unwrap()
        .insert("unexpected_key".to_owned(), serde_json::json!(1));
    assert!(serde_json::from_value::<FutureCvConfig>(raw_cfg).is_err());

    // legacy 兼容默认权重：隐藏层 network.1.weight 非零，输出层 network.4 与评估输出保持严格 0。
    let legacy = FutureCvModel::from_legacy_compat(
        FUTURE_CV_GRU_CONCAT_ID,
        base_config(6, "joint"),
        concat_params(false, true),
        &Buffers::default(),
        &BTreeMap::new(),
    )
    .unwrap();
    let h1_max = legacy.parameters()["quality_head.network.1.weight"]
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .into_iter()
        .fold(0.0_f32, f32::max);
    let out_w_max = legacy.parameters()["quality_head.network.4.weight"]
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .into_iter()
        .fold(0.0_f32, f32::max);
    let out_b_max = legacy.parameters()["quality_head.network.4.bias"]
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .into_iter()
        .fold(0.0_f32, f32::max);
    assert!(h1_max > 0.0);
    assert_eq!(out_w_max, 0.0);
    assert_eq!(out_b_max, 0.0);
    let FutureCvOutput::Joint { y_quality, .. } = legacy
        .forward_eval(&FutureCvInputs::new(&x_hist, &q_ctx, &fcv, None, None))
        .unwrap()
    else {
        panic!("expected joint");
    };
    assert_eq!(
        max_abs_diff(&y_quality, &Tensor::zeros_like(&y_quality).unwrap()),
        0.0
    );
}
