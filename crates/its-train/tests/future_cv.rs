#![cfg(feature = "future-cv")]
//! #20 `direct:training:dual_input` 双输入训练、掩码归并、裁剪调度与精确续训集成测试。

use std::collections::BTreeMap;

use candle_core::{DType, Device, Tensor, Var};
use its_core::RunContext;
use its_models::future_cv::{
    Buffers, FUTURE_CV_GRU_CONCAT_ID, FutureCvConfig, FutureCvInputs, FutureCvModel, Named,
};
use its_train::future_cv::{
    DualLossConfig, DualResumeCheckpoint, QualityLossType, QualitySupervisionMode, SgdMomentum,
    StepLr, TaskWeightingMode, clip_grad_norm_l2, combine_loss_components, compute_quality_loss,
    main_task_loss, masked_quality_residual_loss, pooled_masked_mse, run_masked_train_step,
    smoothness_loss, strict_resume_validate, validate_non_empty_val_mask,
};

fn fill_tensor(shape: &[usize], seed: f32) -> Tensor {
    let total: usize = shape.iter().product();
    let data: Vec<f32> = (0..total)
        .map(|i| (((i as f32 * 0.173) + seed).sin()) * 0.25)
        .collect();
    Tensor::from_vec(data, shape, &Device::Cpu).expect("tensor")
}

fn concat_config(stage: &str) -> FutureCvConfig {
    FutureCvConfig {
        seq_len: 6,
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

fn concat_params(with_quality: bool) -> Named {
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
        m.insert(
            "quality_head.network.0.weight".into(),
            Tensor::ones(&[4], DType::F32, &Device::Cpu).unwrap(),
        );
        m.insert(
            "quality_head.network.0.bias".into(),
            Tensor::zeros(&[4], DType::F32, &Device::Cpu).unwrap(),
        );
        m.insert(
            "quality_head.network.1.weight".into(),
            fill_tensor(&[16, 4], 0.3),
        );
        m.insert(
            "quality_head.network.1.bias".into(),
            fill_tensor(&[16], 0.4),
        );
        m.insert(
            "quality_head.network.4.weight".into(),
            fill_tensor(&[1, 16], 0.5),
        );
        m.insert("quality_head.network.4.bias".into(), fill_tensor(&[1], 0.6));
    }
    m
}

#[test]
fn masked_pooling_quality_losses_and_guards() {
    let p0 = Tensor::zeros(&[1, 3, 2], DType::F32, &Device::Cpu).unwrap();
    let t0 = Tensor::full(0.5_f32, &[1, 3, 2], &Device::Cpu).unwrap();
    let m0 = Tensor::from_vec(
        vec![1.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0],
        &[1, 3, 2],
        &Device::Cpu,
    )
    .unwrap();
    let p1 = Tensor::zeros(&[1, 3, 2], DType::F32, &Device::Cpu).unwrap();
    let t1 = Tensor::full(-0.25_f32, &[1, 3, 2], &Device::Cpu).unwrap();
    let m1 = Tensor::ones(&[1, 3, 2], DType::F32, &Device::Cpu).unwrap();
    let p2 = Tensor::zeros(&[1, 3, 2], DType::F32, &Device::Cpu).unwrap();
    let t2 = Tensor::full(1.0_f32, &[1, 3, 2], &Device::Cpu).unwrap();
    let m2 = Tensor::zeros(&[1, 3, 2], DType::F32, &Device::Cpu).unwrap();

    let l0 = main_task_loss(&p0, &t0, Some(&m0))
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    let l1 = main_task_loss(&p1, &t1, Some(&m1))
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    let l2 = main_task_loss(&p2, &t2, Some(&m2))
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    assert!((l0 - 0.25).abs() < 1e-6);
    assert!((l1 - 0.0625).abs() < 1e-6);
    assert_eq!(l2, 0.0);

    let pooled = pooled_masked_mse(&[(&p0, &t0, &m0), (&p1, &t1, &m1), (&p2, &t2, &m2)]).unwrap();
    let mean_of_means = ((l0 + l1 + l2) / 3.0) as f64;
    assert!((pooled - 0.109375).abs() < 1e-7);
    assert!((mean_of_means - 0.1041666667).abs() < 1e-6);
    assert!(validate_non_empty_val_mask(&m2).is_err());

    let q_pred = Tensor::from_vec(vec![0.2_f32, 0.5, 0.9], &[1, 3, 1], &Device::Cpu).unwrap();
    let q_pack = Tensor::from_vec(
        vec![
            0.0_f32, 1.0, 1.0, 0.1, 0.4, 1.0, 0.0, 0.4, 0.8, 0.0, 1.0, 0.7,
        ],
        &[1, 3, 4],
        &Device::Cpu,
    )
    .unwrap();
    let mut cfg = DualLossConfig::default();
    cfg.alpha_quality = 0.3;
    cfg.beta_smooth = 0.1;
    cfg.quality_correntropy_sigma = 0.2;
    cfg.quality_loss_type = QualityLossType::Mse;
    cfg.quality_supervision_mode = QualitySupervisionMode::Teacher;
    let mse_teacher = compute_quality_loss(&q_pred, &q_pack, &cfg)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    assert!((mse_teacher - 0.051).abs() < 1e-5);

    cfg.quality_loss_type = QualityLossType::SmoothL1;
    let sl1 = compute_quality_loss(&q_pred, &q_pack, &cfg)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    assert!((sl1 - 0.0255).abs() < 1e-5);

    cfg.quality_loss_type = QualityLossType::Correntropy;
    let corr = compute_quality_loss(&q_pred, &q_pack, &cfg)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    assert!((corr - 0.52272284).abs() < 1e-5);

    cfg.quality_loss_type = QualityLossType::Mse;
    cfg.quality_supervision_mode = QualitySupervisionMode::Anchor;
    cfg.apply_mode_weights();
    let anchor = compute_quality_loss(&q_pred, &q_pack, &cfg)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    assert!((anchor - 0.025).abs() < 1e-5);

    cfg.quality_supervision_mode = QualitySupervisionMode::None;
    cfg.apply_mode_weights();
    let none = compute_quality_loss(&q_pred, &q_pack, &cfg)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    assert_eq!(none, 0.0);

    let smooth = smoothness_loss(&p0).unwrap().to_scalar::<f32>().unwrap();
    let comb_static =
        combine_loss_components(0.5, 0.4, smooth as f64, true, &cfg, (0.0, 0.0)).unwrap();
    assert!((comb_static - 0.62).abs() < 1e-6);

    cfg.task_weighting_mode = TaskWeightingMode::Uncertainty;
    let comb_unc =
        combine_loss_components(0.5, 0.4, smooth as f64, true, &cfg, (0.0, 0.0)).unwrap();
    assert!((comb_unc - 0.90).abs() < 1e-6);

    let mut bad_guard = serde_json::json!({
        "quality_task_enabled": false,
        "alpha_quality": 0.3,
    });
    assert!(DualLossConfig::from_json(&bad_guard).is_err());
    bad_guard["quality_task_enabled"] = serde_json::json!(true);
    bad_guard["alpha_quality"] = serde_json::json!(0.0);
    assert!(DualLossConfig::from_json(&bad_guard).is_err());
}

#[test]
fn clip_momentum_steplr_and_strict_resume_rejections() {
    let mut g = BTreeMap::new();
    g.insert(
        "a".to_owned(),
        Tensor::from_vec(vec![3.0_f32, 4.0], &[2], &Device::Cpu).unwrap(),
    );
    let order = vec!["a".to_owned()];
    let (before, after) = clip_grad_norm_l2(&mut g, &order, 1.0).unwrap();
    assert!((before - 5.0).abs() < 1e-5);
    assert!((after - 1.0).abs() < 1e-4);

    let mut opt = SgdMomentum::new(0.05, 0.9);
    let mut sched = StepLr::new(0.05, 1, 0.5);
    let mut w = BTreeMap::new();
    w.insert(
        "a".to_owned(),
        Tensor::zeros(&[2], DType::F32, &Device::Cpu).unwrap(),
    );
    opt.step(&mut w, &g, &order, sched.lr()).unwrap();
    sched.step();
    assert!((sched.lr() - 0.025).abs() < 1e-12);

    let model = FutureCvModel::from_named(
        FUTURE_CV_GRU_CONCAT_ID,
        concat_config("joint"),
        concat_params(true),
        &Buffers::default(),
        &BTreeMap::new(),
    )
    .unwrap();
    let _out = model
        .forward_eval(&FutureCvInputs::new(
            &fill_tensor(&[2, 6, 3], 0.1),
            &fill_tensor(&[2, 2], 0.2),
            &fill_tensor(&[2, 3, 2], 0.3),
            None,
            None,
        ))
        .unwrap();

    let ckpt = DualResumeCheckpoint::capture(
        &model,
        &opt,
        &sched,
        vec!["encoder.weight_ih_l0".into()],
        1,
        1,
        "dual_s2_v1",
        vec![1, 2, 3],
    )
    .unwrap();
    let raw = serde_json::to_value(&ckpt).unwrap();
    assert!(strict_resume_validate(&raw, "dual_s2_v1").is_ok());
    assert!(strict_resume_validate(&raw, "wrong_tag").is_err());
    let mut incomplete = raw.clone();
    incomplete.as_object_mut().unwrap().remove("optimizer");
    assert!(strict_resume_validate(&incomplete, "dual_s2_v1").is_err());

    let ctx = RunContext::new(32 << 20, None);
    let _ = ctx.check();
}

#[test]
fn gru_train_reference_emits_nonzero_input_gradient_hist() {
    let ref_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence/references/20.json");
    let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(ref_path).unwrap()).unwrap();
    let ctx = RunContext::new(32 << 20, None);
    for id in [
        "time_series:forecasting:FutureCVGRUEncDec",
        "time_series:forecasting:FutureCVGRUFutureCVConcat",
    ] {
        let inputs = &raw["items"][id]["train_401"]["inputs"];
        let req = serde_json::json!({
            "id": id,
            "branch": "train_401",
            "inputs": inputs,
        });
        let out =
            its_train::future_cv::reference::run_reference_json(&req.to_string(), &ctx).unwrap();
        let row = out["input_gradient_hist"][0][0].as_array().unwrap();
        assert!(
            row.iter().any(|v| v.as_f64().unwrap().abs() > 1e-6),
            "{id} input_gradient_hist 不得全为零: {row:?}"
        );
    }
}

#[test]
fn smooth_l1_backward_preserves_piecewise_gradient() {
    let pred = Var::from_vec(vec![0.5_f32, 2.0, -2.0], &[1, 3, 1], &Device::Cpu).unwrap();
    let target = Tensor::zeros(&[1, 3, 1], DType::F32, &Device::Cpu).unwrap();
    let mask = Tensor::ones(&[1, 3, 1], DType::F32, &Device::Cpu).unwrap();

    let loss = masked_quality_residual_loss(
        pred.as_tensor(),
        &target,
        &mask,
        QualityLossType::SmoothL1,
        0.2,
    )
    .unwrap();
    let loss_val = loss.to_scalar::<f32>().unwrap();
    // (0.5 * 0.5^2 + (2 - 0.5) + (2 - 0.5)) / 3 = (0.125 + 3.0) / 3 = 1.0416666
    assert!((loss_val - (3.125_f32 / 3.0)).abs() < 1e-6);

    let grads = loss.backward().unwrap();
    let g = grads
        .get(pred.as_tensor())
        .expect("SmoothL1 须保留对 pred 的梯度")
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let expected = [0.5_f32 / 3.0, 1.0_f32 / 3.0, -1.0_f32 / 3.0];
    for (idx, (got, exp)) in g.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - exp).abs() < 1e-6,
            "idx={idx}: got={got}, expected={exp}"
        );
    }
}

#[test]
fn run_masked_train_step_skips_zero_mask_and_updates_nonzero() {
    let ctx = RunContext::new(32 << 20, None);
    let init_w = concat_params(true);
    let mut model = FutureCvModel::from_named(
        FUTURE_CV_GRU_CONCAT_ID,
        concat_config("joint"),
        init_w.clone(),
        &Buffers::default(),
        &BTreeMap::new(),
    )
    .unwrap();
    let mut weights: Named = model
        .parameters()
        .iter()
        .map(|(k, v)| (k.clone(), v.detach()))
        .collect();
    let before = weights.clone();
    let mut opt = SgdMomentum::new(0.05, 0.9);
    let mut sched = StepLr::new(0.05, 1, 0.5);
    let x_hist = fill_tensor(&[1, 6, 3], 0.2);
    let q_ctx = fill_tensor(&[1, 2], 0.3);
    let fcv = fill_tensor(&[1, 3, 2], 0.4);
    let target = fill_tensor(&[1, 3, 2], 0.9);
    let zero_mask = Tensor::zeros(&[1, 3, 2], DType::F32, &Device::Cpu).unwrap();

    let skipped = run_masked_train_step(
        &mut model,
        &mut weights,
        &mut opt,
        &mut sched,
        &FutureCvInputs::new(&x_hist, &q_ctx, &fcv, None, None),
        &target,
        &zero_mask,
        &ctx,
    )
    .unwrap();
    assert!(skipped.skipped);
    assert_eq!(skipped.loss, 0.0);
    assert_eq!(sched.lr(), 0.05);
    let max_zero_diff = weights
        .iter()
        .map(|(k, v)| {
            v.sub(&before[k])
                .unwrap()
                .abs()
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .into_iter()
                .fold(0.0_f32, f32::max)
        })
        .fold(0.0_f32, f32::max);
    assert_eq!(max_zero_diff, 0.0);

    let active_mask = Tensor::ones(&[1, 3, 2], DType::F32, &Device::Cpu).unwrap();
    let updated = run_masked_train_step(
        &mut model,
        &mut weights,
        &mut opt,
        &mut sched,
        &FutureCvInputs::new(&x_hist, &q_ctx, &fcv, None, None),
        &target,
        &active_mask,
        &ctx,
    )
    .unwrap();
    assert!(!updated.skipped);
    assert!(updated.loss > 0.0);
    assert!((sched.lr() - 0.025).abs() < 1e-12);
    let max_active_diff = weights
        .iter()
        .map(|(k, v)| {
            v.sub(&before[k])
                .unwrap()
                .abs()
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .into_iter()
                .fold(0.0_f32, f32::max)
        })
        .fold(0.0_f32, f32::max);
    assert!(max_active_diff > 1e-6);
}

#[test]
fn strict_enum_and_json_config_reject_invalid_values() {
    assert!(QualityLossType::parse("huber").is_err());
    assert!(QualitySupervisionMode::parse("pseudo").is_err());
    assert!(TaskWeightingMode::parse("dynamic").is_err());

    for bad in [
        serde_json::json!({ "quality_loss_type": "invalid" }),
        serde_json::json!({ "quality_supervision_mode": "invalid" }),
        serde_json::json!({ "task_weighting_mode": "invalid" }),
        serde_json::json!({ "quality_loss_profile": "invalid" }),
        serde_json::json!({ "alpha_quality": "0.3" }),
        serde_json::json!({ "quality_task_enabled": "true" }),
        serde_json::json!({ "quality_loss_type": 123 }),
    ] {
        assert!(
            DualLossConfig::from_json(&bad).is_err(),
            "应拒绝非法配置: {bad}"
        );
    }
}
