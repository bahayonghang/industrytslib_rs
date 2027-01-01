#![cfg(feature = "fusion")]

use std::collections::BTreeMap;

use candle_core::{Device, Tensor};
use its_core::RunContext;
use its_models::fusion::{
    AssayRecord, FusionModel, InitSpec, OAMNET_ID, OAMNet, OAMNetConfig, WAFINET_CTRL_ID,
    WAFINET_ID, WAFINET_V2_ID, WaFiNet, WaFiNetConfig, WaFiNetControlOnly,
    WaFiNetControlOnlyConfig, WaFiNetV2, WaFiNetV2Config, resolve_causal_quality,
};

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(a.dims(), b.dims());
    a.detach()
        .sub(&b.detach())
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
fn oamnet_validation_roundtrip_and_zero_fallback() {
    let spec = InitSpec::default();
    let cfg: OAMNetConfig = serde_json::from_value(serde_json::json!({
        "seq_len": 12,
        "control_dim": 4,
        "quality_dim": 3,
        "d_model": 16,
        "n_heads": 4,
        "d_ff": 32,
        "dropout": 0.0
    }))
    .unwrap();
    let m = OAMNet::from_init_spec(cfg.clone(), 401, &spec).unwrap();
    let dev = Device::Cpu;
    let xc = Tensor::from_vec(
        (0..96).map(|i| (i as f32) * 0.03).collect::<Vec<_>>(),
        (2, 12, 4),
        &dev,
    )
    .unwrap();
    let qv = Tensor::from_vec(vec![0.4_f32, 0.2, -0.3, 0.1, 0.5, -0.1], (2, 3), &dev).unwrap();
    let qm_zero = Tensor::zeros((2, 3), candle_core::DType::F32, &dev).unwrap();
    let qa = Tensor::from_vec(vec![10.0_f32, 30.0, 50.0, 20.0, 40.0, 60.0], (2, 3), &dev).unwrap();
    let out = m.forward(&xc, &qv, &qm_zero, &qa).unwrap();
    assert_eq!(
        out.delta_z
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .fold(0.0_f32, f32::max),
        0.0
    );

    let model = FusionModel::OAMNet(m.clone());
    let ctx = RunContext::new(64 << 20, None);
    let tmp = tempfile::tempdir().unwrap();
    let pkg = tmp.path().join("oam");
    model.save_inference(&pkg, Some(&ctx)).unwrap();
    let loaded =
        FusionModel::load_inference(&pkg, OAMNET_ID, &model.config_json().unwrap(), 4, &ctx)
            .unwrap();
    let FusionModel::OAMNet(m2) = loaded else {
        panic!("expected OAMNet")
    };
    let out2 = m2.forward(&xc, &qv, &qm_zero, &qa).unwrap();
    assert_eq!(max_abs_diff(&out.mean, &out2.mean), 0.0);

    let mut missing = m.named_parameters();
    missing.remove("time_projection.weight");
    assert!(OAMNet::from_state(cfg.clone(), &missing).is_err());

    let mut bad = cfg;
    bad.fusion_strategy = "unknown".into();
    assert!(OAMNet::from_init_spec(bad, 401, &spec).is_err());
}

#[test]
fn wafinet_family_control_only_fallback_and_empty_buffer_rejection() {
    let spec = InitSpec::default();
    let dev = Device::Cpu;
    let xt = Tensor::from_vec(
        (0..128)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect::<Vec<_>>(),
        (2, 16, 4),
        &dev,
    )
    .unwrap();
    let qv = Tensor::from_vec(vec![0.4_f32, -0.2, 0.3, 0.1, 0.5, -0.1], (2, 3), &dev).unwrap();
    let qv_pert = qv.affine(100.0, 37.0).unwrap();

    let cfg_ctrl: WaFiNetControlOnlyConfig = serde_json::from_value(serde_json::json!({
        "time_input_size": 4, "quality_input_size": 3, "hidden_size": 32, "dropout": 0.0
    }))
    .unwrap();
    let mut ctrl = WaFiNetControlOnly::from_init_spec(cfg_ctrl.clone(), 401, &spec).unwrap();
    let y_none = ctrl.forward(&xt, None, false).unwrap();
    let y_orig = ctrl.forward(&xt, Some(&qv), false).unwrap();
    let y_pert = ctrl.forward(&xt, Some(&qv_pert), false).unwrap();
    assert_eq!(max_abs_diff(&y_none, &y_orig), 0.0);
    assert_eq!(max_abs_diff(&y_orig, &y_pert), 0.0);
    assert!(
        WaFiNetControlOnly::from_state(
            cfg_ctrl,
            &ctrl.named_parameters(),
            &BTreeMap::new(),
            &BTreeMap::new(),
        )
        .is_err()
    );

    let cfg_v1: WaFiNetConfig = serde_json::from_value(serde_json::json!({
        "time_input_size": 4, "quality_input_size": 3, "hidden_size": 32, "dropout": 0.0
    }))
    .unwrap();
    let mut v1 = WaFiNet::from_init_spec(cfg_v1.clone(), 401, &spec).unwrap();
    let cfg_v2_fb: WaFiNetV2Config = serde_json::from_value(serde_json::json!({
        "time_input_size": 4,
        "quality_input_size": 3,
        "hidden_size": 32,
        "dropout": 0.0,
        "norm_type": "batch",
        "use_quality_anchor": false,
        "use_window_revin": false
    }))
    .unwrap();
    let mut v2_fb = WaFiNetV2::from_state(
        cfg_v2_fb,
        &v1.named_parameters(),
        &v1.f32_buffers(),
        &v1.i64_buffers(),
    )
    .unwrap();
    let y1 = v1.forward(&xt, &qv, false).unwrap();
    let y2 = v2_fb.forward(&xt, &qv, false).unwrap();
    assert_eq!(max_abs_diff(&y1, &y2), 0.0);

    let cfg_v2_bad: WaFiNetV2Config = serde_json::from_value(serde_json::json!({
        "time_input_size": 4,
        "quality_input_size": 3,
        "hidden_size": 32,
        "dropout": 0.0,
        "norm_type": "unknown"
    }))
    .unwrap();
    assert!(WaFiNetV2::from_init_spec(cfg_v2_bad, 401, &spec).is_err());

    assert_eq!(FusionModel::WaFiNet(v1).id(), WAFINET_ID);
    assert_eq!(FusionModel::WaFiNetControlOnly(ctrl).id(), WAFINET_CTRL_ID);
    assert_eq!(FusionModel::WaFiNetV2(v2_fb).id(), WAFINET_V2_ID);
}

#[test]
fn causal_quality_resolution_respects_available_time_and_tie_breakers() {
    let assays = vec![
        AssayRecord {
            assay_id: 1,
            feature_idx: 0,
            sample_time_ms: 1000,
            available_time_ms: 2000,
            value: 0.5,
        },
        AssayRecord {
            assay_id: 2,
            feature_idx: 0,
            sample_time_ms: 1000,
            available_time_ms: 2000,
            value: 0.9,
        },
        AssayRecord {
            assay_id: 3,
            feature_idx: 0,
            sample_time_ms: 1500,
            available_time_ms: 6000,
            value: 99.0,
        },
    ];
    let res = resolve_causal_quality(&[1500, 2000, 6000], &assays, 2, 180.0).unwrap();
    assert_eq!(res.available_time_ms[0], vec![None, None]);
    assert_eq!(res.available_time_ms[1], vec![Some(2000), None]);
    assert_eq!(res.values[1][0], 0.9_f32);
    assert_eq!(res.available_time_ms[2], vec![Some(6000), None]);
    assert_eq!(res.values[2][0], 99.0_f32);
    assert_eq!(res.ages_min[0], vec![180.0, 180.0]);
}

#[test]
fn oamnet_delta_temporal_mixer_forward_and_backward() {
    let spec = InitSpec::default();
    let cfg: OAMNetConfig = serde_json::from_value(serde_json::json!({
        "seq_len": 12,
        "control_dim": 4,
        "quality_dim": 3,
        "d_model": 16,
        "n_heads": 4,
        "d_ff": 32,
        "dropout": 0.0,
        "temporal_mixer": "delta",
        "temporal_hidden_dim": 16,
        "temporal_heads": 4
    }))
    .unwrap();
    let model = OAMNet::from_init_spec(cfg, 436, &spec).unwrap();
    let dev = Device::Cpu;
    let xc = candle_core::Var::from_tensor(
        &Tensor::from_vec(
            (0..96)
                .map(|i| ((i as f32) * 0.17).sin() * 0.5)
                .collect::<Vec<_>>(),
            (2, 12, 4),
            &dev,
        )
        .unwrap(),
    )
    .unwrap();
    let qv = Tensor::from_vec(vec![0.4_f32, 0.2, -0.3, 0.1, 0.5, -0.1], (2, 3), &dev).unwrap();
    let qm = Tensor::from_vec(vec![1.0_f32, 0.5, 1.0, 1.0, 1.0, 0.0], (2, 3), &dev).unwrap();
    let qa =
        Tensor::from_vec(vec![15.0_f32, 90.0, 170.0, 30.0, 45.0, 220.0], (2, 3), &dev).unwrap();
    let out = model.forward(xc.as_tensor(), &qv, &qm, &qa).unwrap();
    let grads = out.mean.sum_all().unwrap().backward().unwrap();
    let gx = grads
        .get(xc.as_tensor())
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert!(gx.iter().all(|v| v.is_finite()) && gx.iter().any(|&v| v.abs() > 1e-6));
}

#[test]
fn fusion_error_preserves_deadline_and_resource_codes_and_rejects_bad_trace_inputs() {
    use its_models::fusion::FusionError;

    let dl = FusionError::from(its_core::Error::new(
        "deadline_exceeded",
        "deadline",
        "ctx",
        "timeout",
    ));
    assert_eq!(dl.to_core_error().code, "deadline_exceeded");
    let res = FusionError::from(its_core::Error::new(
        "resource_exhausted",
        "memory",
        "ctx",
        "oom",
    ));
    assert_eq!(res.to_core_error().code, "resource_exhausted");

    let valid_assay = AssayRecord {
        assay_id: 1,
        feature_idx: 0,
        sample_time_ms: 1000,
        available_time_ms: 2000,
        value: 1.0,
    };
    assert!(resolve_causal_quality(&[], &[valid_assay.clone()], 2, 180.0).is_err());
    assert!(resolve_causal_quality(&[2000, 1000], &[valid_assay.clone()], 2, 180.0).is_err());
    assert!(resolve_causal_quality(&[2000, 2000], &[valid_assay.clone()], 2, 180.0).is_err());

    let oob_assay = AssayRecord {
        feature_idx: 2,
        ..valid_assay.clone()
    };
    assert!(resolve_causal_quality(&[2000], &[oob_assay], 2, 180.0).is_err());

    let retro_assay = AssayRecord {
        sample_time_ms: 3000,
        available_time_ms: 2000,
        ..valid_assay.clone()
    };
    assert!(resolve_causal_quality(&[2000], &[retro_assay], 2, 180.0).is_err());

    let nan_unselected = AssayRecord {
        assay_id: 0,
        feature_idx: 0,
        sample_time_ms: 1000,
        available_time_ms: 1500,
        value: f64::NAN,
    };
    assert!(resolve_causal_quality(&[2000], &[nan_unselected, valid_assay], 2, 180.0).is_err());

    let spec = InitSpec::default();
    let cfg_overflow: OAMNetConfig = serde_json::from_value(serde_json::json!({
        "seq_len": 12,
        "control_dim": 4,
        "quality_dim": 3,
        "d_model": 16,
        "n_heads": 4,
        "d_ff": 32,
        "dropout": 0.0,
        "max_quality_age_minutes": 1e100
    }))
    .unwrap();
    assert!(OAMNet::from_init_spec(cfg_overflow, 401, &spec).is_err());
}

#[test]
fn fusion_package_enforces_quota_and_rejects_existing_dir() {
    let spec = InitSpec::default();
    let cfg: OAMNetConfig = serde_json::from_value(serde_json::json!({
        "seq_len": 12,
        "control_dim": 4,
        "quality_dim": 3,
        "d_model": 16,
        "n_heads": 4,
        "d_ff": 32,
        "dropout": 0.0
    }))
    .unwrap();
    let model = FusionModel::OAMNet(OAMNet::from_init_spec(cfg, 401, &spec).unwrap());
    let tmp = tempfile::tempdir().unwrap();
    let pkg = tmp.path().join("pkg");
    let tiny = RunContext::new(32, None);
    assert_eq!(
        model
            .save_inference(&pkg, Some(&tiny))
            .unwrap_err()
            .to_core_error()
            .code,
        "resource_exhausted"
    );
    let ok_ctx = RunContext::new(64 << 20, None);
    model.save_inference(&pkg, Some(&ok_ctx)).unwrap();
    assert!(model.save_inference(&pkg, Some(&ok_ctx)).is_err());
    assert_eq!(
        FusionModel::load_inference(&pkg, OAMNET_ID, &model.config_json().unwrap(), 4, &tiny)
            .unwrap_err()
            .to_core_error()
            .code,
        "resource_exhausted"
    );
}
