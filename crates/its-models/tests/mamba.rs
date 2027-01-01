#![cfg(feature = "mamba")]

use candle_core::{Device, Tensor};
use its_core::{Error, RunContext};
use its_models::mamba::itransformer_mamba_moe::canonicalize_moe_aliases;
use its_models::mamba::package::AnyMambaModel;
use its_models::mamba::{
    ITRANSFORMER_MAMBA_MOE_ID, ITransformerMambaMoe, ITransformerMambaMoeConfig, InitSpec,
    MAMBA_ID, Mamba, MambaConfig, MambaError, MambaModel, MambaSoftSensor, MambaSoftSensorConfig,
};
use serde_json::json;

#[test]
fn error_code_mapping_preserves_all_core_codes() {
    for code in [
        "cancelled",
        "timeout",
        "deadline_exceeded",
        "out_of_memory",
        "resource_exhausted",
        "invalid_package",
    ] {
        let e = Error::new(code, "f", "o", "r");
        let me = MambaError::from(e);
        assert_eq!(Error::from(me).code, code);
    }
    let rl = MambaError::from(Error::new("resource_limit", "f", "o", "r"));
    assert_eq!(Error::from(rl).code, "out_of_memory");
}

#[test]
fn invalid_task_mask_and_package_roundtrip_and_quota() {
    let bad_cfg = MambaConfig {
        task_name: "classification".into(),
        seq_len: 8,
        pred_len: 4,
        enc_in: 3,
        c_out: 3,
        d_model: 8,
        d_ff: 4,
        d_conv: 4,
        expand: 2,
        embed: "timeF".into(),
        freq: "h".into(),
        dropout: 0.0,
    };
    assert!(bad_cfg.validate().is_err());

    let cfg = MambaConfig {
        task_name: "long_term_forecast".into(),
        ..bad_cfg
    };
    let spec = InitSpec::default();
    let model = Mamba::init(cfg.clone(), &spec, 401).unwrap();
    let any = AnyMambaModel::Mamba(model.clone());
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("mamba-v1");
    let ctx = RunContext::new(64 << 20, None);
    any.save_inference(&pkg, Some(&ctx)).unwrap();

    let cfg_json = model.config_json().unwrap();
    let loaded =
        AnyMambaModel::load_inference(&pkg, MAMBA_ID, "long_term_forecast", &cfg_json, 3, &ctx)
            .unwrap();
    let x = Tensor::zeros((1, 8, 3), candle_core::DType::F32, &Device::Cpu).unwrap();
    let o1 = any.as_model().forward_default(&x, None).unwrap();
    let o2 = loaded.as_model().forward_default(&x, None).unwrap();
    let diff = o1
        .sub(&o2)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    assert_eq!(diff, 0.0);

    // 极小配额在保存序列化前即拒绝。
    let tiny = RunContext::new(16, None);
    let pkg2 = dir.path().join("mamba-tiny");
    let err = any.save_inference(&pkg2, Some(&tiny)).unwrap_err();
    assert_eq!(Error::from(err).code, "resource_exhausted");

    let soft = MambaSoftSensor::init(
        MambaSoftSensorConfig {
            in_channels: 4,
            d_model: 8,
            num_mamba_layers: 1,
            out_features: 2,
            dropout: 0.0,
            max_len: 16,
            d_state: 4,
            d_conv: 4,
            expand: 2,
            dt_rank: json!("auto"),
            conv_bias: true,
            bias: false,
        },
        &spec,
        401,
    )
    .unwrap();
    let xs = Tensor::zeros((2, 6, 4), candle_core::DType::F32, &Device::Cpu).unwrap();
    assert!(
        soft.predict_with_mask(&xs, Some(&[vec![false; 3], vec![false; 3]]))
            .is_err()
    );

    let im = ITransformerMambaMoe::init(
        ITransformerMambaMoeConfig {
            seq_len: 8,
            pred_len: 4,
            in_channels: 3,
            c_out: 3,
            d_model: 8,
            n_heads: 2,
            e_layers: 1,
            d_ff: 16,
            factor: 1,
            dropout: 0.0,
            activation: "gelu".into(),
            embed: "timeF".into(),
            freq: "h".into(),
            output_attention: false,
            use_norm: true,
            class_strategy: "projection".into(),
        },
        &spec,
        401,
    )
    .unwrap();
    let mut with_alias = im.named_parameters();
    let gate = with_alias.get("moe.gate.to_gates.weight").unwrap().clone();
    with_alias.insert("moe_block.moe.gate.to_gates.weight".into(), gate);
    assert!(canonicalize_moe_aliases(&with_alias).is_ok());
    let bad_gate = with_alias
        .get("moe.gate.to_gates.weight")
        .unwrap()
        .affine(1.0, 0.5)
        .unwrap();
    with_alias.insert("moe_block.moe.gate.to_gates.weight".into(), bad_gate);
    assert!(canonicalize_moe_aliases(&with_alias).is_err());
    assert_eq!(im.id(), ITRANSFORMER_MAMBA_MOE_ID);
    assert!(im.has_inplace_input_backward_error());
}

#[test]
fn power_mamba_include_pred_preserves_input_gradient_and_rejects_bad_config() {
    use candle_core::Var;
    use its_models::mamba::{PowerMamba, PowerMambaConfig};
    use std::collections::BTreeMap;

    let mut pd = BTreeMap::new();
    pd.insert("ext0".to_owned(), vec![1usize, 2usize]);
    let cfg = PowerMambaConfig {
        seq_len: 8,
        pred_len: 2,
        enc_in: 3,
        c_out: 3,
        kernel_size: 3,
        n_embed: 8,
        d_state: 4,
        dconv: 4,
        e_fact: 2,
        dropout: 0.0,
        include_pred: 1,
        project_dict: Some(pd),
    };
    let spec = InitSpec::default();
    let pm = PowerMamba::init(cfg.clone(), &spec, 401).unwrap();
    let x_raw = Tensor::randn(0.0_f32, 0.5_f32, (2, 8, 6), &Device::Cpu).unwrap();
    let x_var = Var::from_tensor(&x_raw).unwrap();
    let out = pm
        .forward_detailed_with_revin(x_var.as_tensor(), None)
        .unwrap()
        .output;
    let grads = out.sum_all().unwrap().backward().unwrap();
    let ig = grads
        .get(x_var.as_tensor())
        .expect("include_pred=1 必须保留对输入 x 的梯度");
    let grad_l2: f32 = ig
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .into_iter()
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt();
    assert!(grad_l2.is_finite() && grad_l2 > 1e-6, "grad_l2={grad_l2}");

    let bad_dropout = PowerMambaConfig {
        dropout: 0.1,
        ..cfg.clone()
    };
    assert!(bad_dropout.validate().is_err());

    let bad_pred_len = PowerMambaConfig {
        pred_len: 9,
        ..cfg.clone()
    };
    assert!(bad_pred_len.validate().is_err());

    let bad_channels = PowerMambaConfig { enc_in: 4, ..cfg };
    assert!(bad_channels.validate().is_err());

    // 软测量 forward_stack_with_state 拒绝零长输入与多余层状态。
    let soft = MambaSoftSensor::init(
        MambaSoftSensorConfig {
            in_channels: 4,
            d_model: 8,
            num_mamba_layers: 1,
            out_features: 2,
            dropout: 0.0,
            max_len: 16,
            d_state: 4,
            d_conv: 4,
            expand: 2,
            dt_rank: json!("auto"),
            conv_bias: true,
            bias: false,
        },
        &spec,
        401,
    )
    .unwrap();
    let empty_x = Tensor::zeros((1, 0, 4), candle_core::DType::F32, &Device::Cpu).unwrap();
    assert!(soft.forward_stack_with_state(&empty_x, 0, None).is_err());
    let ok_x = Tensor::zeros((1, 2, 4), candle_core::DType::F32, &Device::Cpu).unwrap();
    let z = Tensor::zeros((1, 2), candle_core::DType::F32, &Device::Cpu).unwrap();
    assert!(
        soft.forward_stack_with_state(&ok_x, 0, Some(&[(z.clone(), z.clone()), (z.clone(), z)]))
            .is_err()
    );
}
