#![cfg(feature = "frequency")]

use std::collections::{BTreeMap, BTreeSet};

use candle_core::{Device, Tensor};
use its_core::RunContext;
use its_models::frequency::{FREQMOE_ID, NamedTensors};
use its_train::frequency::AdamOptimizer;
use its_train::frequency::reference::run_reference_json;

#[test]
fn complex_adam_tracks_real_and_imag_second_moments_independently() {
    let mut opt = AdamOptimizer::new(0.1);
    let mut params = NamedTensors::new();
    params.insert(
        "p.real".into(),
        Tensor::from_vec(vec![1.0_f32], 1, &Device::Cpu).unwrap(),
    );
    params.insert(
        "p.imag".into(),
        Tensor::from_vec(vec![2.0_f32], 1, &Device::Cpu).unwrap(),
    );
    let mut grads = BTreeMap::new();
    grads.insert(
        "p.real".into(),
        Tensor::from_vec(vec![3.0_f32], 1, &Device::Cpu).unwrap(),
    );
    grads.insert(
        "p.imag".into(),
        Tensor::from_vec(vec![4.0_f32], 1, &Device::Cpu).unwrap(),
    );
    let mut bases = BTreeSet::new();
    bases.insert("p".into());
    let updated = opt.step(&params, &grads, &bases, FREQMOE_ID).unwrap();
    // 实测 PyTorch 2.15.0 Adam 对 torch.cfloat 维持复数 exp_avg_sq（实/虚部各自独立更新）
    let r = updated["p.real"].to_vec1::<f32>().unwrap()[0];
    let i = updated["p.imag"].to_vec1::<f32>().unwrap()[0];
    assert!((r - 0.9).abs() < 1e-5, "got r={r}");
    assert!((i - 1.9).abs() < 1e-5, "got i={i}");
}

#[test]
fn reference_rejects_cancelled_context_and_unknown_model() {
    let ctx = RunContext::new(32 << 20, None);
    ctx.cancel();
    assert_eq!(
        run_reference_json("{}", &ctx).unwrap_err().code,
        "cancelled"
    );
    let ok_ctx = RunContext::new(32 << 20, None);
    let err = run_reference_json(
        r#"{"id":"unknown:nope","branch":"contract","inputs":{}}"#,
        &ok_ctx,
    )
    .unwrap_err();
    assert_eq!(err.code, "invalid_config");
}

#[test]
fn freqmoe_train_reports_missing_key_for_complex_parameter() {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let r23: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("evidence/references/23.json")).unwrap())
            .unwrap();
    let inputs = &r23["items"][FREQMOE_ID]["train_401"]["inputs"];
    let ctx = RunContext::new(64 << 20, None);
    let out = its_train::frequency::run_train_branch(FREQMOE_ID, inputs, &ctx).unwrap();
    assert_eq!(out["missing_key_error"], "missing_key");
}
