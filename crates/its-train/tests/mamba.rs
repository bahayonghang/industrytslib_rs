#![cfg(feature = "mamba")]

use candle_core::{Device, Tensor};
use its_core::RunContext;
use its_train::mamba::AdamOptimizer;
use its_train::mamba::reference::run_reference_json;
use serde_json::json;
use std::collections::BTreeMap;

#[test]
fn rejects_unknown_model_and_branch_and_cancelled_ctx() {
    let ctx = RunContext::new(64 << 20, None);
    let err = run_reference_json(
        &json!({"id": "Unknown", "branch": "contract", "inputs": {}}).to_string(),
        &ctx,
    )
    .unwrap_err();
    assert_eq!(err.code, "invalid_config");

    let err2 = run_reference_json(
        &json!({"id": "Mamba", "branch": "nope", "inputs": {}}).to_string(),
        &ctx,
    )
    .unwrap_err();
    assert_eq!(err2.code, "invalid_inputs");

    let bad_json = run_reference_json("{not-json", &ctx).unwrap_err();
    assert_eq!(bad_json.code, "invalid_inputs");
}

#[test]
fn adam_snapshot_map_is_isolated_from_subsequent_step() {
    let mut init = BTreeMap::new();
    init.insert(
        "w".to_owned(),
        Tensor::from_vec(vec![1.0_f32, -2.0_f32], (2,), &Device::Cpu).unwrap(),
    );
    let mut opt = AdamOptimizer::new(&init, 1e-2, "test").unwrap();
    let snap = opt.snapshot_map("test").unwrap();
    let before = snap["w"].to_vec1::<f32>().unwrap();
    let w_var = opt.params_map()["w"].clone();
    let loss = w_var.sqr().unwrap().sum_all().unwrap();
    let grads = loss.backward().unwrap();
    opt.step(&grads, "test").unwrap();
    let after_snap = snap["w"].to_vec1::<f32>().unwrap();
    let after_live = opt.params_map()["w"].to_vec1::<f32>().unwrap();
    assert_eq!(before, after_snap);
    assert_ne!(before, after_live);
}
