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

#[test]
fn adam_advances_step_counter_per_parameter_like_pytorch() {
    let mut init = BTreeMap::new();
    init.insert(
        "active".to_owned(),
        Tensor::from_vec(vec![2.0_f32], (1,), &Device::Cpu).unwrap(),
    );
    init.insert(
        "lazy".to_owned(),
        Tensor::from_vec(vec![2.0_f32], (1,), &Device::Cpu).unwrap(),
    );
    let lr = 0.1_f64;
    let mut opt = AdamOptimizer::new(&init, lr, "test").unwrap();
    // 前 3 步仅 active 参与反传，lazy 梯度为 None。
    for _ in 0..3 {
        let p = opt.params_map();
        let grads = p["active"]
            .sqr()
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        opt.step(&grads, "test").unwrap();
    }
    assert_eq!(opt.params_map()["lazy"].to_vec1::<f32>().unwrap()[0], 2.0);
    // 第 4 步 lazy 首次收到梯度，应按自身第 1 步（bc1=0.1, bc2=0.001）而非全局第 4 步更新。
    let p = opt.params_map();
    let grads = p["lazy"]
        .sqr()
        .unwrap()
        .sum_all()
        .unwrap()
        .backward()
        .unwrap();
    opt.step(&grads, "test").unwrap();
    let lazy_val = opt.params_map()["lazy"].to_vec1::<f32>().unwrap()[0];
    let g = 4.0_f32;
    let m1 = (1.0 - 0.9_f64 as f32) * g;
    let v1 = (1.0 - 0.999_f64 as f32) * g * g;
    let bc1 = 1.0_f64 - 0.9_f64.powi(1);
    let bc2 = 1.0_f64 - 0.999_f64.powi(1);
    let expected =
        (2.0_f64 - (lr / bc1) * ((m1 as f64) / (((v1 as f64) / bc2).sqrt() + 1e-8))) as f32;
    assert_eq!(lazy_val.to_bits(), expected.to_bits());
}
