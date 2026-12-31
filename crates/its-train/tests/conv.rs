#![cfg(feature = "conv")]

use its_core::RunContext;
use its_train::conv::reference::run_reference_json;
use serde_json::Value;

fn synthetic_17() -> Value {
    let text = include_str!("../../../evidence/references/17.json");
    serde_json::from_str(text).expect("valid 17.json")
}

#[test]
fn cnn_unused_dense_and_fixed_vs_resampled_state() {
    let items = &synthetic_17()["items"]["time_series:soft_sensor:CNN"];
    let ctx = RunContext::new(32 << 20, None);
    let rs = run_reference_json(
        &serde_json::json!({
            "id": "time_series:soft_sensor:CNN",
            "scenario": "synthetic",
            "branch": "random_state",
            "inputs": items["random_state"]["inputs"],
        })
        .to_string(),
        &ctx,
    )
    .unwrap();
    assert_eq!(rs["repeat_fixed_diff"].as_f64().unwrap(), 0.0);
    assert_eq!(rs["resampled_diff_nonzero"].as_bool().unwrap(), true);

    let tr = run_reference_json(
        &serde_json::json!({
            "id": "time_series:soft_sensor:CNN",
            "scenario": "synthetic",
            "branch": "train_401",
            "inputs": items["train_401"]["inputs"],
        })
        .to_string(),
        &ctx,
    )
    .unwrap();
    assert_eq!(
        tr["unused"],
        serde_json::json!(["dense.weight", "dense.bias"])
    );
    assert_eq!(tr["incompatible_checkpoint"], "RuntimeError");
}

#[test]
fn cnn1d_contract_and_ftcn_unsupported_and_stcn_multi_output() {
    let all = synthetic_17();
    let ctx = RunContext::new(32 << 20, None);
    let c1 = &all["items"]["time_series:classification:CNN1D"]["contract"];
    let out1 = run_reference_json(
        &serde_json::json!({
            "id": "time_series:classification:CNN1D",
            "scenario": "synthetic",
            "branch": "contract",
            "inputs": c1["inputs"],
        })
        .to_string(),
        &ctx,
    )
    .unwrap();
    assert_eq!(
        out1["label_table"],
        serde_json::json!(["low", "mid", "high"])
    );
    assert_eq!(out1["unknown_label_rejected"], true);
    assert_eq!(out1["bad_label_shape_rejected"], "shape_mismatch");

    let ft_ax = &all["items"]["time_series:forecasting:Forecasting_TCN"]["axis"];
    let out_ft = run_reference_json(
        &serde_json::json!({
            "id": "time_series:forecasting:Forecasting_TCN",
            "scenario": "synthetic",
            "branch": "axis",
            "inputs": ft_ax["inputs"],
        })
        .to_string(),
        &ctx,
    )
    .unwrap();
    assert_eq!(out_ft["first_conv_in_channels"], 5);
    assert_eq!(out_ft["first_conv_out_channels"], 2);
    assert_eq!(out_ft["has_downsample"], true);

    let ft_bad = &all["items"]["time_series:forecasting:Forecasting_TCN"]["unsupported_task"];
    let out_bad = run_reference_json(
        &serde_json::json!({
            "id": "time_series:forecasting:Forecasting_TCN",
            "scenario": "synthetic",
            "branch": "unsupported_task",
            "inputs": ft_bad["inputs"],
        })
        .to_string(),
        &ctx,
    )
    .unwrap();
    assert_eq!(out_bad["unsupported_task_error"], "ValueError");

    let st_mo = &all["items"]["time_series:soft_sensor:TCN"]["multi_output"];
    let out_mo = run_reference_json(
        &serde_json::json!({
            "id": "time_series:soft_sensor:TCN",
            "scenario": "synthetic",
            "branch": "multi_output",
            "inputs": st_mo["inputs"],
        })
        .to_string(),
        &ctx,
    )
    .unwrap();
    assert_eq!(
        out_mo["single_out_prediction"][0].as_array().unwrap().len(),
        1
    );
    assert_eq!(
        out_mo["multi_out_prediction"][0].as_array().unwrap().len(),
        2
    );
}
