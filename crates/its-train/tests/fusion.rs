#![cfg(feature = "fusion")]

use std::path::PathBuf;

use its_core::RunContext;
use its_train::fusion::reference::run_reference_json;
use serde_json::{Value, json};

#[test]
fn fusion_reference_rejects_unknown_id_branch_and_zero_budget() {
    let ctx = RunContext::new(64 << 20, None);
    assert!(
        run_reference_json(
            &json!({"id": "unknown:model", "branch": "contract", "inputs": {}}).to_string(),
            &ctx
        )
        .is_err()
    );
    assert!(
        run_reference_json(
            &json!({"id": "time_series:fusion:WaFiNet", "branch": "variants", "inputs": {}})
                .to_string(),
            &ctx
        )
        .is_err()
    );

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let ref27: Value =
        serde_json::from_slice(&std::fs::read(root.join("evidence/references/27.json")).unwrap())
            .unwrap();
    let mut bad_inputs = ref27["items"]["time_series:fusion:OAMNet"]["train_401"]["inputs"].clone();
    bad_inputs["epochs"] = json!(0);
    assert!(
        run_reference_json(
            &json!({
                "id": "time_series:fusion:OAMNet",
                "branch": "train_401",
                "inputs": bad_inputs
            })
            .to_string(),
            &ctx
        )
        .is_err()
    );
    let mut bad_bs = ref27["items"]["time_series:fusion:OAMNet"]["train_401"]["inputs"].clone();
    bad_bs["batch_size"] = json!(0);
    assert!(
        run_reference_json(
            &json!({
                "id": "time_series:fusion:OAMNet",
                "branch": "train_401",
                "inputs": bad_bs
            })
            .to_string(),
            &ctx
        )
        .is_err()
    );
    let mut bad_eps = ref27["items"]["time_series:fusion:OAMNet"]["train_401"]["inputs"].clone();
    bad_eps["adam_eps"] = json!("wrong");
    assert!(
        run_reference_json(
            &json!({
                "id": "time_series:fusion:OAMNet",
                "branch": "train_401",
                "inputs": bad_eps
            })
            .to_string(),
            &ctx
        )
        .is_err()
    );
}

#[test]
fn fusion_reference_runs_minute_trace_and_contract_from_frozen_ref() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let ref27: Value =
        serde_json::from_slice(&std::fs::read(root.join("evidence/references/27.json")).unwrap())
            .unwrap();
    let ctx = RunContext::new(64 << 20, None);
    let req = json!({
        "id": "time_series:fusion:WaFiNetControlOnly",
        "branch": "minute_trace",
        "inputs": ref27["items"]["time_series:fusion:WaFiNetControlOnly"]["minute_trace"]["inputs"]
    });
    let out = run_reference_json(&req.to_string(), &ctx).unwrap();
    assert_eq!(out["source"].as_str(), Some("control_only"));
    assert_eq!(out["future_rewrite_max_diff"].as_f64(), Some(0.0));
    assert_eq!(out["delayed_assay_max_diff"].as_f64(), Some(0.0));
}
