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

#[test]
fn fusion_reference_rejects_non_monotonic_cutoff_mismatch_and_enforces_quota() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let ref27: Value =
        serde_json::from_slice(&std::fs::read(root.join("evidence/references/27.json")).unwrap())
            .unwrap();
    let ctx = RunContext::new(64 << 20, None);

    let base_mt =
        ref27["items"]["time_series:fusion:WaFiNetControlOnly"]["minute_trace"]["inputs"].clone();

    let mut non_mono = base_mt.clone();
    let mut ts = non_mono["timestamps_ms"].as_array().unwrap().clone();
    ts.swap(0, 1);
    non_mono["timestamps_ms"] = Value::Array(ts);
    assert!(
        run_reference_json(
            &json!({"id": "WaFiNetControlOnly", "branch": "minute_trace", "inputs": non_mono})
                .to_string(),
            &ctx
        )
        .is_err()
    );

    let mut zero_cutoff = base_mt.clone();
    zero_cutoff["cutoff_ms"] = json!(0);
    assert!(
        run_reference_json(
            &json!({"id": "WaFiNetControlOnly", "branch": "minute_trace", "inputs": zero_cutoff})
                .to_string(),
            &ctx
        )
        .is_err()
    );

    let mut mismatch_len = base_mt.clone();
    let mut xt = mismatch_len["x_time"].as_array().unwrap().clone();
    let extra = xt[0].clone();
    xt.push(extra);
    mismatch_len["x_time"] = Value::Array(xt);
    assert!(
        run_reference_json(
            &json!({"id": "WaFiNetControlOnly", "branch": "minute_trace", "inputs": mismatch_len})
                .to_string(),
            &ctx
        )
        .is_err()
    );

    let mut bad_scale = base_mt.clone();
    bad_scale["scale"] = json!(0.0);
    assert!(
        run_reference_json(
            &json!({"id": "WaFiNetControlOnly", "branch": "minute_trace", "inputs": bad_scale})
                .to_string(),
            &ctx
        )
        .is_err()
    );

    let mut bad_fit = base_mt;
    bad_fit["fit_range"] = json!([10, 10]);
    assert!(
        run_reference_json(
            &json!({"id": "WaFiNetControlOnly", "branch": "minute_trace", "inputs": bad_fit})
                .to_string(),
            &ctx
        )
        .is_err()
    );

    let base_tr = ref27["items"]["time_series:fusion:OAMNet"]["train_401"]["inputs"].clone();
    let mut bad_lr = base_tr.clone();
    bad_lr["lr"] = json!(0.0);
    assert!(
        run_reference_json(
            &json!({"id": "OAMNet", "branch": "train_401", "inputs": bad_lr}).to_string(),
            &ctx
        )
        .is_err()
    );

    let mut empty_tr = base_tr.clone();
    empty_tr["train_idx"] = json!([]);
    assert!(
        run_reference_json(
            &json!({"id": "OAMNet", "branch": "train_401", "inputs": empty_tr}).to_string(),
            &ctx
        )
        .is_err()
    );

    let mut bad_opt = base_tr.clone();
    bad_opt["optimizer"] = json!("sgd");
    assert!(
        run_reference_json(
            &json!({"id": "OAMNet", "branch": "train_401", "inputs": bad_opt}).to_string(),
            &ctx
        )
        .is_err()
    );

    let tiny = RunContext::new(32, None);
    let err = run_reference_json(
        &json!({"id": "OAMNet", "branch": "train_401", "inputs": base_tr}).to_string(),
        &tiny,
    )
    .unwrap_err();
    assert_eq!(err.code, "resource_exhausted");

    let mut overflow_ct = ref27["items"]["time_series:fusion:OAMNet"]["contract"]["inputs"].clone();
    overflow_ct["x_control"] = json!([[[1e100, 0.0, 0.0, 0.0]]]);
    assert!(
        run_reference_json(
            &json!({"id": "OAMNet", "branch": "contract", "inputs": overflow_ct}).to_string(),
            &ctx
        )
        .is_err()
    );

    let mut empty_ct = ref27["items"]["time_series:fusion:OAMNet"]["contract"]["inputs"].clone();
    empty_ct["x_control"] = json!([]);
    assert!(
        run_reference_json(
            &json!({"id": "OAMNet", "branch": "contract", "inputs": empty_ct}).to_string(),
            &ctx
        )
        .is_err()
    );
}
