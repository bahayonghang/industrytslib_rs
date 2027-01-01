#![cfg(feature = "mamba")]

use its_core::RunContext;
use its_train::mamba::reference::run_reference_json;
use serde_json::json;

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
