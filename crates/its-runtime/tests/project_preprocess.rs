#![cfg(feature = "project")]

use its_core::{Error, RunContext};
use its_runtime::project;
use serde_json::{Value, json};
use std::fs;

fn run(name: &str, data: &Value, ctx: &RunContext) -> Result<Value, Error> {
    let dir = tempfile::tempdir().unwrap();
    let project = dir.path().join("project.toml");
    fs::write(
        &project,
        format!(
            r#"schema_version = 1
run_id = "measurements"
id = "direct:preprocess:{name}"
operation = "transform"
input = "frame.json"
"#
        ),
    )
    .unwrap();
    fs::write(
        dir.path().join("frame.json"),
        serde_json::to_vec(data).unwrap(),
    )
    .unwrap();
    let result = project::run(&project, ctx)?;
    let mut receipt: Value = serde_json::from_slice(result.as_bytes()).unwrap();
    Ok(receipt["outputs"].take())
}

fn frame() -> Value {
    json!({
        "mode": "online",
        "entrypoint": "industrytslib.utils.ts_process.missing_values.ForwardFillHandler.handle_missing_values",
        "constructor": {"time_column": "ts", "missing_threshold": 1.0},
        "parameters": {"columns": ["x"], "limit": 1},
        "columns": ["other", "ts", "x"],
        "dtypes": ["Float64", "Datetime(time_unit='us', time_zone='UTC')", "Float64"],
        "values": {
            "ts": ["2025-01-01T00:00:00Z", "2025-01-01T00:01:00Z", "2025-01-01T00:04:00Z", "2025-01-01T00:05:00Z"],
            "x": [2.0, null, null, 10.0], "other": [1.0, null, 9.0, null]
        },
        "missing": {"ts": [false, false, false, false], "x": [false, true, true, false], "other": [false, true, false, true]},
        "nan_indices": {"other": [1]}
    })
}

#[test]
fn filling_respects_limits_and_keeps_unselected_nan_distinct_from_null() {
    let ctx = RunContext::new(4 << 20, None);
    let input = frame();
    let output = run("impute_forward_fill", &input, &ctx).unwrap();
    assert_eq!(output["columns"], input["columns"]);
    assert_eq!(output["values"]["x"], json!([2.0, 2.0, null, 10.0]));
    assert_eq!(output["missing"]["x"], json!([false, false, true, false]));
    assert_eq!(output["values"]["other"], input["values"]["other"]);
    assert_eq!(output["nan_indices"], input["nan_indices"]);
    assert_eq!(ctx.used_bytes(), 0);
}

#[test]
fn interpolation_uses_elapsed_time_and_refuses_future_values_online() {
    let ctx = RunContext::new(4 << 20, None);
    let mut input = frame();
    input["entrypoint"] = json!(
        "industrytslib.utils.ts_process.missing_values.LinearInterpolationHandler.handle_missing_values"
    );
    input["parameters"] =
        json!({"columns":["x"], "consider_trend":true, "limit_direction":"both", "limit":null});
    let err = run("impute_linear", &input, &ctx).unwrap_err();
    assert_eq!(
        (err.code, err.field.as_str()),
        ("invalid_preprocess", "mode")
    );
    input["mode"] = json!("offline");
    let output = run("impute_linear", &input, &ctx).unwrap();
    assert_eq!(output["values"]["x"], json!([2.0, 3.6, 8.4, 10.0]));
    input["values"]["ts"][2] = json!("2025-01-01T01:01:00+01:00");
    assert_eq!(
        run("impute_linear", &input, &ctx).unwrap_err().field,
        "times"
    );
    assert_eq!(ctx.used_bytes(), 0);
}

#[test]
fn difference_keeps_original_observations_and_counts_internal_gaps() {
    let ctx = RunContext::new(4 << 20, None);
    let mut input = frame();
    input["entrypoint"] =
        json!("industrytslib.utils.ts_process.stationarity.DifferenceProcessor.difference");
    input["constructor"] = json!({"time_column":"ts"});
    input["parameters"] =
        json!({"columns":["x","other"], "order":1, "seasonal":true, "seasonal_periods":1});
    input["values"]["x"] = json!([2.0, null, 4.0, 10.0]);
    input["missing"]["x"] = json!([false, true, false, false]);
    input["nan_indices"] = json!({});
    let output = run("series_difference", &input, &ctx).unwrap();
    assert_eq!(
        output["columns"],
        json!([
            "other",
            "ts",
            "x",
            "x_diff_1_seasonal_1",
            "other_diff_1_seasonal_1"
        ])
    );
    assert_eq!(output["values"]["x"], input["values"]["x"]);
    assert_eq!(
        output["values"]["x_diff_1_seasonal_1"],
        json!([null, null, null, 6.0])
    );
    assert_eq!(output["info"]["columns"]["x"]["lost_observations"], 3);
    assert_eq!(output["info"]["summary"]["successful_difference"], 2);
    input["parameters"] = json!({"columns":["x"], "order":"auto"});
    assert_eq!(
        run("series_difference", &input, &ctx).unwrap_err().code,
        "unsupported_preprocess"
    );
    assert_eq!(ctx.used_bytes(), 0);
}

#[test]
fn detectors_follow_source_order_and_record_nan_scores_without_replacing_observations() {
    let ctx = RunContext::new(4 << 20, None);
    let mut input = frame();
    input["mode"] = json!("offline");
    input["entrypoint"] =
        json!("industrytslib.utils.ts_process.outliers.ZScoreOutlierDetector.detect");
    input["constructor"] = json!({"time_column":"ts"});
    input["parameters"] = json!({"columns":["x","other"], "threshold":0.75});
    let output = run("outlier_zscore", &input, &ctx).unwrap();
    assert_eq!(
        output["columns"],
        json!([
            "other",
            "ts",
            "x",
            "other_outlier_flag",
            "other_outlier_score",
            "x_outlier_flag",
            "x_outlier_score"
        ])
    );
    assert_eq!(output["values"]["other"], input["values"]["other"]);
    assert_eq!(
        output["values"]["other_outlier_flag"],
        json!([true, false, true, false])
    );
    assert_eq!(output["nan_indices"]["other"], json!([1]));
    assert_eq!(output["nan_indices"]["other_outlier_score"], json!([1, 3]));
    assert_eq!(
        output["missing"]["x_outlier_score"],
        json!([false, true, true, false])
    );
    assert_eq!(ctx.used_bytes(), 0);
}

#[test]
fn reject_inconsistent_masks_and_inexact_observations_before_filling() {
    let ctx = RunContext::new(4 << 20, None);
    for (path, bad, field) in [
        ("/missing/other/0", json!(true), "missing"),
        ("/nan_indices/other", json!([1, 1]), "nan_indices"),
        ("/nan_indices", json!({"x":[2]}), "nan_indices"),
        ("/values/x/0", json!(9007199254740993_u64), "value"),
        ("/parameters/columns", json!(["x", "x"]), "columns"),
        (
            "/parameters",
            json!({"columns":["x"],"limit":1,"center":false}),
            "parameters",
        ),
    ] {
        let mut input = frame();
        *input.pointer_mut(path).unwrap() = bad;
        let err = run("impute_forward_fill", &input, &ctx).unwrap_err();
        assert_eq!(err.field, field, "{path}");
        assert_eq!(ctx.used_bytes(), 0);
    }
}

#[test]
fn implicit_weights_cannot_expand_past_the_request_budget() {
    let ctx = RunContext::new(4 << 20, None);
    let mut input = frame();
    input["entrypoint"] =
        json!("industrytslib.utils.ts_process.smoothing.MovingAverageSmoothing.smooth");
    input["constructor"] = json!({"time_column":"ts"});
    input["parameters"] =
        json!({"columns":["x"], "method":"weighted", "center":false, "window_size":1000000});
    assert_eq!(
        run("smooth_moving_average", &input, &ctx).unwrap_err().code,
        "resource_exhausted"
    );
    assert_eq!(ctx.used_bytes(), 0);
}
