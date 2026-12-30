#![cfg(feature = "project")]

use std::fs;
use std::path::Path;

use its_core::{Error, RunContext};
use its_models::dlinear::{self, Config, DLinear, Named};
use its_models::ridge::{self, RidgePlan, Solver, Standardize, Structure};
use its_runtime::project;
use serde_json::{Value, json};

fn execute(dir: &Path, id: &str, operation: &str, input: &Value) -> Result<Value, Error> {
    execute_raw(dir, id, operation, &serde_json::to_vec(input).unwrap())
}

fn execute_raw(dir: &Path, id: &str, operation: &str, input: &[u8]) -> Result<Value, Error> {
    let path = dir.join("project.toml");
    let package = if operation == "load" {
        "package = 'model'"
    } else {
        ""
    };
    fs::write(&path, format!("schema_version = 1\nrun_id = 'model-case'\nid = '{id}'\noperation = '{operation}'\ninput = 'input.json'\n{package}\n")).unwrap();
    fs::write(dir.join("input.json"), input).unwrap();
    let ctx = RunContext::new(1 << 20, None);
    let result =
        project::run(&path, &ctx).map(|result| serde_json::from_slice(result.as_bytes()).unwrap());
    assert_eq!(ctx.used_bytes(), 0);
    result
}

#[test]
fn ridge_replay_uses_the_packaged_regression_and_scale_not_the_supplied_labels() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = RunContext::new(1 << 20, None);
    let columns = vec!["value".to_owned(), "double_value".to_owned()];
    let structure = Structure {
        seq_len: 1,
        pred_len: 1,
        target_columns: columns.clone(),
        alpha: 1.,
        fit_intercept: true,
        solver: Solver::Svd,
    };
    let transform = Standardize {
        fit_range: [0, 2],
        mean: vec![7., 14.],
        scale: vec![2., 2.],
    };
    RidgePlan::new(
        columns,
        structure,
        transform.into_fitted(&ctx).unwrap(),
        &ctx,
    )
    .unwrap()
    .fit(&[0., 0.], &[3., 6.], &ctx)
    .unwrap()
    .save(&dir.path().join("model"), "model")
    .unwrap();
    let mut input = json!({
        "windows": [[[1, 2]]], "targets": [[[1, 2], [9, 18]]], "holdout": [[[4, 8]]],
        "parameters": {"pred_len": 1, "ml_params": {"alpha": 1, "fit_intercept": true, "solver": "svd"}},
        "mean": 0, "scale": 1, "fit_range": [0, 2]
    });
    let result = execute(dir.path(), ridge::ID, "load", &input).unwrap();
    assert_eq!(result["outputs"]["labels"], json!([[9., 18.]]));
    assert_eq!(result["outputs"]["prediction"], json!([[3., 6.]]));
    assert_eq!(result["outputs"]["holdout_first_channel"], json!([[13.]]));
    // 即使未参与拟合的窗口也不能交换两列。
    input["holdout"] = json!([[[8, 4]]]);
    let error = execute(dir.path(), ridge::ID, "load", &input).unwrap_err();
    assert_eq!(error.field, "holdout");
}

#[test]
fn ridge_checks_integer_literals_before_training_and_before_loading() {
    let dir = tempfile::tempdir().unwrap();
    let input = r#"{
        "windows":[[[1,2]]],"targets":[[[0,0]]],"holdout":[[[1,2]]],
        "parameters":{"pred_len":1,"ml_params":{"alpha":1,"fit_intercept":true,"solver":"svd"}},
        "mean":-18446744073709551616,"scale":9007199254740994,"fit_range":[0,2]
    }"#;
    let receipt = execute_raw(dir.path(), ridge::ID, "train", input.as_bytes()).unwrap();
    assert_eq!(
        receipt["outputs"]["holdout_first_channel"],
        json!([[-18446744073709551616.0]])
    );
    for (old, bad, field) in [
        ("-18446744073709551616", "9007199254740993", "mean"),
        ("-18446744073709551616", "-9223372036854775809", "mean"),
        ("9007199254740994", "18446744073709551617", "scale"),
        (
            "\"alpha\":1",
            "\"alpha\":9007199254740993",
            "parameters.ml_params.alpha",
        ),
        (
            "\"alpha\":1",
            "\"alpha\":\"1\"",
            "parameters.ml_params.alpha",
        ),
        ("9007199254740994", "1e999", "scale"),
        (
            "\"windows\":[[[1,2",
            "\"windows\":[[[9007199254740993,18014398509481984",
            "windows[0][0][0]",
        ),
    ] {
        let bad = input.replace(old, bad);
        for operation in ["train", "load"] {
            let err = execute_raw(dir.path(), ridge::ID, operation, bad.as_bytes()).unwrap_err();
            assert_eq!((err.code, err.field.as_str()), ("invalid_data", field));
        }
    }
    let extra = format!("{input} 0");
    let err = execute_raw(dir.path(), ridge::ID, "train", extra.as_bytes()).unwrap_err();
    assert_eq!((err.code, err.field.as_str()), ("invalid_data", "input"));
}

#[test]
fn dlinear_load_preserves_every_axis_and_rejects_training_fields() {
    use candle_core::{Device, Tensor};

    let dir = tempfile::tempdir().unwrap();
    let cfg = Config {
        seq_len: 2,
        pred_len: 1,
        moving_avg: 1,
        individual: false,
        channels: vec!["a".into(), "b".into()],
    };
    let mut parameters = Named::new();
    for branch in ["Linear_Seasonal", "Linear_Trend"] {
        parameters.insert(
            format!("{branch}.weight"),
            Tensor::new(&[[0f32, 1.]], &Device::Cpu).unwrap(),
        );
        parameters.insert(
            format!("{branch}.bias"),
            Tensor::new(&[0f32], &Device::Cpu).unwrap(),
        );
    }
    DLinear::from_named(cfg.clone(), parameters)
        .unwrap()
        .save_inference(&dir.path().join("model"))
        .unwrap();
    let input = json!({"config":cfg, "x":[[[1,2],[3,4]], [[5,6],[7,8]]]});
    let result = execute(dir.path(), dlinear::ID, "load", &input).unwrap();
    assert_eq!(
        result["outputs"],
        json!({"prediction":[[[3.,4.]], [[7.,8.]]]})
    );
    for names in [json!(["a", "a"]), json!(["", "b"]), json!([])] {
        let mut invalid = input.clone();
        invalid["config"]["channels"] = names;
        let err = execute(dir.path(), dlinear::ID, "load", &invalid).unwrap_err();
        assert_eq!(
            (err.code, err.field.as_str()),
            ("invalid_model", "config.channels")
        );
    }
    let mut reordered = input.clone();
    reordered["config"]["channels"] = json!(["b", "a"]);
    assert_eq!(
        execute(dir.path(), dlinear::ID, "load", &reordered)
            .unwrap_err()
            .code,
        "invalid_package"
    );
    let mut ragged = input.clone();
    ragged["x"][0] = json!([[1, 2, 3], [4]]);
    assert_eq!(
        execute(dir.path(), dlinear::ID, "load", &ragged)
            .unwrap_err()
            .code,
        "invalid_shape"
    );
    let mut training = input;
    training["target"] = json!([[[3, 4]], [[7, 8]]]);
    assert!(execute(dir.path(), dlinear::ID, "load", &training).is_err());
}

#[test]
fn single_step_uses_the_masked_axes_and_reloads_the_update() {
    let dir = tempfile::tempdir().unwrap();
    let mut input = json!({
        "device":"cpu", "dtype":"float32", "seed":17, "channels":["a"],
        "config":{"task_name":"short_term_forecast","seq_len":2,"pred_len":1,"moving_avg":1,"enc_in":1},
        "individual":false, "loss":"mse_mean", "optimizer":{"name":"SGD","lr":0.25},
        "x":[[[1],[2]]], "valid":[[[true],[true]]], "target":[[[3]]], "target_valid":[[[true]]],
        "mask":null, "x_dec":null, "x_mark_enc":null, "x_mark_dec":null,
        "weights":{"Linear_Seasonal.weight":[[0,0]],"Linear_Seasonal.bias":[0],
                   "Linear_Trend.weight":[[0,1]],"Linear_Trend.bias":[0]}
    });
    let result = execute(dir.path(), dlinear::ID, "train", &input).unwrap();
    let output = &result["outputs"];
    assert_eq!(output["prediction"], json!([[[2.]]]));
    assert_eq!(output["loss"], json!(1.));
    // dMSE/dy = -2；趋势权重变为 [0.5, 2]，两路偏置各增加 0.5。
    assert_eq!(output["updated_prediction"], json!([[[5.5]]]));
    assert_eq!(output["reloaded_prediction"], json!([[[5.5]]]));
    input["optimizer"]["lr"] = json!(16_777_216);
    let result = execute(dir.path(), dlinear::ID, "train", &input).unwrap();
    // 增量为 14 倍学习率，原预测 2 在这一级 float32 间距下舍入。
    assert_eq!(
        result["outputs"]["reloaded_prediction"],
        json!([[[234881024.]]])
    );
    for lr in [json!(16_777_217), json!("1"), json!(true), json!(1e40)] {
        input["optimizer"]["lr"] = lr;
        let err = execute(dir.path(), dlinear::ID, "train", &input).unwrap_err();
        assert_eq!(
            (err.code, err.field.as_str()),
            ("invalid_data", "optimizer.lr")
        );
    }
    input["optimizer"]["lr"] = json!(0.25);
    input["target_valid"] = json!([[[false]]]);
    assert_eq!(
        execute(dir.path(), dlinear::ID, "train", &input)
            .unwrap_err()
            .code,
        "invalid_data"
    );
    input["target_valid"] = json!([[[true]]]);
    input["valid"] = json!([[[true, true]]]);
    assert_eq!(
        execute(dir.path(), dlinear::ID, "train", &input)
            .unwrap_err()
            .code,
        "invalid_shape"
    );
    input["valid"] = json!([[[true], [true]]]);
    input["config"]["moving_avg"] = json!(usize::MAX);
    assert_eq!(
        execute(dir.path(), dlinear::ID, "train", &input)
            .unwrap_err()
            .code,
        "resource_exhausted"
    );
}
