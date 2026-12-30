use std::path::Path;

use its_models::ridge::{ID, RidgePlan, Solver, Standardize, Structure};
use serde_json::{Value, json};

fn case() -> (Value, Value) {
    let mut reference: Value = serde_json::from_str(include_str!(
        "../../../../evidence/references/synthetic.json"
    ))
    .unwrap();
    let case = &mut reference["items"][ID]["rank_deficient"];
    let inputs = case["inputs"].take();
    (
        json!({"id":ID, "branch":"rank_deficient", "inputs":inputs}),
        case["outputs"].take(),
    )
}

fn execute(request: &Value, package: Option<&Path>) -> Value {
    let mut output = Vec::new();
    super::run(
        serde_json::to_vec(request).unwrap().as_slice(),
        package.map_or(super::Mode::Train, super::Mode::Load),
        &mut output,
    )
    .unwrap();
    serde_json::from_slice(&output).unwrap()
}

fn compare(actual: &Value, expected: &Value, atol: f64, rtol: f64) {
    if let Some(rows) = expected.as_array() {
        let values = actual.as_array().unwrap();
        assert_eq!(values.len(), rows.len());
        for (a, b) in values.iter().zip(rows) {
            compare(a, b, atol, rtol);
        }
    } else {
        let a = actual.as_f64().unwrap();
        let b = expected.as_f64().unwrap();
        assert!((a - b).abs() <= atol + rtol * b.abs(), "{a} != {b}");
    }
}

#[test]
fn retrains_from_inputs_and_matches_frozen_mltrainer_outputs() {
    let (mut request, expected) = case();
    let actual = execute(&request, None);
    assert_eq!(actual.as_object().unwrap().len(), 6);
    for key in ["design", "labels"] {
        assert_eq!(actual[key], expected[key]);
    }
    for key in ["coefficients", "intercept", "prediction"] {
        compare(&actual[key], &expected[key], 1e-10, 1e-8);
    }
    let key = "holdout_first_channel";
    compare(&actual[key], &expected[key], 1e-8, 1e-9);
    request["inputs"]["holdout"][0][0][0] = json!(500.);
    let changed = execute(&request, None);
    assert_ne!(changed[key], actual[key]);
    assert_eq!(changed["coefficients"], actual["coefficients"]);
    assert_eq!(changed["intercept"], actual["intercept"]);
}

#[test]
fn exported_model_predicts_from_structure_and_windows_alone() {
    let (request, expected) = case();
    let dir = std::env::temp_dir().join(format!("its-ridge-export-{}", std::process::id()));
    super::run(
        serde_json::to_vec(&request).unwrap().as_slice(),
        super::Mode::Export(&dir),
        std::io::sink(),
    )
    .unwrap();
    let mut inference = json!({
        "columns": ["value", "double_value"],
        "structure": {
            "seq_len": 3, "pred_len": 2, "target_columns": ["value", "double_value"],
            "alpha": 1.0, "fit_intercept": true, "solver": "svd"
        },
        "standardized_windows": request["inputs"]["windows"],
    });
    let predict = |input: &Value| -> super::Result<Value> {
        let mut output = Vec::new();
        super::predict(
            serde_json::to_vec(input).unwrap().as_slice(),
            &dir,
            &mut output,
        )?;
        Ok(serde_json::from_slice(&output)?)
    };
    let prediction = predict(&inference).unwrap();
    compare(&prediction, &expected["prediction"], 1e-10, 1e-8);
    inference["targets"] = request["inputs"]["targets"].clone();
    assert!(predict(&inference).is_err());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn loading_uses_the_saved_regression_and_transform_not_the_replay_labels() {
    let columns = vec!["value".to_owned(), "double_value".to_owned()];
    let structure = Structure {
        seq_len: 3,
        pred_len: 2,
        target_columns: columns.clone(),
        alpha: 1.,
        fit_intercept: true,
        solver: Solver::Svd,
    };
    let scale = Standardize {
        fit_range: [0, 48],
        mean: vec![7., 14.],
        scale: vec![2., 2.],
    };
    // 独立训练的单样本模型只能给出常量预测。请求内的标签与缩放都不相同。
    let ctx = its_core::RunContext::new(1 << 20, None);
    let model = RidgePlan::new(columns, structure, scale.into_fitted(&ctx).unwrap(), &ctx)
        .unwrap()
        .fit(&[0.; 6], &[0., 1., 2., 3.], &ctx)
        .unwrap();
    let dir = std::env::temp_dir().join(format!("its-ridge-reference-{}", std::process::id()));
    model.save(&dir, "constant").unwrap();
    let (request, _) = case();
    let output = execute(&request, Some(&dir));
    std::fs::remove_dir_all(dir).unwrap();
    assert_eq!(output.as_object().unwrap().len(), 6);
    assert_eq!(output["intercept"], json!([0., 1., 2., 3.]));
    assert_eq!(output["prediction"][0], json!([0., 1., 2., 3.]));
    assert_eq!(output["holdout_first_channel"][0], json!([7., 11.]));
}
