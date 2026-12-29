use its_models::dlinear::ID;
use serde_json::{Value, json};

fn compare(path: &str, expected: &Value, actual: &Value, atol: f64, rtol: f64) {
    match (expected, actual) {
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path} 维度不符");
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                compare(&format!("{path}[{i}]"), x, y, atol, rtol);
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert!(a.keys().eq(b.keys()), "{path} 参数名不符");
            for (key, value) in a {
                compare(&format!("{path}.{key}"), value, &b[key], atol, rtol);
            }
        }
        (Value::Number(a), Value::Number(b)) => {
            let x = a.as_f64().unwrap();
            let y = b.as_f64().unwrap();
            assert!(
                (x - y).abs() <= atol + rtol * x.abs(),
                "{path}: 参考 {x} 实测 {y}"
            );
        }
        _ => panic!("{path} 不是同形数值张量"),
    }
}

#[test]
fn four_branches_match_approved_pytorch_outputs() {
    let reference: Value = serde_json::from_str(include_str!(
        "../../../../evidence/references/synthetic.json"
    ))
    .unwrap();
    let rules: Value = serde_json::from_str(include_str!(
        "../../../../evidence/rules/4.0.1-p1-candidate-1.json"
    ))
    .unwrap();
    let bindings = rules["bindings"][ID].as_object().unwrap();
    for branch in ["shared_7", "shared_8", "individual_7", "individual_8"] {
        let case = &reference["items"][ID][branch];
        let request = json!({"id": ID, "branch": branch, "inputs": case["inputs"]});
        let mut bytes = Vec::new();
        let tmp = tempfile::tempdir().unwrap();
        let package = tmp.path().join("updated");
        super::run(
            serde_json::to_vec(&request).unwrap().as_slice(),
            &mut bytes,
            &package,
        )
        .unwrap();
        let actual: Value = serde_json::from_slice(&bytes).unwrap();
        let expected = &case["outputs"];
        assert!(bindings.keys().eq(expected.as_object().unwrap().keys()));
        assert!(bindings.keys().eq(actual.as_object().unwrap().keys()));
        for (key, binding) in bindings {
            let unit = binding["unit"]
                .as_str()
                .unwrap()
                .replace("$sample", "synthetic");
            let mut matches = rules["rules"].as_array().unwrap().iter().filter(|rule| {
                rule["id"] == ID
                    && rule["unit"] == unit
                    && rule["output"] == binding["output"]
                    && rule["device"] == "cpu"
                    && rule["precision"] == "float32"
                    && rule["task"] == "forecasting"
            });
            let rule = matches.next().unwrap();
            assert!(matches.next().is_none());
            compare(
                &format!("{branch}.{key}"),
                &expected[key],
                &actual[key],
                rule["atol"].as_f64().unwrap(),
                rule["rtol"].as_f64().unwrap(),
            );
        }
        assert_eq!(actual["updated_prediction"], actual["reloaded_prediction"]);
        let mut input = json!({
            "config": {"seq_len": case["inputs"]["config"]["seq_len"], "pred_len": 2,
                       "moving_avg": 3, "channels": case["inputs"]["channels"],
                       "individual": case["inputs"]["individual"]},
            "x": case["inputs"]["x"],
        });
        let mut prediction = Vec::new();
        super::predict(
            serde_json::to_vec(&input).unwrap().as_slice(),
            &mut prediction,
            &package,
        )
        .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&prediction).unwrap(),
            actual["updated_prediction"]
        );
        input["weights"] = case["inputs"]["weights"].clone();
        assert!(
            super::predict(
                serde_json::to_vec(&input).unwrap().as_slice(),
                &mut prediction,
                &package
            )
            .is_err()
        );
    }
}
