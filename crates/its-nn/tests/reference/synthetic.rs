use super::{ID, run};
use serde::Deserialize;
use serde_json::{Value, json};

// 只反序列化本算子的对照分支，其他规范 ID 由 serde 跳过。
#[derive(Deserialize)]
struct Mamba {
    #[serde(rename = "time_series:forecasting:MambaSimple")]
    mamba: Value,
}

#[derive(Deserialize)]
struct Reference {
    items: Mamba,
}

#[derive(Deserialize)]
struct Rules {
    bindings: Mamba,
    rules: Vec<Value>,
}

fn fixture() -> (Value, Value) {
    let reference: Reference = serde_json::from_str(include_str!(
        "../../../../evidence/references/synthetic.json"
    ))
    .unwrap();
    let mut branch = reference.items.mamba;
    let scan = &mut branch["selective_scan"];
    (
        json!({"id":ID, "branch":"selective_scan", "inputs":scan["inputs"].take()}),
        scan["outputs"].take(),
    )
}

fn compare(path: &str, expected: &Value, actual: &Value, atol: f64, rtol: f64) -> f64 {
    match (expected, actual) {
        (Value::Object(x), Value::Object(y)) => {
            assert!(x.keys().eq(y.keys()), "{path} 字段不一致");
            x.iter()
                .map(|(k, v)| compare(&format!("{path}.{k}"), v, &y[k], atol, rtol))
                .fold(0., f64::max)
        }
        (Value::Array(x), Value::Array(y)) => {
            assert_eq!(x.len(), y.len(), "{path} 维度不一致");
            x.iter()
                .zip(y)
                .enumerate()
                .map(|(i, (u, v))| compare(&format!("{path}[{i}]"), u, v, atol, rtol))
                .fold(0., f64::max)
        }
        (Value::Number(x), Value::Number(y)) => {
            let reference = x.as_f64().unwrap();
            let diff = (y.as_f64().unwrap() - reference).abs();
            assert!(
                diff <= atol + rtol * reference.abs(),
                "{path}: 参考 {x}, 实测 {y}, 偏差 {diff}"
            );
            diff
        }
        _ => panic!("{path} 输出不是同形数值张量"),
    }
}

#[test]
fn matches_every_approved_scan_field_and_preserves_chunk_gradients() {
    let (request, expected) = fixture();
    let actual = run(serde_json::from_value(request).unwrap(), None).unwrap();
    let table: Rules = serde_json::from_str(include_str!(
        "../../../../evidence/rules/4.0.1-p1-candidate-1.json"
    ))
    .unwrap();
    let bindings = table.bindings.mamba.as_object().unwrap();
    assert_eq!(actual.as_object().unwrap().len(), 2);
    for mode in ["whole", "chunk_diagnostic"] {
        assert!(
            bindings
                .keys()
                .eq(expected[mode].as_object().unwrap().keys())
        );
        assert!(bindings.keys().eq(actual[mode].as_object().unwrap().keys()));
        for (field, binding) in bindings {
            let mut matching = table.rules.iter().filter(|rule| {
                rule["id"] == ID
                    && rule["task"] == "forecasting"
                    && rule["device"] == "cpu"
                    && rule["precision"] == "float32"
                    && rule["unit"] == binding["unit"]
                    && rule["output"] == binding["output"]
            });
            let rule = matching.next().unwrap();
            assert!(matching.next().is_none());
            let path = format!("{mode}.{field}");
            let diff = compare(
                &path,
                &expected[mode][field],
                &actual[mode][field],
                rule["atol"].as_f64().unwrap(),
                rule["rtol"].as_f64().unwrap(),
            );
            eprintln!("{path} 最大绝对误差 {diff:e}");
            if field != "block_initial_states" {
                assert_eq!(
                    actual[mode][field], actual["whole"][field],
                    "分块改变了 {field}"
                );
            }
        }
    }
}

#[test]
fn rejects_wrong_branch_precision_and_invalid_mask() {
    let (request, _) = fixture();
    for (pointer, bad) in [
        ("/branch", json!("forecast")),
        ("/inputs/dtype", json!("float64")),
        ("/inputs/valid/0/2/1", json!(false)),
    ] {
        let mut damaged = request.clone();
        *damaged.pointer_mut(pointer).unwrap() = bad;
        assert!(
            run(serde_json::from_value(damaged).unwrap(), None).is_err(),
            "{pointer}"
        );
    }
}
