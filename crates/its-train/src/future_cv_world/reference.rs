//! `4.0.1-cpu-9`（#26）FutureCV 条件世界模型族离线参考 JSON 分派入口。

use its_core::{Error, RunContext};
use its_models::future_cv_world::{
    FUTURE_CV_COND_MAMBA_MOE_WORLD_ID, FUTURE_CV_DIRECT_FUSION_WORLD_MODEL_ID,
    FUTURE_CV_INVERTED_WORLD_MODEL_ID, FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID,
    FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID, FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID,
    FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID,
};
use serde_json::Value;

const ORIGIN: &str = "future_cv_world";

pub fn run_reference_json(raw: &str, ctx: &RunContext) -> Result<Value, Error> {
    ctx.check()?;
    let _req_permit = ctx.reserve(raw.len().saturating_mul(2))?;
    let parsed: Value = serde_json::from_str(raw)
        .map_err(|_| Error::new("invalid_inputs", "request", ORIGIN, "请求 JSON 格式无效"))?;
    if !parsed.is_object() {
        return Err(Error::new(
            "invalid_inputs",
            "request",
            ORIGIN,
            "请求顶层须为 JSON 对象",
        ));
    }
    let id = parsed
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::new("invalid_inputs", "id", ORIGIN, "缺少或非法的模型 id 字段"))?;
    let branch = parsed
        .get("branch")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            Error::new(
                "invalid_inputs",
                "branch",
                ORIGIN,
                "缺少或非法的参考分支字段",
            )
        })?;
    let inputs = parsed
        .get("inputs")
        .filter(|v| v.is_object())
        .ok_or_else(|| {
            Error::new(
                "invalid_inputs",
                "inputs",
                ORIGIN,
                "缺少或非法的 inputs 对象字段",
            )
        })?;

    ctx.check()?;
    let res = match id {
        FUTURE_CV_COND_MAMBA_MOE_WORLD_ID => super::cond_mamba_moe::run_case(branch, inputs, ctx),
        FUTURE_CV_DIRECT_FUSION_WORLD_MODEL_ID => {
            super::direct_fusion::run_case(branch, inputs, ctx)
        }
        FUTURE_CV_INVERTED_WORLD_MODEL_ID => super::inverted::run_case(branch, inputs, ctx),
        FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID => {
            super::mamba_cross_attn::run_case(branch, inputs, ctx)
        }
        FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID => {
            super::paper_aligned::run_paper_aligned_case(branch, inputs, ctx)
        }
        FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID => {
            super::paper_aligned::run_concat_fusion_case(branch, inputs, ctx)
        }
        FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID => {
            super::paper_aligned::run_oracle_zeroed_case(branch, inputs, ctx)
        }
        _ => {
            return Err(Error::new(
                "invalid_model",
                "id",
                ORIGIN,
                "未知 FutureCV 条件世界模型 ID",
            ));
        }
    };
    res.map_err(Error::from)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::time::{Duration, Instant};

    use its_models::future_cv_world::package::ALL_FUTURE_CV_WORLD_IDS;
    use serde_json::json;

    use super::*;

    fn compare_numeric(path: &str, expected: &Value, actual: &Value, atol: f64, rtol: f64) {
        match (expected, actual) {
            (Value::Number(e), Value::Number(a)) => {
                let ev = e.as_f64().expect("expected 须为有限 f64");
                let av = a.as_f64().expect("actual 须为有限 f64");
                assert!(av.is_finite(), "{path}: actual 非有限值");
                let diff = (av - ev).abs();
                let limit = atol + rtol * ev.abs();
                assert!(
                    diff <= limit,
                    "{path}: 超出容差 diff={diff:.6e} > limit={limit:.6e} (expected={ev:.8e}, actual={av:.8e}, atol={atol}, rtol={rtol})"
                );
            }
            (Value::Array(ea), Value::Array(aa)) => {
                assert_eq!(ea.len(), aa.len(), "{path}: 数组长度不匹配");
                for (i, (ev, av)) in ea.iter().zip(aa.iter()).enumerate() {
                    compare_numeric(&format!("{path}[{i}]"), ev, av, atol, rtol);
                }
            }
            (Value::Object(eo), Value::Object(ao)) => {
                let ek: BTreeSet<&str> = eo.keys().map(String::as_str).collect();
                let ak: BTreeSet<&str> = ao.keys().map(String::as_str).collect();
                assert_eq!(ek, ak, "{path}: 映射键集合不匹配");
                for (k, ev) in eo {
                    compare_numeric(&format!("{path}.{k}"), ev, &ao[k], atol, rtol);
                }
            }
            _ => panic!("{path}: 数值节点类型不匹配 expected={expected} actual={actual}"),
        }
    }

    fn find_rule<'a>(rules: &'a Value, id: &str, output: &str, binding_unit: &str) -> &'a Value {
        let unit = match binding_unit {
            "sample" | "metric" => rules["sample_units"]["synthetic"]
                .as_str()
                .expect("sample_units.synthetic 缺失"),
            other => other,
        };
        let mut matched = rules["rules"]
            .as_array()
            .expect("rules 须为数组")
            .iter()
            .filter(|r| {
                r["id"] == id
                    && r["output"] == output
                    && r["unit"] == unit
                    && r["device"] == "cpu"
                    && r["precision"] == "float32"
                    && r["task"] == "long_term_forecast"
            });
        let rule = matched
            .next()
            .unwrap_or_else(|| panic!("未找到规则：id={id}, output={output}, unit={unit}"));
        assert!(
            matched.next().is_none(),
            "命中多条规则：id={id}, output={output}, unit={unit}"
        );
        rule
    }

    #[test]
    fn rejects_invalid_json_missing_fields_unknown_id_and_unknown_branch() {
        let ctx = RunContext::new(32 << 20, None);

        let bad_json = run_reference_json("{not-json", &ctx).unwrap_err();
        assert_eq!(bad_json.code, "invalid_inputs");

        let bad_top = run_reference_json("[]", &ctx).unwrap_err();
        assert_eq!(bad_top.code, "invalid_inputs");

        let missing_id =
            run_reference_json(r#"{"branch":"contract","inputs":{}}"#, &ctx).unwrap_err();
        assert_eq!(missing_id.code, "invalid_inputs");

        let missing_branch = run_reference_json(
            r#"{"id":"time_series:forecasting:FutureCVDirectFusionWorldModel","inputs":{}}"#,
            &ctx,
        )
        .unwrap_err();
        assert_eq!(missing_branch.code, "invalid_inputs");

        let missing_inputs = run_reference_json(
            r#"{"id":"time_series:forecasting:FutureCVDirectFusionWorldModel","branch":"contract"}"#,
            &ctx,
        )
        .unwrap_err();
        assert_eq!(missing_inputs.code, "invalid_inputs");

        let non_obj_inputs = run_reference_json(
            r#"{"id":"time_series:forecasting:FutureCVDirectFusionWorldModel","branch":"contract","inputs":[]}"#,
            &ctx,
        )
        .unwrap_err();
        assert_eq!(non_obj_inputs.code, "invalid_inputs");

        let unknown_id = run_reference_json(
            r#"{"id":"unknown:id:SecretProbe","branch":"contract","inputs":{}}"#,
            &ctx,
        )
        .unwrap_err();
        assert_eq!(unknown_id.code, "invalid_model");
        assert!(!unknown_id.reason.contains("SecretProbe"));
        assert!(!unknown_id.origin.contains("SecretProbe"));

        for canonical_id in ALL_FUTURE_CV_WORLD_IDS {
            let payload = json!({
                "id": canonical_id,
                "branch": "__nonexistent_branch__",
                "inputs": {}
            })
            .to_string();
            let err = run_reference_json(&payload, &ctx).unwrap_err();
            assert_eq!(err.code, "invalid_inputs", "id={canonical_id}");
            assert!(
                !err.reason.contains("__nonexistent_branch__"),
                "id={canonical_id} 不应回显未知分支"
            );
            assert!(
                !err.origin.contains("__nonexistent_branch__"),
                "id={canonical_id} 不应回显未知分支"
            );
        }
    }

    #[test]
    fn respects_cancellation_deadline_and_memory_budget() {
        let payload = json!({
            "id": FUTURE_CV_DIRECT_FUSION_WORLD_MODEL_ID,
            "branch": "contract",
            "inputs": {}
        })
        .to_string();

        let cancelled = RunContext::new(32 << 20, None);
        cancelled.cancel();
        let err = run_reference_json(&payload, &cancelled).unwrap_err();
        assert_eq!(err.code, "cancelled");

        let expired = RunContext::new(32 << 20, Some(Instant::now()));
        std::thread::sleep(Duration::from_millis(2));
        let err = run_reference_json(&payload, &expired).unwrap_err();
        assert_eq!(err.code, "deadline_exceeded");

        let tiny = RunContext::new(16, None);
        let err = run_reference_json(&payload, &tiny).unwrap_err();
        assert_eq!(err.code, "resource_exhausted");
    }

    #[test]
    fn matches_all_31_synthetic_branches_via_run_reference_json() {
        let reference: Value =
            serde_json::from_str(include_str!("../../../../evidence/references/26.json"))
                .expect("解析 evidence/references/26.json 失败");
        let rules: Value =
            serde_json::from_str(include_str!("../../../../evidence/rules/4.0.1-cpu-9.json"))
                .expect("解析 evidence/rules/4.0.1-cpu-9.json 失败");

        let exact_set: BTreeSet<&str> = rules["exact"]
            .as_array()
            .expect("exact 须为数组")
            .iter()
            .map(|v| v.as_str().expect("exact 元素须为字符串"))
            .collect();
        let items = reference["items"]
            .as_object()
            .expect("26.json items 须为对象");
        let expected_ids: BTreeSet<&str> = ALL_FUTURE_CV_WORLD_IDS.into_iter().collect();
        let actual_ids: BTreeSet<&str> = items.keys().map(String::as_str).collect();
        assert_eq!(actual_ids, expected_ids, "26.json 规范 ID 集合不符");

        let ctx = RunContext::new(256 << 20, None);
        let mut total_branches = 0usize;

        for id in ALL_FUTURE_CV_WORLD_IDS {
            let bindings = rules["tickets"]["26"]["bindings"][id]
                .as_object()
                .unwrap_or_else(|| panic!("缺少 {id} bindings"));
            let branches = items[id]
                .as_object()
                .unwrap_or_else(|| panic!("{id} 条目须为对象"));

            for (branch, case) in branches {
                total_branches += 1;
                let payload = json!({
                    "id": id,
                    "branch": branch,
                    "inputs": case["inputs"],
                })
                .to_string();
                let actual = run_reference_json(&payload, &ctx).unwrap_or_else(|e| {
                    panic!("{id}/{branch} 经 run_reference_json 执行失败：{e}")
                });
                let actual_obj = actual
                    .as_object()
                    .unwrap_or_else(|| panic!("{id}/{branch} 输出须为对象"));
                let expected_obj = case["outputs"]
                    .as_object()
                    .unwrap_or_else(|| panic!("{id}/{branch} 参考输出须为对象"));

                let act_keys: BTreeSet<&str> = actual_obj.keys().map(String::as_str).collect();
                let exp_keys: BTreeSet<&str> = expected_obj.keys().map(String::as_str).collect();
                assert_eq!(act_keys, exp_keys, "{id}/{branch} 输出键集合与参考不符");

                for (key, exp_val) in expected_obj {
                    let binding_unit = bindings
                        .get(key)
                        .and_then(Value::as_str)
                        .unwrap_or_else(|| panic!("bindings 缺少键 {id}/{key}"));
                    let act_val = &actual_obj[key];
                    let path = format!("{id}/{branch}.{key}");
                    if binding_unit == "exact" {
                        assert!(
                            exact_set.contains(key.as_str()),
                            "{path} 标记为 exact 但未登记在 rules.exact"
                        );
                        assert_eq!(act_val, exp_val, "{path} 精确项不匹配");
                    } else {
                        let rule = find_rule(&rules, id, key, binding_unit);
                        let atol = rule["atol"].as_f64().expect("atol 缺失");
                        let rtol = rule["rtol"].as_f64().expect("rtol 缺失");
                        compare_numeric(&path, exp_val, act_val, atol, rtol);
                    }
                }
            }
        }

        assert_eq!(total_branches, 31, "#26 合成分支总数须为 31");
    }
}
