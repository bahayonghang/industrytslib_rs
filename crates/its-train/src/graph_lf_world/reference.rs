//! `4.0.1-cpu-8`（#25）图预测、TimeMixer、低频条件世界模型与 FutureCV 适配器离线参考 JSON 分派入口。

use its_core::{Error, RunContext};
use its_models::graph_lf_world::{
    DAG_ID, FUTURE_CV_ADAPTER_TIMEMIXER_ID, GCGNET_ID, GTFTS_ID, LFCOND_MAMBA_MOE_WORLD_ID,
    LFCOND_PATCHTST_WORLD_ID, LFCOND_TIMEMIXER_WORLD_ID, TIMEMIXER_ID,
};
use serde_json::Value;

const ORIGIN: &str = "graph_lf_world";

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
        TIMEMIXER_ID => super::timemixer::run_branch(branch, inputs, ctx),
        GCGNET_ID => super::gcgnet::run_branch(branch, inputs, ctx),
        GTFTS_ID => super::gtfts::run_branch(branch, inputs, ctx),
        DAG_ID => super::dag::run_branch(branch, inputs, ctx),
        LFCOND_MAMBA_MOE_WORLD_ID => super::lfcond_mamba::run_branch(branch, inputs, ctx),
        LFCOND_PATCHTST_WORLD_ID => super::lfcond_patchtst::run_branch(branch, inputs, ctx),
        LFCOND_TIMEMIXER_WORLD_ID => super::lfcond_timemixer::run_branch(branch, inputs, ctx),
        FUTURE_CV_ADAPTER_TIMEMIXER_ID => super::fcv_timemixer::run_branch(branch, inputs, ctx),
        _ => {
            return Err(Error::new(
                "invalid_model",
                "id",
                ORIGIN,
                "未知图预测或低频条件世界模型 ID",
            ));
        }
    };
    res.map_err(Error::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_json_missing_fields_unknown_id_and_unknown_branch() {
        let ctx = RunContext::new(32 << 20, None);

        let bad_json = run_reference_json("{not-json", &ctx).unwrap_err();
        assert_eq!(bad_json.code, "invalid_inputs");

        let bad_top = run_reference_json("[]", &ctx).unwrap_err();
        assert_eq!(bad_top.code, "invalid_inputs");

        let missing_inputs = run_reference_json(
            r#"{"id":"time_series:forecasting:TimeMixer","branch":"contract"}"#,
            &ctx,
        )
        .unwrap_err();
        assert_eq!(missing_inputs.code, "invalid_inputs");

        let unknown_id = run_reference_json(
            r#"{"id":"unknown:id:Nope","branch":"contract","inputs":{}}"#,
            &ctx,
        )
        .unwrap_err();
        assert_eq!(unknown_id.code, "invalid_model");
        assert!(!unknown_id.reason.contains("Nope"));
        assert!(!unknown_id.origin.contains("Nope"));

        for canonical_id in [
            TIMEMIXER_ID,
            GCGNET_ID,
            GTFTS_ID,
            DAG_ID,
            LFCOND_MAMBA_MOE_WORLD_ID,
            LFCOND_PATCHTST_WORLD_ID,
            LFCOND_TIMEMIXER_WORLD_ID,
            FUTURE_CV_ADAPTER_TIMEMIXER_ID,
        ] {
            let payload = serde_json::json!({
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
    fn respects_cancellation_and_memory_budget() {
        let cancelled = RunContext::new(32 << 20, None);
        cancelled.cancel();
        let err = run_reference_json(
            r#"{"id":"time_series:forecasting:GTFTS","branch":"contract","inputs":{}}"#,
            &cancelled,
        )
        .unwrap_err();
        assert_eq!(err.code, "cancelled");

        let tiny = RunContext::new(16, None);
        let err = run_reference_json(
            r#"{"id":"time_series:forecasting:GTFTS","branch":"contract","inputs":{}}"#,
            &tiny,
        )
        .unwrap_err();
        assert_eq!(err.code, "resource_exhausted");
    }
}
