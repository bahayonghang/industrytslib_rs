//! 离线参考校验入口：从 stdin 读取冻结 JSON 分支，向 stdout 输出同构 outputs JSON。
//! 错误仅向 stderr 输出稳定错误码，不包含输入值、字段原文或底层序列化错误。

use std::io::{self, Read, Write};
use std::process::ExitCode;

use its_core::RunContext;
use its_runtime::monitoring::{
    ConsumerInput, DriftInput, EventsInput, RollingInput, run_consumer, run_drift, run_events,
    run_rolling,
};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    id: Option<String>,
    scenario: String,
    branch: String,
    inputs: Value,
}

fn run(input: impl Read, output: impl Write) -> Result<(), &'static str> {
    let request: Request = serde_json::from_reader(input).map_err(|_| "invalid_request")?;
    if request.id.is_some() {
        return Err("invalid_id");
    }
    if request.scenario != "synthetic" && request.scenario != "yangquan" {
        return Err("unknown_scenario");
    }
    match request.branch.as_str() {
        "rolling" | "perturbed" => {
            let parsed: RollingInput =
                serde_json::from_value(request.inputs).map_err(|_| "invalid_inputs")?;
            let ctx = RunContext::new(1 << 22, None);
            let result = run_rolling(&parsed, &ctx).map_err(|error| error.code)?;
            if ctx.used_bytes() != 0 {
                return Err("resource_leak");
            }
            serde_json::to_writer(output, &result).map_err(|_| "output_error")
        }
        "events" => {
            if request.scenario != "synthetic" {
                return Err("invalid_scenario_branch");
            }
            let parsed: EventsInput =
                serde_json::from_value(request.inputs).map_err(|_| "invalid_inputs")?;
            let result = run_events(&parsed).map_err(|error| error.code)?;
            serde_json::to_writer(output, &result).map_err(|_| "output_error")
        }
        "drift" => {
            if request.scenario != "synthetic" {
                return Err("invalid_scenario_branch");
            }
            let parsed: DriftInput =
                serde_json::from_value(request.inputs).map_err(|_| "invalid_inputs")?;
            let result = run_drift(&parsed).map_err(|error| error.code)?;
            serde_json::to_writer(output, &result).map_err(|_| "output_error")
        }
        "consumer" => {
            if request.scenario != "synthetic" {
                return Err("invalid_scenario_branch");
            }
            let parsed: ConsumerInput =
                serde_json::from_value(request.inputs).map_err(|_| "invalid_inputs")?;
            let result = run_consumer(&parsed).map_err(|error| error.code)?;
            serde_json::to_writer(output, &result).map_err(|_| "output_error")
        }
        _ => Err("unknown_branch"),
    }
}

fn main() -> ExitCode {
    match run(io::stdin().lock(), io::stdout().lock()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(code) => {
            eprintln!("{code}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::run;

    #[test]
    fn errors_return_static_codes_without_echoing_inputs() {
        let sentinel = "SECRET_INPUT_SENTINEL_9f3c";
        let cases = [
            (format!("{{\"secret\":\"{sentinel}\"}}"), "invalid_request"),
            (
                format!(
                    "{{\"id\":\"{sentinel}\",\"scenario\":\"synthetic\",\"branch\":\"drift\",\"inputs\":{{}}}}"
                ),
                "invalid_id",
            ),
            (
                format!(
                    "{{\"id\":null,\"scenario\":\"{sentinel}\",\"branch\":\"drift\",\"inputs\":{{}}}}"
                ),
                "unknown_scenario",
            ),
            (
                format!(
                    "{{\"id\":null,\"scenario\":\"synthetic\",\"branch\":\"{sentinel}\",\"inputs\":{{}}}}"
                ),
                "unknown_branch",
            ),
            (
                "{\"id\":null,\"scenario\":\"yangquan\",\"branch\":\"events\",\"inputs\":{}}"
                    .to_owned(),
                "invalid_scenario_branch",
            ),
            (
                format!(
                    "{{\"id\":null,\"scenario\":\"synthetic\",\"branch\":\"drift\",\"inputs\":{{\"{sentinel}\":1}}}}"
                ),
                "invalid_inputs",
            ),
            (
                format!(
                    "{{\"id\":null,\"scenario\":\"synthetic\",\"branch\":\"drift\",\"inputs\":{{\"version\":\"{sentinel}\",\"column\":\"x\",\"statistic\":\"bad\",\"reference\":[1.0],\"windows\":[[1.0]],\"threshold\":0.5,\"comparison\":\"gt\"}}}}"
                ),
                "invalid_monitoring",
            ),
        ];

        for (payload, expected) in cases {
            let mut out = Vec::new();
            let err = run(payload.as_bytes(), &mut out).unwrap_err();
            assert_eq!(err, expected);
            assert!(!err.contains(sentinel));
            assert!(out.is_empty());
        }
    }
}
