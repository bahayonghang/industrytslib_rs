//! 离线参考校验入口：从 stdin 读取冻结 JSON 分支，向 stdout 输出同构 outputs JSON。

use std::error::Error;
use std::io::{self, Read, Write};

use its_core::RunContext;
use its_runtime::monitoring::{
    ConsumerInput, DriftInput, EventsInput, RollingInput, run_consumer, run_drift, run_events,
    run_rolling,
};
use serde::Deserialize;
use serde_json::Value;

type Result<T, E = Box<dyn Error>> = std::result::Result<T, E>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    id: Option<String>,
    scenario: String,
    branch: String,
    inputs: Value,
}

fn run(input: impl Read, output: impl Write) -> Result<()> {
    let request: Request = serde_json::from_reader(input)?;
    if request.id.is_some() {
        return Err("监测契约不绑定算法 ID，id 必须为 null".into());
    }
    if request.scenario != "synthetic" && request.scenario != "yangquan" {
        return Err(format!("未知场景：{}", request.scenario).into());
    }
    match request.branch.as_str() {
        "rolling" | "perturbed" => {
            let parsed: RollingInput = serde_json::from_value(request.inputs)?;
            let ctx = RunContext::new(1 << 22, None);
            let result = run_rolling(&parsed, &ctx)?;
            if ctx.used_bytes() != 0 {
                return Err("时间折执行完成后仍有未释放的内存许可".into());
            }
            serde_json::to_writer(output, &result)?;
        }
        "events" => {
            if request.scenario != "synthetic" {
                return Err("events 分支仅适用于 synthetic 场景".into());
            }
            let parsed: EventsInput = serde_json::from_value(request.inputs)?;
            let result = run_events(&parsed)?;
            serde_json::to_writer(output, &result)?;
        }
        "drift" => {
            if request.scenario != "synthetic" {
                return Err("drift 分支仅适用于 synthetic 场景".into());
            }
            let parsed: DriftInput = serde_json::from_value(request.inputs)?;
            let result = run_drift(&parsed)?;
            serde_json::to_writer(output, &result)?;
        }
        "consumer" => {
            if request.scenario != "synthetic" {
                return Err("consumer 分支仅适用于 synthetic 场景".into());
            }
            let parsed: ConsumerInput = serde_json::from_value(request.inputs)?;
            let result = run_consumer(&parsed)?;
            serde_json::to_writer(output, &result)?;
        }
        other => return Err(format!("未知监测分支：{other}").into()),
    }
    Ok(())
}

fn main() -> Result<()> {
    run(io::stdin().lock(), io::stdout().lock())
}
