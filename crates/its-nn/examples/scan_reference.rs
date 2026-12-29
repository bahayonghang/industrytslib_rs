//! 从标准输入读取单个冻结窗口；仅在测试中读取合成参考和批准表。

#[cfg(test)]
#[path = "../tests/reference/synthetic.rs"]
mod synthetic;

use its_core::RunContext;
use its_nn::{Signal, State, Weights, forward};
use serde::Deserialize;
use serde_json::{Value, json};
use std::error::Error;
use std::io;

const ID: &str = "time_series:forecasting:MambaSimple";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    id: String,
    branch: String,
    inputs: Inputs,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Inputs {
    scope: String,
    device: String,
    dtype: String,
    channels: [String; 2],
    seed: u32,
    scale: f32,
    d_inner: usize,
    dt_rank: usize,
    config: Config,
    chunk_mode: String,
    chunk_lengths: Vec<usize>,
    loss: String,
    optimizer: Optimizer,
    weights: Weights,
    initial_state: [State; 1],
    x: [Vec<Signal>; 1],
    target: [Vec<Signal>; 1],
    valid: [Vec<[bool; 2]>; 1],
    target_valid: [Vec<[bool; 2]>; 1],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    d_conv: usize,
    d_model: usize,
    d_ff: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Optimizer {
    name: String,
    lr: f32,
}

impl Inputs {
    fn validate(&self) -> Result<(), Box<dyn Error>> {
        if self.scope != "MambaBlock.ssm/selective_scan"
            || self.device != "cpu"
            || self.dtype != "float32"
            || self.channels != ["lag_1", "current"]
            || self.chunk_mode != "diagnostic_injected_carry"
            || self.loss != "mse_mean"
            || self.optimizer.name != "SGD"
        {
            return Err("只接受固定 CPU f32 选择性扫描协议".into());
        }
        // 输入已归一化、参数已冻结，不再次应用缩放或随机初始化。
        if self.seed != 401
            || !self.scale.is_finite()
            || self.scale < 1.
            || (
                self.d_inner,
                self.dt_rank,
                self.config.d_model,
                self.config.d_ff,
                self.config.d_conv,
            ) != (2, 1, 2, 3, 2)
        {
            return Err("输入来源或投影配置与冻结分支不匹配".into());
        }
        let n = self.x[0].len();
        if n == 0
            || self.target[0].len() != n
            || self.valid[0].len() != n
            || self.target_valid[0].len() != n
            || self.valid[0]
                .iter()
                .chain(&self.target_valid[0])
                .any(|mask| *mask != [true, true])
        {
            return Err("需要所有通道均有效的等长输入和监督".into());
        }
        Ok(())
    }

    fn report(&self, ctx: &RunContext, blocks: &[usize]) -> Result<Value, Box<dyn Error>> {
        let scan = forward(
            ctx,
            &self.weights,
            &self.x[0],
            self.initial_state[0],
            blocks,
        )?;
        let train = scan.mse_sgd(&self.target[0], self.optimizer.lr)?;
        let steps = scan.steps();
        let grads = train.steps();
        let input_gradient: Vec<_> = grads.iter().map(|g| g.u).collect();
        Ok(json!({
            "scan_inputs": {
                "u": self.x, "A": scan.a(), "D": self.weights.d,
                "B": [steps.iter().map(|s| s.b).collect::<Vec<_>>()],
                "C": [steps.iter().map(|s| s.c).collect::<Vec<_>>()],
                "delta": [steps.iter().map(|s| s.delta).collect::<Vec<_>>()],
            },
            "scan_gradients": {
                "u": [&input_gradient], "A": train.a, "D": train.gradients.d,
                "B": [grads.iter().map(|g| g.b).collect::<Vec<_>>()],
                "C": [grads.iter().map(|g| g.c).collect::<Vec<_>>()],
                "delta": [grads.iter().map(|g| g.delta).collect::<Vec<_>>()],
            },
            "block_initial_states": [scan.block_initial_states().collect::<Vec<_>>()],
            "states": [steps.iter().map(|s| s.state).collect::<Vec<_>>()],
            "final_state": [scan.final_state()],
            "prediction": [steps.iter().map(|s| s.prediction).collect::<Vec<_>>()],
            "state_gradients": [grads.iter().map(|g| g.state).collect::<Vec<_>>()],
            "input_gradient": [input_gradient],
            "gradients": train.gradients,
            "updated_weights": train.updated_weights,
            "loss": train.loss,
        }))
    }

    fn measure(mut self, ctx: &RunContext, length: usize) -> Result<Value, Box<dyn Error>> {
        if length == 0 {
            return Err("长度必须为正".into());
        }
        // 重复已配对的合成窗口，不在接缝处重置状态。测量期间不创建逐元素 JSON。
        for rows in [&mut self.x[0], &mut self.target[0]] {
            let window = rows.len();
            rows.try_reserve_exact(length.saturating_sub(window))?;
            rows.truncate(length);
            for i in window..length {
                rows.push(rows[i % window]);
            }
        }
        let blocks = [length];
        let scan = forward(
            ctx,
            &self.weights,
            &self.x[0],
            self.initial_state[0],
            &blocks,
        )?;
        let train = scan.mse_sgd(&self.target[0], self.optimizer.lr)?;
        let checksum: f64 = scan
            .final_state()
            .into_iter()
            .flatten()
            .chain(train.steps()[0].u)
            .chain(train.updated_weights.d)
            .chain([train.loss])
            .map(f64::from)
            .sum();
        Ok(json!({"checksum": checksum}))
    }
}

fn run(request: Request, length: Option<usize>) -> Result<Value, Box<dyn Error>> {
    if request.id != ID || request.branch != "selective_scan" {
        return Err("规范 ID 或分支不匹配".into());
    }
    let data = request.inputs;
    data.validate()?;
    let ctx = RunContext::new(usize::MAX, None);
    if let Some(n) = length {
        return data.measure(&ctx, n);
    }
    Ok(Value::Object(
        [
            ("whole".into(), data.report(&ctx, &[data.x[0].len()])?),
            (
                "chunk_diagnostic".into(),
                data.report(&ctx, &data.chunk_lengths)?,
            ),
        ]
        .into_iter()
        .collect(),
    ))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let length = match (args.next(), args.next(), args.next()) {
        (None, None, None) => None,
        (Some(flag), Some(n), None) if flag == "--length" => Some(n.parse()?),
        _ => return Err("用法：scan_reference [--length N]".into()),
    };
    let request = serde_json::from_reader(io::stdin().lock())?;
    serde_json::to_writer(io::stdout().lock(), &run(request, length)?)?;
    Ok(())
}
