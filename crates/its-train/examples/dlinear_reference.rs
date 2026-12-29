//! 按分支读取单个请求，输出本次原生训练步骤的全部数值。

#[cfg(test)]
#[path = "../tests/reference/synthetic.rs"]
mod synthetic;

use std::collections::BTreeMap;
use std::error::Error;
use std::io::{self, Read, Write};
use std::path::Path;

use candle_core::{Device, Tensor};
use its_core::RunContext;
use its_models::dlinear::{Config, DLinear, ID, Named};
use its_train::dlinear::{Sgd, TensorView};
use serde::Deserialize;
use serde_json::{Value, json};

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
    device: String,
    dtype: String,
    seed: u64,
    channels: [String; 2],
    x: [Vec<[f32; 2]>; 1],
    target: [Vec<[f32; 2]>; 1],
    valid: [Vec<[bool; 2]>; 1],
    target_valid: [Vec<[bool; 2]>; 1],
    individual: bool,
    config: Forecast,
    weights: BTreeMap<String, Parameter>,
    optimizer: Optimizer,
    loss: String,
    x_mark_enc: (),
    x_dec: (),
    x_mark_dec: (),
    mask: (),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Forecast {
    task_name: String,
    seq_len: usize,
    pred_len: usize,
    moving_avg: usize,
    enc_in: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Optimizer {
    name: String,
    lr: f32,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Parameter {
    Weight([Vec<f32>; 2]),
    Bias([f32; 2]),
}

fn named<'a>(
    values: impl Iterator<Item = (&'a str, TensorView<'a>)>,
) -> candle_core::Result<Value> {
    let mut out = serde_json::Map::new();
    for (name, tensor) in values {
        let value = match tensor.dims().len() {
            1 => json!(tensor.to_vec1()?),
            2 => json!(tensor.to_vec2()?),
            _ => candle_core::bail!("投影参数必须为向量或矩阵"),
        };
        out.insert(name.to_owned(), value);
    }
    Ok(Value::Object(out))
}

fn run(reader: impl Read, writer: impl Write, package: &Path) -> Result<(), Box<dyn Error>> {
    let Request { id, branch, inputs } = serde_json::from_reader(reader)?;
    let cfg = inputs.config;
    let projection = if inputs.individual {
        "individual"
    } else {
        "shared"
    };
    let ((), (), (), ()) = (
        inputs.x_mark_enc,
        inputs.x_dec,
        inputs.x_mark_dec,
        inputs.mask,
    );
    if id != ID
        || branch != format!("{projection}_{}", cfg.seq_len)
        || inputs.device != "cpu"
        || inputs.dtype != "float32"
        || inputs.seed != 401
        || inputs.loss != "mse_mean"
        || inputs.optimizer.name != "SGD"
        || inputs.channels != ["lag_1", "current"]
        || cfg.task_name != "short_term_forecast"
        || !matches!(cfg.seq_len, 7 | 8)
        || (cfg.pred_len, cfg.enc_in, cfg.moving_avg) != (2, 2, 3)
    {
        return Err("请求与 DLinear 冻结分支不符".into());
    }
    let sequence = |[data]: [Vec<[f32; 2]>; 1], [mask]: [Vec<[bool; 2]>; 1], len| {
        if data.len() != len || mask.len() != len || mask.iter().any(|m| *m != [true, true]) {
            candle_core::bail!("输入长度或有效掩码不符")
        }
        Tensor::from_vec(data.into_flattened(), (1, len, 2), &Device::Cpu)
    };
    let x = sequence(inputs.x, inputs.valid, cfg.seq_len)?;
    let target = sequence(inputs.target, inputs.target_valid, cfg.pred_len)?;
    let config = Config {
        seq_len: cfg.seq_len,
        pred_len: cfg.pred_len,
        moving_avg: cfg.moving_avg,
        individual: inputs.individual,
        channels: inputs.channels.into(),
    };
    let mut parameters = Named::new();
    for (name, parameter) in inputs.weights {
        let tensor = match parameter {
            Parameter::Weight([a, b]) => Tensor::stack(
                &[
                    Tensor::new(a.as_slice(), &Device::Cpu)?,
                    Tensor::new(b.as_slice(), &Device::Cpu)?,
                ],
                0,
            )?,
            Parameter::Bias(bias) => Tensor::new(&bias, &Device::Cpu)?,
        };
        parameters.insert(name, tensor);
    }
    let mut model = DLinear::from_named(config.clone(), parameters)?;
    let ctx = RunContext::new(1 << 20, None);
    let step = Sgd::new(inputs.optimizer.lr, 0.)?.step(&ctx, &mut model, &x, &target)?;
    let updated = model.forward(&x)?.prediction;
    model.save_inference(package)?;
    let restored = DLinear::load_inference(package, &config, &ctx)?;
    let reloaded = restored.forward(&x)?.prediction;
    let weights = model
        .parameters()
        .iter()
        .map(|(name, tensor)| (name.as_str(), TensorView::from(tensor)));
    let output = json!({
        "padded": step.padded().to_vec3()?,
        "residual": step.residual().to_vec3()?,
        "trend": step.trend().to_vec3()?,
        "seasonal_projection": step.seasonal_projection().to_vec3()?,
        "trend_projection": step.trend_projection().to_vec3()?,
        "prediction": step.prediction().to_vec3()?,
        "loss": step.loss(),
        "input_gradient": step.input_gradient().to_vec3()?,
        "gradients": named(step.gradients())?,
        "updated_weights": named(weights)?,
        "updated_prediction": updated.to_vec3::<f32>()?,
        "reloaded_prediction": reloaded.to_vec3::<f32>()?,
    });
    serde_json::to_writer(writer, &output)?;
    Ok(())
}

// 加载进程只收到结构和输入，不接收训练标签、初值或优化器。
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Prediction {
    config: Config,
    x: [Vec<[f32; 2]>; 1],
}

fn predict(reader: impl Read, writer: impl Write, package: &Path) -> Result<(), Box<dyn Error>> {
    let Prediction { config, x: [x] } = serde_json::from_reader(reader)?;
    if !matches!(config.seq_len, 7 | 8)
        || x.len() != config.seq_len
        || config.channels != ["lag_1", "current"]
        || (config.pred_len, config.moving_avg) != (2, 3)
    {
        return Err("独立重载的结构或输入不符".into());
    }
    let model = DLinear::load_inference(package, &config, &RunContext::new(1 << 20, None))?;
    let x = Tensor::from_vec(x.into_flattened(), (1, config.seq_len, 2), &Device::Cpu)?;
    let prediction = model.forward(&x)?.prediction.to_vec3::<f32>()?;
    // 与训练轨迹一样先构造 JSON 数值，避免同一 f32 在两条输出路径上采用不同的小数位。
    serde_json::to_writer(writer, &json!(prediction))?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let (reader, writer) = (io::stdin().lock(), io::stdout().lock());
    match (args.next(), args.next(), args.next()) {
        (None, None, None) => {
            let temporary = tempfile::tempdir()?;
            run(reader, writer, &temporary.path().join("updated"))
        }
        (Some(mode), Some(path), None) if mode == "--export" => {
            run(reader, writer, Path::new(&path))
        }
        (Some(mode), Some(path), None) if mode == "--predict" => {
            predict(reader, writer, Path::new(&path))
        }
        _ => Err("用法：dlinear_reference [--export 目录 | --predict 目录]".into()),
    }
}
