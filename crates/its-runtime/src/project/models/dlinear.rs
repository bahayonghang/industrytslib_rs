use std::num::Saturating as Count;
use std::path::Path;

use candle_core::{Device, Tensor};
use its_core::{Error, Object, RunContext};
use its_models::dlinear::workspace::{BatchPermits, Shapes, Workspace, bytes};
use its_models::dlinear::{Config, DLinear, FlatPrediction, ID};
use its_train::dlinear::Sgd;
use serde::{Deserialize, Serialize};

use super::{Array, Output, decode};
use crate::project::number;
use weights::Weights;

mod trace;
mod weights;

type Batch<T> = Vec<Vec<Vec<T>>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Inference {
    config: Object<Config>,
    #[serde(deserialize_with = "number::checked::<_, Batch<f32>>")]
    x: Batch<f32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Training {
    device: String,
    dtype: String,
    // 显式初值和无动量 SGD 不再抽样，种子仍是必需的输入身份字段。
    #[serde(rename = "seed")]
    _seed: u64,
    channels: Vec<String>,
    individual: bool,
    config: Object<Forecast>,
    weights: Weights,
    optimizer: Object<Optimizer>,
    loss: String,
    #[serde(deserialize_with = "number::checked::<_, Batch<f32>>")]
    x: Batch<f32>,
    valid: Batch<bool>,
    #[serde(deserialize_with = "number::checked::<_, Batch<f32>>")]
    target: Batch<f32>,
    target_valid: Batch<bool>,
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
    #[serde(deserialize_with = "number::checked::<_, f32>")]
    lr: f32,
}

// SDK 的导入阶段把结构和权重合并报告；项目可在访问权重前定位到原始配置。
fn prepare(
    cfg: Config,
    channels_field: &str,
    ctx: &RunContext,
) -> Result<its_models::dlinear::ImportPlan, Error> {
    if !cfg.valid_window() {
        let (field, reason) = if cfg.seq_len == 0 {
            ("config.seq_len", "历史长度须为正")
        } else if cfg.pred_len == 0 {
            ("config.pred_len", "预测长度须为正")
        } else {
            ("config.moving_avg", "滑动窗口须为正奇数")
        };
        return Err(Error::new("invalid_model", field, ID, reason));
    }
    cfg.prepare(ctx).map_err(|mut e| {
        if e.code == "invalid_model" {
            e.field = channels_field.into();
            e.reason = "通道名不能为空或重复".into();
        }
        e
    })
}

fn shape_error(field: &str) -> Error {
    Error::new("invalid_shape", field, ID, "批次、时间步和通道必须逐轴匹配")
}

fn validate<T>(
    data: &Batch<T>,
    [batch, steps, channels]: [usize; 3],
    field: &str,
    valid: impl Fn(&T) -> bool,
    ctx: &RunContext,
) -> Result<(), Error> {
    if batch == 0 || steps == 0 || channels == 0 || data.len() != batch {
        return Err(shape_error(field));
    }
    for sample in data {
        if sample.len() != steps {
            return Err(shape_error(field));
        }
        for row in sample {
            if row.len() != channels {
                return Err(shape_error(field));
            }
            for block in row.chunks(4096) {
                ctx.check()?;
                if !block.iter().all(&valid) {
                    return Err(Error::new(
                        "invalid_data",
                        field,
                        ID,
                        "不接受缺失观测、缺失监督或非有限数",
                    ));
                }
            }
        }
    }
    Ok(())
}

// 推理包只提供连续的原单位 f64 接口。先按训练精度解码，再逐值无损提升。
fn predict(
    package: &Path,
    cfg: &Config,
    x: &Batch<f32>,
    ctx: &RunContext,
    out: &mut Output,
) -> Result<FlatPrediction, Error> {
    let pin = out.package(package)?;
    let restored = DLinear::load_pinned(package, cfg, pin, ctx)?;
    let count = Shapes::new(cfg, x.len()).history;
    let _input = ctx.reserve(bytes(count + count)?)?;
    let mut values = Vec::with_capacity(count.0);
    for row in x.iter().flatten() {
        for block in row.chunks(4096) {
            ctx.check()?;
            values.extend(block.iter().copied().map(f64::from));
        }
    }
    restored.predict_flat(&values, ctx)
}

pub(super) fn load(
    input: &[u8],
    package: &Path,
    ctx: &RunContext,
    out: &mut Output,
) -> Result<(), Error> {
    #[derive(Serialize)]
    struct ResultData<'a> {
        prediction: Array<'a, f64>,
    }
    let Inference {
        config: Object(cfg),
        x,
    } = decode(input)?;
    let plan = prepare(cfg, "config.channels", ctx)?;
    let cfg = plan.config();
    let channels = cfg.channels.len();
    validate(
        &x,
        [x.len(), cfg.seq_len, channels],
        "x",
        |v| v.is_finite(),
        ctx,
    )?;
    let prediction = predict(package, cfg, &x, ctx, out)?;
    out.write(&ResultData {
        prediction: Array(prediction.values(), &[x.len(), cfg.pred_len, channels]),
    })
}

fn tensor(data: &Batch<f32>, dims: [usize; 3], ctx: &RunContext) -> Result<Tensor, Error> {
    let [batch, steps, channels] = dims;
    let mut values = Vec::with_capacity(batch * steps * channels);
    for row in data.iter().flatten() {
        ctx.check()?;
        values.extend_from_slice(row);
    }
    Tensor::from_vec(values, (batch, steps, channels), &Device::Cpu)
        .map_err(|_| Error::new("tensor_error", "dlinear", ID, "CPU 张量转换失败"))
}

pub(super) fn train(
    input: &[u8],
    package: &Path,
    ctx: &RunContext,
    out: &mut Output,
) -> Result<(), Error> {
    let data: Training = decode(input)?;
    let cfg = data.config.0;
    let optimizer = data.optimizer.0;
    let ((), (), (), ()) = (data.x_mark_enc, data.x_dec, data.x_mark_dec, data.mask);
    for (field, actual, expected) in [
        ("device", &data.device, "cpu"),
        ("dtype", &data.dtype, "float32"),
        ("config.task_name", &cfg.task_name, "short_term_forecast"),
    ] {
        if actual != expected {
            return Err(Error::new(
                "invalid_config",
                field,
                ID,
                format!("DLinear 要求该字段为 {expected}"),
            ));
        }
    }
    if data.loss != "mse_mean" {
        return Err(Error::new(
            "invalid_training",
            "loss",
            ID,
            "仅支持 mse_mean",
        ));
    }
    if optimizer.name != "SGD" {
        return Err(Error::new(
            "invalid_training",
            "optimizer.name",
            ID,
            "仅支持无动量 SGD",
        ));
    }
    if cfg.enc_in != data.channels.len() {
        return Err(Error::new(
            "invalid_shape",
            "config.enc_in",
            ID,
            "输入宽度须与 channels 的列数一致",
        ));
    }
    let mut optimizer = Sgd::new(optimizer.lr, 0.).map_err(|mut e| {
        e.field = "optimizer.lr".into();
        e
    })?;
    let config = Config {
        seq_len: cfg.seq_len,
        pred_len: cfg.pred_len,
        moving_avg: cfg.moving_avg,
        individual: data.individual,
        channels: data.channels,
    };
    let plan = prepare(config, "channels", ctx)?;
    let batch = data.x.len();
    let history = [batch, cfg.seq_len, cfg.enc_in];
    let future = [batch, cfg.pred_len, cfg.enc_in];
    validate(&data.x, history, "x", |v| v.is_finite(), ctx)?;
    validate(&data.target, future, "target", |v| v.is_finite(), ctx)?;
    validate(&data.valid, history, "valid", |v| *v, ctx)?;
    validate(&data.target_valid, future, "target_valid", |v| *v, ctx)?;
    drop((data.valid, data.target_valid));
    let (mut model, resident) = data.weights.import(plan, ctx)?;
    let shape = Shapes::new(model.config(), batch);
    let (step, updated) = {
        // 原参数、张量和计算工作区各计一次。更新完成后由等形的常驻许可接管新模型。
        let axes = size_of::<[usize; 3]>();
        let mut storage =
            ctx.reserve(bytes(shape.history + shape.future)?.saturating_add(2 * axes))?;
        let x = tensor(&data.x, history, ctx)?;
        let step = {
            let mut work = Workspace::reserve(ctx, bytes(optimizer.working_set(&shape).0)?)?;
            let target = tensor(&data.target, future, ctx)?;
            let paid = BatchPermits {
                model: &resident,
                data: &storage,
            };
            let (step, _candidate) =
                optimizer.step_reserved(ctx, &mut model, &x, &target, Some((paid, &mut work)))?;
            step
        };
        drop(data.target);
        drop(storage.split_off(bytes(shape.future)? + axes)?);
        let mut work = Workspace::reserve(ctx, bytes(shape.inference())?)?;
        let paid = BatchPermits {
            model: &resident,
            data: &storage,
        };
        let updated = model.forward_reserved(&x, ctx, Some((paid, &mut work)))?;
        (step, updated)
    };
    model.save_inference_with_context(package, ctx)?;
    let reloaded = predict(package, model.config(), &data.x, ctx, out)?;
    drop(data.x);
    // 逐张量导出时只需要一份连续化副本，补边、投影矩阵和未来窗口三者取最大。
    let padded = Count(step.padded().dims().iter().product());
    let _export = ctx.reserve(bytes(padded.max(shape.matrix).max(shape.future))?)?;
    out.write(&trace::Trace {
        step: &step,
        model: &model,
        updated: updated.values(),
        reloaded: Array(reloaded.values(), &future),
    })
}
