use std::num::Saturating as Count;

use candle_core::Tensor;
use its_core::Error;
use its_models::dlinear::workspace::{Shapes, bytes, resident, storage, velocity};
use its_models::dlinear::{Config, DLinear, Named};

use super::{Data, Settings, Sgd, backend, invalid};

pub(super) struct Plan {
    pub peak: usize,
    pub result: usize,
}

fn tensors(data: &Data) -> [&Tensor; 4] {
    [
        &data.train.input,
        &data.train.target,
        &data.validation.input,
        &data.validation.target,
    ]
}

pub(super) fn step(
    model: &DLinear,
    input: &Tensor,
    target: &Tensor,
    optimizer: &Sgd,
) -> Result<usize, Error> {
    let config = model.config();
    let (batch, length, channels) = input.dims3().map_err(backend)?;
    if batch == 0
        || length != config.seq_len
        || channels != config.channels.len()
        || target.dims() != [batch, config.pred_len, channels]
    {
        return Err(invalid("data", "训练输入或监督维度与模型不符"));
    }
    let shape = Shapes::new(config, batch);
    let entry = resident(model) + velocity(&optimizer.velocity);
    bytes(storage([input, target])? + entry + shape.training(optimizer.momentum != 0.).0)
}

// 恢复时包加载器已为参数预留；首次创建则计入外部传入的模型。
pub(super) fn snapshot(data: &Data, initial: Option<&DLinear>) -> Result<usize, Error> {
    let tensors = tensors(data);
    let input = storage(tensors)?;
    let copies = tensors
        .iter()
        .fold(Count(0), |total, tensor| total + Count(tensor.elem_count()));
    let weights = initial.map_or(Count(0), resident);
    bytes(input + copies + weights)
}

pub(super) fn restored_score(
    config: &Config,
    data: &Data,
    settings: Settings,
) -> Result<usize, Error> {
    let rows = data.validation.input.dims()[0].min(settings.batch_size);
    let scoring = Shapes::new(config, rows).validation();
    bytes(storage(tensors(data))? + scoring)
}

pub(super) fn epoch(
    model: &DLinear,
    data: &Data,
    settings: Settings,
    momentum: &Named,
    earlier_best: Option<&DLinear>,
) -> Result<Plan, Error> {
    let config = model.config();
    let samples = data.train.input.dims()[0];
    let batches = samples.div_ceil(settings.batch_size);
    let result = Count(samples) + Count(batches);
    let snapshot = storage(tensors(data))?;

    let batch = samples.min(settings.batch_size);
    let train = Shapes::new(config, batch);
    let entry = resident(model) + velocity(momentum);
    let best = earlier_best.map_or(Count(0), resident);
    let (step, candidate) = train.training(settings.momentum != 0.);
    // 入口参数和动量用于回滚，第一批直接借用；后续批次还保留上一批的更新。
    let previous = if batches > 1 { candidate } else { Count(0) };
    let selection = train.history + train.future;
    let training = previous + selection + step.max(Count(batch));

    let rows = data.validation.input.dims()[0].min(settings.batch_size);
    let scoring = candidate + Shapes::new(config, rows).validation();
    Ok(Plan {
        peak: bytes(snapshot + entry + best + result + training.max(scoring))?,
        result: bytes(result)?,
    })
}
