use std::num::Saturating as Count;

use candle_core::Tensor;
use its_core::Error;
use its_models::dlinear::workspace::{Shapes, bytes, parameters, storage};
use its_models::dlinear::{Config, DLinear};

use super::{Data, Settings, Sgd, backend, invalid};

pub(super) struct Plan {
    pub peak: usize,
    pub result: usize,
}

type Words = Count<usize>;

fn tensors(data: &Data) -> [&Tensor; 4] {
    [
        &data.train.input,
        &data.train.target,
        &data.validation.input,
        &data.validation.target,
    ]
}

fn training(shape: &Shapes, has_velocity: bool, momentum: bool) -> Words {
    let weights = shape.parameters;
    let velocity = if has_velocity { weights } else { Count(0) };
    let direction = if momentum { weights } else { Count(0) };
    let (backward, result) = shape.backward();
    // 梯度归反传结果所有。新动量必须使用独立存储，不能在归还许可后持有结果的别名。
    let update = result + weights + direction + shape.matrix;
    weights + velocity + backward.max(update)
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
    bytes(
        storage([input, target])?
            + training(
                &shape,
                !optimizer.velocity.is_empty(),
                optimizer.momentum != 0.,
            ),
    )
}

// 恢复时包加载器已为参数预留；首次创建则计入外部传入的模型。
pub(super) fn snapshot(data: &Data, initial: Option<&Config>) -> Result<usize, Error> {
    let tensors = tensors(data);
    let input = storage(tensors)?;
    let copies = tensors
        .iter()
        .fold(Count(0), |total, tensor| total + Count(tensor.elem_count()));
    let weights = initial.map_or(Count(0), parameters);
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
    config: &Config,
    data: &Data,
    settings: Settings,
    has_velocity: bool,
    earlier_best: bool,
) -> Result<Plan, Error> {
    let samples = data.train.input.dims()[0];
    let batches = samples.div_ceil(settings.batch_size);
    let result = Count(samples) + Count(batches);
    let snapshot = storage(tensors(data))?;

    let batch = samples.min(settings.batch_size);
    let train = Shapes::new(config, batch);
    let weights = train.parameters;
    let entry = weights + if has_velocity { weights } else { Count(0) };
    let best = if earlier_best { weights } else { Count(0) };
    let momentum = settings.momentum != 0.;
    let step = training(&train, has_velocity || (momentum && batches > 1), momentum);
    // 第一批共享入口状态；从第二批起，入口状态和待提交状态同时存活。
    let rollback = if batches > 1 { entry } else { Count(0) };
    let selection = train.history + train.future;
    let candidate = weights + if momentum { weights } else { Count(0) };
    let training = rollback + selection + step.max(candidate + Count(batch));

    let rows = data.validation.input.dims()[0].min(settings.batch_size);
    let scoring = entry + candidate + Shapes::new(config, rows).validation();
    Ok(Plan {
        peak: bytes(snapshot + best + result + training.max(scoring))?,
        result: bytes(result)?,
    })
}
