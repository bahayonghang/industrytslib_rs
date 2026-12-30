use std::num::Saturating as Count;

use candle_core::Tensor;
use its_core::{Error, RunContext};
use its_models::dlinear::workspace::{
    BatchPermits, Shapes, batch_bytes, bytes, resident, storage, velocity,
};
use its_models::dlinear::{Config, DLinear, Named};

use super::{Data, Settings, Sgd, invalid};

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

impl Sgd {
    /// 单步所需工作区及候选参数，单位为 float32 元素。旧动量与更新时的临时方向同时存在。
    pub fn working_set(&self, shape: &Shapes) -> (Count<usize>, Count<usize>) {
        let (work, candidate) = shape.training(self.momentum != 0.);
        (velocity(&self.velocity) + work, candidate)
    }
}

pub(super) fn step(
    run: &RunContext,
    model: &DLinear,
    input: &Tensor,
    target: &Tensor,
    optimizer: &Sgd,
    prepaid: Option<BatchPermits<'_>>,
) -> Result<Plan, Error> {
    let shape = Shapes::batch(model, input, Some(target)).map_err(|error| {
        if error.code == "invalid_data" {
            invalid("data", "训练输入或监督维度与模型不符")
        } else {
            error
        }
    })?;
    let (work, candidate) = optimizer.working_set(&shape);
    Ok(Plan {
        peak: batch_bytes(run, model, [input, target], work, prepaid)?,
        result: bytes(candidate)?,
    })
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
