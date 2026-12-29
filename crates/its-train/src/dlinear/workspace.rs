use std::num::Saturating as Count;

use candle_core::{CpuStorage, Storage, Tensor};
use its_core::Error;
use its_models::dlinear::{Config, DLinear, ID};

use super::{Data, Settings, Sgd, backend, invalid};

pub(super) struct Plan {
    pub peak: usize,
    pub result: usize,
}

// 张量元素和采样索引都是 4 字节。溢出饱和后必须拒绝，不能按截断后的容量放行。
type Words = Count<usize>;

fn plan(peak: Words, result: Words) -> Result<Plan, Error> {
    let bytes = Count(size_of::<f32>());
    if (peak * bytes).0 > isize::MAX as usize {
        return Err(Error::new(
            "resource_exhausted",
            "memory_bytes",
            ID,
            "训练张量超过主机可寻址空间",
        ));
    }
    Ok(Plan {
        peak: (peak * bytes).0,
        result: (result * bytes).0,
    })
}

// 切片仍持有整块存储；输入和监督来自同一块时只计一次。
fn storage<const N: usize>(tensors: [&Tensor; N]) -> Result<Words, Error> {
    let mut seen = [std::ptr::null(); N];
    let mut total = Count(0);
    for (i, tensor) in tensors.into_iter().enumerate() {
        let (storage, _) = tensor.storage_and_layout();
        let Storage::Cpu(CpuStorage::F32(values)) = &*storage else {
            return Err(invalid("data", "仅接受 CPU float32 数据"));
        };
        if !seen[..i].contains(&values.as_ptr()) {
            seen[i] = values.as_ptr();
            total += Count(values.capacity());
        }
    }
    Ok(total)
}

fn tensors(data: &Data) -> [&Tensor; 4] {
    [
        &data.train.input,
        &data.train.target,
        &data.validation.input,
        &data.validation.target,
    ]
}

fn parameters(config: &Config) -> (Words, Words) {
    let matrix = Count(config.seq_len) * Count(config.pred_len);
    let groups = if config.individual {
        Count(config.channels.len())
    } else {
        Count(1)
    };
    let branch = (matrix + Count(config.pred_len)) * groups;
    (matrix, branch + branch)
}

struct Shapes {
    history: Words,
    future: Words,
    padded: Words,
    trace: Words,
    projections: Words,
    parameters: Words,
    matrix: Words,
}

impl Shapes {
    fn new(config: &Config, batch: usize) -> Self {
        let channels = Count(config.channels.len());
        let rows = Count(batch) * channels;
        let history = rows * Count(config.seq_len);
        let future = rows * Count(config.pred_len);
        let padded = history + rows * Count(config.moving_avg - 1);
        let projections = future + future;
        let trace = padded + history + history + projections + future;
        let (matrix, parameters) = parameters(config);
        Self {
            history,
            future,
            padded,
            trace,
            projections,
            parameters,
            matrix,
        }
    }

    // 两路连续化输入、矩阵积和逐列投影堆叠前的列。
    fn linear(&self, config: &Config) -> Words {
        let columns = if config.individual && config.channels.len() > 1 {
            self.projections
        } else {
            Count(0)
        };
        self.history + self.history + self.projections + columns
    }

    fn mse(&self) -> Words {
        self.future + self.future + Count(2) // 差、平方、和、均值
    }

    fn validation(&self, config: &Config) -> Words {
        // 验证输入不求导，滑窗只同时持有前后两次累加值。评分前解除预测的图引用。
        let moving = self.padded + self.history + self.history + Count(1);
        let forward = self.trace + self.linear(config);
        moving.max(forward).max(self.future + self.mse())
    }

    fn training(&self, config: &Config, has_velocity: bool) -> (Words, Words) {
        let weights = self.parameters;
        let velocity = if has_velocity { weights } else { Count(0) };
        let result = self.trace + self.history + weights;
        // 窗口为 1 时补边就是输入变量。其余窗口的逐次加法均由求导图保留。
        let variable = if config.moving_avg == 1 {
            Count(0)
        } else {
            self.history
        };
        let sums = self.history * Count(config.moving_avg - 1);
        let graph = self.trace + variable + sums + Count(1) + self.linear(config) + self.mse();

        // 反传时原图仍在。按各分支的梯度槽计上界，另计单个算子执行中的临时张量。
        let loss_grads = self.mse() + self.future + self.future; // 预测与监督
        let projection_grads = self.projections + self.linear(config) + weights;
        let moving_grads = self.padded + sums + self.history + self.history + self.history;
        let gradients = loss_grads + projection_grads + moving_grads;
        let narrow = self.padded + self.padded + self.padded; // 补零、拼接、累加
        let matmul = self.history + self.matrix + self.matrix; // 两侧导数、权重累加
        let division = self.history + self.history + self.history; // 乘积、分母平方、商
        let square = self.future + self.future; // 残差乘积及缩放
        let backward = graph + gradients + narrow.max(matmul).max(division).max(square);

        // 更新前已释放求导图。首步动量共享梯度，后续步保留旧动量并生成新方向。
        let update = result + weights + velocity + self.matrix;
        (weights + velocity + backward.max(update), result)
    }
}

pub(super) fn step(
    model: &DLinear,
    input: &Tensor,
    target: &Tensor,
    optimizer: &Sgd,
) -> Result<Plan, Error> {
    let config = model.config();
    let (batch, length, channels) = input.dims3().map_err(backend)?;
    if batch == 0
        || length != config.seq_len
        || channels != config.channels.len()
        || target.dims() != [batch, config.pred_len, channels]
    {
        return Err(invalid("data", "训练输入或监督维度与模型不符"));
    }
    let shapes = Shapes::new(config, batch);
    let (mut peak, result) = shapes.training(config, !optimizer.velocity.is_empty());
    if optimizer.momentum != 0. && optimizer.velocity.is_empty() {
        // 首步导出时旧权重、更新权重及独立的动量同时存在。
        let weights = shapes.parameters;
        peak = peak.max(result + weights + weights + weights);
    }
    plan(storage([input, target])? + peak, result)
}

// 批量在核对冻结配置前不可信。先为两个权重分区、动量和数据连续化预留，
// 配置通过后再核算验证批次，与已有许可重叠的空间只计一次。
pub(super) fn restore(config: &Config, data: &Data) -> Result<usize, Error> {
    let tensors = tensors(data);
    let input = storage(tensors)?;
    let copies = tensors
        .iter()
        .filter(|tensor| !tensor.is_contiguous())
        .fold(Count(0), |total, tensor| total + Count(tensor.elem_count()));
    let (_, weights) = parameters(config);
    // 恢复配置尚未核对，必须为包中可能存在的完整动量分区留空间。
    let velocity = weights;
    let peak = input + weights + weights + velocity + copies;
    Ok(plan(peak, Count(0))?.peak)
}

pub(super) fn restored_score(
    config: &Config,
    data: &Data,
    settings: Settings,
    earlier_best: bool,
) -> Result<usize, Error> {
    let rows = data.validation.input.dims()[0].min(settings.batch_size);
    let shapes = Shapes::new(config, rows);
    let mut resident = storage(tensors(data))? + shapes.parameters;
    if earlier_best {
        resident += shapes.parameters;
    }
    if settings.momentum != 0. {
        resident += shapes.parameters;
    }
    Ok(plan(resident + shapes.validation(config), Count(0))?.peak)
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
    let (step, _) = train.training(config, has_velocity || (momentum && batches > 1));
    // 第一批共享入口状态；从第二批起，入口状态和待提交状态同时存活。
    let rollback = if batches > 1 { entry } else { Count(0) };
    let selection = train.history + train.future;
    let candidate = weights + if momentum { weights } else { Count(0) };
    let training = rollback + selection + step.max(candidate + Count(batch));

    let rows = data.validation.input.dims()[0].min(settings.batch_size);
    let scoring = entry + candidate + Shapes::new(config, rows).validation(config);
    plan(snapshot + best + result + training.max(scoring), result)
}
