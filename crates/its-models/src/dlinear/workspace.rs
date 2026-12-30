//! 同步计算一次预留，单步、整轮及恢复验证只在已有许可内复用临时张量。

use std::num::Saturating as Count;
use std::path::Path;

use candle_core::{CpuStorage, Storage, Tensor, TensorId};
use candle_nn::Linear;
use its_core::{Error, MemoryPermit, RunContext};
use serde_json::Value;

use super::{
    Config, DLinear, ID, KEY_CAPACITY, Named, SEASONAL, TREND, check_finite, prediction::backend,
};

// 张量元素和采样索引都是 4 字节。溢出饱和后必须拒绝，不能按截断后的容量放行。
type Words = Count<usize>;

fn exhausted() -> Error {
    Error::new(
        "resource_exhausted",
        "memory_bytes",
        ID,
        "计算张量超过可用工作区",
    )
}

pub fn bytes(words: Words) -> Result<usize, Error> {
    let bytes = (words * Count(size_of::<f32>())).0;
    if bytes > isize::MAX as usize {
        return Err(exhausted());
    }
    Ok(bytes)
}

/// 切片仍持有整块存储；输入和监督来自同一块时只计一次。
pub fn storage<const N: usize>(tensors: [&Tensor; N]) -> Result<Words, Error> {
    let mut seen = [std::ptr::null(); N];
    let mut total = Count(0);
    for (i, tensor) in tensors.into_iter().enumerate() {
        let (storage, _) = tensor.storage_and_layout();
        let Storage::Cpu(CpuStorage::F32(values)) = &*storage else {
            return Err(Error::new(
                "invalid_data",
                "data",
                ID,
                "仅接受 CPU float32 数据",
            ));
        };
        if !seen[..i].contains(&values.as_ptr()) {
            seen[i] = values.as_ptr();
            total += Count(values.capacity());
        }
    }
    Ok(total)
}

pub fn parameters(config: &Config) -> Words {
    let groups = if config.individual {
        config.channels.len()
    } else {
        1
    };
    (Count(config.seq_len) + Count(1)) * Count(config.pred_len) * Count(groups) * Count(2)
}

fn words(bytes: Words) -> Words {
    Count(bytes.0.div_ceil(size_of::<f32>()))
}

// 每个非根节点至少有 5 个键。按内部节点上界计入 11 个键值槽、12 个子指针和头部。
// 另计每个参数的形状和步幅；每个投影含一个矩阵和一个向量。
fn index(entries: usize, keys: Words) -> Words {
    if entries == 0 {
        return Count(0);
    }
    let nodes = 1 + (entries - 1) / 5;
    let node = 11 * size_of::<(String, Tensor)>() + 14 * size_of::<usize>();
    words(Count(nodes) * Count(node) + keys + Count(entries) * Count(3 * size_of::<usize>()))
}

fn shared<T>() -> Words {
    words(Count(size_of::<T>() + 2 * size_of::<usize>()))
}

fn layers(entries: usize) -> Words {
    shared::<[Vec<Linear>; 2]>() + words(Count(entries / 2) * Count(size_of::<Linear>()))
}

pub(super) fn named_index(named: &Named) -> Words {
    let keys = named
        .keys()
        .fold(Count(0), |n, key| n + Count(key.capacity()));
    index(named.len(), keys)
}

pub(super) fn model_index(model: &DLinear) -> Words {
    shared::<Named>() + named_index(&model.parameters) + layers(model.parameters.len())
}

/// 输入模型可能含有超出键长的字符串容量，不能套用新梯度的紧凑键长。
pub fn resident(model: &DLinear) -> Words {
    parameters(model.config()) + model_index(model)
}

/// 已预付的常驻模型和本批输入（含可选监督）。两份许可必须随各自的分配存活。
#[derive(Clone, Copy)]
pub struct BatchPermits<'a> {
    pub model: &'a MemoryPermit,
    pub data: &'a MemoryPermit,
}

/// 只抵扣同一上下文已持有的输入及权重，不能用多余的许可抵扣计算工作区。
pub fn batch_bytes<const N: usize>(
    run: &RunContext,
    model: &DLinear,
    tensors: [&Tensor; N],
    work: Words,
    prepaid: Option<BatchPermits<'_>>,
) -> Result<usize, Error> {
    let mut data = bytes(storage(tensors)?)?;
    let mut weights = bytes(resident(model))?;
    if let Some(paid) = prepaid {
        data = data.saturating_sub(paid.data.bytes_in(run));
        if !std::ptr::eq(paid.model, paid.data) {
            weights = weights.saturating_sub(paid.model.bytes_in(run));
        }
    }
    bytes(work)?
        .checked_add(data)
        .and_then(|n| n.checked_add(weights))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(exhausted)
}

/// 通道去重表只借用名称，按桶容量上取整、控制字节和尾组计上界。
pub(super) fn channel_bytes(config: &Config) -> Result<usize, Error> {
    let names =
        Count(config.channels.len().max(2)) * Count(4 * (size_of::<&String>() + 1)) + Count(16);
    bytes(words(names))
}

/// 从具名快照建模时，映射和投影常驻，替换单个变量所需的空间临时持有。
/// 名称总长按实参计算，错误的超长参数名也要在复制前准入。
pub fn construction(config: &Config, entries: usize, keys: usize) -> Result<(usize, usize), Error> {
    let metadata =
        shared::<Config>() + shared::<Named>() + index(entries, Count(keys)) + layers(entries);
    let matrix = Count(config.seq_len) * Count(config.pred_len);
    let scratch = matrix + words(Count(KEY_CAPACITY));
    Ok((bytes(metadata)?, bytes(scratch)?))
}

/// 已有动量独立于模型和新方向；空映射仍有共享句柄的分配。
pub fn velocity(named: &Named) -> Words {
    let values = named
        .values()
        .fold(Count(0), |n, tensor| n + Count(tensor.elem_count()));
    shared::<Named>() + named_index(named) + values
}

/// 单批张量规模，单位为 float32 元素；不含调用方持有的输入、监督或动量。
pub struct Shapes {
    pub history: Words,
    pub future: Words,
    pub parameters: Words,
    pub matrix: Words,
    named_index: Words,
    layers: Words,
    padded: Words,
    trace: Words,
    projections: Words,
    linear: Words,
    sums: Words,
}

impl Shapes {
    pub fn new(config: &Config, batch: usize) -> Self {
        let rows = Count(batch) * Count(config.channels.len());
        let history = rows * Count(config.seq_len);
        let future = rows * Count(config.pred_len);
        let extra = Count(config.moving_avg) - Count(1);
        let padded = history + rows * extra;
        let projections = future + future;
        let trace = padded + history + history + projections + future;
        // 两路连续化输入、矩阵积和逐列投影堆叠前的列。
        let columns = if config.individual && config.channels.len() > 1 {
            projections
        } else {
            Count(0)
        };
        let groups = if config.individual {
            config.channels.len()
        } else {
            1
        };
        let entries = groups.saturating_mul(4);
        // 梯度、更新和新动量分别拥有一份紧凑的具名键。列号按最长十进制下标预留。
        let suffix = if config.individual {
            2 + groups.saturating_sub(1).max(1).ilog10() as usize
        } else {
            0
        };
        let keys = Count(groups)
            * Count(
                2 * (SEASONAL.len() + TREND.len() + ".weight".len() + ".bias".len()) + 4 * suffix,
            );
        let stack = if config.individual {
            // 逐列结果和 stack 升维后的视图同时存活，但数值存储共享。
            words(Count(groups) * Count(2 * size_of::<Tensor>()))
        } else {
            Count(0)
        };
        Self {
            history,
            named_index: index(entries, keys),
            layers: layers(entries),
            future,
            padded,
            trace,
            projections,
            parameters: parameters(config),
            matrix: Count(config.seq_len) * Count(config.pred_len),
            linear: history + history + projections + columns + stack,
            sums: history * extra,
        }
    }

    /// 校验本批的时间轴、通道和可选监督，计算模型与训练共用的规模。
    pub fn batch(model: &DLinear, input: &Tensor, target: Option<&Tensor>) -> Result<Self, Error> {
        let config = model.config();
        let (batch, length, channels) = input.dims3().map_err(backend)?;
        if batch == 0
            || length != config.seq_len
            || channels != config.channels.len()
            || target.is_some_and(|y| y.dims() != [batch, config.pred_len, channels])
        {
            return Err(Error::new(
                "invalid_data",
                "data",
                ID,
                "批次、时间或通道与模型不符",
            ));
        }
        Ok(Self::new(config, batch))
    }

    fn mse(&self) -> Words {
        self.future + self.future + Count(2) // 差、平方、和、均值
    }

    /// 推理期间除模型和输入外的峰值，含预测张量。
    pub fn inference(&self) -> Words {
        // 输入和参数均不求导，滑窗只同时持有前后两次累加值。
        let moving = self.padded + self.history + self.history + Count(1);
        moving.max(self.trace + self.linear)
    }

    pub fn validation(&self) -> Words {
        self.inference().max(self.future + self.mse())
    }

    /// 训练峰值和待提交的模型、动量。入口参数与旧动量由调用方按实际容量另计。
    pub fn training(&self, momentum: bool) -> (Words, Words) {
        let named = self.parameters + self.named_index + shared::<Named>();
        let candidate = named + self.layers + if momentum { named } else { Count(0) };
        let (backward, result) = self.backward();
        // 反传结果仍在；构造新变量时额外保留一个权重矩阵和一个复用的键名缓冲。
        let update = result + candidate + self.matrix + words(Count(KEY_CAPACITY));
        (backward.max(update), candidate)
    }

    /// 分解、投影、预测、输入梯度和参数梯度的数值总量，不含具名索引。
    pub fn backward_values(&self) -> Words {
        self.trace + self.history + self.parameters
    }

    /// 反传峰值及导出结果；调用方另计参数和优化器。
    pub fn backward(&self) -> (Words, Words) {
        let result = self.backward_values() + self.named_index;
        (self.backprop() + self.named_index, result)
    }

    pub(super) fn backprop(&self) -> Words {
        // 窗口为 1 时补边就是输入变量。其余窗口的逐次加法均由求导图保留。
        let variable = if self.sums.0 == 0 {
            Count(0)
        } else {
            self.history
        };
        let graph = self.trace + variable + self.sums + Count(1) + self.linear + self.mse();
        // 反传时原图仍在。按各分支的梯度槽计上界，另计单个算子执行中的临时张量。
        let loss_grads = self.mse() + self.future + self.future;
        let projection_grads = self.projections + self.linear + self.parameters;
        let moving_grads = self.padded + self.sums + self.history + self.history + self.history;
        let gradients = loss_grads + projection_grads + moving_grads;
        let narrow = self.padded + self.padded + self.padded; // 补零、拼接、累加
        let matmul = self.history + self.matrix + self.matrix; // 两侧导数、权重累加
        let division = self.history + self.history + self.history; // 乘积、分母平方、商
        let square = self.future + self.future; // 残差乘积及缩放
        graph + gradients + narrow.max(matmul).max(division).max(square)
    }
}

/// 独占工作区。每次执行按实际模型与输入重新核对容量；借用结果未释放时不能复用。
pub struct Workspace {
    pub(super) run: RunContext,
    permit: MemoryPermit,
}

impl Workspace {
    pub fn reserve(run: &RunContext, capacity: usize) -> Result<Self, Error> {
        Ok(Self {
            run: run.clone(),
            permit: run.reserve(capacity)?,
        })
    }

    pub fn split_off(&mut self, size: usize) -> Result<MemoryPermit, Error> {
        self.permit.split_off(size)
    }

    /// 输入或掩码释放后把该份额度移回工作区，供后续计算或导出复用。
    pub fn reclaim(&mut self, permit: MemoryPermit) -> Result<(), Error> {
        self.permit.merge(permit)
    }

    /// 复核已预留工作区属于本次执行且足以容纳实际张量。
    pub fn check(&self, run: &RunContext, required: usize) -> Result<(), Error> {
        run.check()?;
        if required > self.permit.bytes_in(run) {
            return Err(exhausted());
        }
        Ok(())
    }

    pub fn validation(&mut self) -> Validation<'_> {
        Validation {
            workspace: self,
            prepaid: None,
            extra: None,
        }
    }

    /// 仅在同一执行上下文的恢复回调内，允许验证复用这两组参数已持有的许可。
    pub fn restore<T>(
        &mut self,
        directory: &Path,
        network: &Config,
        initialize: impl FnOnce(DLinear, DLinear, Named, Value, &mut Validation<'_>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let package = DLinear::load_training(directory, network, &self.run)?;
        package.restore(|model, best, velocity, state| {
            let mut validation = self.validation();
            validation.prepaid = Some([identity(&model), identity(&best)]);
            initialize(model, best, velocity, state, &mut validation)
        })
    }
}

// 模型构造时总会生成新的私有变量，只有整个模型的浅克隆复用变量身份。
fn identity(model: &DLinear) -> TensorId {
    model.parameters.first_key_value().unwrap().1.id()
}

pub struct Validation<'a> {
    workspace: &'a mut Workspace,
    prepaid: Option<[TensorId; 2]>,
    extra: Option<(usize, MemoryPermit)>,
}

impl Validation<'_> {
    /// 恢复校验通过后才知道验证批大小。只补齐冻结副本预留以外的差额。
    pub fn ensure(&mut self, required: usize) -> Result<(), Error> {
        if required > self.capacity() {
            let extra = self
                .workspace
                .run
                .reserve(required - self.workspace.permit.bytes())?;
            self.extra = Some((required, extra));
        }
        Ok(())
    }

    fn capacity(&self) -> usize {
        self.extra
            .as_ref()
            .map_or(self.workspace.permit.bytes(), |(size, _)| *size)
    }
    pub fn mse(&mut self, model: &DLinear, input: &Tensor, target: &Tensor) -> Result<f32, Error> {
        let run = &self.workspace.run;
        run.check()?;
        let shape = Shapes::batch(model, input, Some(target))?;
        let mut need = storage([input, target])? + shape.validation();
        if !self
            .prepaid
            .is_some_and(|ids| ids.contains(&identity(model)))
        {
            need += resident(model);
        }
        if bytes(need)? > self.capacity() {
            return Err(exhausted());
        }
        let prediction = model
            .evaluate(&input.detach(), false)
            .map_err(backend)?
            .prediction;
        let loss = candle_nn::loss::mse(&prediction, &target.detach()).map_err(backend)?;
        check_finite(&loss).map_err(backend)?;
        let value = loss.to_scalar().map_err(backend)?;
        run.check()?;
        Ok(value)
    }
}
