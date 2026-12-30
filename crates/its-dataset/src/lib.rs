//! 单实体、单连续工况段的监督窗口。窗口只存锚点，批次才按该锚点还原历史。
mod batch;
mod decision;
mod decode;
mod fit;
mod prefix;

pub use batch::{Batch, Batches, Cell};
pub use decision::{Boundary, Decision, DecisionPlan, InvalidReason};
pub use fit::{Fitted, SavedDataset, Stats};
use its_core::{Error, MemoryPermit, RunContext};
use its_data::{Observation, Reading, Snapshot};
use its_preprocess::Transform;
use prefix::Prefixes;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Column {
    pub source: String,
    pub signal: String,
}

impl Column {
    pub fn new(source: &str, signal: &str) -> Self {
        Self {
            source: source.into(),
            signal: signal.into(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Feature {
    pub column: Column,
    pub transforms: Vec<Transform>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub step_ms: i64,
    pub history: usize,
    pub horizon: usize,
    /// 训练与验证的右开边界，分区标签只采用边界前可见的版本。
    pub train_end: i64,
    pub validation_end: i64,
    /// 严格模式要求历史及其预热依赖都不越过分区起点。
    pub strict: bool,
    /// 变换前按训练锚点可见前缀标准化；验证、测试使用冻结的整折参数。
    pub standardize: bool,
    pub features: Vec<Feature>,
    pub targets: Vec<Column>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Partition {
    Train,
    Validation,
    Test,
}

#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub anchor: i64,
    pub partition: Partition,
}

#[derive(Debug, Default)]
pub struct Excluded {
    pub crossing: usize,
    pub isolation: usize,
    pub no_labels: usize,
}

fn invalid(field: &'static str, reason: &'static str) -> Error {
    Error::new("invalid_dataset", field, "dataset", reason)
}

fn empty_partition() -> Error {
    Error::new(
        "empty_partition",
        "labels",
        "dataset",
        "切分后存在无有效监督的分区",
    )
}

fn allocated<T>(capacity: usize) -> Result<Vec<T>, Error> {
    let mut items = Vec::new();
    items.try_reserve_exact(capacity).map_err(|_| {
        Error::new(
            "resource_exhausted",
            "memory_bytes",
            "dataset",
            "数据集内存不足",
        )
    })?;
    Ok(items)
}

impl Plan {
    fn reserve_minimum_index(&self, ctx: &RunContext) -> Result<MemoryPermit, Error> {
        let span = self
            .validation_end
            .checked_sub(self.train_end)
            .ok_or_else(|| invalid("plan", "分区时间跨度溢出"))?;
        if self.step_ms <= 0
            || self.history == 0
            || self.horizon == 0
            || self.features.is_empty()
            || self.targets.is_empty()
            || span <= 0
            || span % self.step_ms != 0
        {
            return Err(invalid("plan", "时间边界、窗口或列定义无效"));
        }
        // 验证区两端在计划中已知。严格隔离时，历史和有限预热也不能跨左边界。
        let validation = (span / self.step_ms) as usize;
        let mut warmup = 0;
        for feature in &self.features {
            let (required, _, _) = feature.requirements(validation)?;
            warmup = warmup.max(required);
        }
        // 训练必须从段内取得历史。其起点即段起点，有限预热和索引阶段一样可截断。
        // 验证和测试在严格模式下还要各自留出完整的历史及隔离带。
        let train = self.history as u128 + self.horizon as u128;
        let held_out = if self.strict {
            train + warmup as u128
        } else {
            self.horizon as u128
        };
        let step = self.step_ms as u128;
        let validation = validation as u128;
        // 只比较格数，不将不可信的窗口长度乘以毫秒步长。时间端点及整段跨度都须可表示。
        if held_out > validation
            || train > self.train_end.abs_diff(i64::MIN) as u128 / step
            || held_out > self.validation_end.abs_diff(i64::MAX) as u128 / step
            || train + validation + held_out > i64::MAX as u128 / step
        {
            return Err(empty_partition());
        }
        // 即便两侧只各取一个窗口，索引也要为整个验证区和最短测试区保留候选位置。
        ctx.reserve(self.index_bytes(validation + held_out + 1)?)
    }

    fn index_bytes(&self, capacity: u128) -> Result<usize, Error> {
        if capacity > (isize::MAX as usize / size_of::<Window>()) as u128 {
            return Err(invalid("samples", "窗口索引过大"));
        }
        Ok((capacity as usize * size_of::<Window>())
            .saturating_add(self.features.len().saturating_mul(size_of::<Input>()))
            .saturating_add(self.targets.len().saturating_mul(size_of::<Binding>())))
    }

    // 只在确认训练分区非空后使用。训练历史的成员资格不依赖未来标签。
    fn last_train_anchor(&self) -> i64 {
        self.train_end - self.horizon as i64 * self.step_ms - self.step_ms
    }

    fn heap_bytes(&self) -> usize {
        let column_bytes = |c: &Column| c.source.capacity() + c.signal.capacity();
        let mut bytes = self.features.capacity() * size_of::<Feature>()
            + self.targets.capacity() * size_of::<Column>();
        for feature in &self.features {
            bytes += column_bytes(&feature.column)
                + feature.transforms.capacity() * size_of::<Transform>();
            for transform in &feature.transforms {
                if let Transform::Weighted { weights } = transform {
                    bytes += weights.capacity() * size_of::<f64>();
                }
            }
        }
        bytes + self.targets.iter().map(column_bytes).sum::<usize>()
    }
}

#[derive(Clone, Copy)]
struct Binding<'a> {
    source: &'a Snapshot,
    column: usize,
}

impl<'a> Binding<'a> {
    fn resolve(sources: &[&'a Snapshot], column: &Column) -> Result<Self, Error> {
        let source = sources
            .iter()
            .find(|s| s.source() == column.source)
            .ok_or_else(|| invalid("source", "来源未绑定"))?;
        let column = source
            .signals()
            .iter()
            .position(|s| s.name == column.signal)
            .ok_or_else(|| invalid("signal", "测点不在读取投影内"))?;
        Ok(Self { source, column })
    }

    fn read(&self, grid: i64, cutoff: i64) -> Option<(&'a Observation, Reading)> {
        let row = self.source.visible(grid, cutoff)?;
        Some((row, row.reading(self.column)))
    }
}

#[derive(Clone, Copy)]
struct TrainingHistory {
    start: i64,
    last: i64,
    back: i64,
}

impl TrainingHistory {
    // 从首个完整历史到最后可预测锚点，训练网格连续。即使该锚点没有监督，
    // 它仍决定这一个历史格最晚能接纳哪版观测。
    fn cutoff(self, grid: i64) -> i64 {
        grid.saturating_add(self.back).min(self.last)
    }
}

struct Input<'a> {
    binding: Binding<'a>,
    warmup: usize,
    required: usize,
    state_bytes: usize,
}

impl Feature {
    // 预检只需验证区的有限预热上界，建索引时则按整个数据段计算运行空间。
    fn requirements(&self, rows: usize) -> Result<(usize, bool, usize), Error> {
        let mut required = 0usize;
        let mut from_start = false;
        let mut state_bytes = 0usize;
        for transform in &self.transforms {
            if matches!(transform, Transform::ForwardFill { limit: None }) {
                return Err(invalid("limit", "前向填补须声明最大间隔"));
            }
            let (lag, bytes) = transform.requirements(rows)?;
            // 有限预热须留足隔离带；递归状态从当前分区首行开始，不要求段外历史。
            if matches!(transform, Transform::Exponential { .. }) {
                from_start |= lag != 0;
            } else {
                required = required.saturating_add(lag).min(rows);
            }
            state_bytes = state_bytes.saturating_add(bytes);
        }
        Ok((required, from_start, state_bytes))
    }
}

impl<'a> Input<'a> {
    fn new(sources: &[&'a Snapshot], feature: &Feature, rows: usize) -> Result<Self, Error> {
        let binding = Binding::resolve(sources, &feature.column)?;
        let (required, from_start, state_bytes) = feature.requirements(rows)?;
        Ok(Self {
            binding,
            warmup: if from_start { rows } else { required },
            required,
            state_bytes,
        })
    }

    fn training_history(&self, plan: &Plan) -> TrainingHistory {
        TrainingHistory {
            start: self.binding.source.samples().start,
            last: plan.last_train_anchor(),
            back: self.lookback(plan),
        }
    }

    fn lookback(&self, plan: &Plan) -> i64 {
        let span = self.binding.source.samples();
        let rows = ((span.end - span.start) / plan.step_ms) as usize;
        (plan.history - 1).saturating_add(self.warmup).min(rows) as i64 * plan.step_ms
    }
}

pub struct Dataset<'a> {
    plan: Plan,
    sources: &'a [&'a Snapshot],
    inputs: Vec<Input<'a>>,
    targets: Vec<Binding<'a>>,
    windows: Vec<Window>,
    excluded: Excluded,
    fit: Fitted,
    prefixes: Prefixes,
    context: RunContext,
    _config: MemoryPermit,
    _permit: MemoryPermit,
}

/// 在打开一次性数据源前核准配置。来源指纹与实际时间范围留到绑定快照时核对。
pub struct PreparedDataset {
    plan: Plan,
    restored: Option<(Fitted, [u8; 32])>,
    config: MemoryPermit,
    index: MemoryPermit,
    context: RunContext,
}

impl PreparedDataset {
    pub fn config(&self) -> &Plan {
        &self.plan
    }

    /// 配置来自已计费的快照时，按实际容量补齐配置与拟合统计量。
    pub fn prepare(
        plan: Plan,
        permit: Option<MemoryPermit>,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        let index = plan.reserve_minimum_index(ctx)?;
        let bytes = plan
            .heap_bytes()
            .saturating_add((plan.features.len() + plan.targets.len()) * size_of::<Stats>());
        let config = match permit {
            Some(permit) => ctx.resize(permit, bytes)?,
            None => ctx.reserve(bytes)?,
        };
        Ok(Self {
            plan,
            restored: None,
            config,
            index,
            context: ctx.clone(),
        })
    }
}

impl<'a> Dataset<'a> {
    pub fn plan(sources: &'a [&'a Snapshot], plan: Plan, ctx: &RunContext) -> Result<Self, Error> {
        PreparedDataset::prepare(plan, None, ctx)?.bind(sources)
    }

    fn index(
        sources: &'a [&'a Snapshot],
        plan: Plan,
        ctx: &RunContext,
        config: MemoryPermit,
        index: MemoryPermit,
    ) -> Result<Self, Error> {
        ctx.check()?;
        let first = sources
            .first()
            .ok_or_else(|| invalid("source", "缺少数据源"))?;
        let range = first.samples();
        let step = plan.step_ms;
        let span = range
            .end
            .checked_sub(range.start)
            .ok_or_else(|| invalid("samples", "时间跨度溢出"))?;
        if span % step != 0
            || range.start >= plan.train_end
            || plan.validation_end >= range.end
            || (plan.train_end - range.start) % step != 0
        {
            return Err(invalid("plan", "时间边界、窗口或列定义无效"));
        }
        let rows = (span / step) as usize;
        let capacity = rows
            .checked_sub(plan.history)
            .and_then(|n| n.checked_sub(plan.horizon))
            .ok_or_else(|| invalid("history", "网格不足一个窗口"))?
            + 1;
        // 计划已持有最短可行段的许可。快照给出实际跨度后只补差额。
        let permit = ctx.resize(index, plan.index_bytes(capacity as u128)?)?;
        for (i, source) in sources.iter().enumerate() {
            if source.entity() != first.entity()
                || source.segment() != first.segment()
                || source.samples() != range
                || sources[..i]
                    .iter()
                    .any(|other| source.source() == other.source())
            {
                return Err(invalid("source", "来源重复或实体、段、时间范围不一致"));
            }
            if source
                .rows()
                .iter()
                .any(|r| (r.sample_at - range.start) % step != 0)
            {
                return Err(invalid("step_ms", "采样时刻不在指定网格上"));
            }
        }
        let mut inputs = allocated(plan.features.len())?;
        for feature in &plan.features {
            inputs.push(Input::new(sources, feature, rows)?);
        }
        let mut targets = allocated(plan.targets.len())?;
        for column in &plan.targets {
            targets.push(Binding::resolve(sources, column)?);
        }
        let mut windows = allocated(capacity)?;
        let mut excluded = Excluded::default();
        let mut populated = [false; 3];
        let warmup = inputs.iter().map(|i| i.required).max().unwrap();
        for i in plan.history..=rows - plan.horizon {
            ctx.check()?;
            let start = range.start + i as i64 * step;
            let end = start + plan.horizon as i64 * step;
            let (partition, left, right) = if start < plan.train_end {
                (Partition::Train, range.start, plan.train_end)
            } else if start < plan.validation_end {
                (Partition::Validation, plan.train_end, plan.validation_end)
            } else {
                (Partition::Test, plan.validation_end, range.end)
            };
            if end > right {
                excluded.crossing += 1;
                continue;
            }
            if plan.strict
                && (i - plan.history).saturating_sub(warmup)
                    < ((left - range.start) / step) as usize
            {
                excluded.isolation += 1;
                continue;
            }
            let supervised = (0..plan.horizon).any(|j| {
                targets.iter().any(|c| {
                    matches!(
                        c.read(start + j as i64 * step, right - 1),
                        Some((_, Reading::Valid(_)))
                    )
                })
            });
            if !supervised {
                excluded.no_labels += 1;
                continue;
            }
            windows.push(Window {
                anchor: start - step,
                partition,
            });
            populated[partition as usize] = true;
        }
        if populated.contains(&false) {
            return Err(empty_partition());
        }
        let prefixes = Prefixes::build(&plan, &inputs, &windows, ctx)?;
        ctx.check()?;
        Ok(Self {
            plan,
            sources,
            inputs,
            targets,
            windows,
            excluded,
            fit: Fitted::default(),
            prefixes,
            context: ctx.clone(),
            _config: config,
            _permit: permit,
        })
    }

    pub fn windows(&self) -> &[Window] {
        &self.windows
    }
    pub fn excluded(&self) -> &Excluded {
        &self.excluded
    }
    pub fn fit(&self) -> &Fitted {
        &self.fit
    }
    pub fn config(&self) -> &Plan {
        &self.plan
    }
}
