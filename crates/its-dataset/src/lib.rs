//! 单实体、单连续工况段的监督窗口。窗口只存锚点，批次才按该锚点还原历史。
mod batch;
mod fit;

pub use batch::{Batch, Batches, Cell};
pub use fit::{Fitted, Stats};
use its_core::{Error, MemoryPermit, RunContext};
use its_data::{Observation, Reading, Snapshot};
use its_preprocess::{ColumnState, Transform};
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
    /// 先对观测做训练区标准化，再依次执行因果变换。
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

struct Input<'a> {
    binding: Binding<'a>,
    warmup: usize,
    state_bytes: usize,
}

impl<'a> Input<'a> {
    fn new(sources: &[&'a Snapshot], feature: &Feature, rows: usize) -> Result<Self, Error> {
        let binding = Binding::resolve(sources, &feature.column)?;
        let mut warmup = 0usize;
        let mut state_bytes = 0usize;
        for transform in &feature.transforms {
            // 预热依赖逐层相加，指数平滑必须从段首重放。
            let (lag, history) = match transform {
                Transform::ForwardFill { limit: Some(n) } => (*n, 0),
                Transform::ForwardFill { limit: None } => {
                    return Err(invalid("limit", "前向填补须声明最大间隔"));
                }
                Transform::Difference {
                    order,
                    seasonal_periods,
                } => {
                    let period = seasonal_periods.filter(|&p| p > 1).unwrap_or(0);
                    (
                        order.saturating_add(period),
                        order.saturating_mul(2).saturating_add(period),
                    )
                }
                Transform::Simple { window } => (window.saturating_sub(1), *window),
                Transform::Weighted { weights } => (
                    weights.len().saturating_sub(1),
                    weights.len().saturating_mul(2),
                ),
                Transform::Exponential { .. } => (rows, 0),
                Transform::AutoDifference => {
                    return Err(Error::new(
                        "unsupported_preprocess",
                        "order",
                        "dataset",
                        "不支持自动定阶",
                    ));
                }
            };
            ColumnState::new(transform.clone())?;
            warmup = warmup.saturating_add(lag).min(rows);
            state_bytes = state_bytes
                .saturating_add(size_of::<ColumnState>())
                .saturating_add(history.saturating_mul(2 * size_of::<Option<f64>>()));
        }
        Ok(Self {
            binding,
            warmup,
            state_bytes,
        })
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
    context: RunContext,
    _permit: MemoryPermit,
}

impl<'a> Dataset<'a> {
    pub fn plan(sources: &'a [&'a Snapshot], plan: Plan, ctx: &RunContext) -> Result<Self, Error> {
        let mut data = Self::index(sources, plan, ctx)?;
        data.fit = data.fit_training()?;
        ctx.check()?;
        Ok(data)
    }

    fn index(sources: &'a [&'a Snapshot], plan: Plan, ctx: &RunContext) -> Result<Self, Error> {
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
        if step <= 0
            || span % step != 0
            || plan.history == 0
            || plan.horizon == 0
            || plan.features.is_empty()
            || plan.targets.is_empty()
            || !(range.start < plan.train_end
                && plan.train_end < plan.validation_end
                && plan.validation_end < range.end)
            || (plan.train_end - range.start) % step != 0
            || (plan.validation_end - range.start) % step != 0
        {
            return Err(invalid("plan", "时间边界、窗口或列定义无效"));
        }
        let rows = (span / step) as usize;
        let capacity = rows
            .checked_sub(plan.history)
            .and_then(|n| n.checked_sub(plan.horizon))
            .ok_or_else(|| invalid("history", "网格不足一个窗口"))?
            + 1;
        let bytes = capacity
            .checked_mul(size_of::<Window>())
            .filter(|b| *b <= isize::MAX as usize)
            .ok_or_else(|| invalid("samples", "窗口索引过大"))?;
        let permit = ctx.reserve(
            bytes
                + plan.features.len() * (size_of::<Input>() + size_of::<Stats>())
                + plan.targets.len() * (size_of::<Binding>() + size_of::<Stats>()),
        )?;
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
        let inputs = plan
            .features
            .iter()
            .map(|f| Input::new(sources, f, rows))
            .collect::<Result<Vec<_>, _>>()?;
        let targets = plan
            .targets
            .iter()
            .map(|c| Binding::resolve(sources, c))
            .collect::<Result<Vec<_>, _>>()?;
        let mut windows = Vec::new();
        windows.try_reserve_exact(capacity).map_err(|_| {
            Error::new(
                "resource_exhausted",
                "memory_bytes",
                "dataset",
                "窗口索引内存不足",
            )
        })?;
        let mut excluded = Excluded::default();
        let mut populated = [false; 3];
        let warmup = inputs.iter().map(|i| i.warmup).max().unwrap();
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
            return Err(Error::new(
                "empty_partition",
                "labels",
                "dataset",
                "切分后存在无有效监督的分区",
            ));
        }
        ctx.check()?;
        Ok(Self {
            plan,
            sources,
            inputs,
            targets,
            windows,
            excluded,
            fit: Fitted::default(),
            context: ctx.clone(),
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
