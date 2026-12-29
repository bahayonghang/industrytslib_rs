use super::{Input, Partition, Plan, Stats, Window, allocated, invalid};
use its_core::{Error, MemoryPermit, RunContext};
use its_data::{Observation, Reading};

#[derive(Clone, Copy)]
pub(super) enum Scaling {
    Raw,
    Empty,
    Fitted { mean: f64, scale: f64 },
}

impl Scaling {
    pub(super) fn frozen(stats: &Stats) -> Self {
        Self::Fitted {
            mean: stats.mean,
            scale: stats.scale,
        }
    }

    pub(super) fn apply(self, x: f64) -> Result<f64, Error> {
        let value = match self {
            Self::Raw => x,
            Self::Empty => return Err(invalid("fit", "有效观测缺少训练前缀统计量")),
            Self::Fitted { mean, scale } => (x - mean) / scale,
        };
        value
            .is_finite()
            .then_some(value)
            .ok_or_else(|| invalid("scale", "标准化溢出"))
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Moments {
    pub count: usize,
    pub mean: f64,
    m2: f64,
}

impl Moments {
    pub(super) fn push(&mut self, x: f64) {
        self.count += 1;
        let d = x - self.mean;
        self.mean += d / self.count as f64;
        self.m2 += d * (x - self.mean);
    }

    // 固定按时间网格合并。修订只重算叶到根的路径，不从累计方差反减大数。
    fn merge(self, other: Self) -> Self {
        if self.count == 0 {
            return other;
        }
        if other.count == 0 {
            return self;
        }
        let count = self.count + other.count;
        let delta = other.mean - self.mean;
        let ratio = other.count as f64 / count as f64;
        Self {
            count,
            mean: self.mean + delta * ratio,
            m2: self.m2 + other.m2 + delta * (delta * ratio) * self.count as f64,
        }
    }

    pub(super) fn scale(self) -> Result<f64, Error> {
        if self.count == 0 {
            return Err(invalid("fit", "训练列没有可见且有效的观测"));
        }
        if !self.mean.is_finite() || !self.m2.is_finite() || self.m2 < 0. {
            return Err(invalid("fit", "训练统计量超出数值范围"));
        }
        if self.m2 == 0. {
            return Ok(1.);
        }
        let scale = (self.m2 / self.count as f64).sqrt();
        if scale == 0. {
            return Err(invalid("fit", "训练方差下溢"));
        }
        Ok(scale)
    }
}

pub(super) struct Prefixes {
    scales: Vec<Scaling>,
    _permit: MemoryPermit,
}

impl Prefixes {
    pub(super) fn build(
        plan: &Plan,
        inputs: &[Input<'_>],
        windows: &[Window],
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        // 最后一个训练锚点的前缀就是整折，直接复用冻结参数。
        let count = if plan.standardize {
            windows.partition_point(|w| w.partition == Partition::Train) - 1
        } else {
            0
        };
        let len = count.saturating_mul(inputs.len());
        let permit = ctx.reserve(len.saturating_mul(size_of::<Scaling>()))?;
        let mut scales = allocated(len)?;
        scales.resize(len, Scaling::Empty);
        if count != 0 {
            for (k, input) in inputs.iter().enumerate() {
                let output = scales[k..].iter_mut().step_by(inputs.len());
                fill_column(input, plan, &windows[..count], output, ctx)?;
            }
        }
        Ok(Self {
            scales,
            _permit: permit,
        })
    }

    pub(super) fn feature(&self, index: usize, k: usize, plan: &Plan, stats: &Stats) -> Scaling {
        if !plan.standardize {
            return Scaling::Raw;
        }
        if index < self.scales.len() / plan.features.len() {
            self.scales[index * plan.features.len() + k]
        } else {
            Scaling::frozen(stats)
        }
    }
}

fn fill_column<'s>(
    input: &Input<'_>,
    plan: &Plan,
    train: &[Window],
    output: impl Iterator<Item = &'s mut Scaling>,
    ctx: &RunContext,
) -> Result<(), Error> {
    let source = input.binding.source;
    let back = input.lookback(plan);
    let start = train[0]
        .anchor
        .saturating_sub(back)
        .max(source.samples().start);
    let last = train.last().unwrap().anchor;
    let rows = source.rows();
    let rows = &rows[rows.partition_point(|r| r.sample_at < start)
        ..rows.partition_point(|r| r.sample_at <= last)];
    let grids = ((last - start) / plan.step_ms) as usize + 1;
    let base = grids.next_power_of_two();
    let nodes = base.saturating_mul(2);
    let _scratch = ctx.reserve(
        nodes
            .saturating_mul(size_of::<Moments>())
            .saturating_add(size_of::<&Observation>() * rows.len()),
    )?;
    // 快照保证同一网格的修订按可知时间严格递增；到达时直接替换该格。
    let mut events = allocated(rows.len())?;
    events.extend(rows.iter().filter(|row| row.known_at() <= last));
    events.sort_unstable_by_key(|row| row.known_at());
    let mut events = events.into_iter().peekable();
    let mut tree = allocated(nodes)?;
    tree.resize(nodes, Moments::default());
    for (window, scale) in train.iter().zip(output) {
        ctx.check()?;
        while let Some(row) = events.next_if(|row| row.known_at() <= window.anchor) {
            // 剔除窗口不参与统计；等到下一个有效锚点时，该格可能已移出历史和预热。
            if window.anchor - row.sample_at > back {
                continue;
            }
            let mut node = base + ((row.sample_at - start) / plan.step_ms) as usize;
            tree[node] = Moments::default();
            if let Reading::Valid(x) = row.reading(input.binding.column) {
                tree[node].push(x);
            }
            while node > 1 {
                node /= 2;
                tree[node] = tree[2 * node].merge(tree[2 * node + 1]);
            }
        }
        let total = tree[1];
        if total.count > 0 {
            *scale = Scaling::Fitted {
                mean: total.mean,
                scale: total.scale()?,
            };
        }
    }
    Ok(())
}
