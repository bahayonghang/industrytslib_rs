//! 无标签输入：离线回放读冻结文件，在线读取各分区已确认的同一截止时刻。
use super::{Cell, Feature, Input, Stats, allocated, batch::HistoryGrid, invalid, prefix::Scaling};
use its_core::{Error, MemoryPermit, RunContext};
use its_data::live::{Position, Subscription};
use its_data::{Reading, Snapshot};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvalidReason {
    NotObserved,
    Missing,
    NonFinite,
    BadQuality,
    InsufficientHistory,
}

impl Cell {
    /// 变换后的失效原因；成功填补时仍可从 `raw` 追溯原始缺失或坏质量。
    pub fn invalid_reason(&self) -> Option<InvalidReason> {
        if self.valid() {
            return None;
        }
        Some(match self.raw {
            None => InvalidReason::NotObserved,
            Some(Reading::Missing) => InvalidReason::Missing,
            Some(Reading::NonFinite) => InvalidReason::NonFinite,
            Some(Reading::BadQuality) => InvalidReason::BadQuality,
            Some(Reading::Valid(_)) => InvalidReason::InsufficientHistory,
        })
    }
}

pub struct DecisionPlan<'a> {
    /// 连续工况段的真实起点，不能用滚动保留区的首行代替。
    pub start_ms: i64,
    pub step_ms: i64,
    pub history: usize,
    pub features: &'a [Feature],
    /// 与特征同序的冻结训练参数；不标准化时显式传 None。
    pub stats: Option<&'a [Stats]>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Boundary {
    pub partition: String,
    pub version: [u8; 32],
    pub position: Option<Position>,
}

#[derive(Debug)]
pub struct Decision {
    anchor: i64,
    history: Vec<Cell>,
    boundaries: Vec<Boundary>,
    _permit: MemoryPermit,
}

impl Decision {
    pub fn anchor(&self) -> i64 {
        self.anchor
    }

    /// 行主序 [L,F]，最后一行是决策时刻，未读取未来标签。
    pub fn history(&self) -> &[Cell] {
        &self.history
    }

    pub fn boundaries(&self) -> &[Boundary] {
        &self.boundaries
    }
}

impl DecisionPlan<'_> {
    pub fn freeze(
        &self,
        streams: &mut [&mut Subscription<'_>],
        anchor: i64,
        ctx: &RunContext,
    ) -> Result<Decision, Error> {
        self.collect(streams, anchor, ctx).inspect_err(|error| {
            if matches!(error.code, "cancelled" | "deadline_exceeded") {
                for stream in streams {
                    stream.disconnect();
                }
            }
        })
    }

    fn collect(
        &self,
        streams: &mut [&mut Subscription<'_>],
        anchor: i64,
        ctx: &RunContext,
    ) -> Result<Decision, Error> {
        let _scratch = ctx.reserve(size_of_val(streams))?;
        let mut sources = allocated(streams.len())?;
        for stream in streams.iter_mut() {
            if stream.start_ms() != self.start_ms {
                return Err(invalid("start_ms", "决策与订阅必须使用相同的工况段起点"));
            }
            sources.push(stream.snapshot(anchor)?);
        }
        let mut decision = self.replay(&sources, anchor, ctx)?;
        for (boundary, stream) in decision.boundaries.iter_mut().zip(streams) {
            boundary.position = stream.committed();
        }
        Ok(decision)
    }

    pub fn replay(
        &self,
        sources: &[&Snapshot],
        anchor: i64,
        ctx: &RunContext,
    ) -> Result<Decision, Error> {
        ctx.check()?;
        let step = self.step_ms;
        let width = self.features.len();
        let span = anchor
            .checked_sub(self.start_ms)
            .ok_or_else(|| invalid("anchor", "决策跨度溢出"))?;
        if step <= 0 || span < 0 || span % step != 0 || width == 0 || self.history == 0 {
            return Err(invalid("plan", "决策时刻、采样网格、历史或特征定义无效"));
        }
        let rows = usize::try_from(span / step)
            .ok()
            .and_then(|n| n.checked_add(1))
            .filter(|&n| n >= self.history)
            .ok_or_else(|| invalid("history", "段内网格不足一个窗口"))?;
        if let Some(stats) = self.stats
            && (stats.len() != width
                || stats.iter().any(|s| {
                    s.count == 0 || !s.mean.is_finite() || !s.scale.is_finite() || s.scale <= 0.
                }))
        {
            return Err(invalid("stats", "缺少匹配特征的冻结训练参数"));
        }
        let first = sources
            .first()
            .ok_or_else(|| invalid("source", "缺少决策数据源"))?;
        let mut bytes = sources.len().saturating_mul(size_of::<Boundary>());
        for (i, source) in sources.iter().enumerate() {
            if source.entity() != first.entity()
                || source.segment() != first.segment()
                || sources[..i].iter().any(|s| s.source() == source.source())
            {
                return Err(invalid("source", "分区重复或实体、工况段不一致"));
            }
            if source.visible_at() < anchor || source.samples().end <= anchor {
                return Err(Error::new(
                    "not_ready",
                    "watermark",
                    source.source(),
                    "读取范围未覆盖决策时刻",
                ));
            }
            bytes = bytes.saturating_add(source.source().len());
        }
        let cells = self.history.saturating_mul(width);
        bytes = bytes.saturating_add(cells.saturating_mul(size_of::<Cell>()));
        let permit = ctx.reserve(bytes)?;
        let mut boundaries = allocated(sources.len())?;
        for source in sources {
            boundaries.push(Boundary {
                partition: source.source().into(),
                version: source.version(),
                position: None,
            });
        }
        let mut history = allocated(cells)?;
        history.resize(cells, Cell::default());
        let grid = HistoryGrid {
            anchor,
            first: anchor - (self.history - 1) as i64 * step,
            floor: self.start_ms,
            step,
            width,
            ctx,
        };
        for (k, feature) in self.features.iter().enumerate() {
            let input = Input::new(sources, feature, rows)?;
            let start = grid.start(&input)?;
            let observations = input.binding.source.rows();
            let first = observations.partition_point(|row| row.sample_at < start);
            for row in &observations[first..] {
                if row.sample_at > anchor {
                    break;
                }
                ctx.check()?;
                if row.known_at() <= anchor && (row.sample_at - start) % step != 0 {
                    return Err(invalid("step_ms", "采样时刻不在指定网格上"));
                }
            }
            let _states = ctx.reserve(input.state_bytes)?;
            let scale = self
                .stats
                .map_or(Scaling::Raw, |stats| Scaling::frozen(&stats[k]));
            grid.write_column(&input, &feature.transforms, scale, &mut history[k..])?;
        }
        ctx.check()?;
        Ok(Decision {
            anchor,
            history,
            boundaries,
            _permit: permit,
        })
    }
}
