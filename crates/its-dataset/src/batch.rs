use super::{Binding, Dataset, Input, Partition, allocated, invalid, prefix::Scaling};
use its_core::{Error, MemoryPermit, RunContext};
use its_data::Reading;
use its_preprocess::{ColumnState, Transform};

/// `raw` 区分未发布、空值、坏质量和非有限；`value` 的存在性即变换后有效掩码。
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Cell {
    pub raw: Option<Reading>,
    pub source_row: Option<u64>,
    pub revision_id: Option<u64>,
    pub filled: bool,
    pub value: Option<f64>,
}

impl Cell {
    pub fn observed(&self) -> bool {
        matches!(self.raw, Some(Reading::Valid(_)))
    }
    pub fn valid(&self) -> bool {
        self.value.is_some()
    }

    fn read(binding: Binding<'_>, grid: i64, cutoff: i64, scaling: Scaling) -> Result<Self, Error> {
        let Some((row, raw)) = binding.read(grid, cutoff) else {
            return Ok(Self::default());
        };
        let value = match raw {
            Reading::Valid(x) => Some(scaling.apply(x)?),
            _ => None,
        };
        Ok(Self {
            raw: Some(raw),
            source_row: Some(row.source_row),
            revision_id: Some(row.revision_id),
            filled: false,
            value,
        })
    }
}

/// 监督批次和无标签决策共用同一条因果路径。每个锚点按自己的可见版本预热。
pub(super) struct HistoryGrid<'a> {
    pub anchor: i64,
    pub first: i64,
    pub floor: i64,
    pub step: i64,
    pub width: usize,
    pub ctx: &'a RunContext,
}

impl HistoryGrid<'_> {
    // 校验与取值必须从同一格开始，窗口之外只消耗当前特征所需的预热区。
    pub(super) fn start(&self, input: &Input<'_>) -> Result<i64, Error> {
        let available = ((self.first - self.floor) / self.step) as usize;
        let start = self.first - input.warmup.min(available) as i64 * self.step;
        let source = input.binding.source;
        if start < source.samples().start {
            return Err(Error::new(
                "history_expired",
                "samples",
                source.source(),
                "历史或变换预热早于保留范围，须从可验证历史重建",
            ));
        }
        Ok(start)
    }

    pub fn write_column(
        &self,
        input: &Input<'_>,
        transforms: &[Transform],
        scale: Scaling,
        out: &mut [Cell],
    ) -> Result<(), Error> {
        let mut grid = self.start(input)?;
        let mut states = allocated(transforms.len())?;
        for transform in transforms {
            states.push(ColumnState::new(transform.clone())?);
        }
        loop {
            self.ctx.check()?;
            let mut cell = Cell::read(input.binding, grid, self.anchor, scale)?;
            for state in &mut states {
                let point = state.update(cell.value)?;
                cell.value = point.value;
                cell.filled |= point.filled;
            }
            if grid >= self.first {
                let offset = ((grid - self.first) / self.step) as usize;
                out[offset * self.width] = cell;
            }
            if grid == self.anchor {
                return Ok(());
            }
            grid += self.step;
        }
    }
}

#[derive(Debug)]
pub struct Batch {
    anchors: Vec<i64>,
    history: Vec<Cell>,
    labels: Vec<Cell>,
    _permit: MemoryPermit,
}

impl Batch {
    pub fn anchors(&self) -> &[i64] {
        &self.anchors
    }

    /// 交付锚点时直接移走连续数组，释放已转换的历史和标签，不让外部视图钉住整批。
    pub fn into_anchors(mut self) -> Result<(Vec<i64>, MemoryPermit), Error> {
        let anchors = self
            ._permit
            .split_off(self.anchors.capacity() * size_of::<i64>())?;
        Ok((self.anchors, anchors))
    }
    /// 行主序 [B,L,F]；第一个时间点为 anchor - (L-1)*step_ms。
    pub fn history(&self) -> &[Cell] {
        &self.history
    }
    /// 行主序 [B,H,Y]；监督从 anchor + step_ms 开始，不填补标签。
    pub fn labels(&self) -> &[Cell] {
        &self.labels
    }
}

impl<'a> Dataset<'a> {
    pub fn batch(&self, indices: &[usize]) -> Result<Batch, Error> {
        self.collect(indices.iter().copied(), 0)
            .map(|(batch, _)| batch)
    }

    /// 按连续范围还原批次，并预留每个输入格和标签格的交付字节。锚点可原样移交。
    pub fn batch_for_export(
        &self,
        indices: std::ops::Range<usize>,
        bytes_per_cell: usize,
    ) -> Result<(Batch, MemoryPermit), Error> {
        if indices.end > self.windows.len() {
            return Err(invalid("indices", "窗口索引越界"));
        }
        self.collect(indices, bytes_per_cell)
    }

    pub fn batches(&self, size: usize) -> Result<Batches<'_, 'a>, Error> {
        if size == 0 {
            return Err(invalid("batch_size", "批次大小必须为正"));
        }
        Ok(Batches {
            dataset: self,
            size,
            next: 0,
        })
    }

    fn collect(
        &self,
        indices: impl ExactSizeIterator<Item = usize>,
        bytes_per_cell: usize,
    ) -> Result<(Batch, MemoryPermit), Error> {
        let count = indices.len();
        if count == 0 {
            return Err(invalid("indices", "批次不能为空"));
        }
        let cfg = &self.plan;
        let width = self.inputs.len();
        let h = count.saturating_mul(cfg.history).saturating_mul(width);
        let y = count
            .saturating_mul(cfg.horizon)
            .saturating_mul(self.targets.len());
        let bytes = h
            .saturating_add(y)
            .saturating_mul(size_of::<Cell>())
            .saturating_add(count.saturating_mul(size_of::<i64>()));
        if bytes > isize::MAX as usize {
            return Err(invalid("indices", "批次超过地址空间"));
        }
        // 各特征的历史暂存按列复用，交付在还原完成后才开始。
        let scratch = self.inputs.iter().map(|f| f.state_bytes).max().unwrap();
        let delivery = (h + y).saturating_mul(bytes_per_cell);
        let mut permit = self
            .context
            .reserve(bytes.saturating_add(scratch.max(delivery)))?;
        let mut history = vec![Cell::default(); h];
        let mut labels = Vec::with_capacity(y);
        let mut anchors = Vec::with_capacity(count);
        let step = cfg.step_ms;
        let range = self.sources[0].samples();
        for (b, index) in indices.enumerate() {
            self.context.check()?;
            let w = self
                .windows
                .get(index)
                .ok_or_else(|| invalid("indices", "窗口索引越界"))?;
            let anchor = w.anchor;
            anchors.push(anchor);
            let first = anchor - (cfg.history - 1) as i64 * step;
            let (left, right) = match w.partition {
                Partition::Train => (range.start, cfg.train_end),
                Partition::Validation => (cfg.train_end, cfg.validation_end),
                Partition::Test => (cfg.validation_end, range.end),
            };
            let grid = HistoryGrid {
                anchor,
                first,
                floor: if cfg.strict { left } else { range.start },
                step,
                width,
                ctx: &self.context,
            };
            for (k, input) in self.inputs.iter().enumerate() {
                grid.write_column(
                    input,
                    &cfg.features[k].transforms,
                    self.prefixes.feature(index, k, cfg, &self.fit.features[k]),
                    &mut history[b * cfg.history * width + k..],
                )?;
            }
            let cutoff = right - 1;
            for j in 1..=cfg.horizon {
                self.context.check()?;
                for (k, &target) in self.targets.iter().enumerate() {
                    let scale = if cfg.standardize {
                        Scaling::frozen(&self.fit.targets[k])
                    } else {
                        Scaling::Raw
                    };
                    labels.push(Cell::read(target, anchor + j as i64 * step, cutoff, scale)?);
                }
            }
        }
        self.context.check()?;
        let output = permit.split_off(delivery)?;
        let batch = Batch {
            anchors,
            history,
            labels,
            _permit: self.context.resize(permit, bytes)?,
        };
        Ok((batch, output))
    }
}

pub struct Batches<'d, 'a> {
    dataset: &'d Dataset<'a>,
    size: usize,
    next: usize,
}

impl Iterator for Batches<'_, '_> {
    type Item = Result<Batch, Error>;
    fn next(&mut self) -> Option<Self::Item> {
        let len = self.dataset.windows.len();
        if self.next == len {
            return None;
        }
        let end = self.next.saturating_add(self.size).min(len);
        let batch = self
            .dataset
            .collect(self.next..end, 0)
            .map(|(batch, _)| batch);
        self.next = if batch.is_err() { len } else { end };
        Some(batch)
    }
}
