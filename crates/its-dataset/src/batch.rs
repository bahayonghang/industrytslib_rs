use super::{Binding, Dataset, Partition, allocated, invalid, prefix::Scaling};
use its_core::{Error, MemoryPermit};
use its_data::Reading;
use its_preprocess::ColumnState;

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

    fn read(
        binding: Binding<'_>,
        grid: i64,
        cutoff: i64,
        scaling: Scaling,
    ) -> Result<Self, Error> {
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
        self.collect(indices.iter().copied())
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

    fn collect(&self, indices: impl ExactSizeIterator<Item = usize>) -> Result<Batch, Error> {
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
        let permit = self.context.reserve(bytes)?;
        let _scratch = self
            .context
            .reserve(self.inputs.iter().map(|f| f.state_bytes).max().unwrap())?;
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
            let floor = if cfg.strict { left } else { range.start };
            for (k, input) in self.inputs.iter().enumerate() {
                // 各锚点可见的版本不同，不得沿用更晚锚点的滚动状态。
                let transforms = &cfg.features[k].transforms;
                let mut states = allocated(transforms.len())?;
                for transform in transforms {
                    states.push(ColumnState::new(transform.clone())?);
                }
                let scale = self.prefixes.feature(index, k, cfg, &self.fit.features[k]);
                let mut grid = anchor.saturating_sub(input.lookback(cfg)).max(floor);
                loop {
                    self.context.check()?;
                    let mut cell = Cell::read(input.binding, grid, anchor, scale)?;
                    for state in &mut states {
                        let point = state.update(cell.value)?;
                        cell.value = point.value;
                        cell.filled |= point.filled;
                    }
                    if grid >= first {
                        let offset = ((grid - first) / step) as usize;
                        history[(b * cfg.history + offset) * width + k] = cell;
                    }
                    if grid == anchor {
                        break;
                    }
                    grid += step;
                }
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
        Ok(Batch {
            anchors,
            history,
            labels,
            _permit: permit,
        })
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
        let batch = self.dataset.collect(self.next..end);
        self.next = if batch.is_err() { len } else { end };
        Some(batch)
    }
}
