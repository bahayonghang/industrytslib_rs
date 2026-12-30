use super::{
    Binding, Dataset, Partition, Plan, PreparedDataset, allocated, invalid, prefix::Moments,
};
use its_core::{Error, MemoryPermit, Object, RunContext};
use its_data::{Reading, Snapshot};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fitted {
    pub features: Vec<Stats>,
    pub targets: Vec<Stats>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stats {
    pub count: usize,
    pub mean: f64,
    /// 总体标准差。常量列只中心化。
    pub scale: f64,
    pub rows_digest: [u8; 32],
}

/// 已编码的数据集状态。持有期间，输出缓冲区仍占用本次执行的内存配额。
#[derive(Debug)]
pub struct SavedDataset {
    bytes: Vec<u8>,
    _permit: MemoryPermit,
}

impl std::ops::Deref for SavedDataset {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

struct Sink<F>(F);

impl<F: FnMut(&[u8])> std::io::Write for Sink<F> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        (self.0)(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Saved<P = Plan, F = Fitted> {
    version: u32,
    plan: P,
    fit: F,
    digest: [u8; 32],
}

impl<'a> Dataset<'a> {
    fn fit_column(
        &self,
        binding: Binding<'_>,
        mut grid: i64,
        last: i64,
        mut cutoff: impl FnMut(i64) -> Option<i64>,
    ) -> Result<Stats, Error> {
        let mut moments = Moments::default();
        let mut hash = Sha256::new();
        loop {
            self.context.check()?;
            if let Some((row, Reading::Valid(x))) =
                cutoff(grid).and_then(|visible| binding.read(grid, visible))
            {
                moments.push(x);
                hash.update(grid.to_le_bytes());
                hash.update(row.sample_id.to_le_bytes());
                hash.update(row.revision_id.to_le_bytes());
                hash.update(x.to_le_bytes());
            }
            if grid == last {
                break;
            }
            grid += self.plan.step_ms;
        }
        Ok(Stats {
            count: moments.count,
            mean: moments.mean,
            scale: moments.scale()?,
            rows_digest: hash.finalize().into(),
        })
    }

    pub(super) fn fit_training(&self) -> Result<Fitted, Error> {
        let mut features = allocated(self.inputs.len())?;
        for input in &self.inputs {
            let history = input.training_history(&self.plan);
            features.push(
                self.fit_column(input.binding, history.start, history.last, |grid| {
                    Some(history.cutoff(grid))
                })?,
            );
        }
        // 标签仍只取有监督窗口的预测区间，在训练右边界前选取版本。
        let train = &self.windows[..self
            .windows
            .partition_point(|w| w.partition == Partition::Train)];
        let step = self.plan.step_ms;
        let ahead = self.plan.horizon as i64 * step;
        let first = train[0].anchor + step;
        let last = train.last().unwrap().anchor + ahead;
        let mut targets = allocated(self.targets.len())?;
        for &binding in &self.targets {
            let mut next = 0;
            targets.push(self.fit_column(binding, first, last, |grid| {
                while next < train.len() && train[next].anchor < grid {
                    next += 1;
                }
                (next > 0 && train[next - 1].anchor >= grid.saturating_sub(ahead))
                    .then_some(self.plan.train_end - 1)
            })?);
        }
        Ok(Fitted { features, targets })
    }

    fn fingerprint(&self) -> Result<[u8; 32], Error> {
        let mut hash = Sha256::new();
        let mut sink = Sink(|chunk: &[u8]| hash.update(chunk));
        serde_json::to_writer(&mut sink, &(&self.plan, &self.fit))
            .map_err(|_| invalid("fit", "参数编码失败"))?;
        for s in self.sources {
            (sink.0)(&s.version());
            serde_json::to_writer(
                &mut sink,
                &(
                    s.source(),
                    s.entity(),
                    s.segment(),
                    s.utc_offset_minutes(),
                    s.samples(),
                    s.visible_at(),
                ),
            )
            .map_err(|_| invalid("source", "来源编码失败"))?;
            for c in s.signals() {
                serde_json::to_writer(&mut sink, &(&c.name, &c.unit))
                    .map_err(|_| invalid("signal", "测点编码失败"))?;
            }
        }
        Ok(hash.finalize().into())
    }

    /// 仅保存拟合结果和重建索引所需的配置，不把重叠窗口写入模型包。
    pub fn save(&self) -> Result<SavedDataset, Error> {
        self.encode(false)
    }

    /// 跨运行时交付需要同时持有编码与同长度的副本。副本许可随编码一起归还。
    pub fn save_for_copy(&self) -> Result<SavedDataset, Error> {
        self.encode(true)
    }

    fn encode(&self, copy: bool) -> Result<SavedDataset, Error> {
        self.context.check()?;
        let state = Saved {
            version: 1,
            plan: &self.plan,
            fit: &self.fit,
            digest: self.fingerprint()?,
        };
        // 先流式计数再一次分配，不让临时编码或扩容绕过配额。
        let mut len = 0usize;
        serde_json::to_writer(Sink(|chunk: &[u8]| len += chunk.len()), &state)
            .map_err(|_| invalid("fit", "参数编码失败"))?;
        let permit = self
            .context
            .reserve(if copy { len.saturating_mul(2) } else { len })?;
        let mut bytes = allocated(len)?;
        serde_json::to_writer(&mut bytes, &state).map_err(|_| invalid("fit", "参数编码失败"))?;
        self.context.check()?;
        Ok(SavedDataset {
            bytes,
            _permit: permit,
        })
    }

    pub fn restore(
        sources: &'a [&'a Snapshot],
        bytes: &[u8],
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        PreparedDataset::decode(bytes, ctx)?.bind(sources)
    }
}

impl PreparedDataset {
    /// 只解码一次。保留拟合结果，绑定时不对后续样本重新拟合。
    pub fn decode(bytes: &[u8], ctx: &RunContext) -> Result<Self, Error> {
        let scratch = ctx.reserve(bytes.len())?;
        let config = super::decode::reserve(bytes, ctx)?;
        let Object(state) = serde_json::from_slice::<Object<Saved>>(bytes)
            .map_err(|_| invalid("fit", "参数格式无效"))?;
        drop(scratch);
        if state.version != 1
            || state.fit.features.len() != state.plan.features.len()
            || state.fit.targets.len() != state.plan.targets.len()
            || state
                .fit
                .features
                .iter()
                .chain(&state.fit.targets)
                .any(|s| s.count == 0 || s.scale <= 0.)
        {
            return Err(invalid("fit", "参数版本、统计量或列数无效"));
        }
        let index = state.plan.reserve_minimum_index(ctx)?;
        Ok(Self {
            plan: state.plan,
            restored: Some((state.fit, state.digest)),
            config,
            index,
            context: ctx.clone(),
        })
    }

    pub fn bind<'a>(self, sources: &'a [&'a Snapshot]) -> Result<Dataset<'a>, Error> {
        let mut data = Dataset::index(sources, self.plan, &self.context, self.config, self.index)?;
        if let Some((fit, digest)) = self.restored {
            data.fit = fit;
            if data.fingerprint()? != digest {
                return Err(invalid("fit", "参数或冻结来源摘要不符"));
            }
        } else {
            data.fit = data.fit_training()?;
        }
        self.context.check()?;
        Ok(data)
    }
}
