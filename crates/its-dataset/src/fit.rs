use super::{Binding, Dataset, Partition, Plan, allocated, invalid, prefix::Moments};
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
    pub(super) fn fit_training(&self) -> Result<Fitted, Error> {
        let train = &self.windows[..self
            .windows
            .partition_point(|w| w.partition == Partition::Train)];
        let fit_column = |binding: Binding<'_>, lookback: Option<i64>| -> Result<Stats, Error> {
            let mut moments = Moments::default();
            let mut hash = Sha256::new();
            let mut next = 0;
            let step = self.plan.step_ms;
            let ahead = self.plan.horizon as i64 * step;
            let mut grid = match lookback {
                Some(back) => train[0]
                    .anchor
                    .saturating_sub(back)
                    .max(binding.source.samples().start),
                None => train[0].anchor + step,
            };
            let label = lookback.is_none();
            let last = train.last().unwrap().anchor + if label { ahead } else { 0 };
            // 每个网格只投一票，采用包含它的最后一个训练窗口能看到的版本。
            // 标签的可见性与历史无关，只以拟合截止为界；剔除窗口不贡献拟合行。
            loop {
                self.context.check()?;
                let upper = match lookback {
                    Some(back) => grid.saturating_add(back),
                    None => grid - step,
                };
                while next < train.len() && train[next].anchor <= upper {
                    next += 1;
                }
                let lower = if label {
                    grid.saturating_sub(ahead)
                } else {
                    grid
                };
                if next > 0 && train[next - 1].anchor >= lower {
                    let cutoff = if label {
                        self.plan.train_end - 1
                    } else {
                        train[next - 1].anchor
                    };
                    if let Some((row, Reading::Valid(x))) = binding.read(grid, cutoff) {
                        moments.push(x);
                        hash.update(grid.to_le_bytes());
                        hash.update(row.sample_id.to_le_bytes());
                        hash.update(row.revision_id.to_le_bytes());
                        hash.update(x.to_le_bytes());
                    }
                }
                if grid == last {
                    break;
                }
                grid += step;
            }
            Ok(Stats {
                count: moments.count,
                mean: moments.mean,
                scale: moments.scale()?,
                rows_digest: hash.finalize().into(),
            })
        };
        let mut features = allocated(self.inputs.len())?;
        for input in &self.inputs {
            features.push(fit_column(input.binding, Some(input.lookback(&self.plan)))?);
        }
        let mut targets = allocated(self.targets.len())?;
        for &binding in &self.targets {
            targets.push(fit_column(binding, None)?);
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
        let permit = self.context.reserve(len)?;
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
        let _permit = ctx.reserve(bytes.len())?;
        let Object(state) = serde_json::from_slice::<Object<Saved>>(bytes)
            .map_err(|_| invalid("fit", "参数格式无效"))?;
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
        let mut data = Self::index(sources, state.plan, ctx)?;
        data.fit = state.fit;
        if data.fingerprint()? != state.digest {
            return Err(invalid("fit", "参数或冻结来源摘要不符"));
        }
        ctx.check()?;
        Ok(data)
    }
}
