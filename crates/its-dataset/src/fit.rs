use super::{Binding, Dataset, Partition, Plan, invalid};
use its_core::{Error, Object, RunContext};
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

impl Stats {
    pub(super) fn apply(&self, x: f64) -> Result<f64, Error> {
        let value = (x - self.mean) / self.scale;
        value
            .is_finite()
            .then_some(value)
            .ok_or_else(|| invalid("scale", "标准化溢出"))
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
        let fit_column = |binding: Binding<'_>, label: bool| -> Result<Stats, Error> {
            let mut count = 0;
            let mut mean = 0.;
            let mut m2 = 0.;
            let mut hash = Sha256::new();
            let mut next = 0;
            let step = self.plan.step_ms;
            let back = (self.plan.history - 1) as i64 * step;
            let ahead = self.plan.horizon as i64 * step;
            let mut grid = train[0].anchor + if label { step } else { -back };
            let last = train.last().unwrap().anchor + if label { ahead } else { 0 };
            // 每个网格只投一票，采用包含它的最后一个训练窗口能看到的版本。
            // 标签的可见性与历史无关，只以拟合截止为界；剔除窗口不贡献拟合行。
            loop {
                self.context.check()?;
                let upper = if label {
                    grid - step
                } else {
                    grid.saturating_add(back)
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
                        count += 1;
                        let d = x - mean;
                        mean += d / count as f64;
                        m2 += d * (x - mean);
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
            if count == 0 {
                return Err(invalid("fit", "训练列没有可见且有效的观测"));
            }
            if !mean.is_finite() || !m2.is_finite() || m2 < 0. {
                return Err(invalid("fit", "训练统计量超出数值范围"));
            }
            let scale = if m2 == 0. {
                1.
            } else {
                (m2 / count as f64).sqrt()
            };
            if scale == 0. {
                return Err(invalid("fit", "训练方差下溢"));
            }
            Ok(Stats {
                count,
                mean,
                scale,
                rows_digest: hash.finalize().into(),
            })
        };
        Ok(Fitted {
            features: self
                .inputs
                .iter()
                .map(|i| fit_column(i.binding, false))
                .collect::<Result<_, _>>()?,
            targets: self
                .targets
                .iter()
                .map(|&b| fit_column(b, true))
                .collect::<Result<_, _>>()?,
        })
    }

    fn fingerprint(&self) -> Result<[u8; 32], Error> {
        let mut hash = Sha256::new();
        hash.update(
            serde_json::to_vec(&(&self.plan, &self.fit))
                .map_err(|_| invalid("fit", "参数编码失败"))?,
        );
        for s in self.sources {
            hash.update(s.version());
            hash.update(
                serde_json::to_vec(&(
                    s.source(),
                    s.entity(),
                    s.segment(),
                    s.utc_offset_minutes(),
                    s.samples(),
                    s.visible_at(),
                ))
                .map_err(|_| invalid("source", "来源编码失败"))?,
            );
            for c in s.signals() {
                hash.update(
                    serde_json::to_vec(&(&c.name, &c.unit))
                        .map_err(|_| invalid("signal", "测点编码失败"))?,
                );
            }
        }
        Ok(hash.finalize().into())
    }

    /// 仅保存拟合结果和重建索引所需的配置，不把重叠窗口写入模型包。
    pub fn save(&self) -> Result<Vec<u8>, Error> {
        self.context.check()?;
        let state = Saved {
            version: 1,
            plan: &self.plan,
            fit: &self.fit,
            digest: self.fingerprint()?,
        };
        let bytes = serde_json::to_vec(&state).map_err(|_| invalid("fit", "参数编码失败"))?;
        self.context.check()?;
        Ok(bytes)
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
