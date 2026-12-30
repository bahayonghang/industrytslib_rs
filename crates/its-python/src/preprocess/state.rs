//! 每个测点独占历史；整批成功后才用新状态替换旧状态。

use super::{Preprocessor, config::Settings, invalid};
use its_core::{Error, MemoryPermit, Object, RunContext};
use its_preprocess::{CleanStep, ColumnState, Mode, Transform};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const VERSION: u32 = 2;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) enum History {
    Native(Box<ColumnState>),
    // 清洗流不公开内部队列。只保存下一窗需要的原始前缀，按位存储以区分 null 和 NaN。
    Prefix(Vec<Option<u64>>),
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Progress {
    pub rows: usize,
    pub columns: Vec<History>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint<S, C, H> {
    version: u32,
    mode: Mode,
    step: S,
    columns: C,
    progress: H,
    digest: [u8; 32],
}

struct Sink<F>(F);

impl<F: FnMut(&[u8])> std::io::Write for Sink<F> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        (self.0)(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

// 列顺序和逐列历史必须一起核对；按反序列化后的值计算，避免依赖 JSON 空白和键序。
fn digest(
    mode: Mode,
    step: &CleanStep,
    columns: &[String],
    progress: &Progress,
) -> Result<[u8; 32], Error> {
    let mut hash = Sha256::new();
    serde_json::to_writer(
        Sink(|bytes: &[u8]| hash.update(bytes)),
        &(VERSION, mode, step, columns, progress),
    )
    .map_err(|_| damaged())?;
    Ok(hash.finalize().into())
}

fn damaged() -> Error {
    invalid("state", "状态版本、列历史或步骤不匹配")
}

fn width(step: &CleanStep) -> usize {
    match step {
        CleanStep::Median { window_size, .. } | CleanStep::Quantile { window_size, .. } => {
            window_size - 1
        }
        CleanStep::Linear { limit, .. } => limit.unwrap_or(1),
        _ => 0,
    }
}

pub(super) fn prefix(step: &CleanStep, input: &[Option<f64>]) -> History {
    let tail = if matches!(step, CleanStep::Linear { limit: None, .. }) {
        // 无长度限制的前向插补只需带入最近的非空读数。
        input
            .iter()
            .rev()
            .flatten()
            .next()
            .map(|x| Some(x.to_bits()))
            .into_iter()
            .collect()
    } else {
        input[input.len().saturating_sub(width(step))..]
            .iter()
            .map(|x| x.map(f64::to_bits))
            .collect()
    };
    History::Prefix(tail)
}

impl Progress {
    pub fn prefix(&self, index: usize) -> &[Option<u64>] {
        match self.columns.get(index) {
            Some(History::Prefix(tail)) => tail,
            _ => &[],
        }
    }

    pub fn state(&self, index: usize, transform: &Transform) -> Result<ColumnState, Error> {
        match self.columns.get(index) {
            Some(History::Native(state)) => Ok((**state).clone()),
            None => ColumnState::new(transform.clone()),
            _ => Err(damaged()),
        }
    }

    pub(super) fn resident_bytes(&self) -> Result<usize, Error> {
        let mut bytes = self.columns.capacity() * size_of::<History>();
        for history in &self.columns {
            bytes += match history {
                History::Native(state) => state.resident_bytes(self.rows).map_err(|_| damaged())?,
                History::Prefix(tail) => tail.capacity() * size_of::<Option<u64>>(),
            };
        }
        Ok(bytes)
    }

    fn validate(&self, mode: Mode, step: &CleanStep, count: usize) -> Result<(), Error> {
        if self.rows == 0 && self.columns.is_empty() {
            return Ok(());
        }
        if mode == Mode::Offline || self.rows == 0 || self.columns.len() != count {
            return Err(damaged());
        }
        for history in &self.columns {
            let valid = match (history, step) {
                (History::Native(state), CleanStep::Causal(t)) => state.transform() == t,
                (
                    History::Prefix(tail),
                    CleanStep::Linear { .. }
                    | CleanStep::Median { .. }
                    | CleanStep::Quantile { .. },
                ) => {
                    let expected = width(step).min(self.rows);
                    let length_ok = if matches!(step, CleanStep::Linear { limit: None, .. }) {
                        matches!(tail.as_slice(), [] | [Some(_)])
                    } else {
                        tail.len() == expected
                    };
                    length_ok
                        && tail
                            .iter()
                            .flatten()
                            .all(|&bits| !f64::from_bits(bits).is_infinite())
                }
                _ => false,
            };
            if !valid {
                return Err(damaged());
            }
        }
        Ok(())
    }
}

pub(super) fn history_bytes(step: &CleanStep, count: usize, rows: usize) -> Result<usize, Error> {
    if rows == 0 {
        return Ok(0);
    }
    let per_column = match step {
        CleanStep::Causal(t) => t.requirements(rows)?.1,
        _ => width(step)
            .min(rows)
            .saturating_mul(size_of::<Option<u64>>()),
    };
    Ok(per_column
        .saturating_add(size_of::<History>())
        .saturating_mul(count))
}

impl Preprocessor {
    pub(super) fn save(&self, ctx: &RunContext) -> Result<(Vec<u8>, MemoryPermit), Error> {
        let step = &self.plan.steps()[0];
        let snapshot = Checkpoint {
            version: VERSION,
            mode: self.mode,
            step,
            columns: &self.columns,
            progress: &self.progress,
            digest: digest(self.mode, step, &self.columns, &self.progress)?,
        };
        // 按实际编码长度一次分配，不按累计行数推测当前窗口大小。
        let mut capacity = 0usize;
        serde_json::to_writer(Sink(|bytes: &[u8]| capacity += bytes.len()), &snapshot)
            .map_err(|_| damaged())?;
        let permit = ctx.reserve(capacity)?;
        let mut output = Vec::with_capacity(capacity);
        serde_json::to_writer(&mut output, &snapshot).map_err(|_| damaged())?;
        Ok((output, permit))
    }

    pub(super) fn restore(
        ctx: &RunContext,
        bytes: &[u8],
    ) -> Result<(Settings, Progress, MemoryPermit), Error> {
        let decode = ctx.reserve(bytes.len().saturating_mul(16))?;
        let Object(snapshot): Object<Checkpoint<CleanStep, Vec<String>, Progress>> =
            serde_json::from_slice(bytes).map_err(|_| damaged())?;
        let Checkpoint {
            version,
            mode,
            step,
            columns,
            progress,
            digest: expected,
        } = snapshot;
        if version != VERSION || digest(mode, &step, &columns, &progress)? != expected {
            return Err(damaged());
        }
        // 无效窗宽必须先经计划校验，不能在解析状态时直接做 window - 1。
        if matches!(
            step,
            CleanStep::Median { window_size: 0, .. } | CleanStep::Quantile { window_size: 0, .. }
        ) {
            return Err(damaged());
        }
        progress.validate(mode, &step, columns.len())?;
        let history = progress.resident_bytes()?;
        let names = columns.capacity() * size_of::<String>()
            + columns.iter().map(String::capacity).sum::<usize>();
        let weights = match &step {
            CleanStep::Causal(Transform::Weighted { weights }) => {
                weights.capacity() * size_of::<f64>()
            }
            _ => 0,
        };
        let mut permit = ctx.resize(decode, names + weights + size_of::<CleanStep>() + history)?;
        let history = permit.split_off(history)?;
        Ok((
            Settings {
                mode,
                columns,
                step,
                permit,
            },
            progress,
            history,
        ))
    }
}
