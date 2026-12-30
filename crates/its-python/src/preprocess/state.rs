//! 每个测点独占历史；整批成功后才用新状态替换旧状态。

use super::{Preprocessor, config::Settings, invalid};
use its_core::{Error, MemoryPermit, RunContext};
use its_preprocess::{CleanStep, ColumnState, Mode, Transform};
use serde::{Deserialize, Serialize};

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

    fn validate(&self, mode: Mode, step: &CleanStep, count: usize) -> Result<(), Error> {
        if self.rows == 0 && self.columns.is_empty() {
            return Ok(());
        }
        if mode == Mode::Offline || self.rows == 0 || self.columns.len() != count {
            return Err(damaged());
        }
        for history in &self.columns {
            let valid = match (history, step) {
                (History::Native(state), CleanStep::Causal(t)) => {
                    state.transform() == t
                        && state
                            .difference_info("")
                            .is_none_or(|d| d.original_length == self.rows)
                }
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
            version: 1,
            mode: self.mode,
            step,
            columns: &self.columns,
            progress: &self.progress,
        };
        let bytes = history_bytes(step, self.columns.len(), self.progress.rows)?;
        let names = self.columns.iter().map(|s| s.len() + 3).sum::<usize>();
        let weights = match step {
            CleanStep::Causal(Transform::Weighted { weights }) => size_of_val(weights.as_slice()),
            _ => 0,
        };
        // 控制字符最多转义为六字节；序列化数值按十进制最宽表示预留。
        let capacity = bytes
            .saturating_add(weights)
            .saturating_mul(4)
            .saturating_add(names.saturating_mul(6))
            .saturating_add(512);
        let permit = ctx.reserve(capacity)?;
        let mut output = Vec::with_capacity(capacity);
        serde_json::to_writer(&mut output, &snapshot).map_err(|_| damaged())?;
        Ok((output, permit))
    }

    pub(super) fn restore(ctx: &RunContext, bytes: &[u8]) -> Result<(Settings, Progress), Error> {
        let _decode = ctx.reserve(bytes.len().saturating_mul(16))?;
        let snapshot: Checkpoint<CleanStep, Vec<String>, Progress> =
            serde_json::from_slice(bytes).map_err(|_| damaged())?;
        let Checkpoint {
            version,
            mode,
            step,
            columns,
            progress,
        } = snapshot;
        if version != 1 {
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
        let names = columns
            .iter()
            .map(|s| size_of::<String>() + s.len())
            .sum::<usize>();
        let weights = match &step {
            CleanStep::Causal(Transform::Weighted { weights }) => {
                weights.capacity() * size_of::<f64>()
            }
            _ => 0,
        };
        let permit = ctx.reserve(names + weights + size_of::<CleanStep>())?;
        Ok((
            Settings {
                mode,
                columns,
                step,
                permit,
            },
            progress,
        ))
    }
}
