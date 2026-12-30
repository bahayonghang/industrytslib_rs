//! 按采样顺序处理单列数据。每个实体、测点和连续工况段单独维护状态。

use its_core::Error;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

mod clean;
pub use clean::{CleanPlan, CleanStep, Cleaned, Mode, OnlineCleaner};
mod impute;
pub use impute::Direction;
mod outliers;
pub use outliers::Detection;
mod rolling;
mod savgol;
pub use savgol::Boundary;
mod smooth;
mod spline;
pub use rolling::Interpolation;
mod average;
use average::{Exponential, Simple, Weighted};
mod difference;
use difference::Difference;
pub use difference::DifferenceInfo;

/// 只使用当前行及历史行。每列独立选择变换，未选列不经过变换。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Transform {
    /// 连续填补最多 `limit` 个采样点；`None` 不限制长度。
    ForwardFill { limit: Option<usize> },
    /// 逐次普通差分后，若指定大于 1 的周期，再做一次季节差分。
    Difference {
        order: usize,
        seasonal_periods: Option<usize>,
    },
    /// 自动定阶需要平稳性检验，不允许当作普通一阶差分。
    AutoDifference,
    /// 非居中简单移动平均，窗口不完整时输出缺失。
    Simple { window: usize },
    /// 窗宽就是权重个数，从最早的观测到当前行排列。
    Weighted { weights: Vec<f64> },
    /// 指数平均，`adjust` 指定是否按累计有效权重归一化。
    Exponential { alpha: f64, adjust: bool },
}

/// 原始缺失、实际填补和输出可用性是三个独立的判断。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub value: Option<f64>,
    pub original_missing: bool,
    pub filled: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum History {
    Forward { last: Option<f64>, filled: usize },
    Difference(Difference),
    Simple(Simple),
    Weighted(Weighted),
    Exponential(Exponential),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    version: u32,
    transform: Transform,
    history: History,
}

/// 流独占的增量状态。用 serde 保存及重载，恢复时核对版本、配置与历史。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Checkpoint")]
pub struct ColumnState(Checkpoint);

// 每步仅暂存本行的标量，不复制历史队列或权重。
enum ColumnChange {
    Forward { last: Option<f64>, filled: usize },
    Difference { seasonal: Option<f64>, valid: bool },
    Average(Option<f64>),
    Exponential(Exponential),
}

const VERSION: u32 = 1;

// 普通 clone 可能把容量压到队列长度，下一次扩容会从非二次幂倍增，
// 例如三行历史再接一行会分配六个位置，超过 requirements 为四行预留的空间。
fn clone_capacity(len: usize) -> usize {
    if len == 0 { 0 } else { len.next_power_of_two() }
}

// Vec 和 VecDeque 逐行增长时，计入初始容量和向上扩容的空间。
fn storage<T>(n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    n.max(4)
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX)
        .saturating_mul(size_of::<T>())
}

fn clone_window<T: Copy>(values: &VecDeque<T>) -> VecDeque<T> {
    let mut copy = VecDeque::with_capacity(clone_capacity(values.len()));
    copy.extend(values.iter().copied());
    copy
}

fn invalid(field: &'static str, reason: &'static str) -> Error {
    Error::new("invalid_preprocess", field, "its-preprocess", reason)
}

impl Transform {
    /// 对齐显式窗宽与权重个数。未指定权重时，按从旧到新 1 到窗宽的线性权重计算。
    pub fn weighted(window: usize, weights: Option<Vec<f64>>) -> Result<Self, Error> {
        let weights = match weights {
            Some(weights) if weights.len() != window => {
                return Err(invalid("weights", "权重个数与窗口长度不匹配"));
            }
            Some(weights) => weights,
            None => {
                let mut weights = Vec::new();
                weights
                    .try_reserve_exact(window)
                    .map_err(|_| invalid("window", "无法分配窗口权重"))?;
                weights.extend((1..=window).map(|n| n as f64));
                weights
            }
        };
        Ok(Self::Weighted { weights })
    }

    /// 按给定段长计算单列的最大预热行数、运行状态字节数。计划阶段不复制权重。
    pub fn requirements(&self, rows: usize) -> Result<(usize, usize), Error> {
        self.validate()?;
        let (warmup, bytes) = match self {
            Self::ForwardFill { limit } => (limit.unwrap_or(rows), 0),
            Self::Difference {
                order,
                seasonal_periods,
            } => {
                let lag = difference::lag(*seasonal_periods);
                let levels = storage::<Option<f64>>((*order).min(rows).saturating_mul(2));
                let seasonal = storage::<Option<f64>>(lag.min(rows.saturating_sub(*order)));
                (order.saturating_add(lag), levels.saturating_add(seasonal))
            }
            Self::Simple { window } => (window - 1, Simple::default().next_bytes(*window, rows)),
            Self::Weighted { weights } => (
                weights.len().saturating_sub(1),
                Weighted::new(weights)?.next_bytes(weights, rows),
            ),
            Self::Exponential { alpha, .. } => (if *alpha == 1. { 0 } else { rows }, 0),
            Self::AutoDifference => return Err(unsupported_order()),
        };
        Ok((
            warmup.min(rows),
            size_of::<ColumnState>().saturating_add(bytes),
        ))
    }

    fn validate(&self) -> Result<(), Error> {
        match self {
            Self::Difference {
                seasonal_periods: Some(0),
                ..
            } => Err(invalid("seasonal_periods", "季节周期必须大于零")),
            Self::Simple { window: 0 } => Err(invalid("window", "窗口长度必须大于零")),
            Self::Exponential { alpha, .. } if !(*alpha > 0. && *alpha <= 1.) => {
                Err(invalid("alpha", "指数平滑系数必须在 (0,1] 内"))
            }
            _ => Ok(()),
        }
    }
}

impl TryFrom<Checkpoint> for ColumnState {
    type Error = Error;

    fn try_from(checkpoint: Checkpoint) -> Result<Self, Error> {
        if checkpoint.version != VERSION {
            return Err(invalid("version", "不支持此增量状态版本"));
        }
        checkpoint.transform.validate()?;
        let valid = match (&checkpoint.transform, &checkpoint.history) {
            (Transform::Simple { window }, History::Simple(mean)) => mean.matches(*window),
            (Transform::Weighted { weights }, History::Weighted(mean)) => mean.matches(weights),
            (Transform::Exponential { adjust, .. }, History::Exponential(mean)) => {
                mean.matches(*adjust)
            }
            (
                Transform::Difference {
                    order,
                    seasonal_periods,
                },
                History::Difference(diff),
            ) => diff.matches(*order, *seasonal_periods),
            (Transform::ForwardFill { limit }, History::Forward { last, filled }) => {
                last.is_none_or(f64::is_finite)
                    && (*filled == 0 || last.is_some() && limit.is_some_and(|n| *filled <= n))
            }
            _ => false,
        };
        if !valid {
            return Err(invalid("history", "历史状态与变换配置不符"));
        }
        Ok(Self(checkpoint))
    }
}

fn unsupported_order() -> Error {
    Error::new(
        "unsupported_preprocess",
        "order",
        "its-preprocess",
        "不支持自动定阶",
    )
}

impl ColumnState {
    /// 新工况段从空历史开始；分块边界不应重建状态。
    pub fn new(transform: Transform) -> Result<Self, Error> {
        transform.validate()?;
        let history = match &transform {
            Transform::Simple { .. } => History::Simple(Simple::default()),
            Transform::Weighted { weights } => History::Weighted(Weighted::new(weights)?),
            Transform::Exponential { .. } => History::Exponential(Exponential::default()),
            Transform::Difference { .. } => History::Difference(Difference::default()),
            Transform::AutoDifference => return Err(unsupported_order()),
            Transform::ForwardFill { .. } => History::Forward {
                last: None,
                filled: 0,
            },
        };
        Ok(Self(Checkpoint {
            version: VERSION,
            transform,
            history,
        }))
    }

    pub fn transform(&self) -> &Transform {
        &self.0.transform
    }

    /// 复制当前状态并推进一批的容量上界。旧状态由调用者另行持有，成功后才能替换。
    pub fn next_batch_bytes(&self, rows: usize) -> Result<usize, Error> {
        let bytes = match (&self.0.history, self.transform()) {
            (History::Simple(mean), Transform::Simple { window }) => mean.next_bytes(*window, rows),
            (History::Weighted(mean), Transform::Weighted { weights }) => {
                mean.next_bytes(weights, rows)
            }
            (History::Difference(diff), transform) => {
                return Ok(transform.requirements(diff.rows().saturating_add(rows))?.1);
            }
            (History::Forward { .. } | History::Exponential(_), _) => 0,
            _ => unreachable!("变换及其历史已在构造或重载时核对"),
        };
        Ok(size_of::<Self>().saturating_add(bytes))
    }

    /// 核对所属流的累计行数，并按实际容量计入状态本身、历史队列及自有权重。
    pub fn resident_bytes(&self, rows: usize) -> Result<usize, Error> {
        let history = match &self.0.history {
            History::Simple(mean) => mean.storage(rows),
            History::Weighted(mean) => mean.storage(rows),
            History::Difference(diff) => diff.storage(rows),
            History::Forward { last, filled } => (last.is_none() || *filled < rows).then_some(0),
            History::Exponential(mean) => {
                (rows > 0 || *mean == Exponential::default()).then_some(0)
            }
        }
        .ok_or_else(|| invalid("rows", "历史状态与累计行数不符"))?;
        let weights = match self.transform() {
            Transform::Weighted { weights } => weights.capacity() * size_of::<f64>(),
            _ => 0,
        };
        Ok(size_of::<Self>() + history + weights)
    }

    /// 返回截至当前行的实际有效长度及损失行数，包含前面已处理的分块。
    pub fn difference_info(&self, column: &str) -> Option<DifferenceInfo> {
        match (self.transform(), &self.0.history) {
            (
                Transform::Difference {
                    order,
                    seasonal_periods,
                },
                History::Difference(diff),
            ) => Some(diff.info(column, *order, *seasonal_periods)),
            _ => None,
        }
    }

    /// `None` 表示未观测，非有限值不是缺失标记。
    pub fn update(&mut self, value: Option<f64>) -> Result<Point, Error> {
        if value.is_some_and(|v| !v.is_finite()) {
            return Err(invalid("value", "观测值不是有限数"));
        }
        let (output, change) = self.prepare(value)?;
        self.commit(change);
        Ok(Point {
            value: output,
            original_missing: value.is_none(),
            filled: value.is_none() && output.is_some(),
        })
    }

    // 清洗内部还要传递前一步产生的浮点缺失；独立增量入口仍只接受有限观测和 null。
    fn prepare(&mut self, value: Option<f64>) -> Result<(Option<f64>, ColumnChange), Error> {
        Ok(match (&self.0.transform, &mut self.0.history) {
            (Transform::Simple { window }, History::Simple(mean)) => {
                (mean.prepare(value, *window)?, ColumnChange::Average(value))
            }
            (Transform::Weighted { weights }, History::Weighted(mean)) => {
                (mean.prepare(value, weights)?, ColumnChange::Average(value))
            }
            (Transform::Exponential { alpha, adjust }, History::Exponential(mean)) => {
                let mut next = mean.clone();
                (
                    next.update(value, *alpha, *adjust)?,
                    ColumnChange::Exponential(next),
                )
            }
            (
                Transform::Difference {
                    order,
                    seasonal_periods,
                },
                History::Difference(diff),
            ) => {
                let (output, seasonal) = diff.prepare(value, *order, *seasonal_periods)?;
                (
                    output,
                    ColumnChange::Difference {
                        seasonal,
                        valid: output.is_some(),
                    },
                )
            }
            (Transform::ForwardFill { limit }, History::Forward { last, filled }) => {
                let (mut last, mut filled) = (*last, *filled);
                let output = impute::forward(&mut last, &mut filled, *limit, value);
                (output, ColumnChange::Forward { last, filled })
            }
            _ => unreachable!("构造和重载时已验证变换与历史匹配"),
        })
    }

    fn commit(&mut self, change: ColumnChange) {
        match (&self.0.transform, &mut self.0.history, change) {
            (Transform::Simple { window }, History::Simple(mean), ColumnChange::Average(value)) => {
                mean.commit(value, *window)
            }
            (
                Transform::Weighted { weights },
                History::Weighted(mean),
                ColumnChange::Average(value),
            ) => mean.commit(value, weights.len()),
            (_, History::Exponential(mean), ColumnChange::Exponential(next)) => *mean = next,
            (
                Transform::Difference {
                    order,
                    seasonal_periods,
                },
                History::Difference(diff),
                ColumnChange::Difference { seasonal, valid },
            ) => diff.commit(*order, *seasonal_periods, seasonal, valid),
            (_, history @ History::Forward { .. }, ColumnChange::Forward { last, filled }) => {
                *history = History::Forward { last, filled }
            }
            _ => unreachable!("每步只提交自身试算的结果"),
        }
    }

    fn discard(&mut self) {
        match (&self.0.transform, &mut self.0.history) {
            (_, History::Simple(mean)) => mean.discard(),
            (Transform::Difference { order, .. }, History::Difference(diff)) => {
                diff.discard(*order)
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resumed_window_stays_within_the_planned_capacity() {
        let transform = Transform::weighted(5, None).unwrap();
        let mut state = ColumnState::new(transform.clone()).unwrap();
        for _ in 0..3 {
            state.update(Some(1.)).unwrap();
        }
        let mut next = state.clone();
        next.update(Some(1.)).unwrap();
        assert!(next.resident_bytes(4).unwrap() <= transform.requirements(4).unwrap().1);
    }

    #[test]
    fn moving_history_cannot_exceed_rows_but_can_restart_after_a_gap() {
        for transform in [
            Transform::Simple { window: 4 },
            Transform::weighted(4, None).unwrap(),
        ] {
            let mut state = ColumnState::new(transform).unwrap();
            let initial = state.resident_bytes(0).unwrap();
            state.update(Some(1.)).unwrap();
            state.update(Some(2.)).unwrap();
            assert_eq!(state.resident_bytes(1).unwrap_err().field, "rows");
            let allocated = state.resident_bytes(2).unwrap();
            assert!(allocated >= initial + 2 * size_of::<f64>());
            let encoded = serde_json::to_vec(&state).unwrap();
            let restored: ColumnState = serde_json::from_slice(&encoded).unwrap();
            assert_eq!(restored.resident_bytes(1).unwrap_err().field, "rows");
            assert!(restored.resident_bytes(2).unwrap() >= initial + 2 * size_of::<f64>());
            state.update(None).unwrap();
            assert_eq!(state.resident_bytes(3).unwrap(), allocated);
            assert_eq!(state.update(Some(4.)).unwrap().value, None);
        }
    }
}
