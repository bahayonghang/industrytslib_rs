use crate::invalid;
use its_core::Error;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

fn finite(x: f64) -> Result<f64, Error> {
    if !x.is_finite() {
        return Err(invalid("average", "移动平均溢出"));
    }
    Ok(x)
}

// 用补偿和保留小量，避免大值离开窗口后仍影响后续均值。
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Sum {
    total: f64,
    correction: f64,
}

impl Sum {
    fn add(&mut self, value: f64) -> Result<(), Error> {
        let next = finite(self.total + value)?;
        let error = if self.total.abs() >= value.abs() {
            (self.total - next) + value
        } else {
            (value - next) + self.total
        };
        self.correction = finite(self.correction + error)?;
        self.total = next;
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Simple {
    // 新值累计入栈；旧栈顶是仍在窗内那一段的和。出窗只弹栈，不减去大数。
    incoming: Vec<f64>,
    sum: Sum,
    outgoing: Vec<Sum>,
}

impl Simple {
    pub(super) fn matches(&self, window: usize) -> bool {
        self.incoming.len() + self.outgoing.len() < window
            && self.incoming.iter().all(|v| v.is_finite())
            && self
                .outgoing
                .iter()
                .chain([&self.sum])
                .all(|v| v.total.is_finite() && v.correction.is_finite())
    }

    pub(super) fn update(
        &mut self,
        value: Option<f64>,
        window: usize,
    ) -> Result<Option<f64>, Error> {
        let Some(value) = value else {
            // 只输出完整窗口。有缺失时，之前的值不再属于任何可用窗口。
            self.incoming.clear();
            self.outgoing.clear();
            self.sum = Sum::default();
            return Ok(None);
        };
        if window == 1 {
            return Ok(Some(value));
        }
        let full = self.incoming.len() + self.outgoing.len() + 1 == window;
        if full && self.outgoing.is_empty() {
            // 每个观测至多转移一次；各后缀独立于已移出的前缀。
            let mut suffix = Sum::default();
            for &x in self.incoming.iter().rev() {
                if let Err(err) = suffix.add(x) {
                    self.outgoing.clear();
                    return Err(err);
                }
                self.outgoing.push(suffix);
            }
            self.incoming.clear();
            self.sum = Sum::default();
        }
        let mut sum = self.sum;
        sum.add(value)?;
        let result = if let Some(mut combined) = self.outgoing.last().copied().filter(|_| full) {
            combined.add(sum.total)?;
            combined.add(sum.correction)?;
            let mean = finite(combined.total + combined.correction)? / window as f64;
            self.outgoing.pop();
            Some(mean)
        } else {
            None
        };
        self.incoming.push(value);
        self.sum = sum;
        Ok(result)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Weighted {
    values: VecDeque<f64>,
    total_weight: f64,
}

impl Weighted {
    pub(super) fn new(weights: &[f64]) -> Result<Self, Error> {
        let total_weight: f64 = weights.iter().sum();
        if !total_weight.is_finite() || total_weight <= 0. || weights.iter().any(|w| *w < 0.) {
            return Err(invalid("weights", "权重必须非负且总和为有限正数"));
        }
        Ok(Self {
            values: VecDeque::new(),
            total_weight,
        })
    }

    pub(super) fn matches(&self, weights: &[f64]) -> bool {
        self.values.len() < weights.len()
            && self.values.iter().all(|v| v.is_finite())
            && Self::new(weights).is_ok_and(|w| self.total_weight == w.total_weight)
    }

    pub(super) fn update(
        &mut self,
        value: Option<f64>,
        weights: &[f64],
    ) -> Result<Option<f64>, Error> {
        let Some(value) = value else {
            self.values.clear();
            return Ok(None);
        };
        if weights.len() == 1 {
            return Ok(Some(value));
        }
        let result = if self.values.len() + 1 == weights.len() {
            let mean = self
                .values
                .iter()
                .copied()
                .chain([value])
                .zip(weights)
                .map(|(x, w)| x * (w / self.total_weight))
                .sum();
            let mean = finite(mean)?;
            self.values.pop_front();
            Some(mean)
        } else {
            None
        };
        self.values.push_back(value);
        Ok(result)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Exponential {
    mean: Option<f64>,
    weight: f64,
}

impl Exponential {
    pub(super) fn matches(&self, adjust: bool) -> bool {
        self.mean.is_none_or(f64::is_finite)
            && self.weight.is_finite()
            && self.weight >= 0.
            && (self.mean.is_some() || self.weight == 0.)
            && (adjust || self.weight <= 1.)
    }

    pub(super) fn update(
        &mut self,
        value: Option<f64>,
        alpha: f64,
        adjust: bool,
    ) -> Result<Option<f64>, Error> {
        // 间隔按绝对采样位置衰减，缺失行本身不产生输出。
        let old = self.weight * (1. - alpha);
        let Some(value) = value else {
            self.weight = old;
            return Ok(None);
        };
        let Some(mean) = self.mean else {
            self.weight = 1.;
            self.mean = Some(value);
            return Ok(self.mean);
        };
        let new = if adjust { 1. } else { alpha };
        let total = old + new;
        if mean != value {
            self.mean = Some(finite((old * mean + new * value) / total)?);
        }
        self.weight = if adjust { total } else { 1. };
        Ok(self.mean)
    }
}
