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

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Simple {
    values: VecDeque<f64>,
    // 只保存原始窗口。重载后用它重建和，不信任外部提供的中间统计量。
    #[serde(skip)]
    parts: Vec<f64>,
    #[serde(skip)]
    blocks: i128,
    // 清洗中的 NaN 占据窗口位置，但不能进入可逆累加器。
    #[serde(skip)]
    nan_count: usize,
}

impl Clone for Simple {
    fn clone(&self) -> Self {
        let mut parts = Vec::with_capacity(crate::clone_capacity(self.parts.len()));
        parts.extend_from_slice(&self.parts);
        Self {
            values: crate::clone_window(&self.values),
            parts,
            blocks: self.blocks,
            nan_count: self.nan_count,
        }
    }
}

impl PartialEq for Simple {
    fn eq(&self, other: &Self) -> bool {
        self.values == other.values
    }
}

impl Simple {
    pub(super) fn next_bytes(&self, window: usize, rows: usize) -> usize {
        if window == 1 {
            return 0;
        }
        let values = self.values.len().saturating_add(rows).min(window - 1);
        // 重载后首次更新须从原始窗口重建和。每行至多新增两个不重叠的二进制分量。
        let current = if self.parts.is_empty() && self.nan_count == 0 {
            self.values.len()
        } else {
            self.parts.len()
        };
        let parts = current.saturating_add(rows.saturating_mul(2)).min(2099);
        crate::storage::<f64>(values).saturating_add(crate::storage::<f64>(parts))
    }

    pub(super) fn storage(&self, rows: usize) -> Option<usize> {
        // 空值会截断连续窗口，队列长度只能给出累计行数的下界。
        (self.values.len() <= rows)
            .then_some((self.values.capacity() + self.parts.capacity()) * size_of::<f64>())
    }

    pub(super) fn matches(&self, window: usize) -> bool {
        self.values.len() < window && self.values.iter().all(|v| v.is_finite())
    }

    // 用整数单独保留 2^1023 的倍数。中间和可能溢出，即使完整窗口的和很小。
    const BLOCK: f64 = f64::from_bits(2046 << 52);

    // FastTwoSum：按绝对值从小到大合并，不把不同数量级的余量再挤进同一个 f64。
    // 因而加入相反数能精确移除旧观测，累加工作量受浮点指数范围限制。
    fn add(parts: &mut Vec<f64>, blocks: &mut i128, mut value: f64) {
        if value.abs() >= Self::BLOCK {
            *blocks += value.signum() as i128;
            value -= value.signum() * Self::BLOCK;
        }
        let mut kept = 0;
        for i in 0..parts.len() {
            let mut other = parts[i];
            if value.abs() < other.abs() {
                std::mem::swap(&mut value, &mut other);
            }
            let high = value + other;
            let low = other - (high - value);
            if low != 0. {
                parts[kept] = low;
                kept += 1;
            }
            value = high;
        }
        // 高位余量保持在半块以内；和下一项相加时不会溢出。
        if value.abs() >= Self::BLOCK / 2. {
            *blocks += value.signum() as i128;
            value -= value.signum() * Self::BLOCK;
        }
        parts.truncate(kept);
        if value != 0. || kept == 0 {
            parts.push(value);
        }
    }

    fn total(&self) -> f64 {
        let mut parts = self.parts.iter().rev().copied();
        let mut sum = parts.next().unwrap();
        while let Some(term) = parts.next() {
            let next = sum + term;
            let tail = term - (next - sum);
            sum = next;
            if tail != 0. {
                // 正好落在两个相邻浮点数的中点时，更低位的同号余量决定舍入方向。
                if parts
                    .next()
                    .is_some_and(|v| v.is_sign_positive() == tail.is_sign_positive())
                {
                    let step = 2. * tail;
                    if (sum + step) - sum == step {
                        sum += step;
                    }
                }
                break;
            }
        }
        if self.blocks == 0 {
            sum
        } else {
            (self.blocks as f64 * (Self::BLOCK / 2.) + sum / 2.) * 2.
        }
    }

    // 试算只改累加器，提交前保留原始窗口。拒绝后与重载一样按需重建。
    pub(super) fn discard(&mut self) {
        self.parts.clear();
        self.blocks = 0;
        self.nan_count = 0;
    }

    pub(super) fn prepare(
        &mut self,
        value: Option<f64>,
        window: usize,
    ) -> Result<Option<f64>, Error> {
        let Some(value) = value else {
            return Ok(None);
        };
        if window == 1 {
            return Ok(Some(value));
        }
        if self.parts.is_empty() && self.nan_count == 0 {
            for &x in &self.values {
                if x.is_nan() {
                    self.nan_count += 1;
                } else {
                    Self::add(&mut self.parts, &mut self.blocks, x);
                }
            }
        }
        if value.is_nan() {
            self.nan_count += 1;
        } else {
            Self::add(&mut self.parts, &mut self.blocks, value);
        }
        if self.values.len() + 1 < window {
            return Ok(None);
        }
        if self.nan_count > 0 {
            return Ok(Some(f64::NAN));
        }
        Ok(Some(
            finite(self.total()).inspect_err(|_| self.discard())? / window as f64,
        ))
    }

    pub(super) fn commit(&mut self, value: Option<f64>, window: usize) {
        let Some(value) = value else {
            self.values.clear();
            self.discard();
            return;
        };
        if window == 1 {
            return;
        }
        if self.values.len() + 1 == window {
            let expired = self.values.pop_front().unwrap();
            if expired.is_nan() {
                self.nan_count -= 1;
            } else {
                Self::add(&mut self.parts, &mut self.blocks, -expired);
            }
        }
        self.values.push_back(value);
    }
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Weighted {
    values: VecDeque<f64>,
    total_weight: f64,
}

impl Clone for Weighted {
    fn clone(&self) -> Self {
        Self {
            values: crate::clone_window(&self.values),
            total_weight: self.total_weight,
        }
    }
}

impl Weighted {
    pub(super) fn next_bytes(&self, weights: &[f64], rows: usize) -> usize {
        let values = self
            .values
            .len()
            .saturating_add(rows)
            .min(weights.len() - 1);
        crate::storage::<f64>(values).saturating_add(size_of_val(weights))
    }

    pub(super) fn storage(&self, rows: usize) -> Option<usize> {
        (self.values.len() <= rows).then_some(self.values.capacity() * size_of::<f64>())
    }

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

    pub(super) fn prepare(
        &self,
        value: Option<f64>,
        weights: &[f64],
    ) -> Result<Option<f64>, Error> {
        let Some(value) = value else {
            return Ok(None);
        };
        if weights.len() == 1 {
            return Ok(Some(value));
        }
        let result = if self.values.len() + 1 == weights.len() {
            let mean: f64 = self
                .values
                .iter()
                .copied()
                .chain([value])
                .zip(weights)
                .map(|(x, w)| x * (w / self.total_weight))
                .sum();
            if !mean.is_nan() || !(value.is_nan() || self.values.iter().any(|x| x.is_nan())) {
                finite(mean)?;
            }
            Some(mean)
        } else {
            None
        };
        Ok(result)
    }

    pub(super) fn commit(&mut self, value: Option<f64>, window: usize) {
        let Some(value) = value else {
            self.values.clear();
            return;
        };
        if window == 1 {
            return;
        }
        if self.values.len() + 1 == window {
            self.values.pop_front();
        }
        self.values.push_back(value);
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
        if mean.is_nan() || value.is_nan() {
            self.mean = Some(f64::NAN);
        } else if mean != value {
            self.mean = Some(finite((old * mean + new * value) / total)?);
        }
        self.weight = if adjust { total } else { 1. };
        Ok(self.mean)
    }
}
