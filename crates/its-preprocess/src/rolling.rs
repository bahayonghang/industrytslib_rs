use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// 依照 4.0.1 调用的 Polars 分位规则。等概率法以累计样本数为秩。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Interpolation {
    Linear,
    Lower,
    Higher,
    Nearest,
    Midpoint,
    Equiprobable,
}

impl Interpolation {
    pub(crate) fn quantile(self, sorted: &[f64], q: f64) -> f64 {
        let rank = q * (sorted.len() - 1) as f64;
        let lo = sorted[rank.floor() as usize];
        let hi = sorted[rank.ceil() as usize];
        match self {
            Self::Lower => lo,
            Self::Higher => hi,
            Self::Nearest => sorted[rank.round() as usize],
            Self::Midpoint => lo.midpoint(hi),
            Self::Linear => interpolate(lo, hi, rank.fract()),
            Self::Equiprobable => {
                sorted[((q * sorted.len() as f64).ceil() as usize).saturating_sub(1)]
            }
        }
    }
}

/// 异号端点的差可能超出浮点范围，改为分别缩放后相加。
pub(crate) fn interpolate(lo: f64, hi: f64, fraction: f64) -> f64 {
    if lo.is_sign_negative() != hi.is_sign_negative() {
        lo * (1. - fraction) + hi * fraction
    } else if fraction < 0.5 {
        lo + (hi - lo) * fraction
    } else {
        hi - (hi - lo) * (1. - fraction)
    }
}

/// 队列按时间淘汰，另存有效样本的有序视图，避免逐窗分配、排序。
pub(crate) struct Window {
    width: usize,
    quantile: f64,
    method: Interpolation,
    queue: VecDeque<Option<f64>>,
    sorted: Vec<f64>,
    pending: Option<f64>,
}

impl Window {
    pub fn new(width: usize, quantile: f64, method: Interpolation) -> Self {
        Self {
            width,
            quantile,
            method,
            queue: VecDeque::new(),
            sorted: Vec::new(),
            pending: None,
        }
    }

    fn replace_sorted(&mut self, old: Option<f64>, new: Option<f64>) {
        if let Some(old) = old {
            let index = self.sorted.binary_search_by(|x| x.total_cmp(&old)).unwrap();
            self.sorted.remove(index);
        }
        if let Some(v) = new {
            let index = self.sorted.partition_point(|x| x.total_cmp(&v).is_lt());
            self.sorted.insert(index, v);
        }
    }

    fn expired(&self) -> Option<f64> {
        if self.queue.len() == self.width {
            self.queue[0]
        } else {
            None
        }
    }

    // 试算只更新有序视图，保留队首，供后续步骤拒绝本行时还原。
    pub fn prepare(&mut self, value: Option<f64>) -> Option<f64> {
        // Polars 将所有 NaN 排在有限值之后。入队前统一表示，保证淘汰时使用同一排序键。
        self.pending = value.map(|x| if x.is_nan() { f64::NAN } else { x });
        self.replace_sorted(self.expired(), self.pending);
        if self.sorted.len() != self.width {
            return None;
        }
        Some(self.method.quantile(&self.sorted, self.quantile))
    }

    pub fn commit(&mut self) {
        if self.queue.len() == self.width {
            self.queue.pop_front();
        }
        self.queue.push_back(self.pending.take());
    }

    pub fn discard(&mut self) {
        self.replace_sorted(self.pending, self.expired());
        self.pending = None;
    }
}
