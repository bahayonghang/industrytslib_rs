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
            Self::Linear if rank.fract() < 0.5 => lo + (hi - lo) * rank.fract(),
            Self::Linear => hi - (hi - lo) * (1. - rank.fract()),
            Self::Equiprobable => {
                sorted[((q * sorted.len() as f64).ceil() as usize).saturating_sub(1)]
            }
        }
    }
}

/// 队列按时间淘汰，另存有效样本的有序视图，避免逐窗分配、排序。
pub(crate) struct Window {
    width: usize,
    quantile: f64,
    method: Interpolation,
    queue: VecDeque<Option<f64>>,
    sorted: Vec<f64>,
}

impl Window {
    pub fn new(width: usize, quantile: f64, method: Interpolation) -> Self {
        Self {
            width,
            quantile,
            method,
            queue: VecDeque::new(),
            sorted: Vec::new(),
        }
    }

    pub fn push(&mut self, value: Option<f64>) -> Option<f64> {
        if self.queue.len() == self.width
            && let Some(Some(old)) = self.queue.pop_front()
        {
            let index = self.sorted.binary_search_by(|x| x.total_cmp(&old)).unwrap();
            self.sorted.remove(index);
        }
        self.queue.push_back(value);
        if let Some(v) = value {
            let index = self.sorted.partition_point(|x| x.total_cmp(&v).is_lt());
            self.sorted.insert(index, v);
        }
        if self.sorted.len() != self.width {
            return None;
        }
        Some(self.method.quantile(&self.sorted, self.quantile))
    }
}
