use crate::{Interpolation, invalid};
use its_core::{Error, RunContext};

// 4.0.1 用 NumPy 的分组求和计算均值和总体方差。归约顺序会改变零方差判定。
fn pairwise(values: &[f64]) -> f64 {
    if values.len() < 8 {
        return values.iter().sum();
    }
    if values.len() > 128 {
        let mid = (values.len() / 2) & !7;
        return pairwise(&values[..mid]) + pairwise(&values[mid..]);
    }
    let (blocks, tail) = values.as_chunks::<8>();
    let mut sums = blocks[0];
    for block in &blocks[1..] {
        for (sum, value) in sums.iter_mut().zip(block) {
            *sum += value;
        }
    }
    let [a, b, c, d, e, f, g, h] = sums;
    let total = ((a + b) + (c + d)) + ((e + f) + (g + h));
    tail.iter().fold(total, |sum, x| sum + x)
}

fn mean(values: &[f64]) -> f64 {
    values.chunks(8192).map(pairwise).sum::<f64>() / values.len() as f64
}

#[derive(Debug)]
pub struct Detection {
    /// 对应清洗计划中的步骤下标，从零开始。
    pub step: usize,
    pub flags: Vec<bool>,
    pub scores: Vec<f64>,
}

impl Detection {
    fn empty(step: usize, count: usize) -> Self {
        Self {
            step,
            flags: vec![false; count],
            scores: vec![0.; count],
        }
    }

    // 分数写回前复用这块空间，不为压紧后的观测另建整列。
    fn observations(&mut self, values: &[Option<f64>]) -> &mut [f64] {
        let mut n = 0;
        for &x in values.iter().flatten().filter(|x| x.is_finite()) {
            self.scores[n] = x;
            n += 1;
        }
        &mut self.scores[..n]
    }

    pub(crate) fn iqr(
        ctx: &RunContext,
        step: usize,
        values: &[Option<f64>],
        factor: f64,
    ) -> Result<Self, Error> {
        let mut result = Self::empty(step, values.len());
        let valid = result.observations(values);
        if valid.len() < 4 {
            valid.fill(0.);
            return Ok(result);
        }
        ctx.check()?;
        valid.sort_unstable_by(f64::total_cmp);
        let q1 = Interpolation::Linear.quantile(valid, 0.25);
        let q3 = Interpolation::Linear.quantile(valid, 0.75);
        valid.fill(0.);
        let span = q3 - q1;
        if span == 0. {
            return Ok(result);
        }
        let lower = q1 - factor * span;
        let upper = q3 + factor * span;
        if !lower.is_finite() || !upper.is_finite() {
            return Err(invalid("iqr", "四分位围栏溢出"));
        }
        for (i, &value) in values.iter().enumerate() {
            if i.is_multiple_of(1024) {
                ctx.check()?;
            }
            if let Some(v) = value
                && (v < lower || v > upper)
            {
                result.flags[i] = true;
                result.scores[i] = (lower - v).max(v - upper) / span;
                if !result.scores[i].is_finite() {
                    return Err(invalid("iqr", "异常分数溢出"));
                }
            }
        }
        Ok(result)
    }

    pub(crate) fn zscore(
        ctx: &RunContext,
        step: usize,
        values: &[Option<f64>],
        threshold: f64,
    ) -> Result<Self, Error> {
        let mut result = Self::empty(step, values.len());
        let valid = result.observations(values);
        if valid.len() < 2 {
            valid.fill(0.);
            return Ok(result);
        }
        ctx.check()?;
        let center = mean(valid);
        for x in &mut *valid {
            *x = (*x - center).powi(2);
        }
        ctx.check()?;
        let std = mean(valid).sqrt();
        if !std.is_finite() {
            return Err(invalid("zscore", "总体标准差溢出"));
        }
        if std == 0. {
            valid.fill(0.);
            return Ok(result);
        }
        for (i, &value) in values.iter().enumerate() {
            if i.is_multiple_of(1024) {
                ctx.check()?;
            }
            let score = (value.unwrap_or(f64::NAN) - center).abs() / std;
            result.scores[i] = score;
            result.flags[i] = score > threshold;
        }
        Ok(result)
    }
}
