use crate::Interpolation;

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

    pub(crate) fn iqr(step: usize, values: &[Option<f64>], factor: f64) -> Self {
        let mut result = Self::empty(step, values.len());
        let mut valid: Vec<_> = values
            .iter()
            .flatten()
            .copied()
            .filter(|x| x.is_finite())
            .collect();
        if valid.len() < 4 {
            return result;
        }
        valid.sort_unstable_by(f64::total_cmp);
        let q1 = Interpolation::Linear.quantile(&valid, 0.25);
        let q3 = Interpolation::Linear.quantile(&valid, 0.75);
        let span = q3 - q1;
        if span == 0. {
            return result;
        }
        let lower = q1 - factor * span;
        let upper = q3 + factor * span;
        for (i, &value) in values.iter().enumerate() {
            if let Some(v) = value
                && (v < lower || v > upper)
            {
                result.flags[i] = true;
                result.scores[i] = (lower - v).max(v - upper) / span;
            }
        }
        result
    }

    pub(crate) fn zscore(step: usize, values: &[Option<f64>], threshold: f64) -> Self {
        let mut result = Self::empty(step, values.len());
        let valid = values.iter().flatten().copied().filter(|x| x.is_finite());
        let n = valid.clone().count();
        if n < 2 {
            return result;
        }
        // 总体标准差，分母为有效点数而不是样本自由度。
        let mean = valid.clone().sum::<f64>() / n as f64;
        let std = (valid.map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
        if std == 0. {
            return result;
        }
        for (i, &value) in values.iter().enumerate() {
            let score = (value.unwrap_or(f64::NAN) - mean).abs() / std;
            result.scores[i] = score;
            result.flags[i] = score > threshold;
        }
        result
    }
}
