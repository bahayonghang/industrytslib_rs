use crate::invalid;
use its_core::{Error, RunContext};

/// 上游转成浮点数组，空值与 NaN 在此类平滑中都用 NaN 输出。
fn as_float(value: &Option<f64>) -> f64 {
    value.unwrap_or(f64::NAN)
}

pub(crate) fn gaussian(
    ctx: &RunContext,
    mut values: Vec<Option<f64>>,
    bandwidth: f64,
) -> Result<Vec<Option<f64>>, Error> {
    if values
        .iter()
        .filter(|x| as_float(x).is_finite())
        .take(3)
        .count()
        < 3
        && values.iter().any(|x| as_float(x).is_nan())
    {
        for value in &mut values {
            value.get_or_insert(f64::NAN);
        }
        return Ok(values);
    }
    // 每个距离只算一次指数。浮点权重已为零时更远的点不再参与求和。
    let kernel: Vec<_> = (0..values.len())
        .map(|d| (-0.5 * (d as f64 / bandwidth).powi(2)).exp())
        .take_while(|w| *w > 0.)
        .collect();
    let mut output = Vec::with_capacity(values.len());
    for (i, sample) in values.iter().enumerate() {
        ctx.check()?;
        if as_float(sample).is_nan() {
            output.push(Some(f64::NAN));
            continue;
        }
        let start = i.saturating_sub(kernel.len() - 1);
        let end = (i + kernel.len()).min(values.len());
        let mut total = 0.;
        let mut weighted = 0.;
        for (offset, value) in values[start..end].iter().enumerate() {
            if let Some(v) = value.filter(|v| v.is_finite()) {
                let w = kernel[i.abs_diff(start + offset)];
                weighted += w * v;
                total += w;
            }
        }
        let smoothed = weighted / total;
        if !smoothed.is_finite() {
            return Err(invalid("gaussian", "高斯平滑结果溢出"));
        }
        output.push(Some(smoothed));
    }
    Ok(output)
}

pub(crate) fn loess(
    ctx: &RunContext,
    values: &[Option<f64>],
    frac: f64,
    filled: &mut [bool],
) -> Result<Vec<Option<f64>>, Error> {
    let half = ((frac * values.len() as f64) as usize).max(5) / 2;
    let mut output = Vec::with_capacity(values.len());
    for (i, value) in values.iter().enumerate() {
        ctx.check()?;
        let start = i.saturating_sub(half);
        let end = (i + half + 1).min(values.len());
        let valid = values[start..end]
            .iter()
            .enumerate()
            .filter_map(|(offset, sample)| {
                sample
                    .filter(|v| v.is_finite())
                    .map(|v| (i.abs_diff(start + offset), v))
            });
        let mut edges = valid.clone();
        let smoothed =
            if let (Some((left, first)), Some((right, _))) = (edges.next(), edges.next_back()) {
                let radius = left.max(right) as f64;
                let mut total = 0.;
                let mut weighted = 0.;
                for (d, v) in valid {
                    let weight = (1. - (d as f64 / radius).powi(3)).powi(3);
                    weighted += weight * v;
                    total += weight;
                }
                if total == 0. { first } else { weighted / total }
            } else {
                // 简化算法明确约定：不足两点时保留当前值，当前也缺失则置零。
                value.filter(|v| v.is_finite()).unwrap_or(0.)
            };
        if !smoothed.is_finite() {
            return Err(invalid("loess", "局部平滑结果溢出"));
        }
        filled[i] |= as_float(value).is_nan();
        output.push(Some(smoothed));
    }
    Ok(output)
}
