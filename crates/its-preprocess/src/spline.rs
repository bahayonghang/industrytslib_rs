//! Paul Dierckx 的 FITPACK 拟合。评估用 de Boor 递推，区间外延伸首末多项式，
//! 不能使用会将坐标截到端点的 splinefit::evaluate。

use crate::invalid;
use its_core::{Error, RunContext};
use splinefit::{LinearSplineFit1D, SplineCurveFit};

// splinefit 0.4.1 的 curfit / 一维 concur：输入、权重、节点、系数、整数表、
// FITPACK 工作区和转换曲线时仍存活的临时向量。库内工作区长度按 i32 传递。
pub(crate) fn workspace(rows: usize, degree: usize) -> Result<usize, Error> {
    if rows <= degree {
        return Ok(0);
    }
    let nest = if degree == 1 {
        rows + 2
    } else {
        rows.saturating_mul(degree).saturating_add(1)
    };
    let work = rows
        .saturating_mul(degree + 1)
        .saturating_add(nest.saturating_mul(7 + 3 * degree));
    if work > i32::MAX as usize {
        return Err(invalid("spline", "样条工作区超出长度上限"));
    }
    let extra = if degree == 1 {
        2 * rows + 3 * nest + 8
    } else {
        0
    };
    let floats = work + 3 * rows + 4 * nest + extra;
    Ok(floats
        .saturating_mul(size_of::<f64>())
        .saturating_add(nest * size_of::<i32>()))
}

struct Curve {
    knots: Vec<f64>,
    coefficients: Vec<f64>,
}

impl Curve {
    fn fit(
        x: Vec<f64>,
        y: Vec<f64>,
        degree: usize,
        smoothing: Option<f64>,
    ) -> splinefit::Result<Self> {
        // SciPy 的 s 是残差平方和，未指定时等于有效点数。
        let rms = smoothing.map_or(1., |s| (s / x.len() as f64).sqrt());
        match degree {
            // 一阶零残差的系数就是观测值，仅将两端节点各重复一次。
            1 if rms == 0. => {
                let mut knots = Vec::with_capacity(x.len() + 2);
                knots.push(x[0]);
                knots.extend_from_slice(&x);
                knots.push(x[x.len() - 1]);
                Ok(Self {
                    knots,
                    coefficients: y,
                })
            }
            // 一阶标量构造器只分配 m+1 个节点，改用同一 FITPACK 的一维参数曲线，允许 m+2 节点。
            1 => {
                let curve = LinearSplineFit1D::new(x, y)?.smoothing_spline(rms)?;
                Ok(Self {
                    knots: curve.t,
                    coefficients: curve.c,
                })
            }
            2 => Self::scalar::<2>(x, y, rms),
            3 => Self::scalar::<3>(x, y, rms),
            4 => Self::scalar::<4>(x, y, rms),
            5 => Self::scalar::<5>(x, y, rms),
            _ => unreachable!("计划已验证阶数"),
        }
    }

    fn scalar<const K: usize>(x: Vec<f64>, y: Vec<f64>, rms: f64) -> splinefit::Result<Self> {
        let curve = SplineCurveFit::<K>::new(x, y).smoothing_spline(rms)?;
        Ok(Self {
            knots: curve.t,
            coefficients: curve.c,
        })
    }

    fn at(&self, x: f64, span: &mut usize, degree: usize) -> Result<f64, Error> {
        let t = &self.knots;
        while *span + 1 < self.coefficients.len() && x >= t[*span + 1] {
            *span += 1;
        }
        let start = *span - degree;
        let mut work = [0.; 6];
        work[..=degree].copy_from_slice(&self.coefficients[start..=*span]);
        for r in 1..=degree {
            for j in (r..=degree).rev() {
                let i = start + j;
                let a = (x - t[i]) / (t[i + degree + 1 - r] - t[i]);
                work[j] = (1. - a) * work[j - 1] + a * work[j];
            }
        }
        if !work[degree].is_finite() {
            return Err(invalid("spline", "样条计算结果非有限"));
        }
        Ok(work[degree])
    }
}

pub(crate) fn apply(
    ctx: &RunContext,
    values: &mut [Option<f64>],
    times: Option<&[i64]>,
    degree: usize,
    smoothing: Option<f64>,
    mut filled: Option<&mut [bool]>,
) -> Result<(), Error> {
    let impute = filled.is_some();
    if !impute {
        for value in values.iter_mut() {
            value.get_or_insert(f64::NAN);
        }
    }
    let count = values.iter().flatten().filter(|v| v.is_finite()).count();
    if count <= degree || impute && count == values.len() {
        return Ok(());
    }
    // 跨度很大时以区间中点为原点，使两端都能利用 f64 的精确整数范围。
    let axis = times.map(|t| (t, t[0].midpoint(t[t.len() - 1])));
    let coordinate = |i: usize| match axis {
        Some((t, origin)) => crate::impute::offset(t[i], origin),
        None => Ok(i as f64),
    };
    let mut x = Vec::with_capacity(count);
    let mut y = Vec::with_capacity(count);
    for (i, value) in values.iter().enumerate() {
        let tick = coordinate(i)?;
        if let Some(v) = value.filter(|v| v.is_finite()) {
            x.push(tick);
            y.push(v);
        }
    }
    ctx.check()?;
    let curve = Curve::fit(x, y, degree, smoothing).map_err(|e| {
        Error::new(
            "invalid_preprocess",
            "spline",
            "its-preprocess",
            format!("样条拟合失败：{e}"),
        )
    })?;
    let mut span = degree;
    for (i, value) in values.iter_mut().enumerate() {
        if i.is_multiple_of(1024) {
            ctx.check()?;
        }
        if value.is_none_or(f64::is_nan) == impute {
            *value = Some(curve.at(coordinate(i)?, &mut span, degree)?);
            if let Some(mask) = &mut filled {
                mask[i] = true;
            }
        }
    }
    Ok(())
}
