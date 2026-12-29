use crate::invalid;
use its_core::{Error, RunContext};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Boundary {
    Interp,
    Mirror,
    Nearest,
    Constant,
    Wrap,
}

/// 对等距样本作离散正交多项式投影。以窗口中心为原点时，三项递推的同阶系数为零。
/// 中心滤波权重一列只需算一次；边界插值则在首、尾完整窗口上分别投影。
struct Filter {
    basis: Vec<Vec<f64>>,
    weights: Vec<f64>,
}

impl Filter {
    fn new(ctx: &RunContext, width: usize, order: usize) -> Result<Self, Error> {
        let half = width / 2;
        let mut basis = Vec::with_capacity(order + 1);
        basis.push(vec![1. / (width as f64).sqrt(); width]);
        let mut previous_norm = 0.;
        for k in 1..=order {
            ctx.check()?;
            let mut next = Vec::with_capacity(width);
            let mut squared_norm = 0.;
            for j in 0..width {
                let mut x = (j as f64 - half as f64) * basis[k - 1][j];
                if k > 1 {
                    x -= previous_norm * basis[k - 2][j];
                }
                squared_norm += x * x;
                next.push(x);
            }
            previous_norm = squared_norm.sqrt();
            for x in &mut next {
                *x /= previous_norm;
            }
            basis.push(next);
        }
        let mut weights = Vec::with_capacity(width);
        for i in 0..width {
            if i.is_multiple_of(256) {
                ctx.check()?;
            }
            weights.push(basis.iter().map(|b| b[i] * b[half]).sum());
        }
        Ok(Self { basis, weights })
    }

    fn edge(
        &self,
        ctx: &RunContext,
        samples: &[f64],
        offset: usize,
        output: &mut [Option<f64>],
    ) -> Result<(), Error> {
        output.fill(Some(0.));
        for b in &self.basis {
            ctx.check()?;
            let coeff = dot(samples, b);
            for (value, &x) in output.iter_mut().zip(&b[offset..]) {
                *value.as_mut().unwrap() += coeff * x;
            }
        }
        Ok(())
    }

    fn segment(
        &self,
        ctx: &RunContext,
        input: &[f64],
        output: &mut [Option<f64>],
        mode: Boundary,
    ) -> Result<(), Error> {
        let n = input.len();
        let width = self.weights.len();
        let half = width / 2;
        for (value, samples) in output[half..n - half].iter_mut().zip(input.windows(width)) {
            ctx.check()?;
            *value = Some(dot(samples, &self.weights));
        }
        if mode == Boundary::Interp {
            self.edge(ctx, &input[..width], 0, &mut output[..half])?;
            return self.edge(ctx, &input[n - width..], half + 1, &mut output[n - half..]);
        }
        for i in (0..half).chain(n - half..n) {
            ctx.check()?;
            let sum = self
                .weights
                .iter()
                .enumerate()
                .map(|(j, w)| {
                    let k = (i + j) as isize - half as isize;
                    let size = n as isize;
                    let sample = if (0..size).contains(&k) {
                        input[k as usize]
                    } else {
                        match mode {
                            Boundary::Constant => 0.,
                            Boundary::Nearest => input[k.clamp(0, size - 1) as usize],
                            Boundary::Wrap => input[k.rem_euclid(size) as usize],
                            Boundary::Mirror if k < 0 => input[(-k) as usize],
                            Boundary::Mirror => input[(2 * size - 2 - k) as usize],
                            Boundary::Interp => unreachable!(),
                        }
                    };
                    sample * w
                })
                .sum();
            output[i] = Some(sum);
        }
        Ok(())
    }
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

pub(crate) fn apply(
    ctx: &RunContext,
    values: &mut [Option<f64>],
    width: usize,
    order: usize,
    mode: Boundary,
) -> Result<(), Error> {
    let mut count = 0;
    for value in values.iter_mut() {
        count += usize::from(value.get_or_insert(f64::NAN).is_finite());
    }
    // 全列不足一个窗口时保留原值；否则只保留能独立拟合的连续段。
    if count < width {
        return Ok(());
    }
    let mut filter = None;
    let mut input = Vec::new();
    for segment in values.split_mut(|x| x.unwrap().is_nan()) {
        ctx.check()?;
        if segment.len() < width {
            segment.fill(Some(f64::NAN));
        } else {
            input.clear();
            input.extend(segment.iter().map(|x| x.unwrap()));
            let filter = match &filter {
                Some(filter) => filter,
                None => filter.insert(Filter::new(ctx, width, order)?),
            };
            filter.segment(ctx, &input, segment, mode)?;
            if segment.iter().flatten().any(|v| !v.is_finite()) {
                return Err(invalid("savgol", "滤波结果非有限"));
            }
        }
    }
    Ok(())
}
