//! 经典线性、正则化、近邻、核回归与 PLS 的纯 Rust CPU (`f64`) 实现。
//! 仅依赖 `its-core` 与 `faer`，不绑定数据源或外部运行时。

use its_core::{Error, RunContext};

pub mod linear;
pub mod neighbors;
pub mod pls;
pub mod regularized;
pub mod svr;

pub use linear::LinearRegression;
pub use neighbors::{KNeighbors, NeighborWeights};
pub use pls::{
    MedianImputer, PlsModel, PlsSelection, SummaryResult, select_pls_grid,
    summarize_control_windows,
};
pub use regularized::{CvSplit, Fold, RegularizedConfig, RegularizedModel};
pub use svr::{Gamma, Svr, SvrConfig};

pub(crate) fn checkpoint(index: usize, ctx: &RunContext) -> Result<(), Error> {
    if index.is_multiple_of(4096) {
        ctx.check()?;
    }
    Ok(())
}

pub(crate) fn invalid(field: &str, origin: &str, reason: impl Into<String>) -> Error {
    Error::new("invalid_regression", field, origin, reason)
}

pub(crate) fn overflow(origin: &str) -> Error {
    invalid("shape", origin, "矩阵维度或工作区字节数溢出")
}

/// Neumaier 补偿求和的列均值，避免大偏置常量列产生伪残差。
pub fn column_mean(
    values: impl ExactSizeIterator<Item = f64>,
    origin: &str,
    ctx: &RunContext,
) -> Result<f64, Error> {
    let len = values.len();
    if len == 0 {
        return Err(invalid("shape", origin, "空列无法计算均值"));
    }
    let count = len as f64;
    let mut sum = 0_f64;
    let mut correction = 0_f64;
    for (i, value) in values.enumerate() {
        checkpoint(i, ctx)?;
        if !value.is_finite() {
            return Err(invalid("data", origin, "存在非有限值"));
        }
        let next = sum + value;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    let mean = sum / count;
    let mean = mean + ((-mean).mul_add(count, sum) + correction) / count;
    if !mean.is_finite() {
        return Err(invalid("mean", origin, "列均值不是有限数"));
    }
    Ok(mean)
}

/// 总体方差与标准差（`ddof = 0`），按两遍补偿公式计算。
pub fn column_std_pop(
    values: impl ExactSizeIterator<Item = f64> + Clone,
    mean: f64,
    origin: &str,
    ctx: &RunContext,
) -> Result<f64, Error> {
    let n = values.len() as f64;
    let mut residual = 0_f64;
    let mut squares = 0_f64;
    for (i, value) in values.enumerate() {
        checkpoint(i, ctx)?;
        let delta = value - mean;
        residual += delta;
        squares += delta * delta;
    }
    let var = ((squares - residual * residual / n) / n).max(0.0);
    if !var.is_finite() {
        return Err(invalid("scale", origin, "方差不是有限数"));
    }
    Ok(var.sqrt())
}

/// 样本标准差（`ddof = 1`），用于 PLS 标准化。
pub fn column_std_sample(
    values: impl ExactSizeIterator<Item = f64> + Clone,
    mean: f64,
    origin: &str,
    ctx: &RunContext,
) -> Result<f64, Error> {
    let len = values.len();
    if len <= 1 {
        return Err(invalid("shape", origin, "样本标准差至少需要两行"));
    }
    let n = len as f64;
    let mut squares = 0_f64;
    for (i, value) in values.enumerate() {
        checkpoint(i, ctx)?;
        let delta = value - mean;
        squares += delta * delta;
    }
    let var = (squares / (n - 1.0)).max(0.0);
    if !var.is_finite() {
        return Err(invalid("scale", origin, "样本方差不是有限数"));
    }
    Ok(var.sqrt())
}

/// 非空、行连续的有限数 `f64` 矩阵借用视图。
#[derive(Debug, Clone, Copy)]
pub struct Matrix<'a> {
    data: &'a [f64],
    cols: usize,
}

impl<'a> Matrix<'a> {
    pub fn new(
        data: &'a [f64],
        cols: usize,
        origin: &str,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        if cols == 0 || data.is_empty() || !data.len().is_multiple_of(cols) {
            return Err(invalid("shape", origin, "矩阵行列必须非空，且每行等长"));
        }
        for block in data.chunks(4096) {
            ctx.check()?;
            if !block.iter().all(|v| v.is_finite()) {
                return Err(invalid("data", origin, "矩阵中存在非有限值"));
            }
        }
        Ok(Self { data, cols })
    }

    pub fn rows(&self) -> usize {
        self.data.len() / self.cols
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn row(&self, index: usize) -> &'a [f64] {
        let start = index * self.cols;
        &self.data[start..start + self.cols]
    }

    pub fn as_slice(&self) -> &'a [f64] {
        self.data
    }

    pub(crate) fn center_columns(
        &self,
        origin: &str,
        ctx: &RunContext,
    ) -> Result<(Vec<f64>, Vec<f64>), Error> {
        let rows = self.rows();
        let cols = self.cols;
        let mut means = Vec::with_capacity(cols);
        let mut col_major = Vec::with_capacity(self.data.len());
        for j in 0..cols {
            let iter = self.data.chunks_exact(cols).map(|row| row[j]);
            let mean = column_mean(iter.clone(), origin, ctx)?;
            means.push(mean);
            for (i, val) in iter.enumerate() {
                checkpoint(i, ctx)?;
                let c = val - mean;
                if !c.is_finite() {
                    return Err(invalid("data", origin, "中心化结果超出有限数范围"));
                }
                col_major.push(c);
            }
        }
        debug_assert_eq!(col_major.len(), rows * cols);
        Ok((col_major, means))
    }
}

/// 预测误差指标（MAE 与 RMSE）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Metrics {
    pub mae: f64,
    pub rmse: f64,
}

pub fn regression_metrics(target: &[f64], predicted: &[f64]) -> Result<Metrics, Error> {
    if target.is_empty() || target.len() != predicted.len() {
        return Err(invalid("metrics", "metrics", "目标与预测长度不匹配或为空"));
    }
    let mut abs_sum = 0_f64;
    let mut sq_sum = 0_f64;
    for (&y, &p) in target.iter().zip(predicted) {
        if !y.is_finite() || !p.is_finite() {
            return Err(invalid("metrics", "metrics", "目标或预测存在非有限值"));
        }
        let err = p - y;
        abs_sum += err.abs();
        sq_sum += err * err;
    }
    let n = target.len() as f64;
    Ok(Metrics {
        mae: abs_sum / n,
        rmse: (sq_sum / n).sqrt(),
    })
}

pub(crate) fn vec_bytes<T>(len: usize, origin: &str) -> Result<usize, Error> {
    std::alloc::Layout::array::<T>(len)
        .map(|l| l.size())
        .map_err(|_| overflow(origin))
}

pub(crate) fn add_bytes(a: usize, b: usize, origin: &str) -> Result<usize, Error> {
    a.checked_add(b).ok_or_else(|| overflow(origin))
}

pub(crate) fn dot_raw(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
