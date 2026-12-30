use faer::MatRef;
use its_core::{Error, MemoryPermit, RunContext};

mod memory;
pub use memory::Values;

fn checkpoint(index: usize, ctx: &RunContext) -> Result<(), Error> {
    if index.is_multiple_of(4096) {
        ctx.check()?;
    }
    Ok(())
}

fn invalid(field: &str, reason: &str) -> Error {
    Error::new("invalid_ridge", field, "Ridge", reason)
}

/// 供矩阵中心化和训练区标准化共用，不分配列副本。
pub fn column_mean(
    values: impl ExactSizeIterator<Item = f64>,
    ctx: &RunContext,
) -> Result<f64, Error> {
    let count = values.len() as f64;
    let mut sum = 0_f64;
    let mut correction = 0.;
    for (i, value) in values.enumerate() {
        checkpoint(i, ctx)?;
        // Neumaier 补偿求和，保留大偏置列逐行累加丢失的低位。
        let next = sum + value;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    // 先除再补回余数，避免把补偿加回大数时再次舍入，使常量列产生伪秩。
    let mean = sum / count;
    let mean = mean + ((-mean).mul_add(count, sum) + correction) / count;
    if !mean.is_finite() {
        return Err(invalid("mean", "列均值不是有限数"));
    }
    Ok(mean)
}

/// 非空、行连续的有限数矩阵；借用调用方提供的展平样本。
#[derive(Debug, Clone, Copy)]
pub struct Matrix<'a> {
    data: &'a [f64],
    cols: usize,
}

impl<'a> Matrix<'a> {
    pub fn new(data: &'a [f64], cols: usize, ctx: &RunContext) -> Result<Self, Error> {
        ctx.check()?;
        if cols == 0 || data.is_empty() || !data.len().is_multiple_of(cols) {
            return Err(invalid("shape", "矩阵行列必须非空，且每行等长"));
        }
        for block in data.chunks(4096) {
            ctx.check()?;
            if !block.iter().all(|v| v.is_finite()) {
                return Err(invalid("data", "矩阵中存在非有限值"));
            }
        }
        Ok(Self { data, cols })
    }

    /// 每行只保留末尾 cols 个值，变换、压紧和有限性检查一次完成。
    /// `written` 是已写入的元素数，遇到无效值或取消时也保留实际进度。
    pub fn map_tail(
        data: &'a mut [f64],
        stride: usize,
        cols: usize,
        written: &mut usize,
        ctx: &RunContext,
        map: impl Fn(usize, f64) -> f64,
    ) -> Result<Self, Error> {
        *written = 0;
        ctx.check()?;
        if cols == 0 || cols > stride || data.is_empty() || !data.len().is_multiple_of(stride) {
            return Err(invalid("shape", "矩阵行为空或行宽与步长不匹配"));
        }
        for end in (stride..=data.len()).step_by(stride) {
            for read in end - cols..end {
                checkpoint(*written, ctx)?;
                // 写指针不超过读指针，尚未读取的行不会被覆盖。
                let value = map(*written, data[read]);
                if !value.is_finite() {
                    return Err(invalid("data", "矩阵中存在非有限值"));
                }
                data[*written] = value;
                *written += 1;
            }
        }
        ctx.check()?;
        Ok(Self {
            data: &data[..*written],
            cols,
        })
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn as_slice(&self) -> &'a [f64] {
        self.data
    }

    fn view(self) -> MatRef<'a, f64> {
        MatRef::from_row_major_slice(self.data, self.data.len() / self.cols, self.cols)
    }

    fn centered(self, ctx: &RunContext) -> Result<(Vec<f64>, Vec<f64>), Error> {
        ctx.check()?;
        let mut means = Vec::with_capacity(self.cols);
        let mut centered = Vec::with_capacity(self.data.len());
        for j in 0..self.cols {
            let column = self.data.chunks_exact(self.cols).map(|row| row[j]);
            let mean = column_mean(column.clone(), ctx)?;
            means.push(mean);
            for value in column {
                checkpoint(centered.len(), ctx)?;
                let value = value - mean;
                if !value.is_finite() {
                    return Err(invalid("data", "中心化结果超出有限数范围"));
                }
                centered.push(value);
            }
        }
        Ok((centered, means))
    }
}

/// 系数外层为输出，内层为输入特征；即使只有一个输出也保留这两维。
#[derive(Debug)]
pub struct Ridge {
    coefficients: Vec<Vec<f64>>,
    intercept: Vec<f64>,
    _permit: MemoryPermit,
}

impl Ridge {
    /// 包括分解、投影和常驻参数的峰值；借入的设计矩阵和标签由调用方另计。
    pub fn fit_bytes(
        rows: usize,
        features: usize,
        outputs: usize,
        fit_intercept: bool,
    ) -> Result<usize, Error> {
        if rows == 0 || features == 0 || outputs == 0 {
            return Err(invalid("shape", "矩阵行列必须非空"));
        }
        memory::fit_bytes(rows, features, outputs, fit_intercept)
            .map(|(peak, _)| peak)
            .ok_or_else(memory::overflow)
    }

    /// 最小化残差平方和加 alpha 倍系数平方和，不按样本数缩放正则项。
    pub fn fit(
        design: Matrix<'_>,
        labels: Matrix<'_>,
        alpha: f64,
        fit_intercept: bool,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        Self::fit_reserved(design, labels, alpha, fit_intercept, ctx, None)
    }

    /// 快照调用方可预付完整求解峰值。按实际矩阵复核，只将常驻参数许可转交给模型。
    pub fn fit_reserved(
        design: Matrix<'_>,
        labels: Matrix<'_>,
        alpha: f64,
        fit_intercept: bool,
        ctx: &RunContext,
        prepaid: Option<MemoryPermit>,
    ) -> Result<Self, Error> {
        ctx.check()?;
        if !alpha.is_finite() || alpha < 0. {
            return Err(invalid("alpha", "正则系数必须是非负有限数"));
        }
        if design.view().nrows() != labels.view().nrows() {
            return Err(invalid("labels", "特征和标签的样本数不同"));
        }
        let rows = design.view().nrows();
        let (peak, kept) = memory::fit_bytes(rows, design.cols, labels.cols, fit_intercept)
            .ok_or_else(memory::overflow)?;
        let mut permit = memory::workspace(ctx, peak, prepaid)?;
        let (xc, yc);
        let (x, y, means) = if fit_intercept {
            xc = design.centered(ctx)?;
            yc = labels.centered(ctx)?;
            (
                MatRef::from_column_major_slice(&xc.0, rows, design.cols),
                MatRef::from_column_major_slice(&yc.0, rows, labels.cols),
                Some((xc.1, yc.1)),
            )
        } else {
            (design.view(), labels.view(), None)
        };
        ctx.check()?;
        let svd = x.thin_svd();
        ctx.check()?;
        let svd = svd.map_err(|_| invalid("design", "奇异值分解未收敛"))?;
        let mut projected = svd.U().transpose() * y;
        for k in 0..projected.nrows() {
            ctx.check()?;
            let s = svd.S()[k];
            // 与 sklearn 的 svd 求解器使用相同的绝对截止值，包括 alpha = 0。
            let gain = if s <= 1e-15 {
                0.
            } else if s > 1. {
                // 分母同除以 s，避免大奇异值的平方溢出。
                1. / (s + alpha / s)
            } else {
                s / (s * s + alpha)
            };
            for out in 0..projected.ncols() {
                checkpoint(out, ctx)?;
                projected[(k, out)] *= gain;
            }
        }
        ctx.check()?;
        let weights = svd.V() * projected;
        ctx.check()?;
        drop(svd);
        let mut coefficients = Vec::with_capacity(labels.cols);
        let mut intercept = Vec::with_capacity(labels.cols);
        for j in 0..labels.cols {
            ctx.check()?;
            let mut row = Vec::with_capacity(design.cols);
            for i in 0..design.cols {
                checkpoint(i, ctx)?;
                let weight = weights[(i, j)];
                if !weight.is_finite() {
                    return Err(invalid("coefficients", "系数超出有限数范围"));
                }
                row.push(weight);
            }
            let bias = match &means {
                Some((x, y)) => y[j] - dot(x, &row, ctx)?,
                None => 0.,
            };
            if !bias.is_finite() {
                return Err(invalid("intercept", "截距超出有限数范围"));
            }
            coefficients.push(row);
            intercept.push(bias);
        }
        ctx.check()?;
        Ok(Self {
            coefficients,
            intercept,
            _permit: permit.split_off(kept)?,
        })
    }

    /// 直接接收已转换的数值，不解释外部模型文件。
    pub fn from_parts(
        coefficients: Vec<Vec<f64>>,
        intercept: Vec<f64>,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        Self::checked_parts(coefficients, intercept, ctx, |n| ctx.reserve(n))
    }

    /// 将解码前已取得的工作区许可按实际容量转给模型，不释放再抢占。
    pub fn from_reserved_parts(
        coefficients: Vec<Vec<f64>>,
        intercept: Vec<f64>,
        ctx: &RunContext,
        permit: &mut MemoryPermit,
    ) -> Result<Self, Error> {
        Self::checked_parts(coefficients, intercept, ctx, |n| {
            ctx.resize(permit.split_off(n)?, n)
        })
    }

    fn checked_parts(
        coefficients: Vec<Vec<f64>>,
        intercept: Vec<f64>,
        ctx: &RunContext,
        reserve: impl FnOnce(usize) -> Result<MemoryPermit, Error>,
    ) -> Result<Self, Error> {
        ctx.check()?;
        let features = coefficients.first().map_or(0, Vec::len);
        if features == 0 {
            return Err(invalid("coefficients", "系数矩阵不能为空"));
        }
        if intercept.len() != coefficients.len() {
            return Err(invalid("intercept", "每个输出需要一个有限截距"));
        }
        let mut bytes = (coefficients.capacity() * size_of::<Vec<f64>>())
            .checked_add(intercept.capacity() * size_of::<f64>())
            .ok_or_else(memory::overflow)?;
        for (i, row) in coefficients.iter().enumerate() {
            checkpoint(i, ctx)?;
            bytes = bytes
                .checked_add(row.capacity() * size_of::<f64>())
                .ok_or_else(memory::overflow)?;
        }
        let permit = reserve(bytes)?;
        for (row, bias) in coefficients.iter().zip(&intercept) {
            if !bias.is_finite() {
                return Err(invalid("intercept", "每个输出需要一个有限截距"));
            }
            if row.len() != features {
                return Err(invalid("coefficients", "系数矩阵每行必须等宽"));
            }
            for block in row.chunks(4096) {
                ctx.check()?;
                if !block.iter().all(|v| v.is_finite()) {
                    return Err(invalid("coefficients", "系数必须为有限数"));
                }
            }
        }
        ctx.check()?;
        Ok(Self {
            coefficients,
            intercept,
            _permit: permit,
        })
    }

    /// 借用回归器时，只补计当前请求尚未持有的系数和截距空间。
    pub fn borrowed_bytes(&self, ctx: &RunContext) -> usize {
        self._permit.bytes() - self._permit.bytes_in(ctx)
    }

    pub fn coefficients(&self) -> &[Vec<f64>] {
        &self.coefficients
    }

    pub fn intercept(&self) -> &[f64] {
        &self.intercept
    }

    /// 依次返回每个样本的全部输出。
    pub fn predict(&self, design: Matrix<'_>, ctx: &RunContext) -> Result<Values, Error> {
        self.predict_reserved(design, ctx, None)
    }

    /// 输入已是设计矩阵，不另建行缓冲区；输出接管全部预测许可。
    pub fn predict_reserved(
        &self,
        design: Matrix<'_>,
        ctx: &RunContext,
        prepaid: Option<MemoryPermit>,
    ) -> Result<Values, Error> {
        ctx.check()?;
        if design.cols != self.coefficients[0].len() {
            return Err(invalid("design", "预测特征数与系数不匹配"));
        }
        let outputs = self.intercept.len();
        let mut result = Values::zeros_reserved(design.view().nrows(), outputs, ctx, prepaid)?;
        for (row, predictions) in design
            .data
            .chunks_exact(design.cols)
            .zip(result.chunks_mut(outputs))
        {
            self.predict_row(row, predictions, ctx)?;
        }
        ctx.check()?;
        Ok(result)
    }

    /// 按样本构造输入，所有输出与一行可复用的特征缓冲区共同预留。
    pub fn predict_with(
        &self,
        rows: usize,
        ctx: &RunContext,
        mut fill: impl FnMut(usize, &mut [f64]) -> Result<(), Error>,
    ) -> Result<Values, Error> {
        ctx.check()?;
        if rows == 0 {
            return Err(invalid("windows", "缺少样本"));
        }
        let features = self.coefficients[0].len();
        let outputs = self.intercept.len();
        let (mut result, _scratch) = Values::prediction(rows, outputs, features, ctx)?;
        let mut row = vec![0.; features];
        for (i, predictions) in result.chunks_mut(outputs).enumerate() {
            ctx.check()?;
            fill(i, &mut row)?;
            self.predict_row(&row, predictions, ctx)?;
        }
        ctx.check()?;
        Ok(result)
    }

    fn predict_row(
        &self,
        row: &[f64],
        predictions: &mut [f64],
        ctx: &RunContext,
    ) -> Result<(), Error> {
        for (j, prediction) in predictions.iter_mut().enumerate() {
            *prediction = dot(row, &self.coefficients[j], ctx)? + self.intercept[j];
            if !prediction.is_finite() {
                return Err(invalid("prediction", "预测值超出有限数范围"));
            }
        }
        Ok(())
    }
}

fn dot(a: &[f64], b: &[f64], ctx: &RunContext) -> Result<f64, Error> {
    let mut sum = 0.;
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        checkpoint(i, ctx)?;
        sum += x * y;
    }
    Ok(sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepaid_solver_and_prediction_reject_foreign_or_missized_permits() {
        let run = RunContext::new(1 << 20, None);
        let other = RunContext::new(1 << 20, None);
        let matrix = Matrix::new(&[1., 2.], 1, &run).unwrap();
        let peak = Ridge::fit_bytes(2, 1, 1, true).unwrap();
        for permit in [other.reserve(peak), run.reserve(peak - 1)] {
            let err = Ridge::fit_reserved(matrix, matrix, 1., true, &run, Some(permit.unwrap()))
                .unwrap_err();
            assert_eq!(err.field, "memory_bytes");
        }
        let model = Ridge::from_parts(vec![vec![1.]], vec![0.], &run).unwrap();
        let output = 2 * size_of::<f64>();
        for permit in [other.reserve(output), run.reserve(output * 2)] {
            let err = model
                .predict_reserved(matrix, &run, Some(permit.unwrap()))
                .unwrap_err();
            assert_eq!(err.field, "memory_bytes");
        }
        drop(model);
        assert_eq!((run.used_bytes(), other.used_bytes()), (0, 0));
    }
}
