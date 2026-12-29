use faer::{Mat, MatRef};
use its_core::Error;

fn invalid(field: &str, reason: &str) -> Error {
    Error::new("invalid_ridge", field, "Ridge", reason)
}

/// 非空、行连续的有限数矩阵；借用调用方提供的展平样本。
#[derive(Debug, Clone, Copy)]
pub struct Matrix<'a> {
    data: &'a [f64],
    cols: usize,
}

impl<'a> Matrix<'a> {
    pub fn new(data: &'a [f64], cols: usize) -> Result<Self, Error> {
        if cols == 0 || data.is_empty() || !data.len().is_multiple_of(cols) {
            return Err(invalid("shape", "矩阵行列必须非空，且每行等长"));
        }
        if !data.iter().all(|v| v.is_finite()) {
            return Err(invalid("data", "矩阵中存在非有限值"));
        }
        Ok(Self { data, cols })
    }

    fn view(self) -> MatRef<'a, f64> {
        MatRef::from_row_major_slice(self.data, self.data.len() / self.cols, self.cols)
    }

    fn centered(self) -> Result<(Mat<f64>, Vec<f64>), Error> {
        let mut means = vec![0.; self.cols];
        for row in self.data.chunks_exact(self.cols) {
            for (sum, v) in means.iter_mut().zip(row) {
                *sum += v;
            }
        }
        let input = self.view();
        for mean in &mut means {
            *mean /= input.nrows() as f64;
        }
        let centered = Mat::from_fn(input.nrows(), self.cols, |i, j| input[(i, j)] - means[j]);
        if !centered.is_all_finite() {
            return Err(invalid("data", "中心化结果超出有限数范围"));
        }
        Ok((centered, means))
    }
}

/// 系数外层为输出，内层为输入特征；即使只有一个输出也保留这两维。
#[derive(Debug)]
pub struct Ridge {
    coefficients: Vec<Vec<f64>>,
    intercept: Vec<f64>,
}

impl Ridge {
    /// 最小化残差平方和加 alpha 倍系数平方和，不按样本数缩放正则项。
    pub fn fit(
        design: Matrix<'_>,
        labels: Matrix<'_>,
        alpha: f64,
        fit_intercept: bool,
    ) -> Result<Self, Error> {
        if !alpha.is_finite() || alpha < 0. {
            return Err(invalid("alpha", "正则系数必须是非负有限数"));
        }
        if design.view().nrows() != labels.view().nrows() {
            return Err(invalid("labels", "特征和标签的样本数不同"));
        }
        let (xc, yc);
        let (x, y, means) = if fit_intercept {
            xc = design.centered()?;
            yc = labels.centered()?;
            (xc.0.as_ref(), yc.0.as_ref(), Some((xc.1, yc.1)))
        } else {
            (design.view(), labels.view(), None)
        };
        let svd = x
            .thin_svd()
            .map_err(|_| invalid("design", "奇异值分解未收敛"))?;
        let mut projected = svd.U().transpose() * y;
        for k in 0..projected.nrows() {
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
                projected[(k, out)] *= gain;
            }
        }
        let weights = svd.V() * projected;
        let coefficients = (0..labels.cols)
            .map(|j| (0..design.cols).map(|i| weights[(i, j)]).collect())
            .collect::<Vec<Vec<f64>>>();
        let intercept = if let Some((x_mean, y_mean)) = means {
            y_mean
                .iter()
                .zip(&coefficients)
                .map(|(mean, w)| mean - dot(&x_mean, w))
                .collect()
        } else {
            vec![0.; labels.cols]
        };
        Self::from_parts(coefficients, intercept)
    }

    /// 直接接收已转换的数值，不解释外部模型文件。
    pub fn from_parts(coefficients: Vec<Vec<f64>>, intercept: Vec<f64>) -> Result<Self, Error> {
        let features = coefficients.first().map_or(0, Vec::len);
        if features == 0
            || coefficients
                .iter()
                .any(|row| row.len() != features || !row.iter().all(|v| v.is_finite()))
        {
            return Err(invalid("coefficients", "系数必须是非空等宽的有限数矩阵"));
        }
        if intercept.len() != coefficients.len() || !intercept.iter().all(|v| v.is_finite()) {
            return Err(invalid("intercept", "每个输出需要一个有限截距"));
        }
        Ok(Self {
            coefficients,
            intercept,
        })
    }

    pub fn coefficients(&self) -> &[Vec<f64>] {
        &self.coefficients
    }

    pub fn intercept(&self) -> &[f64] {
        &self.intercept
    }

    /// 依次返回每个样本的全部输出。
    pub fn predict(&self, design: Matrix<'_>) -> Result<Vec<f64>, Error> {
        if design.cols != self.coefficients[0].len() {
            return Err(invalid("design", "预测特征数与系数不匹配"));
        }
        let mut result = Vec::with_capacity(design.view().nrows() * self.intercept.len());
        for row in design.data.chunks_exact(design.cols) {
            for (weights, bias) in self.coefficients.iter().zip(&self.intercept) {
                let prediction = dot(row, weights) + bias;
                if !prediction.is_finite() {
                    return Err(invalid("prediction", "预测值超出有限数范围"));
                }
                result.push(prediction);
            }
        }
        Ok(result)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
