use faer::MatRef;
use its_core::{Error, MemoryPermit, RunContext};

use super::{Matrix, add_bytes, checkpoint, dot_raw, invalid, overflow, vec_bytes};

const ORIGIN: &str = "LinearRegression";

/// SVD 最小范数普通最小二乘回归，支持秩亏与多输出。
/// 系数维序为 `[outputs][features]`。
#[derive(Debug)]
pub struct LinearRegression {
    coefficients: Vec<Vec<f64>>,
    intercept: Vec<f64>,
    rank: usize,
    singular: Vec<f64>,
    _permit: MemoryPermit,
}

impl LinearRegression {
    pub fn fit(
        design: Matrix<'_>,
        labels: Matrix<'_>,
        fit_intercept: bool,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        let rows = design.rows();
        let cols = design.cols();
        let outputs = labels.cols();
        if rows != labels.rows() {
            return Err(invalid("labels", ORIGIN, "特征和标签的样本数不同"));
        }
        let rank_cap = rows.min(cols);
        let kept = kept_bytes(cols, outputs, rank_cap)?;
        let scratch = fit_scratch_bytes(rows, cols, outputs, fit_intercept)?;
        let mut permit = ctx.reserve(scratch.checked_add(kept).ok_or_else(|| overflow(ORIGIN))?)?;

        let (xc, yc);
        let (x_mat, y_mat, means) = if fit_intercept {
            xc = design.center_columns(ORIGIN, ctx)?;
            yc = labels.center_columns(ORIGIN, ctx)?;
            (
                MatRef::from_column_major_slice(&xc.0, rows, cols),
                MatRef::from_column_major_slice(&yc.0, rows, outputs),
                Some((xc.1, yc.1)),
            )
        } else {
            (
                MatRef::from_row_major_slice(design.as_slice(), rows, cols),
                MatRef::from_row_major_slice(labels.as_slice(), rows, outputs),
                None,
            )
        };

        ctx.check()?;
        let svd = x_mat
            .thin_svd()
            .map_err(|_| invalid("design", ORIGIN, "奇异值分解未收敛"))?;
        ctx.check()?;

        let singular: Vec<f64> = (0..rank_cap).map(|k| svd.S()[k]).collect();
        let s_max = singular.first().copied().unwrap_or(0.0);
        // 与 scipy.linalg.lstsq (gelss/gelsd cond=-1) 相同的相对截断阈值。
        let cutoff = (rows.max(cols) as f64) * f64::EPSILON * s_max;
        let rank = if s_max > 0.0 {
            singular.iter().filter(|&&s| s > cutoff).count()
        } else {
            0
        };

        let mut projected = svd.U().transpose() * y_mat;
        for (k, &s) in singular.iter().enumerate() {
            ctx.check()?;
            let gain = if s_max > 0.0 && s > cutoff {
                1.0 / s
            } else {
                0.0
            };
            for out in 0..outputs {
                checkpoint(out, ctx)?;
                projected[(k, out)] *= gain;
            }
        }
        ctx.check()?;
        let weights = svd.V() * projected;
        ctx.check()?;
        drop(svd);

        let mut coefficients = Vec::with_capacity(outputs);
        let mut intercept = Vec::with_capacity(outputs);
        for o in 0..outputs {
            ctx.check()?;
            let mut row = Vec::with_capacity(cols);
            for j in 0..cols {
                checkpoint(j, ctx)?;
                let w = weights[(j, o)];
                if !w.is_finite() {
                    return Err(invalid("coefficients", ORIGIN, "系数超出有限数范围"));
                }
                row.push(w);
            }
            let bias = match &means {
                Some((xm, ym)) => ym[o] - dot_raw(xm, &row),
                None => 0.0,
            };
            if !bias.is_finite() {
                return Err(invalid("intercept", ORIGIN, "截距超出有限数范围"));
            }
            coefficients.push(row);
            intercept.push(bias);
        }

        let kept_actual = actual_bytes(&coefficients, &intercept, &singular)?;
        let model_permit = ctx.resize(
            permit.split_off(permit.bytes().min(kept_actual))?,
            kept_actual,
        )?;
        drop(permit);
        Ok(Self {
            coefficients,
            intercept,
            rank,
            singular,
            _permit: model_permit,
        })
    }

    pub fn from_parts(
        coefficients: Vec<Vec<f64>>,
        intercept: Vec<f64>,
        rank: usize,
        singular: Vec<f64>,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        let features = coefficients.first().map_or(0, Vec::len);
        if coefficients.is_empty() || features == 0 {
            return Err(invalid("coefficients", ORIGIN, "系数矩阵不能为空"));
        }
        if intercept.len() != coefficients.len() {
            return Err(invalid("intercept", ORIGIN, "每个输出需要一个有限截距"));
        }
        if singular.is_empty() || rank > singular.len() {
            return Err(invalid("rank", ORIGIN, "秩与奇异值数组维度不符"));
        }
        for (row, &bias) in coefficients.iter().zip(&intercept) {
            if row.len() != features || !row.iter().all(|v| v.is_finite()) {
                return Err(invalid("coefficients", ORIGIN, "系数必须等宽且为有限数"));
            }
            if !bias.is_finite() {
                return Err(invalid("intercept", ORIGIN, "截距必须为有限数"));
            }
        }
        for w in singular.windows(2) {
            if !w[0].is_finite() || !w[1].is_finite() || w[0] < 0.0 || w[1] < 0.0 || w[0] < w[1] {
                return Err(invalid("singular", ORIGIN, "奇异值必须非负有限且降序排列"));
            }
        }
        if singular.len() == 1 && (!singular[0].is_finite() || singular[0] < 0.0) {
            return Err(invalid("singular", ORIGIN, "奇异值必须非负有限"));
        }
        let bytes = actual_bytes(&coefficients, &intercept, &singular)?;
        let permit = ctx.reserve(bytes)?;
        Ok(Self {
            coefficients,
            intercept,
            rank,
            singular,
            _permit: permit,
        })
    }

    pub fn coefficients(&self) -> &[Vec<f64>] {
        &self.coefficients
    }

    pub fn intercept(&self) -> &[f64] {
        &self.intercept
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn singular(&self) -> &[f64] {
        &self.singular
    }

    pub fn predict(&self, design: Matrix<'_>, ctx: &RunContext) -> Result<Vec<f64>, Error> {
        ctx.check()?;
        let features = self.coefficients[0].len();
        if design.cols() != features {
            return Err(invalid("design", ORIGIN, "预测特征数与系数不匹配"));
        }
        let outputs = self.intercept.len();
        let rows = design.rows();
        let total = rows.checked_mul(outputs).ok_or_else(|| overflow(ORIGIN))?;
        let _permit = ctx.reserve(vec_bytes::<f64>(total, ORIGIN)?)?;
        let mut out = Vec::with_capacity(total);
        for i in 0..rows {
            checkpoint(i, ctx)?;
            let row = design.row(i);
            for (o, coef) in self.coefficients.iter().enumerate() {
                let val = dot_raw(row, coef) + self.intercept[o];
                if !val.is_finite() {
                    return Err(invalid("prediction", ORIGIN, "预测值超出有限数范围"));
                }
                out.push(val);
            }
        }
        Ok(out)
    }
}

fn kept_bytes(cols: usize, outputs: usize, rank_cap: usize) -> Result<usize, Error> {
    let mut b = vec_bytes::<Vec<f64>>(outputs, ORIGIN)?;
    b = add_bytes(
        b,
        vec_bytes::<f64>(
            cols.checked_mul(outputs).ok_or_else(|| overflow(ORIGIN))?,
            ORIGIN,
        )?,
        ORIGIN,
    )?;
    b = add_bytes(b, vec_bytes::<f64>(outputs, ORIGIN)?, ORIGIN)?;
    add_bytes(b, vec_bytes::<f64>(rank_cap, ORIGIN)?, ORIGIN)
}

fn actual_bytes(
    coefficients: &[Vec<f64>],
    intercept: &[f64],
    singular: &[f64],
) -> Result<usize, Error> {
    let mut bytes = vec_bytes::<Vec<f64>>(coefficients.len(), ORIGIN)?;
    bytes = add_bytes(bytes, vec_bytes::<f64>(intercept.len(), ORIGIN)?, ORIGIN)?;
    bytes = add_bytes(bytes, vec_bytes::<f64>(singular.len(), ORIGIN)?, ORIGIN)?;
    for row in coefficients {
        bytes = add_bytes(bytes, vec_bytes::<f64>(row.len(), ORIGIN)?, ORIGIN)?;
    }
    Ok(bytes)
}

fn fit_scratch_bytes(
    rows: usize,
    cols: usize,
    outputs: usize,
    center: bool,
) -> Result<usize, Error> {
    let rank = rows.min(cols);
    let centered = if center {
        let total = cols
            .checked_add(outputs)
            .and_then(|c| c.checked_mul(rows.checked_add(1)?))
            .ok_or_else(|| overflow(ORIGIN))?;
        vec_bytes::<f64>(total, ORIGIN)?
    } else {
        0
    };
    let mat_bytes = |r: usize, c: usize| -> Result<usize, Error> {
        let stride = r
            .checked_next_multiple_of(8)
            .ok_or_else(|| overflow(ORIGIN))?;
        vec_bytes::<f64>(
            stride.checked_mul(c).ok_or_else(|| overflow(ORIGIN))?,
            ORIGIN,
        )
    };
    let mut svd_vecs = mat_bytes(rows, rank)?;
    svd_vecs = add_bytes(svd_vecs, mat_bytes(cols, rank)?, ORIGIN)?;
    svd_vecs = add_bytes(svd_vecs, mat_bytes(rank, 1)?, ORIGIN)?;
    let svd_scratch = faer::linalg::svd::svd_scratch::<f64>(
        rows,
        cols,
        faer::linalg::svd::ComputeSvdVectors::Thin,
        faer::linalg::svd::ComputeSvdVectors::Thin,
        faer::get_global_parallelism(),
        Default::default(),
    )
    .layout()
    .map_err(|_| overflow(ORIGIN))?
    .size();
    let products = mat_bytes(rank, outputs)?
        .checked_add(mat_bytes(cols, outputs)?)
        .ok_or_else(|| overflow(ORIGIN))?;
    centered
        .checked_add(svd_vecs)
        .and_then(|b| b.checked_add(svd_scratch.max(products)))
        .ok_or_else(|| overflow(ORIGIN))
}
