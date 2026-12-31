use its_core::{Error, MemoryPermit, RunContext};

use super::{
    Matrix, add_bytes, checkpoint, column_mean, column_std_pop, invalid, overflow, vec_bytes,
};

const ORIGIN: &str = "SVR";

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Gamma {
    Scale,
    Value(f64),
}

#[derive(Debug, Clone, Copy)]
pub struct SvrConfig {
    pub gamma: Gamma,
    pub c: f64,
    pub epsilon: f64,
    pub tol: f64,
    pub max_iter: usize,
}

/// RBF 核 `epsilon`-SVR，使用 LIBSVM `2n` 变量 WSS3 二阶 SMO 求解。
#[derive(Debug)]
pub struct Svr {
    gamma: f64,
    epsilon: f64,
    support: Vec<usize>,
    support_vectors: Vec<Vec<f64>>,
    dual_coefficients: Vec<f64>,
    intercept: f64,
    _permit: MemoryPermit,
}

impl Svr {
    pub fn fit(
        design: Matrix<'_>,
        labels: Matrix<'_>,
        config: SvrConfig,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        let rows = design.rows();
        let cols = design.cols();
        if rows != labels.rows() {
            return Err(invalid("labels", ORIGIN, "特征和标签的样本数不同"));
        }
        if labels.cols() != 1 {
            return Err(invalid(
                "labels",
                ORIGIN,
                "multi-task / 1d array: SVR 仅支持单目标标签",
            ));
        }
        if !config.c.is_finite()
            || config.c <= 0.0
            || !config.epsilon.is_finite()
            || config.epsilon < 0.0
            || !config.tol.is_finite()
            || config.tol <= 0.0
            || config.max_iter == 0
        {
            return Err(invalid(
                "parameters",
                ORIGIN,
                "C、epsilon、tol 或 max_iter 无效",
            ));
        }

        let gamma = match config.gamma {
            Gamma::Scale => {
                let flat = design.as_slice();
                let mean = column_mean(flat.iter().copied(), ORIGIN, ctx)?;
                let std = column_std_pop(flat.iter().copied(), mean, ORIGIN, ctx)?;
                let var = std * std;
                if !var.is_finite() || var <= 0.0 {
                    return Err(invalid("gamma", ORIGIN, "gamma='scale' 需要非零有限方差"));
                }
                1.0 / ((cols as f64) * var)
            }
            Gamma::Value(g) => {
                if !g.is_finite() || g <= 0.0 {
                    return Err(invalid("gamma", ORIGIN, "gamma 必须为正有限数"));
                }
                g
            }
        };

        // 与 LIBSVM `typedef float Qfloat` 一致：核矩阵缓存存为 f32，梯度、对偶系数与预测保持 f64。
        let kernel_bytes = vec_bytes::<f32>(
            rows.checked_mul(rows).ok_or_else(|| overflow(ORIGIN))?,
            ORIGIN,
        )?;
        let work_permit = ctx.reserve(kernel_bytes)?;
        let mut kernel = vec![0.0_f32; rows * rows];
        for i in 0..rows {
            checkpoint(i, ctx)?;
            kernel[i * rows + i] = 1.0_f32;
            let xi = design.row(i);
            for j in (i + 1)..rows {
                let dist2 = sq_dist(xi, design.row(j));
                let val = (-gamma * dist2).exp() as f32;
                kernel[i * rows + j] = val;
                kernel[j * rows + i] = val;
            }
        }

        let y = labels.as_slice();
        let l = 2 * rows;
        let c = config.c;
        let eps = config.epsilon;
        let mut alpha = vec![0.0_f64; l];
        let mut g = vec![0.0_f64; l];
        for i in 0..rows {
            g[i] = eps - y[i];
            g[rows + i] = eps + y[i];
        }
        let sign = |k: usize| -> f64 { if k < rows { 1.0 } else { -1.0 } };

        for iter in 0..config.max_iter {
            if iter % 64 == 0 {
                ctx.check()?;
            }
            if iter > 0 && iter % 1000 == 0 {
                recompute_gradient(&kernel, y, &alpha, rows, eps, &mut g);
            }
            let mut g_max = f64::NEG_INFINITY;
            let mut g_min = f64::INFINITY;
            let mut i_idx = None;
            for k in 0..l {
                let is_up = (k < rows && alpha[k] < c) || (k >= rows && alpha[k] > 0.0);
                if is_up {
                    let grad = -sign(k) * g[k];
                    if grad >= g_max {
                        g_max = grad;
                        i_idx = Some(k);
                    }
                }
            }
            let Some(i) = i_idx else {
                break;
            };
            let ii = i % rows;
            let mut obj_diff_min = f64::INFINITY;
            let mut j_idx = None;
            for k in 0..l {
                let is_low = (k < rows && alpha[k] > 0.0) || (k >= rows && alpha[k] < c);
                if is_low {
                    let grad = -sign(k) * g[k];
                    if grad <= g_min {
                        g_min = grad;
                    }
                    if grad < g_max {
                        let kk = k % rows;
                        let b = g_max - grad;
                        let a = kernel[ii * rows + ii] as f64 + kernel[kk * rows + kk] as f64
                            - 2.0 * kernel[ii * rows + kk] as f64;
                        let quad = if a > 0.0 { a } else { 1e-12 };
                        let obj_diff = -(b * b) / quad;
                        if obj_diff <= obj_diff_min {
                            obj_diff_min = obj_diff;
                            j_idx = Some(k);
                        }
                    }
                }
            }
            if g_max - g_min < config.tol {
                break;
            }
            let Some(j) = j_idx else {
                break;
            };
            let jj = j % rows;
            let si = sign(i);
            let sj = sign(j);
            let old_ai = alpha[i];
            let old_aj = alpha[j];
            let a = kernel[ii * rows + ii] as f64 + kernel[jj * rows + jj] as f64
                - 2.0 * kernel[ii * rows + jj] as f64;
            let quad_coef = if a > 0.0 { a } else { 1e-12 };

            if si != sj {
                let delta = (-g[i] - g[j]) / quad_coef;
                let diff = old_ai - old_aj;
                let mut ai = old_ai + delta;
                let mut aj = old_aj + delta;
                if diff > 0.0 {
                    if aj < 0.0 {
                        aj = 0.0;
                        ai = diff;
                    }
                } else if ai < 0.0 {
                    ai = 0.0;
                    aj = -diff;
                }
                if diff > 0.0 {
                    if ai > c {
                        ai = c;
                        aj = c - diff;
                    }
                } else if aj > c {
                    aj = c;
                    ai = c + diff;
                }
                alpha[i] = ai;
                alpha[j] = aj;
            } else {
                let delta = (g[i] - g[j]) / quad_coef;
                let sum = old_ai + old_aj;
                let mut ai = old_ai - delta;
                let mut aj = old_aj + delta;
                if sum > c {
                    if ai > c {
                        ai = c;
                        aj = sum - c;
                    }
                } else if aj < 0.0 {
                    aj = 0.0;
                    ai = sum;
                }
                if sum > c {
                    if aj > c {
                        aj = c;
                        ai = sum - c;
                    }
                } else if ai < 0.0 {
                    ai = 0.0;
                    aj = sum;
                }
                alpha[i] = ai;
                alpha[j] = aj;
            }

            let di = alpha[i] - old_ai;
            let dj = alpha[j] - old_aj;
            if di != 0.0 || dj != 0.0 {
                for k in 0..l {
                    let kk = k % rows;
                    let sk = sign(k);
                    g[k] += sk
                        * (si * kernel[kk * rows + ii] as f64 * di
                            + sj * kernel[kk * rows + jj] as f64 * dj);
                }
            }
        }

        recompute_gradient(&kernel, y, &alpha, rows, eps, &mut g);
        let intercept = calculate_intercept(&alpha, &g, rows, c);
        drop(work_permit);
        drop(kernel);

        let mut support = Vec::new();
        let mut support_vectors = Vec::new();
        let mut dual_coefficients = Vec::new();
        for i in 0..rows {
            let beta = alpha[i] - alpha[rows + i];
            if beta != 0.0 {
                support.push(i);
                support_vectors.push(design.row(i).to_vec());
                dual_coefficients.push(beta);
            }
        }

        Self::from_parts(
            gamma,
            eps,
            support,
            support_vectors,
            dual_coefficients,
            intercept,
            ctx,
        )
    }

    pub fn from_parts(
        gamma: f64,
        epsilon: f64,
        support: Vec<usize>,
        support_vectors: Vec<Vec<f64>>,
        dual_coefficients: Vec<f64>,
        intercept: f64,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        if !gamma.is_finite() || gamma <= 0.0 {
            return Err(invalid("gamma", ORIGIN, "gamma 必须为正有限数"));
        }
        if !epsilon.is_finite() || epsilon < 0.0 {
            return Err(invalid("epsilon", ORIGIN, "epsilon 必须为非负有限数"));
        }
        if !intercept.is_finite() {
            return Err(invalid("intercept", ORIGIN, "截距必须为有限数"));
        }
        if support.len() != support_vectors.len() || support.len() != dual_coefficients.len() {
            return Err(invalid("support", ORIGIN, "支持向量与对偶系数长度不一致"));
        }
        if support.windows(2).any(|w| w[0] >= w[1]) {
            return Err(invalid("support", ORIGIN, "支持索引必须严格升序"));
        }
        let features = support_vectors.first().map_or(0, Vec::len);
        for sv in &support_vectors {
            if sv.len() != features || features == 0 || !sv.iter().all(|v| v.is_finite()) {
                return Err(invalid(
                    "support_vectors",
                    ORIGIN,
                    "支持向量必须等宽且为有限数",
                ));
            }
        }
        if !dual_coefficients.iter().all(|v| v.is_finite()) {
            return Err(invalid("dual_coefficients", ORIGIN, "对偶系数必须为有限数"));
        }
        let mut bytes = vec_bytes::<usize>(support.len(), ORIGIN)?;
        bytes = add_bytes(
            bytes,
            vec_bytes::<Vec<f64>>(support_vectors.len(), ORIGIN)?,
            ORIGIN,
        )?;
        bytes = add_bytes(
            bytes,
            vec_bytes::<f64>(dual_coefficients.len(), ORIGIN)?,
            ORIGIN,
        )?;
        for sv in &support_vectors {
            bytes = add_bytes(bytes, vec_bytes::<f64>(sv.len(), ORIGIN)?, ORIGIN)?;
        }
        let permit = ctx.reserve(bytes)?;
        Ok(Self {
            gamma,
            epsilon,
            support,
            support_vectors,
            dual_coefficients,
            intercept,
            _permit: permit,
        })
    }

    pub fn gamma(&self) -> f64 {
        self.gamma
    }

    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    pub fn support(&self) -> &[usize] {
        &self.support
    }

    pub fn support_vectors(&self) -> &[Vec<f64>] {
        &self.support_vectors
    }

    pub fn dual_coefficients(&self) -> &[f64] {
        &self.dual_coefficients
    }

    pub fn intercept(&self) -> f64 {
        self.intercept
    }

    pub fn epsilon_loss(
        &self,
        design: Matrix<'_>,
        labels: Matrix<'_>,
        ctx: &RunContext,
    ) -> Result<Vec<f64>, Error> {
        if labels.cols() != 1 || labels.rows() != design.rows() {
            return Err(invalid("labels", ORIGIN, "标签维度与设计矩阵不符"));
        }
        let pred = self.predict(design, ctx)?;
        Ok(pred
            .into_iter()
            .zip(labels.as_slice())
            .map(|(p, &y)| ((p - y).abs() - self.epsilon).max(0.0))
            .collect())
    }

    pub fn predict(&self, queries: Matrix<'_>, ctx: &RunContext) -> Result<Vec<f64>, Error> {
        ctx.check()?;
        if let Some(first) = self.support_vectors.first()
            && queries.cols() != first.len()
        {
            return Err(invalid("queries", ORIGIN, "查询特征数与支持向量不匹配"));
        }
        let rows = queries.rows();
        let _permit = ctx.reserve(vec_bytes::<f64>(rows, ORIGIN)?)?;
        let mut out = Vec::with_capacity(rows);
        for i in 0..rows {
            checkpoint(i, ctx)?;
            let q = queries.row(i);
            let mut sum = self.intercept;
            for (sv, &dual) in self.support_vectors.iter().zip(&self.dual_coefficients) {
                sum += dual * (-self.gamma * sq_dist(q, sv)).exp();
            }
            if !sum.is_finite() {
                return Err(invalid("prediction", ORIGIN, "预测值超出有限数范围"));
            }
            out.push(sum);
        }
        Ok(out)
    }
}

fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

fn recompute_gradient(
    kernel: &[f32],
    y: &[f64],
    alpha: &[f64],
    rows: usize,
    eps: f64,
    g: &mut [f64],
) {
    for i in 0..rows {
        let mut s = 0.0;
        let row = &kernel[i * rows..(i + 1) * rows];
        for j in 0..rows {
            let beta = alpha[j] - alpha[rows + j];
            if beta != 0.0 {
                s += (row[j] as f64) * beta;
            }
        }
        g[i] = s + eps - y[i];
        g[rows + i] = -s + eps + y[i];
    }
}

fn calculate_intercept(alpha: &[f64], g: &[f64], rows: usize, c: f64) -> f64 {
    let mut nr_free = 0usize;
    let mut sum_free = 0.0_f64;
    let mut ub = f64::INFINITY;
    let mut lb = f64::NEG_INFINITY;
    for k in 0..(2 * rows) {
        let sign = if k < rows { 1.0 } else { -1.0 };
        let yg = sign * g[k];
        if alpha[k] >= c {
            if sign < 0.0 {
                ub = ub.min(yg);
            } else {
                lb = lb.max(yg);
            }
        } else if alpha[k] <= 0.0 {
            if sign > 0.0 {
                ub = ub.min(yg);
            } else {
                lb = lb.max(yg);
            }
        } else {
            nr_free += 1;
            sum_free += yg;
        }
    }
    let rho = if nr_free > 0 {
        sum_free / (nr_free as f64)
    } else {
        0.5 * (ub + lb)
    };
    -rho
}
