use its_core::{Error, MemoryPermit, RunContext};

use super::{Matrix, add_bytes, checkpoint, column_mean, dot_raw, invalid, overflow, vec_bytes};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CvSplit {
    KFold {
        n_splits: usize,
    },
    TimeSeriesSplit {
        n_splits: usize,
        test_size: usize,
        gap: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fold {
    pub train: Vec<usize>,
    pub validation: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct RegularizedConfig {
    pub alphas: Vec<f64>,
    pub l1_ratios: Vec<f64>,
    pub fit_intercept: bool,
    pub max_iter: usize,
    pub tol: f64,
    pub cv: CvSplit,
}

/// 循环坐标下降正则化回归（LassoCV / ElasticNetCV），仅支持单目标。
#[derive(Debug)]
pub struct RegularizedModel {
    coefficients: Vec<f64>,
    intercept: f64,
    alpha: f64,
    l1_ratio: f64,
    alphas: Vec<f64>,
    ratios: Vec<f64>,
    folds: Vec<Fold>,
    coefficient_path: Vec<Vec<Vec<f64>>>,
    mse_path: Vec<Vec<Vec<f64>>>,
    active: Vec<usize>,
    _permit: MemoryPermit,
}

impl RegularizedModel {
    pub fn fit(
        design: Matrix<'_>,
        labels: Matrix<'_>,
        config: &RegularizedConfig,
        origin: &str,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        let rows = design.rows();
        let cols = design.cols();
        if rows != labels.rows() {
            return Err(invalid("labels", origin, "特征和标签的样本数不同"));
        }
        if labels.cols() != 1 {
            return Err(invalid(
                "labels",
                origin,
                "multi-task / 1d array: 正则化回归仅支持单目标标签",
            ));
        }
        if config.alphas.is_empty() || config.alphas.iter().any(|&a| !a.is_finite() || a <= 0.0) {
            return Err(invalid("alphas", origin, "alphas 必须非空且为正有限数"));
        }
        if config.l1_ratios.is_empty()
            || config
                .l1_ratios
                .iter()
                .any(|&r| !r.is_finite() || r <= 0.0 || r > 1.0)
        {
            return Err(invalid(
                "l1_ratio",
                origin,
                "l1_ratio 必须非空且位于 (0, 1]",
            ));
        }
        if config.max_iter == 0 || !config.tol.is_finite() || config.tol <= 0.0 {
            return Err(invalid(
                "tol",
                origin,
                "max_iter 必须大于 0 且 tol 为正有限数",
            ));
        }

        let mut alphas = config.alphas.clone();
        alphas.sort_by(|a, b| b.total_cmp(a));
        let ratios = config.l1_ratios.clone();
        let folds = build_folds(rows, config.cv, origin, ctx)?;
        let y_all = labels.as_slice();

        let n_ratios = ratios.len();
        let n_alphas = alphas.len();
        let n_folds = folds.len();
        let mut mse_path = vec![vec![vec![0.0; n_folds]; n_alphas]; n_ratios];

        // 每折独立中心化，严禁泄露验证折统计量。
        for (f_idx, fold) in folds.iter().enumerate() {
            ctx.check()?;
            let (xc, x_mean, yc, y_mean) = center_subset(
                design,
                y_all,
                &fold.train,
                config.fit_intercept,
                origin,
                ctx,
            )?;
            let col_norm_sq = compute_col_norm_sq(&xc, fold.train.len(), cols);
            for (r_idx, &l1_ratio) in ratios.iter().enumerate() {
                let path = solve_cd_path(
                    &xc,
                    &yc,
                    &col_norm_sq,
                    fold.train.len(),
                    cols,
                    &alphas,
                    l1_ratio,
                    config.max_iter,
                    config.tol,
                    ctx,
                )?;
                for (a_idx, w) in path.iter().enumerate() {
                    let mut sq_err = 0.0;
                    for &vi in &fold.validation {
                        let row = design.row(vi);
                        let mut pred = y_mean;
                        for j in 0..cols {
                            pred += (row[j] - x_mean[j]) * w[j];
                        }
                        let diff = pred - y_all[vi];
                        sq_err += diff * diff;
                    }
                    let mse = sq_err / (fold.validation.len() as f64);
                    if !mse.is_finite() {
                        return Err(invalid("mse_path", origin, "折验证 MSE 非有限"));
                    }
                    mse_path[r_idx][a_idx][f_idx] = mse;
                }
            }
        }

        let mut best_r = 0usize;
        let mut best_a = 0usize;
        let mut best_mse = f64::INFINITY;
        for (r_idx, ratio_mse) in mse_path.iter().enumerate() {
            for (a_idx, alpha_mse) in ratio_mse.iter().enumerate() {
                let mean_mse = alpha_mse.iter().sum::<f64>() / (n_folds as f64);
                if mean_mse < best_mse {
                    best_mse = mean_mse;
                    best_r = r_idx;
                    best_a = a_idx;
                }
            }
        }

        let full_indices: Vec<usize> = (0..rows).collect();
        let (xc_full, x_mean_full, yc_full, y_mean_full) = center_subset(
            design,
            y_all,
            &full_indices,
            config.fit_intercept,
            origin,
            ctx,
        )?;
        let col_norm_sq_full = compute_col_norm_sq(&xc_full, rows, cols);
        let mut coefficient_path = Vec::with_capacity(n_ratios);
        for &l1_ratio in &ratios {
            let path = solve_cd_path(
                &xc_full,
                &yc_full,
                &col_norm_sq_full,
                rows,
                cols,
                &alphas,
                l1_ratio,
                config.max_iter,
                config.tol,
                ctx,
            )?;
            coefficient_path.push(path);
        }

        let coefficients = coefficient_path[best_r][best_a].clone();
        let intercept = if config.fit_intercept {
            y_mean_full - dot_raw(&x_mean_full, &coefficients)
        } else {
            0.0
        };
        if !intercept.is_finite() {
            return Err(invalid("intercept", origin, "截距超出有限数范围"));
        }
        let alpha = alphas[best_a];
        let l1_ratio = ratios[best_r];
        let active: Vec<usize> = coefficients
            .iter()
            .enumerate()
            .filter_map(|(i, &w)| if w != 0.0 { Some(i) } else { None })
            .collect();
        let permit = ctx.reserve(kept_bytes(
            &coefficients,
            &alphas,
            &ratios,
            &folds,
            &coefficient_path,
            &mse_path,
            &active,
            origin,
        )?)?;
        Ok(Self {
            coefficients,
            intercept,
            alpha,
            l1_ratio,
            alphas,
            ratios,
            folds,
            coefficient_path,
            mse_path,
            active,
            _permit: permit,
        })
    }

    pub fn from_parts(
        coefficients: Vec<f64>,
        intercept: f64,
        alpha: f64,
        l1_ratio: f64,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        if coefficients.is_empty() || !coefficients.iter().all(|v| v.is_finite()) {
            return Err(invalid(
                "coefficients",
                "Regularized",
                "系数必须非空且为有限数",
            ));
        }
        if !intercept.is_finite() || !alpha.is_finite() || alpha <= 0.0 {
            return Err(invalid("alpha", "Regularized", "截距或 alpha 无效"));
        }
        if !l1_ratio.is_finite() || l1_ratio <= 0.0 || l1_ratio > 1.0 {
            return Err(invalid(
                "l1_ratio",
                "Regularized",
                "l1_ratio 必须位于 (0, 1]",
            ));
        }
        let active: Vec<usize> = coefficients
            .iter()
            .enumerate()
            .filter_map(|(i, &w)| if w != 0.0 { Some(i) } else { None })
            .collect();
        let bytes = vec_bytes::<f64>(coefficients.len(), "Regularized")?
            .checked_add(vec_bytes::<usize>(active.len(), "Regularized")?)
            .ok_or_else(|| overflow("Regularized"))?;
        let permit = ctx.reserve(bytes)?;
        Ok(Self {
            coefficients,
            intercept,
            alpha,
            l1_ratio,
            alphas: vec![alpha],
            ratios: vec![l1_ratio],
            folds: Vec::new(),
            coefficient_path: Vec::new(),
            mse_path: Vec::new(),
            active,
            _permit: permit,
        })
    }

    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    pub fn intercept(&self) -> f64 {
        self.intercept
    }

    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    pub fn l1_ratio(&self) -> f64 {
        self.l1_ratio
    }

    pub fn alphas(&self) -> &[f64] {
        &self.alphas
    }

    pub fn ratios(&self) -> &[f64] {
        &self.ratios
    }

    pub fn folds(&self) -> &[Fold] {
        &self.folds
    }

    pub fn coefficient_path(&self) -> &[Vec<Vec<f64>>] {
        &self.coefficient_path
    }

    pub fn mse_path(&self) -> &[Vec<Vec<f64>>] {
        &self.mse_path
    }

    pub fn active(&self) -> &[usize] {
        &self.active
    }

    pub fn predict(&self, design: Matrix<'_>, ctx: &RunContext) -> Result<Vec<f64>, Error> {
        ctx.check()?;
        if design.cols() != self.coefficients.len() {
            return Err(invalid("design", "Regularized", "预测特征数与系数不匹配"));
        }
        let rows = design.rows();
        let _permit = ctx.reserve(vec_bytes::<f64>(rows, "Regularized")?)?;
        let mut out = Vec::with_capacity(rows);
        for i in 0..rows {
            checkpoint(i, ctx)?;
            let val = dot_raw(design.row(i), &self.coefficients) + self.intercept;
            if !val.is_finite() {
                return Err(invalid("prediction", "Regularized", "预测值超出有限数范围"));
            }
            out.push(val);
        }
        Ok(out)
    }
}

pub fn build_folds(
    n_samples: usize,
    cv: CvSplit,
    origin: &str,
    ctx: &RunContext,
) -> Result<Vec<Fold>, Error> {
    ctx.check()?;
    match cv {
        CvSplit::KFold { n_splits } => {
            if n_splits < 2 || n_splits > n_samples {
                return Err(invalid("cv", origin, "KFold 折数必须位于 [2, n_samples]"));
            }
            let base = n_samples / n_splits;
            let rem = n_samples % n_splits;
            let mut folds = Vec::with_capacity(n_splits);
            let mut start = 0usize;
            for i in 0..n_splits {
                let len = base + usize::from(i < rem);
                let end = start + len;
                let validation: Vec<usize> = (start..end).collect();
                let mut train = Vec::with_capacity(n_samples - len);
                train.extend(0..start);
                train.extend(end..n_samples);
                folds.push(Fold { train, validation });
                start = end;
            }
            Ok(folds)
        }
        CvSplit::TimeSeriesSplit {
            n_splits,
            test_size,
            gap,
        } => {
            if n_splits < 1 || test_size < 1 {
                return Err(invalid("cv", origin, "TimeSeriesSplit 参数必须为正整数"));
            }
            let test_span = n_splits
                .checked_mul(test_size)
                .ok_or_else(|| overflow(origin))?;
            if test_span >= n_samples {
                return Err(invalid("cv", origin, "TimeSeriesSplit 验证区间超出样本数"));
            }
            let first_start = n_samples - test_span;
            if first_start <= gap {
                return Err(invalid("cv", origin, "TimeSeriesSplit 首个训练折为空"));
            }
            let mut folds = Vec::with_capacity(n_splits);
            for i in 0..n_splits {
                let val_start = first_start + i * test_size;
                let val_end = val_start + test_size;
                let train_end = val_start - gap;
                folds.push(Fold {
                    train: (0..train_end).collect(),
                    validation: (val_start..val_end).collect(),
                });
            }
            Ok(folds)
        }
    }
}

fn center_subset(
    design: Matrix<'_>,
    y: &[f64],
    indices: &[usize],
    fit_intercept: bool,
    origin: &str,
    ctx: &RunContext,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, f64), Error> {
    let n = indices.len();
    let cols = design.cols();
    let mut x_mean = vec![0.0; cols];
    let mut xc = Vec::with_capacity(n * cols);
    for (j, mean_slot) in x_mean.iter_mut().enumerate() {
        let iter = indices.iter().map(|&idx| design.row(idx)[j]);
        let mean = if fit_intercept {
            column_mean(iter.clone(), origin, ctx)?
        } else {
            0.0
        };
        *mean_slot = mean;
        for val in iter {
            xc.push(val - mean);
        }
    }
    let y_iter = indices.iter().map(|&idx| y[idx]);
    let y_mean = if fit_intercept {
        column_mean(y_iter.clone(), origin, ctx)?
    } else {
        0.0
    };
    let yc: Vec<f64> = y_iter.map(|v| v - y_mean).collect();
    Ok((xc, x_mean, yc, y_mean))
}

fn compute_col_norm_sq(xc: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    (0..cols)
        .map(|j| {
            let col = &xc[j * rows..(j + 1) * rows];
            col.iter().map(|v| v * v).sum()
        })
        .collect()
}

fn soft_threshold(z: f64, gamma: f64) -> f64 {
    if z > gamma {
        z - gamma
    } else if z < -gamma {
        z + gamma
    } else {
        0.0
    }
}

fn refresh_residual(xc: &[f64], yc: &[f64], w: &[f64], rows: usize, r: &mut [f64]) {
    r.copy_from_slice(yc);
    for (j, &wj) in w.iter().enumerate() {
        if wj == 0.0 {
            continue;
        }
        let col = &xc[j * rows..(j + 1) * rows];
        for (ri, &xi) in r.iter_mut().zip(col) {
            *ri -= wj * xi;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_cd_path(
    xc: &[f64],
    yc: &[f64],
    col_norm_sq: &[f64],
    rows: usize,
    cols: usize,
    alphas_desc: &[f64],
    l1_ratio: f64,
    max_iter: usize,
    tol: f64,
    ctx: &RunContext,
) -> Result<Vec<Vec<f64>>, Error> {
    let n = rows as f64;
    let y_norm2: f64 = yc.iter().map(|v| v * v).sum();
    let gap_tol = tol * y_norm2;
    let mut w = vec![0.0_f64; cols];
    let mut r = yc.to_vec();
    let mut path = Vec::with_capacity(alphas_desc.len());

    for &alpha in alphas_desc {
        ctx.check()?;
        let alpha_n = n * alpha * l1_ratio;
        let beta_n = n * alpha * (1.0 - l1_ratio);
        for iter in 0..max_iter {
            if iter % 64 == 0 {
                ctx.check()?;
            }
            if iter > 0 && iter % 500 == 0 {
                refresh_residual(xc, yc, &w, rows, &mut r);
            }
            let mut w_max = 0.0_f64;
            let mut d_w_max = 0.0_f64;
            for j in 0..cols {
                let norm_sq = col_norm_sq[j];
                if norm_sq == 0.0 {
                    continue;
                }
                let col = &xc[j * rows..(j + 1) * rows];
                let old_w = w[j];
                if old_w != 0.0 {
                    for (ri, &xi) in r.iter_mut().zip(col) {
                        *ri += old_w * xi;
                    }
                }
                let tmp = dot_raw(col, &r);
                let new_w = soft_threshold(tmp, alpha_n) / (norm_sq + beta_n);
                if new_w != 0.0 {
                    for (ri, &xi) in r.iter_mut().zip(col) {
                        *ri -= new_w * xi;
                    }
                }
                w[j] = new_w;
                d_w_max = d_w_max.max((new_w - old_w).abs());
                w_max = w_max.max(new_w.abs());
            }

            if w_max == 0.0 || d_w_max == 0.0 || d_w_max / w_max < tol || d_w_max < tol {
                refresh_residual(xc, yc, &w, rows, &mut r);
                let gap = elastic_net_duality_gap(xc, yc, &r, &w, rows, cols, alpha_n, beta_n);
                if gap <= gap_tol {
                    break;
                }
            }
        }
        if !w.iter().all(|v| v.is_finite()) {
            return Err(invalid(
                "coefficients",
                "Regularized",
                "坐标下降出现非有限系数",
            ));
        }
        path.push(w.clone());
    }
    Ok(path)
}

#[allow(clippy::too_many_arguments)]
fn elastic_net_duality_gap(
    xc: &[f64],
    yc: &[f64],
    r: &[f64],
    w: &[f64],
    rows: usize,
    cols: usize,
    alpha_n: f64,
    beta_n: f64,
) -> f64 {
    let r_norm2: f64 = r.iter().map(|v| v * v).sum();
    let w_norm2: f64 = w.iter().map(|v| v * v).sum();
    let w_l1: f64 = w.iter().map(|v| v.abs()).sum();
    let ry = dot_raw(r, yc);
    let mut dual_norm_xta = 0.0_f64;
    for j in 0..cols {
        let col = &xc[j * rows..(j + 1) * rows];
        let val = (dot_raw(col, r) - beta_n * w[j]).abs();
        dual_norm_xta = dual_norm_xta.max(val);
    }
    let (scale, base) = if dual_norm_xta > alpha_n {
        let s = alpha_n / dual_norm_xta;
        (s, 0.5 * (r_norm2 + r_norm2 * s * s))
    } else {
        (1.0, r_norm2)
    };
    base + alpha_n * w_l1 - scale * ry + 0.5 * beta_n * (1.0 + scale * scale) * w_norm2
}

#[allow(clippy::too_many_arguments)]
fn kept_bytes(
    coefficients: &[f64],
    alphas: &[f64],
    ratios: &[f64],
    folds: &[Fold],
    coefficient_path: &[Vec<Vec<f64>>],
    mse_path: &[Vec<Vec<f64>>],
    active: &[usize],
    origin: &str,
) -> Result<usize, Error> {
    let mut bytes = vec_bytes::<f64>(coefficients.len(), origin)?;
    bytes = add_bytes(bytes, vec_bytes::<f64>(alphas.len(), origin)?, origin)?;
    bytes = add_bytes(bytes, vec_bytes::<f64>(ratios.len(), origin)?, origin)?;
    bytes = add_bytes(bytes, vec_bytes::<usize>(active.len(), origin)?, origin)?;
    for fold in folds {
        bytes = add_bytes(
            bytes,
            vec_bytes::<usize>(fold.train.len() + fold.validation.len(), origin)?,
            origin,
        )?;
    }
    for r in coefficient_path {
        for a in r {
            bytes = add_bytes(bytes, vec_bytes::<f64>(a.len(), origin)?, origin)?;
        }
    }
    for r in mse_path {
        for a in r {
            bytes = add_bytes(bytes, vec_bytes::<f64>(a.len(), origin)?, origin)?;
        }
    }
    Ok(bytes)
}
