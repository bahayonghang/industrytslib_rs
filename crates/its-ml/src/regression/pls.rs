use faer::{Mat, MatRef};
use its_core::{Error, MemoryPermit, RunContext};

use super::{
    checkpoint, column_mean, column_std_sample, dot_raw, invalid, overflow, regression_metrics,
    vec_bytes,
};

const ORIGIN: &str = "PLS";
const STATS: [&str; 6] = ["last", "mean", "std", "min", "max", "slope"];

#[derive(Debug)]
pub struct SummaryResult {
    /// 行主序 `rows × (6 * lags.len())`，按 `f64` 计算后以 `f32` 归档。
    pub summary: Vec<f32>,
    pub rows: usize,
    pub columns: Vec<String>,
}

/// 生成 `direct:external:pls` 控制窗口摘要特征，按 `f64` 计算后归档为 `f32`。
/// 斜率轴使用 `linspace(-1, 1, window)`，标准差使用总体口径 (`ddof=0`)。
pub fn summarize_control_windows(
    values: &[f64],
    history: usize,
    window: usize,
    lags: &[usize],
    ctx: &RunContext,
) -> Result<SummaryResult, Error> {
    ctx.check()?;
    if window < 2 || lags.is_empty() {
        return Err(invalid(
            "window",
            ORIGIN,
            "窗口长度需至少为 2 且滞后列表非空",
        ));
    }
    let max_lag = *lags.iter().max().expect("已检查非空");
    let required = window
        .checked_add(max_lag)
        .ok_or_else(|| overflow(ORIGIN))?;
    if history < required || values.len() <= history {
        return Err(invalid("history", ORIGIN, "历史长度或序列长度不足"));
    }
    if !values.iter().all(|v| v.is_finite()) {
        return Err(invalid("values", ORIGIN, "序列含非有限值"));
    }

    let rows = values.len() - history;
    let n_lags = lags.len();
    let cols = STATS.len() * n_lags;
    let mut columns = Vec::with_capacity(cols);
    for stat in STATS {
        for &lag in lags {
            columns.push(format!("{stat}__lag_{lag}"));
        }
    }

    let t: Vec<f64> = (0..window)
        .map(|i| -1.0 + 2.0 * (i as f64) / ((window - 1) as f64))
        .collect();
    let t_ss: f64 = t.iter().map(|v| v * v).sum();

    let total = rows.checked_mul(cols).ok_or_else(|| overflow(ORIGIN))?;
    let _permit = ctx.reserve(vec_bytes::<f32>(total, ORIGIN)?)?;
    let mut summary = vec![0.0_f32; total];
    let w_f64 = window as f64;

    for r in 0..rows {
        checkpoint(r, ctx)?;
        let start = history + r;
        let out_row = &mut summary[r * cols..(r + 1) * cols];
        for (li, &lag) in lags.iter().enumerate() {
            let slice = &values[start - window - lag..start - lag];
            let last = slice[window - 1];
            let mean = slice.iter().sum::<f64>() / w_f64;
            let mut var_sum = 0.0_f64;
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            let mut cov_sum = 0.0_f64;
            for (i, &v) in slice.iter().enumerate() {
                let d = v - mean;
                var_sum += d * d;
                cov_sum += t[i] * d;
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let std = (var_sum / w_f64).sqrt();
            let slope = cov_sum / t_ss;
            out_row[li] = last as f32;
            out_row[n_lags + li] = mean as f32;
            out_row[2 * n_lags + li] = std as f32;
            out_row[3 * n_lags + li] = min_v as f32;
            out_row[4 * n_lags + li] = max_v as f32;
            out_row[5 * n_lags + li] = slope as f32;
        }
    }
    Ok(SummaryResult {
        summary,
        rows,
        columns,
    })
}

/// `f32` 中位数填补器，保持 `keep_empty_features=true`（训练全空列填 0.0）。
#[derive(Debug, Clone)]
pub struct MedianImputer {
    medians: Vec<f32>,
}

impl MedianImputer {
    pub fn fit(data: &[f32], rows: usize, cols: usize, ctx: &RunContext) -> Result<Self, Error> {
        ctx.check()?;
        if rows == 0 || cols == 0 || data.len() != rows * cols {
            return Err(invalid("shape", ORIGIN, "填补输入维度无效"));
        }
        let mut medians = Vec::with_capacity(cols);
        let mut buf = Vec::with_capacity(rows);
        for j in 0..cols {
            checkpoint(j, ctx)?;
            buf.clear();
            for r in 0..rows {
                let v = data[r * cols + j];
                if v.is_finite() {
                    buf.push(v);
                } else if !v.is_nan() {
                    return Err(invalid("data", ORIGIN, "摘要特征含无穷值"));
                }
            }
            if buf.is_empty() {
                medians.push(0.0_f32);
            } else {
                buf.sort_by(|a, b| a.total_cmp(b));
                let mid = buf.len() / 2;
                let med = if buf.len() % 2 == 1 {
                    buf[mid]
                } else {
                    (buf[mid - 1] + buf[mid]) * 0.5
                };
                medians.push(med);
            }
        }
        Ok(Self { medians })
    }

    pub fn from_medians(medians: Vec<f32>, ctx: &RunContext) -> Result<Self, Error> {
        ctx.check()?;
        if medians.is_empty() || !medians.iter().all(|v| v.is_finite()) {
            return Err(invalid("medians", ORIGIN, "中位数向量必须非空且为有限数"));
        }
        Ok(Self { medians })
    }

    pub fn medians(&self) -> &[f32] {
        &self.medians
    }

    pub fn transform(
        &self,
        data: &[f32],
        rows: usize,
        cols: usize,
        ctx: &RunContext,
    ) -> Result<Vec<f32>, Error> {
        ctx.check()?;
        if cols != self.medians.len() || data.len() != rows * cols {
            return Err(invalid("shape", ORIGIN, "填补转换维度不匹配"));
        }
        let mut out = Vec::with_capacity(data.len());
        for (i, &v) in data.iter().enumerate() {
            checkpoint(i, ctx)?;
            if v.is_nan() {
                out.push(self.medians[i % cols]);
            } else if v.is_finite() {
                out.push(v);
            } else {
                return Err(invalid("data", ORIGIN, "摘要特征含无穷值"));
            }
        }
        Ok(out)
    }
}

/// NIPALS 偏最小二乘回归（`PLSRegression`），`f64` 拟合，`f32` 中心化便携预测。
#[derive(Debug)]
pub struct PlsModel {
    x_mean: Vec<f64>,
    x_std: Vec<f64>,
    y_mean: Vec<f64>,
    y_std: Vec<f64>,
    components: usize,
    coefficients: Vec<Vec<f64>>,
    intercept: Vec<f64>,
    _permit: MemoryPermit,
}

impl PlsModel {
    #[allow(clippy::too_many_arguments)]
    pub fn fit(
        x_f32: &[f32],
        y: &[f64],
        rows: usize,
        features: usize,
        outputs: usize,
        components: usize,
        scale: bool,
        max_iter: usize,
        tol: f64,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        if rows < 2 || features == 0 || outputs == 0 {
            return Err(invalid(
                "shape",
                ORIGIN,
                "PLS 训练样本至少需要 2 行且列非空",
            ));
        }
        if x_f32.len() != rows * features || y.len() != rows * outputs {
            return Err(invalid("shape", ORIGIN, "特征或目标长度与维度不符"));
        }
        if components == 0 || components > features.min(rows - 1) {
            return Err(invalid("components", ORIGIN, "主成分数超出有效范围"));
        }
        if max_iter == 0 || !tol.is_finite() || tol <= 0.0 {
            return Err(invalid("tol", ORIGIN, "max_iter 或 tol 无效"));
        }

        let x_f64: Vec<f64> = x_f32.iter().map(|&v| v as f64).collect();
        let mut x_mean = Vec::with_capacity(features);
        let mut x_std = Vec::with_capacity(features);
        let mut xk = vec![0.0_f64; rows * features];
        for j in 0..features {
            let iter = (0..rows).map(|r| x_f64[r * features + j]);
            let m = column_mean(iter.clone(), ORIGIN, ctx)?;
            let s = if scale {
                let raw_s = column_std_sample(iter.clone(), m, ORIGIN, ctx)?;
                if raw_s == 0.0 { 1.0 } else { raw_s }
            } else {
                1.0
            };
            x_mean.push(m);
            x_std.push(s);
            for (r, v) in iter.enumerate() {
                xk[r * features + j] = (v - m) / s;
            }
        }

        let mut y_mean = Vec::with_capacity(outputs);
        let mut y_std = Vec::with_capacity(outputs);
        let mut yk = vec![0.0_f64; rows * outputs];
        for o in 0..outputs {
            let iter = (0..rows).map(|r| y[r * outputs + o]);
            let m = column_mean(iter.clone(), ORIGIN, ctx)?;
            let s = if scale {
                let raw_s = column_std_sample(iter.clone(), m, ORIGIN, ctx)?;
                if raw_s == 0.0 { 1.0 } else { raw_s }
            } else {
                1.0
            };
            y_mean.push(m);
            y_std.push(s);
            for (r, v) in iter.enumerate() {
                yk[r * outputs + o] = (v - m) / s;
            }
        }

        let mut w_cols: Vec<Vec<f64>> = Vec::with_capacity(components);
        let mut p_cols: Vec<Vec<f64>> = Vec::with_capacity(components);
        let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(components);
        let eps = 10.0 * f64::EPSILON;

        for _k in 0..components {
            ctx.check()?;
            if yk.iter().all(|v| v.abs() <= eps) {
                break;
            }
            // 选择 Yk 中非零的首列作为 y_score 初值（与 sklearn _get_first_singular_vectors_power_method 一致）。
            let Some(y_col_idx) =
                (0..outputs).find(|&o| (0..rows).any(|r| yk[r * outputs + o].abs() > eps))
            else {
                break;
            };
            let mut y_score: Vec<f64> = (0..rows).map(|r| yk[r * outputs + y_col_idx]).collect();
            let mut x_weights = vec![0.0_f64; features];
            let mut x_weights_old = vec![0.0_f64; features];
            let mut y_weights = vec![0.0_f64; outputs];
            let mut x_score = vec![0.0_f64; rows];

            let mut valid = true;
            for _iter in 0..max_iter {
                let y_ss: f64 = y_score.iter().map(|v| v * v).sum();
                if y_ss <= eps {
                    valid = false;
                    break;
                }
                for j in 0..features {
                    let mut s = 0.0;
                    for r in 0..rows {
                        s += xk[r * features + j] * y_score[r];
                    }
                    x_weights[j] = s / y_ss;
                }
                let w_norm = x_weights.iter().map(|v| v * v).sum::<f64>().sqrt();
                if w_norm <= eps {
                    valid = false;
                    break;
                }
                for v in &mut x_weights {
                    *v /= w_norm;
                }
                for r in 0..rows {
                    x_score[r] = dot_raw(&xk[r * features..(r + 1) * features], &x_weights);
                }
                let t_ss: f64 = x_score.iter().map(|v| v * v).sum();
                if t_ss <= eps {
                    valid = false;
                    break;
                }
                for o in 0..outputs {
                    let mut s = 0.0;
                    for r in 0..rows {
                        s += yk[r * outputs + o] * x_score[r];
                    }
                    y_weights[o] = s / t_ss;
                }
                let q_ss: f64 = y_weights.iter().map(|v| v * v).sum();
                if q_ss <= eps {
                    valid = false;
                    break;
                }
                for r in 0..rows {
                    y_score[r] = dot_raw(&yk[r * outputs..(r + 1) * outputs], &y_weights) / q_ss;
                }
                let diff_sq: f64 = x_weights
                    .iter()
                    .zip(&x_weights_old)
                    .map(|(a, b)| {
                        let d = a - b;
                        d * d
                    })
                    .sum();
                if diff_sq.sqrt() < tol {
                    break;
                }
                x_weights_old.copy_from_slice(&x_weights);
            }
            if !valid {
                break;
            }
            // 按最大绝对值分量固定符号，匹配 sklearn `_svd_flip_1d`。
            let max_idx = x_weights
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .map(|(i, _)| i)
                .unwrap_or(0);
            if x_weights[max_idx] < 0.0 {
                for v in &mut x_weights {
                    *v = -*v;
                }
            }

            for r in 0..rows {
                x_score[r] = dot_raw(&xk[r * features..(r + 1) * features], &x_weights);
            }
            let x_score_ss: f64 = x_score.iter().map(|v| v * v).sum();
            if x_score_ss <= eps {
                break;
            }
            let mut x_loadings = vec![0.0_f64; features];
            for j in 0..features {
                let mut s = 0.0;
                for r in 0..rows {
                    s += xk[r * features + j] * x_score[r];
                }
                x_loadings[j] = s / x_score_ss;
            }
            let mut y_loadings = vec![0.0_f64; outputs];
            for o in 0..outputs {
                let mut s = 0.0;
                for r in 0..rows {
                    s += yk[r * outputs + o] * x_score[r];
                }
                y_loadings[o] = s / x_score_ss;
            }

            for r in 0..rows {
                let t = x_score[r];
                for j in 0..features {
                    xk[r * features + j] -= t * x_loadings[j];
                }
                for o in 0..outputs {
                    yk[r * outputs + o] -= t * y_loadings[o];
                }
            }
            w_cols.push(x_weights);
            p_cols.push(x_loadings);
            q_cols.push(y_loadings);
        }

        let n_comp = w_cols.len();
        let coefficients = if n_comp == 0 {
            vec![vec![0.0_f64; features]; outputs]
        } else {
            // p^T * w (n_comp × n_comp) 通过 SVD 求伪逆，计算 x_rotations = w * pinv(p^T * w)。
            let mut ptw_data = vec![0.0_f64; n_comp * n_comp];
            for a in 0..n_comp {
                for b in 0..n_comp {
                    ptw_data[a * n_comp + b] = dot_raw(&p_cols[a], &w_cols[b]);
                }
            }
            let ptw = MatRef::from_row_major_slice(&ptw_data, n_comp, n_comp);
            let svd = ptw
                .thin_svd()
                .map_err(|_| invalid("components", ORIGIN, "PLS 旋转矩阵 SVD 未收敛"))?;
            let s_max = svd.S()[0];
            let cutoff = (n_comp as f64) * f64::EPSILON * s_max;
            let mut pinv = Mat::<f64>::zeros(n_comp, n_comp);
            for k in 0..n_comp {
                let s = svd.S()[k];
                if s_max > 0.0 && s > cutoff {
                    let inv = 1.0 / s;
                    for r in 0..n_comp {
                        for c in 0..n_comp {
                            pinv[(r, c)] += svd.V()[(r, k)] * inv * svd.U()[(c, k)];
                        }
                    }
                }
            }
            let mut w_mat = Mat::<f64>::zeros(features, n_comp);
            let mut q_mat = Mat::<f64>::zeros(outputs, n_comp);
            for k in 0..n_comp {
                for j in 0..features {
                    w_mat[(j, k)] = w_cols[k][j];
                }
                for o in 0..outputs {
                    q_mat[(o, k)] = q_cols[k][o];
                }
            }
            let x_rot = &w_mat * &pinv;
            let coef_scaled = &x_rot * q_mat.transpose();
            let mut coef = Vec::with_capacity(outputs);
            for o in 0..outputs {
                let mut row = Vec::with_capacity(features);
                for j in 0..features {
                    let v = coef_scaled[(j, o)] * y_std[o] / x_std[j];
                    if !v.is_finite() {
                        return Err(invalid("coefficients", ORIGIN, "PLS 系数含非有限值"));
                    }
                    row.push(v);
                }
                coef.push(row);
            }
            coef
        };

        let intercept = y_mean.clone();
        Self::from_parts(
            x_mean,
            x_std,
            y_mean,
            y_std,
            components,
            coefficients,
            intercept,
            ctx,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        x_mean: Vec<f64>,
        x_std: Vec<f64>,
        y_mean: Vec<f64>,
        y_std: Vec<f64>,
        components: usize,
        coefficients: Vec<Vec<f64>>,
        intercept: Vec<f64>,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        let features = x_mean.len();
        let outputs = y_mean.len();
        if features == 0
            || outputs == 0
            || x_std.len() != features
            || y_std.len() != outputs
            || intercept.len() != outputs
            || coefficients.len() != outputs
            || components == 0
        {
            return Err(invalid("shape", ORIGIN, "PLS 模型参数维度不匹配"));
        }
        if !x_mean.iter().all(|v| v.is_finite())
            || !y_mean.iter().all(|v| v.is_finite())
            || !intercept.iter().all(|v| v.is_finite())
            || !x_std.iter().all(|v| v.is_finite() && *v > 0.0)
            || !y_std.iter().all(|v| v.is_finite() && *v > 0.0)
        {
            return Err(invalid("data", ORIGIN, "PLS 缩放或均值参数无效"));
        }
        for row in &coefficients {
            if row.len() != features || !row.iter().all(|v| v.is_finite()) {
                return Err(invalid("coefficients", ORIGIN, "PLS 系数行无效"));
            }
        }
        let bytes = vec_bytes::<f64>(features * 2 + outputs * 3 + outputs * features, ORIGIN)?
            .checked_add(vec_bytes::<Vec<f64>>(outputs, ORIGIN)?)
            .ok_or_else(|| overflow(ORIGIN))?;
        let permit = ctx.reserve(bytes)?;
        Ok(Self {
            x_mean,
            x_std,
            y_mean,
            y_std,
            components,
            coefficients,
            intercept,
            _permit: permit,
        })
    }

    pub fn x_mean(&self) -> &[f64] {
        &self.x_mean
    }

    pub fn x_std(&self) -> &[f64] {
        &self.x_std
    }

    pub fn y_mean(&self) -> &[f64] {
        &self.y_mean
    }

    pub fn y_std(&self) -> &[f64] {
        &self.y_std
    }

    pub fn components(&self) -> usize {
        self.components
    }

    pub fn coefficients(&self) -> &[Vec<f64>] {
        &self.coefficients
    }

    pub fn intercept(&self) -> &[f64] {
        &self.intercept
    }

    /// 便携推理：与上游 `x -= mapping['x_mean']` 一致保留 `f32` 原位中心化边界，
    /// 再以 `f64` 与已含缩放比的 `coefficients` 做点积加 `intercept`。
    pub fn predict_f32_centered(
        &self,
        x_imputed: &[f32],
        rows: usize,
        ctx: &RunContext,
    ) -> Result<Vec<f64>, Error> {
        ctx.check()?;
        let features = self.x_mean.len();
        let outputs = self.intercept.len();
        if x_imputed.len() != rows * features {
            return Err(invalid("shape", ORIGIN, "PLS 预测特征维度不匹配"));
        }
        let total = rows.checked_mul(outputs).ok_or_else(|| overflow(ORIGIN))?;
        let _permit = ctx.reserve(vec_bytes::<f64>(total, ORIGIN)?)?;
        let mut out = Vec::with_capacity(total);
        for r in 0..rows {
            checkpoint(r, ctx)?;
            let row = &x_imputed[r * features..(r + 1) * features];
            for (o, coef) in self.coefficients.iter().enumerate() {
                let mut sum = self.intercept[o];
                for j in 0..features {
                    let centered_f32 = (row[j] as f64 - self.x_mean[j]) as f32;
                    sum += (centered_f32 as f64) * coef[j];
                }
                if !sum.is_finite() {
                    return Err(invalid("prediction", ORIGIN, "PLS 预测值含非有限值"));
                }
                out.push(sum);
            }
        }
        Ok(out)
    }
}

#[derive(Debug)]
pub struct PlsSelection {
    pub imputer: MedianImputer,
    pub model: PlsModel,
    pub candidates: Vec<usize>,
    pub candidate_validation_prediction: Vec<Vec<f64>>,
    pub candidate_rmse: Vec<f64>,
    pub validation_prediction: Vec<f64>,
}

/// 候选主成分按 `[min(features, train_rows - 1)]` 过滤，以验证集 RMSE 选优。
#[allow(clippy::too_many_arguments)]
pub fn select_pls_grid(
    train_raw: &[f32],
    train_y: &[f64],
    train_rows: usize,
    val_raw: &[f32],
    val_y: &[f64],
    val_rows: usize,
    features: usize,
    candidates: &[usize],
    scale: bool,
    max_iter: usize,
    tol: f64,
    ctx: &RunContext,
) -> Result<PlsSelection, Error> {
    ctx.check()?;
    if train_rows < 2 || val_rows == 0 || features == 0 {
        return Err(invalid("shape", ORIGIN, "PLS 选优训练/验证行或列不足"));
    }
    let cap = features.min(train_rows - 1);
    let filtered: Vec<usize> = candidates
        .iter()
        .copied()
        .filter(|&k| k >= 1 && k <= cap)
        .collect();
    if filtered.is_empty() {
        return Err(invalid("components", ORIGIN, "过滤后无有效 PLS 候选主成分"));
    }

    let imputer = MedianImputer::fit(train_raw, train_rows, features, ctx)?;
    let train_imp = imputer.transform(train_raw, train_rows, features, ctx)?;
    let val_imp = imputer.transform(val_raw, val_rows, features, ctx)?;

    let mut preds = Vec::with_capacity(filtered.len());
    let mut scores = Vec::with_capacity(filtered.len());
    let mut best_idx = 0usize;
    let mut best_rmse = f64::INFINITY;
    let mut best_model = None;

    for (i, &k) in filtered.iter().enumerate() {
        let model = PlsModel::fit(
            &train_imp, train_y, train_rows, features, 1, k, scale, max_iter, tol, ctx,
        )?;
        let pred = model.predict_f32_centered(&val_imp, val_rows, ctx)?;
        let rmse = regression_metrics(val_y, &pred)?.rmse;
        if rmse < best_rmse {
            best_rmse = rmse;
            best_idx = i;
            best_model = Some(model);
        }
        preds.push(pred);
        scores.push(rmse);
    }

    let validation_prediction = preds[best_idx].clone();
    Ok(PlsSelection {
        imputer,
        model: best_model.expect("至少有一个候选"),
        candidates: filtered,
        candidate_validation_prediction: preds,
        candidate_rmse: scores,
        validation_prediction,
    })
}
