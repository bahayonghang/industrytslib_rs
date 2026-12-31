//! 参考方向构造（Das-Dennis `uniform_truncated`、纯 Rust Riesz s-Energy 与 Dirichlet 偏好引导）与邻域索引。

use std::collections::HashSet;

use its_core::Error;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::ID_PG_MOEAD_IEPSILON;

pub const REFERENCE_DIRECTION_UNIFORM_TRUNCATED: &str = "uniform_truncated";
pub const REFERENCE_DIRECTION_ENERGY: &str = "energy";
pub const REFERENCE_DIRECTION_ENERGY_SEED: u64 = 42;

fn dir_err(field: &str, reason: impl Into<String>) -> Error {
    Error::new("invalid_config", field, ID_PG_MOEAD_IEPSILON, reason)
}

fn binom(n: usize, k: usize) -> usize {
    let k = k.min(n.saturating_sub(k));
    let mut res = 1usize;
    for i in 0..k {
        res = res.saturating_mul(n - i) / (i + 1);
    }
    res
}

fn enumerate_simplex(
    n_obj: usize,
    rem: usize,
    total: usize,
    cur: &mut Vec<usize>,
    out: &mut Vec<Vec<f64>>,
) {
    if cur.len() + 1 == n_obj {
        cur.push(rem);
        out.push(cur.iter().map(|&c| c as f64 / total as f64).collect());
        cur.pop();
        return;
    }
    for c in 0..=rem {
        cur.push(c);
        enumerate_simplex(n_obj, rem - c, total, cur, out);
        cur.pop();
    }
}

/// 对齐 pymoo `get_reference_directions("uniform", n_obj, n_partitions)`（按 `(c_0, ..., c_{n-1})` 升序字典序）。
pub fn build_uniform_truncated(
    n_obj: usize,
    population_size: usize,
) -> Result<Vec<Vec<f64>>, Error> {
    if n_obj < 2 {
        return Err(dir_err(
            "n_obj",
            format!("reference directions need at least 2 objectives, got {n_obj}"),
        ));
    }
    if population_size < 1 {
        return Err(dir_err(
            "population_size",
            format!("reference directions need a positive population size, got {population_size}"),
        ));
    }
    let mut partitions = 1usize;
    while binom(n_obj + partitions - 1, partitions) < population_size {
        partitions += 1;
    }
    let mut out = Vec::new();
    let mut cur = Vec::with_capacity(n_obj);
    enumerate_simplex(n_obj, partitions, partitions, &mut cur, &mut out);
    Ok(out)
}

/// Duchi (2008) 欧氏单纯形投影：将任意实向量投影到 `{w >= 0, sum(w) = 1}`。
fn project_simplex(v: &mut [f64]) {
    let mut sorted = v.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let mut cum = 0.0;
    let mut rho = 0usize;
    for (i, &val) in sorted.iter().enumerate() {
        cum += val;
        if val > (cum - 1.0) / (i + 1) as f64 {
            rho = i;
        }
    }
    let sum_rho: f64 = sorted[..=rho].iter().sum();
    let theta = (sum_rho - 1.0) / (rho + 1) as f64;
    for val in v.iter_mut() {
        *val = (*val - theta).max(0.0);
    }
    let total: f64 = v.iter().sum();
    if total > 0.0 {
        for val in v.iter_mut() {
            *val /= total;
        }
    }
}

fn standard_normal(rng: &mut ChaCha8Rng) -> f64 {
    let u1: f64 = rng.random::<f64>().max(1e-12);
    let u2: f64 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn sample_gamma(shape: f64, rng: &mut ChaCha8Rng) -> f64 {
    if shape < 1.0 {
        let u: f64 = rng.random::<f64>().max(1e-12);
        return sample_gamma(shape + 1.0, rng) * u.powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = standard_normal(rng);
        let v = 1.0 + c * x;
        if v <= 0.0 {
            continue;
        }
        let v3 = v * v * v;
        let u: f64 = rng.random::<f64>().max(1e-12);
        if u < 1.0 - 0.0331 * x * x * x * x {
            return d * v3;
        }
        if u.ln() < 0.5 * x * x + d * (1.0 - v3 + v3.ln()) {
            return d * v3;
        }
    }
}

/// 纯 Rust Riesz s-Energy 单纯形参考方向（包含角点，再做投影梯度下降）。
pub fn build_energy_directions(
    n_obj: usize,
    population_size: usize,
    seed: u64,
) -> Result<Vec<Vec<f64>>, Error> {
    if n_obj < 2 {
        return Err(dir_err(
            "n_obj",
            format!("reference directions need at least 2 objectives, got {n_obj}"),
        ));
    }
    if population_size < 1 {
        return Err(dir_err(
            "population_size",
            format!("reference directions need a positive population size, got {population_size}"),
        ));
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut pts = Vec::with_capacity(population_size);
    let fixed_corners = if population_size >= n_obj { n_obj } else { 0 };
    for i in 0..fixed_corners {
        let mut row = vec![0.0; n_obj];
        row[i] = 1.0;
        pts.push(row);
    }
    while pts.len() < population_size {
        let mut row: Vec<f64> = (0..n_obj)
            .map(|_| -rng.random::<f64>().max(1e-12).ln())
            .collect();
        let sum: f64 = row.iter().sum();
        for v in &mut row {
            *v /= sum;
        }
        pts.push(row);
    }
    if population_size <= 1 {
        return Ok(pts);
    }

    let s = n_obj as f64;
    let eps = 1e-12_f64;
    let mut grads = vec![vec![0.0; n_obj]; population_size];
    for step in 0..250 {
        for g in &mut grads {
            g.fill(0.0);
        }
        for i in 0..population_size {
            for j in (i + 1)..population_size {
                let mut dist_sq = eps;
                for d in 0..n_obj {
                    let diff = pts[i][d] - pts[j][d];
                    dist_sq += diff * diff;
                }
                let coeff = -s * dist_sq.powf(-0.5 * s - 1.0);
                for d in 0..n_obj {
                    let g = coeff * (pts[i][d] - pts[j][d]);
                    grads[i][d] += g;
                    grads[j][d] -= g;
                }
            }
        }
        let lr = 0.05 / (1.0 + 0.02 * step as f64);
        for i in fixed_corners..population_size {
            let norm = grads[i].iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > 1e-12 {
                let inv = lr / norm;
                for d in 0..n_obj {
                    pts[i][d] -= grads[i][d] * inv;
                }
                project_simplex(&mut pts[i]);
            }
        }
    }
    Ok(pts)
}

/// 纯 Rust Dirichlet 偏好局部方向采样（Marsaglia-Tsang Gamma）。
pub fn sample_dirichlet_directions(
    center: &[f64],
    concentration: f64,
    count: usize,
    seed: u64,
) -> Result<Vec<Vec<f64>>, Error> {
    if center.is_empty() || center.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(dir_err(
            "preference_weights",
            "local preference direction center must be positive",
        ));
    }
    if !concentration.is_finite() || concentration <= 0.0 {
        return Err(dir_err(
            "preference_local_concentration",
            "preference_local_concentration must be finite and positive",
        ));
    }
    let sum_c: f64 = center.iter().sum();
    let norm_c: Vec<f64> = center.iter().map(|v| v / sum_c).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut row: Vec<f64> = norm_c
            .iter()
            .map(|&p| sample_gamma(p * concentration, &mut rng).max(1e-15))
            .collect();
        let s: f64 = row.iter().sum();
        for v in &mut row {
            *v /= s;
        }
        out.push(row);
    }
    Ok(out)
}

pub fn build_reference_direction_lattice(
    n_obj: usize,
    population_size: usize,
    method: &str,
) -> Result<Vec<Vec<f64>>, Error> {
    match method {
        REFERENCE_DIRECTION_UNIFORM_TRUNCATED => build_uniform_truncated(n_obj, population_size),
        REFERENCE_DIRECTION_ENERGY => {
            build_energy_directions(n_obj, population_size, REFERENCE_DIRECTION_ENERGY_SEED)
        }
        other => Err(dir_err(
            "reference_direction_method",
            format!("unknown reference_direction_method {other:?}"),
        )),
    }
}

fn round_key_10(dir: &[f64]) -> Vec<i64> {
    dir.iter().map(|&v| (v * 1e10).round() as i64).collect()
}

pub fn resolve_reference_directions(
    n_obj: usize,
    population_size: usize,
    method: &str,
    preference_weights: &[f64],
    preference_corners: &[Vec<f64>],
    global_count: usize,
    local_count: usize,
    local_concentration: f64,
    local_seed: u64,
    base_global: Option<&[Vec<f64>]>,
    base_local: Option<&[Vec<f64>]>,
) -> Result<(Vec<Vec<f64>>, Vec<String>), Error> {
    if method != REFERENCE_DIRECTION_UNIFORM_TRUNCATED && method != REFERENCE_DIRECTION_ENERGY {
        return Err(dir_err(
            "reference_direction_method",
            format!("unknown reference_direction_method {method:?}"),
        ));
    }
    if global_count > 0 || local_count > 0 {
        if global_count == 0 || local_count == 0 || global_count + local_count != population_size {
            return Err(dir_err(
                "preference_global_direction_count",
                "preference-guided direction counts must both be positive and sum to population_size",
            ));
        }
        if method != REFERENCE_DIRECTION_ENERGY {
            return Err(dir_err(
                "reference_direction_method",
                "preference-guided directions require reference_direction_method='energy'",
            ));
        }
        if preference_weights.len() != n_obj
            || preference_weights
                .iter()
                .any(|&v| !v.is_finite() || v <= 0.0)
        {
            return Err(dir_err(
                "preference_weights",
                "local preference direction center must be positive and match n_obj",
            ));
        }
        if !local_concentration.is_finite() || local_concentration <= 0.0 {
            return Err(dir_err(
                "preference_local_concentration",
                "preference_local_concentration must be finite and positive",
            ));
        }
        let gdirs = match base_global {
            Some(g) => {
                if g.len() != global_count {
                    return Err(dir_err("base_guided_global", "全局基础方向数不符"));
                }
                g.to_vec()
            }
            None => build_energy_directions(n_obj, global_count, REFERENCE_DIRECTION_ENERGY_SEED)?,
        };
        let ldirs = match base_local {
            Some(l) => {
                if l.len() != local_count {
                    return Err(dir_err("base_guided_local", "局部偏好方向数不符"));
                }
                l.to_vec()
            }
            None => sample_dirichlet_directions(
                preference_weights,
                local_concentration,
                local_count,
                local_seed,
            )?,
        };
        let mut all = gdirs;
        all.extend(ldirs);
        let mut sources = vec!["global".to_owned(); global_count];
        sources.extend(std::iter::repeat_n(
            "local_preference".to_owned(),
            local_count,
        ));
        return Ok((all, sources));
    }

    let uniform = match base_global {
        Some(g) => g.to_vec(),
        None => build_reference_direction_lattice(n_obj, population_size, method)?,
    };
    let mut norm_corners = Vec::with_capacity(preference_corners.len());
    for corner in preference_corners {
        if corner.len() != n_obj {
            return Err(dir_err(
                "preference_corners",
                "preference corner dimension mismatch",
            ));
        }
        let clamped: Vec<f64> = corner.iter().map(|&v| v.max(0.0)).collect();
        let sum: f64 = clamped.iter().sum();
        if sum <= 1e-12 {
            return Err(dir_err(
                "preference_corners",
                "preference corner must have positive weight sum",
            ));
        }
        norm_corners.push(clamped.into_iter().map(|v| v / sum).collect::<Vec<_>>());
    }

    let uniform_budget = population_size.saturating_sub(norm_corners.len());
    let mut candidates = Vec::new();
    for row in uniform.iter().take(uniform_budget) {
        candidates.push(row.clone());
    }
    candidates.extend(norm_corners.iter().cloned());
    if candidates.is_empty() {
        for row in norm_corners.iter().take(population_size) {
            candidates.push(row.clone());
        }
        if candidates.is_empty() {
            for row in uniform.iter().take(population_size) {
                candidates.push(row.clone());
            }
        }
    }

    let normalize_dir = |d: &[f64]| -> Vec<f64> {
        let total: f64 = d.iter().sum();
        if total > 1e-12 {
            d.iter().map(|&v| v / total).collect()
        } else {
            vec![1.0 / n_obj as f64; n_obj]
        }
    };

    let mut deduped = Vec::new();
    let mut seen = HashSet::new();
    for dir in candidates {
        let norm = normalize_dir(&dir);
        let key = round_key_10(&norm);
        if seen.insert(key) {
            deduped.push(norm);
        }
    }
    if deduped.len() < population_size {
        for dir in &uniform {
            if deduped.len() >= population_size {
                break;
            }
            let norm = normalize_dir(dir);
            let key = round_key_10(&norm);
            if seen.insert(key) {
                deduped.push(norm);
            }
        }
    }
    deduped.truncate(population_size);
    let sources = vec!["global".to_owned(); deduped.len()];
    Ok((deduped, sources))
}

/// 按欧氏距离稳定排序构造每个参考方向的最近邻索引列表。
pub fn build_neighbor_index(ref_dirs: &[Vec<f64>], n_neighbors: usize) -> Vec<Vec<usize>> {
    let n = ref_dirs.len();
    let k = n_neighbors.max(1).min(n);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut order: Vec<(usize, f64)> = (0..n)
            .map(|j| {
                let d2: f64 = ref_dirs[i]
                    .iter()
                    .zip(&ref_dirs[j])
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum();
                (j, d2.sqrt())
            })
            .collect();
        order.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        out.push(order.into_iter().take(k).map(|(j, _)| j).collect());
    }
    out
}
