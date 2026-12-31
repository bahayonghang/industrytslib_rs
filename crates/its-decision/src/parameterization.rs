//! 参考轨迹参数化：三次 NURBS（几何均值权重归一与边界修复）及固定基函数。

use its_core::Error;

pub const ID_NURBS: &str = "direct:trajectory:nurbs";
pub const ID_FIXED_BASIS: &str = "direct:trajectory:fixed_basis";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BasisKind {
    Nurbs,
    Bspline,
    PolynomialD4,
    PiecewiseLinear,
}

impl BasisKind {
    pub fn parse(raw: &str) -> Result<Self, Error> {
        match raw {
            "nurbs" => Ok(Self::Nurbs),
            "bspline" => Ok(Self::Bspline),
            "polynomial_d4" => Ok(Self::PolynomialD4),
            "piecewise_linear" => Ok(Self::PiecewiseLinear),
            _ => Err(Error::new(
                "invalid_basis",
                "kind",
                ID_FIXED_BASIS,
                "不支持的参数化基函数类型",
            )),
        }
    }

    pub fn effective_n_cp(self, cfg: &ParameterizationConfig) -> usize {
        match self {
            Self::PolynomialD4 => 5,
            Self::Nurbs | Self::Bspline | Self::PiecewiseLinear => cfg.n_control_points,
        }
    }

    pub fn effective_degree(self, cfg: &ParameterizationConfig) -> usize {
        match self {
            Self::PolynomialD4 => 4,
            Self::PiecewiseLinear => 1,
            Self::Nurbs | Self::Bspline => cfg.degree,
        }
    }

    fn origin(self) -> &'static str {
        if self == Self::Nurbs {
            ID_NURBS
        } else {
            ID_FIXED_BASIS
        }
    }
}

#[derive(Clone, Debug)]
pub struct ParameterizationConfig {
    pub horizon: usize,
    pub dispatch_steps: usize,
    pub dispatch_mode: String,
    pub action_block_count: usize,
    pub aggregation_strategy: String,
    pub n_control_points: usize,
    pub degree: usize,
    pub weight_lower: f64,
    pub weight_upper: f64,
    pub weight_normalization: String,
    pub dispatch_history_band_per_var: Vec<f64>,
    pub dispatch_max_block_jump_per_var: Vec<f64>,
    pub control_point_rate_band_per_var: Vec<f64>,
    pub terminal_band_ratio: f64,
    pub terminal_band_hard_kill: bool,
    pub max_step_delta_ratio: f64,
    pub max_second_diff_ratio: f64,
    pub max_direction_changes_per_var: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GeometryCosts {
    pub anchor_pull_excess: f64,
    pub bound_violation: f64,
    pub curvature_integral: f64,
    pub direction_change_excess: f64,
    pub late_acceleration_excess: f64,
    pub late_bump_excess: f64,
    pub monotone_tail_excess: f64,
    pub second_excess: f64,
    pub step_excess: f64,
    pub terminal_excess: f64,
    pub total_penalty: f64,
}

#[derive(Clone, Debug)]
pub struct DecodedCurve {
    pub parameter_dim: usize,
    pub effective_parameter_dim: usize,
    pub degree: usize,
    pub parameter_lower: Vec<f64>,
    pub parameter_upper: Vec<f64>,
    pub repaired_theta: Vec<f64>,
    pub control_points: Vec<Vec<f64>>,
    pub weights: Vec<Vec<f64>>,
    pub full_curve: Vec<Vec<f64>>,
    pub curve: Vec<Vec<f64>>,
    pub geometry_costs: GeometryCosts,
    pub geometry_penalty: f64,
    pub geometry_feasible: bool,
    pub tail_stable: bool,
}

fn err(origin: &'static str, field: &str, reason: &str) -> Error {
    Error::new("invalid_parameterization", field, origin, reason)
}

fn validate_bounds(
    origin: &'static str,
    current: &[f64],
    lower: &[f64],
    upper: &[f64],
) -> Result<(), Error> {
    if current.is_empty() || lower.len() != current.len() || upper.len() != current.len() {
        return Err(err(origin, "bounds", "变量维数为空或上下界长度不一致"));
    }
    for i in 0..current.len() {
        if !current[i].is_finite() || !lower[i].is_finite() || !upper[i].is_finite() {
            return Err(err(origin, "bounds", "当前点与上下界必须为有限数"));
        }
        if upper[i] <= lower[i] {
            return Err(err(origin, "bounds", "上界必须严格大于下界"));
        }
    }
    Ok(())
}

/// 在对数空间中将正权重投影到 `[lower, upper]` 且满足几何均值为 1。
pub fn normalize_weights_geometric_mean_bounded(
    weights: &[f64],
    lower: f64,
    upper: f64,
) -> Result<Vec<f64>, Error> {
    if weights.is_empty() {
        return Err(err(ID_NURBS, "weights", "权重向量不能为空"));
    }
    if !lower.is_finite() || !upper.is_finite() || lower <= 0.0 || upper < lower {
        return Err(err(
            ID_NURBS,
            "weight_bounds",
            "权重上下界必须为正有限且有序",
        ));
    }
    if lower > 1.0 || upper < 1.0 {
        return Err(err(
            ID_NURBS,
            "weight_bounds",
            "权重区间必须包含 1 才能满足单位几何均值约束",
        ));
    }
    let llo = lower.ln();
    let lhi = upper.ln();
    let mut logs = Vec::with_capacity(weights.len());
    let mut max_log = f64::NEG_INFINITY;
    let mut min_log = f64::INFINITY;
    for &w in weights {
        if !w.is_finite() {
            return Err(err(ID_NURBS, "weights", "权重必须为有限数"));
        }
        let l = w.max(1e-12).ln();
        max_log = max_log.max(l);
        min_log = min_log.min(l);
        logs.push(l);
    }
    let mut left = (llo - max_log) - 1.0;
    let mut right = (lhi - min_log) + 1.0;
    for _ in 0..120 {
        let mid = 0.5 * (left + right);
        let sum: f64 = logs.iter().map(|&x| (x + mid).clamp(llo, lhi)).sum();
        if sum < 0.0 {
            left = mid;
        } else {
            right = mid;
        }
    }
    let shift = 0.5 * (left + right);
    Ok(logs
        .into_iter()
        .map(|x| (x + shift).clamp(llo, lhi).exp())
        .collect())
}

pub fn build_parameter_bounds(
    kind: BasisKind,
    cfg: &ParameterizationConfig,
    current: &[f64],
    lower: &[f64],
    upper: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let origin = kind.origin();
    validate_bounds(origin, current, lower, upper)?;
    let n_cp = kind.effective_n_cp(cfg);
    if n_cp < 2 {
        return Err(err(origin, "n_control_points", "控制点数至少为 2"));
    }
    let free_cp = n_cp - 1;
    let n_vars = current.len();
    let extra = if kind == BasisKind::Nurbs {
        n_vars * n_cp
    } else {
        0
    };
    let mut p_lo = Vec::with_capacity(n_vars * free_cp + extra);
    let mut p_hi = Vec::with_capacity(n_vars * free_cp + extra);
    for v in 0..n_vars {
        p_lo.extend(std::iter::repeat_n(lower[v], free_cp));
        p_hi.extend(std::iter::repeat_n(upper[v], free_cp));
    }
    if kind == BasisKind::Nurbs {
        if !cfg.weight_lower.is_finite()
            || !cfg.weight_upper.is_finite()
            || cfg.weight_lower <= 0.0
            || cfg.weight_upper < cfg.weight_lower
        {
            return Err(err(origin, "weight_bounds", "权重边界非法"));
        }
        p_lo.extend(std::iter::repeat_n(cfg.weight_lower, n_vars * n_cp));
        p_hi.extend(std::iter::repeat_n(cfg.weight_upper, n_vars * n_cp));
    }
    Ok((p_lo, p_hi))
}

pub fn repair_theta(
    kind: BasisKind,
    cfg: &ParameterizationConfig,
    theta: &[f64],
    lower_vector: &[f64],
    upper_vector: &[f64],
) -> Result<Vec<f64>, Error> {
    let origin = kind.origin();
    if theta.len() != lower_vector.len() || theta.len() != upper_vector.len() {
        return Err(err(origin, "theta", "参数维度与上下界长度不一致"));
    }
    if theta.iter().any(|x| !x.is_finite()) {
        return Err(err(origin, "theta", "参数包含非有限值"));
    }
    let n_cp = kind.effective_n_cp(cfg);
    if n_cp < 2 {
        return Err(err(origin, "n_control_points", "控制点数至少为 2"));
    }
    let free_cp = n_cp - 1;
    let per_var = if kind == BasisKind::Nurbs {
        free_cp + n_cp
    } else {
        free_cp
    };
    if !theta.len().is_multiple_of(per_var) {
        return Err(err(origin, "theta", "参数长度不是单通道参数数的整数倍"));
    }
    let n_vars = theta.len() / per_var;
    let cp_dim = n_vars * free_cp;
    let mut repaired = Vec::with_capacity(theta.len());
    for i in 0..cp_dim {
        repaired.push(theta[i].clamp(lower_vector[i], upper_vector[i]));
    }
    if kind == BasisKind::Nurbs {
        if cfg.weight_normalization != "geometric_mean_v1" {
            return Err(err(
                origin,
                "weight_normalization",
                "仅支持 geometric_mean_v1 权重归一化协议",
            ));
        }
        for v in 0..n_vars {
            let start = cp_dim + v * n_cp;
            let norm = normalize_weights_geometric_mean_bounded(
                &theta[start..start + n_cp],
                cfg.weight_lower,
                cfg.weight_upper,
            )?;
            repaired.extend(norm);
        }
    }
    Ok(repaired)
}

fn clamped_uniform_knots(n_cp: usize, degree: usize) -> Vec<f64> {
    let n_int = n_cp - degree - 1;
    let mut knots = Vec::with_capacity(n_cp + degree + 1);
    knots.extend(std::iter::repeat_n(0.0, degree + 1));
    for i in 0..n_int {
        knots.push((i + 1) as f64 / (n_int + 1) as f64);
    }
    knots.extend(std::iter::repeat_n(1.0, degree + 1));
    knots
}

fn bspline_basis(i: usize, p: usize, u: f64, knots: &[f64]) -> f64 {
    if p == 0 {
        let last = knots[knots.len() - 1];
        return if (u == last && knots[i] <= u && u <= knots[i + 1] && knots[i] < knots[i + 1])
            || (knots[i] <= u && u < knots[i + 1])
        {
            1.0
        } else {
            0.0
        };
    }
    let mut out = 0.0;
    let d1 = knots[i + p] - knots[i];
    if d1 > 0.0 {
        out += (u - knots[i]) / d1 * bspline_basis(i, p - 1, u, knots);
    }
    let d2 = knots[i + p + 1] - knots[i + 1];
    if d2 > 0.0 {
        out += (knots[i + p + 1] - u) / d2 * bspline_basis(i + 1, p - 1, u, knots);
    }
    out
}

fn compute_geometry_costs(
    curve: &[Vec<f64>],
    current: &[f64],
    lower: &[f64],
    upper: &[f64],
    cfg: &ParameterizationConfig,
) -> GeometryCosts {
    let horizon = curve.len();
    let n_vars = current.len();
    let span: Vec<f64> = (0..n_vars).map(|v| upper[v] - lower[v]).collect();

    let mut bound_violation = 0.0;
    for row in curve {
        for v in 0..n_vars {
            let ex = (lower[v] - row[v]).max(0.0) + (row[v] - upper[v]).max(0.0);
            bound_violation += ex / span[v];
        }
    }
    bound_violation /= (horizon * n_vars) as f64;

    let mut step_excess = 0.0;
    let mut deltas = Vec::with_capacity(horizon);
    for t in 0..horizon {
        let prev = if t == 0 { current } else { &curve[t - 1] };
        let mut d = Vec::with_capacity(n_vars);
        for v in 0..n_vars {
            let dv = curve[t][v] - prev[v];
            let limit = cfg.max_step_delta_ratio * span[v];
            step_excess += (dv.abs() - limit).max(0.0) / span[v];
            d.push(dv);
        }
        deltas.push(d);
    }
    step_excess /= (horizon * n_vars) as f64;

    let mut second_excess = 0.0;
    if horizon > 1 {
        for t in 1..horizon {
            for v in 0..n_vars {
                let d2 = deltas[t][v] - deltas[t - 1][v];
                let limit = cfg.max_second_diff_ratio * span[v];
                second_excess += (d2.abs() - limit).max(0.0) / span[v];
            }
        }
        second_excess /= ((horizon - 1) * n_vars) as f64;
    }

    let mut dir_excess = 0.0;
    for v in 0..n_vars {
        let mut changes = 0usize;
        let mut prev_sign = 0i8;
        for row in &deltas {
            let s = if row[v] > 1e-12 {
                1
            } else if row[v] < -1e-12 {
                -1
            } else {
                0
            };
            if s != 0 {
                if prev_sign != 0 && s != prev_sign {
                    changes += 1;
                }
                prev_sign = s;
            }
        }
        dir_excess += changes.saturating_sub(cfg.max_direction_changes_per_var) as f64;
    }
    dir_excess /= n_vars as f64;

    let last = &curve[horizon - 1];
    let terminal_excess = (0..n_vars)
        .map(|v| ((last[v] - current[v]).abs() - cfg.terminal_band_ratio * span[v]).max(0.0))
        .sum::<f64>()
        / n_vars as f64;

    let total_penalty =
        bound_violation + step_excess + second_excess + dir_excess + terminal_excess;
    GeometryCosts {
        anchor_pull_excess: 0.0,
        bound_violation,
        curvature_integral: 0.0,
        direction_change_excess: dir_excess,
        late_acceleration_excess: 0.0,
        late_bump_excess: 0.0,
        monotone_tail_excess: 0.0,
        second_excess,
        step_excess,
        terminal_excess,
        total_penalty,
    }
}

pub fn decode_curve(
    kind: BasisKind,
    cfg: &ParameterizationConfig,
    theta: &[f64],
    current: &[f64],
    lower: &[f64],
    upper: &[f64],
) -> Result<DecodedCurve, Error> {
    let origin = kind.origin();
    if cfg.horizon == 0 {
        return Err(err(origin, "horizon", "预测步长必须大于 0"));
    }
    let n_vars = current.len();
    let (parameter_lower, parameter_upper) =
        build_parameter_bounds(kind, cfg, current, lower, upper)?;
    if cfg.control_point_rate_band_per_var.len() != n_vars
        || cfg
            .control_point_rate_band_per_var
            .iter()
            .any(|&x| !x.is_finite() || x < 0.0)
    {
        return Err(err(
            origin,
            "control_point_rate_band_per_var",
            "控制点速率带长度须与变量数一致且为非负有限数",
        ));
    }
    let n_cp = kind.effective_n_cp(cfg);
    let degree = kind.effective_degree(cfg);
    if matches!(kind, BasisKind::Nurbs | BasisKind::Bspline) && degree >= n_cp {
        return Err(err(origin, "degree", "样条阶数必须小于控制点数"));
    }
    let free_cp = n_cp - 1;
    let parameter_dim = parameter_lower.len();
    let effective_parameter_dim = if kind == BasisKind::Nurbs {
        n_vars * (free_cp + (n_cp - 1))
    } else {
        n_vars * free_cp
    };
    let repaired_theta = repair_theta(kind, cfg, theta, &parameter_lower, &parameter_upper)?;

    // 首点锚定在 current，后续控制点按相邻控制点速率带依次限幅。
    let mut control_points = Vec::with_capacity(n_vars);
    for v in 0..n_vars {
        let mut row = Vec::with_capacity(n_cp);
        row.push(current[v]);
        let band = cfg.control_point_rate_band_per_var[v];
        for j in 0..free_cp {
            let prev = *row.last().unwrap();
            let raw = repaired_theta[v * free_cp + j];
            row.push(raw.clamp(prev - band, prev + band));
        }
        control_points.push(row);
    }

    let cp_dim = n_vars * free_cp;
    let weights: Vec<Vec<f64>> = if kind == BasisKind::Nurbs {
        (0..n_vars)
            .map(|v| repaired_theta[cp_dim + v * n_cp..cp_dim + (v + 1) * n_cp].to_vec())
            .collect()
    } else {
        vec![vec![1.0; n_cp]; n_vars]
    };

    let horizon = cfg.horizon;
    let mut full_curve = Vec::with_capacity(horizon + 1);
    match kind {
        BasisKind::Nurbs | BasisKind::Bspline => {
            let knots = clamped_uniform_knots(n_cp, degree);
            for t in 0..=horizon {
                let u = t as f64 / horizon as f64;
                let basis: Vec<f64> = (0..n_cp)
                    .map(|i| bspline_basis(i, degree, u, &knots))
                    .collect();
                let mut point = Vec::with_capacity(n_vars);
                for v in 0..n_vars {
                    let mut num = 0.0;
                    let mut den = 0.0;
                    for i in 0..n_cp {
                        let bw = basis[i] * weights[v][i];
                        num += bw * control_points[v][i];
                        den += bw;
                    }
                    if den <= 0.0 || !den.is_finite() {
                        return Err(err(origin, "weights", "NURBS 基函数归一化分母无效"));
                    }
                    point.push(num / den);
                }
                full_curve.push(point);
            }
        }
        BasisKind::PolynomialD4 => {
            for t in 0..=horizon {
                let x = (t as f64 / horizon as f64) * (n_cp - 1) as f64;
                let lag: Vec<f64> = (0..n_cp)
                    .map(|i| {
                        (0..n_cp)
                            .filter(|&j| j != i)
                            .map(|j| (x - j as f64) / (i as f64 - j as f64))
                            .product()
                    })
                    .collect();
                let point: Vec<f64> = (0..n_vars)
                    .map(|v| (0..n_cp).map(|i| lag[i] * control_points[v][i]).sum())
                    .collect();
                full_curve.push(point);
            }
        }
        BasisKind::PiecewiseLinear => {
            for t in 0..=horizon {
                let pos = (t as f64 / horizon as f64) * (n_cp - 1) as f64;
                let idx = (pos.floor() as usize).min(n_cp - 2);
                let frac = pos - idx as f64;
                let point: Vec<f64> = (0..n_vars)
                    .map(|v| {
                        (1.0 - frac) * control_points[v][idx] + frac * control_points[v][idx + 1]
                    })
                    .collect();
                full_curve.push(point);
            }
        }
    }

    let curve = full_curve[1..].to_vec();
    let geometry_costs = compute_geometry_costs(&curve, current, lower, upper, cfg);
    let tail_stable = geometry_costs.late_acceleration_excess == 0.0
        && geometry_costs.late_bump_excess == 0.0
        && geometry_costs.monotone_tail_excess == 0.0;
    let geometry_feasible = geometry_costs.bound_violation == 0.0
        && geometry_costs.step_excess == 0.0
        && geometry_costs.second_excess == 0.0
        && geometry_costs.direction_change_excess == 0.0
        && (!cfg.terminal_band_hard_kill || geometry_costs.terminal_excess == 0.0);
    let geometry_penalty = geometry_costs.total_penalty;

    Ok(DecodedCurve {
        parameter_dim,
        effective_parameter_dim,
        degree,
        parameter_lower,
        parameter_upper,
        repaired_theta,
        control_points,
        weights,
        full_curve,
        curve,
        geometry_costs,
        geometry_penalty,
        geometry_feasible,
        tail_stable,
    })
}
