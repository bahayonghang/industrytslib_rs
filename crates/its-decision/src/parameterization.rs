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

impl ParameterizationConfig {
    /// 上游 `NURBSParameterizationConfig` 的搜索默认配置（不含强制控制点速率带）。
    pub fn nurbs_search_defaults(
        horizon: usize,
        n_control_points: usize,
        degree: usize,
        dispatch_steps: usize,
        action_block_count: usize,
    ) -> Self {
        Self {
            horizon,
            dispatch_steps,
            dispatch_mode: "segment".to_owned(),
            action_block_count,
            aggregation_strategy: "mean".to_owned(),
            n_control_points,
            degree,
            weight_lower: 0.5,
            weight_upper: 1.5,
            weight_normalization: "geometric_mean_v1".to_owned(),
            dispatch_history_band_per_var: Vec::new(),
            dispatch_max_block_jump_per_var: Vec::new(),
            control_point_rate_band_per_var: Vec::new(),
            terminal_band_ratio: 0.0,
            terminal_band_hard_kill: false,
            max_step_delta_ratio: 0.25,
            max_second_diff_ratio: 0.2,
            max_direction_changes_per_var: 1,
        }
    }
}

/// 供 `PG-MOEA/D` 使用的简化 NURBS 解码输出（对齐上游 `DecodedReferenceCurve`）。
#[derive(Clone, Debug)]
pub struct SearchDecodedCurve {
    pub control_points: Vec<Vec<f64>>,
    pub weights: Vec<Vec<f64>>,
    pub anchor: Vec<f64>,
    pub curve: Vec<Vec<f64>>,
    pub full_curve: Vec<Vec<f64>>,
}

/// 对齐上游 `nurbs.py:296-374` 的历史包络参数边界（支持 `history_band_per_var`）。
pub fn build_parameter_bounds_with_history_band(
    kind: BasisKind,
    cfg: &ParameterizationConfig,
    anchor: &[f64],
    lower: &[f64],
    upper: &[f64],
    history_band_per_var: Option<&[f64]>,
) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let origin = kind.origin();
    validate_bounds(origin, anchor, lower, upper)?;
    let n_vars = anchor.len();
    let n_cp = kind.effective_n_cp(cfg);
    if n_cp < 2 {
        return Err(err(origin, "n_control_points", "控制点数至少为 2"));
    }
    if let Some(hb) = history_band_per_var
        && hb.len() != n_vars
    {
        return Err(err(
            origin,
            "history_band_per_var",
            "history_band_per_var 长度与变量数不符",
        ));
    }
    let free_cp = n_cp - 1;
    let mut cp_lower = Vec::with_capacity(n_vars * free_cp);
    let mut cp_upper = Vec::with_capacity(n_vars * free_cp);
    for v in 0..n_vars {
        let span = (upper[v] - lower[v]).max(1e-8);
        let eff_band = match history_band_per_var {
            Some(hb) => {
                if hb[v].is_finite() {
                    hb[v].max(0.0)
                } else {
                    f64::INFINITY
                }
            }
            None => span,
        };
        let clipped = anchor[v].clamp(lower[v], upper[v]);
        let lo = lower[v].max(clipped - eff_band);
        let hi = upper[v].min(clipped + eff_band);
        cp_lower.extend(std::iter::repeat_n(lo, free_cp));
        cp_upper.extend(std::iter::repeat_n(hi, free_cp));
    }
    if kind == BasisKind::Nurbs {
        cp_lower.extend(std::iter::repeat_n(cfg.weight_lower, n_vars * n_cp));
        cp_upper.extend(std::iter::repeat_n(cfg.weight_upper, n_vars * n_cp));
    }
    Ok((cp_lower, cp_upper))
}

/// 对齐上游 `nurbs.py:255-294` 的搜索态参数修复（先非有限修复，再几何均值归一化权重并钳位）。
pub fn repair_theta_for_search(
    cfg: &ParameterizationConfig,
    theta: &[f64],
    lower_vector: &[f64],
    upper_vector: &[f64],
) -> Result<Vec<f64>, Error> {
    if theta.len() != lower_vector.len() || theta.len() != upper_vector.len() {
        return Err(err(ID_NURBS, "theta", "参数维度与上下界长度不一致"));
    }
    let n_cp = cfg.n_control_points;
    let per_var = 2 * n_cp - 1;
    if theta.is_empty() || !theta.len().is_multiple_of(per_var) {
        return Err(err(
            ID_NURBS,
            "theta",
            "参数长度不是 2*n_control_points-1 的倍数",
        ));
    }
    for i in 0..lower_vector.len() {
        if !lower_vector[i].is_finite()
            || !upper_vector[i].is_finite()
            || lower_vector[i] > upper_vector[i]
        {
            return Err(err(ID_NURBS, "bounds", "参数边界须有限且有序"));
        }
    }
    let n_vars = theta.len() / per_var;
    let cp_dim = n_vars * (n_cp - 1);
    let mut out = Vec::with_capacity(theta.len());
    for i in 0..cp_dim {
        let v = theta[i];
        let mid = 0.5 * (lower_vector[i] + upper_vector[i]);
        let fixed = if v.is_nan() {
            if mid.is_finite() { mid } else { 0.0 }
        } else if v.is_infinite() {
            if v.is_sign_positive() {
                upper_vector[i]
            } else {
                lower_vector[i]
            }
        } else {
            v
        };
        out.push(fixed.clamp(lower_vector[i], upper_vector[i]));
    }
    for v in 0..n_vars {
        let start = cp_dim + v * n_cp;
        let safe_w: Vec<f64> = theta[start..start + n_cp]
            .iter()
            .map(|&w| if w.is_finite() && w > 0.0 { w } else { 1.0 })
            .collect();
        let norm =
            normalize_weights_geometric_mean_bounded(&safe_w, cfg.weight_lower, cfg.weight_upper)?;
        for (j, w) in norm.into_iter().enumerate() {
            let idx = start + j;
            out.push(w.clamp(lower_vector[idx], upper_vector[idx]));
        }
    }
    Ok(out)
}

fn count_direction_changes(seq: &[f64]) -> usize {
    let mut prev = 0i8;
    let mut changes = 0usize;
    for pair in seq.windows(2) {
        let d = pair[1] - pair[0];
        let s = if d.abs() <= 1e-9 {
            0
        } else if d > 0.0 {
            1
        } else {
            -1
        };
        if s != 0 {
            if prev != 0 && s != prev {
                changes += 1;
            }
            prev = s;
        }
    }
    changes
}

fn repair_direction_changes(control_points: &mut [Vec<f64>], max_changes: usize) {
    for seq in control_points.iter_mut() {
        if seq.len() <= 2 || count_direction_changes(seq) <= max_changes {
            continue;
        }
        if max_changes == 0 {
            let dir = seq
                .windows(2)
                .find_map(|p| {
                    let d = p[1] - p[0];
                    if d.abs() > 1e-9 {
                        Some(d.signum())
                    } else {
                        None
                    }
                })
                .unwrap_or(0.0);
            if dir == 0.0 {
                let first = seq[0];
                seq.fill(first);
            } else if dir > 0.0 {
                for i in 1..seq.len() {
                    seq[i] = seq[i].max(seq[i - 1]);
                }
            } else {
                for i in 1..seq.len() {
                    seq[i] = seq[i].min(seq[i - 1]);
                }
            }
        } else {
            let n = seq.len();
            let start = seq[0];
            let end = seq[n - 1];
            for (i, v) in seq.iter_mut().enumerate() {
                *v = start + (end - start) * (i as f64 / (n - 1) as f64);
            }
        }
    }
}

/// 对齐上游 `nurbs.py:555-605` 的搜索态 NURBS 解码（允许无速率带）。
pub fn decode_curve_for_search(
    cfg: &ParameterizationConfig,
    theta: &[f64],
    anchor: &[f64],
    lower: &[f64],
    upper: &[f64],
) -> Result<SearchDecodedCurve, Error> {
    if anchor.len() != lower.len() || anchor.len() != upper.len() || anchor.is_empty() {
        return Err(err(ID_NURBS, "bounds", "锚点与上下界长度须相等且非空"));
    }
    if anchor.iter().any(|v| !v.is_finite())
        || lower.iter().any(|v| !v.is_finite())
        || upper.iter().any(|v| !v.is_finite())
        || (0..anchor.len()).any(|i| lower[i] > upper[i])
    {
        return Err(err(ID_NURBS, "bounds", "锚点与上下界须有限且有序"));
    }
    let n_vars = anchor.len();
    let n_cp = cfg.n_control_points;
    let free_cp = n_cp - 1;
    let per_var = 2 * n_cp - 1;
    if theta.len() != n_vars * per_var {
        return Err(err(ID_NURBS, "theta", "参数维度不匹配"));
    }
    let cp_dim = n_vars * free_cp;
    let mut control_points = Vec::with_capacity(n_vars);
    let mut weights = Vec::with_capacity(n_vars);
    for v in 0..n_vars {
        let mut row = Vec::with_capacity(n_cp);
        row.push(anchor[v]);
        for j in 0..free_cp {
            let raw = theta[v * free_cp + j];
            let val = if raw.is_finite() { raw } else { anchor[v] };
            row.push(val.clamp(lower[v], upper[v]));
        }
        control_points.push(row);
        let safe_w: Vec<f64> = theta[cp_dim + v * n_cp..cp_dim + (v + 1) * n_cp]
            .iter()
            .map(|&w| if w.is_finite() && w > 0.0 { w } else { 1.0 })
            .collect();
        weights.push(normalize_weights_geometric_mean_bounded(
            &safe_w,
            cfg.weight_lower,
            cfg.weight_upper,
        )?);
    }
    repair_direction_changes(&mut control_points, cfg.max_direction_changes_per_var);
    for v in 0..n_vars {
        control_points[v][0] = anchor[v];
        for j in 1..n_cp {
            control_points[v][j] = control_points[v][j].clamp(lower[v], upper[v]);
        }
    }

    let degree = cfg.degree.min(n_cp - 1);
    let knots = clamped_uniform_knots(n_cp, degree);
    let horizon = cfg.horizon.max(1);
    let mut full_curve = Vec::with_capacity(horizon + 1);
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
            point.push(num / den.max(1e-8));
        }
        full_curve.push(point);
    }
    full_curve[0] = anchor.to_vec();
    for v in 0..n_vars {
        full_curve[horizon][v] = control_points[v][n_cp - 1];
    }
    for row in full_curve.iter_mut().skip(1) {
        for v in 0..n_vars {
            row[v] = row[v].clamp(lower[v], upper[v]);
        }
    }
    let curve = full_curve[1..].to_vec();
    Ok(SearchDecodedCurve {
        control_points,
        weights,
        anchor: anchor.to_vec(),
        curve,
        full_curve,
    })
}

fn flatten_cp_weights(control_points: &[Vec<f64>], weights: &[Vec<f64>]) -> Vec<f64> {
    let mut out = Vec::new();
    for row in control_points {
        out.extend_from_slice(&row[1..]);
    }
    for row in weights {
        out.extend_from_slice(row);
    }
    out
}

pub fn encode_constant_template(cfg: &ParameterizationConfig, anchor: &[f64]) -> Vec<f64> {
    let n_cp = cfg.n_control_points;
    let cps: Vec<Vec<f64>> = anchor.iter().map(|&a| vec![a; n_cp]).collect();
    let ws = vec![vec![1.0; n_cp]; anchor.len()];
    flatten_cp_weights(&cps, &ws)
}

pub fn encode_safe_template(
    cfg: &ParameterizationConfig,
    anchor: &[f64],
    lower: &[f64],
    upper: &[f64],
) -> Vec<f64> {
    let n_cp = cfg.n_control_points;
    let cps: Vec<Vec<f64>> = anchor
        .iter()
        .enumerate()
        .map(|(v, &a)| {
            let safe = a.clamp(lower[v], upper[v]);
            let mut row = vec![safe; n_cp];
            row[0] = a;
            row
        })
        .collect();
    let ws = vec![vec![1.0; n_cp]; anchor.len()];
    flatten_cp_weights(&cps, &ws)
}

pub fn encode_curve_template(
    cfg: &ParameterizationConfig,
    anchor: &[f64],
    reference_curve: &[Vec<f64>],
    lower: &[f64],
    upper: &[f64],
    weights: Option<&[Vec<f64>]>,
) -> Result<Vec<f64>, Error> {
    let n_vars = anchor.len();
    let n_cp = cfg.n_control_points;
    let free_cp = (n_cp - 1).max(1);
    let owned_fallback;
    let ref_curve: &[Vec<f64>] = if reference_curve.is_empty() {
        owned_fallback = vec![anchor.to_vec(); cfg.horizon.max(1)];
        &owned_fallback
    } else {
        reference_curve
    };
    let last_idx = ref_curve.len().saturating_sub(1);
    let mut cps = Vec::with_capacity(n_vars);
    for v in 0..n_vars {
        let mut row = Vec::with_capacity(n_cp);
        row.push(anchor[v]);
        for j in 0..free_cp {
            let pos = if free_cp == 1 {
                0
            } else {
                ((last_idx as f64) * (j as f64) / ((free_cp - 1) as f64)).floor() as usize
            };
            row.push(ref_curve[pos][v].clamp(lower[v], upper[v]));
        }
        cps.push(row);
    }
    let mut norm_ws = Vec::with_capacity(n_vars);
    for v in 0..n_vars {
        let raw_w: Vec<f64> = match weights {
            Some(ws) => ws[v]
                .iter()
                .map(|&w| if w.is_finite() && w > 0.0 { w } else { 1.0 })
                .collect(),
            None => vec![1.0; n_cp],
        };
        norm_ws.push(normalize_weights_geometric_mean_bounded(
            &raw_w,
            cfg.weight_lower,
            cfg.weight_upper,
        )?);
    }
    Ok(flatten_cp_weights(&cps, &norm_ws))
}

pub fn encode_tracking_template_from_history(
    cfg: &ParameterizationConfig,
    anchor: &[f64],
    reference_history: &[Vec<f64>],
    lower: &[f64],
    upper: &[f64],
    nominal_curve: Option<&[Vec<f64>]>,
) -> Result<Vec<f64>, Error> {
    if reference_history.len() <= 1 {
        return Ok(encode_constant_template(cfg, anchor));
    }
    let n_vars = anchor.len();
    let h = cfg.horizon.max(1);
    let m = reference_history.len();
    let last = &reference_history[m - 1];
    let prev = &reference_history[m - 2];
    let first_diff: Vec<f64> = (0..n_vars).map(|v| last[v] - prev[v]).collect();
    let second_diff: Vec<f64> = if m >= 3 {
        let prev2 = &reference_history[m - 3];
        (0..n_vars)
            .map(|v| first_diff[v] - (prev[v] - prev2[v]))
            .collect()
    } else {
        vec![0.0; n_vars]
    };
    let mut cont = Vec::with_capacity(h);
    for step in 1..=h {
        let s = step as f64;
        let mut row = Vec::with_capacity(n_vars);
        for v in 0..n_vars {
            let mut val = anchor[v] + s * first_diff[v] + 0.2 * s * s * second_diff[v];
            if let Some(nom) = nominal_curve
                && step - 1 < nom.len()
            {
                val = 0.6 * nom[step - 1][v] + 0.4 * val;
            }
            row.push(val.clamp(lower[v], upper[v]));
        }
        cont.push(row);
    }
    encode_curve_template(cfg, anchor, &cont, lower, upper, None)
}

pub fn shift_curve_by_window_step(curve: &[Vec<f64>], window_step: usize) -> Vec<Vec<f64>> {
    if curve.is_empty() || window_step == 0 {
        return curve.to_vec();
    }
    let n = curve.len();
    if window_step >= n {
        return vec![curve[n - 1].clone(); n];
    }
    let mut out = curve[window_step..].to_vec();
    out.extend(std::iter::repeat_n(curve[n - 1].clone(), window_step));
    out
}

pub fn shift_theta_by_window_step(
    cfg: &ParameterizationConfig,
    theta: &[f64],
    previous_anchor: &[f64],
    new_anchor: &[f64],
    lower: &[f64],
    upper: &[f64],
    window_step: usize,
) -> Result<Vec<f64>, Error> {
    let decoded = decode_curve_for_search(cfg, theta, previous_anchor, lower, upper)?;
    let shifted = shift_curve_by_window_step(&decoded.curve, window_step);
    encode_curve_template(
        cfg,
        new_anchor,
        &shifted,
        lower,
        upper,
        Some(&decoded.weights),
    )
}

pub fn perturb_with_noise(
    cfg: &ParameterizationConfig,
    theta: &[f64],
    lower_vec: &[f64],
    upper_vec: &[f64],
    noise: &[f64],
) -> Result<Vec<f64>, Error> {
    if noise.len() != theta.len() {
        return Err(err(ID_NURBS, "noise", "扰动噪声维度与 theta 不符"));
    }
    let repaired = repair_theta_for_search(cfg, theta, lower_vec, upper_vec)?;
    let perturbed: Vec<f64> = (0..repaired.len())
        .map(|i| {
            let span = (upper_vec[i] - lower_vec[i]).max(1e-8);
            repaired[i] + noise[i] * span
        })
        .collect();
    repair_theta_for_search(cfg, &perturbed, lower_vec, upper_vec)
}

pub fn crossover_with_alpha(
    cfg: &ParameterizationConfig,
    parent_a: &[f64],
    parent_b: &[f64],
    lower_vec: &[f64],
    upper_vec: &[f64],
    alpha: f64,
) -> Result<Vec<f64>, Error> {
    let a = repair_theta_for_search(cfg, parent_a, lower_vec, upper_vec)?;
    let b = repair_theta_for_search(cfg, parent_b, lower_vec, upper_vec)?;
    let child: Vec<f64> = (0..a.len())
        .map(|i| alpha * a[i] + (1.0 - alpha) * b[i])
        .collect();
    repair_theta_for_search(cfg, &child, lower_vec, upper_vec)
}
