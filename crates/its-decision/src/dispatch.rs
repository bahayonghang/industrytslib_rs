//! 包络投影、分块移动聚合、阶梯应用与下发运动学复核。

use its_core::Error;

use crate::parameterization::ParameterizationConfig;

const ORIGIN: &str = "its-decision::dispatch";

#[derive(Clone, Debug)]
pub struct EnvelopeVariable {
    pub name: String,
    pub max_abs_delta_from_recent_mean: f64,
}

#[derive(Clone, Debug)]
pub struct EnvelopeConfig {
    pub baseline_window_points: usize,
    pub terminal_window_points: usize,
    pub terminal_final_band_ratio: f64,
    pub terminal_target_policy: String,
    pub projection_mode: String,
    pub variables: Vec<EnvelopeVariable>,
}

#[derive(Clone, Debug)]
pub struct ProjectedCurve {
    pub curve: Vec<Vec<f64>>,
    pub envelope_low: Vec<(String, f64)>,
    pub envelope_high: Vec<(String, f64)>,
    pub projection_penalty: f64,
}

#[derive(Clone, Debug)]
pub struct DispatchPlan {
    pub block_ranges: Vec<[usize; 2]>,
    pub block_means: Vec<Vec<f64>>,
    pub blocks: Vec<Vec<f64>>,
    pub dense_curve: Vec<Vec<f64>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViolationKind {
    Amplitude,
    Rate,
}

impl ViolationKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Amplitude => "amplitude",
            Self::Rate => "rate",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Violation {
    pub kind: ViolationKind,
    pub step: usize,
    pub channel: usize,
}

#[derive(Clone, Debug)]
pub struct MotionReport {
    pub step_delta: Vec<Vec<f64>>,
    pub violations: Vec<Violation>,
    pub rate_cost: f64,
    pub curvature_cost: f64,
}

fn err(field: &str, reason: &str) -> Error {
    Error::new("invalid_dispatch", field, ORIGIN, reason)
}

pub fn project_curve(
    curve: &[Vec<f64>],
    lower: &[f64],
    upper: &[f64],
    history: Option<&[Vec<f64>]>,
    current: &[f64],
    envelope: &EnvelopeConfig,
) -> Result<ProjectedCurve, Error> {
    if curve.is_empty() || current.is_empty() {
        return Err(err("curve", "曲线或当前点不能为空"));
    }
    let n_vars = current.len();
    let horizon = curve.len();
    if lower.len() != n_vars || upper.len() != n_vars || envelope.variables.len() != n_vars {
        return Err(err("envelope", "包络变量数与上下界维数不一致"));
    }
    if envelope.projection_mode != "clip_then_smooth"
        && envelope.projection_mode != "diagnostic_only"
    {
        return Err(err("projection_mode", "不支持的包络投影模式"));
    }
    for v in 0..n_vars {
        if !upper[v].is_finite() || !lower[v].is_finite() || upper[v] <= lower[v] {
            return Err(err("bounds", "通道上下界必须有限且上界大于下界"));
        }
        let band = envelope.variables[v].max_abs_delta_from_recent_mean;
        if !band.is_finite() || band < 0.0 {
            return Err(err(
                "max_abs_delta_from_recent_mean",
                "包络带宽须为非负有限数",
            ));
        }
    }

    let recent_mean: Vec<f64> = if let Some(hist) = history {
        if hist.is_empty() || envelope.baseline_window_points == 0 {
            return Err(err(
                "history",
                "历史窗口不能为空且 baseline_window_points 须大于 0",
            ));
        }
        let start = hist.len().saturating_sub(envelope.baseline_window_points);
        let slice = &hist[start..];
        if slice.iter().any(|row| row.len() != n_vars) {
            return Err(err("history", "历史曲线列数与当前点不一致"));
        }
        (0..n_vars)
            .map(|v| slice.iter().map(|r| r[v]).sum::<f64>() / slice.len() as f64)
            .collect()
    } else {
        current.to_vec()
    };

    let mut env_low = Vec::with_capacity(n_vars);
    let mut env_high = Vec::with_capacity(n_vars);
    let mut lo_vec = Vec::with_capacity(n_vars);
    let mut hi_vec = Vec::with_capacity(n_vars);
    for v in 0..n_vars {
        let band = envelope.variables[v].max_abs_delta_from_recent_mean;
        let lo = lower[v].max(recent_mean[v] - band);
        let hi = upper[v].min(recent_mean[v] + band);
        env_low.push((envelope.variables[v].name.clone(), lo));
        env_high.push((envelope.variables[v].name.clone(), hi));
        lo_vec.push(lo);
        hi_vec.push(hi);
    }

    let mut projected: Vec<Vec<f64>> = Vec::with_capacity(horizon);
    for row in curve {
        if row.len() != n_vars {
            return Err(err("curve", "曲线各步通道数不一致"));
        }
        projected.push(
            (0..n_vars)
                .map(|v| row[v].clamp(lo_vec[v], hi_vec[v]))
                .collect(),
        );
    }

    if envelope.projection_mode == "clip_then_smooth" && envelope.terminal_window_points > 1 {
        if envelope.terminal_target_policy != "candidate_terminal" {
            return Err(err(
                "terminal_target_policy",
                "仅支持 candidate_terminal 终端策略",
            ));
        }
        let tw = envelope.terminal_window_points.min(horizon);
        if tw > 1 {
            let terminal = projected[horizon - 1].clone();
            for i in 0..tw {
                let t = horizon - tw + i;
                let s = i as f64 / (tw - 1) as f64;
                let blend = s * s;
                for v in 0..n_vars {
                    projected[t][v] = (1.0 - blend) * projected[t][v] + blend * terminal[v];
                }
            }
        }
    }

    let mut penalty_sum = 0.0;
    for t in 0..horizon {
        for v in 0..n_vars {
            penalty_sum += (curve[t][v] - projected[t][v]).abs() / (upper[v] - lower[v]);
        }
    }
    let projection_penalty = penalty_sum / (horizon * n_vars) as f64;

    Ok(ProjectedCurve {
        curve: projected,
        envelope_low: env_low,
        envelope_high: env_high,
        projection_penalty,
    })
}

pub fn build_dispatch_plan(
    projected: &[Vec<f64>],
    current: &[f64],
    cfg: &ParameterizationConfig,
) -> Result<DispatchPlan, Error> {
    if cfg.dispatch_mode != "move_blocking" {
        return Err(err("dispatch_mode", "仅支持 move_blocking 分块下发模式"));
    }
    if cfg.aggregation_strategy != "mean" {
        return Err(err("aggregation_strategy", "仅支持 mean 分块聚合策略"));
    }
    let horizon = projected.len();
    let n_vars = current.len();
    let n_blocks = cfg.action_block_count;
    if horizon == 0 || n_vars == 0 || n_blocks == 0 || n_blocks > horizon {
        return Err(err(
            "action_block_count",
            "预测步长、变量数与分块数必须合法",
        ));
    }
    if cfg.dispatch_max_block_jump_per_var.len() != n_vars
        || cfg
            .dispatch_max_block_jump_per_var
            .iter()
            .any(|&x| !x.is_finite() || x < 0.0)
    {
        return Err(err("dispatch_max_block_jump_per_var", "块间跳变限速非法"));
    }
    let limits = &cfg.dispatch_max_block_jump_per_var;
    let mut block_ranges = Vec::with_capacity(n_blocks);
    let mut block_means = Vec::with_capacity(n_blocks);
    let mut blocks = Vec::with_capacity(n_blocks);
    let mut dense_curve = vec![Vec::new(); horizon];
    let mut prev = current.to_vec();

    for i in 0..n_blocks {
        let start = i * horizon / n_blocks;
        let end = (i + 1) * horizon / n_blocks;
        let len = (end - start) as f64;
        let mut means = vec![0.0; n_vars];
        for row in &projected[start..end] {
            if row.len() != n_vars {
                return Err(err("projected", "投影曲线各步通道数不一致"));
            }
            for v in 0..n_vars {
                means[v] += row[v];
            }
        }
        for mean in &mut means {
            *mean /= len;
        }
        let limited: Vec<f64> = (0..n_vars)
            .map(|v| means[v].clamp(prev[v] - limits[v], prev[v] + limits[v]))
            .collect();
        for slot in &mut dense_curve[start..end] {
            *slot = limited.clone();
        }
        block_ranges.push([start, end]);
        block_means.push(means);
        prev = limited.clone();
        blocks.push(limited);
    }

    Ok(DispatchPlan {
        block_ranges,
        block_means,
        blocks,
        dense_curve,
    })
}

pub fn build_stepped_curve(
    dispatched: &[Vec<f64>],
    current: &[f64],
    steps: usize,
    target: &str,
) -> Result<Vec<Vec<f64>>, Error> {
    if target != "nurbs_terminal" {
        return Err(err("target", "仅支持 nurbs_terminal 阶梯目标"));
    }
    let horizon = dispatched.len();
    let n_vars = current.len();
    if horizon == 0 || n_vars == 0 || steps == 0 {
        return Err(err("steps", "阶梯步数、曲线与变量数必须大于 0"));
    }
    let end = &dispatched[horizon - 1];
    if end.len() != n_vars {
        return Err(err("dispatched", "终端点与当前点通道数不一致"));
    }
    let mut curve = Vec::with_capacity(horizon);
    for t in 0..horizon {
        let k = (t * steps / horizon) + 1;
        let frac = k as f64 / steps as f64;
        curve.push(
            (0..n_vars)
                .map(|v| current[v] + frac * (end[v] - current[v]))
                .collect(),
        );
    }
    Ok(curve)
}

pub fn evaluate_motion(
    curve: &[Vec<f64>],
    anchor: &[f64],
    lower: &[f64],
    upper: &[f64],
    step_limits: &[f64],
) -> Result<MotionReport, Error> {
    let horizon = curve.len();
    let n_vars = anchor.len();
    if horizon == 0
        || n_vars == 0
        || lower.len() != n_vars
        || upper.len() != n_vars
        || step_limits.len() != n_vars
    {
        return Err(err("motion", "运动学复核输入维度为空或不一致"));
    }
    if step_limits.iter().any(|&x| !x.is_finite() || x <= 0.0) {
        return Err(err("step_limits", "速率上限必须为正有限数"));
    }

    let mut step_delta = Vec::with_capacity(horizon);
    let mut amp_violations = Vec::new();
    let mut rate_violations = Vec::new();
    let mut rate_sum = 0.0;
    for t in 0..horizon {
        let row = &curve[t];
        if row.len() != n_vars {
            return Err(err("curve", "曲线各步通道数不一致"));
        }
        let prev = if t == 0 { anchor } else { &curve[t - 1] };
        let mut delta = Vec::with_capacity(n_vars);
        for v in 0..n_vars {
            let val = row[v];
            if val < lower[v] || val > upper[v] {
                amp_violations.push(Violation {
                    kind: ViolationKind::Amplitude,
                    step: t,
                    channel: v,
                });
            }
            let dv = val - prev[v];
            if dv.abs() > step_limits[v] {
                rate_violations.push(Violation {
                    kind: ViolationKind::Rate,
                    step: t,
                    channel: v,
                });
            }
            rate_sum += dv.abs() / step_limits[v];
            delta.push(dv);
        }
        step_delta.push(delta);
    }

    let rate_cost = rate_sum / (horizon * n_vars) as f64;
    let curvature_cost = if horizon > 1 {
        let mut curv_sum = 0.0;
        for t in 1..horizon {
            for v in 0..n_vars {
                curv_sum += (step_delta[t][v] - step_delta[t - 1][v]).abs() / step_limits[v];
            }
        }
        curv_sum / ((horizon - 1) * n_vars) as f64
    } else {
        0.0
    };

    amp_violations.extend(rate_violations);
    Ok(MotionReport {
        step_delta,
        violations: amp_violations,
        rate_cost,
        curvature_cost,
    })
}

pub fn predicted_mv_rate_cost(
    prediction: &[Vec<f64>],
    anchor: &[f64],
    rate_limits: &[f64],
) -> Result<f64, Error> {
    let horizon = prediction.len();
    let n_vars = anchor.len();
    if horizon == 0 || n_vars == 0 || rate_limits.len() != n_vars {
        return Err(err("prediction", "预测速率代价输入维度为空或不一致"));
    }
    if rate_limits.iter().any(|&x| !x.is_finite() || x <= 0.0) {
        return Err(err("rate_limits", "速率上限必须为正有限数"));
    }
    let mut excess_sum = 0.0;
    for t in 0..horizon {
        let prev = if t == 0 { anchor } else { &prediction[t - 1] };
        if prediction[t].len() != n_vars {
            return Err(err("prediction", "预测曲线各步通道数不一致"));
        }
        for v in 0..n_vars {
            let dv = (prediction[t][v] - prev[v]).abs();
            excess_sum += (dv - rate_limits[v]).max(0.0) / rate_limits[v];
        }
    }
    Ok(excess_sum / (horizon * n_vars) as f64)
}

pub fn profile_smoothness_costs(
    candidate: &[f64],
    current: &[f64],
    horizon: usize,
) -> Result<(f64, f64), Error> {
    if candidate.is_empty() || candidate.len() != current.len() || horizon == 0 {
        return Err(err("candidate", "规则平滑代价输入维度非法"));
    }
    let rate: f64 = candidate
        .iter()
        .zip(current)
        .map(|(&c, &cur)| (c - cur).abs())
        .sum::<f64>()
        / candidate.len() as f64;
    let curvature = if horizon > 1 {
        rate * horizon as f64 / (horizon - 1) as f64
    } else {
        0.0
    };
    Ok((rate, curvature))
}
