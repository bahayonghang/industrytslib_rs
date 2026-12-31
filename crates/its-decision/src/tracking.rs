//! 虚拟跟踪与可达性代理：双矩阵迭代跟踪、死区、滞回、方向记忆与硬软罚项。

use its_core::Error;

pub const ID_VIRTUAL_TRACKING: &str = "direct:world:virtual_tracking";
const MAX_ITERS: usize = 4;
const CONVERGE_TOL: f64 = 1e-2;
const STEP_GAIN: f64 = 0.65;
const LEAD_GAIN: f64 = 0.25;
const MOVE_TIE_WEIGHT: f64 = 0.05;

#[derive(Clone, Debug)]
pub struct TrackingConfig {
    pub max_delta_ratio: f64,
    pub deadzone_ratio: f64,
    pub hysteresis_ratio: f64,
    pub direction_memory_ratio: f64,
    pub curve_penalty_weight: f64,
    pub curve_penalty_hard_threshold: f64,
    pub invalid_command_ratio_hard_threshold: f64,
    pub hysteresis_flip_hard_threshold: f64,
    pub direction_memory_breach_hard_threshold: f64,
    pub reachability_cost_hard_threshold: f64,
    pub variant: String,
}

#[derive(Clone, Debug)]
pub struct TrackingRequest {
    pub config: TrackingConfig,
    pub current_cv: Vec<f64>,
    pub current_mv: Vec<f64>,
    pub cv_lower_bounds: Vec<f64>,
    pub cv_upper_bounds: Vec<f64>,
    pub mv_lower_bounds: Vec<f64>,
    pub mv_upper_bounds: Vec<f64>,
    pub cv_to_mv_matrix: Vec<Vec<f64>>,
    pub mv_to_cv_matrix: Vec<Vec<f64>>,
    pub reference_curve: Vec<Vec<f64>>,
}

#[derive(Clone, Debug)]
pub struct TrackingOutput {
    pub target: Vec<Vec<f64>>,
    pub commanded: Vec<Vec<f64>>,
    pub effective: Vec<Vec<f64>>,
    pub proxy: Vec<Vec<f64>>,
    pub tracking_error: Vec<Vec<f64>>,
    pub iterations: Vec<usize>,
    pub iteration_errors: Vec<Vec<Vec<f64>>>,
    pub iteration_commands: Vec<Vec<Vec<f64>>>,
    pub iteration_effective: Vec<Vec<Vec<f64>>>,
    pub selected_iteration: Vec<usize>,
    pub invalid_command_ratio: f64,
    pub hysteresis_flip_ratio: f64,
    pub direction_memory_breach_ratio: f64,
    pub curve_penalty: f64,
    pub hard_block_penalty: f64,
    pub soft_penalty: f64,
    pub hard_threshold_pass: bool,
    pub reasons: Vec<String>,
    pub proxy_rows: usize,
    pub steps: usize,
}

fn err(field: &str, reason: &str) -> Error {
    Error::new("invalid_tracking", field, ID_VIRTUAL_TRACKING, reason)
}

fn matvec(matrix: &[Vec<f64>], vec: &[f64]) -> Vec<f64> {
    matrix
        .iter()
        .map(|row| row.iter().zip(vec).map(|(&a, &b)| a * b).sum())
        .collect()
}

pub fn build_history_target(
    current_cv: &[f64],
    history_samples: &[f64],
    horizon: usize,
) -> Result<Vec<Vec<f64>>, Error> {
    if current_cv.is_empty() || history_samples.is_empty() || horizon == 0 {
        return Err(err(
            "history_samples",
            "历史样本、当前 CV 或预测步长不能为空",
        ));
    }
    if history_samples.iter().any(|x| !x.is_finite()) {
        return Err(err("history_samples", "历史样本必须全部有限"));
    }
    let n = history_samples.len() as f64;
    let mean = history_samples.iter().sum::<f64>() / n;
    let mut residual = 0.0;
    let mut squares = 0.0;
    for &x in history_samples {
        let d = x - mean;
        residual += d;
        squares += d * d;
    }
    let var = (squares - residual * residual / n) / n;
    let roundoff = n * f64::EPSILON;
    let bound = roundoff * var + (roundoff * mean).powi(2);
    let scale = if var.is_finite() && var <= bound {
        1.0
    } else {
        var.sqrt()
    };
    let h = (*history_samples.last().unwrap() - mean) / scale;
    let terminal = 1.0 / (1.0 + (-h).exp());
    Ok((1..=horizon)
        .map(|k| {
            let frac = k as f64 / horizon as f64;
            current_cv
                .iter()
                .map(|&cur| cur + frac * (terminal - cur))
                .collect()
        })
        .collect())
}

fn validate_request(req: &TrackingRequest) -> Result<(Vec<f64>, Vec<f64>), Error> {
    if req.config.variant != "full" {
        return Err(err("variant", "仅支持 full 虚拟跟踪变体"));
    }
    let n_cv = req.current_cv.len();
    let n_mv = req.current_mv.len();
    if n_cv == 0 || n_mv == 0 || req.reference_curve.is_empty() {
        return Err(err("request", "CV、MV 或参考轨迹不能为空"));
    }
    if req.cv_lower_bounds.len() != n_cv
        || req.cv_upper_bounds.len() != n_cv
        || req.mv_lower_bounds.len() != n_mv
        || req.mv_upper_bounds.len() != n_mv
    {
        return Err(err("bounds", "上下界维度与通道数不一致"));
    }
    if req.cv_to_mv_matrix.len() != n_mv
        || req.cv_to_mv_matrix.iter().any(|r| r.len() != n_cv)
        || req.mv_to_cv_matrix.len() != n_cv
        || req.mv_to_cv_matrix.iter().any(|r| r.len() != n_mv)
    {
        return Err(err("matrices", "双向代理矩阵形状与 CV/MV 维度不匹配"));
    }
    if req.reference_curve.iter().any(|r| r.len() != n_cv) {
        return Err(err("reference_curve", "参考轨迹列数与 CV 维度不一致"));
    }
    let mut cv_span = Vec::with_capacity(n_cv);
    for c in 0..n_cv {
        let s = req.cv_upper_bounds[c] - req.cv_lower_bounds[c];
        if !s.is_finite() || s <= 0.0 {
            return Err(err("cv_bounds", "CV 上界必须严格大于下界"));
        }
        cv_span.push(s);
    }
    let mut mv_span = Vec::with_capacity(n_mv);
    for m in 0..n_mv {
        let s = req.mv_upper_bounds[m] - req.mv_lower_bounds[m];
        if !s.is_finite() || s <= 0.0 {
            return Err(err("mv_bounds", "MV 上界必须严格大于下界"));
        }
        mv_span.push(s);
    }
    Ok((cv_span, mv_span))
}

struct TrialBest {
    index: usize,
    obj: f64,
    cmd: Vec<f64>,
    eff: Vec<f64>,
    proxy: Vec<f64>,
    err_vec: Vec<f64>,
    invalid: f64,
    hyst_flip: f64,
    dmem_breach: f64,
    sign: Vec<i8>,
}

pub fn plan_virtual_tracking(req: &TrackingRequest) -> Result<TrackingOutput, Error> {
    let (cv_span, mv_span) = validate_request(req)?;
    let cfg = &req.config;
    let n_cv = req.current_cv.len();
    let n_mv = req.current_mv.len();

    let max_d: Vec<f64> = mv_span.iter().map(|s| cfg.max_delta_ratio * s).collect();
    let deadzone: Vec<f64> = mv_span.iter().map(|s| cfg.deadzone_ratio * s).collect();
    let hyst: Vec<f64> = mv_span.iter().map(|s| cfg.hysteresis_ratio * s).collect();
    let dmem: Vec<f64> = mv_span
        .iter()
        .map(|s| cfg.direction_memory_ratio * s)
        .collect();

    let mut prev_mv = req.current_mv.clone();
    let mut prev_cv = req.current_cv.clone();
    let mut u_cmd = prev_mv.clone();
    let mut prev_target = prev_cv.clone();
    let mut prev_eff_delta: Option<Vec<f64>> = None;
    let mut last_sign = vec![0i8; n_mv];

    let steps = req.reference_curve.len();
    let mut commanded = Vec::with_capacity(steps);
    let mut effective = Vec::with_capacity(steps);
    let mut proxy = Vec::with_capacity(steps);
    let mut tracking_error = Vec::with_capacity(steps);
    let mut iterations = Vec::with_capacity(steps);
    let mut iteration_commands = Vec::with_capacity(steps);
    let mut iteration_effective = Vec::with_capacity(steps);
    let mut iteration_errors = Vec::with_capacity(steps);
    let mut selected_iteration = Vec::with_capacity(steps);
    let mut icr_sum = 0.0;
    let mut hfr_sum = 0.0;
    let mut dmb_sum = 0.0;

    for target_step in &req.reference_curve {
        let mut y_iter = prev_cv.clone();
        let mut cmd_iter = u_cmd.clone();
        let mut step_cmds = Vec::with_capacity(MAX_ITERS);
        let mut step_effs = Vec::with_capacity(MAX_ITERS);
        let mut step_errs = Vec::with_capacity(MAX_ITERS);
        let mut best: Option<TrialBest> = None;

        for it in 0..MAX_ITERS {
            let lead: Vec<f64> = (0..n_cv)
                .map(|c| (target_step[c] - y_iter[c]) + LEAD_GAIN * (y_iter[c] - prev_target[c]))
                .collect();
            let du_raw = matvec(&req.cv_to_mv_matrix, &lead);
            let cmd_new: Vec<f64> = (0..n_mv)
                .map(|m| {
                    let step_u = STEP_GAIN * du_raw[m].clamp(-max_d[m], max_d[m]);
                    (cmd_iter[m] + step_u).clamp(req.mv_lower_bounds[m], req.mv_upper_bounds[m])
                })
                .collect();

            let mut eff = Vec::with_capacity(n_mv);
            let mut inv_step = 0.0;
            let mut hyst_step = 0.0;
            let mut dmb_step = 0.0;
            let mut new_sign = last_sign.clone();
            for m in 0..n_mv {
                let d_cmd = cmd_new[m] - prev_mv[m];
                let mut d_eff = if deadzone[m] > 0.0 && d_cmd.abs() < deadzone[m] {
                    inv_step += ((deadzone[m] - d_cmd.abs()) / mv_span[m]).max(0.0);
                    0.0
                } else {
                    d_cmd
                };
                if let Some(ref prev_d) = prev_eff_delta {
                    d_eff = d_eff.clamp(prev_d[m] - dmem[m], prev_d[m] + dmem[m]);
                    let excess = (d_eff - prev_d[m]).abs() - dmem[m];
                    if excess > 1e-12 {
                        dmb_step += excess / mv_span[m];
                    }
                }
                let e_m =
                    (prev_mv[m] + d_eff).clamp(req.mv_lower_bounds[m], req.mv_upper_bounds[m]);
                let actual_d = e_m - prev_mv[m];
                if last_sign[m] != 0 && d_cmd * (last_sign[m] as f64) < 0.0 && d_cmd.abs() > hyst[m]
                {
                    hyst_step += 1.0;
                }
                if actual_d > hyst[m] {
                    new_sign[m] = 1;
                } else if actual_d < -hyst[m] {
                    new_sign[m] = -1;
                }
                eff.push(e_m);
            }
            inv_step /= n_mv as f64;
            hyst_step /= n_mv as f64;
            dmb_step /= n_mv as f64;

            let d_u: Vec<f64> = (0..n_mv).map(|m| eff[m] - prev_mv[m]).collect();
            let d_cv = matvec(&req.mv_to_cv_matrix, &d_u);
            y_iter = (0..n_cv)
                .map(|c| {
                    (prev_cv[c] + d_cv[c]).clamp(req.cv_lower_bounds[c], req.cv_upper_bounds[c])
                })
                .collect();
            let err_vec: Vec<f64> = (0..n_cv)
                .map(|c| (y_iter[c] - target_step[c]).abs() / cv_span[c])
                .collect();
            let mean_e = err_vec.iter().sum::<f64>() / n_cv as f64;
            let move_norm = (0..n_mv)
                .map(|m| (eff[m] - prev_mv[m]).abs() / mv_span[m])
                .sum::<f64>()
                / n_mv as f64;
            let obj = mean_e + MOVE_TIE_WEIGHT * move_norm;
            if best.as_ref().is_none_or(|b| obj < b.obj) {
                best = Some(TrialBest {
                    index: it,
                    obj,
                    cmd: cmd_new.clone(),
                    eff: eff.clone(),
                    proxy: y_iter.clone(),
                    err_vec: err_vec.clone(),
                    invalid: inv_step,
                    hyst_flip: hyst_step,
                    dmem_breach: dmb_step,
                    sign: new_sign,
                });
            }
            cmd_iter = cmd_new.clone();
            step_cmds.push(cmd_new);
            step_effs.push(eff);
            step_errs.push(err_vec);
            if mean_e < CONVERGE_TOL {
                break;
            }
        }

        let chosen = best.expect("至少执行一次迭代");
        prev_eff_delta = Some((0..n_mv).map(|m| chosen.eff[m] - prev_mv[m]).collect());
        u_cmd = chosen.cmd.clone();
        prev_mv = chosen.eff.clone();
        prev_cv = chosen.proxy.clone();
        prev_target = target_step.clone();
        last_sign = chosen.sign;

        icr_sum += chosen.invalid;
        hfr_sum += chosen.hyst_flip;
        dmb_sum += chosen.dmem_breach;
        iterations.push(step_cmds.len());
        iteration_commands.push(step_cmds);
        iteration_effective.push(step_effs);
        iteration_errors.push(step_errs);
        selected_iteration.push(chosen.index);
        commanded.push(chosen.cmd);
        effective.push(chosen.eff);
        proxy.push(chosen.proxy);
        tracking_error.push(chosen.err_vec);
    }

    let invalid_command_ratio = icr_sum / steps as f64;
    let hysteresis_flip_ratio = hfr_sum / steps as f64;
    let direction_memory_breach_ratio = dmb_sum / steps as f64;
    let curve_penalty = tracking_error.iter().flatten().sum::<f64>() / (steps * n_cv) as f64;

    let checks = [
        (
            "curve_penalty",
            curve_penalty,
            cfg.curve_penalty_hard_threshold,
        ),
        (
            "invalid_command_ratio",
            invalid_command_ratio,
            cfg.invalid_command_ratio_hard_threshold,
        ),
        (
            "hysteresis_flip_ratio",
            hysteresis_flip_ratio,
            cfg.hysteresis_flip_hard_threshold,
        ),
        (
            "direction_memory_breach_ratio",
            direction_memory_breach_ratio,
            cfg.direction_memory_breach_hard_threshold,
        ),
    ];
    let mut reasons = Vec::new();
    let mut hard_block_penalty = 0.0;
    for (name, value, threshold) in checks {
        if value > threshold {
            reasons.push(name.to_owned());
            hard_block_penalty += value - threshold;
        }
    }
    let soft_penalty = cfg.curve_penalty_weight * curve_penalty
        + invalid_command_ratio
        + hysteresis_flip_ratio
        + direction_memory_breach_ratio;
    let hard_threshold_pass = reasons.is_empty();
    let proxy_rows = iterations.iter().sum();

    Ok(TrackingOutput {
        target: req.reference_curve.clone(),
        commanded,
        effective,
        proxy,
        tracking_error,
        iterations,
        iteration_errors,
        iteration_commands,
        iteration_effective,
        selected_iteration,
        invalid_command_ratio,
        hysteresis_flip_ratio,
        direction_memory_breach_ratio,
        curve_penalty,
        hard_block_penalty,
        soft_penalty,
        hard_threshold_pass,
        reasons,
        proxy_rows,
        steps,
    })
}
