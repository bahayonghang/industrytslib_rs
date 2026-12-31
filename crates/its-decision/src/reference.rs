//! 参考轨迹与规则决策（#29）统一 JSON 分派入口，供示例与 Python 绑定复用。

use its_core::{Error, RunContext};
use serde_json::{Map, Value, json};

use crate::decision::calibrated::{
    ApplicationMode, CalibratedResponse, evaluate_curve_candidate, evaluate_rule_profile,
};
use crate::decision::{
    ID_KEEP_LAST, ID_RULE_SMOOTHING, KpiMetricRule, KpiPhysicalConfig, ResponseSpec, RuleProfile,
    ScoreOutput,
};
use crate::dispatch::{EnvelopeConfig, EnvelopeVariable, MotionReport};
use crate::parameterization::{BasisKind, ID_FIXED_BASIS, ID_NURBS, ParameterizationConfig};
use crate::tracking::{
    ID_VIRTUAL_TRACKING, TrackingConfig, TrackingRequest, build_history_target,
    plan_virtual_tracking,
};

const ORIGIN: &str = "trajectory_reference";

fn dec_err(field: &str, reason: impl Into<String>) -> Error {
    Error::new("invalid_config", field, ORIGIN, reason)
}

fn obj(v: &Value, key: &str) -> Result<Map<String, Value>, Error> {
    v.get(key)
        .and_then(Value::as_object)
        .cloned()
        .ok_or_else(|| dec_err(key, format!("缺少对象字段：{key}")))
}

fn req<'a>(m: &'a Value, key: &str) -> Result<&'a Value, Error> {
    m.get(key)
        .ok_or_else(|| dec_err(key, format!("缺少字段：{key}")))
}

fn f64_v(v: &Value, key: &str) -> Result<f64, Error> {
    req(v, key)?
        .as_f64()
        .ok_or_else(|| dec_err(key, format!("字段须为数字：{key}")))
}

fn usize_v(v: &Value, key: &str) -> Result<usize, Error> {
    req(v, key)?
        .as_u64()
        .map(|x| x as usize)
        .ok_or_else(|| dec_err(key, format!("字段须为非负整数：{key}")))
}

fn bool_v(v: &Value, key: &str) -> Result<bool, Error> {
    req(v, key)?
        .as_bool()
        .ok_or_else(|| dec_err(key, format!("字段须为布尔值：{key}")))
}

fn str_v(v: &Value, key: &str) -> Result<String, Error> {
    req(v, key)?
        .as_str()
        .map(ToOwned::to_owned)
        .ok_or_else(|| dec_err(key, format!("字段须为字符串：{key}")))
}

fn vec_f64(v: &Value, key: &str) -> Result<Vec<f64>, Error> {
    let arr = req(v, key)?
        .as_array()
        .ok_or_else(|| dec_err(key, format!("字段须为数组：{key}")))?;
    arr.iter()
        .map(|x| {
            x.as_f64()
                .ok_or_else(|| dec_err(key, format!("数组元素须为数字：{key}")))
        })
        .collect()
}

fn mat_f64(v: &Value, key: &str) -> Result<Vec<Vec<f64>>, Error> {
    let rows = req(v, key)?
        .as_array()
        .ok_or_else(|| dec_err(key, format!("字段须为二维数组：{key}")))?;
    rows.iter()
        .map(|row| {
            row.as_array()
                .ok_or_else(|| dec_err(key, format!("行须为数组：{key}")))
                .and_then(|cols| {
                    cols.iter()
                        .map(|x| {
                            x.as_f64()
                                .ok_or_else(|| dec_err(key, format!("元素须为数字：{key}")))
                        })
                        .collect()
                })
        })
        .collect()
}

fn parse_response(v: &Value) -> Result<ResponseSpec, Error> {
    let fit_range_vec = req(v, "fit_range")?
        .as_array()
        .ok_or_else(|| dec_err("fit_range", "fit_range 须为数组"))?;
    if fit_range_vec.len() != 2 {
        return Err(dec_err("fit_range", "fit_range 长度须为 2"));
    }
    let ml = req(v, "ml_params")?;
    Ok(ResponseSpec {
        history_samples: vec_f64(v, "history_samples")?,
        fit_range: [
            fit_range_vec[0]
                .as_u64()
                .ok_or_else(|| dec_err("fit_range", "fit_range[0] 非整数"))? as usize,
            fit_range_vec[1]
                .as_u64()
                .ok_or_else(|| dec_err("fit_range", "fit_range[1] 非整数"))? as usize,
        ],
        history_index: usize_v(v, "history_index")?,
        design: mat_f64(v, "design")?,
        labels: vec_f64(v, "labels")?,
        alpha: f64_v(ml, "alpha")?,
        fit_intercept: bool_v(ml, "fit_intercept")?,
        solver: str_v(ml, "solver")?,
        limit: f64_v(v, "limit")?,
        aim: f64_v(v, "aim")?,
        tolerance: f64_v(v, "tolerance")?,
    })
}

fn parse_envelope(v: &Value, default_mode: &str) -> Result<EnvelopeConfig, Error> {
    let defs = req(v, "defaults")?;
    let vars = req(v, "variables")?
        .as_array()
        .ok_or_else(|| dec_err("variables", "reference_envelope.variables 须为数组"))?;
    let variables = vars
        .iter()
        .map(|item| {
            Ok(EnvelopeVariable {
                name: str_v(item, "name")?,
                max_abs_delta_from_recent_mean: f64_v(item, "max_abs_delta_from_recent_mean")?,
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;
    Ok(EnvelopeConfig {
        baseline_window_points: defs
            .get("baseline_window_points")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize,
        terminal_window_points: defs
            .get("terminal_window_points")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize,
        terminal_final_band_ratio: defs
            .get("terminal_final_band_ratio")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        terminal_target_policy: defs
            .get("terminal_target_policy")
            .and_then(Value::as_str)
            .unwrap_or("candidate_terminal")
            .to_owned(),
        projection_mode: defs
            .get("projection_mode")
            .and_then(Value::as_str)
            .unwrap_or(default_mode)
            .to_owned(),
        variables,
    })
}

fn parse_curve_config(v: &Value) -> Result<ParameterizationConfig, Error> {
    Ok(ParameterizationConfig {
        horizon: usize_v(v, "horizon")?,
        dispatch_steps: usize_v(v, "dispatch_steps")?,
        dispatch_mode: str_v(v, "dispatch_mode")?,
        action_block_count: usize_v(v, "action_block_count")?,
        aggregation_strategy: str_v(v, "aggregation_strategy")?,
        n_control_points: usize_v(v, "n_control_points")?,
        degree: usize_v(v, "degree")?,
        weight_lower: f64_v(v, "weight_lower")?,
        weight_upper: f64_v(v, "weight_upper")?,
        weight_normalization: str_v(v, "weight_normalization")?,
        dispatch_history_band_per_var: vec_f64(v, "dispatch_history_band_per_var")?,
        dispatch_max_block_jump_per_var: vec_f64(v, "dispatch_max_block_jump_per_var")?,
        control_point_rate_band_per_var: vec_f64(v, "control_point_rate_band_per_var")?,
        terminal_band_ratio: f64_v(v, "terminal_band_ratio")?,
        terminal_band_hard_kill: bool_v(v, "terminal_band_hard_kill")?,
        max_step_delta_ratio: f64_v(v, "max_step_delta_ratio")?,
        max_second_diff_ratio: f64_v(v, "max_second_diff_ratio")?,
        max_direction_changes_per_var: usize_v(v, "max_direction_changes_per_var")?,
    })
}

fn insert_score_and_motion(
    map: &mut Map<String, Value>,
    score: &ScoreOutput,
    motion: &MotionReport,
) {
    map.insert("history".to_owned(), json!(score.history));
    map.insert("coefficients".to_owned(), json!(score.coefficients));
    map.insert("prediction".to_owned(), json!(score.prediction));
    map.insert("f".to_owned(), json!(score.f));
    map.insert("g".to_owned(), json!(score.g));
    map.insert("h".to_owned(), json!(score.h));
    map.insert("cv".to_owned(), json!(score.cv));

    let mut work = Map::new();
    work.insert("model_calls".to_owned(), json!(score.work.model_calls));
    work.insert("model_rows".to_owned(), json!(score.work.model_rows));
    work.insert(
        "candidate_events".to_owned(),
        json!(score.work.candidate_events),
    );
    if let Some(v) = score.work.baseline_rows {
        work.insert("baseline_rows".to_owned(), json!(v));
    }
    if let Some(v) = score.work.evolution_evaluations {
        work.insert("evolution_evaluations".to_owned(), json!(v));
    }
    if let Some(v) = score.work.generations {
        work.insert("generations".to_owned(), json!(v));
    }
    if let Some(v) = score.work.recheck_rows {
        work.insert("recheck_rows".to_owned(), json!(v));
    }
    map.insert("work".to_owned(), Value::Object(work));

    let violations: Vec<Value> = motion
        .violations
        .iter()
        .map(|v| json!([v.kind.as_str(), v.step, v.channel]))
        .collect();
    map.insert("step_delta".to_owned(), json!(motion.step_delta));
    map.insert("violations".to_owned(), Value::Array(violations));
    map.insert(
        "dispatched_cv_rate_cost".to_owned(),
        json!(motion.rate_cost),
    );
    map.insert(
        "dispatched_cv_curvature_cost".to_owned(),
        json!(motion.curvature_cost),
    );
}

fn run_curve(inputs: &Value, ctx: &RunContext) -> Result<Value, Error> {
    let kind = BasisKind::parse(&str_v(inputs, "kind")?)?;
    let cfg = parse_curve_config(req(inputs, "config")?)?;
    let app_v = req(inputs, "application")?;
    let application = match str_v(app_v, "mode")?.as_str() {
        "move_blocking" => ApplicationMode::MoveBlocking,
        "stepped" => ApplicationMode::Stepped {
            steps: usize_v(app_v, "steps")?,
            target: str_v(app_v, "target")?,
        },
        other => {
            return Err(dec_err(
                "application.mode",
                format!("未知 application.mode：{other}"),
            ));
        }
    };
    let theta = vec_f64(inputs, "theta")?;
    let current = vec_f64(inputs, "current_point")?;
    let lower = vec_f64(inputs, "lower_bounds")?;
    let upper = vec_f64(inputs, "upper_bounds")?;
    let envelope = parse_envelope(req(inputs, "reference_envelope")?, "clip_then_smooth")?;
    let history = mat_f64(inputs, "tracking_history_curve")?;
    let response = CalibratedResponse::fit(&parse_response(req(inputs, "response")?)?, ctx)?;

    let out = evaluate_curve_candidate(
        kind,
        &cfg,
        &application,
        &theta,
        &current,
        &lower,
        &upper,
        &envelope,
        &history,
        &response,
        ctx,
    )?;

    let env_low: Map<String, Value> = out
        .projected
        .envelope_low
        .iter()
        .map(|(k, v)| (k.clone(), json!(v)))
        .collect();
    let env_high: Map<String, Value> = out
        .projected
        .envelope_high
        .iter()
        .map(|(k, v)| (k.clone(), json!(v)))
        .collect();
    let gc = &out.decoded.geometry_costs;
    let geometry_costs = json!({
        "anchor_pull_excess": gc.anchor_pull_excess,
        "bound_violation": gc.bound_violation,
        "curvature_integral": gc.curvature_integral,
        "direction_change_excess": gc.direction_change_excess,
        "late_acceleration_excess": gc.late_acceleration_excess,
        "late_bump_excess": gc.late_bump_excess,
        "monotone_tail_excess": gc.monotone_tail_excess,
        "second_excess": gc.second_excess,
        "step_excess": gc.step_excess,
        "terminal_excess": gc.terminal_excess,
        "total_penalty": gc.total_penalty,
    });

    let mut map = Map::new();
    map.insert("parameter_dim".to_owned(), json!(out.decoded.parameter_dim));
    map.insert(
        "effective_parameter_dim".to_owned(),
        json!(out.decoded.effective_parameter_dim),
    );
    map.insert("degree".to_owned(), json!(out.decoded.degree));
    map.insert(
        "parameter_lower".to_owned(),
        json!(out.decoded.parameter_lower),
    );
    map.insert(
        "parameter_upper".to_owned(),
        json!(out.decoded.parameter_upper),
    );
    map.insert(
        "repaired_theta".to_owned(),
        json!(out.decoded.repaired_theta),
    );
    map.insert(
        "control_points".to_owned(),
        json!(out.decoded.control_points),
    );
    map.insert("weights".to_owned(), json!(out.decoded.weights));
    map.insert("decoded_curve".to_owned(), json!(out.decoded.full_curve));
    map.insert(
        "geometry_feasible".to_owned(),
        json!(out.decoded.geometry_feasible),
    );
    map.insert(
        "geometry_penalty".to_owned(),
        json!(out.decoded.geometry_penalty),
    );
    map.insert(
        "projection_penalty".to_owned(),
        json!(out.projected.projection_penalty),
    );
    map.insert("envelope_low".to_owned(), Value::Object(env_low));
    map.insert("envelope_high".to_owned(), Value::Object(env_high));
    map.insert("tail_stable".to_owned(), json!(out.decoded.tail_stable));
    map.insert("projected_curve".to_owned(), json!(out.projected.curve));
    map.insert("block_ranges".to_owned(), json!(out.plan.block_ranges));
    map.insert("block_means".to_owned(), json!(out.plan.block_means));
    map.insert("blocks".to_owned(), json!(out.plan.blocks));
    map.insert("scored_curve".to_owned(), json!(out.scored_curve));
    map.insert("geometry_costs".to_owned(), geometry_costs);
    insert_score_and_motion(&mut map, &out.score_output, &out.motion);
    if let Some(extra) = out.stepped_extra {
        map.insert("dispatched_curve".to_owned(), json!(extra.dispatched_curve));
        map.insert(
            "dispatch_prediction".to_owned(),
            json!(extra.dispatch_prediction),
        );
        map.insert(
            "dispatch_motion".to_owned(),
            json!({
                "dispatched_cv_rate_cost": extra.dispatch_rate_cost,
                "dispatched_cv_curvature_cost": extra.dispatch_curvature_cost,
            }),
        );
    }
    map.insert("status".to_owned(), json!(out.status.as_str()));
    map.insert("reasons".to_owned(), json!(out.reasons));
    map.insert("primary_reason".to_owned(), json!(out.primary_reason));
    Ok(Value::Object(map))
}

fn run_rule(inputs: &Value, ctx: &RunContext) -> Result<Value, Error> {
    let profile = RuleProfile::parse(&str_v(inputs, "profile")?)?;
    let horizon = usize_v(inputs, "decision_horizon")?;
    let current = vec_f64(inputs, "current_point")?;
    let lower = vec_f64(inputs, "lower_bounds")?;
    let upper = vec_f64(inputs, "upper_bounds")?;
    let rate_limits = vec_f64(inputs, "rate_limits")?;
    let envelope = parse_envelope(req(inputs, "reference_envelope")?, "diagnostic_only")?;
    let kpi_v = req(inputs, "kpi_physical_validity")?;
    let metrics_obj = obj(kpi_v, "metrics")?;
    let mut metrics = Vec::with_capacity(current.len());
    for j in 0..current.len() {
        let name = format!("response_{j}");
        let m = metrics_obj.get(&name).ok_or_else(|| {
            dec_err(
                "kpi_physical_validity.metrics",
                format!("缺少 KPI 规则：{name}"),
            )
        })?;
        metrics.push(KpiMetricRule {
            name,
            valid_min: f64_v(m, "valid_min")?,
            valid_max: f64_v(m, "valid_max")?,
            max_step_jump: f64_v(m, "max_step_jump")?,
            max_history_tail_jump: f64_v(m, "max_history_tail_jump")?,
        });
    }
    let kpi = KpiPhysicalConfig {
        enabled: bool_v(kpi_v, "enabled")?,
        metrics,
    };
    let response = CalibratedResponse::fit(&parse_response(req(inputs, "response")?)?, ctx)?;

    let out = evaluate_rule_profile(
        profile,
        horizon,
        &current,
        &lower,
        &upper,
        &rate_limits,
        &envelope,
        &kpi,
        &response,
        ctx,
    )?;

    let kpi_failures: Vec<Value> = out
        .kpi_failures
        .iter()
        .map(|f| json!([f.metric, f.step, f.reason]))
        .collect();
    let mut map = Map::new();
    map.insert("candidate".to_owned(), json!(out.candidate));
    map.insert("scored_curve".to_owned(), json!(out.scored_curve));
    map.insert("projected_curve".to_owned(), json!(out.projected_curve));
    map.insert("selected_index".to_owned(), json!(out.selected_index));
    map.insert(
        "baseline_prediction".to_owned(),
        json!(out.baseline_prediction),
    );
    map.insert("score".to_owned(), json!(out.score));
    map.insert("upstream_masks".to_owned(), json!(out.upstream_masks));
    map.insert("kpi_failures".to_owned(), Value::Array(kpi_failures));
    map.insert(
        "costs".to_owned(),
        json!({
            "tracking": out.costs.tracking,
            "quality": out.costs.quality,
            "movement": out.costs.movement,
            "reachability": out.costs.reachability,
            "projection": out.costs.projection,
            "kpi": out.costs.kpi,
            "profile_rate": out.costs.profile_rate,
            "profile_curvature": out.costs.profile_curvature,
        }),
    );
    map.insert("feasible".to_owned(), json!(out.feasible));
    map.insert("acceptable".to_owned(), json!(out.acceptable));
    map.insert("deployable".to_owned(), json!(out.deployable));
    map.insert("hold_reason".to_owned(), json!(out.hold_reason));
    map.insert("suggestion".to_owned(), json!(out.suggestion));
    insert_score_and_motion(&mut map, &out.score_output, &out.motion);
    map.insert("status".to_owned(), json!(out.status.as_str()));
    map.insert("reasons".to_owned(), json!(out.reasons));
    map.insert("primary_reason".to_owned(), json!(out.primary_reason));
    Ok(Value::Object(map))
}

fn run_tracking(inputs: &Value) -> Result<Value, Error> {
    let cfg_v = req(inputs, "config")?;
    let config = TrackingConfig {
        max_delta_ratio: f64_v(cfg_v, "max_delta_ratio")?,
        deadzone_ratio: f64_v(cfg_v, "deadzone_ratio")?,
        hysteresis_ratio: f64_v(cfg_v, "hysteresis_ratio")?,
        direction_memory_ratio: f64_v(cfg_v, "direction_memory_ratio")?,
        curve_penalty_weight: f64_v(cfg_v, "curve_penalty_weight")?,
        curve_penalty_hard_threshold: f64_v(cfg_v, "curve_penalty_hard_threshold")?,
        invalid_command_ratio_hard_threshold: f64_v(cfg_v, "invalid_command_ratio_hard_threshold")?,
        hysteresis_flip_hard_threshold: f64_v(cfg_v, "hysteresis_flip_hard_threshold")?,
        direction_memory_breach_hard_threshold: f64_v(
            cfg_v,
            "direction_memory_breach_hard_threshold",
        )?,
        reachability_cost_hard_threshold: f64_v(cfg_v, "reachability_cost_hard_threshold")?,
        variant: str_v(cfg_v, "variant")?,
    };
    let current_cv = vec_f64(inputs, "current_cv")?;
    let reference_curve = if inputs.get("history_samples").is_some() {
        build_history_target(
            &current_cv,
            &vec_f64(inputs, "history_samples")?,
            usize_v(inputs, "horizon")?,
        )?
    } else {
        mat_f64(inputs, "reference_curve")?
    };
    let out = plan_virtual_tracking(&TrackingRequest {
        config,
        current_cv,
        current_mv: vec_f64(inputs, "current_mv")?,
        cv_lower_bounds: vec_f64(inputs, "cv_lower_bounds")?,
        cv_upper_bounds: vec_f64(inputs, "cv_upper_bounds")?,
        mv_lower_bounds: vec_f64(inputs, "mv_lower_bounds")?,
        mv_upper_bounds: vec_f64(inputs, "mv_upper_bounds")?,
        cv_to_mv_matrix: mat_f64(inputs, "cv_to_mv_matrix")?,
        mv_to_cv_matrix: mat_f64(inputs, "mv_to_cv_matrix")?,
        reference_curve,
    })?;
    Ok(json!({
        "target": out.target,
        "commanded": out.commanded,
        "effective": out.effective,
        "proxy": out.proxy,
        "tracking_error": out.tracking_error,
        "iterations": out.iterations,
        "iteration_errors": out.iteration_errors,
        "iteration_commands": out.iteration_commands,
        "iteration_effective": out.iteration_effective,
        "selected_iteration": out.selected_iteration,
        "invalid_command_ratio": out.invalid_command_ratio,
        "hysteresis_flip_ratio": out.hysteresis_flip_ratio,
        "direction_memory_breach_ratio": out.direction_memory_breach_ratio,
        "curve_penalty": out.curve_penalty,
        "hard_block_penalty": out.hard_block_penalty,
        "soft_penalty": out.soft_penalty,
        "hard_threshold_pass": out.hard_threshold_pass,
        "reasons": out.reasons,
        "work": {
            "proxy_rows": out.proxy_rows,
            "steps": out.steps,
        },
    }))
}

pub fn run_reference_json(raw: &str, ctx: &RunContext) -> Result<Value, Error> {
    ctx.check()?;
    let request: Value =
        serde_json::from_str(raw).map_err(|e| dec_err("request", e.to_string()))?;
    let id = str_v(&request, "id")?;
    let _scenario = str_v(&request, "scenario")?;
    let _branch = str_v(&request, "branch")?;
    let inputs = req(&request, "inputs")?;

    match id.as_str() {
        ID_NURBS | ID_FIXED_BASIS => run_curve(inputs, ctx),
        ID_KEEP_LAST | ID_RULE_SMOOTHING => run_rule(inputs, ctx),
        ID_VIRTUAL_TRACKING => run_tracking(inputs),
        other => Err(Error::new(
            "unknown_algorithm",
            "id",
            ORIGIN,
            format!("不支持的规范 ID：{other}"),
        )),
    }
}
