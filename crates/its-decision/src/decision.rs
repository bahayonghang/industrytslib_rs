//! 决策状态、原因码、KPI 物理校验、规则基准与标定 Ridge 响应评价（可供 #31 复用）。

use its_core::Error;

use crate::dispatch::{DispatchPlan, MotionReport, ProjectedCurve};
use crate::parameterization::DecodedCurve;

pub const ID_KEEP_LAST: &str = "direct:search:keep_last";
pub const ID_RULE_SMOOTHING: &str = "direct:search:rule_smoothing";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecisionStatus {
    AcceptedAction,
    AcceptedNoop,
    NoDeployableCandidate,
}

impl DecisionStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AcceptedAction => "accepted_action",
            Self::AcceptedNoop => "accepted_noop",
            Self::NoDeployableCandidate => "no_deployable_candidate",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleProfile {
    KeepLast,
    RuleSmoothing,
}

impl RuleProfile {
    pub fn parse(raw: &str) -> Result<Self, Error> {
        match raw {
            "apc_nominal_keep_last" => Ok(Self::KeepLast),
            "rule_based_smoothing" => Ok(Self::RuleSmoothing),
            _ => Err(Error::new(
                "invalid_profile",
                "profile",
                ID_RULE_SMOOTHING,
                "不支持的规则基准策略",
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::KeepLast => "apc_nominal_keep_last",
            Self::RuleSmoothing => "rule_based_smoothing",
        }
    }
}

#[derive(Clone, Debug)]
pub struct KpiMetricRule {
    pub name: String,
    pub valid_min: f64,
    pub valid_max: f64,
    pub max_step_jump: f64,
    pub max_history_tail_jump: f64,
}

#[derive(Clone, Debug)]
pub struct KpiPhysicalConfig {
    pub enabled: bool,
    pub metrics: Vec<KpiMetricRule>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KpiFailure {
    pub metric: String,
    pub step: usize,
    pub reason: &'static str,
}

#[derive(Clone, Debug)]
pub struct WorkCount {
    pub model_calls: usize,
    pub model_rows: usize,
    pub candidate_events: usize,
    pub baseline_rows: Option<usize>,
    pub evolution_evaluations: Option<usize>,
    pub generations: Option<usize>,
    pub recheck_rows: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct ScoreOutput {
    pub history: f64,
    pub coefficients: Vec<f64>,
    pub prediction: Vec<Vec<f64>>,
    pub f: Vec<Vec<[f64; 2]>>,
    pub g: Vec<Vec<f64>>,
    pub h: Vec<Vec<f64>>,
    pub cv: Vec<Vec<f64>>,
    pub work: WorkCount,
}

#[derive(Clone, Debug)]
pub struct RuleCosts {
    pub tracking: f64,
    pub quality: f64,
    pub movement: f64,
    pub reachability: f64,
    pub projection: f64,
    pub kpi: f64,
    pub profile_rate: f64,
    pub profile_curvature: f64,
}

#[derive(Clone, Debug)]
pub struct RuleDecisionOutput {
    pub candidate: Vec<f64>,
    pub scored_curve: Vec<Vec<f64>>,
    pub projected_curve: Vec<Vec<f64>>,
    pub selected_index: usize,
    pub baseline_prediction: Vec<f64>,
    pub score: f64,
    pub upstream_masks: [bool; 3],
    pub kpi_failures: Vec<KpiFailure>,
    pub costs: RuleCosts,
    pub feasible: bool,
    pub acceptable: bool,
    pub deployable: bool,
    pub hold_reason: Option<String>,
    pub suggestion: Option<Vec<f64>>,
    pub score_output: ScoreOutput,
    pub motion: MotionReport,
    pub status: DecisionStatus,
    pub reasons: Vec<String>,
    pub primary_reason: Option<String>,
}

#[derive(Clone, Debug)]
pub struct SteppedExtra {
    pub dispatched_curve: Vec<Vec<f64>>,
    pub dispatch_prediction: Vec<Vec<f64>>,
    pub dispatch_rate_cost: f64,
    pub dispatch_curvature_cost: f64,
}

#[derive(Clone, Debug)]
pub struct CurveDecisionOutput {
    pub decoded: DecodedCurve,
    pub projected: ProjectedCurve,
    pub plan: DispatchPlan,
    pub scored_curve: Vec<Vec<f64>>,
    pub score_output: ScoreOutput,
    pub motion: MotionReport,
    pub stepped_extra: Option<SteppedExtra>,
    pub status: DecisionStatus,
    pub reasons: Vec<String>,
    pub primary_reason: Option<String>,
}

#[derive(Clone, Debug)]
pub struct ResponseSpec {
    pub history_samples: Vec<f64>,
    pub fit_range: [usize; 2],
    pub history_index: usize,
    pub design: Vec<Vec<f64>>,
    pub labels: Vec<f64>,
    pub alpha: f64,
    pub fit_intercept: bool,
    pub solver: String,
    pub limit: f64,
    pub aim: f64,
    pub tolerance: f64,
}

pub fn resolve_decision_status(reasons: &[String], hold: bool) -> DecisionStatus {
    if !reasons.is_empty() {
        DecisionStatus::NoDeployableCandidate
    } else if hold {
        DecisionStatus::AcceptedNoop
    } else {
        DecisionStatus::AcceptedAction
    }
}

pub fn validate_kpi_physical(
    prediction: &[Vec<f64>],
    baseline: &[f64],
    config: &KpiPhysicalConfig,
) -> Result<(Vec<KpiFailure>, f64), Error> {
    if !config.enabled {
        return Ok((Vec::new(), 0.0));
    }
    let horizon = prediction.len();
    let n_vars = baseline.len();
    if horizon == 0 || n_vars == 0 || config.metrics.len() != n_vars {
        return Err(Error::new(
            "invalid_kpi",
            "kpi_physical_validity",
            ID_RULE_SMOOTHING,
            "KPI 物理校验维度为空或与预测通道数不一致",
        ));
    }
    let mut failures = Vec::new();
    for t in 0..horizon {
        if prediction[t].len() != n_vars {
            return Err(Error::new(
                "invalid_kpi",
                "prediction",
                ID_RULE_SMOOTHING,
                "预测序列各步通道数不一致",
            ));
        }
        for v in 0..n_vars {
            let rule = &config.metrics[v];
            let val = prediction[t][v];
            if !val.is_finite() {
                failures.push(KpiFailure {
                    metric: rule.name.clone(),
                    step: t,
                    reason: "non_finite",
                });
                continue;
            }
            if val < rule.valid_min {
                failures.push(KpiFailure {
                    metric: rule.name.clone(),
                    step: t,
                    reason: "below_valid_min",
                });
            }
            if val > rule.valid_max {
                failures.push(KpiFailure {
                    metric: rule.name.clone(),
                    step: t,
                    reason: "above_valid_max",
                });
            }
            if t == 0 {
                if (val - baseline[v]).abs() > rule.max_history_tail_jump {
                    failures.push(KpiFailure {
                        metric: rule.name.clone(),
                        step: t,
                        reason: "history_tail_jump_exceeded",
                    });
                }
            } else if (val - prediction[t - 1][v]).abs() > rule.max_step_jump {
                failures.push(KpiFailure {
                    metric: rule.name.clone(),
                    step: t,
                    reason: "step_jump_exceeded",
                });
            }
        }
    }
    let cost = failures.len() as f64 / (horizon * n_vars) as f64;
    Ok((failures, cost))
}

#[cfg(feature = "ridge")]
pub mod calibrated {
    use its_core::{Error, RunContext};
    use its_models::ridge::{RidgeModel, RidgePlan, Solver, Standardize, Structure};

    use super::{
        CurveDecisionOutput, KpiPhysicalConfig, ResponseSpec, RuleCosts, RuleDecisionOutput,
        RuleProfile, ScoreOutput, SteppedExtra, WorkCount, resolve_decision_status,
        validate_kpi_physical,
    };
    use crate::dispatch::{
        EnvelopeConfig, build_dispatch_plan, build_stepped_curve, evaluate_motion,
        predicted_mv_rate_cost, profile_smoothness_costs, project_curve,
    };
    use crate::parameterization::{BasisKind, ParameterizationConfig, decode_curve};

    const ORIGIN: &str = "its-decision::calibrated";

    fn err(field: &str, reason: &str) -> Error {
        Error::new("invalid_response", field, ORIGIN, reason)
    }

    /// 复用 #16 已验证的 `its_models::ridge` 完成独立标定响应 `y = coef[0]*h + coef[1]*x`。
    pub struct CalibratedResponse {
        history: f64,
        coefficients: Vec<f64>,
        model: RidgeModel,
        limit: f64,
        aim: f64,
        tolerance: f64,
    }

    impl CalibratedResponse {
        pub fn fit(spec: &ResponseSpec, ctx: &RunContext) -> Result<Self, Error> {
            if spec.solver != "svd" {
                return Err(err("solver", "仅支持 svd 求解器"));
            }
            if spec.history_index >= spec.history_samples.len() {
                return Err(err("history_index", "历史索引越界"));
            }
            if spec.design.is_empty() || spec.design.len() != spec.labels.len() {
                return Err(err("design", "标定设计矩阵为空或与标签行数不一致"));
            }
            let n_feat = spec.design[0].len();
            if n_feat != 2 || spec.design.iter().any(|row| row.len() != n_feat) {
                return Err(err("design", "标定响应特征列数须为 2"));
            }
            let hist_rows: Vec<Vec<f64>> = spec.history_samples.iter().map(|&v| vec![v]).collect();
            let std = Standardize::fit(&hist_rows, spec.fit_range, ctx)?;
            let history = (spec.history_samples[spec.history_index] - std.mean[0]) / std.scale[0];

            let columns = vec!["history".to_owned(), "candidate:action".to_owned()];
            let structure = Structure {
                seq_len: 1,
                pred_len: 1,
                target_columns: vec!["history".to_owned()],
                alpha: spec.alpha,
                fit_intercept: spec.fit_intercept,
                solver: Solver::Svd,
            };
            let identity = Standardize {
                fit_range: [0, spec.design.len()],
                mean: vec![0.0; n_feat],
                scale: vec![1.0; n_feat],
            };
            let plan = RidgePlan::new(columns, structure, identity.into_fitted(ctx)?, ctx)?;
            let design_flat: Vec<f64> = spec.design.iter().flatten().copied().collect();
            let model = plan.fit(&design_flat, &spec.labels, ctx)?;
            let coefficients = model
                .coefficients()
                .first()
                .cloned()
                .ok_or_else(|| err("coefficients", "Ridge 未返回系数向量"))?;

            Ok(Self {
                history,
                coefficients,
                model,
                limit: spec.limit,
                aim: spec.aim,
                tolerance: spec.tolerance,
            })
        }

        pub fn history(&self) -> f64 {
            self.history
        }

        pub fn coefficients(&self) -> &[f64] {
            &self.coefficients
        }

        pub fn score(
            &self,
            curve: &[Vec<f64>],
            current: &[f64],
            ctx: &RunContext,
        ) -> Result<ScoreOutput, Error> {
            let horizon = curve.len();
            let n_vars = current.len();
            if horizon == 0 || n_vars == 0 {
                return Err(err("curve", "评价曲线或当前点不能为空"));
            }
            let mut query = Vec::with_capacity(horizon * n_vars * 2);
            for row in curve {
                if row.len() != n_vars {
                    return Err(err("curve", "评价曲线各步通道数不一致"));
                }
                for &x in row {
                    query.push(self.history);
                    query.push(x);
                }
            }
            let preds = self.model.predict_standardized(&query, ctx)?;
            let mut prediction = Vec::with_capacity(horizon);
            let mut f = Vec::with_capacity(horizon);
            let mut g = Vec::with_capacity(horizon);
            let mut h = Vec::with_capacity(horizon);
            let mut cv = Vec::with_capacity(horizon);
            for t in 0..horizon {
                let mut pr = Vec::with_capacity(n_vars);
                let mut fr = Vec::with_capacity(n_vars);
                let mut gr = Vec::with_capacity(n_vars);
                let mut hr = Vec::with_capacity(n_vars);
                let mut cvr = Vec::with_capacity(n_vars);
                for v in 0..n_vars {
                    let y = preds[t * n_vars + v];
                    let dx = curve[t][v] - current[v];
                    let gv = y - self.limit;
                    let hv = y - self.aim;
                    let cvv = gv.max(0.0) + (hv.abs() - self.tolerance).max(0.0);
                    pr.push(y);
                    fr.push([y, dx * dx]);
                    gr.push(gv);
                    hr.push(hv);
                    cvr.push(cvv);
                }
                prediction.push(pr);
                f.push(fr);
                g.push(gr);
                h.push(hr);
                cv.push(cvr);
            }
            Ok(ScoreOutput {
                history: self.history,
                coefficients: self.coefficients.clone(),
                prediction,
                f,
                g,
                h,
                cv,
                work: WorkCount {
                    model_calls: 1,
                    model_rows: horizon * n_vars,
                    candidate_events: 1,
                    baseline_rows: None,
                    evolution_evaluations: None,
                    generations: None,
                    recheck_rows: None,
                },
            })
        }
    }

    #[derive(Clone, Debug)]
    pub enum ApplicationMode {
        MoveBlocking,
        Stepped { steps: usize, target: String },
    }

    fn unique_violation_reasons(reasons: &mut Vec<String>, motion: &crate::dispatch::MotionReport) {
        for v in &motion.violations {
            let reason = format!("{}_exceeded", v.kind.as_str());
            if !reasons.contains(&reason) {
                reasons.push(reason);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_curve_candidate(
        kind: BasisKind,
        cfg: &ParameterizationConfig,
        application: &ApplicationMode,
        theta: &[f64],
        current: &[f64],
        lower: &[f64],
        upper: &[f64],
        envelope: &EnvelopeConfig,
        history: &[Vec<f64>],
        response: &CalibratedResponse,
        ctx: &RunContext,
    ) -> Result<CurveDecisionOutput, Error> {
        let decoded = decode_curve(kind, cfg, theta, current, lower, upper)?;
        let projected = project_curve(
            &decoded.curve,
            lower,
            upper,
            Some(history),
            current,
            envelope,
        )?;
        let plan = build_dispatch_plan(&projected.curve, current, cfg)?;
        let limits = &cfg.dispatch_max_block_jump_per_var;
        let mut scored_curve = plan.dense_curve.clone();
        let mut score_output = response.score(&scored_curve, current, ctx)?;

        let stepped_extra = match application {
            ApplicationMode::MoveBlocking => None,
            ApplicationMode::Stepped { steps, target } => {
                let disp_motion = evaluate_motion(&scored_curve, current, lower, upper, limits)?;
                let extra = SteppedExtra {
                    dispatched_curve: scored_curve.clone(),
                    dispatch_prediction: score_output.prediction.clone(),
                    dispatch_rate_cost: disp_motion.rate_cost,
                    dispatch_curvature_cost: disp_motion.curvature_cost,
                };
                scored_curve = build_stepped_curve(&scored_curve, current, *steps, target)?;
                let first_calls = score_output.work.model_calls;
                let first_rows = score_output.work.model_rows;
                score_output = response.score(&scored_curve, current, ctx)?;
                score_output.work.model_calls += first_calls;
                score_output.work.model_rows += first_rows;
                score_output.work.recheck_rows = Some(scored_curve.len() * current.len());
                Some(extra)
            }
        };

        let motion = evaluate_motion(&scored_curve, current, lower, upper, limits)?;
        let mut reasons = Vec::new();
        if !decoded.geometry_feasible {
            reasons.push("geometry_infeasible".to_owned());
        }
        unique_violation_reasons(&mut reasons, &motion);
        let status = resolve_decision_status(&reasons, false);
        let primary_reason = reasons.first().cloned();

        Ok(CurveDecisionOutput {
            decoded,
            projected,
            plan,
            scored_curve,
            score_output,
            motion,
            stepped_extra,
            status,
            reasons,
            primary_reason,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_rule_profile(
        profile: RuleProfile,
        horizon: usize,
        current: &[f64],
        lower: &[f64],
        upper: &[f64],
        rate_limits: &[f64],
        envelope: &EnvelopeConfig,
        kpi: &KpiPhysicalConfig,
        response: &CalibratedResponse,
        ctx: &RunContext,
    ) -> Result<RuleDecisionOutput, Error> {
        let n_vars = current.len();
        if horizon == 0 || n_vars == 0 || lower.len() != n_vars || upper.len() != n_vars {
            return Err(err("bounds", "规则评价维度为空或上下界不一致"));
        }
        let candidate: Vec<f64> = match profile {
            RuleProfile::KeepLast => current.to_vec(),
            RuleProfile::RuleSmoothing => (0..n_vars)
                .map(|v| current[v] + 0.25 * (0.5 * (lower[v] + upper[v]) - current[v]))
                .collect(),
        };
        // 先以 f32 展开评分曲线，再以 f64 实际复核；原建议 candidate 保持 f64。
        let cand_f32: Vec<f64> = candidate.iter().map(|&x| (x as f32) as f64).collect();
        let scored_curve = vec![cand_f32; horizon];
        let diag_input = vec![candidate.clone(); horizon];
        let diag_env = EnvelopeConfig {
            projection_mode: "diagnostic_only".to_owned(),
            ..envelope.clone()
        };
        let diag_proj = project_curve(&diag_input, lower, upper, None, current, &diag_env)?;

        let baseline = response.score(&[current.to_vec()], current, ctx)?;
        let baseline_prediction = baseline.prediction[0].clone();
        let mut score_output = response.score(&scored_curve, current, ctx)?;
        score_output.work.baseline_rows = Some(baseline.work.model_rows);
        score_output.work.model_rows += baseline.work.model_rows;
        score_output.work.model_calls += baseline.work.model_calls;
        score_output.work.evolution_evaluations = Some(0);
        score_output.work.generations = Some(0);

        let denom = (horizon * n_vars) as f64;
        let tracking = score_output.prediction.iter().flatten().sum::<f64>() / denom;
        let quality = score_output.cv.iter().flatten().sum::<f64>() / denom;
        let movement = scored_curve
            .iter()
            .map(|row| {
                row.iter()
                    .zip(current)
                    .map(|(&x, &c)| (x - c) * (x - c))
                    .sum::<f64>()
            })
            .sum::<f64>()
            / denom;
        let reachability =
            predicted_mv_rate_cost(&score_output.prediction, &baseline_prediction, rate_limits)?;
        let (profile_rate, profile_curvature) =
            profile_smoothness_costs(&candidate, current, horizon)?;
        let (kpi_failures, kpi_cost) =
            validate_kpi_physical(&score_output.prediction, &baseline_prediction, kpi)?;
        let score = tracking + quality + reachability;

        let upstream_masks = [true, kpi_failures.is_empty(), kpi_failures.is_empty()];
        let motion = evaluate_motion(&scored_curve, current, lower, upper, rate_limits)?;
        let mut reasons = Vec::new();
        unique_violation_reasons(&mut reasons, &motion);
        if !kpi_failures.is_empty() {
            reasons.push("kpi_physical_invalid".to_owned());
        }
        let no_violations = motion.violations.is_empty();
        let feasible = upstream_masks[0] && no_violations;
        let acceptable = upstream_masks[1] && no_violations;
        let deployable = upstream_masks[2] && no_violations;
        let hold = deployable && candidate == current;
        let hold_reason = hold.then(|| profile.label().to_owned());
        let suggestion = deployable.then(|| scored_curve[0].clone());
        let status = resolve_decision_status(&reasons, hold);
        let primary_reason = reasons.first().cloned();

        Ok(RuleDecisionOutput {
            candidate,
            scored_curve,
            projected_curve: diag_proj.curve,
            selected_index: 0,
            baseline_prediction,
            score,
            upstream_masks,
            kpi_failures,
            costs: RuleCosts {
                tracking,
                quality,
                movement,
                reachability,
                projection: diag_proj.projection_penalty,
                kpi: kpi_cost,
                profile_rate,
                profile_curvature,
            },
            feasible,
            acceptable,
            deployable,
            hold_reason,
            suggestion,
            score_output,
            motion,
            status,
            reasons,
            primary_reason,
        })
    }
}
