//! `PG-MOEA/D-IEpsilon` 搜索引擎核心（支持确定性事件重放与纯 Rust `ChaCha8Rng` 自由搜索）。

use std::collections::HashSet;

use its_core::{Error, RunContext};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use super::ID_PG_MOEAD_IEPSILON;
use super::directions::{
    REFERENCE_DIRECTION_UNIFORM_TRUNCATED, build_neighbor_index, resolve_reference_directions,
};
use crate::parameterization::{
    BasisKind, ParameterizationConfig, SearchDecodedCurve,
    build_parameter_bounds_with_history_band, crossover_with_alpha, decode_curve_for_search,
    encode_constant_template, encode_curve_template, encode_safe_template,
    encode_tracking_template_from_history, perturb_with_noise, repair_theta_for_search,
    shift_theta_by_window_step,
};

fn eng_err(field: &str, reason: impl Into<String>) -> Error {
    Error::new("invalid_config", field, ID_PG_MOEAD_IEPSILON, reason)
}

#[derive(Debug, Clone)]
pub struct PGMOEADIEpsilonConfig {
    pub population_size: usize,
    pub generation_count: usize,
    pub n_neighbors: usize,
    pub prob_neighbor_mating: f64,
    pub pbi_theta: f64,
    pub mutation_scale: f64,
    pub bootstrap_fill_mode: String,
    pub rescue_trials: usize,
    pub bootstrap_counts_toward_generation_budget: bool,
    pub record_population_snapshots: bool,
    pub enable_rescue_search: bool,
    pub use_dynamic_iepsilon: bool,
    pub epsilon_schedule: String,
    pub preference_weights: Vec<f64>,
    pub objective_count: usize,
    pub preference_corners: Vec<Vec<f64>>,
    pub reference_direction_method: String,
    pub preference_global_direction_count: usize,
    pub preference_local_direction_count: usize,
    pub preference_local_concentration: f64,
    pub preference_local_seed: u64,
    pub pbi_tie_tolerance: f64,
    pub stability_tie_break: bool,
}

impl Default for PGMOEADIEpsilonConfig {
    fn default() -> Self {
        Self {
            population_size: 16,
            generation_count: 20,
            n_neighbors: 6,
            prob_neighbor_mating: 0.7,
            pbi_theta: 5.0,
            mutation_scale: 0.08,
            bootstrap_fill_mode: "single_seed".to_owned(),
            rescue_trials: 8,
            bootstrap_counts_toward_generation_budget: false,
            record_population_snapshots: false,
            enable_rescue_search: true,
            use_dynamic_iepsilon: true,
            epsilon_schedule: "dynamic".to_owned(),
            preference_weights: vec![0.4, 0.4, 0.2],
            objective_count: 3,
            preference_corners: vec![
                vec![0.8, 0.1, 0.1],
                vec![0.1, 0.8, 0.1],
                vec![0.1, 0.1, 0.8],
            ],
            reference_direction_method: REFERENCE_DIRECTION_UNIFORM_TRUNCATED.to_owned(),
            preference_global_direction_count: 0,
            preference_local_direction_count: 0,
            preference_local_concentration: 80.0,
            preference_local_seed: 42,
            pbi_tie_tolerance: 0.0,
            stability_tie_break: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CurveEvaluation {
    pub objectives: Vec<f64>,
    pub cv: f64,
    pub feasible: bool,
    pub acceptable: bool,
    pub deployable: bool,
    pub stability_soft_cost: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct SearchArchiveEntry {
    pub theta: Vec<f64>,
    pub decoded: SearchDecodedCurve,
    pub evaluation: CurveEvaluation,
    pub scalar_score: f64,
}

#[derive(Debug, Clone)]
pub struct RollingMemoryEntry {
    pub theta: Vec<f64>,
    pub anchor_point: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetAccounting {
    pub bootstrap: usize,
    pub offspring: usize,
    pub total_events: usize,
    pub unique: usize,
    pub duplicates: usize,
    pub cache_hits: usize,
    pub model_rows: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchOutcomeStatus {
    Completed,
    NoAcceptableFallback,
    Cancelled,
    TimedOut,
}

#[derive(Debug, Clone)]
pub struct PGMOEADSearchResult {
    pub outcome: SearchOutcomeStatus,
    pub selected: Option<SearchArchiveEntry>,
    pub selected_index: Option<usize>,
    pub archive: Vec<SearchArchiveEntry>,
    pub acceptable_archive: Vec<SearchArchiveEntry>,
    pub epsilon_trace: Vec<f64>,
    pub reference_directions: Vec<Vec<f64>>,
    pub bootstrap_template_types: Vec<String>,
    pub shifted_memory_count: usize,
    pub ideal_point: Vec<f64>,
    pub raw_preference_weights: Vec<f64>,
    pub normalized_preference_weights: Vec<f64>,
    pub generation_entries: Vec<Vec<SearchArchiveEntry>>,
    pub evaluation_entries: Vec<Vec<SearchArchiveEntry>>,
    pub reference_direction_sources: Vec<String>,
    pub stability_tie_break_count: usize,
    pub neighborhood_mating_count: usize,
    pub global_mating_count: usize,
    pub neighbor_index: Vec<Vec<usize>>,
    pub budget_accounting: BudgetAccounting,
}

pub struct ReplayScript {
    pub reference_directions: Vec<Vec<f64>>,
    pub bootstrap_thetas: Vec<Vec<f64>>,
    pub bootstrap_template_types: Vec<String>,
    /// `[gen, subproblem_idx, use_neighborhood (0/1), chosen_rep_idx]`
    pub evolution_events: Vec<[usize; 4]>,
    pub children_thetas: Vec<Vec<Vec<f64>>>,
    pub rescue_trial_thetas: Vec<Vec<f64>>,
}

pub fn normalize_preference_weights(
    weights: &[f64],
    objective_count: usize,
) -> Result<Vec<f64>, Error> {
    if weights.len() != objective_count {
        return Err(eng_err(
            "preference_weights",
            format!(
                "preference_weights dimension mismatch: weights={}, objectives={objective_count}",
                weights.len()
            ),
        ));
    }
    if weights.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(eng_err(
            "preference_weights",
            "preference_weights must be finite and non-negative",
        ));
    }
    let total: f64 = weights.iter().sum();
    if total <= 1e-12 {
        return Err(eng_err(
            "preference_weights",
            "preference_weights must contain at least one positive value",
        ));
    }
    Ok(weights.iter().map(|&v| v / total).collect())
}

fn round_key_n(theta: &[f64], scale: f64) -> Vec<i64> {
    theta.iter().map(|&v| (v * scale).round() as i64).collect()
}

pub fn unique_theta_count(archive: &[SearchArchiveEntry]) -> usize {
    let mut seen = HashSet::new();
    for entry in archive {
        seen.insert(round_key_n(&entry.theta, 1e12));
    }
    seen.len()
}

fn quantile_linear(values: &[f64], q: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = q * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

pub fn initial_epsilon(entries: &[SearchArchiveEntry]) -> f64 {
    if entries.is_empty() || entries.iter().all(|e| e.evaluation.cv <= 1e-12) {
        return 0.0;
    }
    let cvs: Vec<f64> = entries.iter().map(|e| e.evaluation.cv).collect();
    quantile_linear(&cvs, 0.8)
}

pub fn pbi_score(objectives: &[f64], weight: &[f64], ideal: &[f64], pbi_theta: f64) -> f64 {
    let shifted: Vec<f64> = objectives.iter().zip(ideal).map(|(f, z)| f - z).collect();
    let w_norm = weight.iter().map(|w| w * w).sum::<f64>().sqrt();
    if w_norm <= 1e-12 {
        return shifted.iter().map(|s| s * s).sum::<f64>().sqrt();
    }
    let w_unit: Vec<f64> = weight.iter().map(|w| w / w_norm).collect();
    let d1: f64 = shifted.iter().zip(&w_unit).map(|(s, w)| s * w).sum();
    let d2: f64 = shifted
        .iter()
        .zip(&w_unit)
        .map(|(s, w)| {
            let diff = s - d1 * w;
            diff * diff
        })
        .sum::<f64>()
        .sqrt();
    d1 + pbi_theta * d2
}

fn stability_cost(entry: &SearchArchiveEntry) -> f64 {
    match entry.evaluation.stability_soft_cost {
        Some(v) if v.is_finite() && v >= 0.0 => v,
        _ => f64::INFINITY,
    }
}

fn standard_normal(rng: &mut ChaCha8Rng) -> f64 {
    let u1: f64 = rng.random::<f64>().max(1e-12);
    let u2: f64 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// 精确 3D 支配切片积分超体积计算（所有目标均最小化，匹配 `pg_moead.py:_hypervolume_3d`）。
pub fn hypervolume_3d(points: &[[f64; 3]], ref_point: [f64; 3]) -> f64 {
    let pts: Vec<[f64; 3]> = points
        .iter()
        .copied()
        .filter(|p| p[0] < ref_point[0] && p[1] < ref_point[1] && p[2] < ref_point[2])
        .collect();
    if pts.is_empty() {
        return 0.0;
    }
    let mut zs: Vec<f64> = pts.iter().map(|p| p[2]).collect();
    zs.push(ref_point[2]);
    zs.sort_by(|a, b| a.total_cmp(b));
    zs.dedup();
    let mut total = 0.0;
    for pair in zs.windows(2) {
        let z0 = pair[0];
        let z1 = pair[1];
        let mut active: Vec<(f64, f64)> = pts
            .iter()
            .filter(|p| p[2] <= z0)
            .map(|p| (p[0], p[1]))
            .collect();
        if active.is_empty() {
            continue;
        }
        active.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
        let mut frontier = Vec::new();
        let mut best_y = ref_point[1];
        for (x, y) in active {
            if y < best_y {
                frontier.push((x, y));
                best_y = y;
            }
        }
        let mut area = 0.0;
        for (idx, &(x, y)) in frontier.iter().enumerate() {
            let x_next = if idx + 1 < frontier.len() {
                frontier[idx + 1].0
            } else {
                ref_point[0]
            };
            area += (x_next - x) * (ref_point[1] - y);
        }
        total += area * (z1 - z0);
    }
    total
}

#[derive(Debug, Clone)]
pub struct PGMOEADIEpsilonSearchEngine {
    pub parameterizer: ParameterizationConfig,
    pub config: PGMOEADIEpsilonConfig,
    pub raw_preference_weights: Vec<f64>,
    pub normalized_preference_weights: Vec<f64>,
}

impl PGMOEADIEpsilonSearchEngine {
    pub fn new(
        parameterizer: ParameterizationConfig,
        mut config: PGMOEADIEpsilonConfig,
    ) -> Result<Self, Error> {
        if !config.prob_neighbor_mating.is_finite()
            || !(0.0..=1.0).contains(&config.prob_neighbor_mating)
        {
            return Err(eng_err(
                "prob_neighbor_mating",
                "prob_neighbor_mating must be a finite probability in [0, 1]",
            ));
        }
        if config.objective_count == 0 {
            return Err(eng_err(
                "objective_count",
                "objective_count must be positive",
            ));
        }
        if config.reference_direction_method != "uniform_truncated"
            && config.reference_direction_method != "energy"
        {
            return Err(eng_err(
                "reference_direction_method",
                "unknown reference_direction_method",
            ));
        }
        if !matches!(
            config.epsilon_schedule.as_str(),
            "dynamic" | "fixed" | "zero"
        ) {
            return Err(eng_err("epsilon_schedule", "unknown epsilon_schedule"));
        }
        let raw_weights = config.preference_weights.clone();
        let norm_weights = normalize_preference_weights(&raw_weights, config.objective_count)?;
        config.preference_weights = norm_weights.clone();
        Ok(Self {
            parameterizer,
            config,
            raw_preference_weights: raw_weights,
            normalized_preference_weights: norm_weights,
        })
    }

    pub fn resolve_mutation_scale(&self, current: &[f64], lower: &[f64], upper: &[f64]) -> f64 {
        let mut sum = 0.0;
        for i in 0..current.len() {
            let span = (upper[i] - lower[i]).max(1e-8);
            let room = (current[i] - lower[i]).max(upper[i] - current[i]);
            sum += room / span;
        }
        let room_ratio = sum / current.len() as f64;
        let avg_block = self.parameterizer.dispatch_steps.max(1) as f64
            / self.parameterizer.action_block_count.max(1) as f64;
        let scale =
            self.config.mutation_scale * (1.0 + (avg_block / 4.0).min(2.0)) * (0.5 + room_ratio);
        scale.clamp(self.config.mutation_scale, 0.25)
    }

    pub fn epsilon_at(
        &self,
        generation: usize,
        evolution_generation_count: usize,
        eps0: f64,
    ) -> f64 {
        match self.config.epsilon_schedule.as_str() {
            "zero" => 0.0,
            "fixed" => eps0.max(0.0),
            _ if !self.config.use_dynamic_iepsilon => eps0.max(0.0),
            _ => {
                if evolution_generation_count <= 1 || eps0 <= 0.0 {
                    0.0
                } else {
                    let progress = generation as f64 / (evolution_generation_count - 1) as f64;
                    (eps0 * (1.0 - progress)).max(0.0)
                }
            }
        }
    }

    pub fn preference_weighted_score(&self, entry: &SearchArchiveEntry) -> f64 {
        entry
            .evaluation
            .objectives
            .iter()
            .zip(&self.normalized_preference_weights)
            .map(|(f, w)| f * w)
            .sum()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_bootstrap_thetas(
        &self,
        current: &[f64],
        anchor: &[f64],
        lower: &[f64],
        upper: &[f64],
        lower_vec: &[f64],
        upper_vec: &[f64],
        nominal_curve: Option<&[Vec<f64>]>,
        reference_history_curve: Option<&[Vec<f64>]>,
        rolling_memory: &[RollingMemoryEntry],
        memory_shift_steps: usize,
        frozen_noise: Option<&[Vec<f64>]>,
        frozen_uniform: Option<&[Vec<f64>]>,
        mut rng: Option<&mut ChaCha8Rng>,
    ) -> Result<(Vec<Vec<f64>>, Vec<String>, usize), Error> {
        let mut seed_thetas = Vec::new();
        let mut template_types = Vec::new();
        if let Some(nom) = nominal_curve
            && !nom.is_empty()
        {
            seed_thetas.push(encode_curve_template(
                &self.parameterizer,
                anchor,
                nom,
                lower,
                upper,
                None,
            )?);
        } else {
            seed_thetas.push(encode_constant_template(&self.parameterizer, anchor));
        }
        template_types.push("nominal".to_owned());
        seed_thetas.push(encode_safe_template(
            &self.parameterizer,
            anchor,
            lower,
            upper,
        ));
        template_types.push("safe".to_owned());
        let fallback_hist = vec![current.to_vec()];
        let hist = reference_history_curve.unwrap_or(&fallback_hist);
        seed_thetas.push(encode_tracking_template_from_history(
            &self.parameterizer,
            anchor,
            hist,
            lower,
            upper,
            nominal_curve,
        )?);
        template_types.push("tracking".to_owned());

        let mut thetas = Vec::new();
        let mut seen = HashSet::new();
        for t in seed_thetas {
            let rep = repair_theta_for_search(&self.parameterizer, &t, lower_vec, upper_vec)?;
            if seen.insert(round_key_n(&rep, 1e8)) {
                thetas.push(rep);
            }
        }
        let mut shifted_memory_count = 0usize;
        for item in rolling_memory {
            let shifted = shift_theta_by_window_step(
                &self.parameterizer,
                &item.theta,
                &item.anchor_point,
                anchor,
                lower,
                upper,
                memory_shift_steps,
            )?;
            shifted_memory_count += 1;
            let rep = repair_theta_for_search(&self.parameterizer, &shifted, lower_vec, upper_vec)?;
            if seen.insert(round_key_n(&rep, 1e8)) {
                thetas.push(rep);
            }
        }

        let mutation_scale = self.resolve_mutation_scale(current, lower, upper);
        let seed_count = thetas.len();
        let cycle_seeds = self.config.bootstrap_fill_mode == "cycle_seeds";
        let theta_box = self.config.bootstrap_fill_mode == "theta_box";
        let mut draw_idx = 0usize;
        while thetas.len() < self.config.population_size {
            if theta_box {
                let raw: Vec<f64> = if let Some(draws) = frozen_uniform {
                    draws
                        .get(draw_idx)
                        .ok_or_else(|| eng_err("theta_box_draws", "冻结均匀抽样不足"))?
                        .clone()
                } else {
                    let r = rng
                        .as_deref_mut()
                        .ok_or_else(|| eng_err("rng", "缺少 RNG"))?;
                    (0..lower_vec.len())
                        .map(|i| lower_vec[i] + r.random::<f64>() * (upper_vec[i] - lower_vec[i]))
                        .collect()
                };
                draw_idx += 1;
                thetas.push(repair_theta_for_search(
                    &self.parameterizer,
                    &raw,
                    lower_vec,
                    upper_vec,
                )?);
                continue;
            }
            let base_idx = if cycle_seeds {
                (thetas.len() - seed_count) % seed_count
            } else {
                0
            };
            let base = thetas[base_idx].clone();
            let noise: Vec<f64> = if let Some(draws) = frozen_noise {
                draws
                    .get(draw_idx)
                    .ok_or_else(|| eng_err("noise", "冻结高斯扰动抽样不足"))?
                    .clone()
            } else {
                let r = rng
                    .as_deref_mut()
                    .ok_or_else(|| eng_err("rng", "缺少 RNG"))?;
                (0..base.len())
                    .map(|_| standard_normal(r) * mutation_scale)
                    .collect()
            };
            draw_idx += 1;
            thetas.push(perturb_with_noise(
                &self.parameterizer,
                &base,
                lower_vec,
                upper_vec,
                &noise,
            )?);
        }
        thetas.truncate(self.config.population_size);
        Ok((thetas, template_types, shifted_memory_count))
    }

    fn eval_entry<F>(
        &self,
        theta: &[f64],
        current: &[f64],
        anchor: &[f64],
        lower: &[f64],
        upper: &[f64],
        lower_vec: &[f64],
        upper_vec: &[f64],
        evaluator: &mut F,
    ) -> Result<SearchArchiveEntry, Error>
    where
        F: FnMut(&[f64], &SearchDecodedCurve) -> CurveEvaluation,
    {
        let rep = repair_theta_for_search(&self.parameterizer, theta, lower_vec, upper_vec)?;
        let decoded = decode_curve_for_search(&self.parameterizer, &rep, anchor, lower, upper)?;
        let eval = evaluator(current, &decoded);
        if eval.objectives.len() != self.config.objective_count {
            return Err(eng_err("objectives", "目标维度与 objective_count 不符"));
        }
        if eval.objectives.iter().any(|v| !v.is_finite()) || !eval.cv.is_finite() {
            return Err(eng_err("evaluation", "目标或约束违背值包含非有限数"));
        }
        let scalar_score = eval.objectives.iter().sum::<f64>() / eval.objectives.len() as f64;
        Ok(SearchArchiveEntry {
            theta: rep,
            decoded,
            evaluation: eval,
            scalar_score,
        })
    }

    fn prefer(
        &self,
        candidate: &SearchArchiveEntry,
        incumbent: &SearchArchiveEntry,
        weight: &[f64],
        eps_g: f64,
        ideal: &[f64],
        tiebreak_count: &mut usize,
    ) -> bool {
        let cand_cv = candidate.evaluation.cv;
        let inc_cv = incumbent.evaluation.cv;
        let cand_ok = cand_cv <= eps_g;
        let inc_ok = inc_cv <= eps_g;
        if cand_ok && !inc_ok {
            return true;
        }
        if !cand_ok && inc_ok {
            return false;
        }
        if cand_ok && inc_ok {
            let cand_pbi = pbi_score(
                &candidate.evaluation.objectives,
                weight,
                ideal,
                self.config.pbi_theta,
            );
            let inc_pbi = pbi_score(
                &incumbent.evaluation.objectives,
                weight,
                ideal,
                self.config.pbi_theta,
            );
            let tol = self.config.pbi_tie_tolerance.max(0.0);
            if cand_pbi < inc_pbi - tol {
                return true;
            }
            if cand_pbi > inc_pbi + tol {
                return false;
            }
            if self.config.stability_tie_break {
                *tiebreak_count += 1;
                return stability_cost(candidate) < stability_cost(incumbent);
            }
            return cand_pbi < inc_pbi;
        }
        cand_cv < inc_cv
    }

    fn check_status(ctx: &RunContext) -> Result<Option<SearchOutcomeStatus>, Error> {
        match ctx.check() {
            Ok(()) => Ok(None),
            Err(e) if e.code == "cancelled" => Ok(Some(SearchOutcomeStatus::Cancelled)),
            Err(e) if e.code == "deadline_exceeded" => Ok(Some(SearchOutcomeStatus::TimedOut)),
            Err(e) => Err(e),
        }
    }

    fn interrupted_result(
        &self,
        outcome: SearchOutcomeStatus,
        archive: Vec<SearchArchiveEntry>,
        ref_dirs: Vec<Vec<f64>>,
        ref_sources: Vec<String>,
        neighbor_index: Vec<Vec<usize>>,
        bootstrap_template_types: Vec<String>,
        shifted_memory_count: usize,
        ideal_point: Vec<f64>,
        epsilon_trace: Vec<f64>,
        generation_entries: Vec<Vec<SearchArchiveEntry>>,
        evaluation_entries: Vec<Vec<SearchArchiveEntry>>,
        stability_tie_break_count: usize,
        neighborhood_mating_count: usize,
        global_mating_count: usize,
    ) -> PGMOEADSearchResult {
        let bootstrap = evaluation_entries.first().map_or(0, Vec::len);
        let total = archive.len();
        let unique = unique_theta_count(&archive);
        PGMOEADSearchResult {
            outcome,
            selected: None,
            selected_index: None,
            archive,
            acceptable_archive: Vec::new(),
            epsilon_trace,
            reference_directions: ref_dirs,
            bootstrap_template_types,
            shifted_memory_count,
            ideal_point,
            raw_preference_weights: self.raw_preference_weights.clone(),
            normalized_preference_weights: self.normalized_preference_weights.clone(),
            generation_entries,
            evaluation_entries,
            reference_direction_sources: ref_sources,
            stability_tie_break_count,
            neighborhood_mating_count,
            global_mating_count,
            neighbor_index,
            budget_accounting: BudgetAccounting {
                bootstrap,
                offspring: total.saturating_sub(bootstrap),
                total_events: total,
                unique,
                duplicates: total.saturating_sub(unique),
                cache_hits: 0,
                model_rows: total,
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search_with_replay<F>(
        &self,
        current: &[f64],
        lower: &[f64],
        upper: &[f64],
        replay: &ReplayScript,
        ctx: &RunContext,
        mut evaluator: F,
    ) -> Result<PGMOEADSearchResult, Error>
    where
        F: FnMut(&[f64], &SearchDecodedCurve) -> CurveEvaluation,
    {
        let (lower_vec, upper_vec) = build_parameter_bounds_with_history_band(
            BasisKind::Nurbs,
            &self.parameterizer,
            current,
            lower,
            upper,
            None,
        )?;
        let ref_dirs = replay.reference_directions.clone();
        let ref_sources = vec!["global".to_owned(); ref_dirs.len()];
        let neighbor_index = build_neighbor_index(&ref_dirs, self.config.n_neighbors);

        if let Some(status) = Self::check_status(ctx)? {
            return Ok(self.interrupted_result(
                status,
                Vec::new(),
                ref_dirs,
                ref_sources,
                neighbor_index,
                replay.bootstrap_template_types.clone(),
                0,
                vec![0.0; self.config.objective_count],
                Vec::new(),
                Vec::new(),
                Vec::new(),
                0,
                0,
                0,
            ));
        }

        let mut bootstrap_entries = Vec::with_capacity(replay.bootstrap_thetas.len());
        for t in &replay.bootstrap_thetas {
            bootstrap_entries.push(self.eval_entry(
                t,
                current,
                current,
                lower,
                upper,
                &lower_vec,
                &upper_vec,
                &mut evaluator,
            )?);
        }
        let mut archive = bootstrap_entries.clone();
        let mut generation_entries = vec![bootstrap_entries.clone()];
        let mut evaluation_entries = vec![bootstrap_entries.clone()];
        let mut ideal_point = (0..self.config.objective_count)
            .map(|j| {
                bootstrap_entries
                    .iter()
                    .map(|e| e.evaluation.objectives[j])
                    .fold(f64::INFINITY, f64::min)
            })
            .collect::<Vec<_>>();
        let mut representatives: Vec<SearchArchiveEntry> = ref_dirs
            .iter()
            .map(|w| {
                bootstrap_entries
                    .iter()
                    .min_by(|a, b| {
                        let pa = pbi_score(
                            &a.evaluation.objectives,
                            w,
                            &ideal_point,
                            self.config.pbi_theta,
                        );
                        let pb = pbi_score(
                            &b.evaluation.objectives,
                            w,
                            &ideal_point,
                            self.config.pbi_theta,
                        );
                        pa.total_cmp(&pb)
                    })
                    .expect("non-empty bootstrap")
                    .clone()
            })
            .collect();
        let eps0 = initial_epsilon(&bootstrap_entries);
        let mut epsilon_trace = Vec::new();
        let mut tiebreak_count = 0usize;
        let mut nb_mating = 0usize;
        let mut gl_mating = 0usize;
        let mut event_cursor = 0usize;
        let evol_gens = self.config.generation_count.saturating_sub(usize::from(
            self.config.bootstrap_counts_toward_generation_budget,
        ));

        for g in 0..evol_gens {
            if let Some(status) = Self::check_status(ctx)? {
                return Ok(self.interrupted_result(
                    status,
                    archive,
                    ref_dirs,
                    ref_sources,
                    neighbor_index,
                    replay.bootstrap_template_types.clone(),
                    0,
                    ideal_point,
                    epsilon_trace,
                    generation_entries,
                    evaluation_entries,
                    tiebreak_count,
                    nb_mating,
                    gl_mating,
                ));
            }
            let eps_g = self.epsilon_at(g, evol_gens, eps0);
            epsilon_trace.push(eps_g);
            for _sub in 0..representatives.len() {
                let ev = replay
                    .evolution_events
                    .get(event_cursor)
                    .ok_or_else(|| eng_err("evolution_events", "冻结交配事件不足"))?;
                if ev[2] != 0 {
                    nb_mating += 1;
                } else {
                    gl_mating += 1;
                }
                event_cursor += 1;
            }
            let child_thetas = replay
                .children_thetas
                .get(g)
                .ok_or_else(|| eng_err("children_thetas", "冻结子代序列不足"))?;
            let mut gen_evals = Vec::with_capacity(child_thetas.len());
            for theta in child_thetas {
                gen_evals.push(self.eval_entry(
                    theta,
                    current,
                    current,
                    lower,
                    upper,
                    &lower_vec,
                    &upper_vec,
                    &mut evaluator,
                )?);
            }
            for (sub_idx, child) in gen_evals.iter().enumerate() {
                archive.push(child.clone());
                for j in 0..self.config.objective_count {
                    ideal_point[j] = ideal_point[j].min(child.evaluation.objectives[j]);
                }
                let cmp_ideal = ideal_point.clone();
                for &nb_idx in &neighbor_index[sub_idx] {
                    if self.prefer(
                        child,
                        &representatives[nb_idx],
                        &ref_dirs[nb_idx],
                        eps_g,
                        &cmp_ideal,
                        &mut tiebreak_count,
                    ) {
                        representatives[nb_idx] = child.clone();
                    }
                }
            }
            generation_entries.push(if self.config.record_population_snapshots {
                representatives.clone()
            } else {
                gen_evals.clone()
            });
            evaluation_entries.push(gen_evals);
        }

        let mut selection_archive = if self.config.record_population_snapshots {
            generation_entries.last().cloned().unwrap_or_default()
        } else {
            archive.clone()
        };
        let mut acceptable: Vec<SearchArchiveEntry> = selection_archive
            .iter()
            .filter(|e| e.evaluation.acceptable && e.evaluation.deployable)
            .cloned()
            .collect();
        if acceptable.is_empty() && self.config.enable_rescue_search {
            if let Some(status) = Self::check_status(ctx)? {
                return Ok(self.interrupted_result(
                    status,
                    archive,
                    ref_dirs,
                    ref_sources,
                    neighbor_index,
                    replay.bootstrap_template_types.clone(),
                    0,
                    ideal_point,
                    epsilon_trace,
                    generation_entries,
                    evaluation_entries,
                    tiebreak_count,
                    nb_mating,
                    gl_mating,
                ));
            }
            let mut rescue_entries = Vec::with_capacity(replay.rescue_trial_thetas.len());
            for theta in &replay.rescue_trial_thetas {
                let e = self.eval_entry(
                    theta,
                    current,
                    current,
                    lower,
                    upper,
                    &lower_vec,
                    &upper_vec,
                    &mut evaluator,
                )?;
                for j in 0..self.config.objective_count {
                    ideal_point[j] = ideal_point[j].min(e.evaluation.objectives[j]);
                }
                archive.push(e.clone());
                rescue_entries.push(e);
            }
            if !rescue_entries.is_empty() {
                generation_entries.push(rescue_entries);
            }
            selection_archive = if self.config.record_population_snapshots {
                generation_entries.last().cloned().unwrap_or_default()
            } else {
                archive.clone()
            };
            acceptable = selection_archive
                .iter()
                .filter(|e| e.evaluation.acceptable && e.evaluation.deployable)
                .cloned()
                .collect();
        }
        let outcome = if acceptable.is_empty() {
            SearchOutcomeStatus::NoAcceptableFallback
        } else {
            SearchOutcomeStatus::Completed
        };
        let pool = if acceptable.is_empty() {
            &selection_archive
        } else {
            &acceptable
        };
        let (selected_index, selected) = pool
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                self.preference_weighted_score(a)
                    .total_cmp(&self.preference_weighted_score(b))
            })
            .map(|(i, e)| (i, e.clone()))
            .ok_or_else(|| eng_err("archive", "搜索档案为空"))?;
        let bootstrap = evaluation_entries.first().map_or(0, Vec::len);
        let total = archive.len();
        let unique = unique_theta_count(&archive);
        Ok(PGMOEADSearchResult {
            outcome,
            selected: Some(selected),
            selected_index: Some(selected_index),
            archive,
            acceptable_archive: acceptable,
            epsilon_trace,
            reference_directions: ref_dirs,
            bootstrap_template_types: replay.bootstrap_template_types.clone(),
            shifted_memory_count: 0,
            ideal_point,
            raw_preference_weights: self.raw_preference_weights.clone(),
            normalized_preference_weights: self.normalized_preference_weights.clone(),
            generation_entries,
            evaluation_entries,
            reference_direction_sources: ref_sources,
            stability_tie_break_count: tiebreak_count,
            neighborhood_mating_count: nb_mating,
            global_mating_count: gl_mating,
            neighbor_index,
            budget_accounting: BudgetAccounting {
                bootstrap,
                offspring: total.saturating_sub(bootstrap),
                total_events: total,
                unique,
                duplicates: total.saturating_sub(unique),
                cache_hits: 0,
                model_rows: total,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search<F>(
        &self,
        current: &[f64],
        lower: &[f64],
        upper: &[f64],
        history_band_per_var: Option<&[f64]>,
        initial_thetas: Option<&[Vec<f64>]>,
        rolling_memory: &[RollingMemoryEntry],
        memory_shift_steps: usize,
        anchor_point: Option<&[f64]>,
        rng: &mut ChaCha8Rng,
        ctx: &RunContext,
        mut evaluator: F,
    ) -> Result<PGMOEADSearchResult, Error>
    where
        F: FnMut(&[f64], &SearchDecodedCurve) -> CurveEvaluation,
    {
        let anchor = anchor_point.unwrap_or(current);
        let (lower_vec, upper_vec) = build_parameter_bounds_with_history_band(
            BasisKind::Nurbs,
            &self.parameterizer,
            anchor,
            lower,
            upper,
            history_band_per_var,
        )?;
        let (ref_dirs, ref_sources) = resolve_reference_directions(
            self.config.objective_count,
            self.config.population_size,
            &self.config.reference_direction_method,
            &self.normalized_preference_weights,
            &self.config.preference_corners,
            self.config.preference_global_direction_count,
            self.config.preference_local_direction_count,
            self.config.preference_local_concentration,
            self.config.preference_local_seed,
            None,
            None,
        )?;
        let neighbor_index = build_neighbor_index(&ref_dirs, self.config.n_neighbors);

        let (bootstrap_thetas, bootstrap_template_types, shifted_memory_count) =
            if let Some(init) = initial_thetas {
                if init.len() != self.config.population_size {
                    return Err(eng_err(
                        "initial_thetas",
                        "shared warm-start population must match population_size",
                    ));
                }
                let mut repaired = Vec::with_capacity(init.len());
                for t in init {
                    repaired.push(repair_theta_for_search(
                        &self.parameterizer,
                        t,
                        &lower_vec,
                        &upper_vec,
                    )?);
                }
                (
                    repaired,
                    vec!["shared_warm_start".to_owned(); init.len()],
                    0,
                )
            } else {
                self.build_bootstrap_thetas(
                    current,
                    anchor,
                    lower,
                    upper,
                    &lower_vec,
                    &upper_vec,
                    None,
                    None,
                    rolling_memory,
                    memory_shift_steps,
                    None,
                    None,
                    Some(rng),
                )?
            };

        if let Some(status) = Self::check_status(ctx)? {
            return Ok(self.interrupted_result(
                status,
                Vec::new(),
                ref_dirs,
                ref_sources,
                neighbor_index,
                bootstrap_template_types,
                shifted_memory_count,
                vec![0.0; self.config.objective_count],
                Vec::new(),
                Vec::new(),
                Vec::new(),
                0,
                0,
                0,
            ));
        }

        let mut bootstrap_entries = Vec::with_capacity(bootstrap_thetas.len());
        for t in &bootstrap_thetas {
            bootstrap_entries.push(self.eval_entry(
                t,
                current,
                anchor,
                lower,
                upper,
                &lower_vec,
                &upper_vec,
                &mut evaluator,
            )?);
        }
        let mut archive = bootstrap_entries.clone();
        let mut generation_entries = vec![bootstrap_entries.clone()];
        let mut evaluation_entries = vec![bootstrap_entries.clone()];
        let mut ideal_point = (0..self.config.objective_count)
            .map(|j| {
                bootstrap_entries
                    .iter()
                    .map(|e| e.evaluation.objectives[j])
                    .fold(f64::INFINITY, f64::min)
            })
            .collect::<Vec<_>>();
        let mut representatives: Vec<SearchArchiveEntry> = ref_dirs
            .iter()
            .map(|w| {
                bootstrap_entries
                    .iter()
                    .min_by(|a, b| {
                        let pa = pbi_score(
                            &a.evaluation.objectives,
                            w,
                            &ideal_point,
                            self.config.pbi_theta,
                        );
                        let pb = pbi_score(
                            &b.evaluation.objectives,
                            w,
                            &ideal_point,
                            self.config.pbi_theta,
                        );
                        pa.total_cmp(&pb)
                    })
                    .expect("non-empty bootstrap")
                    .clone()
            })
            .collect();
        let eps0 = initial_epsilon(&bootstrap_entries);
        let mutation_scale = self.resolve_mutation_scale(current, lower, upper);
        let mut epsilon_trace = Vec::new();
        let mut tiebreak_count = 0usize;
        let mut nb_mating = 0usize;
        let mut gl_mating = 0usize;
        let evol_gens = self.config.generation_count.saturating_sub(usize::from(
            self.config.bootstrap_counts_toward_generation_budget,
        ));

        for g in 0..evol_gens {
            if let Some(status) = Self::check_status(ctx)? {
                return Ok(self.interrupted_result(
                    status,
                    archive,
                    ref_dirs,
                    ref_sources,
                    neighbor_index,
                    bootstrap_template_types,
                    shifted_memory_count,
                    ideal_point,
                    epsilon_trace,
                    generation_entries,
                    evaluation_entries,
                    tiebreak_count,
                    nb_mating,
                    gl_mating,
                ));
            }
            let eps_g = self.epsilon_at(g, evol_gens, eps0);
            epsilon_trace.push(eps_g);
            let mut child_thetas = Vec::with_capacity(representatives.len());
            for sub_idx in 0..representatives.len() {
                let use_nb = rng.random::<f64>() < self.config.prob_neighbor_mating;
                let chosen = if use_nb {
                    nb_mating += 1;
                    let nb = &neighbor_index[sub_idx];
                    nb[rng.random_range(0..nb.len())]
                } else {
                    gl_mating += 1;
                    rng.random_range(0..representatives.len())
                };
                let alpha = 0.2 + rng.random::<f64>() * 0.6;
                let child = crossover_with_alpha(
                    &self.parameterizer,
                    &representatives[sub_idx].theta,
                    &representatives[chosen].theta,
                    &lower_vec,
                    &upper_vec,
                    alpha,
                )?;
                let noise: Vec<f64> = (0..child.len())
                    .map(|_| standard_normal(rng) * mutation_scale)
                    .collect();
                child_thetas.push(perturb_with_noise(
                    &self.parameterizer,
                    &child,
                    &lower_vec,
                    &upper_vec,
                    &noise,
                )?);
            }
            let mut gen_evals = Vec::with_capacity(child_thetas.len());
            for theta in &child_thetas {
                gen_evals.push(self.eval_entry(
                    theta,
                    current,
                    anchor,
                    lower,
                    upper,
                    &lower_vec,
                    &upper_vec,
                    &mut evaluator,
                )?);
            }
            for (sub_idx, child) in gen_evals.iter().enumerate() {
                archive.push(child.clone());
                for j in 0..self.config.objective_count {
                    ideal_point[j] = ideal_point[j].min(child.evaluation.objectives[j]);
                }
                let cmp_ideal = ideal_point.clone();
                for &nb_idx in &neighbor_index[sub_idx] {
                    if self.prefer(
                        child,
                        &representatives[nb_idx],
                        &ref_dirs[nb_idx],
                        eps_g,
                        &cmp_ideal,
                        &mut tiebreak_count,
                    ) {
                        representatives[nb_idx] = child.clone();
                    }
                }
            }
            generation_entries.push(if self.config.record_population_snapshots {
                representatives.clone()
            } else {
                gen_evals.clone()
            });
            evaluation_entries.push(gen_evals);
        }

        let mut selection_archive = if self.config.record_population_snapshots {
            generation_entries.last().cloned().unwrap_or_default()
        } else {
            archive.clone()
        };
        let mut acceptable: Vec<SearchArchiveEntry> = selection_archive
            .iter()
            .filter(|e| e.evaluation.acceptable && e.evaluation.deployable)
            .cloned()
            .collect();
        if acceptable.is_empty() && self.config.enable_rescue_search {
            if let Some(status) = Self::check_status(ctx)? {
                return Ok(self.interrupted_result(
                    status,
                    archive,
                    ref_dirs,
                    ref_sources,
                    neighbor_index,
                    bootstrap_template_types,
                    shifted_memory_count,
                    ideal_point,
                    epsilon_trace,
                    generation_entries,
                    evaluation_entries,
                    tiebreak_count,
                    nb_mating,
                    gl_mating,
                ));
            }
            let base = encode_safe_template(&self.parameterizer, anchor, lower, upper);
            let base_rep =
                repair_theta_for_search(&self.parameterizer, &base, &lower_vec, &upper_vec)?;
            let r_scale = (mutation_scale * 0.7).max(self.config.mutation_scale);
            let mut rescue_entries = Vec::with_capacity(self.config.rescue_trials);
            for _ in 0..self.config.rescue_trials {
                let noise: Vec<f64> = (0..base_rep.len())
                    .map(|_| standard_normal(rng) * r_scale)
                    .collect();
                let trial = perturb_with_noise(
                    &self.parameterizer,
                    &base_rep,
                    &lower_vec,
                    &upper_vec,
                    &noise,
                )?;
                let e = self.eval_entry(
                    &trial,
                    current,
                    anchor,
                    lower,
                    upper,
                    &lower_vec,
                    &upper_vec,
                    &mut evaluator,
                )?;
                for j in 0..self.config.objective_count {
                    ideal_point[j] = ideal_point[j].min(e.evaluation.objectives[j]);
                }
                archive.push(e.clone());
                rescue_entries.push(e);
            }
            if !rescue_entries.is_empty() {
                generation_entries.push(rescue_entries);
            }
            selection_archive = if self.config.record_population_snapshots {
                generation_entries.last().cloned().unwrap_or_default()
            } else {
                archive.clone()
            };
            acceptable = selection_archive
                .iter()
                .filter(|e| e.evaluation.acceptable && e.evaluation.deployable)
                .cloned()
                .collect();
        }
        let outcome = if acceptable.is_empty() {
            SearchOutcomeStatus::NoAcceptableFallback
        } else {
            SearchOutcomeStatus::Completed
        };
        let pool = if acceptable.is_empty() {
            &selection_archive
        } else {
            &acceptable
        };
        let (selected_index, selected) = pool
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                self.preference_weighted_score(a)
                    .total_cmp(&self.preference_weighted_score(b))
            })
            .map(|(i, e)| (i, e.clone()))
            .ok_or_else(|| eng_err("archive", "搜索档案为空"))?;
        let bootstrap = evaluation_entries.first().map_or(0, Vec::len);
        let total = archive.len();
        let unique = unique_theta_count(&archive);
        Ok(PGMOEADSearchResult {
            outcome,
            selected: Some(selected),
            selected_index: Some(selected_index),
            archive,
            acceptable_archive: acceptable,
            epsilon_trace,
            reference_directions: ref_dirs,
            bootstrap_template_types,
            shifted_memory_count,
            ideal_point,
            raw_preference_weights: self.raw_preference_weights.clone(),
            normalized_preference_weights: self.normalized_preference_weights.clone(),
            generation_entries,
            evaluation_entries,
            reference_direction_sources: ref_sources,
            stability_tie_break_count: tiebreak_count,
            neighborhood_mating_count: nb_mating,
            global_mating_count: gl_mating,
            neighbor_index,
            budget_accounting: BudgetAccounting {
                bootstrap,
                offspring: total.saturating_sub(bootstrap),
                total_events: total,
                unique,
                duplicates: total.saturating_sub(unique),
                cache_hits: 0,
                model_rows: total,
            },
        })
    }
}
