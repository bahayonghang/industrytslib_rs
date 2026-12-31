//! `PG-MOEA/D-IEpsilon`（#30）统一 JSON 参考分派入口。

use its_core::{Error, RunContext};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

use super::ID_PG_MOEAD_IEPSILON;
use super::directions::{
    build_neighbor_index, build_reference_direction_lattice, build_uniform_truncated,
    resolve_reference_directions,
};
use super::engine::{
    CurveEvaluation, PGMOEADIEpsilonConfig, PGMOEADIEpsilonSearchEngine, ReplayScript,
    RollingMemoryEntry, hypervolume_3d, unique_theta_count,
};
use crate::parameterization::{
    BasisKind, ParameterizationConfig, SearchDecodedCurve, build_parameter_bounds_with_history_band,
};

fn ref_err(field: &str, reason: impl Into<String>) -> Error {
    Error::new("invalid_request", field, ID_PG_MOEAD_IEPSILON, reason)
}

fn j_err(err: serde_json::Error) -> Error {
    ref_err("request", err.to_string())
}

fn req<'a>(v: &'a Value, k: &str) -> Result<&'a Value, Error> {
    v.get(k).ok_or_else(|| ref_err(k, format!("缺少字段：{k}")))
}

fn f64_vec(v: &Value, k: &str) -> Result<Vec<f64>, Error> {
    serde_json::from_value(req(v, k)?.clone()).map_err(j_err)
}

fn f64_mat(v: &Value, k: &str) -> Result<Vec<Vec<f64>>, Error> {
    serde_json::from_value(req(v, k)?.clone()).map_err(j_err)
}

fn usize_v(v: &Value, k: &str) -> Result<usize, Error> {
    req(v, k)?
        .as_u64()
        .map(|x| x as usize)
        .ok_or_else(|| ref_err(k, format!("字段须为非负整数：{k}")))
}

fn f64_v(v: &Value, k: &str) -> Result<f64, Error> {
    req(v, k)?
        .as_f64()
        .ok_or_else(|| ref_err(k, format!("字段须为数字：{k}")))
}

fn eval_curve(
    current: &[f64],
    decoded: &SearchDecodedCurve,
    force_infeasible: bool,
    soft_cost: Option<f64>,
) -> CurveEvaluation {
    let curve = &decoded.curve;
    let h = curve.len() as f64;
    let mut sum_f0 = 0.0;
    let mut sum_f1 = 0.0;
    let mut sum_abs = 0.0;
    let mut max_abs = 0.0_f64;
    for row in curve {
        let d0 = row[0] - current[0];
        let d1 = row[1] - current[1];
        sum_f0 += (d0 - 0.15) * (d0 - 0.15);
        sum_f1 += (d1 + 0.10) * (d1 + 0.10);
        sum_abs += d0.abs() + d1.abs();
        max_abs = max_abs.max(d0.abs()).max(d1.abs());
    }
    let mut diff_sq = 0.0;
    let mut diff_cnt = 0usize;
    for pair in curve.windows(2) {
        let d0 = pair[1][0] - pair[0][0];
        let d1 = pair[1][1] - pair[0][1];
        diff_sq += d0 * d0 + d1 * d1;
        diff_cnt += 2;
    }
    let f0 = sum_f0 / h;
    let f1 = sum_f1 / h;
    let f2 = (sum_abs / (h * 2.0)) + 0.05 * (diff_sq / diff_cnt as f64);
    let thresh = if force_infeasible { 0.05 } else { 0.35 };
    let cv = (max_abs - thresh).max(0.0);
    let feasible = cv <= 1e-12;
    let acceptable = !force_infeasible && feasible;
    CurveEvaluation {
        objectives: vec![f0, f1, f2],
        cv,
        feasible,
        acceptable,
        deployable: acceptable,
        stability_soft_cost: soft_cost,
    }
}

fn search_param() -> ParameterizationConfig {
    ParameterizationConfig::nurbs_search_defaults(6, 3, 2, 2, 1)
}

fn run_directions_and_neighbors(inputs: &Value) -> Result<Value, Error> {
    let pop = usize_v(inputs, "population_size")?;
    let n_obj = usize_v(inputs, "n_obj")?;
    let n_nb = usize_v(inputs, "n_neighbors")?;
    let raw_w = f64_vec(inputs, "preference_weights_raw")?;
    let corners = f64_mat(inputs, "preference_corners")?;
    let base_gg = f64_mat(inputs, "base_guided_global")?;
    let base_gl = f64_mat(inputs, "base_guided_local")?;
    let gg = usize_v(inputs, "guided_global")?;
    let gl = usize_v(inputs, "guided_local")?;
    let g_conc = f64_v(inputs, "guided_concentration")?;
    let g_seed = usize_v(inputs, "guided_seed")? as u64;
    let g_weights = f64_vec(inputs, "guided_weights")?;

    let uniform_3d = build_uniform_truncated(n_obj, pop)?;
    let mut c_cfg = PGMOEADIEpsilonConfig::default();
    c_cfg.population_size = pop;
    c_cfg.objective_count = n_obj;
    c_cfg.n_neighbors = n_nb;
    c_cfg.preference_corners = corners.clone();
    c_cfg.reference_direction_method = "energy".to_owned();
    c_cfg.preference_weights = raw_w;
    let c_eng = PGMOEADIEpsilonSearchEngine::new(search_param(), c_cfg)?;
    let (corners_dirs, _) = resolve_reference_directions(
        n_obj,
        pop,
        "energy",
        &c_eng.normalized_preference_weights,
        &corners,
        0,
        0,
        80.0,
        42,
        Some(&f64_mat(inputs, "base_energy_3d")?),
        None,
    )?;
    let neighbor_dirs = f64_mat(inputs, "neighbor_dirs")?;
    let neighbors = build_neighbor_index(&neighbor_dirs, n_nb);
    let (guided_dirs, guided_sources) = resolve_reference_directions(
        n_obj,
        pop,
        "energy",
        &g_weights,
        &[],
        gg,
        gl,
        g_conc,
        g_seed,
        Some(&base_gg),
        Some(&base_gl),
    )?;

    let mut bad_prob = PGMOEADIEpsilonConfig::default();
    bad_prob.prob_neighbor_mating = f64::NAN;
    let invalid_prob_error = if PGMOEADIEpsilonSearchEngine::new(search_param(), bad_prob).is_err()
    {
        "ValueError"
    } else {
        "accepted"
    };
    let invalid_method_error = if build_reference_direction_lattice(3, 6, "bad").is_err() {
        "ValueError"
    } else {
        "accepted"
    };
    let mut bad_w = PGMOEADIEpsilonConfig::default();
    bad_w.objective_count = 3;
    bad_w.preference_weights = vec![1.0, 2.0];
    let invalid_weights_error = if PGMOEADIEpsilonSearchEngine::new(search_param(), bad_w).is_err()
    {
        "ValueError"
    } else {
        "accepted"
    };
    let invalid_nobj_error = if build_reference_direction_lattice(1, 4, "energy").is_err() {
        "ValueError"
    } else {
        "accepted"
    };

    Ok(json!({
        "uniform_truncated_3d": uniform_3d,
        "corners_dedup_dirs": corners_dirs,
        "guided_dirs": guided_dirs,
        "guided_sources": guided_sources,
        "neighbors": neighbors,
        "normalized_weights": c_eng.normalized_preference_weights,
        "invalid_prob_error": invalid_prob_error,
        "invalid_method_error": invalid_method_error,
        "invalid_weights_error": invalid_weights_error,
        "invalid_nobj_error": invalid_nobj_error,
    }))
}

fn run_bootstrap_and_memory(inputs: &Value, ctx: &RunContext) -> Result<Value, Error> {
    let current = f64_vec(inputs, "current_point")?;
    let lower = f64_vec(inputs, "lower_bounds")?;
    let upper = f64_vec(inputs, "upper_bounds")?;
    let band = f64_vec(inputs, "history_band_per_var")?;
    let prev_anchor = f64_vec(inputs, "prev_anchor")?;
    let memory_theta = f64_vec(inputs, "memory_theta")?;
    let shift_steps = usize_v(inputs, "memory_shift_steps")?;
    let pop = usize_v(inputs, "population_size")?;
    let param = search_param();
    let (lo_vec, hi_vec) = build_parameter_bounds_with_history_band(
        BasisKind::Nurbs,
        &param,
        &current,
        &lower,
        &upper,
        Some(&band),
    )?;

    let make = |mode: &str| {
        let mut cfg = PGMOEADIEpsilonConfig::default();
        cfg.population_size = pop;
        cfg.bootstrap_fill_mode = mode.to_owned();
        cfg.objective_count = 3;
        PGMOEADIEpsilonSearchEngine::new(param.clone(), cfg)
    };

    let ss_noise = f64_mat(inputs, "single_seed_noise")?;
    let cs_noise = f64_mat(inputs, "cycle_seeds_noise")?;
    let tb_draws = f64_mat(inputs, "theta_box_draws")?;
    let mem_noise = f64_mat(inputs, "memory_noise")?;
    let shared_in = f64_mat(inputs, "shared_init_input")?;

    let (single_seed_thetas, _, _) = make("single_seed")?.build_bootstrap_thetas(
        &current,
        &current,
        &lower,
        &upper,
        &lo_vec,
        &hi_vec,
        None,
        None,
        &[],
        0,
        Some(&ss_noise),
        None,
        None,
    )?;
    let (cycle_seeds_thetas, _, _) = make("cycle_seeds")?.build_bootstrap_thetas(
        &current,
        &current,
        &lower,
        &upper,
        &lo_vec,
        &hi_vec,
        None,
        None,
        &[],
        0,
        Some(&cs_noise),
        None,
        None,
    )?;
    let (theta_box_thetas, _, _) = make("theta_box")?.build_bootstrap_thetas(
        &current,
        &current,
        &lower,
        &upper,
        &lo_vec,
        &hi_vec,
        None,
        None,
        &[],
        0,
        None,
        Some(&tb_draws),
        None,
    )?;
    let mem = [RollingMemoryEntry {
        theta: memory_theta,
        anchor_point: prev_anchor,
    }];
    let (memory_thetas, _, shifted_memory_count) = make("cycle_seeds")?.build_bootstrap_thetas(
        &current,
        &current,
        &lower,
        &upper,
        &lo_vec,
        &hi_vec,
        None,
        None,
        &mem,
        shift_steps,
        Some(&mem_noise),
        None,
        None,
    )?;

    let mut shared_eng_cfg = PGMOEADIEpsilonConfig::default();
    shared_eng_cfg.population_size = pop;
    shared_eng_cfg.bootstrap_fill_mode = "single_seed".to_owned();
    shared_eng_cfg.objective_count = 3;
    let shared_eng = PGMOEADIEpsilonSearchEngine::new(param, shared_eng_cfg)?;
    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let shared_res = shared_eng.search(
        &current,
        &lower,
        &upper,
        Some(&band),
        Some(&shared_in),
        &[],
        0,
        None,
        &mut rng,
        ctx,
        |c, d| eval_curve(c, d, false, None),
    )?;
    let _ = check_outcome(&shared_res)?;
    let shared_init_thetas: Vec<Vec<f64>> = shared_res
        .generation_entries
        .first()
        .ok_or_else(|| ref_err("generation_entries", "缺少初代记录"))?
        .iter()
        .map(|e| e.theta.clone())
        .collect();
    let mismatch = shared_eng.search(
        &current,
        &lower,
        &upper,
        None,
        Some(&shared_in[..2]),
        &[],
        0,
        None,
        &mut rng,
        ctx,
        |c, d| eval_curve(c, d, false, None),
    );
    let shared_init_mismatch_error = if mismatch.is_err() {
        "ValueError"
    } else {
        "accepted"
    };

    Ok(json!({
        "band_lower": lo_vec,
        "band_upper": hi_vec,
        "single_seed_thetas": single_seed_thetas,
        "cycle_seeds_thetas": cycle_seeds_thetas,
        "theta_box_thetas": theta_box_thetas,
        "memory_thetas": memory_thetas,
        "shifted_memory_count": shifted_memory_count,
        "shared_init_thetas": shared_init_thetas,
        "shared_init_mismatch_error": shared_init_mismatch_error,
    }))
}

fn parse_replay(v: &Value, tpl_types: Vec<String>) -> Result<ReplayScript, Error> {
    let ref_dirs = f64_mat(v, "reference_directions")?;
    let boot = f64_mat(v, "bootstrap_thetas")?;
    let events: Vec<[usize; 4]> =
        serde_json::from_value(req(v, "evolution_events")?.clone()).map_err(j_err)?;
    let children: Vec<Vec<Vec<f64>>> =
        serde_json::from_value(req(v, "children_thetas")?.clone()).map_err(j_err)?;
    let rescue = match v.get("rescue_trial_thetas") {
        Some(rv) => serde_json::from_value(rv.clone()).map_err(j_err)?,
        None => Vec::new(),
    };
    Ok(ReplayScript {
        reference_directions: ref_dirs,
        bootstrap_thetas: boot,
        bootstrap_template_types: tpl_types,
        evolution_events: events,
        children_thetas: children,
        rescue_trial_thetas: rescue,
    })
}

fn check_outcome<'a>(
    res: &'a super::engine::PGMOEADSearchResult,
) -> Result<&'a super::engine::SearchArchiveEntry, Error> {
    match res.outcome {
        super::engine::SearchOutcomeStatus::Cancelled => Err(Error::new(
            "cancelled",
            "search",
            ID_PG_MOEAD_IEPSILON,
            "搜索已取消",
        )),
        super::engine::SearchOutcomeStatus::TimedOut => Err(Error::new(
            "deadline_exceeded",
            "search",
            ID_PG_MOEAD_IEPSILON,
            "搜索已超时",
        )),
        _ => res
            .selected
            .as_ref()
            .ok_or_else(|| ref_err("selected", "搜索未返回选中解")),
    }
}

fn run_replay_strict_dynamic(inputs: &Value, ctx: &RunContext) -> Result<Value, Error> {
    let current = f64_vec(inputs, "current_point")?;
    let lower = f64_vec(inputs, "lower_bounds")?;
    let upper = f64_vec(inputs, "upper_bounds")?;
    let tpl_types: Vec<String> =
        serde_json::from_value(req(inputs, "bootstrap_template_types")?.clone()).map_err(j_err)?;
    let mut cfg = PGMOEADIEpsilonConfig::default();
    cfg.population_size = usize_v(inputs, "population_size")?;
    cfg.generation_count = usize_v(inputs, "generation_count")?;
    cfg.n_neighbors = usize_v(inputs, "n_neighbors")?;
    cfg.prob_neighbor_mating = f64_v(inputs, "prob_neighbor_mating")?;
    cfg.pbi_theta = f64_v(inputs, "pbi_theta")?;
    cfg.mutation_scale = f64_v(inputs, "mutation_scale")?;
    cfg.bootstrap_counts_toward_generation_budget = true;
    cfg.record_population_snapshots = true;
    cfg.enable_rescue_search = false;
    cfg.epsilon_schedule = "dynamic".to_owned();
    cfg.objective_count = 3;
    cfg.preference_weights = f64_vec(inputs, "preference_weights")?;
    cfg.reference_direction_method = req(inputs, "reference_direction_method")?
        .as_str()
        .ok_or_else(|| ref_err("reference_direction_method", "须为字符串"))?
        .to_owned();
    let engine = PGMOEADIEpsilonSearchEngine::new(search_param(), cfg)?;
    let replay = parse_replay(inputs, tpl_types)?;
    let res = engine.search_with_replay(&current, &lower, &upper, &replay, ctx, |c, d| {
        eval_curve(c, d, false, None)
    })?;
    let selected = check_outcome(&res)?;
    let children_obj: Vec<Vec<Vec<f64>>> = res.evaluation_entries[1..]
        .iter()
        .map(|g_entries| {
            g_entries
                .iter()
                .map(|e| e.evaluation.objectives.clone())
                .collect()
        })
        .collect();
    let children_cv: Vec<Vec<f64>> = res.evaluation_entries[1..]
        .iter()
        .map(|g_entries| g_entries.iter().map(|e| e.evaluation.cv).collect())
        .collect();
    let gen_reps: Vec<Vec<Vec<f64>>> = res
        .generation_entries
        .iter()
        .map(|g_entries| {
            g_entries
                .iter()
                .map(|e| e.evaluation.objectives.clone())
                .collect()
        })
        .collect();
    let archive_obj: Vec<Vec<f64>> = res
        .archive
        .iter()
        .map(|e| e.evaluation.objectives.clone())
        .collect();
    let archive_cv: Vec<f64> = res.archive.iter().map(|e| e.evaluation.cv).collect();

    Ok(json!({
        "neighbor_index": res.neighbor_index,
        "children_objectives": children_obj,
        "children_cv": children_cv,
        "epsilon_trace": res.epsilon_trace,
        "ideal_point": res.ideal_point,
        "generation_representatives": gen_reps,
        "archive_objectives": archive_obj,
        "archive_cv": archive_cv,
        "acceptable_count": res.acceptable_archive.len(),
        "selected_index": res.selected_index.unwrap_or(0),
        "selected_objectives": selected.evaluation.objectives,
        "selected_score": engine.preference_weighted_score(selected),
        "neighborhood_mating_count": res.neighborhood_mating_count,
        "global_mating_count": res.global_mating_count,
        "budget_accounting": {
            "bootstrap": res.budget_accounting.bootstrap,
            "offspring": res.budget_accounting.offspring,
            "total_events": res.budget_accounting.total_events,
            "unique": res.budget_accounting.unique,
            "duplicates": res.budget_accounting.duplicates,
            "cache_hits": res.budget_accounting.cache_hits,
            "model_rows": res.budget_accounting.model_rows,
        },
    }))
}

fn run_replay_schedules_tiebreak_rescue(inputs: &Value, ctx: &RunContext) -> Result<Value, Error> {
    let current = f64_vec(inputs, "current_point")?;
    let lower = f64_vec(inputs, "lower_bounds")?;
    let upper = f64_vec(inputs, "upper_bounds")?;
    let tol = f64_v(inputs, "pbi_tie_tolerance")?;
    let rescue_trials = usize_v(inputs, "rescue_trials")?;

    let fz_replay = parse_replay(req(inputs, "fixed_zero")?, Vec::new())?;
    let run_sched = |sched: &str| {
        let mut cfg = PGMOEADIEpsilonConfig::default();
        cfg.population_size = 6;
        cfg.generation_count = 4;
        cfg.n_neighbors = 2;
        cfg.bootstrap_counts_toward_generation_budget = true;
        cfg.record_population_snapshots = true;
        cfg.enable_rescue_search = false;
        cfg.epsilon_schedule = sched.to_owned();
        cfg.objective_count = 3;
        cfg.reference_direction_method = "energy".to_owned();
        let eng = PGMOEADIEpsilonSearchEngine::new(search_param(), cfg)?;
        eng.search_with_replay(&current, &lower, &upper, &fz_replay, ctx, |c, d| {
            eval_curve(c, d, true, None)
        })
    };
    let fixed_res = run_sched("fixed")?;
    let zero_res = run_sched("zero")?;

    let tie_replay = parse_replay(req(inputs, "tiebreak")?, Vec::new())?;
    let mut tie_cfg = PGMOEADIEpsilonConfig::default();
    tie_cfg.population_size = 6;
    tie_cfg.generation_count = 3;
    tie_cfg.n_neighbors = 2;
    tie_cfg.bootstrap_counts_toward_generation_budget = true;
    tie_cfg.record_population_snapshots = true;
    tie_cfg.enable_rescue_search = false;
    tie_cfg.pbi_tie_tolerance = tol;
    tie_cfg.stability_tie_break = true;
    tie_cfg.objective_count = 3;
    tie_cfg.reference_direction_method = "energy".to_owned();
    let tie_eng = PGMOEADIEpsilonSearchEngine::new(search_param(), tie_cfg)?;
    let mut call_idx = 0usize;
    let tie_res =
        tie_eng.search_with_replay(&current, &lower, &upper, &tie_replay, ctx, |_c, _d| {
            let k = call_idx;
            call_idx += 1;
            CurveEvaluation {
                objectives: vec![0.5, 0.5, 0.5],
                cv: 0.0,
                feasible: true,
                acceptable: true,
                deployable: true,
                stability_soft_cost: Some(1.0 / (k as f64 + 1.0)),
            }
        })?;

    let rescue_replay = parse_replay(req(inputs, "rescue")?, Vec::new())?;
    let mut rescue_cfg = PGMOEADIEpsilonConfig::default();
    rescue_cfg.population_size = 4;
    rescue_cfg.generation_count = 2;
    rescue_cfg.n_neighbors = 2;
    rescue_cfg.rescue_trials = rescue_trials;
    rescue_cfg.bootstrap_counts_toward_generation_budget = true;
    rescue_cfg.record_population_snapshots = true;
    rescue_cfg.enable_rescue_search = true;
    rescue_cfg.objective_count = 3;
    rescue_cfg.reference_direction_method = "energy".to_owned();
    let rescue_eng = PGMOEADIEpsilonSearchEngine::new(search_param(), rescue_cfg)?;
    let rescue_res =
        rescue_eng.search_with_replay(&current, &lower, &upper, &rescue_replay, ctx, |c, d| {
            eval_curve(c, d, true, None)
        })?;

    let tie_selected = check_outcome(&tie_res)?;
    let rescue_selected = check_outcome(&rescue_res)?;
    Ok(json!({
        "fixed_epsilon_trace": fixed_res.epsilon_trace,
        "zero_epsilon_trace": zero_res.epsilon_trace,
        "tiebreak_count": tie_res.stability_tie_break_count,
        "tiebreak_selected_objectives": tie_selected.evaluation.objectives,
        "rescue_triggered_count": rescue_res.archive.len().saturating_sub(4 * 2),
        "rescue_acceptable_count": rescue_res.acceptable_archive.len(),
        "rescue_selected_objectives": rescue_selected.evaluation.objectives,
    }))
}

fn median_f64(values: &[f64]) -> f64 {
    let mut s = values.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

fn run_free_search_multiseed(inputs: &Value, ctx: &RunContext) -> Result<Value, Error> {
    let current = f64_vec(inputs, "current_point")?;
    let lower = f64_vec(inputs, "lower_bounds")?;
    let upper = f64_vec(inputs, "upper_bounds")?;
    let seeds: Vec<u64> = serde_json::from_value(req(inputs, "seeds")?.clone()).map_err(j_err)?;
    let pop = usize_v(inputs, "population_size")?;
    let gens = usize_v(inputs, "generation_count")?;
    let hv_ref_vec = f64_vec(inputs, "hv_reference_point")?;
    if hv_ref_vec.len() != 3 || seeds.is_empty() {
        return Err(ref_err(
            "free_search_multiseed",
            "hv_reference_point 须为 3 维且 seeds 非空",
        ));
    }
    let hv_ref = [hv_ref_vec[0], hv_ref_vec[1], hv_ref_vec[2]];

    let mut cfg = PGMOEADIEpsilonConfig::default();
    cfg.population_size = pop;
    cfg.generation_count = gens;
    cfg.n_neighbors = 3;
    cfg.bootstrap_counts_toward_generation_budget = true;
    cfg.record_population_snapshots = true;
    cfg.enable_rescue_search = false;
    cfg.epsilon_schedule = "dynamic".to_owned();
    cfg.objective_count = 3;
    cfg.preference_weights = vec![0.4, 0.4, 0.2];
    cfg.reference_direction_method = "energy".to_owned();
    let engine = PGMOEADIEpsilonSearchEngine::new(search_param(), cfg)?;

    let mut runs = Vec::with_capacity(seeds.len());
    let mut hvs = Vec::with_capacity(seeds.len());
    let mut feas_rates = Vec::with_capacity(seeds.len());
    for seed in seeds {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let res = engine.search(
            &current,
            &lower,
            &upper,
            None,
            None,
            &[],
            0,
            None,
            &mut rng,
            ctx,
            |c, d| eval_curve(c, d, false, None),
        )?;
        let feas_pts: Vec<[f64; 3]> = res
            .archive
            .iter()
            .filter(|e| e.evaluation.feasible)
            .map(|e| {
                [
                    e.evaluation.objectives[0],
                    e.evaluation.objectives[1],
                    e.evaluation.objectives[2],
                ]
            })
            .collect();
        let evals = res.archive.len();
        let unique = unique_theta_count(&res.archive);
        let feas_rate = feas_pts.len() as f64 / evals as f64;
        let selected = check_outcome(&res)?;
        let best_score = engine.preference_weighted_score(selected);
        let hv = hypervolume_3d(&feas_pts, hv_ref);
        hvs.push(hv);
        feas_rates.push(feas_rate);
        runs.push(json!({
            "seed": seed,
            "evaluations": evals,
            "unique": unique,
            "duplicates": evals - unique,
            "cache_hits": 0,
            "model_rows": evals,
            "feasible_rate": feas_rate,
            "best_score": best_score,
            "hv": hv,
        }));
    }
    Ok(json!({
        "free_runs": runs,
        "free_median_hv": median_f64(&hvs),
        "free_median_feasible_rate": median_f64(&feas_rates),
        "hv_reference_point": hv_ref_vec,
    }))
}

pub fn run_reference_json(raw: &str, ctx: &RunContext) -> Result<Value, Error> {
    ctx.check()?;
    let request: Value = serde_json::from_str(raw).map_err(j_err)?;
    let id = req(&request, "id")?
        .as_str()
        .ok_or_else(|| ref_err("id", "id 须为字符串"))?;
    let branch = req(&request, "branch")?
        .as_str()
        .ok_or_else(|| ref_err("branch", "branch 须为字符串"))?;
    let inputs = req(&request, "inputs")?;
    if id != ID_PG_MOEAD_IEPSILON {
        return Err(ref_err("id", format!("不支持的规范 ID：{id}")));
    }
    match branch {
        "directions_and_neighbors" => run_directions_and_neighbors(inputs),
        "bootstrap_and_memory" => run_bootstrap_and_memory(inputs, ctx),
        "replay_strict_dynamic" => run_replay_strict_dynamic(inputs, ctx),
        "replay_schedules_tiebreak_rescue" => run_replay_schedules_tiebreak_rescue(inputs, ctx),
        "free_search_multiseed" => run_free_search_multiseed(inputs, ctx),
        other => Err(ref_err("branch", format!("不支持的参考分支：{other}"))),
    }
}
