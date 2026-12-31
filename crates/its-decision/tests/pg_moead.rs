#![cfg(feature = "pg-moead")]

use std::time::{Duration, Instant};

use its_core::RunContext;
use its_decision::parameterization::{
    ParameterizationConfig, build_parameter_bounds_with_history_band,
};
use its_decision::pg_moead::directions::{build_neighbor_index, build_uniform_truncated};
use its_decision::pg_moead::engine::{
    CurveEvaluation, PGMOEADIEpsilonConfig, PGMOEADIEpsilonSearchEngine, SearchOutcomeStatus,
    hypervolume_3d,
};
use its_decision::pg_moead::reference::run_reference_json;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

fn synthetic_30() -> Value {
    let text = include_str!("../../../evidence/references/30.json");
    serde_json::from_str(text).expect("valid 30.json")
}

#[test]
fn rejects_invalid_config_and_direction_params() {
    let param = ParameterizationConfig::nurbs_search_defaults(6, 3, 2, 2, 1);
    let mut cfg = PGMOEADIEpsilonConfig::default();
    cfg.prob_neighbor_mating = f64::NAN;
    assert!(PGMOEADIEpsilonSearchEngine::new(param.clone(), cfg).is_err());

    let mut cfg2 = PGMOEADIEpsilonConfig::default();
    cfg2.objective_count = 3;
    cfg2.preference_weights = vec![1.0, 2.0];
    assert!(PGMOEADIEpsilonSearchEngine::new(param.clone(), cfg2).is_err());

    assert!(build_uniform_truncated(1, 4).is_err());
    let u = build_uniform_truncated(3, 6).unwrap();
    assert_eq!(
        u,
        vec![
            vec![0.0, 0.0, 1.0],
            vec![0.0, 0.5, 0.5],
            vec![0.0, 1.0, 0.0],
            vec![0.5, 0.0, 0.5],
            vec![0.5, 0.5, 0.0],
            vec![1.0, 0.0, 0.0],
        ]
    );
    let nb = build_neighbor_index(&u, 2);
    assert_eq!(nb.len(), 6);
    assert_eq!(nb[0].len(), 2);
    assert_eq!(nb[0][0], 0);
}

#[test]
fn distinguishes_completed_no_acceptable_cancelled_and_timed_out() {
    let param = ParameterizationConfig::nurbs_search_defaults(6, 3, 2, 2, 1);
    let mut cfg = PGMOEADIEpsilonConfig::default();
    cfg.population_size = 6;
    cfg.generation_count = 3;
    cfg.n_neighbors = 2;
    cfg.rescue_trials = 2;
    cfg.enable_rescue_search = true;
    cfg.bootstrap_counts_toward_generation_budget = true;
    cfg.record_population_snapshots = true;
    cfg.reference_direction_method = "energy".to_owned();
    let engine = PGMOEADIEpsilonSearchEngine::new(param.clone(), cfg).unwrap();

    let current = [0.0, 0.0];
    let lower = [-1.0, -1.0];
    let upper = [1.0, 1.0];

    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let ok = engine
        .search(
            &current,
            &lower,
            &upper,
            None,
            None,
            &[],
            0,
            None,
            &mut rng,
            &RunContext::new(16 << 20, None),
            |_c, _d| CurveEvaluation {
                objectives: vec![0.1, 0.2, 0.3],
                cv: 0.0,
                feasible: true,
                acceptable: true,
                deployable: true,
                stability_soft_cost: None,
            },
        )
        .unwrap();
    assert_eq!(ok.outcome, SearchOutcomeStatus::Completed);

    let mut rng2 = ChaCha8Rng::seed_from_u64(7);
    let fallback = engine
        .search(
            &current,
            &lower,
            &upper,
            None,
            None,
            &[],
            0,
            None,
            &mut rng2,
            &RunContext::new(16 << 20, None),
            |_c, _d| CurveEvaluation {
                objectives: vec![0.5, 0.5, 0.5],
                cv: 0.4,
                feasible: false,
                acceptable: false,
                deployable: false,
                stability_soft_cost: None,
            },
        )
        .unwrap();
    assert_eq!(fallback.outcome, SearchOutcomeStatus::NoAcceptableFallback);
    assert_eq!(fallback.archive.len(), 6 * 3 + 2);

    let cancelled_ctx = RunContext::new(16 << 20, None);
    cancelled_ctx.cancel();
    let mut rng3 = ChaCha8Rng::seed_from_u64(7);
    let cancelled = engine
        .search(
            &current,
            &lower,
            &upper,
            None,
            None,
            &[],
            0,
            None,
            &mut rng3,
            &cancelled_ctx,
            |_c, _d| CurveEvaluation {
                objectives: vec![0.1, 0.1, 0.1],
                cv: 0.0,
                feasible: true,
                acceptable: true,
                deployable: true,
                stability_soft_cost: None,
            },
        )
        .unwrap();
    assert_eq!(cancelled.outcome, SearchOutcomeStatus::Cancelled);

    let past = Instant::now() - Duration::from_secs(1);
    let timed_ctx = RunContext::new(16 << 20, Some(past));
    let mut rng4 = ChaCha8Rng::seed_from_u64(7);
    let timed = engine
        .search(
            &current,
            &lower,
            &upper,
            None,
            None,
            &[],
            0,
            None,
            &mut rng4,
            &timed_ctx,
            |_c, _d| CurveEvaluation {
                objectives: vec![0.1, 0.1, 0.1],
                cv: 0.0,
                feasible: true,
                acceptable: true,
                deployable: true,
                stability_soft_cost: None,
            },
        )
        .unwrap();
    assert_eq!(timed.outcome, SearchOutcomeStatus::TimedOut);

    let hv = hypervolume_3d(&[[0.5, 0.5, 0.5]], [2.0, 2.0, 2.0]);
    assert!((hv - 3.375).abs() < 1e-12);
    let (lo, hi) = build_parameter_bounds_with_history_band(
        its_decision::parameterization::BasisKind::Nurbs,
        &param,
        &current,
        &lower,
        &upper,
        Some(&[0.5, 0.4]),
    )
    .unwrap();
    assert_eq!(lo.len(), 10);
    assert_eq!(hi.len(), 10);
}

#[test]
fn replays_all_five_synthetic_branches() {
    let items = &synthetic_30()["items"]["direct:search:pg_moead_iepsilon"];
    let ctx = RunContext::new(16 << 20, None);
    for branch in [
        "directions_and_neighbors",
        "bootstrap_and_memory",
        "replay_strict_dynamic",
        "replay_schedules_tiebreak_rescue",
        "free_search_multiseed",
    ] {
        let req = serde_json::json!({
            "id": "direct:search:pg_moead_iepsilon",
            "scenario": "synthetic",
            "branch": branch,
            "inputs": items[branch]["inputs"],
        });
        let out = run_reference_json(&req.to_string(), &ctx).unwrap();
        if branch == "replay_schedules_tiebreak_rescue" {
            assert_eq!(out["tiebreak_count"], 24);
            assert_eq!(out["rescue_triggered_count"], 3);
        } else if branch == "free_search_multiseed" {
            assert_eq!(out["free_runs"].as_array().unwrap().len(), 5);
            for r in out["free_runs"].as_array().unwrap() {
                assert_eq!(r["evaluations"], 32);
            }
        }
    }
}
