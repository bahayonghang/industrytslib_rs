#![cfg(feature = "project")]

use its_core::RunContext;
use its_models::ridge::{RidgeModel, RidgePlan, Solver, Standardize, Structure};
use its_runtime::project::Search;
use serde_json::{Value, json};

fn context() -> RunContext {
    RunContext::new(4 << 20, None)
}

// 标准化空间的设计矩阵为 I，α=1 且无截距，故四列输出的系数各为标签列的一半。
// 目标列与输入列倒序，其它三个输出都不代表所选步的质量。
fn fitted(quality: [f64; 4]) -> RidgeModel {
    fitted_with_role(quality, "candidate:valve")
}

fn fitted_with_role(quality: [f64; 4], column: &str) -> RidgeModel {
    let ctx = context();
    let standardize = Standardize {
        fit_range: [0, 4],
        mean: vec![10., 100.],
        scale: vec![2., 5.],
    };
    let structure = Structure {
        seq_len: 2,
        pred_len: 2,
        target_columns: vec!["quality".into(), column.into()],
        alpha: 1.,
        fit_intercept: false,
        solver: Solver::Svd,
    };
    let plan = RidgePlan::new(
        vec![column.into(), "quality".into()],
        structure,
        standardize.into_fitted(&ctx).unwrap(),
        &ctx,
    )
    .unwrap();
    let design = [
        [1., 0., 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 1., 0.],
        [0., 0., 0., 1.],
    ];
    let labels = quality.map(|y| [20., -4., y, 8.]);
    plan.fit(design.as_flattened(), labels.as_flattened(), &ctx)
        .unwrap()
}

fn search() -> Search {
    Search {
        feature: "valve".into(),
        window: vec![vec![12., 95.], vec![11., 110.]],
        target: "quality".into(),
        step: 1,
        lower: 8.,
        upper: 12.,
        limit: 143.,
        aim: 136.,
        tolerance: 12.,
        population: 8,
        budget: 16,
        seed: 42,
    }
}

fn close(actual: &Value, expected: f64) {
    assert!(
        (actual.as_f64().unwrap() - expected).abs() < 1e-10,
        "{actual} != {expected}"
    );
}

#[test]
fn one_prediction_per_generation_scores_only_the_selected_raw_feature() {
    let model = fitted([2., 4., 6., 8.]);
    let ctx = context();
    let request = search();
    let result = request.run(&model, &ctx).unwrap();
    let receipt = serde_json::to_value(&result).unwrap();
    assert!(ctx.used_bytes() > 0);
    drop(result);
    assert_eq!(ctx.used_bytes(), 0);
    assert_eq!(receipt["stop"], "budget");
    assert_eq!(receipt["issued"], 16);
    assert_eq!(receipt["committed"], 16);
    assert_eq!(receipt["prediction_calls"], 2);
    assert_eq!(receipt["prediction_rows"], 16);
    let events = receipt["events"].as_array().unwrap();
    assert_eq!(events.len(), 16);
    for (i, event) in events.iter().enumerate() {
        let stage = if i < 8 { "initial" } else { "offspring" };
        assert_eq!(
            event["id"],
            json!({"stage": stage, "batch": i / 8, "row": i % 8})
        );
        let x = event["x"].as_f64().unwrap();
        assert!((8. ..=12.).contains(&x));
        // 选中响应为 100 + 5 × (1 - 2 + 3 × (x - 10)/2 + 8)。
        let y = 60. + 7.5 * x;
        close(&event["y"], y);
        close(&event["f"][0], y);
        close(&event["f"][1], (x - 11.).powi(2));
        close(&event["g"][0], y - 143.);
        close(&event["h"][0], y - 136.);
        close(
            &event["cv"],
            (124. - y).max(0.) + (y - 143.).max(0.) + (y - 148.).max(0.),
        );
        assert_eq!(event["feasible"], (124. ..=143.).contains(&y));
    }
    assert!(events.iter().any(|e| e["y"] != events[0]["y"]));
    assert_eq!(receipt["snapshots"].as_array().unwrap().len(), 2);
    assert_eq!(receipt["population"], receipt["snapshots"][1]["survivors"]);
    assert_eq!(receipt["population"].as_array().unwrap().len(), 8);
    let archive = receipt["archive"].as_array().unwrap();
    assert!(!archive.is_empty());
    for id in archive {
        let event = events.iter().find(|e| e["id"] == *id).unwrap();
        assert_eq!(event["feasible"], true);
    }
    let repeated = request.run(&model, &ctx).unwrap();
    assert_eq!(receipt, serde_json::to_value(repeated).unwrap());
}

#[test]
fn reply_space_is_required_before_testing_response_sensitivity() {
    let request = Search {
        budget: 8,
        ..search()
    };
    let insensitive = fitted([0.; 4]);
    let probe = context();
    let err = request.run(&insensitive, &probe).unwrap_err();
    assert_eq!(err.code, "candidate_insensitive");
    let exact = RunContext::new(probe.peak_bytes(), None);
    let result = request.run(&fitted([2., 4., 6., 8.]), &exact).unwrap();
    assert_eq!(serde_json::to_value(&result).unwrap()["prediction_rows"], 8);
    drop(result);
    assert_eq!(exact.used_bytes(), 0);
    let short = RunContext::new(probe.peak_bytes() - 1, None);
    assert_eq!(
        request.run(&insensitive, &short).unwrap_err().code,
        "resource_exhausted"
    );
    assert_eq!(short.used_bytes(), 0);
}

#[test]
fn unrelated_outputs_or_history_alone_cannot_establish_candidate_response() {
    // 相同的非零系数不能让历史观测列获得动作角色。
    let historical = fitted_with_role([2., 4., 6., 8.], "valve");
    let error = search().run(&historical, &context()).unwrap_err();
    assert_eq!(
        (error.code, error.field.as_str()),
        ("invalid_search", "search.feature")
    );
    for labels in [[0.; 4], [2., 4., 0., 8.]] {
        let ctx = context();
        let error = search().run(&fitted(labels), &ctx).unwrap_err();
        assert_eq!(error.code, "candidate_insensitive");
        assert_eq!(ctx.used_bytes(), 0);
    }
}

#[test]
fn invalid_coordinates_and_even_an_overwritten_nonfinite_value_are_rejected() {
    let model = fitted([2., 4., 6., 8.]);
    let ctx = context();
    let reject = |request: Search, field: &str| {
        let err = request.run(&model, &ctx).unwrap_err();
        assert_eq!((err.code, err.field.as_str()), ("invalid_search", field));
        assert_eq!(ctx.used_bytes(), 0);
    };
    reject(
        Search {
            feature: "missing".into(),
            ..search()
        },
        "search.feature",
    );
    reject(
        Search {
            target: "missing".into(),
            ..search()
        },
        "search.target",
    );
    reject(
        Search {
            step: 2,
            ..search()
        },
        "search.step",
    );
    reject(
        Search {
            lower: 12.,
            ..search()
        },
        "search.lower",
    );
    reject(
        Search {
            population: 1,
            ..search()
        },
        "search.population",
    );
    reject(
        Search {
            tolerance: -1.,
            ..search()
        },
        "search.tolerance",
    );
    for window in [vec![vec![1., 2.]], vec![vec![1.], vec![2., 3.]]] {
        reject(Search { window, ..search() }, "search.window");
    }
    reject(
        Search {
            window: vec![vec![1., 2.], vec![f64::NAN, 3.]],
            ..search()
        },
        "search.window[1][0]",
    );
}

#[test]
fn rejected_budget_cancel_timeout_and_quota_release_all_request_memory() {
    let model = fitted([2., 4., 6., 8.]);
    let reject = |request: Search, ctx: RunContext, code: &str| {
        let err = request.run(&model, &ctx).unwrap_err();
        assert_eq!(err.code, code);
        assert_eq!(ctx.used_bytes(), 0);
    };
    for budget in [7, 15] {
        reject(Search { budget, ..search() }, context(), "budget");
    }
    let cancelled = context();
    cancelled.cancel();
    reject(search(), cancelled, "cancelled");
    let expired = RunContext::new(4 << 20, Some(std::time::Instant::now()));
    reject(search(), expired, "deadline_exceeded");
    let limited = RunContext::new(model.borrowed_bytes(&context()).unwrap(), None);
    reject(search(), limited, "resource_exhausted");
}

#[test]
fn impossible_limit_preserves_diagnostics_but_no_feasible_archive() {
    let model = fitted([2., 4., 6., 8.]);
    let request = Search {
        limit: 0.,
        ..search()
    };
    let receipt = serde_json::to_value(request.run(&model, &context()).unwrap()).unwrap();
    assert_eq!(receipt["no_solution"], true);
    assert_eq!(receipt["archive"], json!([]));
    assert_eq!(receipt["final_front"], json!([]));
    assert!(!receipt["infeasible"].as_array().unwrap().is_empty());
    assert_eq!(receipt["committed"], 16);
}
