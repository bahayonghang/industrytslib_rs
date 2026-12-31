//! 纯 Rust 集成树内核单元测试（随机数、缺失路由、`missing_only`、加权、类别位图与拒收边界）。

use its_core::RunContext;

use super::boosting::{GradientBoosting, GradientBoostingParams};
use super::classic::{ClassicNode, ClassicTree, TREE_LEAF, TREE_UNDEFINED};
use super::forest::{Forest, ForestKind, ForestParams};
use super::hist::{HistGradientBoosting, HistParams};
use super::rng::Mt19937;
use super::{MISSING_X_ERROR, RAND_R_MAX};

#[test]
fn mt19937_matches_numpy_random_state_seeds() {
    let cases = [
        (
            17,
            [1265576559, 780729585, 131369103],
            (1265576559u64, 780729585u64),
        ),
        (
            31,
            [1228591826, 124517975, 1967548432],
            (1228591826u64, 124517975u64),
        ),
        (
            47,
            [487429255, 1510786950, 2037889351],
            (487429255u64, 3658270598u64),
        ),
        (
            73,
            [612848534, 1311334546, 165875630],
            (2760332182u64, 1311334546u64),
        ),
        (
            81,
            [1526513475, 2059794113, 1463934776],
            (1526513475u64, 2059794113u64),
        ),
        (
            101,
            [70431583, 225658379, 303514961],
            (2217915231u64, 2373142027u64),
        ),
    ];
    for (seed, i32_expected, u64_expected) in cases {
        let mut r1 = Mt19937::new(seed);
        let got = [
            r1.randint_i32(RAND_R_MAX).unwrap(),
            r1.randint_i32(RAND_R_MAX).unwrap(),
            r1.randint_i32(RAND_R_MAX).unwrap(),
        ];
        assert_eq!(got, i32_expected, "seed={seed}");
        let mut r2 = Mt19937::new(seed);
        let u0 = r2.randint_u64(u64::from(u32::MAX)).unwrap();
        let u1 = r2.randint_u64(u64::from(u32::MAX)).unwrap();
        assert_eq!((u0, u1), u64_expected, "seed={seed} u64");
    }
}

#[test]
fn weighted_bootstrap_does_not_double_weight_and_matches_choice() {
    let mut rng = Mt19937::new(1526513475);
    let weights = [1., 3., 2., 1., 2., 1., 3., 2., 1., 2., 1., 3., 2., 1., 2.];
    let picked = rng.choice_weighted(&weights, weights.len()).unwrap();
    assert_eq!(
        picked,
        vec![2, 1, 2, 6, 14, 10, 11, 9, 1, 7, 11, 6, 11, 1, 9]
    );

    let ctx = RunContext::new(1 << 20, None);
    let x = vec![0., 1., 3., 4., f64::NAN].repeat(3);
    let y = vec![0., 1., 8., 9., 1.].repeat(3);
    let rf = Forest::fit(
        &x,
        15,
        1,
        &y,
        1,
        Some(&weights),
        &ForestParams {
            kind: ForestKind::RandomForest,
            n_estimators: 3,
            max_depth: 1,
            max_features: 1,
            bootstrap: true,
            random_state: 81,
        },
        &ctx,
    )
    .unwrap();
    let tr = rf.trace(&x, 15, &ctx).unwrap();
    assert_eq!(tr.sample_indices[0], picked);
    assert_eq!(tr.trees[0].node_weights, vec![15.0, 12.0, 3.0]);
    assert_eq!(tr.trees[0].thresholds, vec![Some(2.0), None, None]);
}

#[test]
fn classic_best_splitter_emits_missing_only_split() {
    let ctx = RunContext::new(1 << 20, None);
    let x = vec![1.0, 1.0, f64::NAN, f64::NAN];
    let y = vec![0.0, 0.0, 10.0, 10.0];
    let gb = GradientBoosting::fit(
        &[0.0, 1.0, 2.0, 3.0],
        4,
        1,
        &y,
        1,
        None,
        &GradientBoostingParams {
            n_estimators: 1,
            learning_rate: 1.0,
            max_depth: 1,
            max_features: 1,
            random_state: 0,
        },
        &ctx,
    )
    .unwrap();
    let err = gb.predict(&[f64::NAN], 1, &ctx).unwrap_err();
    assert_eq!(err.reason, MISSING_X_ERROR);

    let rf = Forest::fit(
        &x,
        4,
        1,
        &y,
        1,
        None,
        &ForestParams {
            kind: ForestKind::RandomForest,
            n_estimators: 1,
            max_depth: 1,
            max_features: 1,
            bootstrap: false,
            random_state: 0,
        },
        &ctx,
    )
    .unwrap();
    let t = &rf.trees()[0];
    assert!(t.nodes()[0].missing_only);
    assert_eq!(t.thresholds()[0], None);
    assert!(!t.nodes()[0].missing_left);
    assert_eq!(t.apply_row(&[1.0]).unwrap(), 1);
    assert_eq!(t.apply_row(&[f32::NAN]).unwrap(), 2);
}

#[test]
fn boosting_and_hist_reject_multioutput_and_gb_rejects_missing() {
    let ctx = RunContext::new(1 << 20, None);
    let x = vec![0.0; 8 * 4];
    let y = vec![0.0; 8 * 2];
    let gb_err = GradientBoosting::fit(
        &x,
        8,
        4,
        &y,
        2,
        None,
        &GradientBoostingParams {
            n_estimators: 3,
            learning_rate: 0.25,
            max_depth: 2,
            max_features: 2,
            random_state: 17,
        },
        &ctx,
    )
    .unwrap_err();
    assert_eq!(
        gb_err.reason,
        "ValueError: y should be a 1d array, got an array of shape (8, 2) instead."
    );

    let h_err = HistGradientBoosting::fit(
        &x,
        8,
        4,
        &y,
        2,
        None,
        None,
        &HistParams {
            max_iter: 3,
            learning_rate: 0.25,
            max_depth: 2,
            min_samples_leaf: 2,
            max_bins: 8,
            categorical_features: vec![],
            early_stopping: false,
            n_iter_no_change: 10,
            tol: 1e-7,
            random_state: 17,
        },
        &ctx,
    )
    .unwrap_err();
    assert_eq!(h_err.reason, gb_err.reason);

    let mx_err = GradientBoosting::fit(
        &[0.0, 1.0, f64::NAN, 3.0],
        4,
        1,
        &[0.0, 1.0, 4.0, 9.0],
        1,
        None,
        &GradientBoostingParams {
            n_estimators: 3,
            learning_rate: 0.25,
            max_depth: 2,
            max_features: 2,
            random_state: 17,
        },
        &ctx,
    )
    .unwrap_err();
    assert_eq!(mx_err.reason, MISSING_X_ERROR);
}

#[test]
fn hist_categorical_bitset_and_unseen_route_as_missing() {
    let ctx = RunContext::new(1 << 20, None);
    let cats = vec![10.0, 20.0, 30.0, 40.0, f64::NAN];
    let x = cats.repeat(12);
    let y = vec![0.0, 9.0, 0.0, 9.0, 0.0].repeat(12);
    let model = HistGradientBoosting::fit(
        &x,
        60,
        1,
        &y,
        1,
        None,
        None,
        &HistParams {
            max_iter: 3,
            learning_rate: 0.25,
            max_depth: 1,
            min_samples_leaf: 2,
            max_bins: 8,
            categorical_features: vec![0],
            early_stopping: false,
            n_iter_no_change: 10,
            tol: 1e-7,
            random_state: 17,
        },
        &ctx,
    )
    .unwrap();
    let probes = vec![10.0, 20.0, 30.0, 40.0, f64::NAN, 50.0];
    let tr = model.trace(&probes, 6, &[], None, &ctx).unwrap();
    assert_eq!(tr.categories, Some(vec![vec![10.0, 20.0, 30.0, 40.0]]));
    assert_eq!(tr.left_cat_bitsets.unwrap()[0][0][0], 0b1010);
    assert_eq!(tr.trees[0].leaves, vec![2, 1, 2, 1, 2, 2]);
    assert_eq!(tr.prediction[5], tr.prediction[4]);
    assert!(tr.prediction[1] > tr.prediction[0]);
}

#[test]
fn classic_tree_from_parts_rejects_invalid_structure() {
    let ctx = RunContext::new(1 << 20, None);
    let nodes = vec![ClassicNode {
        feature: TREE_UNDEFINED,
        left: TREE_LEAF,
        right: TREE_LEAF,
        count: 1,
        missing_left: false,
        missing_only: true,
    }];
    let err = ClassicTree::from_parts(
        1,
        1,
        nodes,
        vec![None],
        vec![vec![0.0]],
        vec![1.0],
        vec![],
        None,
        &ctx,
    )
    .unwrap_err();
    assert_eq!(err.code, "invalid_ensemble");
}
