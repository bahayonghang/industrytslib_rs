#![cfg(feature = "monitoring")]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use its_core::{Error, RunContext};
use its_models::ridge::Solver;
use its_runtime::monitoring::{
    AffinePackage, Bounds, ConsumerConfig, ConsumerInput, ConsumerParameters, DelayedLabel,
    DriftInput, EventsInput, ExtensionDescriptor, ExtensionRegistry, ExtensionRole, Fold,
    LabelDelivery, LinearModel, Metric, MetricReport, Model, MonitoringEvent, RegistrationItem,
    RegistrationStatus, RequiredCapabilities, RollingInput, Source, TrainingStrategy, run_consumer,
    run_drift, run_events, run_rolling, two_sample_ks,
};

fn assert_close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected}, got {actual} (diff = {})",
        (actual - expected).abs()
    );
}

#[test]
fn rolling_alternating_series_is_invariant_to_test_perturbation() {
    let values: Vec<f64> = (0..32).flat_map(|_| [0.0, 2.0]).collect();
    let mut changed = values.clone();
    for v in &mut changed[56..] {
        *v += 1000.0;
    }
    let make_input = |vals| RollingInput {
        values: vals,
        lag: 1,
        folds: [32, 40, 48]
            .into_iter()
            .map(|end| Fold {
                train: [1, end],
                validation: [end, end + 8],
            })
            .collect(),
        test: [56, 64],
        scaler: "StandardScaler".into(),
        model: "Ridge".into(),
        alpha: vec![1.0, 16.0, 64.0],
        solver: Solver::Svd,
        fit_intercept: true,
        objective: "min_mean_fold_mae".into(),
        tie_break: "first".into(),
        fit_budget: 9,
        test_model: "last_fold_winner".into(),
    };

    let ctx = RunContext::new(1 << 22, None);
    let base = run_rolling(&make_input(values), &ctx).unwrap();
    let perturbed = run_rolling(&make_input(changed), &ctx).unwrap();
    assert_eq!(ctx.used_bytes(), 0);

    assert_eq!(base.winner, 0);
    assert_eq!(base.fits_used, 9);
    assert_eq!(base.validation_rows, 72);
    for (i, n) in [31.0_f64, 39.0, 47.0].into_iter().enumerate() {
        assert_close(base.mean[i], 1.0 - 1.0 / n, 1e-12);
        assert_close(base.scale[i], (1.0 - 1.0 / (n * n)).sqrt(), 1e-12);
        assert_close(base.intercept[i][0], 1.0 + 1.0 / n, 1e-12);
        assert_close(base.fold_mae[i][0], 1.0 / (n + 1.0), 1e-12);
        assert_close(
            base.fold_rmse[i][0],
            (1.0 + 1.0 / (n * n)).sqrt() / (n + 1.0),
            1e-12,
        );
    }

    assert_eq!(base.mean, perturbed.mean);
    assert_eq!(base.scale, perturbed.scale);
    assert_eq!(base.coefficient, perturbed.coefficient);
    assert_eq!(base.intercept, perturbed.intercept);
    assert_eq!(base.fold_mae, perturbed.fold_mae);
    assert_eq!(base.fold_rmse, perturbed.fold_rmse);
    assert_eq!(base.validation_prediction, perturbed.validation_prediction);
    assert_eq!(base.score, perturbed.score);
    assert_eq!(base.winner, perturbed.winner);
    assert_eq!(base.fits_used, perturbed.fits_used);
    assert_ne!(base.test_mae, perturbed.test_mae);
    // 第一个测试点的滞后特征仍在索引 55，未受 [56, 64) 扰动影响。
    assert_eq!(base.test_prediction[0], perturbed.test_prediction[0]);
}

#[test]
fn rolling_rejects_budget_overflow_and_fold_leakage() {
    let values: Vec<f64> = (0..64).map(|i| i as f64 * 0.25).collect();
    let over_budget = RollingInput {
        values: values.clone(),
        lag: 1,
        folds: vec![Fold {
            train: [1, 32],
            validation: [32, 40],
        }],
        test: [56, 64],
        scaler: "StandardScaler".into(),
        model: "Ridge".into(),
        alpha: vec![1.0, 16.0, 64.0],
        solver: Solver::Svd,
        fit_intercept: true,
        objective: "min_mean_fold_mae".into(),
        tie_break: "first".into(),
        fit_budget: 2,
        test_model: "last_fold_winner".into(),
    };
    let ctx = RunContext::new(1 << 22, None);
    assert_eq!(
        run_rolling(&over_budget, &ctx).unwrap_err().field,
        "fit_budget"
    );

    let mut leaky = over_budget.clone();
    leaky.fit_budget = 9;
    leaky.folds = vec![Fold {
        train: [1, 35],
        validation: [32, 40],
    }];
    assert!(run_rolling(&leaky, &ctx).is_err());

    let mut test_overlap = over_budget;
    test_overlap.fit_budget = 9;
    test_overlap.test = [39, 64];
    assert!(run_rolling(&test_overlap, &ctx).is_err());
    assert_eq!(ctx.used_bytes(), 0);
}

#[test]
fn events_tracks_revisions_without_rewriting_predictions() {
    let mut models = BTreeMap::new();
    models.insert(
        "v1".into(),
        LinearModel {
            weights: vec![2.0, -1.0],
            bias: 7.0,
        },
    );
    models.insert(
        "v2".into(),
        LinearModel {
            weights: vec![1.0, -2.0],
            bias: 4.0,
        },
    );
    let input = EventsInput {
        models,
        columns: vec!["flow".into(), "load".into()],
        events: vec![
            MonitoringEvent {
                version: "v1".into(),
                event: "a".into(),
                minute: 10,
                x: vec![2.0, 1.0],
            },
            MonitoringEvent {
                version: "v2".into(),
                event: "a".into(),
                minute: 10,
                x: vec![2.0, 1.0],
            },
            MonitoringEvent {
                version: "v1".into(),
                event: "b".into(),
                minute: 11,
                x: vec![3.0, 1.0],
            },
            MonitoringEvent {
                version: "v2".into(),
                event: "b".into(),
                minute: 11,
                x: vec![1.0, 1.0],
            },
            MonitoringEvent {
                version: "v1".into(),
                event: "c".into(),
                minute: 12,
                x: vec![1.0, 2.0],
            },
        ],
        labels: vec![
            DelayedLabel {
                version: "v1".into(),
                event: "b".into(),
                revision: 1,
                available: 15,
                value: 10.0,
            },
            DelayedLabel {
                version: "v2".into(),
                event: "a".into(),
                revision: 1,
                available: 16,
                value: 7.0,
            },
            DelayedLabel {
                version: "v1".into(),
                event: "a".into(),
                revision: 1,
                available: 17,
                value: 6.0,
            },
            DelayedLabel {
                version: "v1".into(),
                event: "a".into(),
                revision: 2,
                available: 19,
                value: 9.0,
            },
            DelayedLabel {
                version: "v2".into(),
                event: "b".into(),
                revision: 1,
                available: 22,
                value: 2.0,
            },
        ],
        deliveries: [0, 1, 2, 2, 3, 3, 2, 4]
            .into_iter()
            .enumerate()
            .map(|(offset, label_index)| LabelDelivery {
                minute: 15 + offset as i64,
                label_index,
            })
            .collect(),
        bounds: Bounds {
            min: 4.0,
            max: 10.0,
            unit: "kPa".into(),
            role: "decision_hard".into(),
            residual_order: vec!["min_minus_prediction".into(), "prediction_minus_max".into()],
        },
    };

    let out = run_events(&input).unwrap();
    assert_eq!(
        out.contributions,
        vec![
            vec![4.0, -1.0],
            vec![2.0, -2.0],
            vec![6.0, -1.0],
            vec![1.0, -2.0],
            vec![2.0, -2.0],
        ]
    );
    assert_eq!(out.prediction, vec![10.0, 4.0, 12.0, 3.0, 7.0]);
    assert_eq!(out.final_prediction, out.prediction);
    assert_eq!(
        out.residual,
        vec![
            [-6.0, 0.0],
            [0.0, -6.0],
            [-8.0, 2.0],
            [1.0, -7.0],
            [-3.0, -3.0],
        ]
    );
    assert_eq!(out.feasible, vec![true, true, false, false, true]);
    assert_eq!(
        out.reason,
        vec![
            "within_bounds",
            "within_bounds",
            "above_max",
            "below_min",
            "within_bounds",
        ]
    );
    assert_eq!(out.residual_unit, "kPa");
    assert_eq!(
        out.actions,
        vec![
            "accepted",
            "accepted",
            "accepted",
            "duplicate",
            "revised",
            "duplicate",
            "stale",
            "accepted",
        ]
    );
    assert_eq!(
        out.active_revisions,
        vec![Some(2), Some(1), Some(1), Some(1), None]
    );
    assert_eq!(out.mae[0], BTreeMap::new());
    assert_eq!(out.mae[1].get("v1"), Some(&2.0));
    assert_eq!(out.mae[2].get("v2"), Some(&3.0));
    assert_eq!(out.mae[3].get("v1"), Some(&3.0));
    assert_eq!(out.mae[5].get("v1"), Some(&1.5));
    assert_eq!(out.mae[8].get("v2"), Some(&2.0));
    assert_close(out.rmse[4]["v1"], 10.0_f64.sqrt(), 1e-12);
    assert_close(out.rmse[8]["v1"], 2.5_f64.sqrt(), 1e-12);
    assert_close(out.rmse[8]["v2"], 5.0_f64.sqrt(), 1e-12);

    let mut premature = input;
    premature.deliveries[2].minute = 16; // 早于 available = 17
    assert_eq!(run_events(&premature).unwrap_err().field, "deliveries");
}

#[test]
fn drift_uses_ks_statistic_with_strict_threshold() {
    let input = DriftInput {
        version: "v1".into(),
        column: "load".into(),
        statistic: "two_sample_ks".into(),
        reference: vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        windows: vec![
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            vec![0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ],
        threshold: 0.25,
        comparison: "gt".into(),
    };
    let out = run_drift(&input).unwrap();
    assert_eq!(out.ks, vec![0.125, 0.25, 0.375]);
    assert_eq!(out.drifted, vec![false, false, true]);

    // 不等长含重复值样本应等于经验分布上确界距离。
    assert_close(
        two_sample_ks(&[1.0, 2.0, 2.0, 3.0], &[2.0, 3.0, 3.0, 4.0, 5.0]).unwrap(),
        0.55,
        1e-12,
    );
    // 验证 -0.0 与 +0.0 按数学 <= 等价处理，且空输入报错。
    assert_eq!(two_sample_ks(&[-0.0, 0.0], &[0.0, 1.0]).unwrap(), 0.5);
    assert!(two_sample_ks(&[], &[1.0]).is_err());

    assert!(
        run_drift(&DriftInput {
            comparison: "gte".into(),
            ..input
        })
        .is_err()
    );
}

struct VendorSource {
    id: &'static str,
    rows: Vec<[f64; 2]>,
    scanned: Arc<AtomicBool>,
}

impl Source for VendorSource {
    fn descriptor(&self) -> ExtensionDescriptor {
        ExtensionDescriptor {
            role: ExtensionRole::Source,
            id: self.id.into(),
            capabilities: vec!["scan".into()],
        }
    }

    fn scan(&self) -> Result<Vec<[f64; 2]>, Error> {
        self.scanned.store(true, Ordering::SeqCst);
        Ok(self.rows.clone())
    }
}

struct VendorModel {
    id: &'static str,
    capabilities: Vec<String>,
}

impl Model for VendorModel {
    fn descriptor(&self) -> ExtensionDescriptor {
        ExtensionDescriptor {
            role: ExtensionRole::Model,
            id: self.id.into(),
            capabilities: self.capabilities.clone(),
        }
    }

    fn predict(&self, params: &ConsumerParameters, rows: &[[f64; 2]]) -> Result<Vec<f64>, Error> {
        Ok(rows
            .iter()
            .map(|&[x, _]| params.slope * x + params.bias)
            .collect())
    }

    fn save_package(&self, version: u32, params: &ConsumerParameters) -> Result<String, Error> {
        let pkg = AffinePackage {
            version,
            model: self.id.into(),
            parameters: params.clone(),
        };
        serde_json::to_string(&pkg)
            .map_err(|e| Error::new("encode", "package", self.id, e.to_string()))
    }

    fn reload_package(
        &self,
        expected_version: u32,
        package_json: &str,
    ) -> Result<ConsumerParameters, Error> {
        let pkg: AffinePackage = serde_json::from_str(package_json)
            .map_err(|e| Error::new("decode", "package", self.id, e.to_string()))?;
        if pkg.version != expected_version || pkg.model != self.id {
            return Err(Error::new(
                "invalid_package",
                "version",
                self.id,
                "包身份不匹配",
            ));
        }
        Ok(pkg.parameters)
    }
}

struct VendorOls {
    id: &'static str,
}

impl TrainingStrategy for VendorOls {
    fn descriptor(&self) -> ExtensionDescriptor {
        ExtensionDescriptor {
            role: ExtensionRole::Strategy,
            id: self.id.into(),
            capabilities: vec!["fit".into()],
        }
    }

    fn fit(&self, train_rows: &[[f64; 2]]) -> Result<ConsumerParameters, Error> {
        let n = train_rows.len() as f64;
        let x_mean = train_rows.iter().map(|r| r[0]).sum::<f64>() / n;
        let y_mean = train_rows.iter().map(|r| r[1]).sum::<f64>() / n;
        let num = train_rows
            .iter()
            .map(|r| (r[0] - x_mean) * r[1])
            .sum::<f64>();
        let den = train_rows
            .iter()
            .map(|r| (r[0] - x_mean).powi(2))
            .sum::<f64>();
        let slope = num / den;
        Ok(ConsumerParameters {
            slope,
            bias: y_mean - slope * x_mean,
        })
    }
}

struct VendorSignedBias {
    id: &'static str,
}

impl Metric for VendorSignedBias {
    fn descriptor(&self) -> ExtensionDescriptor {
        ExtensionDescriptor {
            role: ExtensionRole::Metric,
            id: self.id.into(),
            capabilities: vec!["evaluate".into()],
        }
    }

    fn evaluate(&self, predictions: &[f64], test_rows: &[[f64; 2]]) -> Result<MetricReport, Error> {
        let error: Vec<f64> = predictions
            .iter()
            .zip(test_rows)
            .map(|(&p, &[_, y])| p - y)
            .collect();
        let n = error.len() as f64;
        Ok(MetricReport {
            mean_signed_error: error.iter().sum::<f64>() / n,
            test_mae: error.iter().map(|e| e.abs()).sum::<f64>() / n,
            test_rmse: (error.iter().map(|e| e * e).sum::<f64>() / n).sqrt(),
            error,
        })
    }
}

#[test]
fn third_party_extensions_register_enforce_gates_and_run_offline() {
    let config = ConsumerConfig {
        source: "vendor.acme:source:rows".into(),
        model: "vendor.acme:model:affine".into(),
        strategy: "vendor.acme:strategy:ols".into(),
        metric: "vendor.acme:metric:signed_bias".into(),
    };
    let required = RequiredCapabilities {
        source: vec!["scan".into()],
        model: vec!["predict".into(), "reload".into()],
        strategy: vec!["fit".into()],
        metric: vec!["evaluate".into()],
    };
    let rows = vec![
        [1.0, 4.0],
        [2.0, 4.0],
        [3.0, 6.0],
        [4.0, 10.0],
        [5.0, 10.0],
        [6.0, 15.0],
        [7.0, 11.0],
    ];

    // 1. 重复 ID 拒绝
    let mut dup_reg = ExtensionRegistry::new();
    let flag = Arc::new(AtomicBool::new(false));
    dup_reg
        .register_model(VendorModel {
            id: "vendor.acme:model:affine",
            capabilities: vec!["predict".into(), "reload".into()],
        })
        .unwrap();
    let dup_err = dup_reg
        .register_model(VendorModel {
            id: "vendor.acme:model:affine",
            capabilities: vec!["predict".into(), "reload".into()],
        })
        .unwrap_err();
    assert_eq!(dup_err.code, "duplicate_id");

    // 2. 缺能力拒绝发生在调用 Source::scan 之前
    let mut missing_reg = ExtensionRegistry::new();
    missing_reg
        .register_source(VendorSource {
            id: "vendor.acme:source:rows",
            rows: rows.clone(),
            scanned: Arc::clone(&flag),
        })
        .unwrap();
    missing_reg
        .register_model(VendorModel {
            id: "vendor.acme:model:affine",
            capabilities: vec!["predict".into()],
        })
        .unwrap();
    missing_reg
        .register_strategy(VendorOls {
            id: "vendor.acme:strategy:ols",
        })
        .unwrap();
    missing_reg
        .register_metric(VendorSignedBias {
            id: "vendor.acme:metric:signed_bias",
        })
        .unwrap();
    let cap_err = missing_reg
        .resolve_and_run(&config, &required, 1, [0, 4], [4, 7])
        .unwrap_err();
    assert_eq!(cap_err.code, "missing_capability");
    assert!(!flag.load(Ordering::SeqCst), "能力门禁失败前不应扫描数据源");

    // 3. 四类第三方扩展完整注册、闭式拟合、保存重载与评估
    let mut ok_reg = ExtensionRegistry::new();
    ok_reg
        .register_source(VendorSource {
            id: "vendor.acme:source:rows",
            rows,
            scanned: Arc::clone(&flag),
        })
        .unwrap();
    ok_reg
        .register_model(VendorModel {
            id: "vendor.acme:model:affine",
            capabilities: vec!["predict".into(), "reload".into()],
        })
        .unwrap();
    ok_reg
        .register_strategy(VendorOls {
            id: "vendor.acme:strategy:ols",
        })
        .unwrap();
    ok_reg
        .register_metric(VendorSignedBias {
            id: "vendor.acme:metric:signed_bias",
        })
        .unwrap();
    let exec = ok_reg
        .resolve_and_run(&config, &required, 1, [0, 4], [4, 7])
        .unwrap();
    assert!(flag.load(Ordering::SeqCst));
    assert_eq!(
        exec.parameters,
        ConsumerParameters {
            slope: 2.0,
            bias: 1.0
        }
    );
    assert_eq!(exec.prediction, vec![11.0, 13.0, 15.0]);
    assert_eq!(exec.reloaded_prediction, vec![11.0, 13.0, 15.0]);
    assert_eq!(exec.error, vec![1.0, -2.0, 4.0]);
    assert_eq!(exec.mean_signed_error, 1.0);
    assert_close(exec.test_mae, 7.0 / 3.0, 1e-12);
    assert_close(exec.test_rmse, 7.0_f64.sqrt(), 1e-12);

    // 4. 包落盘保存与重载（离线独立路径）
    let dir = tempfile::tempdir().unwrap();
    let pkg_path = dir.path().join("affine.json");
    let pkg = AffinePackage {
        version: 1,
        model: "vendor.acme:model:affine".into(),
        parameters: exec.parameters,
    };
    pkg.save_to_path(&pkg_path).unwrap();
    let reloaded = AffinePackage::reload_from_path(&pkg_path, 1).unwrap();
    assert_eq!(reloaded, pkg);
    assert!(AffinePackage::reload_from_path(&pkg_path, 2).is_err());
}

#[test]
fn consumer_reference_runner_reports_registration_matrix() {
    let config = ConsumerConfig {
        source: "local_rows".into(),
        model: "affine".into(),
        strategy: "ols".into(),
        metric: "signed_bias".into(),
    };
    let required = RequiredCapabilities {
        source: vec!["scan".into()],
        model: vec!["predict".into(), "reload".into()],
        strategy: vec!["fit".into()],
        metric: vec!["evaluate".into()],
    };
    let valid = vec![
        RegistrationItem {
            role: ExtensionRole::Source,
            id: "local_rows".into(),
            capabilities: vec!["scan".into()],
        },
        RegistrationItem {
            role: ExtensionRole::Model,
            id: "affine".into(),
            capabilities: vec!["predict".into(), "reload".into()],
        },
        RegistrationItem {
            role: ExtensionRole::Strategy,
            id: "ols".into(),
            capabilities: vec!["fit".into()],
        },
        RegistrationItem {
            role: ExtensionRole::Metric,
            id: "signed_bias".into(),
            capabilities: vec!["evaluate".into()],
        },
    ];
    let mut duplicate = valid.clone();
    duplicate.push(valid[1].clone());
    let mut missing = valid.clone();
    missing[1].capabilities = vec!["predict".into()];

    let out = run_consumer(&ConsumerInput {
        config,
        required,
        registrations: vec![valid, duplicate, missing],
        package_version: 1,
        columns: vec!["x".into(), "y".into()],
        error_sign: "prediction_minus_target".into(),
        rows: vec![
            [1.0, 4.0],
            [2.0, 4.0],
            [3.0, 6.0],
            [4.0, 10.0],
            [5.0, 10.0],
            [6.0, 15.0],
            [7.0, 11.0],
        ],
        train: [0, 4],
        test: [4, 7],
    })
    .unwrap();

    assert_eq!(
        out.registration_results,
        vec![
            RegistrationStatus::Accepted,
            RegistrationStatus::DuplicateId,
            RegistrationStatus::MissingCapability,
        ]
    );
    assert_eq!(
        out.parameters,
        ConsumerParameters {
            slope: 2.0,
            bias: 1.0
        }
    );
    assert_eq!(out.prediction, vec![11.0, 13.0, 15.0]);
    assert_eq!(out.reloaded_prediction, vec![11.0, 13.0, 15.0]);
    assert_eq!(out.error, vec![1.0, -2.0, 4.0]);
    assert_eq!(out.mean_signed_error, 1.0);
    assert_close(out.test_mae, 7.0 / 3.0, 1e-12);
    assert_close(out.test_rmse, 7.0_f64.sqrt(), 1e-12);
}
