#![cfg(feature = "monitoring")]

//! 外部独立消费者 crate 离线注册四类扩展 trait、能力门控与模型包保存/重载集成测试。

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use its_core::Error;
use its_runtime::monitoring::{
    AffinePackage, ConsumerConfig, ConsumerParameters, ExtensionDescriptor, ExtensionRegistry,
    ExtensionRole, Metric, MetricReport, Model, RequiredCapabilities, Source, TrainingStrategy,
};

struct ExternalSource {
    id: &'static str,
    caps: Vec<String>,
    rows: Vec<[f64; 2]>,
    scans: Arc<AtomicUsize>,
}

impl Source for ExternalSource {
    fn descriptor(&self) -> ExtensionDescriptor {
        ExtensionDescriptor {
            role: ExtensionRole::Source,
            id: self.id.to_owned(),
            capabilities: self.caps.clone(),
        }
    }

    fn scan(&self) -> Result<Vec<[f64; 2]>, Error> {
        self.scans.fetch_add(1, Ordering::SeqCst);
        Ok(self.rows.clone())
    }
}

struct ExternalFileModel {
    id: &'static str,
    caps: Vec<String>,
    dir: tempfile::TempDir,
}

impl Model for ExternalFileModel {
    fn descriptor(&self) -> ExtensionDescriptor {
        ExtensionDescriptor {
            role: ExtensionRole::Model,
            id: self.id.to_owned(),
            capabilities: self.caps.clone(),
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
            model: self.id.to_owned(),
            parameters: params.clone(),
        };
        let path = self.dir.path().join("affine.json");
        pkg.save_to_path(&path)?;
        Ok(path.to_string_lossy().into_owned())
    }

    fn reload_package(
        &self,
        expected_version: u32,
        package_path: &str,
    ) -> Result<ConsumerParameters, Error> {
        let pkg =
            AffinePackage::reload_from_path(std::path::Path::new(package_path), expected_version)?;
        if pkg.model != self.id {
            return Err(Error::new(
                "invalid_package",
                "model",
                self.id,
                "模型包标识与当前外部模型不匹配",
            ));
        }
        Ok(pkg.parameters)
    }
}

struct ExternalExactFitStrategy {
    id: &'static str,
    caps: Vec<String>,
}

impl TrainingStrategy for ExternalExactFitStrategy {
    fn descriptor(&self) -> ExtensionDescriptor {
        ExtensionDescriptor {
            role: ExtensionRole::Strategy,
            id: self.id.to_owned(),
            capabilities: self.caps.clone(),
        }
    }

    fn fit(&self, train_rows: &[[f64; 2]]) -> Result<ConsumerParameters, Error> {
        let n = train_rows.len() as f64;
        let xm = train_rows.iter().map(|r| r[0]).sum::<f64>() / n;
        let ym = train_rows.iter().map(|r| r[1]).sum::<f64>() / n;
        let num: f64 = train_rows.iter().map(|r| (r[0] - xm) * (r[1] - ym)).sum();
        let den: f64 = train_rows.iter().map(|r| (r[0] - xm) * (r[0] - xm)).sum();
        let slope = num / den;
        let bias = ym - slope * xm;
        Ok(ConsumerParameters { slope, bias })
    }
}

struct ExternalSignedMetric {
    id: &'static str,
    caps: Vec<String>,
}

impl Metric for ExternalSignedMetric {
    fn descriptor(&self) -> ExtensionDescriptor {
        ExtensionDescriptor {
            role: ExtensionRole::Metric,
            id: self.id.to_owned(),
            capabilities: self.caps.clone(),
        }
    }

    fn evaluate(&self, predictions: &[f64], test_rows: &[[f64; 2]]) -> Result<MetricReport, Error> {
        let error: Vec<f64> = predictions
            .iter()
            .zip(test_rows)
            .map(|(&p, &[_, y])| p - y)
            .collect();
        let n = error.len() as f64;
        let mean_signed_error = error.iter().sum::<f64>() / n;
        let test_mae = error.iter().map(|e| e.abs()).sum::<f64>() / n;
        let test_rmse = (error.iter().map(|e| e * e).sum::<f64>() / n).sqrt();
        Ok(MetricReport {
            error,
            mean_signed_error,
            test_mae,
            test_rmse,
        })
    }
}

fn sample_config() -> (ConsumerConfig, RequiredCapabilities) {
    (
        ConsumerConfig {
            source: "ext.source".into(),
            model: "ext.model".into(),
            strategy: "ext.strategy".into(),
            metric: "ext.metric".into(),
        },
        RequiredCapabilities {
            source: vec!["offline_scan".into()],
            model: vec!["predict".into(), "package_roundtrip".into()],
            strategy: vec!["fit_offline".into()],
            metric: vec!["signed_error".into()],
        },
    )
}

#[test]
fn external_consumer_registers_fits_reloads_and_evaluates_offline() {
    let rows = vec![
        [0.0, 1.0],
        [1.0, 3.0],
        [2.0, 5.0],
        [3.0, 7.0],
        [4.0, 9.0],
        [5.0, 11.5],
    ];
    let scans = Arc::new(AtomicUsize::new(0));
    let mut registry = ExtensionRegistry::new();
    registry
        .register_source(ExternalSource {
            id: "ext.source",
            caps: vec!["offline_scan".into()],
            rows,
            scans: Arc::clone(&scans),
        })
        .unwrap();
    registry
        .register_model(ExternalFileModel {
            id: "ext.model",
            caps: vec!["predict".into(), "package_roundtrip".into()],
            dir: tempfile::tempdir().unwrap(),
        })
        .unwrap();
    registry
        .register_strategy(ExternalExactFitStrategy {
            id: "ext.strategy",
            caps: vec!["fit_offline".into()],
        })
        .unwrap();
    registry
        .register_metric(ExternalSignedMetric {
            id: "ext.metric",
            caps: vec!["signed_error".into()],
        })
        .unwrap();

    let (cfg, req) = sample_config();
    let exec = registry
        .resolve_and_run(&cfg, &req, 1, [0, 4], [4, 6])
        .unwrap();
    assert_eq!(scans.load(Ordering::SeqCst), 1);
    assert!((exec.parameters.slope - 2.0).abs() < 1e-12);
    assert!((exec.parameters.bias - 1.0).abs() < 1e-12);
    assert_eq!(exec.prediction, exec.reloaded_prediction);
    assert!((exec.error[0] - 0.0).abs() < 1e-12);
    assert!((exec.error[1] - (-0.5)).abs() < 1e-12);
    assert!((exec.mean_signed_error - (-0.25)).abs() < 1e-12);
    assert!((exec.test_mae - 0.25).abs() < 1e-12);
}

#[test]
fn external_consumer_rejects_duplicate_id_missing_capability_and_wrong_version() {
    let scans = Arc::new(AtomicUsize::new(0));
    let mut registry = ExtensionRegistry::new();
    registry
        .register_source(ExternalSource {
            id: "ext.source",
            caps: vec!["offline_scan".into()],
            rows: vec![[0.0, 1.0], [1.0, 3.0], [2.0, 5.0]],
            scans: Arc::clone(&scans),
        })
        .unwrap();
    let dup = registry
        .register_source(ExternalSource {
            id: "ext.source",
            caps: vec!["offline_scan".into()],
            rows: vec![],
            scans: Arc::clone(&scans),
        })
        .unwrap_err();
    assert_eq!(dup.code, "duplicate_id");

    // 缺少 package_roundtrip 能力时应在调用 Source::scan 之前拒绝。
    let dir = tempfile::tempdir().unwrap();
    let saved_path = dir.path().join("pkg.json");
    AffinePackage {
        version: 2,
        model: "ext.model".into(),
        parameters: ConsumerParameters {
            slope: 2.0,
            bias: 1.0,
        },
    }
    .save_to_path(&saved_path)
    .unwrap();
    registry
        .register_model(ExternalFileModel {
            id: "ext.model",
            caps: vec!["predict".into()],
            dir,
        })
        .unwrap();
    registry
        .register_strategy(ExternalExactFitStrategy {
            id: "ext.strategy",
            caps: vec!["fit_offline".into()],
        })
        .unwrap();
    registry
        .register_metric(ExternalSignedMetric {
            id: "ext.metric",
            caps: vec!["signed_error".into()],
        })
        .unwrap();

    let (cfg, req) = sample_config();
    let missing = registry
        .resolve_and_run(&cfg, &req, 2, [0, 2], [2, 3])
        .unwrap_err();
    assert_eq!(missing.code, "missing_capability");
    assert_eq!(scans.load(Ordering::SeqCst), 0);

    // 模型包版本不符时应拒绝重载。
    let bad_ver = AffinePackage::reload_from_path(&saved_path, 99).unwrap_err();
    assert_eq!(bad_ver.code, "invalid_package");
}
