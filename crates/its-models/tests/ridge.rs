#![cfg(feature = "ridge")]

use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use its_models::ridge::{RidgeModel, RidgePlan, Solver, Space, Standardize, Structure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn structure() -> Structure {
    Structure {
        seq_len: 2,
        pred_len: 2,
        target_columns: vec!["b".into(), "a".into()],
        alpha: 2.,
        fit_intercept: true,
        solver: Solver::Svd,
    }
}

fn columns() -> Vec<String> {
    vec!["a".into(), "b".into()]
}

#[test]
fn trained_on_only_the_requested_rows_and_the_last_steps_in_target_order() {
    let mut raw = [vec![0., 9.], vec![2., 12.], vec![4., 12.], vec![8., 0.]];
    let scale = Standardize::fit(&raw, [1, 3]).unwrap();
    assert_eq!(scale.mean, [3., 12.]);
    assert_eq!(scale.scale, [1., 1.]);
    raw[3] = vec![1e10, -1e10];
    assert_eq!(Standardize::fit(&raw, [1, 3]).unwrap(), scale);
    let plan = RidgePlan::new(columns(), structure(), scale).unwrap();
    let windows = [
        vec![vec![2., 12.], vec![3., 13.]],
        vec![vec![4., 12.], vec![3., 13.]],
    ];
    let targets = [
        vec![vec![0., 0.], vec![10., 4.], vec![14., 9.]],
        vec![vec![1., 1.], vec![14., 8.], vec![18., 5.]],
    ];
    let x = plan.design(&windows, Space::Raw).unwrap();
    let y = plan.labels(&targets, Space::Raw).unwrap();
    assert_eq!(x, [-1., 0., 0., 1., 1., 0., 0., 1.]);
    assert_eq!(y, [-2., 1., 2., 6., 2., 5., 6., 2.]);
    let model = plan.fit(&x, &y).unwrap();
    let predicted = model.predict(&columns(), &windows).unwrap();
    for (y, expected) in predicted.iter().zip([11., 5., 15., 8., 13., 7., 17., 6.]) {
        assert!((y - expected).abs() < 1e-12, "{predicted:?}");
    }
    assert_eq!(predicted.len(), 8);
    let mut wrong = columns();
    wrong.reverse();
    assert_eq!(
        model.predict(&wrong, &windows).unwrap_err().field,
        "columns"
    );
}

struct Package(PathBuf);

impl Package {
    fn replace(&self, member: &str, json_path: &str, field: &str, value: Value) {
        let path = self.0.join(member);
        let mut data: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        data[field] = value;
        let bytes = serde_json::to_vec(&data).unwrap();
        fs::write(&path, &bytes).unwrap();

        let manifest = self.0.join("manifest.json");
        let mut metadata: Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
        let spec = metadata.pointer_mut(json_path).unwrap();
        spec["length"] = json!(bytes.len());
        let mut hex = String::with_capacity(64);
        for byte in Sha256::digest(&bytes) {
            write!(hex, "{byte:02x}").unwrap();
        }
        spec["sha256"] = json!(hex);
        fs::write(manifest, serde_json::to_vec(&metadata).unwrap()).unwrap();
    }

    fn save() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "its-ridge-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let transform = Standardize {
            fit_range: [0, 2],
            mean: vec![10., 100.],
            scale: vec![2., 4.],
        };
        let plan = RidgePlan::new(columns(), structure(), transform).unwrap();
        let model = plan
            .fit(
                &[-1., 0., 0., 0., 1., 0., 0., 0.],
                &[-2., 0., 1., 7., 2., 4., 5., 3.],
            )
            .unwrap();
        model.save(&path, "test-ridge").unwrap();
        Self(path)
    }
}

impl Drop for Package {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn inference_in_a_new_process_uses_only_package_state() {
    const KEY: &str = "ITS_TEST_RIDGE_PROCESS_PACKAGE";
    if let Some(path) = std::env::var_os(KEY) {
        let model = RidgeModel::load(Path::new(&path), columns(), &structure()).unwrap();
        let windows = [vec![vec![12., 100.], vec![10., 100.]]];
        let prediction = model.predict(&columns(), &windows).unwrap();
        assert_eq!(prediction.len(), 4);
        for (a, b) in prediction.iter().zip([104., 16., 116., 18.]) {
            assert!((a - b).abs() < 1e-12, "{prediction:?}");
        }
        println!("ridge: {prediction:?}");
        return;
    }
    let package = Package::save();
    let result = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "inference_in_a_new_process_uses_only_package_state",
            "--nocapture",
        ])
        .env(KEY, &package.0)
        .output()
        .unwrap();
    assert!(result.status.success(), "{result:?}");
    assert!(
        String::from_utf8(result.stdout)
            .unwrap()
            .contains("ridge: [")
    );
}

#[test]
fn rejects_incompatible_or_corrupt_packages_even_with_recomputed_digests() {
    let package = Package::save();
    let mut reordered = columns();
    reordered.reverse();
    let err = RidgeModel::load(&package.0, reordered, &structure()).unwrap_err();
    assert_eq!(err.field, "columns");
    let mut wrong = structure();
    wrong.target_columns.reverse();
    let err = RidgeModel::load(&package.0, columns(), &wrong).unwrap_err();
    assert_eq!(err.field, "structure");
    fs::write(package.0.join("weights.json"), "broken").unwrap();
    let error = || RidgeModel::load(&package.0, columns(), &structure()).unwrap_err();
    assert_eq!(error().field, "partitions[0].file.length");
    fs::remove_file(package.0.join("transform.json")).unwrap();
    assert_eq!(error().field, "transforms[0].file.path");

    for (file, pointer, field, value) in [
        (
            "weights.json",
            "/partitions/0/file",
            "intercept",
            json!([1.]),
        ),
        (
            "weights.json",
            "/partitions/0/file",
            "coefficients",
            json!([[1.], [1.], [1.], [1.]]),
        ),
        (
            "transform.json",
            "/transforms/0/file",
            "scale",
            json!([0., 1.]),
        ),
        (
            "transform.json",
            "/transforms/0/file",
            "fit_range",
            json!([3, 3]),
        ),
    ] {
        let package = Package::save();
        package.replace(file, pointer, field, value);
        let err = RidgeModel::load(&package.0, columns(), &structure()).unwrap_err();
        assert_eq!(
            (err.code, err.origin.as_str(), err.field.as_str()),
            ("invalid_package", file, field)
        );
    }
}
