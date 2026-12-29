#![cfg(feature = "ridge")]

use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use its_core::RunContext;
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
fn rejects_a_single_window_too_large_for_a_contiguous_output() {
    let mut config = structure();
    config.pred_len = isize::MAX as usize / size_of::<f64>();
    let ctx = RunContext::new(1 << 20, None);
    let transform = Standardize::fit(&[vec![0., 0.]], [0, 1], &ctx).unwrap();
    let error = RidgePlan::new(columns(), config, transform, &ctx).unwrap_err();
    assert_eq!(error.field, "target_columns");
}

#[test]
fn standardization_and_flattening_hold_permits_and_fit_honors_deadlines() {
    let rows = [vec![1., 2.], vec![3., 4.]];
    let ctx = RunContext::new(1024, None);
    let scale = Standardize::fit(&rows, [0, 2], &ctx).unwrap();
    assert_eq!(ctx.used_bytes(), 4 * size_of::<f64>());
    let plan = RidgePlan::new(columns(), structure(), scale, &ctx).unwrap();
    let samples = [rows.to_vec(), rows.to_vec()];
    let small = RunContext::new(8 * size_of::<f64>(), None);
    let x = plan.design(&samples, Space::Raw, &small).unwrap();
    let err = plan.labels(&samples, Space::Raw, &small).unwrap_err();
    assert_eq!(err.code, "resource_exhausted");
    drop(x);
    let y = plan.labels(&samples, Space::Raw, &small).unwrap();
    let expired = RunContext::new(1024, Some(std::time::Instant::now()));
    let err = plan.fit(&y, &y, &expired).unwrap_err();
    assert_eq!(err.code, "deadline_exceeded");
    drop(y);
    assert_eq!((ctx.used_bytes(), small.used_bytes()), (0, 0));
}

#[test]
fn large_offset_population_scale_is_independent_of_row_order() {
    let a = 4_503_599_627_370_496.;
    let rows = [
        vec![f64::NAN],
        vec![a, a + 7.],
        vec![a + 7., a],
        vec![f64::INFINITY],
    ];
    let ctx = RunContext::new(4 * size_of::<f64>(), None);
    let fitted = Standardize::fit(&rows, [1, 3], &ctx).unwrap();
    // 两列互为逆序。真实均值 a + 3.5 不可表示，但总体标准差可以精确表示。
    assert_eq!(fitted.mean, [a + 4.; 2]);
    assert_eq!(fitted.scale, [3.5; 2]);
}

#[test]
fn near_constant_scale_matches_standard_scaler_at_the_roundoff_bound() {
    let a = 4_503_599_627_370_496.;
    let mut rows = [vec![a; 3], vec![a + 3., a + 4., a + 5.]];
    let ctx = RunContext::new(6 * size_of::<f64>(), None);
    for _ in 0..2 {
        let fitted = Standardize::fit(&rows, [0, 2], &ctx).unwrap();
        // sklearn StandardScaler：方差为 2.25、4、6.25，前两列按近常量处理。
        assert_eq!(fitted.scale, [1., 1., 2.5]);
        rows.reverse();
    }
}

#[test]
fn non_finite_training_statistics_cannot_be_treated_as_constant() {
    let ctx = RunContext::new(2 * size_of::<f64>(), None);
    for (values, field) in [
        ([0., f64::NAN], "mean"),
        ([0., f64::INFINITY], "mean"),
        ([1e180, 2e180], "scale"),
    ] {
        let rows = values.map(|value| vec![value]);
        assert_eq!(
            Standardize::fit(&rows, [0, 2], &ctx).unwrap_err().field,
            field
        );
        assert_eq!(ctx.used_bytes(), 0);
    }
}

#[test]
fn trained_on_only_the_requested_rows_and_the_last_steps_in_target_order() {
    let mut raw = [vec![0., 9.], vec![2., 12.], vec![4., 12.], vec![8., 0.]];
    let ctx = RunContext::new(1 << 20, None);
    let scale = Standardize::fit(&raw, [1, 3], &ctx).unwrap();
    assert_eq!(scale.mean, [3., 12.]);
    assert_eq!(scale.scale, [1., 1.]);
    raw[3] = vec![1e10, -1e10];
    assert_eq!(*Standardize::fit(&raw, [1, 3], &ctx).unwrap(), *scale);
    let plan = RidgePlan::new(columns(), structure(), scale, &ctx).unwrap();
    let windows = [
        vec![vec![2., 12.], vec![3., 13.]],
        vec![vec![4., 12.], vec![3., 13.]],
    ];
    let targets = [
        vec![vec![0., 0.], vec![10., 4.], vec![14., 9.]],
        vec![vec![1., 1.], vec![14., 8.], vec![18., 5.]],
    ];
    let x = plan.design(&windows, Space::Raw, &ctx).unwrap();
    let y = plan.labels(&targets, Space::Raw, &ctx).unwrap();
    assert_eq!(*x, [-1., 0., 0., 1., 1., 0., 0., 1.]);
    assert_eq!(*y, [-2., 1., 2., 6., 2., 5., 6., 2.]);
    let model = plan.fit(&x, &y, &ctx).unwrap();
    let predicted = model.predict(&columns(), &windows, &ctx).unwrap();
    for (y, expected) in predicted.iter().zip([11., 5., 15., 8., 13., 7., 17., 6.]) {
        assert!((y - expected).abs() < 1e-12, "{predicted:?}");
    }
    assert_eq!(predicted.len(), 8);
    let mut wrong = columns();
    wrong.reverse();
    assert_eq!(
        model.predict(&wrong, &windows, &ctx).unwrap_err().field,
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
        let ctx = RunContext::new(1 << 20, None);
        let scale = transform.into_fitted(&ctx).unwrap();
        let plan = RidgePlan::new(columns(), structure(), scale, &ctx).unwrap();
        let model = plan
            .fit(
                &[-1., 0., 0., 0., 1., 0., 0., 0.],
                &[-2., 0., 1., 7., 2., 4., 5., 3.],
                &ctx,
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
fn load_checks_dimensions_and_payload_budget_before_decoding_weights() {
    let ctx = RunContext::new(64 << 10, None);
    let package = Package::save();
    let small = RidgeModel::load(&package.0, columns(), &structure(), &ctx).unwrap();
    assert!(ctx.used_bytes() >= 20 * size_of::<f64>());
    drop(small);
    assert_eq!(ctx.used_bytes(), 0);
    let mut expected = structure();
    expected.seq_len = 8192;
    package.replace(
        "structure.json",
        "/structure",
        "seq_len",
        json!(expected.seq_len),
    );
    // 即使载荷很短，声明维度也需要超过 512 KiB；不得先解码才发现形状不匹配。
    let error = RidgeModel::load(&package.0, columns(), &expected, &ctx).unwrap_err();
    assert_eq!(error.code, "resource_exhausted");
    assert_eq!(ctx.used_bytes(), 0);

    // 真实、等宽的权重也必须先按解码后容量计费，放宽上限后可以无损加载。
    let value = f64::from_bits(1.0f64.to_bits() + 1);
    let mut matrix = vec![vec![0; 2 * expected.seq_len]; 4];
    matrix[3][2 * expected.seq_len - 1] = 7;
    package.replace(
        "weights.json",
        "/partitions/0/file",
        "coefficients",
        json!(matrix),
    );
    package.replace(
        "weights.json",
        "/partitions/0/file",
        "intercept",
        json!([value, 0., 0., 0.]),
    );
    let error = RidgeModel::load(&package.0, columns(), &expected, &ctx).unwrap_err();
    assert_eq!(error.code, "resource_exhausted");
    assert_eq!(ctx.used_bytes(), 0);
    let enough = RunContext::new(2 << 20, None);
    let loaded = RidgeModel::load(&package.0, columns(), &expected, &enough).unwrap();
    assert_eq!(loaded.coefficients()[3].last(), Some(&7.));
    assert_eq!(loaded.intercept()[0].to_bits(), value.to_bits());
    assert!(enough.used_bytes() >= 512 << 10);
    drop(loaded);
    assert_eq!(enough.used_bytes(), 0);

    let package = Package::save();
    package.replace(
        "weights.json",
        "/partitions/0/file",
        "coefficients",
        json!([vec![0; 40_000]]),
    );
    let error = RidgeModel::load(&package.0, columns(), &structure(), &ctx).unwrap_err();
    assert_eq!(error.code, "resource_exhausted");
    assert_eq!(ctx.used_bytes(), 0);
}

#[test]
fn oversized_metadata_and_stopped_loads_do_not_publish_a_model() {
    let package = Package::save();
    let ctx = RunContext::new(64 << 10, None);
    package.replace(
        "structure.json",
        "/structure",
        "target_columns",
        json!(vec!["x"; 4096]),
    );
    let error = RidgeModel::load(&package.0, columns(), &structure(), &ctx).unwrap_err();
    assert_eq!(error.code, "resource_exhausted");
    assert_eq!(ctx.used_bytes(), 0);
    ctx.cancel();
    let error = RidgeModel::load(&package.0, columns(), &structure(), &ctx).unwrap_err();
    assert_eq!(error.code, "cancelled");
    let due = RunContext::new(1 << 20, Some(std::time::Instant::now()));
    let error = RidgeModel::load(&package.0, columns(), &structure(), &due).unwrap_err();
    assert_eq!(error.code, "deadline_exceeded");
    assert_eq!(due.peak_bytes(), 0);
}

#[test]
fn loading_rejects_surplus_matrix_elements_without_reading_their_contents() {
    let package = Package::save();
    let ctx = RunContext::new(1 << 20, None);
    for value in [
        json!([
            [1, 2, 3, 4, "private-value"],
            [1, 2, 3, 4],
            [1, 2, 3, 4],
            [1, 2, 3, 4]
        ]),
        json!([
            [1, 2, 3, 4],
            [1, 2, 3, 4],
            [1, 2, 3, 4],
            [1, 2, 3, 4],
            "private-value"
        ]),
    ] {
        package.replace("weights.json", "/partitions/0/file", "coefficients", value);
        let err = RidgeModel::load(&package.0, columns(), &structure(), &ctx).unwrap_err();
        assert_eq!(err.field, "coefficients");
        assert_eq!(err.origin, "weights.json");
        assert!(!err.to_string().contains("private-value"));
        assert_eq!(ctx.used_bytes(), 0);
    }
}

#[test]
fn raw_prediction_reserves_input_and_output_before_transforming_samples() {
    let package = Package::save();
    let prep = RunContext::new(1 << 20, None);
    let model = RidgeModel::load(&package.0, columns(), &structure(), &prep).unwrap();
    let windows = [vec![vec![12., 100.], vec![10., 100.]]];
    let bytes = 4 * size_of::<f64>();
    let small = RunContext::new(2 * bytes - 1, None);
    let err = model.predict(&columns(), &windows, &small).unwrap_err();
    assert_eq!(err.code, "resource_exhausted");
    assert_eq!(small.peak_bytes(), 0);

    let run = RunContext::new(2 * bytes, None);
    let prediction = model.predict(&columns(), &windows, &run).unwrap();
    assert_eq!(run.used_bytes(), bytes);
    run.cancel();
    let err = model.predict_standardized(&[0.; 4], &run).unwrap_err();
    assert_eq!(err.code, "cancelled");
    drop(prediction);
    drop(model);
    assert_eq!((run.used_bytes(), prep.used_bytes()), (0, 0));
}

#[test]
fn inference_in_a_new_process_uses_only_package_state() {
    const KEY: &str = "ITS_TEST_RIDGE_PROCESS_PACKAGE";
    if let Some(path) = std::env::var_os(KEY) {
        let ctx = RunContext::new(1 << 20, None);
        let model = RidgeModel::load(Path::new(&path), columns(), &structure(), &ctx).unwrap();
        let windows = [vec![vec![12., 100.], vec![10., 100.]]];
        let prediction = model.predict(&columns(), &windows, &ctx).unwrap();
        assert_eq!(prediction.len(), 4);
        for (a, b) in prediction.iter().zip([104., 16., 116., 18.]) {
            assert!((a - b).abs() < 1e-12, "{prediction:?}");
        }
        println!("ridge: {:?}", &*prediction);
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
    let ctx = RunContext::new(1 << 20, None);
    let mut reordered = columns();
    reordered.reverse();
    let err = RidgeModel::load(&package.0, reordered, &structure(), &ctx).unwrap_err();
    assert_eq!(err.field, "columns");
    let mut wrong = structure();
    wrong.target_columns.reverse();
    let err = RidgeModel::load(&package.0, columns(), &wrong, &ctx).unwrap_err();
    assert_eq!(err.field, "structure");
    fs::write(package.0.join("weights.json"), "broken").unwrap();
    let error = || RidgeModel::load(&package.0, columns(), &structure(), &ctx).unwrap_err();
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
        let err = RidgeModel::load(&package.0, columns(), &structure(), &ctx).unwrap_err();
        assert_eq!(
            (err.code, err.origin.as_str(), err.field.as_str()),
            ("invalid_package", file, field)
        );
    }
}
