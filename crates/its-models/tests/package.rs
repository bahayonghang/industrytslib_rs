use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use its_models::{Expected, PackageKind, check_package};
use serde_json::{Value, json};

struct Package {
    dir: PathBuf,
    manifest: Value,
}

impl Drop for Package {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.dir).unwrap();
    }
}

fn file(path: &str) -> Value {
    json!({
        "path": path,
        "length": 3,
        "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    })
}

impl Package {
    fn inference() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "its-models-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let package = Self {
            dir,
            manifest: json!({
                "schema_version": 1,
                "package_id": "p1",
                "kind": "inference",
                "id": "time_series:soft_sensor:VanillaLSTM",
                "task": "soft_sensor",
                "implementation_version": "1",
                "structure_version": 1,
                "columns": ["温度", "压力"],
                "structure": file("model"),
                "transforms": [{"name": "scale", "file": file("scale")}],
                "partitions": [{"name": "main", "file": file("weights/main")}]
            }),
        };
        fs::create_dir(package.dir.join("weights")).unwrap();
        for name in ["model", "scale", "weights/main"] {
            fs::write(package.dir.join(name), b"abc").unwrap();
        }
        package
    }

    fn check(&self, kind: PackageKind) -> Result<(), its_core::Error> {
        fs::write(
            self.dir.join("manifest.json"),
            serde_json::to_vec(&self.manifest).unwrap(),
        )
        .unwrap();
        self.preflight(kind)
    }

    fn preflight(&self, kind: PackageKind) -> Result<(), its_core::Error> {
        check_package(
            &self.dir,
            &Expected {
                id: "time_series:soft_sensor:VanillaLSTM",
                task: "soft_sensor",
                implementation_version: "1",
                kind,
                columns: &["温度".into(), "压力".into()],
                transforms: &["scale".into()],
                partitions: &["main".into()],
            },
        )
    }

    fn rejects(&self, kind: PackageKind, field: &str) {
        let error = self.check(kind).unwrap_err();
        assert_eq!(error.code, "invalid_package");
        assert_eq!(error.origin, "manifest.json");
        assert_eq!(error.field, field, "{}", error.reason);
    }
}

#[test]
fn package_is_closed_to_unknown_fields_aliases_and_extra_files() {
    let mut package = Package::inference();
    package.manifest["structure"]["url"] = json!("other");
    package.rejects(PackageKind::Inference, "structure.url");
    package.manifest["structure"] = file("model");
    package.manifest["training_state"] = Value::Null;
    package.rejects(PackageKind::Inference, "training_state");
    package.manifest["training_state"] = json!({});
    package.rejects(PackageKind::Inference, "training_state.optimizer");
    package
        .manifest
        .as_object_mut()
        .unwrap()
        .remove("training_state");
    fs::write(package.dir.join("weights/optimizer"), b"abc").unwrap();
    package.rejects(PackageKind::Inference, "files");
    fs::remove_file(package.dir.join("weights/optimizer")).unwrap();
    for path in [
        "scale",
        "manifest.json",
        "weights/../model",
        "../outside",
        "/outside",
        "C:\\outside",
        "C:outside",
        "weights\\main",
        "weights//main",
        "weights/./main",
        "weights/main:extra",
    ] {
        package.manifest["partitions"][0]["file"]["path"] = json!(path);
        package.rejects(PackageKind::Inference, "partitions[0].file.path");
    }
}

#[test]
fn nested_files_share_only_declared_directories() {
    let mut package = Package::inference();
    let prefix = "模型/分区/层";
    let folder = package.dir.join(prefix);
    fs::create_dir_all(&folder).unwrap();
    for name in ["model", "scale"] {
        fs::rename(package.dir.join(name), folder.join(name)).unwrap();
    }
    package.manifest["structure"] = file(&format!("{prefix}/model"));
    package.manifest["transforms"][0]["file"] = file(&format!("{prefix}/scale"));
    package.check(PackageKind::Inference).unwrap();
    fs::create_dir(folder.join("undeclared")).unwrap();
    package.rejects(PackageKind::Inference, "files");
}

#[test]
fn requires_one_manifest_with_no_trailing_document_or_duplicate_key() {
    let package = Package::inference();
    let path = package.dir.join("manifest.json");
    let check = || package.preflight(PackageKind::Inference).unwrap_err().field;
    assert_eq!(check(), "manifest.json");
    fs::write(&path, format!("{} {{}}", package.manifest)).unwrap();
    assert_eq!(check(), "manifest.json");
    let duplicate = format!(r#"{{"id":"other",{}"#, &package.manifest.to_string()[1..]);
    fs::write(&path, duplicate).unwrap();
    assert_eq!(check(), "id");
}

#[test]
fn json_type_errors_report_location_without_echoing_values() {
    let mut package = Package::inference();
    package.manifest["partitions"][0]["file"]["length"] = json!("private-token");
    let error = package.check(PackageKind::Inference).unwrap_err();
    assert_eq!(error.field, "partitions[0].file.length");
    assert!(error.reason.contains("行"));
    assert!(!error.reason.contains("private-token"));
}

#[test]
fn file_descriptors_require_explicit_keys() {
    let mut package = Package::inference();
    package.manifest["structure"] = json!(["model", 3, file("model")["sha256"]]);
    package.rejects(PackageKind::Inference, "structure");
}

#[test]
fn verifies_all_bytes_in_a_large_partition() {
    let mut package = Package::inference();
    // SHA-256 标准测试向量：一百万个 a。
    let mut data = vec![b'a'; 1_000_000];
    let path = package.dir.join("weights/main");
    fs::write(&path, &data).unwrap();
    let weights = &mut package.manifest["partitions"][0]["file"];
    weights["length"] = json!(1_000_000);
    weights["sha256"] = json!("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    package.check(PackageKind::Inference).unwrap();
    data[999_999] = b'b';
    fs::write(path, data).unwrap();
    package.rejects(PackageKind::Inference, "partitions[0].file.sha256");
}

#[cfg(unix)]
#[test]
fn a_directory_link_cannot_supply_weights_from_another_location() {
    let package = Package::inference();
    let link = package.dir.join("weights");
    fs::rename(&link, package.dir.join("other")).unwrap();
    std::os::unix::fs::symlink("other", link).unwrap();
    package.rejects(PackageKind::Inference, "partitions[0].file.path");
}

#[test]
fn inference_requires_compatible_model_and_ordered_inputs() {
    let mut package = Package::inference();
    package.check(PackageKind::Inference).unwrap();
    package.rejects(PackageKind::Training, "kind");
    for (field, wrong) in [
        ("schema_version", json!(2)),
        ("package_id", json!(" ")),
        ("id", json!("LSTM")),
        ("task", json!("forecasting")),
        ("implementation_version", json!("2")),
        ("structure_version", json!(2)),
        ("columns", json!(["压力", "温度"])),
        ("transforms", json!([])),
        ("partitions", json!([])),
    ] {
        let valid = package.manifest[field].take();
        package.manifest[field] = wrong;
        package.rejects(PackageKind::Inference, field);
        package.manifest[field] = valid;
    }
    package.manifest["partitions"][0]["name"] = json!("extra");
    package.rejects(PackageKind::Inference, "partitions[0].name");
}

#[test]
fn training_requires_complete_state_and_inference_forbids_it() {
    let mut package = Package::inference();
    package.manifest["kind"] = json!("training");
    package.rejects(PackageKind::Training, "training_state");
    let mut state = json!({});
    for name in [
        "optimizer",
        "scheduler",
        "scaler",
        "rng",
        "sampler",
        "progress",
        "selection",
        "snapshot",
        "config",
    ] {
        state[name] = file(name);
        fs::write(package.dir.join(name), b"abc").unwrap();
    }
    package.manifest["training_state"] = state;
    package.check(PackageKind::Training).unwrap();
    package.manifest["kind"] = json!("inference");
    package.rejects(PackageKind::Inference, "training_state");
    package.manifest["kind"] = json!("training");
    fs::write(package.dir.join("rng"), b"bad").unwrap();
    package.rejects(PackageKind::Training, "training_state.rng.sha256");
    package.manifest["training_state"]
        .as_object_mut()
        .unwrap()
        .remove("optimizer");
    package.rejects(PackageKind::Training, "training_state.optimizer");
}

#[test]
fn missing_state_wrong_lengths_and_corrupt_weights_are_distinct() {
    let package = Package::inference();
    fs::write(package.dir.join("weights/main"), b"xyz").unwrap();
    package.rejects(PackageKind::Inference, "partitions[0].file.sha256");
    fs::write(package.dir.join("weights/main"), b"abc").unwrap();
    fs::write(package.dir.join("model"), b"ab").unwrap();
    package.rejects(PackageKind::Inference, "structure.length");
    fs::write(package.dir.join("model"), b"abc").unwrap();
    fs::remove_file(package.dir.join("scale")).unwrap();
    package.rejects(PackageKind::Inference, "transforms[0].file.path");
}
