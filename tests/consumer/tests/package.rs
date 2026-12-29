use its_models::{Descriptor, Predictor};
use its_runtime::{Error, Registry};
use serde_json::{Value, json};
use std::fs;
use std::process::Command;

#[test]
fn package_is_checked_relative_to_the_project_before_model_loading() {
    let dir = std::env::temp_dir().join(format!("its-package-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let package = dir.join("snapshot");
    fs::create_dir(&package).unwrap();
    let project = dir.join("inference.toml");
    let config = format!(
        "{}\n{}",
        include_str!("../project.toml"),
        r#"
[package]
path = "snapshot"
kind = "inference"
columns = ["x", "y"]
transforms = ["scale"]
partitions = ["main"]
"#
    );
    fs::write(&project, &config).unwrap();
    let asset = |path: &str| {
        fs::write(package.join(path), b"abc").unwrap();
        json!({"path":path, "length":3, "sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"})
    };
    let mut manifest = json!({
        "schema_version":1, "package_id":"fixture", "kind":"inference",
        "id":"time_series:soft_sensor:VanillaLSTM", "task":"soft_sensor",
        "implementation_version":"1", "structure_version":1, "columns":["x","y"],
        "structure":asset("structure"),
        "transforms":[{"name":"scale","file":asset("scale")}],
        "partitions":[{"name":"main","file":asset("weight")}]
    });
    fs::write(package.join("manifest.json"), manifest.to_string()).unwrap();
    let runtime = Registry::builtin().freeze();
    assert!(!runtime.check(&project).unwrap().callable);
    let cli = || {
        Command::new(std::env::var_os("ITS_CLI").unwrap())
            .arg("check")
            .arg(&project)
            .output()
            .unwrap()
    };
    assert!(cli().status.success());
    fs::write(package.join("weight"), b"abd").unwrap();
    let err = runtime.build(&project).err().unwrap();
    assert_eq!(err.field, "partitions[0].file.sha256");
    let failed = cli();
    assert_eq!(failed.status.code(), Some(2));
    assert!(failed.stdout.is_empty());
    let cli_error: Value = serde_json::from_slice(&failed.stderr).unwrap();
    assert_eq!(cli_error, serde_json::to_value(err).unwrap());
    struct First;
    impl Predictor for First {
        fn predict(&self, input: &[f64]) -> Result<f64, Error> {
            input
                .first()
                .copied()
                .ok_or_else(|| Error::new("shape", "input", "first", "需要一个输入"))
        }
    }
    let mut registry = Registry::builtin();
    let id = "vendor.plant:soft_sensor:First";
    registry
        .register_predictor(
            Descriptor {
                id,
                implementation_version: "1",
                aliases: &[],
            },
            || First,
        )
        .unwrap();
    let runtime = registry.freeze();
    fs::write(&project, config.replace("LSTM", id)).unwrap();
    manifest["id"] = json!(id);
    fs::write(package.join("manifest.json"), manifest.to_string()).unwrap();
    assert_eq!(
        runtime.check(&project).unwrap_err().field,
        "partitions[0].file.sha256"
    );
    fs::write(package.join("weight"), b"abc").unwrap();
    let err = runtime.check(&project).unwrap_err();
    assert_eq!(
        (err.code, err.field.as_str()),
        ("unsupported_package", "package.path")
    );
    assert_eq!(runtime.build(&project).err().unwrap().code, err.code);
    fs::remove_dir_all(dir).unwrap();
}
