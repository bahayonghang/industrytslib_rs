use its_models::{Descriptor, Predictor};
use its_runtime::{Error, Registry};
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Offset(f64);

impl Predictor for Offset {
    fn predict(&self, input: &[f64]) -> Result<f64, Error> {
        match input {
            [value] => Ok(value + self.0),
            _ => Err(Error::new("shape", "input", "offset", "需要一个输入")),
        }
    }
}

const FORECAST: Descriptor = Descriptor {
    id: "vendor.plant:forecasting:Offset",
    implementation_version: "2",
    aliases: &["OffsetV2"],
};

#[test]
fn extension_dispatches_by_task_and_constructs_only_after_preflight() {
    let builds = AtomicUsize::new(0);
    let mut registry = Registry::builtin();
    registry
        .register_predictor(FORECAST, || {
            builds.fetch_add(1, Ordering::SeqCst);
            Offset(4.0)
        })
        .unwrap();
    registry
        .register_predictor(
            Descriptor {
                id: "vendor.plant:soft_sensor:Offset",
                aliases: &[],
                ..FORECAST
            },
            || Offset(-4.0),
        )
        .unwrap();
    let runtime = registry.freeze();
    let dir = std::env::temp_dir().join(format!("its-extension-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let file = dir.join("project.toml");
    let config = r#"schema_version = 1
[model]
id = "Offset"
implementation_version = "2"
capability = "predict"
"#;
    fs::write(&file, config).unwrap();
    assert_eq!(runtime.build(&file).err().unwrap().field, "model.task");
    let forecast = format!("{config}task = 'forecasting'\n");
    fs::write(&file, format!("{forecast}[runtime]\ndevice = 'cuda'\n")).unwrap();
    assert_eq!(runtime.build(&file).err().unwrap().code, "missing_feature");
    fs::write(&file, &forecast).unwrap();
    let result = runtime.check(&file).unwrap();
    assert_eq!(result.id, FORECAST.id);
    assert!(result.callable);
    assert!(result.unavailable.is_none());
    assert!(
        runtime
            .list()
            .iter()
            .any(|item| item.id == FORECAST.id && item.callable)
    );
    assert_eq!(builds.load(Ordering::SeqCst), 0);
    assert_eq!(runtime.build(&file).unwrap().predict(&[3.0]).unwrap(), 7.0);
    fs::write(&file, format!("{config}task = 'soft_sensor'")).unwrap();
    assert_eq!(runtime.build(&file).unwrap().predict(&[3.0]).unwrap(), -1.0);
    assert_eq!(builds.load(Ordering::SeqCst), 1);
    fs::write(
        &file,
        include_str!("../project.toml").replace("id =", "name ="),
    )
    .unwrap();
    assert_eq!(runtime.build(&file).err().unwrap().field, "model.name");
    fs::remove_file(file).unwrap();
    fs::remove_dir(dir).unwrap();
}

#[test]
fn extension_cannot_overwrite_or_capture_an_alias() {
    let mut registry = Registry::builtin();
    let factory = || Offset(1.0);
    registry.register_predictor(FORECAST, factory).unwrap();
    assert_eq!(
        registry
            .register_predictor(FORECAST, factory)
            .unwrap_err()
            .code,
        "duplicate_registration"
    );
    for (id, aliases, field) in [
        ("vendor.plant:soft_sensor:Other", &["LSTM"][..], "aliases"),
        ("vendor.plant:forecasting:OffsetV2", &[][..], "id"),
        ("vendor.plant:forecasting:Other", &["A", "A"][..], "aliases"),
        ("time_series:forecasting:DLinear", &[][..], "id"),
        ("vendor.:forecasting:Empty", &[][..], "id"),
    ] {
        let error = registry
            .register_predictor(
                Descriptor {
                    id,
                    aliases,
                    ..FORECAST
                },
                factory,
            )
            .unwrap_err();
        assert_eq!(error.field, field, "{error}");
    }
}
