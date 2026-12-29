use its_runtime::Registry;
use std::path::Path;

const PROJECT: &str = include_str!("../../../tests/consumer/project.toml");

#[test]
fn invalid_project_points_to_the_offending_field_without_echoing_values() {
    let runtime = Registry::builtin().freeze();
    for (from, to, field, code) in [
        (
            "version = 1",
            "version = 2",
            "schema_version",
            "unsupported_version",
        ),
        ("soft_sensor", "forecasting", "model.task", "task_mismatch"),
        ("LSTM", "Unregistered", "model.id", "unknown_algorithm"),
        (
            "predict",
            "fit",
            "model.capability",
            "unsupported_capability",
        ),
        ("cpu", "cuda", "runtime.device", "missing_feature"),
        ("cpu", "gpu0", "runtime.device", "invalid_device"),
        (
            "[model]",
            "[model]\nname = 'other'",
            "model.name",
            "conflict",
        ),
        (
            "[model]",
            "[model]\npassword = 'secret'",
            "model.password",
            "unknown_field",
        ),
        (
            "[runtime]",
            "[runtime]\nextra = 3",
            "runtime.extra",
            "unknown_field",
        ),
        (
            "[model]",
            "timeout = 2\n[model]",
            "timeout",
            "unknown_field",
        ),
        (
            "implementation_version = \"1\"",
            "implementation_version = '9'",
            "model.implementation_version",
            "incompatible_version",
        ),
        (
            "[runtime]",
            "[runtime]\ndevice = 'cuda'",
            "runtime.device",
            "invalid_toml",
        ),
        (
            "task = \"soft_sensor\"",
            "task = 10",
            "model.task",
            "invalid_type",
        ),
        (
            "capability = \"predict\"",
            "",
            "model.capability",
            "missing_field",
        ),
    ] {
        let text = PROJECT.replace(from, to);
        let err = runtime
            .check_str(&text, Path::new("case.toml"))
            .unwrap_err();
        assert_eq!(err.field, field, "{err}");
        assert_eq!(err.code, code, "{err}");
        assert_eq!(err.origin, "case.toml");
        assert!(!err.to_string().contains("secret"));
    }
}

#[test]
fn description_does_not_provide_a_factory() {
    let runtime = Registry::builtin().freeze();
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/consumer/project.toml");
    let err = runtime.build(file).err().unwrap();
    assert_eq!(
        (err.code, err.field.as_str()),
        ("not_implemented", "model.id")
    );
    let forecasting = PROJECT
        .replace("soft_sensor", "forecasting")
        .replace("LSTM", "Forecasting_LSTM");
    let resolved = runtime
        .check_str(&forecasting, Path::new("case.toml"))
        .unwrap();
    assert_eq!(resolved.id, "time_series:forecasting:Forecasting_LSTM");
    assert!(!resolved.callable);
}
