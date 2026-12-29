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
fn tables_require_names_and_duplicate_keys_never_expose_comments() {
    let runtime = Registry::builtin().freeze();
    let origin = Path::new("test.toml");
    for (field, value) in [
        ("model", "['soft_sensor', 'LSTM', 'other', '1', 'predict']"),
        ("runtime", "['cpu', 'cuda']"),
        ("package", "['dir', 'inference', ['x'], [], ['p']]"),
    ] {
        let prefix = if field == "model" {
            ""
        } else {
            "[model]\ntask='soft_sensor'\nid='LSTM'\nimplementation_version='1'\ncapability='predict'"
        };
        let text = format!("schema_version=1\n{field}={value}\n{prefix}");
        let err = runtime.check_str(&text, origin).unwrap_err();
        assert_eq!((err.code, err.field.as_str()), ("invalid_type", field));
    }
    for comment in ["# CPU", "# [not-public]"] {
        let text = PROJECT.replace("[runtime]", &format!("[runtime] {comment}\ndevice='cpu'"));
        let err = runtime.check_str(&text, origin).unwrap_err();
        assert_eq!(err.field, "runtime.device");
        assert!(!err.to_string().contains("not-public"));
    }
}

#[test]
fn duplicate_keys_use_their_decoded_table_path() {
    let runtime = Registry::builtin().freeze();
    for text in [
        "runtime.device='cpu'\nruntime.device='cuda'",
        "[runtime]\ndevice='cpu'\n\"device\"='cuda'",
        "[model]\ndevice='cpu'\n[runtime]\ndevice='cpu'\ndevice='cuda'",
        "[runtime]\n__its_key_38=1\ndevice='cpu'\ndevice='cuda'",
        "[runtime]\n_=1\n'__'=2\n\"_\\u005f_\"=3\ndevice='cpu'\ndevice='cuda'",
        "runtime={ device='cpu', 'device'='cuda' }",
        "['runtime']\ndevice='cpu'\n\"dev\\u0069ce\"='cuda'",
    ] {
        let err = runtime.check_str(text, Path::new("test.toml")).unwrap_err();
        assert_eq!(
            (err.code, err.field.as_str()),
            ("invalid_toml", "runtime.device")
        );
    }
}

#[test]
fn invalid_package_expectations_fail_at_the_project_before_file_access() {
    let runtime = Registry::builtin().freeze();
    let project = format!(
        "{PROJECT}\n[package]\npath='missing'\nkind='inference'\ncolumns=['x']\ntransforms=[]\npartitions=['p']\n"
    );
    for (from, to, field) in [
        ("['x']", "[]", "package.columns"),
        ("['x']", "['x','x']", "package.columns"),
        ("['p']", "[' ']", "package.partitions"),
        ("['p']", "[]", "package.partitions"),
        (
            "transforms=[]",
            "transforms=['a','a']",
            "package.transforms",
        ),
        ("'missing'", "'D:snapshot'", "package.path"),
    ] {
        let err = runtime
            .check_str(&project.replace(from, to), Path::new("case.toml"))
            .unwrap_err();
        assert_eq!(err.origin, "case.toml");
        assert_eq!(err.field, field);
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
