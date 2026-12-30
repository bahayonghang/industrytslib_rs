#![cfg(feature = "project")]

use its_core::RunContext;
use its_runtime::project::run;
use std::fs;
use std::path::Path;

const PROJECT: &str = r#"schema_version = 1
run_id = "public-test"
id = "time_series:forecasting:DLinear"
operation = "train"
input = "absent.json"
"#;

fn failure(file: &Path, ctx: &RunContext) -> its_core::Error {
    let err = run(file, ctx).err().expect("无效项目不能成功");
    assert_eq!(ctx.used_bytes(), 0);
    err
}

#[test]
fn unsupported_capabilities_and_bad_options_fail_before_opening_input() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("project.toml");
    let ctx = RunContext::new(1 << 20, None);
    for (options, code, field) in [
        ("device='cuda'", "unsupported_device", "device"),
        ("budget=10", "unknown_field", "budget"),
        ("run_id='copy'", "invalid_toml", "run_id"),
        ("package='existing'", "conflict", "package"),
        ("", "read_input", "input"),
    ] {
        fs::write(&file, format!("{PROJECT}{options}\n")).unwrap();
        let err = failure(&file, &ctx);
        assert_eq!((err.code, err.field.as_str()), (code, field));
    }
}

#[test]
fn cancellation_and_resource_failure_leave_no_project_buffers() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("project.toml");
    fs::write(&file, PROJECT).unwrap();
    let ctx = RunContext::new(1, None);
    assert_eq!(failure(&file, &ctx).code, "resource_exhausted");
    assert_eq!(ctx.peak_bytes(), 0);
    ctx.cancel();
    assert_eq!(failure(&file, &ctx).code, "cancelled");
}
