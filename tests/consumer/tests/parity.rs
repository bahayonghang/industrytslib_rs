use its_runtime::Registry;
use serde_json::Value;
use std::path::Path;
use std::process::Command;

#[test]
fn sdk_and_cli_resolve_the_same_unavailable_alias() {
    let project = Path::new(env!("CARGO_MANIFEST_DIR")).join("project.toml");
    let runtime = Registry::builtin().freeze();
    let sdk = runtime.check(&project).unwrap();
    assert_eq!(sdk.id, "time_series:soft_sensor:VanillaLSTM");
    assert_eq!(sdk.capabilities, ["predict"]);
    assert_eq!(sdk.unavailable.as_deref(), Some("not_implemented"));
    assert!(!sdk.callable);
    let output = Command::new(std::env::var_os("ITS_CLI").expect("set ITS_CLI to industryts-rs"))
        .arg("check")
        .arg(project)
        .output()
        .unwrap();
    assert!(output.status.success(), "{:?}", output.stderr);
    let cli: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(cli, serde_json::to_value(sdk).unwrap());
}
