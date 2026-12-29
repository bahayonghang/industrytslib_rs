use std::cell::Cell;
use std::fs;
use std::path::Path;

use candle_core::{Device, Tensor};
use its_core::RunContext;
use serde_json::json;

use super::{Config, DLinear, MANIFEST, Named};

// 只在调用线程的预验和加载之间替换真实文件，避免靠休眠猜测竞态窗口。
thread_local! {
    static REPLACE: Cell<Option<(&'static str, Vec<u8>)>> = const { Cell::new(None) };
}

pub(super) fn replace_after_check(directory: &Path) {
    if let Some((file, bytes)) = REPLACE.take() {
        fs::write(directory.join(file), bytes).unwrap();
    }
}

fn checkpoint(directory: &Path) -> Result<Config, Box<dyn std::error::Error>> {
    let config = Config {
        seq_len: 1,
        pred_len: 1,
        moving_avg: 1,
        individual: false,
        channels: vec!["a".into()],
    };
    let mut weights = Named::new();
    for branch in ["Linear_Trend", "Linear_Seasonal"] {
        weights.insert(
            format!("{branch}.weight"),
            Tensor::new(&[[1f32]], &Device::Cpu)?,
        );
        weights.insert(
            format!("{branch}.bias"),
            Tensor::new(&[1f32], &Device::Cpu)?,
        );
    }
    let model = DLinear::from_named(config.clone(), weights)?;
    let state = json!({
        "scheduler":{}, "scaler":{}, "rng":{}, "sampler":{}, "progress":{"epochs":1},
        "selection":{}, "snapshot":{}, "config":{},
    });
    model.save_training(directory, &model, model.parameters(), &state)?;
    Ok(config)
}

#[test]
fn training_rejects_duplicate_keys_at_any_depth() -> Result<(), Box<dyn std::error::Error>> {
    use sha2::{Digest, Sha256};
    use std::fmt::Write as _;

    for (name, bytes) in [
        (
            "config",
            br#"{"device":"private-device","device":"cpu"}"#.as_slice(),
        ),
        ("progress", br#"{"runs":[{"epoch":1,"\u0065poch":2}]}"#),
    ] {
        let temp = tempfile::tempdir()?;
        let directory = temp.path().join("run");
        let config = checkpoint(&directory)?;
        let path = directory.join(MANIFEST);
        let mut manifest: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
        let file = &mut manifest["training_state"][name];
        let mut digest = String::new();
        for byte in Sha256::digest(bytes) {
            write!(digest, "{byte:02x}")?;
        }
        file["length"] = json!(bytes.len());
        file["sha256"] = json!(digest);
        fs::write(directory.join(format!("{name}.json")), bytes)?;
        fs::write(&path, serde_json::to_vec(&manifest)?)?;
        let err = DLinear::load_training(&directory, &config, &RunContext::new(1 << 20, None))
            .err()
            .expect("重复键不能由末项静默覆盖");
        assert_eq!((err.code, err.field.as_str()), ("invalid_package", name));
        assert_eq!(err.origin, format!("{name}.json"));
        assert!(!err.to_string().contains("private-device"));
    }
    Ok(())
}

#[test]
fn training_uses_the_original_checked_manifest() -> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let directory = temp.path().join("run");
    let config = checkpoint(&directory)?;
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(directory.join(MANIFEST))?)?;
    manifest["partitions"] = json!([]);
    REPLACE.set(Some((MANIFEST, serde_json::to_vec(&manifest)?)));
    let restored = DLinear::load_training(&directory, &config, &RunContext::new(1 << 20, None))?;
    assert_eq!(restored.state["progress"]["epochs"], 1);
    assert_eq!(restored.model.config(), &config);
    Ok(())
}

#[test]
fn training_rejects_replaced_tensors() -> Result<(), Box<dyn std::error::Error>> {
    for file in [
        "weights.safetensors",
        "best.safetensors",
        "optimizer.safetensors",
    ] {
        let temp = tempfile::tempdir()?;
        let directory = temp.path().join("run");
        let config = checkpoint(&directory)?;
        let mut bytes = fs::read(directory.join(file))?;
        let start = bytes.len() - 4;
        bytes[start..].copy_from_slice(&2f32.to_le_bytes());
        REPLACE.set(Some((file, bytes)));
        let error = DLinear::load_training(&directory, &config, &RunContext::new(1 << 20, None))
            .err()
            .expect("不能读取同长度但值已改变的张量");
        assert_eq!(error.code, "invalid_package");
        assert!(error.field.ends_with("sha256"), "{file}: {error}");
    }
    Ok(())
}

#[test]
fn training_rejects_replaced_json() -> Result<(), Box<dyn std::error::Error>> {
    let reordered =
        br#"{"pred_len":1,"seq_len":1,"moving_avg":1,"individual":false,"channels":["a"]}"#;
    for (file, bytes, field) in [
        ("structure.json", reordered.as_slice(), "sha256"),
        ("progress.json", br#"{"epochs":2}"#, "sha256"),
        ("scheduler.json", b"{} ", "length"),
    ] {
        let temp = tempfile::tempdir()?;
        let directory = temp.path().join("run");
        let config = checkpoint(&directory)?;
        REPLACE.set(Some((file, bytes.to_vec())));
        let error = DLinear::load_training(&directory, &config, &RunContext::new(1 << 20, None))
            .err()
            .expect("不能读取预验后替换的结构或训练状态");
        assert_eq!(error.code, "invalid_package");
        assert!(error.field.ends_with(field), "{file}: {error}");
    }
    Ok(())
}
