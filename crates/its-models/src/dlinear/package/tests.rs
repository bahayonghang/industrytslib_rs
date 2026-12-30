use std::cell::Cell;
use std::fs;
use std::path::Path;

use candle_core::{Device, Tensor};
use its_core::RunContext;
use serde_json::json;
use sha2::{Digest, Sha256};

use super::{Config, DLinear, MANIFEST, Named};
use crate::PackagePin;

// 只在调用线程的预验和加载之间替换真实文件，避免靠休眠猜测竞态窗口。
thread_local! {
    static REPLACE: Cell<Option<(&'static str, Vec<u8>)>> = const { Cell::new(None) };
    static CANCEL_BEFORE_PUBLISH: Cell<Option<RunContext>> = const { Cell::new(None) };
}

pub(super) fn replace_after_check(directory: &Path) {
    if let Some((file, bytes)) = REPLACE.take() {
        fs::write(directory.join(file), bytes).unwrap();
    }
}

pub(super) fn cancel_before_publish() {
    if let Some(ctx) = CANCEL_BEFORE_PUBLISH.take() {
        ctx.cancel();
    }
}

fn shared_model(channel: String) -> candle_core::Result<DLinear> {
    let config = Config {
        seq_len: 1,
        pred_len: 1,
        moving_avg: 1,
        individual: false,
        channels: vec![channel],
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
    DLinear::from_named(config, weights)
}

fn checkpoint(directory: &Path) -> Result<Config, Box<dyn std::error::Error>> {
    let model = shared_model("a".into())?;
    let state = json!({
        "scheduler":{}, "scaler":{}, "rng":{}, "sampler":{}, "progress":{"epochs":1},
        "selection":{}, "snapshot":{}, "config":{},
    });
    model.save_training(directory, &model, &model.parameters, &state)?;
    Ok(model.config().clone())
}

#[test]
fn inference_save_budgets_escaped_columns_and_verification()
-> Result<(), Box<dyn std::error::Error>> {
    let model = shared_model("\u{1}".repeat(4096) + "x")?;
    let temp = tempfile::tempdir()?;
    let dir = temp.path().join("forecast");
    // 第一档连结构 JSON 都放不下，第二档能编码，但放不下清单校验工作区。
    for limit in [8 << 10, 256 << 10] {
        let ctx = RunContext::new(limit, None);
        let error = model.save_inference_with_context(&dir, &ctx).unwrap_err();
        assert_eq!(error.code, "resource_exhausted");
        if limit == 8 << 10 {
            assert_eq!(ctx.peak_bytes(), 0);
        } else {
            assert!(ctx.peak_bytes() >= 6 * 4096);
        }
        assert_eq!(ctx.used_bytes(), 0);
        assert!(fs::read_dir(temp.path())?.next().is_none());
    }

    let ctx = RunContext::new(4 << 20, None);
    model.save_inference_with_context(&dir, &ctx)?;
    assert!(ctx.peak_bytes() > 256 << 10);
    assert_eq!(ctx.used_bytes(), 0);
    let (loaded, permit) = DLinear::load_reserved(&dir, model.config(), &ctx)?;
    assert!(model.same_parameters(&loaded));
    assert!(ctx.used_bytes() >= 4096 + 4 * size_of::<f32>());
    drop(loaded);
    drop(permit);
    assert_eq!(ctx.used_bytes(), 0);
    Ok(())
}

#[test]
fn cancellation_after_verification_discards_staging_directory()
-> Result<(), Box<dyn std::error::Error>> {
    let model = shared_model("a".into())?;
    let temp = tempfile::tempdir()?;
    let dir = temp.path().join("forecast");
    let ctx = RunContext::new(1 << 20, None);
    CANCEL_BEFORE_PUBLISH.set(Some(ctx.clone()));
    let error = model.save_inference_with_context(&dir, &ctx).unwrap_err();
    assert_eq!(error.code, "cancelled");
    assert_eq!(ctx.used_bytes(), 0);
    assert!(fs::read_dir(temp.path())?.next().is_none());
    Ok(())
}

#[test]
fn pinned_package_and_flat_forecast_hold_separate_permits() -> Result<(), Box<dyn std::error::Error>>
{
    let temp = tempfile::tempdir()?;
    let train = temp.path().join("training");
    let config = checkpoint(&train)?;
    let ctx = RunContext::new(1 << 20, None);
    let dir = temp.path().join("frozen");
    DLinear::load_training(&train, &config, &ctx)?
        .restore(|model, _, _, _| model.save_inference(&dir))?;
    let manifest = fs::read(dir.join(MANIFEST))?;
    let pin = PackagePin {
        version: "frozen",
        manifest: Sha256::digest(manifest).into(),
    };
    let package = DLinear::load_pinned(&dir, &config, pin, &ctx)?;
    let held = ctx.used_bytes();
    assert!(held >= 4 * size_of::<f32>());
    let prediction = package.predict_flat(&[1., 2.], &ctx)?;
    assert_eq!(prediction.values(), &[3., 4.]);
    assert_eq!(ctx.used_bytes(), held + 2 * size_of::<f64>());
    drop(package);
    assert_eq!(ctx.used_bytes(), 2 * size_of::<f64>());
    drop(prediction);
    assert_eq!(ctx.used_bytes(), 0);
    let pin = PackagePin {
        version: "frozen",
        manifest: [0; 32],
    };
    let error = DLinear::load_pinned(&dir, &config, pin, &ctx)
        .err()
        .expect("错误清单摘要不应加载");
    assert_eq!(error.field, "manifest.sha256");
    assert_eq!(ctx.used_bytes(), 0);
    Ok(())
}

#[test]
fn checkpoint_budget_includes_previously_decoded_partitions()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path().join("training");
    let n = 256;
    let config = Config {
        seq_len: n,
        pred_len: n,
        moving_avg: 1,
        individual: false,
        channels: vec!["x".into()],
    };
    let mut weights = Named::new();
    for name in ["Linear_Seasonal", "Linear_Trend"] {
        weights.insert(
            format!("{name}.weight"),
            Tensor::zeros((n, n), candle_core::DType::F32, &Device::Cpu)?,
        );
        weights.insert(
            format!("{name}.bias"),
            Tensor::zeros(n, candle_core::DType::F32, &Device::Cpu)?,
        );
    }
    let model = DLinear::from_named(config.clone(), weights)?;
    let state = json!({"scheduler":{}, "scaler":{}, "rng":{}, "sampler":{}, "progress":{}, "selection":{}, "snapshot":{}, "config":{}});
    model.save_training(&dir, &model, &model.parameters, &state)?;
    // 单组约 514 KiB，额度能解码任一组，却不够同时存放三组参数和动量文件。
    let small = RunContext::new(1850 * 1024, None);
    let error = DLinear::load_training(&dir, &config, &small)
        .err()
        .expect("整包峰值超过额度");
    assert_eq!(error.code, "resource_exhausted");
    assert_eq!(small.used_bytes(), 0);
    let large = RunContext::new(4 << 20, None);
    let restored = DLinear::load_training(&dir, &config, &large)?;
    assert!(large.used_bytes() >= 3 * 2 * (n * n + n) * size_of::<f32>());
    restored.restore(|current, best, velocity, _| {
        assert!(large.used_bytes() >= 3 * 2 * (n * n + n) * size_of::<f32>());
        assert!(current.same_parameters(&best));
        assert_eq!(velocity.len(), 4);
        Ok(())
    })?;
    assert_eq!(large.used_bytes(), 0);
    Ok(())
}

#[test]
fn training_requires_finite_f32_momentum_matching_the_model()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let directory = temp.path().join("valid");
    let config = checkpoint(&directory)?;
    let ctx = RunContext::new(1 << 20, None);
    let loaded = DLinear::load_training(&directory, &config, &ctx)?;
    for (name, value) in [
        ("infinite", Tensor::new(&[f32::INFINITY], &Device::Cpu)?),
        ("dtype", Tensor::new(&[1f64], &Device::Cpu)?),
        ("dimension", Tensor::new(&[[1f32]], &Device::Cpu)?),
    ] {
        let mut velocity = loaded.velocity.clone();
        velocity.insert("Linear_Trend.bias".into(), value);
        let dir = temp.path().join(name);
        loaded
            .model
            .save_training(&dir, &loaded.best, &velocity, &loaded.state)?;
        let error = DLinear::load_training(&dir, &config, &ctx)
            .err()
            .expect("不应接受不兼容的动量");
        assert_eq!(error.field, "optimizer");
    }
    Ok(())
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
