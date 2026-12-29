#![cfg(feature = "dlinear")]

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use candle_core::{Device, Tensor};
use its_core::RunContext;
use its_models::dlinear::{Config, DLinear, Named};
use its_models::{Expected, PackageKind, check_package};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn shared_model() -> candle_core::Result<DLinear> {
    let mut weights = Named::new();
    for branch in ["Linear_Trend", "Linear_Seasonal"] {
        weights.insert(
            format!("{branch}.weight"),
            Tensor::new(&[[1f32, 0.]], &Device::Cpu)?,
        );
        weights.insert(
            format!("{branch}.bias"),
            Tensor::new(&[0f32], &Device::Cpu)?,
        );
    }
    DLinear::from_named(
        Config {
            seq_len: 2,
            pred_len: 1,
            moving_avg: 3,
            individual: false,
            channels: vec!["a".into(), "b".into()],
        },
        weights,
    )
}

// 同步更新清单，确保反例触发载荷解析而非外层摘要检查。
fn replace_payload(
    package: &Path,
    pointer: &str,
    bytes: &[u8],
) -> Result<(), Box<dyn std::error::Error>> {
    let path = package.join("manifest.json");
    let mut manifest: Value = serde_json::from_slice(&fs::read(&path)?)?;
    let spec = manifest.pointer_mut(pointer).unwrap();
    fs::write(package.join(spec["path"].as_str().unwrap()), bytes)?;
    spec["length"] = json!(bytes.len());
    let mut digest = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(digest, "{byte:02x}")?;
    }
    spec["sha256"] = json!(digest);
    fs::write(path, serde_json::to_vec(&manifest)?)?;
    Ok(())
}

#[test]
fn inference_requires_named_structure_fields() -> Result<(), Box<dyn std::error::Error>> {
    let model = shared_model()?;
    let temporary = tempfile::tempdir()?;
    let package = temporary.path().join("forecast");
    model.save_inference(&package)?;
    replace_payload(&package, "/structure", br#"[2,1,3,false,["a","b"]]"#)?;
    let error = DLinear::load_inference(&package, model.config(), &RunContext::new(1 << 20, None))
        .err()
        .expect("位置数组不能代替具名模型结构");
    assert_eq!(error.code, "invalid_package");
    assert_eq!(error.origin, "structure.json");
    Ok(())
}

#[test]
fn structure_diagnostic_identifies_field_without_value() -> Result<(), Box<dyn std::error::Error>> {
    let model = shared_model()?;
    let temporary = tempfile::tempdir()?;
    let package = temporary.path().join("forecast");
    model.save_inference(&package)?;
    let mut structure = serde_json::to_value(model.config())?;
    structure["moving_avg"] = json!("sensitive_window");
    replace_payload(&package, "/structure", &serde_json::to_vec(&structure)?)?;
    let error = DLinear::load_inference(&package, model.config(), &RunContext::new(1 << 20, None))
        .err()
        .expect("窗口须为整数");
    assert!(!error.to_string().contains("sensitive_window"));
    assert_eq!(error.field, "moving_avg");
    assert_eq!(error.origin, "structure.json");
    Ok(())
}

#[test]
fn invalid_weight_metadata_is_redacted() -> Result<(), Box<dyn std::error::Error>> {
    let model = shared_model()?;
    let temporary = tempfile::tempdir()?;
    let package = temporary.path().join("forecast");
    model.save_inference(&package)?;
    let header = br#"{"sensitive_tensor":{"dtype":"F32","shape":[1],"data_offsets":[1,5]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&[0; 5]);
    replace_payload(&package, "/partitions/0/file", &bytes)?;
    let error = DLinear::load_inference(&package, model.config(), &RunContext::new(1 << 20, None))
        .err()
        .expect("错误张量偏移须拒绝");
    assert!(!error.to_string().contains("sensitive_tensor"));
    assert_eq!(error.field, "weights");
    assert_eq!(error.origin, "weights.safetensors");
    Ok(())
}

#[test]
fn channel_projections_reload_with_pytorch_names() -> Result<(), Box<dyn std::error::Error>> {
    let config = Config {
        seq_len: 3,
        pred_len: 1,
        moving_avg: 3,
        individual: true,
        channels: vec!["a".into(), "b".into()],
    };
    let mut weights = Named::new();
    for (name, row, bias) in [
        ("Linear_Trend.0", [1f32, 0., 0.], 1f32),
        ("Linear_Trend.1", [0., 0., 1.], -2.),
        ("Linear_Seasonal.0", [0., 1., 0.], 0.),
        ("Linear_Seasonal.1", [0., 2., 0.], 0.),
    ] {
        weights.insert(format!("{name}.weight"), Tensor::new(&[row], &Device::Cpu)?);
        weights.insert(format!("{name}.bias"), Tensor::new(&[bias], &Device::Cpu)?);
    }
    let model = DLinear::from_named(config.clone(), weights.clone())?;
    let temporary = tempfile::tempdir()?;
    let package = temporary.path().join("forecast");
    model.save_inference(&package)?;
    check_package(
        &package,
        &Expected {
            id: "time_series:forecasting:DLinear",
            task: "forecasting",
            implementation_version: "1",
            kind: PackageKind::Inference,
            columns: &config.channels,
            transforms: &[],
            partitions: &["weights".into()],
        },
    )?;
    let ctx = RunContext::new(1 << 20, None);
    let restored = DLinear::load_inference(&package, &config, &ctx)?;
    let tight = RunContext::new(ctx.peak_bytes() - 1, None);
    assert_eq!(
        DLinear::load_inference(&package, &config, &tight)
            .err()
            .unwrap()
            .code,
        "resource_exhausted"
    );
    assert_eq!(tight.used_bytes(), 0);
    let mut reversed = config.clone();
    reversed.channels.reverse();
    assert!(DLinear::load_inference(&package, &reversed, &ctx).is_err());
    // 原始存储是 [批次, 通道, 时间]，转置视图不能按连续内存展平。
    let x = Tensor::new(&[[[0f32, 9., 3.], [3., 0., 9.]]], &Device::Cpu)?.t()?;
    for m in [model, restored] {
        let y = m.forward(&x)?.prediction.to_vec3::<f32>()?;
        assert_eq!(y, [[[9., -4.]]]);
    }
    let row = weights.remove("Linear_Trend.0.weight").unwrap();
    assert!(DLinear::from_named(config.clone(), weights.clone()).is_err());
    weights.insert("Linear_Trend.0.weight".into(), row.t()?);
    assert!(DLinear::from_named(config, weights).is_err());
    Ok(())
}
