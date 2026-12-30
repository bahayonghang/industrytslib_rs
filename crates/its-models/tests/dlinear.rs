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

fn shared_model<const N: usize>(weight: [f32; N]) -> candle_core::Result<DLinear> {
    let mut weights = Named::new();
    for branch in ["Linear_Trend", "Linear_Seasonal"] {
        weights.insert(
            format!("{branch}.weight"),
            Tensor::new(&[weight], &Device::Cpu)?,
        );
        weights.insert(
            format!("{branch}.bias"),
            Tensor::new(&[0f32], &Device::Cpu)?,
        );
    }
    DLinear::from_named(
        Config {
            seq_len: N,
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
fn inference_save_budgets_weight_buffer_and_tensor_copy() -> Result<(), Box<dyn std::error::Error>>
{
    let model = shared_model([1.; 16_384])?;
    let temp = tempfile::tempdir()?;
    let package = temp.path().join("forecast");
    // 两路权重约 128 KiB，编码期间另有一个 64 KiB 的连续张量副本。
    let tight = RunContext::new(160 << 10, None);
    let error = model
        .save_inference_with_context(&package, &tight)
        .unwrap_err();
    assert_eq!(error.code, "resource_exhausted");
    assert_eq!(tight.used_bytes(), 0);
    assert!(fs::read_dir(temp.path())?.next().is_none());

    let ctx = RunContext::new(256 << 10, None);
    model.save_inference_with_context(&package, &ctx)?;
    assert!(ctx.peak_bytes() >= 192 << 10);
    assert_eq!(ctx.used_bytes(), 0);
    let run = RunContext::new(1 << 20, None);
    assert!(model.same_parameters(&DLinear::load_inference(&package, model.config(), &run)?));
    Ok(())
}

#[test]
fn inference_requires_named_structure_fields() -> Result<(), Box<dyn std::error::Error>> {
    let model = shared_model([1., 0.])?;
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
    let model = shared_model([1., 0.])?;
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
    let model = shared_model([1., 0.])?;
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
fn reloaded_prediction_obeys_batch_budget_and_cancellation()
-> Result<(), Box<dyn std::error::Error>> {
    let model = shared_model([1., 0., 0., 0., 0., 0., 0.])?;
    let temporary = tempfile::tempdir()?;
    let package = temporary.path().join("forecast");
    model.save_inference(&package)?;
    let run = RunContext::new(1 << 20, None);
    let restored = DLinear::load_inference(&package, model.config(), &run)?;
    let x = Tensor::ones((16_384, 7, 2), candle_core::DType::F32, &Device::Cpu)?;
    assert_eq!(
        restored.forward(&x, &run).err().unwrap().code,
        "resource_exhausted"
    );
    assert_eq!(run.used_bytes(), 0);
    let row = x.narrow(0, 0, 1)?;
    let tight = RunContext::new(4096, None);
    assert_eq!(
        restored.forward(&row, &tight).err().unwrap().code,
        "resource_exhausted"
    );
    assert_eq!(tight.peak_bytes(), 0);
    let input = row.force_contiguous()?;
    let result = restored.forward(&input, &tight)?;
    assert_eq!(result.values().to_vec3()?, [[[1., 1.]]]);
    assert_eq!(tight.used_bytes(), 2 * size_of::<f32>());
    let peak = tight.peak_bytes();
    // 输入、两个分支的参数、补边、趋势、残差、两路投影及最终结果。
    assert!(peak >= (14 + 16 + 18 + 28 + 6) * size_of::<f32>());
    let exact = RunContext::new(peak, None);
    let first = restored.forward(&input, &exact)?;
    assert_eq!(
        restored.forward(&input, &exact).err().unwrap().code,
        "resource_exhausted"
    );
    drop(first);
    restored.forward(&input, &exact)?;
    assert_eq!(exact.used_bytes(), 0);
    drop(result);
    assert_eq!(tight.used_bytes(), 0);
    let expired = RunContext::new(4096, Some(std::time::Instant::now()));
    assert_eq!(
        restored.forward(&input, &expired).err().unwrap().code,
        "deadline_exceeded"
    );
    assert_eq!(expired.peak_bytes(), 0);
    let invalid = input.affine(f64::NAN, 0.)?;
    assert_eq!(
        restored.forward(&invalid, &tight).err().unwrap().code,
        "tensor_error"
    );
    assert_eq!(tight.used_bytes(), 0);
    run.cancel();
    assert_eq!(
        restored.forward(&input, &run).err().unwrap().code,
        "cancelled"
    );
    assert_eq!(run.used_bytes(), 0);
    Ok(())
}

#[test]
fn independent_backward_reserves_before_computing_and_returns_only_values()
-> Result<(), Box<dyn std::error::Error>> {
    let model = shared_model([1., 0.])?;
    let x = Tensor::new(&[[[1f32, 2.], [3., 4.]]], &Device::Cpu)?;
    let target = Tensor::new(&[[[0f32, 0.]]], &Device::Cpu)?;
    let tiny = RunContext::new(1, None);
    assert_eq!(
        model.backward_mse(&x, &target, &tiny).err().unwrap().code,
        "resource_exhausted"
    );
    assert_eq!(tiny.peak_bytes(), 0);
    let run = RunContext::new(4096, None);
    let result = model.backward_mse(&x, &target, &run)?;
    assert_eq!(result.loss(), 2.5);
    assert_eq!(result.input_gradient().to_vec3()?, [[[1., 2.], [0., 0.]]]);
    assert_eq!(
        result.gradient("Linear_Trend.bias").unwrap().to_vec1()?,
        [3.]
    );
    let retained = run.used_bytes();
    let keys = result.gradients().map(|(k, _)| k.len()).sum::<usize>();
    assert!(retained >= (8 + 8 + 6 + 4 + 6) * size_of::<f32>() + keys);
    drop(result);
    assert_eq!(run.used_bytes(), 0);
    // 优化器借用的工作区仍须校验整块数据，且扣除已导出结果后不能继续按原峰值复用。
    let mut workspace = its_models::dlinear::workspace::Workspace::reserve(&run, run.peak_bytes())?;
    let result = workspace.backward_mse(&model, &x, &target)?.retain()?;
    assert_eq!(
        workspace
            .backward_mse(&model, &x, &target)
            .err()
            .unwrap()
            .code,
        "resource_exhausted"
    );
    drop(workspace);
    assert_eq!(result.input_gradient().to_vec3()?, [[[1., 2.], [0., 0.]]]);
    assert_eq!(run.used_bytes(), retained);
    drop(result);
    run.cancel();
    assert_eq!(
        model.backward_mse(&x, &target, &run).err().unwrap().code,
        "cancelled"
    );
    assert_eq!(run.used_bytes(), 0);
    Ok(())
}

#[test]
fn prediction_counts_retained_key_capacity_not_just_name_length()
-> Result<(), Box<dyn std::error::Error>> {
    let mut weights = Named::new();
    for branch in ["Linear_Trend", "Linear_Seasonal"] {
        let mut name = String::with_capacity(1 << 16);
        write!(name, "{branch}.weight")?;
        weights.insert(name, Tensor::new(&[[1f32]], &Device::Cpu)?);
        weights.insert(
            format!("{branch}.bias"),
            Tensor::new(&[0f32], &Device::Cpu)?,
        );
    }
    let model = DLinear::from_named(shared_model([1.])?.config().clone(), weights)?;
    let x = Tensor::new(&[[[1f32, 2.]]], &Device::Cpu)?;
    let limited = RunContext::new(1 << 16, None);
    assert_eq!(
        model.forward(&x, &limited).err().unwrap().code,
        "resource_exhausted"
    );
    assert_eq!(limited.peak_bytes(), 0);
    let run = RunContext::new(1 << 20, None);
    assert_eq!(model.forward(&x, &run)?.values().to_vec3()?, [[[1., 2.]]]);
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
        let y = m.forward(&x, &ctx)?.values().to_vec3()?;
        assert_eq!(y, [[[9., -4.]]]);
    }
    let row = weights.remove("Linear_Trend.0.weight").unwrap();
    assert!(DLinear::from_named(config.clone(), weights.clone()).is_err());
    weights.insert("Linear_Trend.0.weight".into(), row.t()?);
    assert!(DLinear::from_named(config, weights).is_err());
    Ok(())
}
