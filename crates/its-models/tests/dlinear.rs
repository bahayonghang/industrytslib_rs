#![cfg(feature = "dlinear")]

use candle_core::{Device, Tensor};
use its_models::dlinear::{Config, DLinear, Named};
use its_models::{Expected, PackageKind, check_package};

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
    let restored = DLinear::load_inference(&package, &config)?;
    let mut reversed = config.clone();
    reversed.channels.reverse();
    assert!(DLinear::load_inference(&package, &reversed).is_err());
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
