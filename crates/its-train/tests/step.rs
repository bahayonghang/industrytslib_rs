#![cfg(feature = "dlinear")]

use candle_core::{Device, Tensor};
use its_core::RunContext;
use its_models::dlinear::{Config, DLinear, Named};
use its_train::dlinear::Sgd;

#[test]
fn batch_mean_gradient_updates_both_biases() -> Result<(), Box<dyn std::error::Error>> {
    let config = Config {
        seq_len: 1,
        pred_len: 1,
        moving_avg: 1,
        individual: false,
        channels: vec!["temperature".into()],
    };
    let mut weights = Named::new();
    for prefix in ["Linear_Trend", "Linear_Seasonal"] {
        weights.insert(
            format!("{prefix}.weight"),
            Tensor::new(&[[1f32]], &Device::Cpu)?,
        );
        weights.insert(
            format!("{prefix}.bias"),
            Tensor::new(&[0f32], &Device::Cpu)?,
        );
    }
    let mut model = DLinear::from_named(config, weights)?;
    let mut optimizer = Sgd::new(0.1, 0.)?;
    let x = Tensor::new(&[[[1f32]], [[2.]]], &Device::Cpu)?;
    let run = RunContext::new(1 << 20, None);
    let step = optimizer.step(&run, &mut model, &x, &x.zeros_like()?)?;
    assert_eq!(step.loss, 2.5);
    assert_eq!(step.input_gradient.to_vec3::<f32>()?, [[[1.]], [[2.]]]);
    assert_eq!(
        step.gradients["Linear_Trend.weight"].to_vec2::<f32>()?,
        [[5.]]
    );
    assert_eq!(
        step.gradients["Linear_Seasonal.weight"].to_vec2::<f32>()?,
        [[0.]]
    );
    let y = model
        .forward(&x)?
        .prediction
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert!((y[0] + 0.1).abs() < 1e-6 && (y[1] - 0.4).abs() < 1e-6);
    Ok(())
}

#[test]
fn strided_training_preserves_input_gradient_and_named_updates()
-> Result<(), Box<dyn std::error::Error>> {
    let config = Config {
        seq_len: 3,
        pred_len: 1,
        moving_avg: 3,
        individual: false,
        channels: vec!["a".into(), "b".into()],
    };
    let mut weights = Named::new();
    for (branch, row) in [
        ("Linear_Trend", [1f32, 0., 0.]),
        ("Linear_Seasonal", [0., 0., -1.]),
    ] {
        weights.insert(
            format!("{branch}.weight"),
            Tensor::new(&[row], &Device::Cpu)?,
        );
        weights.insert(
            format!("{branch}.bias"),
            Tensor::new(&[0f32], &Device::Cpu)?,
        );
    }
    let mut model = DLinear::from_named(config, weights)?;
    let raw = Tensor::new(&[[[0f32, 9., 3., 2.], [3., 0., 9., -1.]]], &Device::Cpu)?.t()?;
    let input = raw.narrow(1, 0, 3)?;
    let target = raw.narrow(1, 3, 1)?;
    let run = RunContext::new(1 << 20, None);
    let step = Sgd::new(0.25, 0.)?.step(&run, &mut model, &input, &target)?;
    // 预测为首个趋势减去末个残差，按时间的导数为 (2, 2, -1) / 3。
    assert_eq!(step.forward.prediction.to_vec3::<f32>()?, [[[5., -1.]]]);
    assert_eq!(
        step.input_gradient.to_vec3::<f32>()?,
        [[[2., 0.], [2., 0.], [-1., 0.]]]
    );
    assert_eq!(
        model.parameters()["Linear_Trend.weight"].to_vec2::<f32>()?,
        [[-1.25, -3., -3.75]]
    );
    Ok(())
}
