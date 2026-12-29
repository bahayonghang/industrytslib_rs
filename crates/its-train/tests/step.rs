#![cfg(feature = "dlinear")]

use candle_core::{Device, Tensor};
use its_core::RunContext;
use its_models::dlinear::{Config, DLinear, Named};
use its_train::dlinear::Sgd;

fn scalar_model(window: usize) -> candle_core::Result<DLinear> {
    let config = Config {
        seq_len: 1,
        pred_len: 1,
        moving_avg: window,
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
    DLinear::from_named(config, weights)
}

#[test]
fn scalar_batch_fits_but_its_padded_window_exceeds_the_request()
-> Result<(), Box<dyn std::error::Error>> {
    let model = scalar_model(3)?;
    let batch = Tensor::ones((100_000, 1, 1), candle_core::DType::F32, &Device::Cpu)?;
    let run = RunContext::new(1 << 20, None);
    assert_eq!(
        model.forward(&batch, &run).err().unwrap().code,
        "resource_exhausted"
    );
    assert_eq!(
        model
            .input_gradient(&batch, &batch, &run)
            .err()
            .unwrap()
            .code,
        "resource_exhausted"
    );
    assert_eq!(run.peak_bytes(), 0);
    let row = batch.narrow(0, 0, 1)?;
    assert_eq!(model.forward(&row, &run)?.values().to_vec3()?, [[[1.]]]);
    assert_eq!(run.used_bytes(), 0);
    Ok(())
}

#[test]
fn individual_momentum_reserves_named_parameters_before_updating()
-> Result<(), Box<dyn std::error::Error>> {
    let mut config = scalar_model(1)?.config().clone();
    config.individual = true;
    config.channels = (0..1024).map(|i| format!("ch{i}")).collect();
    let mut weights = Named::new();
    for i in 0..1024 {
        for branch in ["Linear_Trend", "Linear_Seasonal"] {
            weights.insert(
                format!("{branch}.{i}.weight"),
                Tensor::new(&[[1f32]], &Device::Cpu)?,
            );
            weights.insert(
                format!("{branch}.{i}.bias"),
                Tensor::new(&[0f32], &Device::Cpu)?,
            );
        }
    }
    let mut model = DLinear::from_named(config, weights)?;
    let initial = model.clone();
    let mut optimizer = Sgd::new(0.1, 0.8)?;
    let x = Tensor::from_vec(vec![1f32; 1024], (1, 1, 1024), &Device::Cpu)?;
    let target = Tensor::from_vec(vec![0f32; 1024], (1, 1, 1024), &Device::Cpu)?;
    let limited = RunContext::new(200 * 1024, None);
    let error = optimizer
        .step(&limited, &mut model, &x, &target)
        .err()
        .expect("逐列参数和动量超限");
    assert_eq!(error.code, "resource_exhausted");
    assert_eq!(limited.peak_bytes(), 0);
    assert!(initial.same_parameters(&model));
    let run = RunContext::new(1 << 26, None);
    let result = optimizer.step(&run, &mut model, &x, &target)?;
    assert_eq!(
        result
            .gradient("Linear_Trend.1023.bias")
            .unwrap()
            .to_vec1()?,
        [2. / 1024.]
    );
    let keys = result.gradients().map(|(k, _)| k.len()).sum::<usize>();
    assert!(run.used_bytes() >= keys + 4096 * size_of::<Tensor>() + 1024 * 11 * size_of::<f32>());
    drop(result);
    assert_eq!(run.used_bytes(), 0);
    Ok(())
}

#[test]
fn updating_does_not_duplicate_large_channel_names() -> Result<(), Box<dyn std::error::Error>> {
    let mut config = scalar_model(1)?.config().clone();
    config.channels = vec!["x".repeat(1 << 20)];
    let mut weights = Named::new();
    for branch in ["Linear_Trend", "Linear_Seasonal"] {
        weights.insert(
            format!("{branch}.weight"),
            Tensor::new(&[[1f32]], &Device::Cpu)?,
        );
        weights.insert(
            format!("{branch}.bias"),
            Tensor::new(&[0f32], &Device::Cpu)?,
        );
    }
    let mut model = DLinear::from_named(config, weights)?;
    let initial = model.clone();
    let run = RunContext::new(4096, None);
    let input = Tensor::new(&[[[2f32]]], &Device::Cpu)?;
    Sgd::new(0.1, 0.)?.step(&run, &mut model, &input, &input.zeros_like()?)?;
    assert!(!initial.same_parameters(&model));
    assert!(std::ptr::eq(initial.config(), model.config()));
    assert_eq!(run.used_bytes(), 0);
    Ok(())
}

#[test]
fn step_reserves_backprop_before_mutation_and_charges_the_result()
-> Result<(), Box<dyn std::error::Error>> {
    let mut model = scalar_model(9)?;
    let mut optimizer = Sgd::new(0.1, 0.8)?;
    let x = Tensor::new(&[[[1f32]], [[2.]]], &Device::Cpu)?;
    let target = x.zeros_like()?;
    let run = RunContext::new(1 << 20, None);
    optimizer.step(&run, &mut model, &x, &target)?;
    let before = model.encode()?;
    let mut reference = model.clone();
    let mut control = optimizer.clone();
    // 18 个补边值、趋势、残差、两路投影、预测、输入梯度和四个参数梯度。
    let result_bytes = (18 + 6 * 2 + 4) * size_of::<f32>();
    for bytes in [0, 1, result_bytes] {
        let limited = RunContext::new(bytes, None);
        let error = optimizer
            .step(&limited, &mut model, &x, &target)
            .err()
            .expect("配额不足时不能提交训练步");
        assert_eq!(error.code, "resource_exhausted");
        assert_eq!(limited.used_bytes(), 0);
        assert_eq!(model.encode()?, before);
    }
    let actual = optimizer.step(&run, &mut model, &x, &target)?;
    // 数值外还保留按名查询梯度的映射和键。
    assert!(
        run.used_bytes() >= result_bytes + actual.gradients().map(|(k, _)| k.len()).sum::<usize>()
    );
    assert!(run.peak_bytes() > run.used_bytes());
    let expected = control.step(&RunContext::new(1 << 20, None), &mut reference, &x, &target)?;
    assert_eq!(actual.loss(), expected.loss());
    assert_eq!(model.encode()?, reference.encode()?);
    drop(actual);
    assert_eq!(run.used_bytes(), 0);
    Ok(())
}

#[test]
fn momentum_cannot_follow_different_names_or_shapes() -> Result<(), Box<dyn std::error::Error>> {
    let run = RunContext::new(1 << 20, None);
    let mut model = scalar_model(1)?;
    let x = Tensor::new(&[[[2f32]]], &Device::Cpu)?;
    let target = x.zeros_like()?;
    let mut optimizer = Sgd::new(0.1, 0.8)?;
    optimizer.step(&run, &mut model, &x, &target)?;
    let mut expected = model.clone();
    let mut control = optimizer.clone();
    for (individual, length) in [(true, 1), (false, 2)] {
        let mut config = model.config().clone();
        config.individual = individual;
        config.seq_len = length;
        let mut weights = Named::new();
        for branch in ["Linear_Trend", "Linear_Seasonal"] {
            let prefix = if individual {
                format!("{branch}.0")
            } else {
                branch.to_string()
            };
            weights.insert(
                format!("{prefix}.weight"),
                Tensor::from_vec(vec![1f32; length], (1, length), &Device::Cpu)?,
            );
            weights.insert(
                format!("{prefix}.bias"),
                Tensor::new(&[0f32], &Device::Cpu)?,
            );
        }
        let mut other = DLinear::from_named(config, weights)?;
        let before = other.encode()?;
        let input = Tensor::from_vec(vec![1f32; length], (1, length, 1), &Device::Cpu)?;
        let error = optimizer
            .step(&run, &mut other, &input, &target)
            .err()
            .unwrap();
        assert_eq!(error.field, "optimizer");
        assert_eq!(other.encode()?, before);
        assert_eq!(run.used_bytes(), 0);
    }
    optimizer.step(&run, &mut model, &x, &target)?;
    control.step(&run, &mut expected, &x, &target)?;
    assert_eq!(model.encode()?, expected.encode()?);
    Ok(())
}

#[test]
fn step_does_not_share_padding_with_a_mutable_input() -> Result<(), Box<dyn std::error::Error>> {
    let mut model = scalar_model(1)?;
    let run = RunContext::new(1 << 20, None);
    let input = candle_core::Var::new(&[[[1f32]]], &Device::Cpu)?;
    let zeros = input.zeros_like()?;
    let step = Sgd::new(0.1, 0.)?.step(&run, &mut model, &input, &zeros)?;
    input.set(&zeros)?;
    assert_eq!(step.padded().to_vec3()?, [[[1.]]]);
    Ok(())
}

#[test]
fn batch_mean_gradient_updates_both_biases() -> Result<(), Box<dyn std::error::Error>> {
    let mut model = scalar_model(1)?;
    let mut optimizer = Sgd::new(0.1, 0.)?;
    let x = Tensor::new(&[[[1f32]], [[2.]]], &Device::Cpu)?;
    let run = RunContext::new(1 << 20, None);
    // 预测和对输入的求导均只给出数值，不向调用者交出可遍历的计算图。
    let input = candle_core::Var::from_tensor(&x)?;
    let gradient = model.input_gradient(&input, &x.ones_like()?, &run)?;
    assert_eq!(gradient.values().to_vec3()?, [[[1.]], [[1.]]]);
    assert_eq!(run.used_bytes(), 2 * size_of::<f32>());
    drop(gradient);
    let step = optimizer.step(&run, &mut model, &x, &x.zeros_like()?)?;
    assert_eq!(step.loss(), 2.5);
    assert_eq!(step.input_gradient().to_vec3()?, [[[1.]], [[2.]]]);
    assert_eq!(
        step.gradient("Linear_Trend.weight").unwrap().to_vec2()?,
        [[5.]]
    );
    assert_eq!(
        step.gradient("Linear_Seasonal.weight").unwrap().to_vec2()?,
        [[0.]]
    );
    let y = model.forward(&x, &run)?.values().to_vec3()?;
    assert!((y[0][0][0] + 0.1).abs() < 1e-6 && (y[1][0][0] - 0.4).abs() < 1e-6);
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
    let mut copy = step.prediction().to_vec3()?;
    copy[0][0][0] = 0.;
    assert_eq!(step.prediction().to_vec3()?, [[[5., -1.]]]);
    assert_eq!(
        step.input_gradient().to_vec3()?,
        [[[2., 0.], [2., 0.], [-1., 0.]]]
    );
    assert_eq!(
        model
            .parameters()
            .get("Linear_Trend.weight")
            .unwrap()
            .to_vec2()?,
        [[-1.25, -3., -3.75]]
    );
    drop(step);
    assert_eq!(run.used_bytes(), 0);
    assert_eq!(copy, [[[0., -1.]]]);
    Ok(())
}
