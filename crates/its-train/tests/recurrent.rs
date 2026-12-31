#![cfg(feature = "recurrent")]

#![cfg(feature = "recurrent")]

use candle_core::{Device, Tensor};
use its_core::RunContext;
use its_models::recurrent::{
    DropoutMasks, ForecastingConfig, ModelConfig, ModelKind, NamedTensors, RecurrentModel,
    SoftSensorConfig, mask_from_bool_3d,
};
use its_train::recurrent::{TargetStarts, TrainConfig, population_mean_std, train_synthetic};

fn fill(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32 * 0.17 + seed).sin()) * 0.2)
        .collect()
}

fn t(vals: Vec<f32>, shape: &[usize]) -> Tensor {
    Tensor::from_vec(vals, shape, &Device::Cpu).unwrap()
}

fn synthetic_values() -> Vec<f64> {
    (0..64)
        .map(|i| 10.0 + (i as f64 * 0.25).sin() * 2.0 + i as f64 * 0.03)
        .collect()
}

fn base_train_cfg() -> TrainConfig {
    TrainConfig {
        batch_size: 8,
        epochs: 2,
        lr: 0.025,
        history_length: 5,
        lags: [2, 1, 0],
        split: [0, 48, 56, 64],
        target_starts: TargetStarts {
            train: (7..47).collect(),
            validation: (48..55).collect(),
            test: (56..63).collect(),
        },
    }
}

#[test]
fn population_stats_match_exact_formula() {
    let (mean, std) = population_mean_std(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    assert!((mean - 2.5).abs() < 1e-12);
    assert!((std - 1.25_f64.sqrt()).abs() < 1e-12);
}

#[test]
fn linear_and_gru_training_trace_and_strict_reload() {
    let ctx = RunContext::new(32 << 20, None);
    let values = synthetic_values();
    let cfg_train = base_train_cfg();

    // Linear（无 dropout）。
    let lin_cfg = ModelConfig::Forecasting(ForecastingConfig {
        task_name: "short_term_forecast".into(),
        seq_len: 5,
        pred_len: 2,
        enc_in: 3,
        e_layers: None,
        dropout: None,
        num_class: None,
    });
    let mut lin_params = NamedTensors::new();
    lin_params.insert("Linear.weight".into(), t(vec![0.2; 10], &[2, 5]));
    lin_params.insert("Linear.bias".into(), t(vec![0.0, 0.0], &[2]));
    let mut lin = RecurrentModel::from_named(ModelKind::Linear, lin_cfg, lin_params).unwrap();
    let masks: Vec<DropoutMasks> = (0..10).map(|_| DropoutMasks::default()).collect();
    let trace =
        train_synthetic(&ctx, &mut lin, &values, &cfg_train, &masks, "Linear.weight").unwrap();
    assert_eq!(trace.batch_losses.len(), 10);
    assert_eq!(trace.epoch_weights.len(), 2);
    assert_eq!(trace.test_prediction, trace.reloaded_prediction);
    assert_eq!(trace.incompatible_checkpoint, "RuntimeError");
    assert!((trace.selected_epoch == 1) || (trace.selected_epoch == 2));

    // GRU（多层 + 显式掩码）。
    let gru_cfg = ModelConfig::SoftSensor(SoftSensorConfig {
        in_channels: 3,
        hidden_size: 4,
        output_size: 1,
        num_layers: 2,
        dropout_rate: 0.25,
        bidirectional: Some(false),
        task_name: None,
    });
    let mut g_params = NamedTensors::new();
    for l in 0..2 {
        let in_dim = if l == 0 { 3 } else { 4 };
        g_params.insert(
            format!("gru.weight_ih_l{l}"),
            t(fill(12 * in_dim, l as f32), &[12, in_dim]),
        );
        g_params.insert(
            format!("gru.weight_hh_l{l}"),
            t(fill(12 * 4, 0.5 + l as f32), &[12, 4]),
        );
        g_params.insert(format!("gru.bias_ih_l{l}"), t(fill(12, 0.1), &[12]));
        g_params.insert(format!("gru.bias_hh_l{l}"), t(fill(12, 0.2), &[12]));
    }
    g_params.insert("fc.weight".into(), t(fill(4, 0.3), &[1, 4]));
    g_params.insert("fc.bias".into(), t(vec![0.05], &[1]));
    let mut gru = RecurrentModel::from_named(ModelKind::Gru, gru_cfg, g_params).unwrap();
    let mask_tensor = mask_from_bool_3d(&vec![vec![vec![true, false, true, true]; 5]; 8]).unwrap();
    let gru_masks: Vec<DropoutMasks> = (0..10)
        .map(|_| DropoutMasks {
            interlayer: vec![mask_tensor.clone()],
            readout: Some(mask_tensor.clone()),
        })
        .collect();
    let g_trace = train_synthetic(
        &ctx,
        &mut gru,
        &values,
        &cfg_train,
        &gru_masks,
        "gru.weight_ih_l0",
    )
    .unwrap();
    assert_eq!(g_trace.batch_losses.len(), 10);
    assert_eq!(g_trace.test_prediction, g_trace.reloaded_prediction);
    assert_eq!(g_trace.incompatible_checkpoint, "RuntimeError");
}
