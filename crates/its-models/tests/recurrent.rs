#![cfg(feature = "recurrent")]

use std::collections::BTreeMap;

use candle_core::{Device, Tensor};
use its_core::RunContext;
use its_models::recurrent::{
    ErrorKind, FORECASTING_LSTM_ID, ForecastingConfig, GRU_ID, LINEAR_ID, ModelConfig, ModelKind,
    RecurrentModel, SoftSensorConfig, VANILLA_LSTM_ID, resolve_model, resolve_model_for_category,
};
use its_nn::recurrent::NamedTensors;

fn t(vals: Vec<f32>, shape: &[usize]) -> Tensor {
    Tensor::from_vec(vals, shape, &Device::Cpu).unwrap()
}

fn fill(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32 * 0.23 + seed).sin()) * 0.3)
        .collect()
}

fn linear_params(seq_len: usize, pred_len: usize) -> NamedTensors {
    let mut m = NamedTensors::new();
    m.insert(
        "Linear.weight".into(),
        t(fill(pred_len * seq_len, 0.1), &[pred_len, seq_len]),
    );
    m.insert("Linear.bias".into(), t(fill(pred_len, 0.2), &[pred_len]));
    m
}

fn lstm_params(prefix: &str, in_dim: usize, hidden: usize, layers: usize) -> NamedTensors {
    let mut m = NamedTensors::new();
    for l in 0..layers {
        let d = if l == 0 { in_dim } else { hidden };
        m.insert(
            format!("{prefix}weight_ih_l{l}"),
            t(fill(4 * hidden * d, 0.1 + l as f32), &[4 * hidden, d]),
        );
        m.insert(
            format!("{prefix}weight_hh_l{l}"),
            t(
                fill(4 * hidden * hidden, 0.2 + l as f32),
                &[4 * hidden, hidden],
            ),
        );
        m.insert(
            format!("{prefix}bias_ih_l{l}"),
            t(fill(4 * hidden, 0.3 + l as f32), &[4 * hidden]),
        );
        m.insert(
            format!("{prefix}bias_hh_l{l}"),
            t(fill(4 * hidden, 0.4 + l as f32), &[4 * hidden]),
        );
    }
    m
}

#[test]
fn bare_lstm_alias_and_cross_category_guards() {
    assert_eq!(resolve_model("LSTM").unwrap(), ModelKind::VanillaLstm);
    assert_eq!(resolve_model("VanillaLSTM").unwrap().id(), VANILLA_LSTM_ID);
    assert_eq!(
        resolve_model("Forecasting_LSTM").unwrap().id(),
        FORECASTING_LSTM_ID
    );
    assert_eq!(resolve_model("GRU").unwrap().id(), GRU_ID);
    assert_eq!(resolve_model("Linear").unwrap().id(), LINEAR_ID);

    let err = resolve_model_for_category("LSTM", "forecasting").unwrap_err();
    assert_eq!(err.kind, ErrorKind::WrongCallType);
    assert_eq!(err.python_error_name(), "TypeError");

    let err = resolve_model_for_category("Forecasting_LSTM", "soft_sensor").unwrap_err();
    assert_eq!(err.kind, ErrorKind::WrongTaskValue);
    assert_eq!(err.python_error_name(), "ValueError");

    let wrong_forecast = ModelConfig::Forecasting(ForecastingConfig {
        task_name: "soft_sensor".into(),
        seq_len: 5,
        pred_len: 2,
        enc_in: 3,
        e_layers: Some(2),
        dropout: Some(0.25),
        num_class: None,
    });
    let err =
        RecurrentModel::from_named(ModelKind::ForecastingLstm, wrong_forecast, BTreeMap::new())
            .unwrap_err();
    assert_eq!(err.python_error_name(), "ValueError");

    let wrong_sensor = ModelConfig::SoftSensor(SoftSensorConfig {
        in_channels: 3,
        hidden_size: 4,
        output_size: 1,
        num_layers: 2,
        dropout_rate: 0.25,
        bidirectional: None,
        task_name: Some("short_term_forecast".into()),
    });
    let err = RecurrentModel::from_named(ModelKind::VanillaLstm, wrong_sensor, BTreeMap::new())
        .unwrap_err();
    assert_eq!(err.python_error_name(), "TypeError");
}

#[test]
fn variable_axis_vs_shared_linear_and_width_errors() {
    let ctx = RunContext::new(16 << 20, None);
    let x = t(fill(2 * 5 * 3, 0.5), &[2, 5, 3]);
    let x_perm = Tensor::cat(
        &[
            &x.narrow(2, 2, 1).unwrap(),
            &x.narrow(2, 0, 1).unwrap(),
            &x.narrow(2, 1, 1).unwrap(),
        ],
        2,
    )
    .unwrap()
    .contiguous()
    .unwrap();

    // Linear 跨通道共享权重：重排输入通道后输出同步重排。
    let lin_cfg = ModelConfig::Forecasting(ForecastingConfig {
        task_name: "short_term_forecast".into(),
        seq_len: 5,
        pred_len: 2,
        enc_in: 3,
        e_layers: None,
        dropout: None,
        num_class: None,
    });
    let lin = RecurrentModel::from_named(ModelKind::Linear, lin_cfg, linear_params(5, 2)).unwrap();
    let y_lin = lin.forward_eval(&x, None, &ctx).unwrap();
    let y_lin_p = lin.forward_eval(&x_perm, None, &ctx).unwrap();
    let y_lin_aligned = Tensor::cat(
        &[
            &y_lin.narrow(2, 2, 1).unwrap(),
            &y_lin.narrow(2, 0, 1).unwrap(),
            &y_lin.narrow(2, 1, 1).unwrap(),
        ],
        2,
    )
    .unwrap()
    .to_vec3::<f32>()
    .unwrap();
    assert_eq!(y_lin_aligned, y_lin_p.to_vec3::<f32>().unwrap());
    let bad_len = t(fill(2 * 4 * 3, 0.1), &[2, 4, 3]);
    assert_eq!(
        lin.forward_eval(&bad_len, None, &ctx).unwrap_err().kind,
        ErrorKind::Width
    );

    // Forecasting_LSTM 沿变量轴递推：重排变量顺序后输出不能按同样置换对齐。
    let fl_cfg = ModelConfig::Forecasting(ForecastingConfig {
        task_name: "short_term_forecast".into(),
        seq_len: 5,
        pred_len: 2,
        enc_in: 3,
        e_layers: Some(2),
        dropout: Some(0.25),
        num_class: None,
    });
    let fl = RecurrentModel::from_named(
        ModelKind::ForecastingLstm,
        fl_cfg,
        lstm_params("lstm.", 5, 2, 2),
    )
    .unwrap();
    let y_fl = fl.forward_eval(&x, None, &ctx).unwrap();
    let y_fl_p = fl.forward_eval(&x_perm, None, &ctx).unwrap();
    let y_fl_aligned = Tensor::cat(
        &[
            &y_fl.narrow(2, 2, 1).unwrap(),
            &y_fl.narrow(2, 0, 1).unwrap(),
            &y_fl.narrow(2, 1, 1).unwrap(),
        ],
        2,
    )
    .unwrap()
    .to_vec3::<f32>()
    .unwrap();
    assert_ne!(y_fl_aligned, y_fl_p.to_vec3::<f32>().unwrap());
}

#[test]
fn inference_package_and_checkpoint_strict_reload() {
    let ctx = RunContext::new(16 << 20, None);
    let cfg = ModelConfig::SoftSensor(SoftSensorConfig {
        in_channels: 3,
        hidden_size: 4,
        output_size: 1,
        num_layers: 1,
        dropout_rate: 0.0,
        bidirectional: None,
        task_name: None,
    });
    let mut params = lstm_params("lstm.", 3, 4, 1);
    params.insert("head.weight".into(), t(fill(4, 0.7), &[1, 4]));
    params.insert("head.bias".into(), t(vec![0.1], &[1]));
    let model =
        RecurrentModel::from_named(ModelKind::VanillaLstm, cfg.clone(), params.clone()).unwrap();
    let x = t(fill(2 * 5 * 3, 0.9), &[2, 5, 3]);
    let expected = model
        .forward_eval(&x, None, &ctx)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();

    let tmp = tempfile::tempdir().unwrap();
    let pkg_dir = tmp.path().join("v1");
    model.save_inference(&pkg_dir, Some(&ctx)).unwrap();
    let loaded =
        RecurrentModel::load_inference(&pkg_dir, ModelKind::VanillaLstm, &cfg, &ctx).unwrap();
    assert_eq!(
        loaded
            .forward_eval(&x, None, &ctx)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap(),
        expected
    );

    // 缺失参数键必须被严格重载拒绝。
    params.remove("lstm.weight_ih_l0");
    let bad_bytes = safetensors::serialize(&params, None).unwrap();
    let err = RecurrentModel::decode_safetensors_strict(ModelKind::VanillaLstm, cfg, &bad_bytes)
        .unwrap_err();
    assert_eq!(err.kind, ErrorKind::IncompatibleCheckpoint);
    assert_eq!(err.python_error_name(), "RuntimeError");
}
