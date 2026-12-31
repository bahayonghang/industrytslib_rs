#![cfg(feature = "conv")]

use std::collections::BTreeMap;

use candle_core::{Device, Tensor};
use its_models::conv::classification::{
    LabelTable, evaluate_classification, validate_classification_target_shape,
    validate_regression_target_shape,
};
use its_models::conv::{
    Cnn1dConfig, CnnConfig, ConvErrorKind, ConvModel, ConvModelKind, ForecastingTcnConfig,
    SoftSensorTcnConfig, resolve_conv_model_for_category,
};

#[test]
fn classification_contract_rejects_unknown_label_and_broadcast_shape() {
    let table = LabelTable::new(&["low", "mid", "high"]).unwrap();
    assert_eq!(table.encode(&["low", "high"]).unwrap(), vec![0, 2]);
    assert!(table.encode(&["unknown"]).is_err());
    assert!(validate_classification_target_shape(2, &[2]).is_ok());
    assert!(validate_classification_target_shape(2, &[2, 1]).is_err());
    assert!(validate_classification_target_shape(2, &[3]).is_err());
    assert!(validate_regression_target_shape(&[2, 1], &[2, 1]).is_ok());
    assert!(validate_regression_target_shape(&[2, 1], &[2, 1, 1]).is_err());

    let logits = Tensor::from_vec(
        vec![0.1_f32, 2.0, -0.5, 1.5, 0.2, -0.1],
        (2, 3),
        &Device::Cpu,
    )
    .unwrap();
    let (pred, metrics) = evaluate_classification(&logits, &[1, 0], &table).unwrap();
    assert_eq!(pred.predicted_indices, vec![1, 0]);
    assert_eq!(pred.predicted_labels, vec!["mid", "low"]);
    assert_eq!(
        metrics.confusion_matrix,
        vec![vec![1, 0, 0], vec![0, 1, 0], vec![0, 0, 0]]
    );
    assert!((metrics.macro_f1 - (2.0 / 3.0)).abs() < 1e-6);
}

#[test]
fn resolve_conv_model_rejects_category_mismatch_and_separates_tcn_aliases() {
    assert_eq!(
        resolve_conv_model_for_category("TCN", "soft_sensor").unwrap(),
        ConvModelKind::SoftSensorTcn
    );
    assert_eq!(
        resolve_conv_model_for_category("Forecasting_TCN", "forecasting").unwrap(),
        ConvModelKind::ForecastingTcn
    );
    assert!(resolve_conv_model_for_category("CNN", "forecasting").is_err());
    assert!(resolve_conv_model_for_category("CNN1D", "soft_sensor").is_err());
    assert!(resolve_conv_model_for_category("Forecasting_TCN", "soft_sensor").is_err());
    assert!(resolve_conv_model_for_category("TCN", "forecasting").is_err());
}

#[test]
fn cnn_and_stcn_and_ftcn_and_cnn1d_reject_bad_configs_and_missing_keys() {
    let cnn_cfg = CnnConfig {
        in_channels: 3,
        out_channels: 4,
        hidden_size: 3,
        num_layers: 2,
        output_size: 1,
        dropout_rate: 0.25,
    };
    assert!(ConvModel::from_cnn(cnn_cfg, BTreeMap::new()).is_err());

    let cnn1d_cfg = Cnn1dConfig {
        enc_in: 3,
        channels: vec![4, 3],
        kernel_size: 3,
        num_class: 3,
        dropout: 0.25,
    };
    assert!(ConvModel::from_cnn1d(cnn1d_cfg, BTreeMap::new(), BTreeMap::new()).is_err());

    let ftcn_cfg = ForecastingTcnConfig {
        task_name: "unsupported_task".into(),
        seq_len: 5,
        pred_len: 2,
        enc_in: 3,
        e_layers: 2,
        moving_avg: 2,
        dropout: 0.25,
        num_class: None,
    };
    assert!(ConvModel::from_forecasting_tcn(ftcn_cfg, BTreeMap::new()).is_err());

    let stcn_cfg = SoftSensorTcnConfig {
        in_channels: 3,
        num_channels: vec![4, 3],
        out_size: 2,
        dropout_rate: 0.25,
        importance: false,
    };
    assert!(ConvModel::from_soft_sensor_tcn(stcn_cfg, BTreeMap::new()).is_err());

    let stcn_imp_cfg = SoftSensorTcnConfig {
        in_channels: 3,
        num_channels: vec![4, 3],
        out_size: 2,
        dropout_rate: 0.0,
        importance: true,
    };
    let err = ConvModel::from_soft_sensor_tcn(stcn_imp_cfg, BTreeMap::new())
        .err()
        .expect("importance=true 必须被拒绝");
    assert_eq!(err.kind, ConvErrorKind::InvalidConfig);
    assert_eq!(err.field, "importance");
}
