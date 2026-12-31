#![cfg(all(feature = "conv", feature = "future-cv"))]
//! 无 Python `PATH` 纯 Rust 加载 9 份离线转换的 `4.0.1-cpu-3` `.safetensors` 权重核验。

use std::collections::BTreeMap;
use std::path::PathBuf;

use candle_core::{Device, Tensor};
use its_models::conv::package::decode_conv_safetensors;
use its_models::conv::{
    CNN_ID, CNN1D_ID, Cnn1dConfig, CnnConfig, ConvConfig, ConvModel, ConvModelKind,
    FORECASTING_TCN_ID, ForecastingTcnConfig, SOFT_SENSOR_TCN_ID, SoftSensorTcnConfig,
};
use its_models::future_cv::{
    Buffers, FUTURE_CV_GRU_ENC_DEC_ID, FutureCvConfig, FutureCvInputs, FutureCvModel,
    FutureCvOutput, Named,
};
use serde_json::Value;

fn json_shape(v: &Value) -> Vec<usize> {
    let mut shape = Vec::new();
    let mut cur = v;
    while let Some(arr) = cur.as_array() {
        shape.push(arr.len());
        if let Some(first) = arr.first() {
            cur = first;
        } else {
            break;
        }
    }
    shape
}

fn json_flatten_f32(v: &Value, out: &mut Vec<f32>) {
    match v {
        Value::Number(n) => out.push(n.as_f64().expect("finite number") as f32),
        Value::Array(arr) => {
            for item in arr {
                json_flatten_f32(item, out);
            }
        }
        other => panic!("unexpected json tensor value: {other:?}"),
    }
}

fn parse_tensor(v: &Value) -> Tensor {
    let shape = json_shape(v);
    let mut data = Vec::new();
    json_flatten_f32(v, &mut data);
    Tensor::from_vec(data, shape.as_slice(), &Device::Cpu).expect("tensor")
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(a.dims(), b.dims(), "shape mismatch");
    a.detach()
        .sub(&b.detach())
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .into_iter()
        .fold(0.0_f32, f32::max)
}

#[test]
fn loads_all_nine_converted_cpu3_safetensors_without_python() {
    let Ok(raw_dir) = std::env::var("ITS_CPU3_CONVERTED_DIR") else {
        return;
    };
    let dir = PathBuf::from(raw_dir);
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(dir.join("cpu3-conversion.json")).unwrap()).unwrap();
    let files = manifest["files"].as_array().unwrap();
    assert_eq!(files.len(), 9);

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let r17: Value =
        serde_json::from_slice(&std::fs::read(root.join("evidence/references/17.json")).unwrap())
            .unwrap();
    let r20: Value =
        serde_json::from_slice(&std::fs::read(root.join("evidence/references/20.json")).unwrap())
            .unwrap();

    let mut checked_17 = 0usize;
    let mut checked_20 = 0usize;
    let mut checked_legacy = 0usize;

    for entry in files {
        let ticket = entry["ticket"].as_u64().unwrap();
        let id = entry["id"].as_str().unwrap();
        let branch = entry["branch"].as_str().unwrap();
        let fname = entry["file"].as_str().unwrap();
        let purpose = entry["purpose"].as_str().unwrap();
        let bytes = std::fs::read(dir.join(fname)).unwrap();

        if ticket == 17 {
            let inputs = &r17["items"][id][branch]["inputs"];
            let (f32_map, i64_map) = decode_conv_safetensors(&bytes).unwrap();
            let (kind, cfg) = match id {
                CNN_ID => (
                    ConvModelKind::Cnn,
                    ConvConfig::Cnn(
                        serde_json::from_value::<CnnConfig>(inputs["config"].clone()).unwrap(),
                    ),
                ),
                CNN1D_ID => (
                    ConvModelKind::Cnn1d,
                    ConvConfig::Cnn1d(
                        serde_json::from_value::<Cnn1dConfig>(inputs["config"].clone()).unwrap(),
                    ),
                ),
                FORECASTING_TCN_ID => (
                    ConvModelKind::ForecastingTcn,
                    ConvConfig::ForecastingTcn(
                        serde_json::from_value::<ForecastingTcnConfig>(inputs["config"].clone())
                            .unwrap(),
                    ),
                ),
                SOFT_SENSOR_TCN_ID => (
                    ConvModelKind::SoftSensorTcn,
                    ConvConfig::SoftSensorTcn(
                        serde_json::from_value::<SoftSensorTcnConfig>(inputs["config"].clone())
                            .unwrap(),
                    ),
                ),
                other => panic!("unexpected #17 id: {other}"),
            };
            let model =
                ConvModel::from_config_and_state(kind, cfg.clone(), f32_map, i64_map).unwrap();
            let ref_w = inputs["weights"].as_object().unwrap();
            for (k, v) in model.named_parameters() {
                let ref_t = parse_tensor(&ref_w[&k]);
                assert_eq!(max_abs_diff(&v, &ref_t), 0.0, "{id}/{k} weight diff");
            }
            let rt_bytes = model.encode_safetensors().unwrap();
            let (rt_f32, rt_i64) = decode_conv_safetensors(&rt_bytes).unwrap();
            let rt_model = ConvModel::from_config_and_state(kind, cfg, rt_f32, rt_i64).unwrap();
            for (k, v) in model.named_parameters() {
                assert_eq!(max_abs_diff(&v, &rt_model.named_parameters()[&k]), 0.0);
            }
            assert_eq!(model.i64_buffers(), rt_model.i64_buffers());
            checked_17 += 1;
        } else if ticket == 20 && purpose == "legacy_weights_without_quality_head" {
            let cfg: FutureCvConfig =
                serde_json::from_value(r20["items"][id]["train_401"]["inputs"]["config"].clone())
                    .unwrap();
            let parsed = safetensors::SafeTensors::deserialize(&bytes).unwrap();
            let mut raw = Named::new();
            for name in parsed.names() {
                let view = parsed.tensor(name).unwrap();
                let vals: Vec<f32> = view
                    .data()
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                raw.insert(
                    name.to_owned(),
                    Tensor::from_vec(vals, view.shape(), &Device::Cpu).unwrap(),
                );
            }
            assert!(!raw.keys().any(|k| k.starts_with("quality_head.")));
            let legacy = FutureCvModel::from_legacy_compat(
                FUTURE_CV_GRU_ENC_DEC_ID,
                cfg.clone(),
                raw,
                &Buffers::default(),
                &BTreeMap::new(),
            )
            .unwrap();
            let ref_in = &r20["items"][id]["contract"]["inputs"];
            let out = legacy
                .forward_eval(&FutureCvInputs::new(
                    &parse_tensor(&ref_in["x_hist"]),
                    &parse_tensor(&ref_in["quality_ctx"]),
                    &parse_tensor(&ref_in["future_cv"]),
                    None,
                    None,
                ))
                .unwrap();
            let FutureCvOutput::Joint { y_quality, .. } = out else {
                panic!("expected joint output");
            };
            assert_eq!(
                max_abs_diff(&y_quality, &Tensor::zeros_like(&y_quality).unwrap()),
                0.0
            );
            checked_legacy += 1;
        } else if ticket == 20 {
            let inputs = &r20["items"][id][branch]["inputs"];
            let cfg: FutureCvConfig = serde_json::from_value(inputs["config"].clone()).unwrap();
            let model = FutureCvModel::decode_safetensors(id, cfg.clone(), &bytes).unwrap();
            let ref_w = inputs["weights"].as_object().unwrap();
            for (k, v) in model.parameters() {
                let ref_t = parse_tensor(&ref_w[k]);
                assert_eq!(max_abs_diff(v, &ref_t), 0.0, "{id}/{k} weight diff");
            }
            let rt_bytes = model.encode_safetensors().unwrap();
            let rt_model = FutureCvModel::decode_safetensors(id, cfg, &rt_bytes).unwrap();
            for (k, v) in model.parameters() {
                assert_eq!(max_abs_diff(v, &rt_model.parameters()[k]), 0.0);
            }
            assert_eq!(model.buffers().ints, rt_model.buffers().ints);
            checked_20 += 1;
        } else {
            panic!("unexpected ticket: {ticket}");
        }
    }
    assert_eq!((checked_17, checked_20, checked_legacy), (4, 4, 1));
}
