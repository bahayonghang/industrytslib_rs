#![cfg(feature = "fusion")]
//! 无 Python `PATH` 纯 Rust 加载 4 份离线转换的 `4.0.1-cpu-5` `.safetensors` 权重核验。

use std::path::PathBuf;

use candle_core::{Device, Tensor};
use its_core::RunContext;
use its_models::fusion::package::{decode_model_safetensors, encode_fusion_safetensors};
use its_models::fusion::{FusionModel, OAMNET_ID, WAFINET_CTRL_ID, WAFINET_ID, WAFINET_V2_ID};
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

fn forward_outputs(model: &mut FusionModel, contract_inputs: &Value) -> Vec<Tensor> {
    match model {
        FusionModel::OAMNet(m) => {
            let xc = parse_tensor(&contract_inputs["x_control"]);
            let qv = parse_tensor(&contract_inputs["q_value"]);
            let qm = parse_tensor(&contract_inputs["q_mask"]);
            let qa = parse_tensor(&contract_inputs["q_age_minutes"]);
            let out = m.forward(&xc, &qv, &qm, &qa).unwrap();
            vec![out.mean, out.log_variance]
        }
        FusionModel::WaFiNet(m) => {
            let xt = parse_tensor(&contract_inputs["x_time_even"]);
            let xq = parse_tensor(&contract_inputs["x_quality"]);
            vec![m.forward(&xt, &xq, false).unwrap()]
        }
        FusionModel::WaFiNetControlOnly(m) => {
            let xt = parse_tensor(&contract_inputs["x_time_even"]);
            let xq_pert = parse_tensor(&contract_inputs["x_quality_perturbed"]);
            let y_none = m.forward(&xt, None, false).unwrap();
            let y_pert = m.forward(&xt, Some(&xq_pert), false).unwrap();
            assert_eq!(
                max_abs_diff(&y_none, &y_pert),
                0.0,
                "WaFiNetControlOnly must ignore perturbed x_quality"
            );
            vec![y_none]
        }
        FusionModel::WaFiNetV2(m) => {
            let xt = parse_tensor(&contract_inputs["x_time_even"]);
            let xq = parse_tensor(&contract_inputs["x_quality"]);
            vec![m.forward(&xt, &xq, false).unwrap()]
        }
    }
}

#[test]
fn loads_all_four_converted_cpu5_safetensors_without_python() {
    let Ok(raw_dir) = std::env::var("ITS_CPU5_CONVERTED_DIR") else {
        return;
    };
    let dir = PathBuf::from(raw_dir);
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(dir.join("cpu5-conversion.json")).unwrap()).unwrap();
    let files = manifest["files"].as_array().unwrap();
    assert_eq!(files.len(), 4);

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let r27: Value =
        serde_json::from_slice(&std::fs::read(root.join("evidence/references/27.json")).unwrap())
            .unwrap();
    let ctx = RunContext::new(64 << 20, None);

    let mut checked_ids = Vec::new();
    for entry in files {
        assert_eq!(entry["ticket"].as_u64().unwrap(), 27);
        let id = entry["id"].as_str().unwrap();
        let branch = entry["branch"].as_str().unwrap();
        assert_eq!(branch, "train_401");
        let fname = entry["file"].as_str().unwrap();
        let bytes = std::fs::read(dir.join(fname)).unwrap();

        let case = &r27["items"][id][branch];
        let cfg = &case["inputs"]["config"];
        let expected_hash = case["outputs"]["initial_weights_sha256"].as_str().unwrap();

        let mut model = decode_model_safetensors(id, cfg, &bytes).unwrap();
        assert_eq!(
            model.weights_sha256().unwrap(),
            expected_hash,
            "{id} weights_sha256 mismatch"
        );

        let rt_bytes = model.encode_safetensors().unwrap();
        let mut rt_model = decode_model_safetensors(id, cfg, &rt_bytes).unwrap();
        assert_eq!(
            model.named_parameters().keys().collect::<Vec<_>>(),
            rt_model.named_parameters().keys().collect::<Vec<_>>(),
            "{id} parameter keys mismatch"
        );
        for (k, v) in model.named_parameters() {
            assert_eq!(
                max_abs_diff(&v, &rt_model.named_parameters()[&k]),
                0.0,
                "{id}/{k} roundtrip parameter diff"
            );
        }
        assert_eq!(
            model.f32_buffers().keys().collect::<Vec<_>>(),
            rt_model.f32_buffers().keys().collect::<Vec<_>>(),
            "{id} f32 buffer keys mismatch"
        );
        for (k, v) in model.f32_buffers() {
            assert_eq!(
                max_abs_diff(&v, &rt_model.f32_buffers()[&k]),
                0.0,
                "{id}/{k} roundtrip f32 buffer diff"
            );
        }
        assert_eq!(model.i64_buffers(), rt_model.i64_buffers());

        let contract_inputs = &r27["items"][id]["contract"]["inputs"];
        let y_orig = forward_outputs(&mut model, contract_inputs);
        let y_rt = forward_outputs(&mut rt_model, contract_inputs);
        assert_eq!(y_orig.len(), y_rt.len());
        for (idx, (a, b)) in y_orig.iter().zip(y_rt.iter()).enumerate() {
            assert_eq!(
                max_abs_diff(a, b),
                0.0,
                "{id} safetensors forward diff at output[{idx}]"
            );
        }

        let tmp = tempfile::tempdir().unwrap();
        let pkg_dir = tmp.path().join("pkg");
        model.save_inference(&pkg_dir, Some(&ctx)).unwrap();
        let mut loaded = FusionModel::load_inference(
            &pkg_dir,
            id,
            &model.config_json().unwrap(),
            model.control_channel_count(),
            &ctx,
        )
        .unwrap();
        let y_pkg = forward_outputs(&mut loaded, contract_inputs);
        assert_eq!(y_orig.len(), y_pkg.len());
        for (idx, (a, b)) in y_orig.iter().zip(y_pkg.iter()).enumerate() {
            assert_eq!(
                max_abs_diff(a, b),
                0.0,
                "{id} inference package forward diff at output[{idx}]"
            );
        }

        checked_ids.push(id.to_owned());
    }

    let mut expected_ids = vec![OAMNET_ID, WAFINET_CTRL_ID, WAFINET_ID, WAFINET_V2_ID];
    checked_ids.sort();
    expected_ids.sort();
    assert_eq!(checked_ids, expected_ids);
}

#[test]
fn decode_model_safetensors_rejects_corrupt_and_missing_buffers() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let r27: Value =
        serde_json::from_slice(&std::fs::read(root.join("evidence/references/27.json")).unwrap())
            .unwrap();
    let wf_cfg = &r27["items"][WAFINET_ID]["train_401"]["inputs"]["config"];
    assert!(decode_model_safetensors(WAFINET_ID, wf_cfg, b"not-safetensors").is_err());

    let empty_buf = std::collections::BTreeMap::new();
    let empty_i64 = std::collections::BTreeMap::new();
    let empty_bytes = encode_fusion_safetensors(&empty_buf, &empty_buf, &empty_i64).unwrap();
    assert!(decode_model_safetensors(WAFINET_ID, wf_cfg, &empty_bytes).is_err());

    let w2_cfg = &r27["items"][WAFINET_V2_ID]["train_401"]["inputs"]["config"];
    assert!(decode_model_safetensors(WAFINET_V2_ID, w2_cfg, &empty_bytes).is_err());

    let oa_cfg = &r27["items"][OAMNET_ID]["train_401"]["inputs"]["config"];
    let mut extra_f32 = std::collections::BTreeMap::new();
    extra_f32.insert(
        "wavelet_encoder.dwt.lo_d".to_owned(),
        Tensor::zeros((8,), candle_core::DType::F32, &Device::Cpu).unwrap(),
    );
    let extra_bytes = encode_fusion_safetensors(&empty_buf, &extra_f32, &empty_i64).unwrap();
    assert!(decode_model_safetensors(OAMNET_ID, oa_cfg, &extra_bytes).is_err());
}
