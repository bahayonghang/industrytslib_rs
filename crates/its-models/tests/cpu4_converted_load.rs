#![cfg(feature = "frequency")]
//! 无 Python `PATH` 纯 Rust 加载 6 份离线转换的 `4.0.1-cpu-4` `.safetensors` 权重核验。

use std::path::PathBuf;

use candle_core::{Device, Tensor};
use its_core::RunContext;
use its_models::frequency::package::decode_model_safetensors;
use its_models::frequency::{
    FREQMOE_ID, FrequencyModel, MTWAVEMOE_ID, WAVEFORM_ID, WAVEFORM_SHARED_ID, WAVEMOE_ID,
    WPMIXER_ID, WaveMoeOutput,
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

fn forward_eval(model: &mut FrequencyModel, x: &Tensor) -> Tensor {
    match model {
        FrequencyModel::FreqMoE(m) => m.forward(x).unwrap().0,
        FrequencyModel::WaveForM(m) => m.forward(x).unwrap(),
        FrequencyModel::WaveMOE(m) => match m.forward(x, false, None).unwrap() {
            WaveMoeOutput::Single(pred) => pred,
            WaveMoeOutput::Dual {
                main_part,
                extra_out,
                ..
            } => Tensor::cat(&[&main_part, &extra_out], 2).unwrap(),
        },
        FrequencyModel::WPMixer(m) => m.forward(x, false).unwrap(),
    }
}

#[test]
fn loads_all_six_converted_cpu4_safetensors_without_python() {
    let Ok(raw_dir) = std::env::var("ITS_CPU4_CONVERTED_DIR") else {
        return;
    };
    let dir = PathBuf::from(raw_dir);
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(dir.join("cpu4-conversion.json")).unwrap()).unwrap();
    let files = manifest["files"].as_array().unwrap();
    assert_eq!(files.len(), 6);

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let r23: Value =
        serde_json::from_slice(&std::fs::read(root.join("evidence/references/23.json")).unwrap())
            .unwrap();
    let ctx = RunContext::new(64 << 20, None);

    let mut checked_ids = Vec::new();
    let mut waveform_bytes = None;
    let mut waveform_cfg = None;
    let mut waveform_out = None;

    for entry in files {
        assert_eq!(entry["ticket"].as_u64().unwrap(), 23);
        let id = entry["id"].as_str().unwrap();
        let branch = entry["branch"].as_str().unwrap();
        assert_eq!(branch, "train_401");
        let fname = entry["file"].as_str().unwrap();
        let bytes = std::fs::read(dir.join(fname)).unwrap();

        let case = &r23["items"][id][branch];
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

        let x_enc = parse_tensor(&r23["items"][id]["contract"]["inputs"]["x_enc"]);
        let y_orig = forward_eval(&mut model, &x_enc);
        let y_rt = forward_eval(&mut rt_model, &x_enc);
        assert_eq!(
            max_abs_diff(&y_orig, &y_rt),
            0.0,
            "{id} safetensors forward diff"
        );

        if matches!(id, FREQMOE_ID | WPMIXER_ID) {
            let tmp = tempfile::tempdir().unwrap();
            let pkg_dir = tmp.path().join("pkg");
            model.save_inference(&pkg_dir, Some(&ctx)).unwrap();
            let mut loaded = FrequencyModel::load_inference(
                &pkg_dir,
                id,
                &model.config_json().unwrap(),
                model.channel_count(),
                &ctx,
            )
            .unwrap();
            let y_pkg = forward_eval(&mut loaded, &x_enc);
            assert_eq!(
                max_abs_diff(&y_orig, &y_pkg),
                0.0,
                "{id} inference package forward diff"
            );
        }

        if id == WAVEFORM_ID {
            waveform_bytes = Some(bytes);
            waveform_cfg = Some(cfg.clone());
            waveform_out = Some(y_orig);
        }
        checked_ids.push(id.to_owned());
    }

    let mut expected_ids = vec![
        FREQMOE_ID,
        MTWAVEMOE_ID,
        WAVEFORM_ID,
        WAVEFORM_SHARED_ID,
        WAVEMOE_ID,
        WPMIXER_ID,
    ];
    checked_ids.sort();
    expected_ids.sort();
    assert_eq!(checked_ids, expected_ids);

    let wf_bytes = waveform_bytes.expect("WaveForM bytes");
    let wf_cfg = waveform_cfg.expect("WaveForM config");
    let wf_y = waveform_out.expect("WaveForM output");
    let mut shared = decode_model_safetensors(WAVEFORM_SHARED_ID, &wf_cfg, &wf_bytes).unwrap();
    let x_enc = parse_tensor(&r23["items"][WAVEFORM_ID]["contract"]["inputs"]["x_enc"]);
    let shared_y = forward_eval(&mut shared, &x_enc);
    assert_eq!(
        max_abs_diff(&wf_y, &shared_y),
        0.0,
        "WaveForM weights loaded into WaveForMSharedAdjacency must be zero-diff"
    );
}
