#![cfg(feature = "mamba")]
//! 无 Python `PATH` 纯 Rust 加载 5 份离线转换的 `4.0.1-cpu-6` `.safetensors` 权重核验。

use std::collections::BTreeMap;
use std::path::PathBuf;

use candle_core::{Device, Tensor};
use its_core::RunContext;
use its_models::mamba::package::{AnyMambaModel, encode_mamba_safetensors};
use its_models::mamba::{
    ITRANSFORMER_MAMBA_MOE_ID, MAMBA_ID, MAMBA_SIMPLE_ID, MAMBA_SOFT_ID, POWER_MAMBA_ID,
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

fn parse_f32(v: &Value) -> Tensor {
    let shape = json_shape(v);
    let mut data = Vec::new();
    json_flatten_f32(v, &mut data);
    Tensor::from_vec(data, shape.as_slice(), &Device::Cpu).expect("f32 tensor")
}

fn parse_bool_matrix(v: &Value) -> Vec<Vec<bool>> {
    v.as_array()
        .expect("bool matrix outer")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("bool matrix inner")
                .iter()
                .map(|item| item.as_bool().expect("bool entry"))
                .collect()
        })
        .collect()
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

fn forward_output(model: &AnyMambaModel, contract_inputs: &Value) -> Tensor {
    match model {
        AnyMambaModel::Mamba(m) => {
            let x = parse_f32(&contract_inputs["x"]);
            let mark = parse_f32(&contract_inputs["mark"]);
            m.forward_with_stats(&x, Some(&mark)).unwrap().0
        }
        AnyMambaModel::MambaSimple(m) => {
            let x = parse_f32(&contract_inputs["x"]);
            let mark = parse_f32(&contract_inputs["mark"]);
            m.forward_with_stats(&x, Some(&mark)).unwrap().0
        }
        AnyMambaModel::PowerMamba(m) => {
            let x = parse_f32(&contract_inputs["x"]);
            m.forward_detailed_with_revin(&x, None).unwrap().output
        }
        AnyMambaModel::MambaSoftSensor(m) => {
            let x = parse_f32(&contract_inputs["x"]);
            let mask = parse_bool_matrix(&contract_inputs["src_key_padding_mask"]);
            m.predict_with_mask(&x, Some(&mask)).unwrap()
        }
        AnyMambaModel::ITransformerMambaMoe(m) => {
            let x = parse_f32(&contract_inputs["x"]);
            let mark = parse_f32(&contract_inputs["mark"]);
            let rp7 = parse_f32(&contract_inputs["routing_probs_7"]);
            m.forward_detailed(&x, Some(&mark), false, Some(&rp7))
                .unwrap()
                .output
        }
    }
}

#[test]
fn loads_all_five_converted_cpu6_safetensors_without_python() {
    let Ok(raw_dir) = std::env::var("ITS_CPU6_CONVERTED_DIR") else {
        return;
    };
    let dir = PathBuf::from(raw_dir);
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(dir.join("cpu6-conversion.json")).unwrap()).unwrap();
    let files = manifest["files"].as_array().unwrap();
    assert_eq!(files.len(), 5);

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let r22: Value =
        serde_json::from_slice(&std::fs::read(root.join("evidence/references/22.json")).unwrap())
            .unwrap();
    let ctx = RunContext::new(64 << 20, None);

    let mut checked_ids = Vec::new();
    for entry in files {
        assert_eq!(entry["ticket"].as_u64().unwrap(), 22);
        let id = entry["id"].as_str().unwrap();
        let branch = entry["branch"].as_str().unwrap();
        assert_eq!(branch, "train_401");
        let fname = entry["file"].as_str().unwrap();
        let bytes = std::fs::read(dir.join(fname)).unwrap();

        let case = &r22["items"][id][branch];
        let cfg = &case["inputs"]["config"];
        let expected_hash = case["outputs"]["initial_weights_sha256"].as_str().unwrap();

        let model = AnyMambaModel::decode_from_safetensors(id, cfg, &bytes).unwrap();
        assert_eq!(
            model.as_model().weights_sha256().unwrap(),
            expected_hash,
            "{id} weights_sha256 mismatch"
        );
        if id == ITRANSFORMER_MAMBA_MOE_ID {
            let buf_keys: Vec<String> = model.as_model().f32_buffers().into_keys().collect();
            assert_eq!(
                buf_keys,
                vec![
                    "moe.gate.threshold_eval".to_owned(),
                    "moe.gate.threshold_train".to_owned(),
                ]
            );
            assert_eq!(entry["skipped_aliases"].as_u64().unwrap(), 83);
            assert_eq!(entry["tensor_count"].as_u64().unwrap(), 127);
        }

        let rt_bytes = model.encode_safetensors().unwrap();
        let rt_model = AnyMambaModel::decode_from_safetensors(id, cfg, &rt_bytes).unwrap();
        let orig_params = model.as_model().named_parameters();
        let rt_params = rt_model.as_model().named_parameters();
        assert_eq!(
            orig_params.keys().collect::<Vec<_>>(),
            rt_params.keys().collect::<Vec<_>>(),
            "{id} parameter keys mismatch"
        );
        for (k, v) in &orig_params {
            assert_eq!(
                max_abs_diff(v, &rt_params[k]),
                0.0,
                "{id}/{k} roundtrip parameter diff"
            );
        }
        let orig_bufs = model.as_model().f32_buffers();
        let rt_bufs = rt_model.as_model().f32_buffers();
        assert_eq!(
            orig_bufs.keys().collect::<Vec<_>>(),
            rt_bufs.keys().collect::<Vec<_>>(),
            "{id} f32 buffer keys mismatch"
        );
        for (k, v) in &orig_bufs {
            assert_eq!(
                max_abs_diff(v, &rt_bufs[k]),
                0.0,
                "{id}/{k} roundtrip f32 buffer diff"
            );
        }

        let contract_inputs = &r22["items"][id]["contract"]["inputs"];
        let y_orig = forward_output(&model, contract_inputs);
        let y_rt = forward_output(&rt_model, contract_inputs);
        assert_eq!(
            max_abs_diff(&y_orig, &y_rt),
            0.0,
            "{id} safetensors forward diff"
        );

        let tmp = tempfile::tempdir().unwrap();
        let pkg_dir = tmp.path().join("pkg");
        model.save_inference(&pkg_dir, Some(&ctx)).unwrap();
        let loaded = AnyMambaModel::load_inference(
            &pkg_dir,
            id,
            model.as_model().task(),
            &model.as_model().config_json().unwrap(),
            model.as_model().input_channels(),
            &ctx,
        )
        .unwrap();
        let y_pkg = forward_output(&loaded, contract_inputs);
        assert_eq!(
            max_abs_diff(&y_orig, &y_pkg),
            0.0,
            "{id} inference package forward diff"
        );

        checked_ids.push(id.to_owned());
    }

    let mut expected_ids = vec![
        MAMBA_ID,
        MAMBA_SIMPLE_ID,
        MAMBA_SOFT_ID,
        POWER_MAMBA_ID,
        ITRANSFORMER_MAMBA_MOE_ID,
    ];
    checked_ids.sort();
    expected_ids.sort();
    assert_eq!(checked_ids, expected_ids);
}

#[test]
fn decode_model_safetensors_rejects_corrupt_missing_buffers_and_extra_keys() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let r22: Value =
        serde_json::from_slice(&std::fs::read(root.join("evidence/references/22.json")).unwrap())
            .unwrap();

    // 1. 损坏字节与空 safetensors 对全部 5 个模型均须拒绝。
    let empty = BTreeMap::new();
    let empty_bytes = encode_mamba_safetensors(&empty, &empty).unwrap();
    for id in [
        MAMBA_ID,
        MAMBA_SIMPLE_ID,
        MAMBA_SOFT_ID,
        POWER_MAMBA_ID,
        ITRANSFORMER_MAMBA_MOE_ID,
    ] {
        let cfg = &r22["items"][id]["train_401"]["inputs"]["config"];
        assert!(AnyMambaModel::decode_from_safetensors(id, cfg, b"not-safetensors").is_err());
        assert!(AnyMambaModel::decode_from_safetensors(id, cfg, &empty_bytes).is_err());
    }

    // 2. 仅提供参数而缺失缓冲区（4 个含缓冲模型）须拒绝，严禁静默回退默认缓冲。
    for id in [
        MAMBA_ID,
        MAMBA_SIMPLE_ID,
        MAMBA_SOFT_ID,
        ITRANSFORMER_MAMBA_MOE_ID,
    ] {
        let cfg = &r22["items"][id]["train_401"]["inputs"]["config"];
        let spec: its_models::mamba::InitSpec =
            serde_json::from_value(r22["items"][id]["train_401"]["inputs"]["init_spec"].clone())
                .unwrap();
        let model = match id {
            MAMBA_ID => {
                let c = serde_json::from_value(cfg.clone()).unwrap();
                AnyMambaModel::Mamba(its_models::mamba::Mamba::init(c, &spec, 1).unwrap())
            }
            MAMBA_SIMPLE_ID => {
                let c = serde_json::from_value(cfg.clone()).unwrap();
                AnyMambaModel::MambaSimple(
                    its_models::mamba::MambaSimple::init(c, &spec, 1).unwrap(),
                )
            }
            MAMBA_SOFT_ID => {
                let c = serde_json::from_value(cfg.clone()).unwrap();
                AnyMambaModel::MambaSoftSensor(
                    its_models::mamba::MambaSoftSensor::init(c, &spec, 1).unwrap(),
                )
            }
            _ => {
                let c = serde_json::from_value(cfg.clone()).unwrap();
                AnyMambaModel::ITransformerMambaMoe(
                    its_models::mamba::ITransformerMambaMoe::init(c, &spec, 1).unwrap(),
                )
            }
        };
        let params = model.as_model().named_parameters();
        let no_buf_bytes = encode_mamba_safetensors(&params, &empty).unwrap();
        assert!(
            AnyMambaModel::decode_from_safetensors(id, cfg, &no_buf_bytes).is_err(),
            "{id} must reject missing buffers"
        );

        // 含额外未登记 .pe 缓冲须拒绝。
        let mut extra_bufs = model.as_model().f32_buffers();
        extra_bufs.insert(
            "extra.pe".to_owned(),
            Tensor::zeros((1,), candle_core::DType::F32, &Device::Cpu).unwrap(),
        );
        let extra_bytes = encode_mamba_safetensors(&params, &extra_bufs).unwrap();
        assert!(
            AnyMambaModel::decode_from_safetensors(id, cfg, &extra_bytes).is_err(),
            "{id} must reject extra buffer key"
        );

        // iTransformer_Mamba_MOE 另验缺失单一阈值缓冲、篡改别名阈值缓冲与孤立别名。
        if id == ITRANSFORMER_MAMBA_MOE_ID {
            let mut one_buf = model.as_model().f32_buffers();
            one_buf.remove("moe.gate.threshold_train");
            let one_bytes = encode_mamba_safetensors(&params, &one_buf).unwrap();
            assert!(AnyMambaModel::decode_from_safetensors(id, cfg, &one_bytes).is_err());

            let mut bad_alias = model.as_model().f32_buffers();
            bad_alias.insert(
                "moe_block.moe.gate.threshold_train".to_owned(),
                Tensor::from_vec(vec![99.0_f32, 99.0_f32], &[2], &Device::Cpu).unwrap(),
            );
            let bad_alias_bytes = encode_mamba_safetensors(&params, &bad_alias).unwrap();
            assert!(AnyMambaModel::decode_from_safetensors(id, cfg, &bad_alias_bytes).is_err());

            let mut orphan_alias = model.as_model().f32_buffers();
            orphan_alias.remove("moe.gate.threshold_train");
            orphan_alias.insert(
                "moe_block.moe.gate.threshold_train".to_owned(),
                Tensor::from_vec(vec![1e-9_f32, 0.2_f32], &[2], &Device::Cpu).unwrap(),
            );
            let orphan_bytes = encode_mamba_safetensors(&params, &orphan_alias).unwrap();
            assert!(AnyMambaModel::decode_from_safetensors(id, cfg, &orphan_bytes).is_err());
        }
    }

    // 3. PowerMamba 不得附带任何 .pe 缓冲。
    let pm_cfg = &r22["items"][POWER_MAMBA_ID]["train_401"]["inputs"]["config"];
    let pm_spec: its_models::mamba::InitSpec = serde_json::from_value(
        r22["items"][POWER_MAMBA_ID]["train_401"]["inputs"]["init_spec"].clone(),
    )
    .unwrap();
    let pm_model = its_models::mamba::PowerMamba::init(
        serde_json::from_value(pm_cfg.clone()).unwrap(),
        &pm_spec,
        1,
    )
    .unwrap();
    let mut pm_extra = BTreeMap::new();
    pm_extra.insert(
        "embedding.position_embedding.pe".to_owned(),
        Tensor::zeros((1,), candle_core::DType::F32, &Device::Cpu).unwrap(),
    );
    let pm_bytes = encode_mamba_safetensors(
        &its_models::mamba::MambaModel::named_parameters(&pm_model),
        &pm_extra,
    )
    .unwrap();
    assert!(AnyMambaModel::decode_from_safetensors(POWER_MAMBA_ID, pm_cfg, &pm_bytes).is_err());
}
