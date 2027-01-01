#![cfg(feature = "multiscale-mamba")]
//! 无 Python `PATH` 纯 Rust 加载 8 份离线转换的 `4.0.1-cpu-7`（#24）`.safetensors` 权重核验。

use std::collections::BTreeMap;
use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use its_core::RunContext;
use its_models::multiscale_mamba::package::{
    AnyMultiscaleMambaModel, encode_multiscale_mamba_safetensors,
};
use its_models::multiscale_mamba::{
    InitSpec, MTMAMBA_BASE_ID, MTMAMBA_DWT_ID, MTMAMBA_MOE_ID, MTMAMBA_REVIN_ID, MTWAVEMAMBA_ID,
    MTWAVEMAMBA_MOE_ID, MtMambaBase, MtMambaDwt, MtMambaMoe, MtMambaRevin, MultiscaleMambaModel,
    QC_MTWAVE_SME_ID, QcMtWaveSme, QcMtWaveSmeConfig, WAVEMAMBA_ID, WaveMamba, WaveMambaOutput,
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

fn forward_outputs(model: &AnyMultiscaleMambaModel, contract_inputs: &Value) -> Vec<Tensor> {
    let x = parse_f32(&contract_inputs["x"]);
    match model {
        AnyMultiscaleMambaModel::WaveMamba(m) => match m.forward(&x).unwrap().0 {
            WaveMambaOutput::Dual {
                main_part,
                extra_out,
            } => vec![main_part, extra_out],
            WaveMambaOutput::Single(t) => vec![t],
        },
        AnyMultiscaleMambaModel::MTWaveMamba(m) => {
            let (mp, eo, _) = m.forward(&x).unwrap();
            vec![mp, eo]
        }
        AnyMultiscaleMambaModel::MTWaveMambaMoe(m) => {
            let rp = parse_f32(&contract_inputs["routing_probs"]);
            let (mp, eo, _, _, _) = m.forward(&x, false, Some(&rp)).unwrap();
            vec![mp, eo]
        }
        AnyMultiscaleMambaModel::MtMambaBase(m) => {
            let (mp, eo, _) = m.forward(&x).unwrap();
            vec![mp, eo]
        }
        AnyMultiscaleMambaModel::MtMambaRevin(m) => {
            let (mp, eo, _) = m.forward(&x).unwrap();
            vec![mp, eo]
        }
        AnyMultiscaleMambaModel::MtMambaDwt(m) => {
            let (mp, eo, _) = m.forward(&x).unwrap();
            vec![mp, eo]
        }
        AnyMultiscaleMambaModel::MtMambaMoe(m) => {
            let rp = parse_f32(&contract_inputs["routing_probs"]);
            let (mp, eo, _) = m.forward(&x, false, Some(&rp)).unwrap();
            vec![mp, eo]
        }
        AnyMultiscaleMambaModel::QcMtWaveSme(m) => {
            let x_lf = parse_f32(&contract_inputs["x_lf"]);
            let out = m.forward(&x, &x_lf).unwrap();
            match out.quality_pred {
                Some(q) => vec![out.main_output, q],
                None => vec![out.main_output],
            }
        }
    }
}

#[test]
fn loads_all_eight_converted_cpu7_safetensors_without_python() {
    let Ok(raw_dir) = std::env::var("ITS_CPU7_CONVERTED_DIR") else {
        return;
    };
    let dir = PathBuf::from(raw_dir);
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(dir.join("cpu7-conversion.json")).unwrap()).unwrap();
    let files = manifest["files"].as_array().unwrap();
    assert_eq!(files.len(), 8);

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let r24: Value =
        serde_json::from_slice(&std::fs::read(root.join("evidence/references/24.json")).unwrap())
            .unwrap();
    let ctx = RunContext::new(64 << 20, None);

    let mut checked_ids = Vec::new();
    for entry in files {
        assert_eq!(entry["ticket"].as_u64().unwrap(), 24);
        let id = entry["id"].as_str().unwrap();
        let branch = entry["branch"].as_str().unwrap();
        assert_eq!(branch, "train_401");
        let fname = entry["file"].as_str().unwrap();
        let bytes = std::fs::read(dir.join(fname)).unwrap();

        let case = &r24["items"][id][branch];
        let cfg = &case["inputs"]["config"];
        let expected_hash = case["outputs"]["initial_weights_sha256"].as_str().unwrap();

        let model = AnyMultiscaleMambaModel::decode_from_safetensors(id, cfg, &bytes).unwrap();
        assert_eq!(
            model.as_model().weights_sha256().unwrap(),
            expected_hash,
            "{id} weights_sha256 mismatch"
        );
        match id {
            WAVEMAMBA_ID => {
                assert_eq!(entry["skipped_aliases"].as_u64().unwrap(), 12);
                assert_eq!(entry["tensor_count"].as_u64().unwrap(), 103);
            }
            MTWAVEMAMBA_ID => {
                assert_eq!(entry["skipped_aliases"].as_u64().unwrap(), 12);
                assert_eq!(entry["tensor_count"].as_u64().unwrap(), 101);
            }
            MTWAVEMAMBA_MOE_ID => {
                assert_eq!(entry["skipped_aliases"].as_u64().unwrap(), 78);
                assert_eq!(entry["tensor_count"].as_u64().unwrap(), 132);
            }
            MTMAMBA_DWT_ID => {
                assert_eq!(entry["skipped_aliases"].as_u64().unwrap(), 12);
                assert_eq!(entry["tensor_count"].as_u64().unwrap(), 99);
            }
            MTMAMBA_MOE_ID => {
                assert_eq!(entry["skipped_aliases"].as_u64().unwrap(), 18);
                assert_eq!(entry["tensor_count"].as_u64().unwrap(), 50);
            }
            MTMAMBA_BASE_ID => assert_eq!(entry["skipped_aliases"].as_u64().unwrap(), 0),
            MTMAMBA_REVIN_ID => assert_eq!(entry["skipped_aliases"].as_u64().unwrap(), 0),
            QC_MTWAVE_SME_ID => assert_eq!(entry["skipped_aliases"].as_u64().unwrap(), 0),
            _ => panic!("unexpected id: {id}"),
        }

        let rt_bytes = model.encode_safetensors().unwrap();
        let rt_model = AnyMultiscaleMambaModel::decode_from_safetensors(id, cfg, &rt_bytes).unwrap();
        let orig_params = model.as_model().named_parameters();
        let rt_params = rt_model.as_model().named_parameters();
        assert_eq!(
            orig_params.keys().collect::<Vec<_>>(),
            rt_params.keys().collect::<Vec<_>>()
        );
        for (k, v) in &orig_params {
            assert_eq!(max_abs_diff(v, &rt_params[k]), 0.0, "{id}/{k} param diff");
        }
        let orig_bufs = model.as_model().f32_buffers().unwrap();
        let rt_bufs = rt_model.as_model().f32_buffers().unwrap();
        assert_eq!(
            orig_bufs.keys().collect::<Vec<_>>(),
            rt_bufs.keys().collect::<Vec<_>>()
        );
        for (k, v) in &orig_bufs {
            assert_eq!(max_abs_diff(v, &rt_bufs[k]), 0.0, "{id}/{k} buf diff");
        }

        let contract_inputs = &r24["items"][id]["contract"]["inputs"];
        let ys_orig = forward_outputs(&model, contract_inputs);
        let ys_rt = forward_outputs(&rt_model, contract_inputs);
        assert_eq!(ys_orig.len(), ys_rt.len());
        for (a, b) in ys_orig.iter().zip(&ys_rt) {
            assert_eq!(max_abs_diff(a, b), 0.0, "{id} safetensors roundtrip diff");
        }

        let tmp = tempfile::tempdir().unwrap();
        let pkg_dir = tmp.path().join("pkg");
        model.save_inference(&pkg_dir, Some(&ctx)).unwrap();
        let loaded = AnyMultiscaleMambaModel::load_inference(
            &pkg_dir,
            id,
            model.as_model().task(),
            &model.as_model().config_json().unwrap(),
            model.as_model().input_channels(),
            &ctx,
        )
        .unwrap();
        let ys_pkg = forward_outputs(&loaded, contract_inputs);
        for (a, b) in ys_orig.iter().zip(&ys_pkg) {
            assert_eq!(max_abs_diff(a, b), 0.0, "{id} inference package diff");
        }
        checked_ids.push(id.to_owned());
    }

    let mut expected_ids = vec![
        MTMAMBA_BASE_ID,
        MTMAMBA_DWT_ID,
        MTMAMBA_MOE_ID,
        MTMAMBA_REVIN_ID,
        MTWAVEMAMBA_ID,
        MTWAVEMAMBA_MOE_ID,
        QC_MTWAVE_SME_ID,
        WAVEMAMBA_ID,
    ];
    checked_ids.sort();
    expected_ids.sort();
    assert_eq!(checked_ids, expected_ids);
}

#[test]
fn decode_cpu7_safetensors_rejects_corrupt_missing_extra_and_disabled_quality_keys() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let r24: Value =
        serde_json::from_slice(&std::fs::read(root.join("evidence/references/24.json")).unwrap())
            .unwrap();
    let empty = BTreeMap::new();
    let empty_bytes = encode_multiscale_mamba_safetensors(&empty, &empty).unwrap();
    for id in [
        MTMAMBA_BASE_ID,
        MTMAMBA_DWT_ID,
        MTMAMBA_MOE_ID,
        MTMAMBA_REVIN_ID,
        MTWAVEMAMBA_ID,
        MTWAVEMAMBA_MOE_ID,
        QC_MTWAVE_SME_ID,
        WAVEMAMBA_ID,
    ] {
        let cfg = &r24["items"][id]["train_401"]["inputs"]["config"];
        assert!(AnyMultiscaleMambaModel::decode_from_safetensors(id, cfg, b"bad").is_err());
        assert!(AnyMultiscaleMambaModel::decode_from_safetensors(id, cfg, &empty_bytes).is_err());
    }

    let spec = InitSpec::default();

    // 缓冲型模型：缺缓冲 / 空缓冲 / 多余缓冲均拒绝。
    for id in [
        WAVEMAMBA_ID,
        MTWAVEMAMBA_ID,
        MTWAVEMAMBA_MOE_ID,
        MTMAMBA_DWT_ID,
        MTMAMBA_MOE_ID,
        QC_MTWAVE_SME_ID,
    ] {
        let cfg = &r24["items"][id]["train_401"]["inputs"]["config"];
        let model = match id {
            WAVEMAMBA_ID => {
                AnyMultiscaleMambaModel::WaveMamba(WaveMamba::init(
                    serde_json::from_value(cfg.clone()).unwrap(),
                    &spec,
                    1,
                ).unwrap())
            }
            MTWAVEMAMBA_ID => {
                AnyMultiscaleMambaModel::MTWaveMamba(
                    its_models::multiscale_mamba::MTWaveMamba::init(
                        serde_json::from_value(cfg.clone()).unwrap(),
                        &spec,
                        1,
                    ).unwrap(),
                )
            }
            MTWAVEMAMBA_MOE_ID => {
                AnyMultiscaleMambaModel::MTWaveMambaMoe(
                    its_models::multiscale_mamba::MTWaveMambaMoe::init(
                        serde_json::from_value(cfg.clone()).unwrap(),
                        &spec,
                        1,
                    ).unwrap(),
                )
            }
            MTMAMBA_DWT_ID => {
                AnyMultiscaleMambaModel::MtMambaDwt(MtMambaDwt::init(
                    serde_json::from_value(cfg.clone()).unwrap(),
                    &spec,
                    1,
                ).unwrap())
            }
            MTMAMBA_MOE_ID => {
                AnyMultiscaleMambaModel::MtMambaMoe(MtMambaMoe::init(
                    serde_json::from_value(cfg.clone()).unwrap(),
                    &spec,
                    1,
                ).unwrap())
            }
            _ => AnyMultiscaleMambaModel::QcMtWaveSme(QcMtWaveSme::init(
                serde_json::from_value(cfg.clone()).unwrap(),
                &spec,
                1,
            ).unwrap()),
        };
        let params = model.as_model().named_parameters();
        let bufs = model.as_model().f32_buffers().unwrap();
        assert!(!bufs.is_empty());

        let no_buf = encode_multiscale_mamba_safetensors(&params, &empty).unwrap();
        assert!(AnyMultiscaleMambaModel::decode_from_safetensors(id, cfg, &no_buf).is_err());

        let first_buf = bufs.keys().next().unwrap().clone();
        let mut missing_one = bufs.clone();
        missing_one.remove(&first_buf);
        let one_bytes = encode_multiscale_mamba_safetensors(&params, &missing_one).unwrap();
        assert!(AnyMultiscaleMambaModel::decode_from_safetensors(id, cfg, &one_bytes).is_err());

        // 孤立别名键拒绝（以 MTWaveMambaMOE 检验）。
        if id == MTWAVEMAMBA_MOE_ID {
            let mut bad_params = params.clone();
            bad_params.remove("projection.weight");
            bad_params.insert(
                "output_proj.projection.weight".into(),
                params["projection.weight"].clone(),
            );
            let orphan_bytes = encode_multiscale_mamba_safetensors(&bad_params, &bufs).unwrap();
            assert!(
                AnyMultiscaleMambaModel::decode_from_safetensors(id, cfg, &orphan_bytes).is_err()
            );
        }
    }

    // 无缓冲模型（Base、RevIN）严格拒绝额外缓冲。
    for id in [MTMAMBA_BASE_ID, MTMAMBA_REVIN_ID] {
        let cfg = &r24["items"][id]["train_401"]["inputs"]["config"];
        let model = if id == MTMAMBA_BASE_ID {
            AnyMultiscaleMambaModel::MtMambaBase(
                MtMambaBase::init(serde_json::from_value(cfg.clone()).unwrap(), &spec, 1).unwrap(),
            )
        } else {
            AnyMultiscaleMambaModel::MtMambaRevin(
                MtMambaRevin::init(serde_json::from_value(cfg.clone()).unwrap(), &spec, 1).unwrap(),
            )
        };
        let mut extra = BTreeMap::new();
        extra.insert(
            "dwt.h0".into(),
            Tensor::zeros((1,), DType::F32, &Device::Cpu).unwrap(),
        );
        let extra_bytes =
            encode_multiscale_mamba_safetensors(&model.as_model().named_parameters(), &extra)
                .unwrap();
        assert!(AnyMultiscaleMambaModel::decode_from_safetensors(id, cfg, &extra_bytes).is_err());
    }

    // QCMTWaveSME quality_task_enabled=false 严格拒绝 srsme.* 与 quality_head.*。
    let mut dis_cfg: QcMtWaveSmeConfig =
        serde_json::from_value(r24["items"][QC_MTWAVE_SME_ID]["train_401"]["inputs"]["config"].clone())
            .unwrap();
    dis_cfg.quality_task_enabled = false;
    let dis_json = serde_json::to_value(&dis_cfg).unwrap();
    let dis_model = QcMtWaveSme::init(dis_cfg, &spec, 1).unwrap();
    let dis_bufs = dis_model.f32_buffers().unwrap();
    for bad_key in ["srsme.gate.weight", "quality_head.weight"] {
        let mut bad_params = dis_model.named_parameters();
        bad_params.insert(
            bad_key.into(),
            Tensor::zeros((1,), DType::F32, &Device::Cpu).unwrap(),
        );
        let bad_bytes = encode_multiscale_mamba_safetensors(&bad_params, &dis_bufs).unwrap();
        assert!(
            AnyMultiscaleMambaModel::decode_from_safetensors(QC_MTWAVE_SME_ID, &dis_json, &bad_bytes)
                .is_err(),
            "disabled quality must reject {bad_key}"
        );
    }
}
