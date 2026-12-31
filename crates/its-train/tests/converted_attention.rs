#![cfg(feature = "attention")]

//! 无 Python 运行时核验 #19 的 15 份离线转换合成 `.safetensors` 权重。
//! 需显式设置 `ITS_CONVERTED_DIR`（含 `attention-conversion.json`）与 `ITS_PRIVATE_DIR`（原合成 `.pth` 目录）。

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;

use candle_core::{Device, Tensor};
use its_models::attention::{
    AttentionModel, Config, ForwardInputs, ForwardOptions, PatchKwargs, Task, checkpoint,
};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn sha256_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn tensor_from_f32_json(v: &Value) -> Tensor {
    let rows = v.as_array().unwrap();
    if rows[0].is_number() {
        let data: Vec<f32> = rows.iter().map(|x| x.as_f64().unwrap() as f32).collect();
        return Tensor::from_vec(data, rows.len(), &Device::Cpu).unwrap();
    }
    if rows[0][0].is_number() {
        let r = rows.len();
        let c = rows[0].as_array().unwrap().len();
        let data: Vec<f32> = rows
            .iter()
            .flat_map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap() as f32)
            })
            .collect();
        return Tensor::from_vec(data, (r, c), &Device::Cpu).unwrap();
    }
    let d0 = rows.len();
    let d1 = rows[0].as_array().unwrap().len();
    let d2 = rows[0][0].as_array().unwrap().len();
    let data: Vec<f32> = rows
        .iter()
        .flat_map(|a| {
            a.as_array().unwrap().iter().flat_map(|b| {
                b.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap() as f32)
            })
        })
        .collect();
    Tensor::from_vec(data, (d0, d1, d2), &Device::Cpu).unwrap()
}

fn max_tensor_diff(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(
        a.dims(),
        b.dims(),
        "张量形状不符：{:?} vs {:?}",
        a.dims(),
        b.dims()
    );
    let av = a.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let bv = b.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    av.iter()
        .zip(&bv)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
#[ignore = "需受控环境提供 ITS_CONVERTED_DIR 与 ITS_PRIVATE_DIR"]
fn verify_15_converted_attention_safetensors_without_python() {
    let conv_dir = env::var_os("ITS_CONVERTED_DIR").expect("缺少 ITS_CONVERTED_DIR");
    let priv_dir = env::var_os("ITS_PRIVATE_DIR").expect("缺少 ITS_PRIVATE_DIR");
    let conv_root = Path::new(&conv_dir);
    let priv_root = Path::new(&priv_dir);

    let manifest: Value =
        serde_json::from_slice(&fs::read(conv_root.join("attention-conversion.json")).unwrap())
            .unwrap();
    let ref_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/references/19.json");
    let ref_pack: Value = serde_json::from_slice(&fs::read(ref_path).unwrap()).unwrap();

    let files = manifest["files"].as_array().unwrap();
    assert_eq!(files.len(), 15, "期望 #19 有 15 份转换权重");

    let mut worst_weight = 0.0_f32;
    let mut worst_eval = 0.0_f32;
    for entry in files {
        let filename = entry["file"].as_str().unwrap();
        let id = entry["id"].as_str().unwrap();
        let branch = entry["branch"].as_str().unwrap();
        let src_name = entry["source_reference"]
            .as_str()
            .unwrap()
            .strip_prefix("controlled:")
            .unwrap();
        let raw_src = fs::read(priv_root.join(src_name)).unwrap();
        assert_eq!(
            sha256_hex(&raw_src),
            entry["source_sha256"].as_str().unwrap(),
            "原 .pth 摘要不匹配：{src_name}"
        );
        let st_bytes = fs::read(conv_root.join(filename)).unwrap();
        assert_eq!(
            sha256_hex(&st_bytes),
            entry["safetensors_sha256"].as_str().unwrap(),
            "转换 safetensors 摘要不匹配：{filename}"
        );

        let case = &ref_pack["items"][id][branch];
        let inputs = &case["inputs"];
        let outputs = &case["outputs"];
        let model_name = inputs["model"].as_str().unwrap();
        let config: Config = serde_json::from_value(inputs["config"].clone()).unwrap();
        let kwargs: PatchKwargs = serde_json::from_value(inputs["kwargs"].clone()).unwrap();
        let task = Task::parse(&config.task_name).unwrap();

        let model = checkpoint::decode(model_name, config.clone(), kwargs, &st_bytes).unwrap();

        // 核对每个具名参数与冻结输入一致，并验证 encode -> decode 往返逐位一致。
        let exp_weights: BTreeMap<String, Value> =
            serde_json::from_value(inputs["weights"].clone()).unwrap();
        assert_eq!(model.parameters().len(), exp_weights.len());
        for (k, v) in &exp_weights {
            let expected_t = tensor_from_f32_json(v);
            worst_weight = worst_weight.max(max_tensor_diff(&model.parameters()[k], &expected_t));
        }

        let reencoded = checkpoint::encode(&model).unwrap();
        let reloaded = checkpoint::decode(model_name, config.clone(), kwargs, &reencoded).unwrap();

        // 对所有任务用标准化的首窗执行一次无 Python 推理，并核对往返逐位一致。
        let values_f32: Vec<f32> = inputs["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        let mean = outputs["mean"].as_f64().unwrap() as f32;
        let scale = outputs["scale"].as_f64().unwrap() as f32;
        let lags: Vec<usize> = inputs["lags"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as usize)
            .collect();
        let n_ch = lags.len();
        let marks: Vec<Vec<f32>> = inputs["time_marks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap() as f32)
                    .collect()
            })
            .collect();
        let seq_len = config.seq_len;
        let label_len = config.label_len;
        let pred_len = config.pred_len;
        let first_item = &inputs["train"][0];
        let start = first_item["start"].as_u64().unwrap() as usize;
        let mut x_vec = Vec::with_capacity(seq_len * n_ch);
        let mut xm_vec = Vec::with_capacity(seq_len * 5);
        for t in start..start + seq_len {
            for &lag in &lags {
                x_vec.push((values_f32[t.saturating_sub(lag)] - mean) / scale);
            }
            xm_vec.extend_from_slice(&marks[t]);
        }
        let x_enc = Tensor::from_vec(x_vec, (1, seq_len, n_ch), &Device::Cpu).unwrap();
        let x_mark_enc = Tensor::from_vec(xm_vec, (1, seq_len, 5), &Device::Cpu).unwrap();

        let (dec_t, dec_mark_t, mask_t, x_enc_used) = match task {
            Task::LongTermForecast | Task::ShortTermForecast => {
                let origin = start + seq_len;
                let d_start = origin - label_len;
                let d_end = origin + pred_len;
                let mut dec = Vec::with_capacity((label_len + pred_len) * n_ch);
                let mut dm = Vec::with_capacity((label_len + pred_len) * 5);
                for (offset, t) in (d_start..d_end).enumerate() {
                    for &lag in &lags {
                        let v = if offset < label_len {
                            (values_f32[t.saturating_sub(lag)] - mean) / scale
                        } else {
                            0.0
                        };
                        dec.push(v);
                    }
                    dm.extend_from_slice(&marks[t]);
                }
                (
                    Some(
                        Tensor::from_vec(dec, (1, label_len + pred_len, n_ch), &Device::Cpu)
                            .unwrap(),
                    ),
                    Some(Tensor::from_vec(dm, (1, label_len + pred_len, 5), &Device::Cpu).unwrap()),
                    None,
                    x_enc,
                )
            }
            Task::Classification => {
                let valid: Vec<f32> = first_item["mask"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|b| if b.as_bool().unwrap() { 1.0 } else { 0.0 })
                    .collect();
                let x_vals = x_enc.to_vec3::<f32>().unwrap();
                let mut masked = Vec::with_capacity(seq_len * n_ch);
                for t in 0..seq_len {
                    for c in 0..n_ch {
                        masked.push(if valid[t] > 0.5 { x_vals[0][t][c] } else { 0.0 });
                    }
                }
                (
                    None,
                    Some(Tensor::from_vec(valid, (1, seq_len), &Device::Cpu).unwrap()),
                    None,
                    Tensor::from_vec(masked, (1, seq_len, n_ch), &Device::Cpu).unwrap(),
                )
            }
            Task::Imputation => {
                let mask_bools: Vec<Vec<bool>> = first_item["mask"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|r| {
                        r.as_array()
                            .unwrap()
                            .iter()
                            .map(|b| b.as_bool().unwrap())
                            .collect()
                    })
                    .collect();
                let x_vals = x_enc.to_vec3::<f32>().unwrap();
                let mut masked = Vec::with_capacity(seq_len * n_ch);
                let mut mask_u8 = Vec::with_capacity(seq_len * n_ch);
                for t in 0..seq_len {
                    for c in 0..n_ch {
                        if mask_bools[t][c] {
                            masked.push(x_vals[0][t][c]);
                            mask_u8.push(1u8);
                        } else {
                            masked.push(0.0);
                            mask_u8.push(0u8);
                        }
                    }
                }
                (
                    None,
                    None,
                    Some(Tensor::from_vec(mask_u8, (1, seq_len, n_ch), &Device::Cpu).unwrap()),
                    Tensor::from_vec(masked, (1, seq_len, n_ch), &Device::Cpu).unwrap(),
                )
            }
            Task::AnomalyDetection => (None, None, None, x_enc),
        };
        let fi1 = ForwardInputs {
            x_enc: &x_enc_used,
            x_mark_enc: if task == Task::Classification {
                dec_mark_t.as_ref()
            } else {
                Some(&x_mark_enc)
            },
            x_dec: dec_t.as_ref(),
            x_mark_dec: if task.is_forecast() {
                dec_mark_t.as_ref()
            } else {
                None
            },
            mask: mask_t.as_ref(),
        };
        let fi2 = ForwardInputs {
            x_enc: fi1.x_enc,
            x_mark_enc: fi1.x_mark_enc,
            x_dec: fi1.x_dec,
            x_mark_dec: fi1.x_mark_dec,
            mask: fi1.mask,
        };
        let mut opts1 = ForwardOptions::eval();
        let mut opts2 = ForwardOptions::eval();
        let y1 = model.forward_eval(fi1, &mut opts1).unwrap();
        let y2 = reloaded.forward_eval(fi2, &mut opts2).unwrap();
        let roundtrip_diff = max_tensor_diff(&y1, &y2);
        assert_eq!(
            roundtrip_diff, 0.0,
            "safetensors 往返推理未逐位一致：{filename}"
        );
        worst_eval = worst_eval.max(roundtrip_diff);
        let _ = AttentionModel::from_named; // 保持显式引用
        eprintln!(
            "LEGACY_19_OK {id}/{branch} tensors={} roundtrip={roundtrip_diff:e}",
            entry["tensor_count"]
        );
    }
    assert!(
        worst_weight == 0.0,
        "转换后 #19 权重存在偏差：{worst_weight:e}"
    );
    assert_eq!(worst_eval, 0.0);
    eprintln!(
        "LEGACY_19_ALL_15_OK max_weight_diff={worst_weight:e} max_roundtrip_diff={worst_eval:e}"
    );
}
