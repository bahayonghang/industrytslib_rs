#![cfg(feature = "attention")]

use std::collections::BTreeMap;

use candle_core::{DType, Device, Tensor};
use its_models::attention::{
    AttentionModel, Buffers, Config, ForwardInputs, ForwardOptions, Named, PatchKwargs, Task,
};

fn base_config(
    task_name: &str,
    seq_len: usize,
    pred_len: usize,
    enc_in: usize,
    c_out: usize,
) -> Config {
    Config {
        task_name: task_name.to_owned(),
        seq_len,
        pred_len,
        label_len: if task_name.ends_with("forecast") {
            3
        } else {
            0
        },
        enc_in,
        dec_in: enc_in,
        in_channels: enc_in,
        c_out,
        features: if enc_in != c_out { "MS" } else { "M" }.to_owned(),
        d_model: 4,
        n_heads: 2,
        d_ff: 6,
        e_layers: 1,
        d_layers: 1,
        num_class: 2,
        dropout: 0.0,
        embed: "timeF".to_owned(),
        freq: "t".to_owned(),
        factor: 5,
        activation: "gelu".to_owned(),
    }
}

fn fill_encoder_layer(params: &mut Named, prefix: &str) {
    let dev = &Device::Cpu;
    for proj in [
        "query_projection",
        "key_projection",
        "value_projection",
        "out_projection",
    ] {
        params.insert(
            format!("{prefix}.attention.{proj}.weight"),
            Tensor::zeros((4, 4), DType::F32, dev).unwrap(),
        );
        params.insert(
            format!("{prefix}.attention.{proj}.bias"),
            Tensor::zeros(4, DType::F32, dev).unwrap(),
        );
    }
    params.insert(
        format!("{prefix}.conv1.weight"),
        Tensor::zeros((6, 4, 1), DType::F32, dev).unwrap(),
    );
    params.insert(
        format!("{prefix}.conv1.bias"),
        Tensor::zeros(6, DType::F32, dev).unwrap(),
    );
    params.insert(
        format!("{prefix}.conv2.weight"),
        Tensor::zeros((4, 6, 1), DType::F32, dev).unwrap(),
    );
    params.insert(
        format!("{prefix}.conv2.bias"),
        Tensor::zeros(4, DType::F32, dev).unwrap(),
    );
    params.insert(
        format!("{prefix}.norm1.weight"),
        Tensor::ones(4, DType::F32, dev).unwrap(),
    );
    params.insert(
        format!("{prefix}.norm1.bias"),
        Tensor::zeros(4, DType::F32, dev).unwrap(),
    );
    params.insert(
        format!("{prefix}.norm2.weight"),
        Tensor::ones(4, DType::F32, dev).unwrap(),
    );
    params.insert(
        format!("{prefix}.norm2.bias"),
        Tensor::zeros(4, DType::F32, dev).unwrap(),
    );
}

fn build_patchtst(
    task: &str,
    seq_len: usize,
    pred_len: usize,
    kwargs: PatchKwargs,
) -> AttentionModel {
    let dev = &Device::Cpu;
    let cfg = base_config(task, seq_len, pred_len, 2, 2);
    let mut params = Named::new();
    params.insert(
        "patch_embedding.value_embedding.weight".to_owned(),
        Tensor::zeros((4, kwargs.patch_len), DType::F32, dev).unwrap(),
    );
    fill_encoder_layer(&mut params, "encoder.attn_layers.0");
    params.insert(
        "encoder.norm.1.weight".to_owned(),
        Tensor::ones(4, DType::F32, dev).unwrap(),
    );
    params.insert(
        "encoder.norm.1.bias".to_owned(),
        Tensor::zeros(4, DType::F32, dev).unwrap(),
    );
    let patch_num = ((seq_len as isize - kwargs.patch_len as isize) as f64 / kwargs.stride as f64
        + 2.0) as usize;
    let nf = 4 * patch_num;
    if task == "classification" {
        params.insert(
            "projection.weight".to_owned(),
            Tensor::zeros((2, nf * 2), DType::F32, dev).unwrap(),
        );
        params.insert(
            "projection.bias".to_owned(),
            Tensor::zeros(2, DType::F32, dev).unwrap(),
        );
    } else {
        let out_len = if task.ends_with("forecast") {
            pred_len
        } else {
            seq_len
        };
        params.insert(
            "head.linear.weight".to_owned(),
            Tensor::zeros((out_len, nf), DType::F32, dev).unwrap(),
        );
        params.insert(
            "head.linear.bias".to_owned(),
            Tensor::zeros(out_len, DType::F32, dev).unwrap(),
        );
    }
    let mut buffers = Buffers::default();
    buffers.floats.insert(
        "encoder.norm.1.running_mean".to_owned(),
        Tensor::zeros(4, DType::F32, dev).unwrap(),
    );
    buffers.floats.insert(
        "encoder.norm.1.running_var".to_owned(),
        Tensor::ones(4, DType::F32, dev).unwrap(),
    );
    buffers
        .ints
        .insert("encoder.norm.1.num_batches_tracked".to_owned(), 0);
    AttentionModel::from_named("PatchTST", cfg, kwargs, params, &buffers, &BTreeMap::new()).unwrap()
}

fn build_itransformer(
    task: &str,
    seq_len: usize,
    pred_len: usize,
    enc_in: usize,
    c_out: usize,
) -> AttentionModel {
    let dev = &Device::Cpu;
    let cfg = base_config(task, seq_len, pred_len, enc_in, c_out);
    let mut params = Named::new();
    params.insert(
        "enc_embedding.value_embedding.weight".to_owned(),
        Tensor::zeros((4, seq_len), DType::F32, dev).unwrap(),
    );
    params.insert(
        "enc_embedding.value_embedding.bias".to_owned(),
        Tensor::zeros(4, DType::F32, dev).unwrap(),
    );
    fill_encoder_layer(&mut params, "encoder.attn_layers.0");
    params.insert(
        "encoder.norm.weight".to_owned(),
        Tensor::ones(4, DType::F32, dev).unwrap(),
    );
    params.insert(
        "encoder.norm.bias".to_owned(),
        Tensor::zeros(4, DType::F32, dev).unwrap(),
    );
    let (out_dim, in_dim) = match task {
        "long_term_forecast" | "short_term_forecast" => (pred_len, 4),
        "classification" => (2, 4 * enc_in),
        _ => (seq_len, 4),
    };
    params.insert(
        "projection.weight".to_owned(),
        Tensor::zeros((out_dim, in_dim), DType::F32, dev).unwrap(),
    );
    params.insert(
        "projection.bias".to_owned(),
        Tensor::zeros(out_dim, DType::F32, dev).unwrap(),
    );
    if enc_in != c_out {
        params.insert(
            "output_proj.weight".to_owned(),
            Tensor::zeros((pred_len, 4), DType::F32, dev).unwrap(),
        );
        params.insert(
            "output_proj.bias".to_owned(),
            Tensor::zeros(pred_len, DType::F32, dev).unwrap(),
        );
    }
    AttentionModel::from_named(
        "iTransformer",
        cfg,
        PatchKwargs::default(),
        params,
        &Buffers::default(),
        &BTreeMap::new(),
    )
    .unwrap()
}

#[test]
fn unsupported_task_rejected_with_exact_message() {
    let err = Task::parse("unsupported").unwrap_err().to_string();
    assert_eq!(err, "Unsupported task: unsupported");
}

#[test]
fn itransformer_retains_output_proj_and_reports_inplace_exception() {
    let m_short = build_itransformer("short_term_forecast", 17, 2, 3, 1);
    assert!(
        m_short
            .param_order()
            .iter()
            .any(|k| k == "output_proj.weight")
    );
    assert!(
        m_short
            .param_order()
            .iter()
            .any(|k| k == "output_proj.bias")
    );
    assert!(!m_short.has_inplace_input_backward_error());

    let m_anom = build_itransformer("anomaly_detection", 8, 0, 2, 2);
    assert!(m_anom.has_inplace_input_backward_error());
}

#[test]
fn patchtst_rejects_head_width_mismatch_and_tracks_inplace_exception() {
    let kwargs = PatchKwargs {
        patch_len: 4,
        stride: 3,
    };
    let model = build_patchtst("long_term_forecast", 8, 4, kwargs);
    assert!(model.has_inplace_input_backward_error());
    let x_bad = Tensor::zeros((1, 5, 2), DType::F32, &Device::Cpu).unwrap();
    let mut opts = ForwardOptions::eval();
    let err = model
        .forward_eval(ForwardInputs::enc_only(&x_bad), &mut opts)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("head_width_mismatch"),
        "unexpected error: {err}"
    );

    let imp = build_patchtst("imputation", 8, 0, kwargs);
    assert!(!imp.has_inplace_input_backward_error());
}

#[test]
fn patchtst_safetensors_roundtrip_and_strict_rejection() {
    let kwargs = PatchKwargs {
        patch_len: 4,
        stride: 3,
    };
    let model = build_patchtst("long_term_forecast", 8, 4, kwargs);
    let bytes = model.encode_safetensors().unwrap();
    let restored =
        AttentionModel::decode_safetensors("PatchTST", model.config().clone(), kwargs, &bytes)
            .unwrap();
    assert_eq!(
        restored
            .buffers()
            .ints
            .get("encoder.norm.1.num_batches_tracked"),
        Some(&0)
    );

    let x = Tensor::zeros((1, 8, 2), DType::F32, &Device::Cpu).unwrap();
    let mut o1 = ForwardOptions::eval();
    let mut o2 = ForwardOptions::eval();
    let y1 = model
        .forward_eval(ForwardInputs::enc_only(&x), &mut o1)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let y2 = restored
        .forward_eval(ForwardInputs::enc_only(&x), &mut o2)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(
        y1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        y2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // 截断检查点必须被严格拒绝。
    assert!(
        AttentionModel::decode_safetensors(
            "PatchTST",
            model.config().clone(),
            kwargs,
            &bytes[..bytes.len() / 2]
        )
        .is_err()
    );
}

#[test]
fn patch_kwargs_defaults_from_empty_json_object() {
    let kwargs: PatchKwargs = serde_json::from_str("{}").unwrap();
    assert_eq!(
        kwargs,
        PatchKwargs {
            patch_len: 16,
            stride: 8
        }
    );
}
