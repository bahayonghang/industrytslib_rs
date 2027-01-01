#![cfg(feature = "frequency")]

use std::collections::BTreeSet;
use std::path::PathBuf;

use candle_core::{Device, Tensor};
use its_models::frequency::{
    FREQMOE_ID, FreqMoE, FreqMoEConfig, FrequencyModel, InitSpec, MTWAVEMOE_ID, WAVEFORM_ID,
    WAVEFORM_SHARED_ID, WAVEMOE_ID, WPMIXER_ID, WPMixer, WPMixerConfig, WaveForM, WaveForMConfig,
    WaveMoe, WaveMoeConfig, WaveMoeOutput, compute_weights_sha256, resolve_model_name,
};
use serde_json::Value;

#[test]
fn all_six_init_hashes_match_frozen_reference_and_waveform_alias_zero_diff() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let r23: Value =
        serde_json::from_slice(&std::fs::read(root.join("evidence/references/23.json")).unwrap())
            .unwrap();
    let items = r23["items"].as_object().unwrap();

    assert_eq!(
        resolve_model_name("WaveForMOptimized").unwrap(),
        WAVEFORM_SHARED_ID
    );

    let spec_fm: InitSpec =
        serde_json::from_value(items[FREQMOE_ID]["contract"]["inputs"]["init_spec"].clone())
            .unwrap();
    let cfg_fm: FreqMoEConfig =
        serde_json::from_value(items[FREQMOE_ID]["contract"]["inputs"]["config"].clone()).unwrap();
    let fm = FreqMoE::from_init_spec(cfg_fm, 401, &spec_fm).unwrap();
    assert_eq!(
        compute_weights_sha256(&fm.named_parameters(), &fm.complex_bases(), FREQMOE_ID).unwrap(),
        items[FREQMOE_ID]["contract"]["outputs"]["initial_weights_sha256"]
            .as_str()
            .unwrap()
    );

    let spec_wf: InitSpec =
        serde_json::from_value(items[WAVEFORM_ID]["contract"]["inputs"]["init_spec"].clone())
            .unwrap();
    let mut cfg_wf: WaveForMConfig =
        serde_json::from_value(items[WAVEFORM_ID]["contract"]["inputs"]["config"].clone()).unwrap();
    let wf = WaveForM::from_init_spec(cfg_wf.clone(), 401, &spec_wf).unwrap();
    assert_eq!(
        compute_weights_sha256(&wf.named_parameters(), &BTreeSet::new(), WAVEFORM_ID).unwrap(),
        items[WAVEFORM_ID]["contract"]["outputs"]["initial_weights_sha256"]
            .as_str()
            .unwrap()
    );
    cfg_wf.shared_adjacency = true;
    let wfs = WaveForM::from_state(cfg_wf, &wf.named_parameters(), None).unwrap();
    let x = Tensor::zeros((2, 15, 4), candle_core::DType::F32, &Device::Cpu).unwrap();
    let y1 = wf.forward(&x).unwrap();
    let y2 = wfs.forward(&x).unwrap();
    assert_eq!(wf.last_adj_build_calls(), 3);
    assert_eq!(wfs.last_adj_build_calls(), 1);
    let diff = y1
        .sub(&y2)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .into_iter()
        .fold(0.0_f32, f32::max);
    assert_eq!(diff, 0.0);

    let spec_wm: InitSpec =
        serde_json::from_value(items[WAVEMOE_ID]["contract"]["inputs"]["init_spec"].clone())
            .unwrap();
    let cfg_wm: WaveMoeConfig =
        serde_json::from_value(items[WAVEMOE_ID]["contract"]["inputs"]["config_dual"].clone())
            .unwrap();
    let wm = WaveMoe::from_init_spec(cfg_wm.clone(), 401, &spec_wm).unwrap();
    assert_eq!(
        compute_weights_sha256(&wm.named_parameters(), &BTreeSet::new(), WAVEMOE_ID).unwrap(),
        items[WAVEMOE_ID]["contract"]["outputs"]["initial_weights_sha256"]
            .as_str()
            .unwrap()
    );
    let mut cfg_mt = cfg_wm;
    cfg_mt.is_mt = true;
    let mt = WaveMoe::from_state(cfg_mt, &wm.named_parameters(), None).unwrap();
    assert_eq!(
        compute_weights_sha256(&mt.named_parameters(), &BTreeSet::new(), MTWAVEMOE_ID).unwrap(),
        items[MTWAVEMOE_ID]["contract"]["outputs"]["initial_weights_sha256"]
            .as_str()
            .unwrap()
    );
    let x5 = Tensor::zeros((2, 15, 5), candle_core::DType::F32, &Device::Cpu).unwrap();
    let wm_err = match wm.forward(&x5, false, None) {
        Ok(_) => panic!("WaveMOE 应拒绝 5 列输入"),
        Err(e) => e,
    };
    assert_eq!(wm_err.python_error_name(), "RuntimeError");
    assert!(matches!(
        mt.forward(&x5, false, None).unwrap(),
        WaveMoeOutput::Dual { .. }
    ));

    let spec_wp: InitSpec =
        serde_json::from_value(items[WPMIXER_ID]["contract"]["inputs"]["init_spec"].clone())
            .unwrap();
    let cfg_wp: WPMixerConfig =
        serde_json::from_value(items[WPMIXER_ID]["contract"]["inputs"]["config"].clone()).unwrap();
    let mut wp = WPMixer::from_init_spec(cfg_wp.clone(), 401, &spec_wp).unwrap();
    assert_eq!(
        compute_weights_sha256(&wp.named_parameters(), &BTreeSet::new(), WPMIXER_ID).unwrap(),
        items[WPMIXER_ID]["contract"]["outputs"]["initial_weights_sha256"]
            .as_str()
            .unwrap()
    );
    let model = FrequencyModel::WPMixer(wp.clone());
    let bytes = model.encode_safetensors().unwrap();
    let _rt = its_models::frequency::package::decode_model_safetensors(
        WPMIXER_ID,
        &serde_json::to_value(&cfg_wp).unwrap(),
        &bytes,
    )
    .unwrap();
    let x3 = Tensor::from_vec(
        (0..(2 * 15 * 3)).map(|i| (i as f32 * 0.2).sin()).collect(),
        (2, 15, 3),
        &Device::Cpu,
    )
    .unwrap();
    let xv = candle_core::Var::from_tensor(&x3).unwrap();
    let y_wp = wp.forward(xv.as_tensor(), false).unwrap();
    assert_eq!(y_wp.dims(), &[2, cfg_wp.pred_len, 3]);
    let y_vals = y_wp.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert!(y_vals.iter().all(|v| v.is_finite()));
    let grads = y_wp.sum_all().unwrap().backward().unwrap();
    let gx = grads.get(xv.as_tensor()).unwrap();
    let gx_vals = gx.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert!(gx_vals.iter().all(|v| v.is_finite()));
    assert!(gx_vals.iter().map(|v| v.abs()).fold(0.0_f32, f32::max) > 0.0);

    let mut cfg_imp = cfg_wp;
    cfg_imp.task_name = "imputation".into();
    let mut wp_imp = WPMixer::from_init_spec(cfg_imp, 401, &spec_wp).unwrap();
    assert!(!wp_imp.has_inplace_input_backward_error());
    assert_eq!(
        wp_imp.forward(&x3, false).unwrap_err().python_error_name(),
        "NotImplementedError"
    );
}

#[test]
fn wavemoe_preserves_nondefault_thresholds_and_rejects_empty_buffers() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let r23: Value =
        serde_json::from_slice(&std::fs::read(root.join("evidence/references/23.json")).unwrap())
            .unwrap();
    let items = r23["items"].as_object().unwrap();

    // 1. WaveMoe::from_state 保留非默认 threshold_train / threshold_eval，并拒绝缺失或错误形状
    let spec_wm: InitSpec =
        serde_json::from_value(items[WAVEMOE_ID]["contract"]["inputs"]["init_spec"].clone())
            .unwrap();
    let cfg_wm: WaveMoeConfig =
        serde_json::from_value(items[WAVEMOE_ID]["contract"]["inputs"]["config_dual"].clone())
            .unwrap();
    let wm = WaveMoe::from_init_spec(cfg_wm.clone(), 401, &spec_wm).unwrap();
    let mut bufs = wm.f32_buffers();
    let custom_tr = vec![0.05_f32, 0.35_f32];
    let custom_ev = vec![0.07_f32, 0.45_f32];
    bufs.insert(
        "moe.gate.threshold_train".into(),
        Tensor::from_vec(custom_tr.clone(), 2, &Device::Cpu).unwrap(),
    );
    bufs.insert(
        "moe.gate.threshold_eval".into(),
        Tensor::from_vec(custom_ev.clone(), 2, &Device::Cpu).unwrap(),
    );
    let wm_custom =
        WaveMoe::from_state(cfg_wm.clone(), &wm.named_parameters(), Some(&bufs)).unwrap();
    assert_eq!(wm_custom.moe_block.moe.gate.threshold_train, custom_tr);
    assert_eq!(wm_custom.moe_block.moe.gate.threshold_eval, custom_ev);

    let mut bad_bufs = bufs.clone();
    bad_bufs.insert(
        "moe.gate.threshold_train".into(),
        Tensor::from_vec(vec![0.1_f32], 1, &Device::Cpu).unwrap(),
    );
    assert!(WaveMoe::from_state(cfg_wm.clone(), &wm.named_parameters(), Some(&bad_bufs)).is_err());

    let mut missing_thr = bufs;
    missing_thr.remove("moe.gate.threshold_eval");
    assert!(
        WaveMoe::from_state(cfg_wm.clone(), &wm.named_parameters(), Some(&missing_thr)).is_err()
    );

    // 2. decode_model_safetensors 拒绝剥离全部 f32 缓冲键的 safetensors（不静默回退默认滤波器）
    let empty_bufs = its_models::frequency::NamedTensors::new();
    let wm_no_buf = its_models::frequency::package::encode_frequency_safetensors(
        &wm.named_parameters(),
        &empty_bufs,
        &std::collections::BTreeMap::new(),
    )
    .unwrap();
    assert!(
        its_models::frequency::package::decode_model_safetensors(
            WAVEMOE_ID,
            &serde_json::to_value(&cfg_wm).unwrap(),
            &wm_no_buf,
        )
        .is_err()
    );

    let spec_wf: InitSpec =
        serde_json::from_value(items[WAVEFORM_ID]["contract"]["inputs"]["init_spec"].clone())
            .unwrap();
    let cfg_wf: WaveForMConfig =
        serde_json::from_value(items[WAVEFORM_ID]["contract"]["inputs"]["config"].clone()).unwrap();
    let wf = WaveForM::from_init_spec(cfg_wf.clone(), 401, &spec_wf).unwrap();
    let wf_no_buf = its_models::frequency::package::encode_frequency_safetensors(
        &wf.named_parameters(),
        &empty_bufs,
        &std::collections::BTreeMap::new(),
    )
    .unwrap();
    assert!(
        its_models::frequency::package::decode_model_safetensors(
            WAVEFORM_ID,
            &serde_json::to_value(&cfg_wf).unwrap(),
            &wf_no_buf,
        )
        .is_err()
    );

    // 3. WaveForM 非共享 zero_growth 仅统计真正构建邻接的活动层数（1 而非 4）
    let cfg_zg: WaveForMConfig =
        serde_json::from_value(items[WAVEFORM_ID]["zero_growth"]["inputs"]["config"].clone())
            .unwrap();
    let xz = Tensor::zeros(
        (2, cfg_zg.seq_len, cfg_zg.n_points),
        candle_core::DType::F32,
        &Device::Cpu,
    )
    .unwrap();
    let wf_zg = WaveForM::from_init_spec(cfg_zg, 424, &spec_wf).unwrap();
    let _ = wf_zg.forward(&xz).unwrap();
    assert_eq!(wf_zg.last_adj_build_calls(), 1);

    // 4. WPMixer patch_len > 子带长度返回 InvalidConfig，不发生负值强转 panic
    let spec_wp: InitSpec =
        serde_json::from_value(items[WPMIXER_ID]["contract"]["inputs"]["init_spec"].clone())
            .unwrap();
    let mut cfg_wp: WPMixerConfig =
        serde_json::from_value(items[WPMIXER_ID]["contract"]["inputs"]["config"].clone()).unwrap();
    cfg_wp.patch_len = 64;
    assert!(WPMixer::from_init_spec(cfg_wp, 401, &spec_wp).is_err());
}
