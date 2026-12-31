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
    assert!(wp.has_inplace_input_backward_error());
    let model = FrequencyModel::WPMixer(wp.clone());
    let bytes = model.encode_safetensors().unwrap();
    let _rt = its_models::frequency::package::decode_model_safetensors(
        WPMIXER_ID,
        &serde_json::to_value(&cfg_wp).unwrap(),
        &bytes,
    )
    .unwrap();
    let x3 = Tensor::zeros((2, 15, 3), candle_core::DType::F32, &Device::Cpu).unwrap();
    let _ = wp.forward(&x3, false).unwrap();
}
