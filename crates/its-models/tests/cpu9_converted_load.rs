#![cfg(feature = "future-cv-world")]
//! 无 Python `PATH` 纯 Rust 加载 7 份离线转换的 `4.0.1-cpu-9`（#26）`.safetensors` 权重与版本化推理包安全核验。

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use candle_core::{DType, Device, Tensor};
use its_core::RunContext;
use its_models::future_cv::FutureCvErrorKind;
use its_models::future_cv_world::cond_mamba_moe::{
    FutureCVCondMambaMoEWorld, FutureCVCondMambaMoEWorldConfig,
};
use its_models::future_cv_world::direct_fusion::{
    Config as DirectFusionConfig, FutureCVDirectFusionWorldModel,
};
use its_models::future_cv_world::inverted::{Config as InvertedConfig, FutureCVInvertedWorldModel};
use its_models::future_cv_world::mamba_cross_attn::{
    FutureCVMambaCrossAttnOnly, FutureCVMambaCrossAttnOnlyConfig,
};
use its_models::future_cv_world::package::{
    ALL_FUTURE_CV_WORLD_IDS, AnyFutureCvWorldModel, AnyFutureCvWorldOutput, OOD_SUPPORT_COUNT_KEY,
    decode_from_safetensors, decode_future_cv_world_safetensors,
    encode_future_cv_world_safetensors,
};
use its_models::future_cv_world::paper_aligned::{
    FutureCVPaperAlignedConfig, FutureCVPaperAlignedWorldModel,
    FutureCVPaperAlignedWorldModelConcatFusion, FutureCVPaperAlignedWorldModelOracleZeroed,
    PaDwt1d, PaIdwt1d,
};
use its_models::future_cv_world::{
    FUTURE_CV_COND_MAMBA_MOE_WORLD_ID, FUTURE_CV_DIRECT_FUSION_WORLD_MODEL_ID,
    FUTURE_CV_INVERTED_WORLD_MODEL_ID, FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID,
    FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID, FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID,
    FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID, FutureCvInitSpec, FutureCvWorldErrorKind,
    FutureCvWorldModel,
};
use its_models::{Expected, PackageKind, check_package};
use safetensors::{Dtype, SafeTensors, View};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn load_r26() -> Value {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    serde_json::from_slice(&std::fs::read(root.join("evidence/references/26.json")).unwrap())
        .unwrap()
}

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

fn assert_all_finite(t: &Tensor, label: &str) {
    let vals = t
        .detach()
        .contiguous()
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert!(!vals.is_empty(), "{label} output should be non-empty");
    assert!(
        vals.iter().all(|v| v.is_finite()),
        "{label} output contains non-finite values"
    );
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

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn init_model(id: &str, cfg: &Value, spec: &FutureCvInitSpec, seed: u64) -> AnyFutureCvWorldModel {
    match id {
        FUTURE_CV_COND_MAMBA_MOE_WORLD_ID => {
            let c = FutureCVCondMambaMoEWorldConfig::from_json_checked(cfg).unwrap();
            AnyFutureCvWorldModel::FutureCVCondMambaMoEWorld(
                FutureCVCondMambaMoEWorld::init(c, spec, seed).unwrap(),
            )
        }
        FUTURE_CV_DIRECT_FUSION_WORLD_MODEL_ID => {
            let c: DirectFusionConfig = serde_json::from_value(cfg.clone()).unwrap();
            AnyFutureCvWorldModel::FutureCVDirectFusionWorldModel(
                FutureCVDirectFusionWorldModel::init(c, spec, seed).unwrap(),
            )
        }
        FUTURE_CV_INVERTED_WORLD_MODEL_ID => {
            let c: InvertedConfig = serde_json::from_value(cfg.clone()).unwrap();
            AnyFutureCvWorldModel::FutureCVInvertedWorldModel(
                FutureCVInvertedWorldModel::init(c, spec, seed).unwrap(),
            )
        }
        FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID => {
            let c = FutureCVMambaCrossAttnOnlyConfig::from_json_checked(cfg).unwrap();
            AnyFutureCvWorldModel::FutureCVMambaCrossAttnOnly(
                FutureCVMambaCrossAttnOnly::init(c, spec, seed).unwrap(),
            )
        }
        FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID => {
            let c = FutureCVPaperAlignedConfig::from_json_checked(cfg, id).unwrap();
            AnyFutureCvWorldModel::FutureCVPaperAlignedWorldModel(
                FutureCVPaperAlignedWorldModel::init(c, spec, seed).unwrap(),
            )
        }
        FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID => {
            let c = FutureCVPaperAlignedConfig::from_json_checked(cfg, id).unwrap();
            AnyFutureCvWorldModel::FutureCVPaperAlignedWorldModelConcatFusion(
                FutureCVPaperAlignedWorldModelConcatFusion::init(c, spec, seed).unwrap(),
            )
        }
        FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID => {
            let c = FutureCVPaperAlignedConfig::from_json_checked(cfg, id).unwrap();
            AnyFutureCvWorldModel::FutureCVPaperAlignedWorldModelOracleZeroed(
                FutureCVPaperAlignedWorldModelOracleZeroed::init(c, spec, seed).unwrap(),
            )
        }
        other => panic!("unexpected id: {other}"),
    }
}

fn forward_contract(
    model: &AnyFutureCvWorldModel,
    contract_inputs: &Value,
) -> AnyFutureCvWorldOutput {
    let x_hist = parse_f32(&contract_inputs["x_hist"]);
    let quality_ctx = parse_f32(&contract_inputs["quality_ctx"]);
    let future_cv = parse_f32(&contract_inputs["future_cv"]);
    let y_baseline = parse_f32(&contract_inputs["y_baseline"]);
    let y_history = parse_f32(&contract_inputs["y_history"]);
    model
        .forward(
            &x_hist,
            &quality_ctx,
            &future_cv,
            Some(&y_baseline),
            Some(&y_history),
        )
        .unwrap()
}

fn assert_outputs_bit_equal(a: &AnyFutureCvWorldOutput, b: &AnyFutureCvWorldOutput, label: &str) {
    assert_eq!(max_abs_diff(&a.y_main, &b.y_main), 0.0, "{label} y_main");
    match (&a.y_quality, &b.y_quality) {
        (Some(qa), Some(qb)) => assert_eq!(max_abs_diff(qa, qb), 0.0, "{label} y_quality"),
        (None, None) => {}
        _ => panic!("{label} y_quality presence mismatch"),
    }
}

struct TestRawTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl View for &TestRawTensor {
    fn dtype(&self) -> Dtype {
        self.dtype
    }
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.data)
    }
    fn data_len(&self) -> usize {
        self.data.len()
    }
}

fn serialize_raw_entry(name: &str, dtype: Dtype, shape: Vec<usize>, data: Vec<u8>) -> Vec<u8> {
    let raw = TestRawTensor { dtype, shape, data };
    let mut entries = BTreeMap::new();
    entries.insert(name, &raw);
    safetensors::tensor::serialize(entries, None).unwrap()
}

fn create_dir_link(link_path: &Path, target_dir: &Path) {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target_dir, link_path).unwrap();
    }
    #[cfg(windows)]
    {
        let cmd_exe = std::env::var_os("SYSTEMROOT")
            .map(|root| PathBuf::from(root).join("System32").join("cmd.exe"))
            .unwrap_or_else(|| PathBuf::from("cmd.exe"));
        let out = std::process::Command::new(cmd_exe)
            .args([
                "/C",
                "mklink",
                "/J",
                &link_path.to_string_lossy(),
                &target_dir.to_string_lossy(),
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "mklink /J should create NTFS junction"
        );
    }
}

#[test]
fn roundtrips_all_seven_models_safetensors_and_packages_and_weights_sha256() {
    let r26 = load_r26();
    let ctx = RunContext::new(64 << 20, None);

    for id in ALL_FUTURE_CV_WORLD_IDS {
        let train_case = &r26["items"][id]["train_401"];
        let cfg = &train_case["inputs"]["config"];
        let spec: FutureCvInitSpec =
            serde_json::from_value(train_case["inputs"]["init_spec"].clone()).unwrap();
        let seed = train_case["inputs"]["init_seed"].as_u64().unwrap();
        let expected_sha = train_case["outputs"]["initial_weights_sha256"]
            .as_str()
            .unwrap();
        let contract_inputs = &r26["items"][id]["contract"]["inputs"];

        let model = init_model(id, cfg, &spec, seed);
        assert_eq!(model.id(), id);
        let orig_sha = model.weights_sha256().unwrap();
        assert_eq!(
            orig_sha, expected_sha,
            "{id} initial_weights_sha256 mismatch"
        );
        let orig_params = model.named_parameters();
        let orig_f32_bufs = model.f32_buffers().unwrap();
        let orig_i64_bufs = model.i64_buffers();

        if id == FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID {
            assert!(!model.respond_eligible());
            let err = model
                .require_respond()
                .err()
                .expect("OracleZeroed must reject Respond");
            assert_eq!(err.kind, FutureCvErrorKind::UnsupportedCapability);
        } else {
            assert!(model.respond_eligible(), "{id} should be respond eligible");
            assert!(model.require_respond().is_ok());
        }

        let out_orig = forward_contract(&model, contract_inputs);
        assert_all_finite(&out_orig.y_main, &format!("{id}/orig.y_main"));
        if let Some(ref q) = out_orig.y_quality {
            assert_all_finite(q, &format!("{id}/orig.y_quality"));
        }

        // safetensors 编解码往返一致。
        let bytes =
            encode_future_cv_world_safetensors(&orig_params, &orig_f32_bufs, &orig_i64_bufs)
                .unwrap();
        let rt_model = decode_from_safetensors(id, cfg, &bytes).unwrap();
        assert_eq!(rt_model.weights_sha256().unwrap(), orig_sha);
        let rt_params = rt_model.named_parameters();
        assert_eq!(
            orig_params.keys().collect::<Vec<_>>(),
            rt_params.keys().collect::<Vec<_>>()
        );
        for (k, v) in &orig_params {
            assert_eq!(max_abs_diff(v, &rt_params[k]), 0.0, "{id}/{k} param diff");
        }
        let rt_f32_bufs = rt_model.f32_buffers().unwrap();
        assert_eq!(
            orig_f32_bufs.keys().collect::<Vec<_>>(),
            rt_f32_bufs.keys().collect::<Vec<_>>()
        );
        for (k, v) in &orig_f32_bufs {
            assert_eq!(max_abs_diff(v, &rt_f32_bufs[k]), 0.0, "{id}/{k} buf diff");
        }
        assert_eq!(orig_i64_bufs, rt_model.i64_buffers());
        let out_rt = forward_contract(&rt_model, contract_inputs);
        assert_outputs_bit_equal(&out_orig, &out_rt, &format!("{id}/safetensors"));

        // 版本化推理包安全保存/加载往返与 check_package 核验。
        let tmp = tempfile::tempdir().unwrap();
        let pkg_dir = tmp.path().join("pkg-v1");
        model.save_package(&pkg_dir, &ctx).unwrap();

        let cols: Vec<String> = (0..model.input_channels())
            .map(|i| format!("ch_{i}"))
            .collect();
        let partitions = vec!["weights".to_owned()];
        let expected = Expected {
            id,
            task: model.task(),
            implementation_version: "1",
            kind: PackageKind::Inference,
            columns: &cols,
            transforms: &[],
            partitions: &partitions,
        };
        check_package(&pkg_dir, &expected).unwrap();

        // 拒绝覆盖已存在的推理包目录。
        assert!(model.save_package(&pkg_dir, &ctx).is_err());

        // 内存预算不足时拒绝写入与加载，且不留半成品目录、完整保留 resource_exhausted 错误码。
        let tiny_ctx = RunContext::new(64, None);
        let oom_dir = tmp.path().join("pkg-oom");
        let oom_err = model.save_package(&oom_dir, &tiny_ctx).unwrap_err();
        assert_eq!(oom_err.to_core_error().code, "resource_exhausted");
        assert!(!oom_dir.exists());
        let oom_load = AnyFutureCvWorldModel::load_package(&pkg_dir, &tiny_ctx).unwrap_err();
        assert_eq!(oom_load.to_core_error().code, "resource_exhausted");

        // 取消上下文拒绝保存与加载并保留 cancelled 错误码。
        let cancelled_ctx = RunContext::new(64 << 20, None);
        cancelled_ctx.cancel();
        let cancel_save = model
            .save_package(&tmp.path().join("pkg-cancel"), &cancelled_ctx)
            .unwrap_err();
        assert_eq!(cancel_save.to_core_error().code, "cancelled");
        let cancel_load =
            AnyFutureCvWorldModel::load_package(&pkg_dir, &cancelled_ctx).unwrap_err();
        assert_eq!(cancel_load.to_core_error().code, "cancelled");

        // 过期 deadline 拒绝保存与加载并保留 deadline_exceeded 错误码。
        let expired_ctx = RunContext::new(64 << 20, Some(Instant::now()));
        std::thread::sleep(Duration::from_millis(2));
        let exp_save = model
            .save_package(&tmp.path().join("pkg-exp"), &expired_ctx)
            .unwrap_err();
        assert_eq!(exp_save.to_core_error().code, "deadline_exceeded");
        let exp_load = AnyFutureCvWorldModel::load_package(&pkg_dir, &expired_ctx).unwrap_err();
        assert_eq!(exp_load.to_core_error().code, "deadline_exceeded");

        let loaded = AnyFutureCvWorldModel::load_package(&pkg_dir, &ctx).unwrap();
        assert_eq!(loaded.id(), id);
        assert_eq!(loaded.weights_sha256().unwrap(), orig_sha);
        assert_eq!(loaded.i64_buffers(), orig_i64_bufs);
        assert_eq!(loaded.respond_eligible(), model.respond_eligible());
        let out_pkg = forward_contract(&loaded, contract_inputs);
        assert_outputs_bit_equal(&out_orig, &out_pkg, &format!("{id}/load_package"));

        let loaded_pinned = AnyFutureCvWorldModel::load_inference(
            &pkg_dir,
            id,
            model.task(),
            &model.config_json().unwrap(),
            model.input_channels(),
            &ctx,
        )
        .unwrap();
        assert_eq!(loaded_pinned.weights_sha256().unwrap(), orig_sha);
        let out_pinned = forward_contract(&loaded_pinned, contract_inputs);
        assert_outputs_bit_equal(&out_orig, &out_pinned, &format!("{id}/load_inference"));
    }

    // 专项 1：CondMambaMoEWorld 开启 OODHead（含非零 support_count [1] 与 support_mean/m2）往返。
    let spec = FutureCvInitSpec::default();
    {
        let mut ood_cfg_val =
            r26["items"][FUTURE_CV_COND_MAMBA_MOE_WORLD_ID]["train_401"]["inputs"]["config"]
                .clone();
        ood_cfg_val["enable_ood_head"] = json!(true);
        let ood_cfg = FutureCVCondMambaMoEWorldConfig::from_json_checked(&ood_cfg_val).unwrap();
        let mut m = FutureCVCondMambaMoEWorld::init(ood_cfg, &spec, 401).unwrap();
        let ci = &r26["items"][FUTURE_CV_COND_MAMBA_MOE_WORLD_ID]["contract"]["inputs"];
        let _ = m
            .forward_mut(
                &parse_f32(&ci["x_hist"]),
                &parse_f32(&ci["quality_ctx"]),
                &parse_f32(&ci["future_cv"]),
                Some(&parse_f32(&ci["y_baseline"])),
                Some(&parse_f32(&ci["y_history"])),
                true,
            )
            .unwrap();
        assert_eq!(m.i64_buffers().get(OOD_SUPPORT_COUNT_KEY), Some(&2));
        let wrapped = AnyFutureCvWorldModel::FutureCVCondMambaMoEWorld(m);
        let st_bytes = wrapped.encode_safetensors().unwrap();
        let raw_st = SafeTensors::deserialize(&st_bytes).unwrap();
        assert_eq!(raw_st.tensor(OOD_SUPPORT_COUNT_KEY).unwrap().shape(), &[1]);
        let tmp = tempfile::tempdir().unwrap();
        let pkg_dir = tmp.path().join("ood-pkg");
        wrapped.save_package(&pkg_dir, &ctx).unwrap();
        let reloaded = AnyFutureCvWorldModel::load_package(&pkg_dir, &ctx).unwrap();
        assert_eq!(reloaded.i64_buffers().get(OOD_SUPPORT_COUNT_KEY), Some(&2));
        assert_outputs_bit_equal(
            &forward_contract(&wrapped, ci),
            &forward_contract(&reloaded, ci),
            "ood_head package roundtrip",
        );
    }

    // 专项 2：InvertedWorldModel residual_film（冻结与非冻结两种 0D 标量 cv_inject_gamma）往返。
    for freeze in [false, true] {
        let mut inv_cfg_val =
            r26["items"][FUTURE_CV_INVERTED_WORLD_MODEL_ID]["train_401"]["inputs"]["config"]
                .clone();
        inv_cfg_val["cv_injection_mode"] = json!("residual_film");
        inv_cfg_val["cv_inject_freeze"] = json!(freeze);
        let model = init_model(FUTURE_CV_INVERTED_WORLD_MODEL_ID, &inv_cfg_val, &spec, 401);
        let ci = &r26["items"][FUTURE_CV_INVERTED_WORLD_MODEL_ID]["contract"]["inputs"];
        if freeze {
            assert!(model.f32_buffers().unwrap().contains_key("cv_inject_gamma"));
        } else {
            assert!(model.named_parameters().contains_key("cv_inject_gamma"));
        }
        let tmp = tempfile::tempdir().unwrap();
        let pkg_dir = tmp.path().join(format!("inv-freeze-{freeze}"));
        model.save_package(&pkg_dir, &ctx).unwrap();
        let reloaded = AnyFutureCvWorldModel::load_package(&pkg_dir, &ctx).unwrap();
        assert_eq!(
            model.weights_sha256().unwrap(),
            reloaded.weights_sha256().unwrap()
        );
        assert_outputs_bit_equal(
            &forward_contract(&model, ci),
            &forward_contract(&reloaded, ci),
            &format!("inverted freeze={freeze}"),
        );
    }

    // 专项 3：MambaCrossAttnOnly process_pretrain 单头（y_quality=None）与 legacy 全缺 quality_head 加载。
    {
        let mut pre_cfg =
            r26["items"][FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID]["train_401"]["inputs"]["config"]
                .clone();
        pre_cfg["world_model_stage"] = json!("process_pretrain");
        let pre_model = init_model(FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID, &pre_cfg, &spec, 401);
        let ci = &r26["items"][FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID]["contract"]["inputs"];
        let out_pre = forward_contract(&pre_model, ci);
        assert!(out_pre.y_quality.is_none());
        let tmp = tempfile::tempdir().unwrap();
        let pkg_dir = tmp.path().join("mca-pretrain");
        pre_model.save_package(&pkg_dir, &ctx).unwrap();
        let reloaded = AnyFutureCvWorldModel::load_package(&pkg_dir, &ctx).unwrap();
        let out_rt = forward_contract(&reloaded, ci);
        assert!(out_rt.y_quality.is_none());
        assert_outputs_bit_equal(&out_pre, &out_rt, "mca pretrain package");

        // legacy 全缺 quality_head 可在 joint 模式解码，半缺则报错。
        let joint_cfg =
            &r26["items"][FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID]["train_401"]["inputs"]["config"];
        let pre_bytes = pre_model.encode_safetensors().unwrap();
        let legacy_joint =
            decode_from_safetensors(FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID, joint_cfg, &pre_bytes)
                .unwrap();
        assert!(forward_contract(&legacy_joint, ci).y_quality.is_some());
    }
}

#[test]
fn rejects_corrupt_missing_extra_nan_non_whitelist_i64_and_unknown_id() {
    let r26 = load_r26();
    let empty_f32 = BTreeMap::new();
    let empty_i64 = BTreeMap::new();
    let empty_bytes =
        encode_future_cv_world_safetensors(&empty_f32, &empty_f32, &empty_i64).unwrap();

    // 白名单 I64 校验：仅 ood_head.support_count 形状 [1] 放行；0D []、非白名单键、非法形状/dtype/非有限浮点全部拒绝。
    let valid_ood_i64 = serialize_raw_entry(
        OOD_SUPPORT_COUNT_KEY,
        Dtype::I64,
        vec![1],
        12i64.to_le_bytes().to_vec(),
    );
    let (_, decoded_ood) = decode_future_cv_world_safetensors(&valid_ood_i64).unwrap();
    assert_eq!(decoded_ood.get(OOD_SUPPORT_COUNT_KEY), Some(&12));

    let bad_ood_0d = serialize_raw_entry(
        OOD_SUPPORT_COUNT_KEY,
        Dtype::I64,
        vec![],
        12i64.to_le_bytes().to_vec(),
    );
    assert!(decode_future_cv_world_safetensors(&bad_ood_0d).is_err());

    let bad_ood_vec2 = serialize_raw_entry(
        OOD_SUPPORT_COUNT_KEY,
        Dtype::I64,
        vec![2],
        [1i64.to_le_bytes(), 2i64.to_le_bytes()].concat(),
    );
    assert!(decode_future_cv_world_safetensors(&bad_ood_vec2).is_err());

    let bad_ood_rank2 = serialize_raw_entry(
        OOD_SUPPORT_COUNT_KEY,
        Dtype::I64,
        vec![1, 1],
        1i64.to_le_bytes().to_vec(),
    );
    assert!(decode_future_cv_world_safetensors(&bad_ood_rank2).is_err());

    let non_whitelist_nbt = serialize_raw_entry(
        "backbone.encoder.norm.1.num_batches_tracked",
        Dtype::I64,
        vec![],
        7i64.to_le_bytes().to_vec(),
    );
    assert!(decode_future_cv_world_safetensors(&non_whitelist_nbt).is_err());

    let non_whitelist_vec1 = serialize_raw_entry(
        "unexpected.i64.buf",
        Dtype::I64,
        vec![1],
        1i64.to_le_bytes().to_vec(),
    );
    assert!(decode_future_cv_world_safetensors(&non_whitelist_vec1).is_err());

    // 编码侧同样拒绝非白名单 I64 键与非有限 F32。
    let mut bad_i64_map = BTreeMap::new();
    bad_i64_map.insert("unexpected.i64.buf".to_owned(), 1);
    assert!(encode_future_cv_world_safetensors(&empty_f32, &empty_f32, &bad_i64_map).is_err());

    let mut nan_f32_map = BTreeMap::new();
    nan_f32_map.insert(
        "nan_param".to_owned(),
        Tensor::from_vec(vec![f32::NAN], &[1], &Device::Cpu).unwrap(),
    );
    assert!(encode_future_cv_world_safetensors(&nan_f32_map, &empty_f32, &empty_i64).is_err());

    let bad_dtype_f64 = serialize_raw_entry(
        "bad_f64",
        Dtype::F64,
        vec![1],
        1.0f64.to_le_bytes().to_vec(),
    );
    assert!(decode_future_cv_world_safetensors(&bad_dtype_f64).is_err());

    let bad_dtype_i32 =
        serialize_raw_entry("bad_i32", Dtype::I32, vec![1], 1i32.to_le_bytes().to_vec());
    assert!(decode_future_cv_world_safetensors(&bad_dtype_i32).is_err());

    let nan_f32 = serialize_raw_entry(
        "nan_w",
        Dtype::F32,
        vec![1],
        f32::NAN.to_le_bytes().to_vec(),
    );
    assert!(decode_future_cv_world_safetensors(&nan_f32).is_err());

    let inf_f32 = serialize_raw_entry(
        "inf_w",
        Dtype::F32,
        vec![1],
        f32::INFINITY.to_le_bytes().to_vec(),
    );
    assert!(decode_future_cv_world_safetensors(&inf_f32).is_err());

    // 未知 ID 静态脱敏，不回显用户输入。
    let unknown_err =
        decode_from_safetensors("unknown:secret_probe_id", &json!({}), &empty_bytes).unwrap_err();
    assert!(!unknown_err.reason.contains("secret_probe_id"));
    assert!(!unknown_err.origin.contains("secret_probe_id"));

    let spec = FutureCvInitSpec::default();
    for id in ALL_FUTURE_CV_WORLD_IDS {
        let cfg = &r26["items"][id]["train_401"]["inputs"]["config"];
        assert!(decode_from_safetensors(id, cfg, b"bad").is_err());
        assert!(decode_from_safetensors(id, cfg, &empty_bytes).is_err());

        let model = init_model(id, cfg, &spec, 401);
        let params = model.named_parameters();
        let f32_bufs = model.f32_buffers().unwrap();
        let i64_bufs = model.i64_buffers();

        // 缺第一个参数键（MambaCrossAttnOnly 字典序首键为 inner.*）必拒。
        let first_param = params.keys().next().unwrap().clone();
        let mut missing_param = params.clone();
        missing_param.remove(&first_param);
        let mp_bytes =
            encode_future_cv_world_safetensors(&missing_param, &f32_bufs, &i64_bufs).unwrap();
        assert!(
            decode_from_safetensors(id, cfg, &mp_bytes).is_err(),
            "{id} must reject missing param {first_param}"
        );

        // 多余浮点张量键必拒。
        let mut extra_f32 = f32_bufs.clone();
        extra_f32.insert(
            "unexpected.extra.buffer".into(),
            Tensor::zeros((1,), DType::F32, &Device::Cpu).unwrap(),
        );
        let ef_bytes = encode_future_cv_world_safetensors(&params, &extra_f32, &i64_bufs).unwrap();
        assert!(
            decode_from_safetensors(id, cfg, &ef_bytes).is_err(),
            "{id} must reject extra f32 tensor"
        );

        // 含浮点缓冲模型：缺全部或任一缓冲键必拒。
        if !f32_bufs.is_empty() {
            let no_buf =
                encode_future_cv_world_safetensors(&params, &empty_f32, &i64_bufs).unwrap();
            assert!(
                decode_from_safetensors(id, cfg, &no_buf).is_err(),
                "{id} must reject empty f32 buffers"
            );
            for buf_key in f32_bufs.keys() {
                let mut missing_one = f32_bufs.clone();
                missing_one.remove(buf_key);
                let one_bytes =
                    encode_future_cv_world_safetensors(&params, &missing_one, &i64_bufs).unwrap();
                assert!(
                    decode_from_safetensors(id, cfg, &one_bytes).is_err(),
                    "{id} must reject missing f32 buffer {buf_key}"
                );
            }
        }

        // 所有 train_401 默认配置均无 I64 缓冲：注入 ood_head.support_count 必须全部拒绝！
        assert!(i64_bufs.is_empty());
        let mut extra_i64 = BTreeMap::new();
        extra_i64.insert(OOD_SUPPORT_COUNT_KEY.to_owned(), 0);
        let ei_bytes = encode_future_cv_world_safetensors(&params, &f32_bufs, &extra_i64).unwrap();
        assert!(
            decode_from_safetensors(id, cfg, &ei_bytes).is_err(),
            "{id} must reject unexpected i64 buffer"
        );

        // ConcatFusion 严禁出现 fusion_attn.* 键。
        if id == FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID {
            let mut rogue_attn = params.clone();
            rogue_attn.insert(
                "fusion_attn.in_proj_weight".to_owned(),
                Tensor::zeros((24, 8), DType::F32, &Device::Cpu).unwrap(),
            );
            let bad =
                encode_future_cv_world_safetensors(&rogue_attn, &f32_bufs, &i64_bufs).unwrap();
            assert!(decode_from_safetensors(id, cfg, &bad).is_err());
        }

        // MambaCrossAttnOnly 半缺 quality_head.* 必拒。
        if id == FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID {
            let mut partial_qh = params.clone();
            partial_qh.remove("quality_head.network.4.bias");
            let bad =
                encode_future_cv_world_safetensors(&partial_qh, &f32_bufs, &i64_bufs).unwrap();
            let err = decode_from_safetensors(id, cfg, &bad).unwrap_err();
            assert_eq!(err.reason, "partial_legacy_quality_head");
        }
    }

    // CondMambaMoEWorld 开启 OODHead 时：缺 ood_head.support_count 与负数 support_count 必拒。
    {
        let mut ood_cfg =
            r26["items"][FUTURE_CV_COND_MAMBA_MOE_WORLD_ID]["train_401"]["inputs"]["config"]
                .clone();
        ood_cfg["enable_ood_head"] = json!(true);
        let model = init_model(FUTURE_CV_COND_MAMBA_MOE_WORLD_ID, &ood_cfg, &spec, 401);
        let params = model.named_parameters();
        let f32_bufs = model.f32_buffers().unwrap();

        let no_i64 = encode_future_cv_world_safetensors(&params, &f32_bufs, &empty_i64).unwrap();
        assert!(
            decode_from_safetensors(FUTURE_CV_COND_MAMBA_MOE_WORLD_ID, &ood_cfg, &no_i64).is_err()
        );

        let mut neg_i64 = BTreeMap::new();
        neg_i64.insert(OOD_SUPPORT_COUNT_KEY.to_owned(), -1);
        let neg_bytes = encode_future_cv_world_safetensors(&params, &f32_bufs, &neg_i64).unwrap();
        assert!(
            decode_from_safetensors(FUTURE_CV_COND_MAMBA_MOE_WORLD_ID, &ood_cfg, &neg_bytes)
                .is_err()
        );
    }
}

#[test]
fn rejects_tampered_package_manifest_weights_symlinks_and_oracle_zeroed_respond() {
    let r26 = load_r26();
    let spec = FutureCvInitSpec::default();
    let ctx = RunContext::new(64 << 20, None);
    let id = FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID;
    let cfg = &r26["items"][id]["train_401"]["inputs"]["config"];
    let model = init_model(id, cfg, &spec, 401);
    let model_cfg_json = model.config_json().unwrap();
    let task = model.task();
    let channels = model.input_channels();

    // 1. 附加未声明文件与篡改 manifest.json 字段均拒绝加载。
    {
        let tmp = tempfile::tempdir().unwrap();
        let pkg = tmp.path().join("pkg-manifest");
        model.save_package(&pkg, &ctx).unwrap();

        let extra_file = pkg.join("rogue.txt");
        std::fs::write(&extra_file, b"rogue").unwrap();
        assert!(AnyFutureCvWorldModel::load_package(&pkg, &ctx).is_err());
        assert!(
            AnyFutureCvWorldModel::load_inference(&pkg, id, task, &model_cfg_json, channels, &ctx)
                .is_err()
        );
        std::fs::remove_file(&extra_file).unwrap();

        let manifest_path = pkg.join("manifest.json");
        let orig_manifest = std::fs::read(&manifest_path).unwrap();

        // 篡改为未知 ID：必须拒绝且不回显未知 ID。
        let mut bad_unknown: Value = serde_json::from_slice(&orig_manifest).unwrap();
        bad_unknown["id"] = json!("unknown:evil_pkg_id");
        std::fs::write(&manifest_path, serde_json::to_vec(&bad_unknown).unwrap()).unwrap();
        let err = AnyFutureCvWorldModel::load_package(&pkg, &ctx).unwrap_err();
        assert!(!err.reason.contains("evil_pkg_id"));
        assert!(!err.origin.contains("evil_pkg_id"));

        // 篡改为另一模型 ID：结构与权重不匹配，必须拒绝。
        let mut bad_id: Value = serde_json::from_slice(&orig_manifest).unwrap();
        bad_id["id"] = json!(FUTURE_CV_DIRECT_FUSION_WORLD_MODEL_ID);
        std::fs::write(&manifest_path, serde_json::to_vec(&bad_id).unwrap()).unwrap();
        assert!(AnyFutureCvWorldModel::load_package(&pkg, &ctx).is_err());
        assert!(
            AnyFutureCvWorldModel::load_inference(&pkg, id, task, &model_cfg_json, channels, &ctx)
                .is_err()
        );

        // 篡改 columns 长度：与模型通道数不符，必须拒绝。
        let mut bad_cols: Value = serde_json::from_slice(&orig_manifest).unwrap();
        bad_cols["columns"] = json!(["ch_0"]);
        std::fs::write(&manifest_path, serde_json::to_vec(&bad_cols).unwrap()).unwrap();
        assert!(AnyFutureCvWorldModel::load_package(&pkg, &ctx).is_err());
    }

    // 2. 篡改 structure.json 或期望配置不匹配 -> 拒绝加载。
    {
        let tmp = tempfile::tempdir().unwrap();
        let pkg = tmp.path().join("pkg-structure");
        model.save_package(&pkg, &ctx).unwrap();

        let mut wrong_expected_cfg = model_cfg_json.clone();
        wrong_expected_cfg["pred_len"] = json!(99);
        assert!(
            AnyFutureCvWorldModel::load_inference(
                &pkg,
                id,
                task,
                &wrong_expected_cfg,
                channels,
                &ctx,
            )
            .is_err()
        );

        let struct_path = pkg.join("structure.json");
        let mut raw = std::fs::read(&struct_path).unwrap();
        raw[0] ^= 0x01;
        std::fs::write(&struct_path, raw).unwrap();
        assert!(AnyFutureCvWorldModel::load_package(&pkg, &ctx).is_err());
    }

    // 3. 篡改 weights.safetensors -> SHA-256 校验拒绝加载。
    {
        let tmp = tempfile::tempdir().unwrap();
        let pkg = tmp.path().join("pkg-weights");
        model.save_package(&pkg, &ctx).unwrap();

        let weights_path = pkg.join("weights.safetensors");
        let mut raw = std::fs::read(&weights_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        std::fs::write(&weights_path, raw).unwrap();
        assert!(AnyFutureCvWorldModel::load_package(&pkg, &ctx).is_err());
    }

    // 4. 符号链接 / 目录联接目标（加载目标、保存目标、保存父目录）一律拒绝。
    {
        let tmp = tempfile::tempdir().unwrap();
        let real_pkg = tmp.path().join("real-pkg");
        model.save_package(&real_pkg, &ctx).unwrap();

        let link_pkg = tmp.path().join("link-pkg");
        create_dir_link(&link_pkg, &real_pkg);

        assert!(AnyFutureCvWorldModel::load_package(&link_pkg, &ctx).is_err());
        assert!(
            AnyFutureCvWorldModel::load_inference(
                &link_pkg,
                id,
                task,
                &model_cfg_json,
                channels,
                &ctx,
            )
            .is_err()
        );
        assert!(model.save_package(&link_pkg, &ctx).is_err());

        let real_parent = tmp.path().join("real-parent");
        std::fs::create_dir(&real_parent).unwrap();
        let link_parent = tmp.path().join("link-parent");
        create_dir_link(&link_parent, &real_parent);
        assert!(
            model
                .save_package(&link_parent.join("nested-pkg"), &ctx)
                .is_err()
        );
    }

    // 5. OracleZeroed 负对照：初始化、safetensors 重载与推理包重载后均拒绝 Respond 且对 future_cv 不敏感。
    {
        let oz_id = FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID;
        let oz_cfg = &r26["items"][oz_id]["train_401"]["inputs"]["config"];
        let oz_ci = &r26["items"][oz_id]["contract"]["inputs"];
        let oz = init_model(oz_id, oz_cfg, &spec, 401);
        let tmp = tempfile::tempdir().unwrap();
        let pkg = tmp.path().join("oz-pkg");
        oz.save_package(&pkg, &ctx).unwrap();
        let oz_loaded = AnyFutureCvWorldModel::load_package(&pkg, &ctx).unwrap();

        for cand in [&oz, &oz_loaded] {
            assert!(!cand.respond_eligible());
            let err = cand
                .require_respond()
                .err()
                .expect("OracleZeroed must reject Respond");
            assert_eq!(err.kind, FutureCvErrorKind::UnsupportedCapability);

            let xh = parse_f32(&oz_ci["x_hist"]);
            let qc = parse_f32(&oz_ci["quality_ctx"]);
            let fcv = parse_f32(&oz_ci["future_cv"]);
            let fcv_pt = parse_f32(&oz_ci["future_cv_perturbed"]);
            let yb = parse_f32(&oz_ci["y_baseline"]);
            let yh = parse_f32(&oz_ci["y_history"]);
            let y1 = cand.forward(&xh, &qc, &fcv, Some(&yb), Some(&yh)).unwrap();
            let y2 = cand
                .forward(&xh, &qc, &fcv_pt, Some(&yb), Some(&yh))
                .unwrap();
            assert_eq!(max_abs_diff(&y1.y_main, &y2.y_main), 0.0);
        }
    }
}

#[test]
fn loads_all_seven_converted_cpu9_safetensors_without_python() {
    let Ok(raw_dir) = std::env::var("ITS_CPU9_CONVERTED_DIR") else {
        return;
    };
    let dir = PathBuf::from(raw_dir);
    let manifest_path = {
        let conv = dir.join("cpu9-conversion.json");
        if conv.exists() {
            conv
        } else {
            dir.join("manifest.json")
        }
    };
    let manifest: Value = serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    assert_eq!(manifest["schema_version"].as_u64().unwrap(), 1);
    assert_eq!(manifest["rule_version"].as_str().unwrap(), "4.0.1-cpu-9");
    let files = manifest["files"].as_array().unwrap();
    assert_eq!(files.len(), 7);

    let r26 = load_r26();
    let ctx = RunContext::new(64 << 20, None);

    let mut checked_ids = Vec::new();
    for entry in files {
        assert_eq!(entry["ticket"].as_u64().unwrap(), 26);
        let id = entry["id"].as_str().unwrap();
        let branch = entry["branch"].as_str().unwrap();
        assert_eq!(branch, "train_401");
        let fname = entry["file"].as_str().unwrap();
        let bytes = std::fs::read(dir.join(fname)).unwrap();
        if let Some(expected_file_sha) = entry.get("safetensors_sha256").and_then(Value::as_str) {
            assert_eq!(
                sha256_hex(&bytes),
                expected_file_sha,
                "{id} safetensors_sha256 mismatch"
            );
        }

        let case = &r26["items"][id][branch];
        let cfg = &case["inputs"]["config"];
        let expected_hash = case["outputs"]["initial_weights_sha256"].as_str().unwrap();

        let model = AnyFutureCvWorldModel::decode_from_safetensors(id, cfg, &bytes).unwrap();
        assert_eq!(
            model.weights_sha256().unwrap(),
            expected_hash,
            "{id} weights_sha256 mismatch"
        );
        let orig_params = model.named_parameters();
        let orig_f32_bufs = model.f32_buffers().unwrap();
        let orig_i64_bufs = model.i64_buffers();
        if let Some(expected_count) = entry.get("tensor_count").and_then(Value::as_u64) {
            let actual_count =
                (orig_params.len() + orig_f32_bufs.len() + orig_i64_bufs.len()) as u64;
            assert_eq!(actual_count, expected_count, "{id} tensor_count mismatch");
            let contract_count = match id {
                FUTURE_CV_COND_MAMBA_MOE_WORLD_ID => 124,
                FUTURE_CV_DIRECT_FUSION_WORLD_MODEL_ID => 55,
                FUTURE_CV_INVERTED_WORLD_MODEL_ID => 36,
                FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID => 122,
                FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID
                | FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID
                | FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID => 120,
                _ => panic!("unexpected id: {id}"),
            };
            assert_eq!(
                actual_count, contract_count,
                "{id} frozen cpu9 tensor_count mismatch"
            );
        }
        if let Some(skipped) = entry.get("skipped_aliases").and_then(Value::as_u64) {
            assert_eq!(skipped, 0, "{id} unexpected skipped_aliases");
        }
        if id == FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID {
            assert!(!model.respond_eligible());
            assert!(model.require_respond().is_err());
        } else {
            assert!(model.respond_eligible());
        }

        // 篡改头部长度字节或删去任一参数键必须拒载。
        let mut corrupt_header = bytes.clone();
        corrupt_header[0] ^= 0xFF;
        assert!(AnyFutureCvWorldModel::decode_from_safetensors(id, cfg, &corrupt_header).is_err());

        let drop_key = orig_params.keys().next().unwrap().clone();
        let mut missing_params = orig_params.clone();
        missing_params.remove(&drop_key);
        let missing_bytes =
            encode_future_cv_world_safetensors(&missing_params, &orig_f32_bufs, &orig_i64_bufs)
                .unwrap();
        assert!(AnyFutureCvWorldModel::decode_from_safetensors(id, cfg, &missing_bytes).is_err());

        // safetensors 重编码往返逐张量与整数缓冲一致性校验。
        let rt_bytes = model.encode_safetensors().unwrap();
        let rt_model = AnyFutureCvWorldModel::decode_from_safetensors(id, cfg, &rt_bytes).unwrap();
        let rt_params = rt_model.named_parameters();
        assert_eq!(
            orig_params.keys().collect::<Vec<_>>(),
            rt_params.keys().collect::<Vec<_>>()
        );
        for (k, v) in &orig_params {
            assert_eq!(max_abs_diff(v, &rt_params[k]), 0.0, "{id}/{k} param diff");
        }
        let rt_f32_bufs = rt_model.f32_buffers().unwrap();
        assert_eq!(
            orig_f32_bufs.keys().collect::<Vec<_>>(),
            rt_f32_bufs.keys().collect::<Vec<_>>()
        );
        for (k, v) in &orig_f32_bufs {
            assert_eq!(max_abs_diff(v, &rt_f32_bufs[k]), 0.0, "{id}/{k} buf diff");
        }
        assert_eq!(orig_i64_bufs, rt_model.i64_buffers());

        // 前向输出有限且与重编码/版本化推理包重载结果逐位一致。
        let contract_inputs = &r26["items"][id]["contract"]["inputs"];
        let out_orig = forward_contract(&model, contract_inputs);
        assert_all_finite(&out_orig.y_main, &format!("{id}/converted.y_main"));
        if let Some(ref q) = out_orig.y_quality {
            assert_all_finite(q, &format!("{id}/converted.y_quality"));
        }
        let out_rt = forward_contract(&rt_model, contract_inputs);
        assert_outputs_bit_equal(&out_orig, &out_rt, &format!("{id}/safetensors_rt"));

        let tmp = tempfile::tempdir().unwrap();
        let pkg_dir = tmp.path().join("pkg");
        model.save_package(&pkg_dir, &ctx).unwrap();
        let loaded = AnyFutureCvWorldModel::load_package(&pkg_dir, &ctx).unwrap();
        assert_eq!(loaded.weights_sha256().unwrap(), expected_hash);
        let out_pkg = forward_contract(&loaded, contract_inputs);
        assert_outputs_bit_equal(&out_orig, &out_pkg, &format!("{id}/package_rt"));

        // 篡改推理包中的权重文件后加载必须被 SHA-256 拒绝。
        let mut tampered_bytes = bytes.clone();
        let tail = tampered_bytes.len() - 1;
        tampered_bytes[tail] ^= 0xFF;
        std::fs::write(pkg_dir.join("weights.safetensors"), &tampered_bytes).unwrap();
        assert!(AnyFutureCvWorldModel::load_package(&pkg_dir, &ctx).is_err());

        checked_ids.push(id.to_owned());
    }

    let mut expected_ids: Vec<&str> = ALL_FUTURE_CV_WORLD_IDS.to_vec();
    checked_ids.sort();
    expected_ids.sort();
    assert_eq!(checked_ids, expected_ids);
}

#[test]
fn rejects_tampered_and_non_finite_wavelet_buffers_as_incompatible_checkpoint() {
    let r26 = load_r26();
    let spec = FutureCvInitSpec::default();
    let id = FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID;
    let cfg_json = &r26["items"][id]["train_401"]["inputs"]["config"];
    let cfg = FutureCVPaperAlignedConfig::from_json_checked(cfg_json, id).unwrap();
    let model = FutureCVPaperAlignedWorldModel::init(cfg.clone(), &spec, 401).unwrap();
    let params = model.named_parameters();
    let orig_bufs = model.f32_buffers().unwrap();
    let filter_len = orig_bufs["hist_dwt.lo_d"].dims()[0];

    // 1. 全零小波缓冲区必须被 safetensors 解码与直接加载以 IncompatibleCheckpoint 拒载
    for key in [
        "hist_dwt.lo_d",
        "hist_dwt.hi_d",
        "hist_idwt.lo_r",
        "hist_idwt.hi_r",
    ] {
        let mut zero_bufs = orig_bufs.clone();
        zero_bufs.insert(
            key.to_owned(),
            Tensor::zeros(filter_len, DType::F32, &Device::Cpu).unwrap(),
        );
        let direct_err = FutureCVPaperAlignedWorldModel::from_named_and_buffers(
            cfg.clone(),
            &params,
            Some(&zero_bufs),
        )
        .unwrap_err();
        assert_eq!(
            direct_err.kind,
            FutureCvWorldErrorKind::IncompatibleCheckpoint,
            "zero {key}"
        );
        let bytes =
            encode_future_cv_world_safetensors(&params, &zero_bufs, &BTreeMap::new()).unwrap();
        let st_err = AnyFutureCvWorldModel::decode_from_safetensors(id, cfg_json, &bytes)
            .expect_err("zero wavelet safetensors must fail");
        assert_eq!(
            st_err.kind,
            FutureCvWorldErrorKind::IncompatibleCheckpoint,
            "zero safetensors {key}"
        );
    }

    // 2. 用等长但不同小波基（sym4 vs db4）替换滤波器系数必须被拒载
    let alt_wavelet = if cfg.history_wavelet == "sym4" {
        "db4"
    } else {
        "sym4"
    };
    let alt_dwt = PaDwt1d::from_wavelet(alt_wavelet, id).unwrap();
    let alt_idwt = PaIdwt1d::from_wavelet(alt_wavelet, id).unwrap();
    let mut swapped_bufs = orig_bufs.clone();
    swapped_bufs.insert("hist_dwt.lo_d".to_owned(), alt_dwt.lo_d);
    swapped_bufs.insert("hist_dwt.hi_d".to_owned(), alt_dwt.hi_d);
    swapped_bufs.insert("hist_idwt.lo_r".to_owned(), alt_idwt.lo_r);
    swapped_bufs.insert("hist_idwt.hi_r".to_owned(), alt_idwt.hi_r);
    let swap_bytes =
        encode_future_cv_world_safetensors(&params, &swapped_bufs, &BTreeMap::new()).unwrap();
    let swap_err = AnyFutureCvWorldModel::decode_from_safetensors(id, cfg_json, &swap_bytes)
        .expect_err("wrong wavelet coefficients must fail");
    assert_eq!(
        swap_err.kind,
        FutureCvWorldErrorKind::IncompatibleCheckpoint
    );

    // 3. 含 NaN / Inf 的小波缓冲区必须返回 IncompatibleCheckpoint（严禁误报 InvalidInput）
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for key in ["hist_dwt.lo_d", "hist_idwt.lo_r"] {
            let mut non_finite_bufs = orig_bufs.clone();
            non_finite_bufs.insert(
                key.to_owned(),
                Tensor::from_vec(vec![bad_val; filter_len], filter_len, &Device::Cpu).unwrap(),
            );
            let err = FutureCVPaperAlignedWorldModel::from_named_and_buffers(
                cfg.clone(),
                &params,
                Some(&non_finite_bufs),
            )
            .unwrap_err();
            assert_eq!(
                err.kind,
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                "non-finite {key} val={bad_val}"
            );
        }
    }
}

#[test]
fn package_require_respond_enforces_direct_fusion_and_inverted_gates() {
    let r26 = load_r26();
    let spec = FutureCvInitSpec::default();

    for id in [
        FUTURE_CV_DIRECT_FUSION_WORLD_MODEL_ID,
        FUTURE_CV_INVERTED_WORLD_MODEL_ID,
    ] {
        let mut cfg = r26["items"][id]["contract"]["inputs"]["config"].clone();
        cfg["main_output_mode"] = json!("hybrid");
        cfg["main_residual_scale"] = json!(0.0);
        cfg["hybrid_direct_residual_blend"] = json!(0.0);
        let non_resp = init_model(id, &cfg, &spec, 401);
        assert!(
            !non_resp.respond_eligible(),
            "{id} zero-scale hybrid must not be respond_eligible"
        );
        let err = non_resp
            .require_respond()
            .err()
            .expect("zero-scale hybrid must reject require_respond");
        assert_eq!(err.kind, FutureCvErrorKind::UnsupportedCapability);
    }
}
