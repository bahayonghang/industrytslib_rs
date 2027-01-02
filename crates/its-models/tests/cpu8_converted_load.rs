#![cfg(feature = "graph-lf-world")]
//! 无 Python `PATH` 纯 Rust 加载 8 份离线转换的 `4.0.1-cpu-8`（#25）`.safetensors` 权重与版本化推理包安全核验。

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use its_core::RunContext;
use its_models::future_cv::FutureCvInputs;
use its_models::graph_lf_world::dag::{Dag, DagConfig};
use its_models::graph_lf_world::fcv_timemixer::{
    FutureCvAdapterTimeMixer, FutureCvAdapterTimeMixerConfig,
};
use its_models::graph_lf_world::gcgnet::{GcgNet, GcgNetConfig};
use its_models::graph_lf_world::gtfts::{Gtfts, GtftsConfig};
use its_models::graph_lf_world::lfcond_mamba::{LFCondMambaMoEWorld, LFCondMambaMoEWorldConfig};
use its_models::graph_lf_world::lfcond_patchtst::{LFCondPatchTSTWorld, LFCondPatchTSTWorldConfig};
use its_models::graph_lf_world::lfcond_shared::{decode_glw_safetensors, encode_glw_safetensors};
use its_models::graph_lf_world::lfcond_timemixer::{
    LfCondTimeMixerWorld, LfCondTimeMixerWorldConfig,
};
use its_models::graph_lf_world::package::{
    AnyGraphLfWorldModel, decode_from_safetensors, decode_graph_lf_world_safetensors,
    encode_graph_lf_world_safetensors,
};
use its_models::graph_lf_world::timemixer::{TimeMixer, TimeMixerConfig};
use its_models::graph_lf_world::{
    DAG_ID, FUTURE_CV_ADAPTER_TIMEMIXER_ID, GCGNET_ID, GTFTS_ID, InitSpec,
    LFCOND_MAMBA_MOE_WORLD_ID, LFCOND_PATCHTST_WORLD_ID, LFCOND_TIMEMIXER_WORLD_ID, TIMEMIXER_ID,
};
use its_models::{Expected, PackageKind, check_package};
use safetensors::{Dtype, SafeTensors, View};
use serde_json::{Value, json};

const ALL_CPU8_IDS: [&str; 8] = [
    TIMEMIXER_ID,
    GCGNET_ID,
    GTFTS_ID,
    DAG_ID,
    LFCOND_MAMBA_MOE_WORLD_ID,
    LFCOND_PATCHTST_WORLD_ID,
    LFCOND_TIMEMIXER_WORLD_ID,
    FUTURE_CV_ADAPTER_TIMEMIXER_ID,
];

fn load_r25() -> Value {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    serde_json::from_slice(&std::fs::read(root.join("evidence/references/25.json")).unwrap())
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

fn init_model(id: &str, cfg: &Value, spec: &InitSpec, seed: u64) -> AnyGraphLfWorldModel {
    match id {
        TIMEMIXER_ID => {
            let c: TimeMixerConfig = serde_json::from_value(cfg.clone()).unwrap();
            AnyGraphLfWorldModel::TimeMixer(TimeMixer::init(c, spec, seed).unwrap())
        }
        GCGNET_ID => {
            let c: GcgNetConfig = serde_json::from_value(cfg.clone()).unwrap();
            AnyGraphLfWorldModel::GcgNet(GcgNet::init(c, spec, seed).unwrap())
        }
        GTFTS_ID => {
            let c: GtftsConfig = serde_json::from_value(cfg.clone()).unwrap();
            AnyGraphLfWorldModel::Gtfts(Gtfts::init(c, spec, seed).unwrap())
        }
        DAG_ID => {
            let c: DagConfig = serde_json::from_value(cfg.clone()).unwrap();
            AnyGraphLfWorldModel::Dag(Dag::init(c, spec, seed).unwrap())
        }
        LFCOND_MAMBA_MOE_WORLD_ID => {
            let c = LFCondMambaMoEWorldConfig::from_json_checked(cfg).unwrap();
            AnyGraphLfWorldModel::LFCondMambaMoEWorld(
                LFCondMambaMoEWorld::init(c, spec, seed).unwrap(),
            )
        }
        LFCOND_PATCHTST_WORLD_ID => {
            let c: LFCondPatchTSTWorldConfig = serde_json::from_value(cfg.clone()).unwrap();
            AnyGraphLfWorldModel::LFCondPatchTSTWorld(
                LFCondPatchTSTWorld::init(c, spec, seed).unwrap(),
            )
        }
        LFCOND_TIMEMIXER_WORLD_ID => {
            let c: LfCondTimeMixerWorldConfig = serde_json::from_value(cfg.clone()).unwrap();
            AnyGraphLfWorldModel::LfCondTimeMixerWorld(
                LfCondTimeMixerWorld::init(c, spec, seed).unwrap(),
            )
        }
        FUTURE_CV_ADAPTER_TIMEMIXER_ID => {
            let c: FutureCvAdapterTimeMixerConfig = serde_json::from_value(cfg.clone()).unwrap();
            AnyGraphLfWorldModel::FutureCvAdapterTimeMixer(
                FutureCvAdapterTimeMixer::init(c, spec, seed).unwrap(),
            )
        }
        other => panic!("unexpected id: {other}"),
    }
}

fn forward_outputs(model: &AnyGraphLfWorldModel, contract_inputs: &Value) -> Vec<Tensor> {
    match model {
        AnyGraphLfWorldModel::TimeMixer(m) => {
            let x = parse_f32(&contract_inputs["x"]);
            let x_mark = parse_f32(&contract_inputs["x_mark_timef"]);
            let y = m.forward(&x, Some(&x_mark), None, None, None).unwrap();
            vec![y]
        }
        AnyGraphLfWorldModel::GcgNet(m) => {
            let x = parse_f32(&contract_inputs["x"]);
            let exog = parse_f32(&contract_inputs["exog_future"]);
            let (pred, aux) = m.forward(&x, Some(&exog)).unwrap();
            vec![pred, aux]
        }
        AnyGraphLfWorldModel::Gtfts(m) => {
            let x = parse_f32(&contract_inputs["x"]);
            let (pred, aux) = m.forward(&x, None, None, None, None, false).unwrap();
            assert!(aux.is_none());
            vec![pred]
        }
        AnyGraphLfWorldModel::Dag(m) => {
            let x = parse_f32(&contract_inputs["x"]);
            let exog = parse_f32(&contract_inputs["exog_future"]);
            let (pred, aux) = m.forward(&x, None, Some(&exog), None, false).unwrap();
            vec![pred, aux]
        }
        AnyGraphLfWorldModel::LFCondMambaMoEWorld(m) => {
            let x = parse_f32(&contract_inputs["x"]);
            let x_lf = parse_f32(&contract_inputs["x_lf_vec"]);
            let rp = parse_f32(&contract_inputs["routing_probs"]);
            let out = m.forward_eval(&x, &x_lf, Some(&rp)).unwrap();
            let mut ys = vec![out.main_part, out.main_pred, out.quality_pred];
            if let Some(d) = out.aux.ood_distance {
                ys.push(d);
            }
            if let Some(mu) = out.aux.nll_mu {
                ys.push(mu);
            }
            if let Some(ls) = out.aux.nll_log_sigma_sq {
                ys.push(ls);
            }
            ys
        }
        AnyGraphLfWorldModel::LFCondPatchTSTWorld(m) => {
            let x = parse_f32(&contract_inputs["x"]);
            let x_lf = parse_f32(&contract_inputs["x_lf"]);
            let (mp, main_pred, q_pred) = m.forward_eval(&x, &x_lf).unwrap();
            vec![mp, main_pred, q_pred]
        }
        AnyGraphLfWorldModel::LfCondTimeMixerWorld(m) => {
            let x = parse_f32(&contract_inputs["x"]);
            let x_lf = parse_f32(&contract_inputs["x_lf"]);
            let x_mark_enc = parse_f32(&contract_inputs["x_mark_enc"]);
            let x_mark_dec = parse_f32(&contract_inputs["x_mark_dec"]);
            let (mp, main_pred, q_pred) = m
                .forward(&x, &x_lf, Some(&x_mark_enc), None, Some(&x_mark_dec))
                .unwrap();
            vec![mp, main_pred, q_pred]
        }
        AnyGraphLfWorldModel::FutureCvAdapterTimeMixer(m) => {
            let x_hist = parse_f32(&contract_inputs["x_hist"]);
            let q_ctx = parse_f32(&contract_inputs["quality_ctx"]);
            let f_cv = parse_f32(&contract_inputs["future_cv"]);
            let inputs = FutureCvInputs::new(&x_hist, &q_ctx, &f_cv, None, None);
            let out = m.forward(&inputs).unwrap();
            let mut ys = vec![out.y_main().clone()];
            if let Some(q) = out.y_quality() {
                ys.push(q.clone());
            }
            ys
        }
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
fn roundtrips_all_eight_models_inference_packages_and_weights_sha256() {
    let r25 = load_r25();
    let spec = InitSpec::default();
    let ctx = RunContext::new(64 << 20, None);

    for id in ALL_CPU8_IDS {
        let cfg = &r25["items"][id]["train_401"]["inputs"]["config"];
        let contract_inputs = &r25["items"][id]["contract"]["inputs"];
        let model = init_model(id, cfg, &spec, 1);
        let orig_sha = model.as_model().weights_sha256().unwrap();
        let orig_params = model.as_model().named_parameters();
        let orig_f32_bufs = model.as_model().f32_buffers().unwrap();
        let orig_i64_bufs = model.as_model().i64_buffers();

        let ys_orig = forward_outputs(&model, contract_inputs);
        for (i, y) in ys_orig.iter().enumerate() {
            assert_all_finite(y, &format!("{id}/orig[{i}]"));
        }

        // safetensors 编解码往返校验。
        let bytes = model.encode_safetensors().unwrap();
        let rt_model = decode_from_safetensors(id, cfg, &bytes).unwrap();
        assert_eq!(rt_model.as_model().weights_sha256().unwrap(), orig_sha);
        let rt_params = rt_model.as_model().named_parameters();
        assert_eq!(
            orig_params.keys().collect::<Vec<_>>(),
            rt_params.keys().collect::<Vec<_>>()
        );
        for (k, v) in &orig_params {
            assert_eq!(max_abs_diff(v, &rt_params[k]), 0.0, "{id}/{k} param diff");
        }
        let rt_f32_bufs = rt_model.as_model().f32_buffers().unwrap();
        assert_eq!(
            orig_f32_bufs.keys().collect::<Vec<_>>(),
            rt_f32_bufs.keys().collect::<Vec<_>>()
        );
        for (k, v) in &orig_f32_bufs {
            assert_eq!(max_abs_diff(v, &rt_f32_bufs[k]), 0.0, "{id}/{k} buf diff");
        }
        assert_eq!(orig_i64_bufs, rt_model.as_model().i64_buffers());
        let ys_rt = forward_outputs(&rt_model, contract_inputs);
        assert_eq!(ys_orig.len(), ys_rt.len());
        for (a, b) in ys_orig.iter().zip(&ys_rt) {
            assert_eq!(max_abs_diff(a, b), 0.0, "{id} safetensors forward diff");
        }

        // 版本化推理包安全保存/加载往返与 check_package 核验。
        let tmp = tempfile::tempdir().unwrap();
        let pkg_dir = tmp.path().join("pkg-v1");
        model.save_inference(&pkg_dir, Some(&ctx)).unwrap();

        let cols: Vec<String> = (0..model.as_model().input_channels())
            .map(|i| format!("ch_{i}"))
            .collect();
        let partitions = vec!["weights".to_owned()];
        let expected = Expected {
            id,
            task: model.as_model().task(),
            implementation_version: "1",
            kind: PackageKind::Inference,
            columns: &cols,
            transforms: &[],
            partitions: &partitions,
        };
        check_package(&pkg_dir, &expected).unwrap();

        // 拒绝覆盖已存在的推理包目录。
        assert!(model.save_inference(&pkg_dir, Some(&ctx)).is_err());

        // 内存预算不足时拒绝写入且不留半成品目录，且保留 resource_exhausted 错误码。
        let tiny_ctx = RunContext::new(64, None);
        let oom_dir = tmp.path().join("pkg-oom");
        let oom_err = model.save_inference(&oom_dir, Some(&tiny_ctx)).unwrap_err();
        assert_eq!(oom_err.to_core_error().code, "resource_exhausted");
        assert!(!oom_dir.exists());

        let loaded = AnyGraphLfWorldModel::load_inference(
            &pkg_dir,
            id,
            model.as_model().task(),
            &model.as_model().config_json().unwrap(),
            model.as_model().input_channels(),
            &ctx,
        )
        .unwrap();
        assert_eq!(loaded.as_model().weights_sha256().unwrap(), orig_sha);
        assert_eq!(loaded.as_model().i64_buffers(), orig_i64_bufs);
        let ys_pkg = forward_outputs(&loaded, contract_inputs);
        assert_eq!(ys_orig.len(), ys_pkg.len());
        for (a, b) in ys_orig.iter().zip(&ys_pkg) {
            assert_eq!(max_abs_diff(a, b), 0.0, "{id} package forward diff");
        }
    }
}

#[test]
fn rejects_corrupt_missing_extra_wrong_dtype_and_alias_safetensors() {
    let r25 = load_r25();
    let empty_f32 = BTreeMap::new();
    let empty_i64 = BTreeMap::new();
    let empty_bytes =
        encode_graph_lf_world_safetensors(&empty_f32, &empty_f32, &empty_i64).unwrap();

    // 基础编解码边界：合法 I64 0D 标量（*.num_batches_tracked）与 [1]（ood_head.support_count）放行；
    // 形状交叉错配、非法形状/dtype/非有限浮点全部拒绝。
    let valid_scalar_i64 = serialize_raw_entry(
        "backbone.encoder.norm.1.num_batches_tracked",
        Dtype::I64,
        vec![],
        7i64.to_le_bytes().to_vec(),
    );
    let (_, decoded_scalar) = decode_graph_lf_world_safetensors(&valid_scalar_i64).unwrap();
    assert_eq!(
        decoded_scalar.get("backbone.encoder.norm.1.num_batches_tracked"),
        Some(&7)
    );
    let (_, decoded_scalar_glw) = decode_glw_safetensors(&valid_scalar_i64, "test").unwrap();
    assert_eq!(
        decoded_scalar_glw.get("backbone.encoder.norm.1.num_batches_tracked"),
        Some(&7)
    );

    let valid_vec1_i64 = serialize_raw_entry(
        "ood_head.support_count",
        Dtype::I64,
        vec![1],
        12i64.to_le_bytes().to_vec(),
    );
    let (_, decoded_vec1) = decode_graph_lf_world_safetensors(&valid_vec1_i64).unwrap();
    assert_eq!(decoded_vec1.get("ood_head.support_count"), Some(&12));
    let (_, decoded_vec1_glw) = decode_glw_safetensors(&valid_vec1_i64, "test").unwrap();
    assert_eq!(decoded_vec1_glw.get("ood_head.support_count"), Some(&12));

    // ood_head.support_count 为 0D [] 或 num_batches_tracked 为 [1] 必须严格拒绝。
    let bad_ood_0d = serialize_raw_entry(
        "ood_head.support_count",
        Dtype::I64,
        vec![],
        12i64.to_le_bytes().to_vec(),
    );
    assert!(decode_graph_lf_world_safetensors(&bad_ood_0d).is_err());
    assert!(decode_glw_safetensors(&bad_ood_0d, "test").is_err());

    let bad_nbt_vec1 = serialize_raw_entry(
        "backbone.encoder.norm.1.num_batches_tracked",
        Dtype::I64,
        vec![1],
        7i64.to_le_bytes().to_vec(),
    );
    assert!(decode_graph_lf_world_safetensors(&bad_nbt_vec1).is_err());
    assert!(decode_glw_safetensors(&bad_nbt_vec1, "test").is_err());

    // encode_glw_safetensors 与 package 编码端对 ood_head.support_count 均产出 [1]、对 num_batches_tracked 产出 []。
    let mut mixed_i64 = BTreeMap::new();
    mixed_i64.insert("ood_head.support_count".to_owned(), 5);
    mixed_i64.insert("backbone.encoder.norm.1.num_batches_tracked".to_owned(), 3);
    let glw_encoded = encode_glw_safetensors(&empty_f32, &empty_f32, &mixed_i64, "test").unwrap();
    let st_raw = SafeTensors::deserialize(&glw_encoded).unwrap();
    assert_eq!(
        st_raw.tensor("ood_head.support_count").unwrap().shape(),
        &[1]
    );
    assert_eq!(
        st_raw
            .tensor("backbone.encoder.norm.1.num_batches_tracked")
            .unwrap()
            .shape(),
        &[] as &[usize]
    );

    let bad_i64_vec2 = serialize_raw_entry(
        "bad_vec2",
        Dtype::I64,
        vec![2],
        [1i64.to_le_bytes(), 2i64.to_le_bytes()].concat(),
    );
    assert!(decode_graph_lf_world_safetensors(&bad_i64_vec2).is_err());

    let bad_i64_rank2 = serialize_raw_entry(
        "bad_rank2",
        Dtype::I64,
        vec![1, 1],
        1i64.to_le_bytes().to_vec(),
    );
    assert!(decode_graph_lf_world_safetensors(&bad_i64_rank2).is_err());

    let bad_dtype_f64 = serialize_raw_entry(
        "bad_f64",
        Dtype::F64,
        vec![1],
        1.0f64.to_le_bytes().to_vec(),
    );
    assert!(decode_graph_lf_world_safetensors(&bad_dtype_f64).is_err());

    let bad_dtype_i32 =
        serialize_raw_entry("bad_i32", Dtype::I32, vec![1], 1i32.to_le_bytes().to_vec());
    assert!(decode_graph_lf_world_safetensors(&bad_dtype_i32).is_err());

    let nan_f32 = serialize_raw_entry(
        "nan_w",
        Dtype::F32,
        vec![1],
        f32::NAN.to_le_bytes().to_vec(),
    );
    assert!(decode_graph_lf_world_safetensors(&nan_f32).is_err());

    let inf_f32 = serialize_raw_entry(
        "inf_w",
        Dtype::F32,
        vec![1],
        f32::INFINITY.to_le_bytes().to_vec(),
    );
    assert!(decode_graph_lf_world_safetensors(&inf_f32).is_err());

    // 未知 ID / 损坏字节 / 空张量集全部拒绝。
    assert!(
        AnyGraphLfWorldModel::decode_from_safetensors("unknown:id", &json!({}), &empty_bytes)
            .is_err()
    );
    for id in ALL_CPU8_IDS {
        let cfg = &r25["items"][id]["train_401"]["inputs"]["config"];
        assert!(AnyGraphLfWorldModel::decode_from_safetensors(id, cfg, b"bad").is_err());
        assert!(AnyGraphLfWorldModel::decode_from_safetensors(id, cfg, &empty_bytes).is_err());
    }

    let spec = InitSpec::default();
    for id in ALL_CPU8_IDS {
        let cfg = &r25["items"][id]["train_401"]["inputs"]["config"];
        let model = init_model(id, cfg, &spec, 1);
        let params = model.as_model().named_parameters();
        let f32_bufs = model.as_model().f32_buffers().unwrap();
        let i64_bufs = model.as_model().i64_buffers();

        // 缺任意一个参数键即拒绝。
        let first_param = params.keys().next().unwrap().clone();
        let mut missing_param = params.clone();
        missing_param.remove(&first_param);
        let mp_bytes =
            encode_graph_lf_world_safetensors(&missing_param, &f32_bufs, &i64_bufs).unwrap();
        assert!(
            AnyGraphLfWorldModel::decode_from_safetensors(id, cfg, &mp_bytes).is_err(),
            "{id} must reject missing param {first_param}"
        );

        // 多余参数/缓冲键一律拒绝。
        let mut extra_f32 = f32_bufs.clone();
        extra_f32.insert(
            "unexpected.extra.buffer".into(),
            Tensor::zeros((1,), DType::F32, &Device::Cpu).unwrap(),
        );
        let ef_bytes = encode_graph_lf_world_safetensors(&params, &extra_f32, &i64_bufs).unwrap();
        assert!(
            AnyGraphLfWorldModel::decode_from_safetensors(id, cfg, &ef_bytes).is_err(),
            "{id} must reject extra f32 buffer"
        );

        if f32_bufs.is_empty() {
            // 无浮点缓冲模型（GTFTS）拒绝任何多余缓冲。
            let mut dwt_extra = BTreeMap::new();
            dwt_extra.insert(
                "dwt.h0".into(),
                Tensor::zeros((1,), DType::F32, &Device::Cpu).unwrap(),
            );
            let bad = encode_graph_lf_world_safetensors(&params, &dwt_extra, &i64_bufs).unwrap();
            assert!(AnyGraphLfWorldModel::decode_from_safetensors(id, cfg, &bad).is_err());
        } else {
            // 含浮点缓冲模型：缺全部缓冲或逐一缺任一缓冲均拒绝。
            let no_buf = encode_graph_lf_world_safetensors(&params, &empty_f32, &i64_bufs).unwrap();
            assert!(
                AnyGraphLfWorldModel::decode_from_safetensors(id, cfg, &no_buf).is_err(),
                "{id} must reject empty f32 buffers"
            );
            for buf_key in f32_bufs.keys() {
                let mut missing_one = f32_bufs.clone();
                missing_one.remove(buf_key);
                let one_bytes =
                    encode_graph_lf_world_safetensors(&params, &missing_one, &i64_bufs).unwrap();
                assert!(
                    AnyGraphLfWorldModel::decode_from_safetensors(id, cfg, &one_bytes).is_err(),
                    "{id} must reject missing f32 buffer {buf_key}"
                );
            }
        }

        if i64_bufs.is_empty() {
            let mut extra_i64 = BTreeMap::new();
            extra_i64.insert("ood_head.support_count".into(), 0);
            let ei_bytes =
                encode_graph_lf_world_safetensors(&params, &f32_bufs, &extra_i64).unwrap();
            assert!(
                AnyGraphLfWorldModel::decode_from_safetensors(id, cfg, &ei_bytes).is_err(),
                "{id} must reject unexpected i64 buffer"
            );
        } else {
            let no_i64 = encode_graph_lf_world_safetensors(&params, &f32_bufs, &empty_i64).unwrap();
            assert!(
                AnyGraphLfWorldModel::decode_from_safetensors(id, cfg, &no_i64).is_err(),
                "{id} must reject missing i64 buffer"
            );
            let mut extra_i64 = i64_bufs.clone();
            extra_i64.insert("unexpected.i64.buf".into(), 1);
            let ei_bytes =
                encode_graph_lf_world_safetensors(&params, &f32_bufs, &extra_i64).unwrap();
            assert!(
                AnyGraphLfWorldModel::decode_from_safetensors(id, cfg, &ei_bytes).is_err(),
                "{id} must reject extra i64 buffer"
            );
        }

        // DAG 固定位置编码缓冲篡改拒绝。
        if id == DAG_ID {
            let mut bad_pe = f32_bufs.clone();
            let pe_key = "temporal_encoder.exog_patch_embedding.position_embedding.pe";
            bad_pe.insert(
                pe_key.into(),
                Tensor::zeros(f32_bufs[pe_key].dims(), DType::F32, &Device::Cpu).unwrap(),
            );
            let tampered = encode_graph_lf_world_safetensors(&params, &bad_pe, &i64_bufs).unwrap();
            assert!(AnyGraphLfWorldModel::decode_from_safetensors(id, cfg, &tampered).is_err());
        }

        // LFCondPatchTSTWorld 固定位置编码缓冲篡改拒绝（package 与模型独立解码均拦截）。
        if id == LFCOND_PATCHTST_WORLD_ID {
            let mut bad_pe = f32_bufs.clone();
            let pe_key = "backbone.patch_embedding.position_embedding.pe";
            bad_pe.insert(
                pe_key.into(),
                Tensor::zeros(f32_bufs[pe_key].dims(), DType::F32, &Device::Cpu).unwrap(),
            );
            let tampered = encode_graph_lf_world_safetensors(&params, &bad_pe, &i64_bufs).unwrap();
            assert!(AnyGraphLfWorldModel::decode_from_safetensors(id, cfg, &tampered).is_err());
            let ptst_cfg: LFCondPatchTSTWorldConfig = serde_json::from_value(cfg.clone()).unwrap();
            assert!(LFCondPatchTSTWorld::decode_from_safetensors(ptst_cfg, &tampered).is_err());
        }

        // LFCondMambaMoEWorld：独立编码 ood_head.support_count 为 I64[1]，孤立共享别名键、负 support_count 以及关闭 OOD 后的残余键均拒绝。
        if id == LFCOND_MAMBA_MOE_WORLD_ID {
            if let AnyGraphLfWorldModel::LFCondMambaMoEWorld(ref m) = model {
                let direct_blob = m.encode_safetensors().unwrap();
                let raw_st = SafeTensors::deserialize(&direct_blob).unwrap();
                assert_eq!(
                    raw_st.tensor("ood_head.support_count").unwrap().shape(),
                    &[1]
                );
            }
            let mut orphan_params = params.clone();
            orphan_params.remove("projection.weight");
            orphan_params.insert(
                "output_proj.projection.weight".into(),
                params["projection.weight"].clone(),
            );
            let orphan_bytes =
                encode_graph_lf_world_safetensors(&orphan_params, &f32_bufs, &i64_bufs).unwrap();
            assert!(AnyGraphLfWorldModel::decode_from_safetensors(id, cfg, &orphan_bytes).is_err());

            let mut neg_i64 = i64_bufs.clone();
            neg_i64.insert("ood_head.support_count".into(), -1);
            let neg_bytes =
                encode_graph_lf_world_safetensors(&params, &f32_bufs, &neg_i64).unwrap();
            assert!(AnyGraphLfWorldModel::decode_from_safetensors(id, cfg, &neg_bytes).is_err());

            let mut no_ood_cfg = cfg.clone();
            no_ood_cfg["enable_ood_head"] = json!(false);
            let no_ood_model = init_model(id, &no_ood_cfg, &spec, 1);
            let mut bad_ibuf = BTreeMap::new();
            bad_ibuf.insert("ood_head.support_count".into(), 0);
            let bad_no_ood = encode_graph_lf_world_safetensors(
                &no_ood_model.as_model().named_parameters(),
                &no_ood_model.as_model().f32_buffers().unwrap(),
                &bad_ibuf,
            )
            .unwrap();
            assert!(
                AnyGraphLfWorldModel::decode_from_safetensors(id, &no_ood_cfg, &bad_no_ood)
                    .is_err()
            );
        }
    }

    // GTFTS 大小写别名配置（C_in/enc_in、C_out/c_out）冲突拒绝与纯大写别名正常解码。
    let gtfts_cfg = &r25["items"][GTFTS_ID]["train_401"]["inputs"]["config"];
    let gtfts_model = init_model(GTFTS_ID, gtfts_cfg, &spec, 1);
    let gtfts_bytes = gtfts_model.encode_safetensors().unwrap();
    let mut upper_only_cfg = gtfts_cfg.clone();
    upper_only_cfg.as_object_mut().unwrap().remove("enc_in");
    upper_only_cfg.as_object_mut().unwrap().remove("c_out");
    assert!(
        AnyGraphLfWorldModel::decode_from_safetensors(GTFTS_ID, &upper_only_cfg, &gtfts_bytes)
            .is_ok()
    );

    let mut conflict_cfg = gtfts_cfg.clone();
    conflict_cfg["C_out"] = json!(9);
    assert!(
        AnyGraphLfWorldModel::decode_from_safetensors(GTFTS_ID, &conflict_cfg, &gtfts_bytes)
            .is_err()
    );
}

#[test]
fn rejects_tampered_manifest_structure_weights_and_symlink_targets() {
    let r25 = load_r25();
    let spec = InitSpec::default();
    let ctx = RunContext::new(64 << 20, None);
    let id = LFCOND_MAMBA_MOE_WORLD_ID;
    let cfg = &r25["items"][id]["train_401"]["inputs"]["config"];
    let model = init_model(id, cfg, &spec, 1);
    let model_cfg_json = model.as_model().config_json().unwrap();
    let task = model.as_model().task();
    let channels = model.as_model().input_channels();

    // 1. 篡改 manifest.json 字段 / 附加未声明文件 -> 拒绝加载。
    {
        let tmp = tempfile::tempdir().unwrap();
        let pkg = tmp.path().join("pkg-manifest");
        model.save_inference(&pkg, Some(&ctx)).unwrap();

        let extra_file = pkg.join("rogue.txt");
        std::fs::write(&extra_file, b"rogue").unwrap();
        assert!(
            AnyGraphLfWorldModel::load_inference(&pkg, id, task, &model_cfg_json, channels, &ctx)
                .is_err()
        );
        std::fs::remove_file(&extra_file).unwrap();

        let manifest_path = pkg.join("manifest.json");
        let mut manifest: Value =
            serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
        manifest["id"] = json!(TIMEMIXER_ID);
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(
            AnyGraphLfWorldModel::load_inference(&pkg, id, task, &model_cfg_json, channels, &ctx)
                .is_err()
        );
    }

    // 2. 篡改 structure.json 或期望配置不匹配 -> 拒绝加载。
    {
        let tmp = tempfile::tempdir().unwrap();
        let pkg = tmp.path().join("pkg-structure");
        model.save_inference(&pkg, Some(&ctx)).unwrap();

        let mut wrong_expected_cfg = model_cfg_json.clone();
        wrong_expected_cfg["n_points"] = json!(99);
        assert!(
            AnyGraphLfWorldModel::load_inference(
                &pkg,
                id,
                task,
                &wrong_expected_cfg,
                channels,
                &ctx
            )
            .is_err()
        );

        let struct_path = pkg.join("structure.json");
        let mut raw = std::fs::read(&struct_path).unwrap();
        raw[0] ^= 0x01;
        std::fs::write(&struct_path, raw).unwrap();
        assert!(
            AnyGraphLfWorldModel::load_inference(&pkg, id, task, &model_cfg_json, channels, &ctx)
                .is_err()
        );
    }

    // 3. 篡改 weights.safetensors -> SHA-256 校验拒绝加载。
    {
        let tmp = tempfile::tempdir().unwrap();
        let pkg = tmp.path().join("pkg-weights");
        model.save_inference(&pkg, Some(&ctx)).unwrap();

        let weights_path = pkg.join("weights.safetensors");
        let mut raw = std::fs::read(&weights_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        std::fs::write(&weights_path, raw).unwrap();
        assert!(
            AnyGraphLfWorldModel::load_inference(&pkg, id, task, &model_cfg_json, channels, &ctx)
                .is_err()
        );
    }

    // 4. 符号链接 / 目录联接目标（保存目标、父目录、加载目标）一律拒绝。
    {
        let tmp = tempfile::tempdir().unwrap();
        let real_pkg = tmp.path().join("real-pkg");
        model.save_inference(&real_pkg, Some(&ctx)).unwrap();

        let link_pkg = tmp.path().join("link-pkg");
        create_dir_link(&link_pkg, &real_pkg);

        // 拒绝加载链接/联接包目录。
        assert!(
            AnyGraphLfWorldModel::load_inference(
                &link_pkg,
                id,
                task,
                &model_cfg_json,
                channels,
                &ctx
            )
            .is_err()
        );

        // 拒绝保存到已存在的链接/联接路径。
        assert!(model.save_inference(&link_pkg, Some(&ctx)).is_err());

        // 拒绝保存到链接/联接父目录下。
        let real_parent = tmp.path().join("real-parent");
        std::fs::create_dir(&real_parent).unwrap();
        let link_parent = tmp.path().join("link-parent");
        create_dir_link(&link_parent, &real_parent);
        assert!(
            model
                .save_inference(&link_parent.join("nested-pkg"), Some(&ctx))
                .is_err()
        );
    }
}

#[test]
fn loads_all_eight_converted_cpu8_safetensors_without_python() {
    let Ok(raw_dir) = std::env::var("ITS_CPU8_CONVERTED_DIR") else {
        return;
    };
    let dir = PathBuf::from(raw_dir);
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(dir.join("cpu8-conversion.json")).unwrap()).unwrap();
    assert_eq!(manifest["schema_version"].as_u64().unwrap(), 1);
    assert_eq!(manifest["rule_version"].as_str().unwrap(), "4.0.1-cpu-8");
    let files = manifest["files"].as_array().unwrap();
    assert_eq!(files.len(), 8);

    let r25 = load_r25();
    let ctx = RunContext::new(64 << 20, None);

    let mut checked_ids = Vec::new();
    for entry in files {
        assert_eq!(entry["ticket"].as_u64().unwrap(), 25);
        let id = entry["id"].as_str().unwrap();
        let branch = entry["branch"].as_str().unwrap();
        assert_eq!(branch, "train_401");
        let fname = entry["file"].as_str().unwrap();
        let bytes = std::fs::read(dir.join(fname)).unwrap();

        let case = &r25["items"][id][branch];
        let cfg = &case["inputs"]["config"];
        let expected_hash = case["outputs"]["initial_weights_sha256"].as_str().unwrap();

        let model = AnyGraphLfWorldModel::decode_from_safetensors(id, cfg, &bytes).unwrap();
        assert_eq!(
            model.as_model().weights_sha256().unwrap(),
            expected_hash,
            "{id} weights_sha256 mismatch"
        );
        match id {
            DAG_ID => {
                assert_eq!(entry["skipped_aliases"].as_u64().unwrap(), 0);
                assert_eq!(entry["tensor_count"].as_u64().unwrap(), 132);
            }
            FUTURE_CV_ADAPTER_TIMEMIXER_ID => {
                assert_eq!(entry["skipped_aliases"].as_u64().unwrap(), 0);
                assert_eq!(entry["tensor_count"].as_u64().unwrap(), 53);
            }
            GCGNET_ID => {
                assert_eq!(entry["skipped_aliases"].as_u64().unwrap(), 0);
                assert_eq!(entry["tensor_count"].as_u64().unwrap(), 50);
            }
            GTFTS_ID => {
                assert_eq!(entry["skipped_aliases"].as_u64().unwrap(), 0);
                assert_eq!(entry["tensor_count"].as_u64().unwrap(), 26);
            }
            LFCOND_MAMBA_MOE_WORLD_ID => {
                assert_eq!(entry["skipped_aliases"].as_u64().unwrap(), 66);
                assert_eq!(entry["tensor_count"].as_u64().unwrap(), 177);
                assert_eq!(
                    model.as_model().i64_buffers().get("ood_head.support_count"),
                    Some(&0)
                );
            }
            LFCOND_PATCHTST_WORLD_ID => {
                assert_eq!(entry["skipped_aliases"].as_u64().unwrap(), 0);
                assert_eq!(entry["tensor_count"].as_u64().unwrap(), 55);
                assert_eq!(
                    model
                        .as_model()
                        .i64_buffers()
                        .get("backbone.encoder.norm.1.num_batches_tracked"),
                    Some(&0)
                );
            }
            LFCOND_TIMEMIXER_WORLD_ID => {
                assert_eq!(entry["skipped_aliases"].as_u64().unwrap(), 0);
                assert_eq!(entry["tensor_count"].as_u64().unwrap(), 85);
            }
            TIMEMIXER_ID => {
                assert_eq!(entry["skipped_aliases"].as_u64().unwrap(), 0);
                assert_eq!(entry["tensor_count"].as_u64().unwrap(), 55);
            }
            _ => panic!("unexpected id: {id}"),
        }

        // 篡改转换后的 safetensors 字节或删去任一键均须拒载。
        let mut tampered_bytes = bytes.clone();
        let tail = tampered_bytes.len() - 1;
        tampered_bytes[tail] ^= 0xFF;
        // 仅翻转最后一个浮点位未必导致解析失败，翻转头部长度字节必然触发拒载。
        let mut corrupt_header = bytes.clone();
        corrupt_header[0] ^= 0xFF;
        assert!(AnyGraphLfWorldModel::decode_from_safetensors(id, cfg, &corrupt_header).is_err());

        let orig_params = model.as_model().named_parameters();
        let orig_f32_bufs = model.as_model().f32_buffers().unwrap();
        let orig_i64_bufs = model.as_model().i64_buffers();
        let drop_key = orig_params.keys().next().unwrap().clone();
        let mut missing_params = orig_params.clone();
        missing_params.remove(&drop_key);
        let missing_bytes =
            encode_graph_lf_world_safetensors(&missing_params, &orig_f32_bufs, &orig_i64_bufs)
                .unwrap();
        assert!(AnyGraphLfWorldModel::decode_from_safetensors(id, cfg, &missing_bytes).is_err());

        // safetensors 重编码往返逐张量与整数缓冲一致性校验。
        let rt_bytes = model.encode_safetensors().unwrap();
        let rt_model = AnyGraphLfWorldModel::decode_from_safetensors(id, cfg, &rt_bytes).unwrap();
        let rt_params = rt_model.as_model().named_parameters();
        assert_eq!(
            orig_params.keys().collect::<Vec<_>>(),
            rt_params.keys().collect::<Vec<_>>()
        );
        for (k, v) in &orig_params {
            assert_eq!(max_abs_diff(v, &rt_params[k]), 0.0, "{id}/{k} param diff");
        }
        let rt_f32_bufs = rt_model.as_model().f32_buffers().unwrap();
        assert_eq!(
            orig_f32_bufs.keys().collect::<Vec<_>>(),
            rt_f32_bufs.keys().collect::<Vec<_>>()
        );
        for (k, v) in &orig_f32_bufs {
            assert_eq!(max_abs_diff(v, &rt_f32_bufs[k]), 0.0, "{id}/{k} buf diff");
        }
        assert_eq!(orig_i64_bufs, rt_model.as_model().i64_buffers());

        // 前向输出有限且与重编码/版本化推理包重载结果逐位一致。
        let contract_inputs = &r25["items"][id]["contract"]["inputs"];
        let ys_orig = forward_outputs(&model, contract_inputs);
        for (i, y) in ys_orig.iter().enumerate() {
            assert_all_finite(y, &format!("{id}/converted[{i}]"));
        }
        let ys_rt = forward_outputs(&rt_model, contract_inputs);
        assert_eq!(ys_orig.len(), ys_rt.len());
        for (a, b) in ys_orig.iter().zip(&ys_rt) {
            assert_eq!(max_abs_diff(a, b), 0.0, "{id} safetensors roundtrip diff");
        }

        let tmp = tempfile::tempdir().unwrap();
        let pkg_dir = tmp.path().join("pkg");
        model.save_inference(&pkg_dir, Some(&ctx)).unwrap();
        let loaded = AnyGraphLfWorldModel::load_inference(
            &pkg_dir,
            id,
            model.as_model().task(),
            &model.as_model().config_json().unwrap(),
            model.as_model().input_channels(),
            &ctx,
        )
        .unwrap();
        assert_eq!(loaded.as_model().weights_sha256().unwrap(), expected_hash);
        let ys_pkg = forward_outputs(&loaded, contract_inputs);
        assert_eq!(ys_orig.len(), ys_pkg.len());
        for (a, b) in ys_orig.iter().zip(&ys_pkg) {
            assert_eq!(max_abs_diff(a, b), 0.0, "{id} inference package diff");
        }

        // 篡改推理包中的权重文件后加载必须被 SHA-256 拒绝。
        let pkg_weights = pkg_dir.join("weights.safetensors");
        std::fs::write(&pkg_weights, &tampered_bytes).unwrap();
        assert!(
            AnyGraphLfWorldModel::load_inference(
                &pkg_dir,
                id,
                model.as_model().task(),
                &model.as_model().config_json().unwrap(),
                model.as_model().input_channels(),
                &ctx,
            )
            .is_err()
        );

        checked_ids.push(id.to_owned());
    }

    let mut expected_ids = ALL_CPU8_IDS.to_vec();
    checked_ids.sort();
    expected_ids.sort();
    assert_eq!(checked_ids, expected_ids);
}
