#![cfg(feature = "ensemble")]

//! 无 Python 运行时核验 #35 的 4 份离线转换合成 joblib JSON。
//! 需显式设置 `ITS_CONVERTED_DIR`（含 `joblib-conversion.json`）与 `ITS_PRIVATE_DIR`（原合成 `.joblib` 目录）。

use std::env;
use std::fs;
use std::path::Path;

use its_core::RunContext;
use its_models::ensemble::{
    BinMapper, ClassicNode, ClassicTree, EXTRA_TREES_ID, Forest, ForestKind, ForestParams,
    GRADIENT_BOOSTING_ID, GradientBoosting, GradientBoostingParams, HIST_GRADIENT_BOOSTING_ID,
    HistGradientBoosting, HistNode, HistParams, HistTree, RANDOM_FOREST_ID, Standardize,
    verify_source_sha256,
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

fn json_f64_vec(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn json_opt_f64_vec(v: &Value) -> Vec<Option<f64>> {
    v.as_array().unwrap().iter().map(|x| x.as_f64()).collect()
}

fn build_classic(n_features: usize, t: &Value, ctx: &RunContext) -> ClassicTree {
    let nodes: Vec<ClassicNode> = t["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| ClassicNode {
            feature: n["feature"].as_i64().unwrap(),
            left: n["left"].as_i64().unwrap(),
            right: n["right"].as_i64().unwrap(),
            count: n["count"].as_u64().unwrap() as usize,
            missing_left: n["missing_left"].as_bool().unwrap(),
            missing_only: n["missing_only"].as_bool().unwrap(),
        })
        .collect();
    let thresholds = json_opt_f64_vec(&t["thresholds"]);
    let values: Vec<Vec<f64>> = t["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| vec![x.as_f64().unwrap()])
        .collect();
    let weights = json_f64_vec(&t["node_weights"]);
    ClassicTree::from_parts(
        n_features,
        1,
        nodes,
        thresholds,
        values,
        weights,
        vec![],
        None,
        ctx,
    )
    .unwrap()
}

#[test]
#[ignore = "需受控环境提供 ITS_CONVERTED_DIR 与 ITS_PRIVATE_DIR"]
fn verify_4_converted_ensemble_objects_without_python() {
    let conv_dir = env::var_os("ITS_CONVERTED_DIR").expect("缺少 ITS_CONVERTED_DIR");
    let priv_dir = env::var_os("ITS_PRIVATE_DIR").expect("缺少 ITS_PRIVATE_DIR");
    let conv_root = Path::new(&conv_dir);
    let priv_root = Path::new(&priv_dir);

    let manifest: Value =
        serde_json::from_slice(&fs::read(conv_root.join("joblib-conversion.json")).unwrap())
            .unwrap();
    let ref_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/references/35.json");
    let ref_pack: Value = serde_json::from_slice(&fs::read(ref_path).unwrap()).unwrap();
    let ctx = RunContext::new(16 << 20, None);

    let files: Vec<&Value> = manifest["files"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["ticket"].as_u64() == Some(35))
        .collect();
    assert_eq!(files.len(), 4, "期望 #35 有 4 份转换对象");

    let mut worst = 0.0_f64;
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
        verify_source_sha256(&raw_src, entry["source_sha256"].as_str().unwrap()).unwrap();
        let payload_bytes = fs::read(conv_root.join(filename)).unwrap();
        assert_eq!(
            sha256_hex(&payload_bytes),
            entry["payload_sha256"].as_str().unwrap(),
            "转换 JSON 摘要不匹配：{filename}"
        );
        let payload: Value = serde_json::from_slice(&payload_bytes).unwrap();
        let case = &ref_pack["items"][id][branch];
        let inputs = &case["inputs"];
        let outputs = &case["outputs"];

        let values = json_f64_vec(&inputs["values"]);
        let history = inputs["history"].as_u64().unwrap() as usize;
        let fit_range_arr = inputs["fit_range"].as_array().unwrap();
        let fit_range = [
            fit_range_arr[0].as_u64().unwrap() as usize,
            fit_range_arr[1].as_u64().unwrap() as usize,
        ];
        let stdz = Standardize::fit_1d(&values, fit_range, &ctx).unwrap();
        let norm = stdz.transform_1d(&values).unwrap();
        let total_w = values.len() - history;
        let mut all_x = Vec::with_capacity(total_w * history);
        for i in 0..total_w {
            all_x.extend_from_slice(&norm[i..i + history]);
        }
        let ml = &inputs["parameters"]["ml_params"];
        let expected = json_f64_vec(&outputs["prediction"]);
        let preds: Vec<f64> = match id {
            EXTRA_TREES_ID | RANDOM_FOREST_ID => {
                let kind = if id == EXTRA_TREES_ID {
                    ForestKind::ExtraTrees
                } else {
                    ForestKind::RandomForest
                };
                let trees: Vec<ClassicTree> = payload["trees"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|t| build_classic(history, t, &ctx))
                    .collect();
                let n_est = trees.len();
                let params = ForestParams {
                    kind,
                    n_estimators: n_est,
                    max_depth: ml["max_depth"].as_u64().unwrap() as usize,
                    max_features: ml["max_features"].as_u64().unwrap() as usize,
                    bootstrap: ml["bootstrap"].as_bool().unwrap(),
                    random_state: ml["random_state"].as_u64().unwrap() as u32,
                };
                let forest = Forest::from_parts(
                    &params,
                    history,
                    1,
                    trees,
                    vec![0; n_est],
                    vec![0; n_est],
                    vec![vec![]; n_est],
                )
                .unwrap();
                forest
                    .predict(&all_x, total_w, &ctx)
                    .unwrap()
                    .into_iter()
                    .map(|r| r[0])
                    .collect()
            }
            GRADIENT_BOOSTING_ID => {
                let trees: Vec<ClassicTree> = payload["trees"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|t| build_classic(history, t, &ctx))
                    .collect();
                let n_est = trees.len();
                let params = GradientBoostingParams {
                    n_estimators: n_est,
                    learning_rate: payload["learning_rate"].as_f64().unwrap(),
                    max_depth: ml["max_depth"].as_u64().unwrap() as usize,
                    max_features: ml["max_features"].as_u64().unwrap() as usize,
                    random_state: ml["random_state"].as_u64().unwrap() as u32,
                };
                let gb = GradientBoosting::from_parts(
                    &params,
                    history,
                    payload["initial"].as_f64().unwrap(),
                    trees,
                    vec![0; n_est],
                    vec![],
                )
                .unwrap();
                gb.predict(&all_x, total_w, &ctx).unwrap()
            }
            HIST_GRADIENT_BOOSTING_ID => {
                let bin_thresholds: Vec<Vec<f64>> = payload["bin_thresholds"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(json_f64_vec)
                    .collect();
                let n_bins_non_missing: Vec<usize> =
                    bin_thresholds.iter().map(|b| b.len() + 1).collect();
                let mapper = BinMapper {
                    n_features: history,
                    max_bins: ml["max_bins"].as_u64().unwrap() as usize,
                    missing_bin: payload["missing_bin"].as_u64().unwrap() as u8,
                    categorical_features: vec![],
                    feature_order: (0..history).collect(),
                    is_categorical_remapped: vec![false; history],
                    categories: vec![],
                    bin_thresholds,
                    n_bins_non_missing,
                };
                let trees: Vec<HistTree> = payload["trees"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|t| {
                        let raw_nodes = t["nodes"].as_array().unwrap();
                        let nodes: Vec<HistNode> = raw_nodes
                            .iter()
                            .map(|n| HistNode {
                                feature: n["feature"].as_i64().unwrap(),
                                left: n["left"].as_i64().unwrap(),
                                right: n["right"].as_i64().unwrap(),
                                count: n["count"].as_u64().unwrap() as usize,
                                missing_left: n["missing_left"].as_bool().unwrap(),
                                missing_only: n["missing_only"].as_bool().unwrap(),
                                bin_threshold: n["bin_threshold"].as_u64().unwrap() as u8,
                                bitset_idx: n
                                    .get("bitset_idx")
                                    .and_then(Value::as_u64)
                                    .map(|x| x as usize),
                            })
                            .collect();
                        let thresholds: Vec<Option<f64>> = raw_nodes
                            .iter()
                            .map(|n| n.get("num_threshold").and_then(Value::as_f64))
                            .collect();
                        let values: Vec<f64> = raw_nodes
                            .iter()
                            .map(|n| n["value"].as_f64().unwrap())
                            .collect();
                        HistTree::from_parts(history, nodes, thresholds, values, vec![], &ctx)
                            .unwrap()
                    })
                    .collect();
                let params = HistParams {
                    max_iter: ml["max_iter"].as_u64().unwrap() as usize,
                    learning_rate: payload["learning_rate"].as_f64().unwrap(),
                    max_depth: ml["max_depth"].as_u64().unwrap() as usize,
                    min_samples_leaf: ml["min_samples_leaf"].as_u64().unwrap() as usize,
                    max_bins: ml["max_bins"].as_u64().unwrap() as usize,
                    categorical_features: vec![],
                    early_stopping: ml["early_stopping"].as_bool().unwrap_or(false),
                    n_iter_no_change: ml["n_iter_no_change"].as_u64().unwrap_or(10) as usize,
                    tol: ml["tol"].as_f64().unwrap_or(1e-7),
                    random_state: ml["random_state"].as_u64().unwrap() as u32,
                };
                let hist = HistGradientBoosting::from_parts(
                    &params,
                    0,
                    mapper,
                    payload["initial"].as_f64().unwrap(),
                    trees,
                    None,
                    None,
                )
                .unwrap();
                hist.predict(&all_x, total_w, &ctx).unwrap()
            }
            other => panic!("未知 #35 模型：{other}"),
        };
        assert_eq!(preds.len(), expected.len());
        let err = preds
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        worst = worst.max(err);
        eprintln!("LEGACY_35_OK {id}/{branch} max_abs={err:e}");
    }
    assert!(worst <= 1e-12, "转换后 #35 预测最大误差超限：{worst:e}");
    eprintln!("LEGACY_35_ALL_4_OK max_abs={worst:e}");
}
