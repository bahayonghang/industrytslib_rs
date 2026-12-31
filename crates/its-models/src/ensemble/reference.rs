//! 集成树回归（#35）统一 JSON 参考分派入口，供示例与 Python 绑定复用。

use its_core::{Error, RunContext};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::{
    ClassicNode, EnsembleKind, EnsembleModel, Forest, GradientBoosting, HistGradientBoosting,
    HistNode, NativeEnsemble, Standardize, Structure, TransformSpec,
};

const ORIGIN: &str = "ensemble_reference";

fn ens_err(field: &str, reason: impl Into<String>) -> Error {
    Error::new("invalid_ensemble", field, ORIGIN, reason)
}

fn json_err(err: serde_json::Error) -> Error {
    ens_err("request", err.to_string())
}

#[derive(Deserialize)]
struct Request {
    id: String,
    #[allow(dead_code)]
    scenario: String,
    branch: String,
    inputs: Inputs,
}

#[derive(Deserialize)]
struct Inputs {
    parameters: Parameters,
    #[serde(default)]
    values: Option<Vec<f64>>,
    #[serde(default)]
    history: Option<usize>,
    #[serde(default)]
    fit_range: Option<[usize; 2]>,
    #[serde(default)]
    validation_range: Option<[usize; 2]>,
    #[serde(default)]
    test_range: Option<[usize; 2]>,
    #[serde(default)]
    design: Option<Vec<Vec<Option<f64>>>>,
    #[serde(default)]
    labels: Option<Vec<f64>>,
    #[serde(default)]
    sample_weight: Option<Vec<f64>>,
    #[serde(default)]
    probes: Option<Vec<Vec<Option<f64>>>>,
    #[serde(default)]
    validation_design: Option<Vec<Vec<Option<f64>>>>,
    #[serde(default)]
    validation_labels: Option<Vec<f64>>,
    #[serde(default)]
    windows: Option<Vec<Vec<Vec<f64>>>>,
    #[serde(default)]
    targets: Option<Vec<Vec<Vec<f64>>>>,
    #[serde(default)]
    missing_row: Option<usize>,
}

#[derive(Deserialize)]
struct Parameters {
    pred_len: usize,
    ml_params: MlParams,
}

#[derive(Deserialize)]
struct MlParams {
    random_state: u32,
    max_depth: usize,
    #[serde(default)]
    n_estimators: Option<usize>,
    #[serde(default)]
    max_features: Option<usize>,
    #[serde(default)]
    bootstrap: Option<bool>,
    #[serde(default)]
    max_iter: Option<usize>,
    #[serde(default)]
    learning_rate: Option<f64>,
    #[serde(default)]
    min_samples_leaf: Option<usize>,
    #[serde(default)]
    max_bins: Option<usize>,
    #[serde(default)]
    categorical_features: Option<Vec<usize>>,
    #[serde(default)]
    early_stopping: Option<bool>,
    #[serde(default)]
    n_iter_no_change: Option<usize>,
    #[serde(default)]
    tol: Option<f64>,
}

#[derive(Serialize)]
struct ClassicNodeOut {
    feature: i64,
    left: i64,
    right: i64,
    count: usize,
    missing_left: bool,
    missing_only: bool,
}

#[derive(Serialize)]
struct HistNodeOut {
    feature: i64,
    left: i64,
    right: i64,
    count: usize,
    missing_left: bool,
    missing_only: bool,
    bin_threshold: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    bitset_idx: Option<usize>,
}

fn classic_node_out(n: &ClassicNode) -> ClassicNodeOut {
    ClassicNodeOut {
        feature: n.feature,
        left: n.left,
        right: n.right,
        count: n.count,
        missing_left: n.missing_left,
        missing_only: n.missing_only,
    }
}

fn hist_node_out(n: &HistNode) -> HistNodeOut {
    HistNodeOut {
        feature: n.feature,
        left: n.left,
        right: n.right,
        count: n.count,
        missing_left: n.missing_left,
        missing_only: n.missing_only,
        bin_threshold: n.bin_threshold,
        bitset_idx: n.bitset_idx,
    }
}

fn flatten_opt(rows: &[Vec<Option<f64>>]) -> (Vec<f64>, usize, usize) {
    let n_rows = rows.len();
    let n_cols = rows.first().map_or(0, Vec::len);
    let mut flat = Vec::with_capacity(n_rows * n_cols);
    for r in rows {
        for v in r {
            flat.push(v.unwrap_or(f64::NAN));
        }
    }
    (flat, n_rows, n_cols)
}

fn make_structure(
    kind: EnsembleKind,
    seq_len: usize,
    pred_len: usize,
    n_features: usize,
    n_outputs: usize,
    ml: &MlParams,
) -> Structure {
    Structure {
        kind,
        seq_len,
        pred_len,
        target_columns: vec!["value".to_owned()],
        n_features,
        n_outputs,
        random_state: ml.random_state,
        max_depth: ml.max_depth,
        n_estimators: ml.n_estimators,
        max_features: ml.max_features,
        bootstrap: ml.bootstrap,
        max_iter: ml.max_iter,
        learning_rate: ml.learning_rate,
        min_samples_leaf: ml.min_samples_leaf,
        max_bins: ml.max_bins,
        categorical_features: ml.categorical_features.clone(),
        early_stopping: ml.early_stopping,
        n_iter_no_change: ml.n_iter_no_change,
        tol: ml.tol,
    }
}

fn export_and_reload(
    columns: Vec<String>,
    structure: Structure,
    transform: TransformSpec,
    inner: NativeEnsemble,
    design: &[f64],
    rows: usize,
    ctx: &RunContext,
) -> Result<(EnsembleModel, Vec<Vec<f64>>), Error> {
    let model = EnsembleModel::from_native(columns.clone(), structure.clone(), transform, inner)?;
    let tmp = tempfile::tempdir().map_err(|e| ens_err("package", e.to_string()))?;
    let pkg = tmp.path().join("pkg");
    model.save(&pkg, "ensemble-ref")?;
    let reloaded = EnsembleModel::load(&pkg, columns, &structure, ctx)?;
    let reloaded_pred = reloaded.predict_matrix(design, rows, ctx)?;
    Ok((model, reloaded_pred))
}

fn format_forest_outputs(
    model: &Forest,
    design: &[f64],
    rows: usize,
    n_outputs: usize,
    reloaded_pred: Vec<Vec<f64>>,
    ctx: &RunContext,
) -> Result<Map<String, Value>, Error> {
    let tr = model.trace(design, rows, ctx)?;
    let mut out = Map::new();
    let nodes: Vec<Vec<ClassicNodeOut>> = tr
        .trees
        .iter()
        .map(|t| t.nodes.iter().map(classic_node_out).collect())
        .collect();
    let thresholds: Vec<Vec<Option<f64>>> = tr.trees.iter().map(|t| t.thresholds.clone()).collect();
    let node_weight: Vec<Vec<f64>> = tr.trees.iter().map(|t| t.node_weights.clone()).collect();
    let leaf: Vec<Vec<usize>> = tr.trees.iter().map(|t| t.leaves.clone()).collect();
    let candidate_features: Vec<Vec<Vec<usize>>> = tr
        .trees
        .iter()
        .map(|t| t.candidate_features.clone())
        .collect();

    out.insert(
        "nodes".into(),
        serde_json::to_value(nodes).map_err(json_err)?,
    );
    out.insert(
        "threshold".into(),
        serde_json::to_value(thresholds).map_err(json_err)?,
    );
    out.insert(
        "node_weight".into(),
        serde_json::to_value(node_weight).map_err(json_err)?,
    );
    out.insert("leaf".into(), serde_json::to_value(leaf).map_err(json_err)?);
    out.insert(
        "tree_seed".into(),
        serde_json::to_value(tr.tree_seeds).map_err(json_err)?,
    );
    out.insert(
        "splitter_seed".into(),
        serde_json::to_value(tr.splitter_seeds).map_err(json_err)?,
    );
    out.insert(
        "sample_indices".into(),
        serde_json::to_value(tr.sample_indices).map_err(json_err)?,
    );
    out.insert(
        "candidate_features".into(),
        serde_json::to_value(candidate_features).map_err(json_err)?,
    );
    out.insert("effective_rounds".into(), json!(tr.effective_rounds));

    if model.kind() == super::ForestKind::ExtraTrees {
        let ct: Vec<Vec<Vec<f64>>> = tr
            .trees
            .iter()
            .map(|t| t.candidate_thresholds.clone().unwrap_or_default())
            .collect();
        out.insert(
            "candidate_threshold".into(),
            serde_json::to_value(ct).map_err(json_err)?,
        );
    }

    if n_outputs == 1 {
        let nv: Vec<Vec<f64>> = tr
            .trees
            .iter()
            .map(|t| t.node_values.iter().map(|v| v[0]).collect())
            .collect();
        let tp: Vec<Vec<f64>> = tr
            .trees
            .iter()
            .map(|t| t.tree_prediction.iter().map(|v| v[0]).collect())
            .collect();
        let st: Vec<Vec<f64>> = tr
            .staged
            .iter()
            .map(|s| s.iter().map(|v| v[0]).collect())
            .collect();
        let pred: Vec<f64> = tr.prediction.iter().map(|v| v[0]).collect();
        let rpred: Vec<f64> = reloaded_pred.iter().map(|v| v[0]).collect();
        out.insert(
            "node_value".into(),
            serde_json::to_value(nv).map_err(json_err)?,
        );
        out.insert(
            "tree_prediction".into(),
            serde_json::to_value(tp).map_err(json_err)?,
        );
        out.insert("staged".into(), serde_json::to_value(st).map_err(json_err)?);
        out.insert(
            "prediction".into(),
            serde_json::to_value(pred).map_err(json_err)?,
        );
        out.insert(
            "reloaded_prediction".into(),
            serde_json::to_value(rpred).map_err(json_err)?,
        );
    } else {
        let nv: Vec<Vec<Vec<f64>>> = tr.trees.iter().map(|t| t.node_values.clone()).collect();
        let tp: Vec<Vec<Vec<f64>>> = tr.trees.iter().map(|t| t.tree_prediction.clone()).collect();
        out.insert(
            "node_value".into(),
            serde_json::to_value(nv).map_err(json_err)?,
        );
        out.insert(
            "tree_prediction".into(),
            serde_json::to_value(tp).map_err(json_err)?,
        );
        out.insert(
            "staged".into(),
            serde_json::to_value(tr.staged).map_err(json_err)?,
        );
        out.insert(
            "prediction".into(),
            serde_json::to_value(tr.prediction).map_err(json_err)?,
        );
        out.insert(
            "reloaded_prediction".into(),
            serde_json::to_value(reloaded_pred).map_err(json_err)?,
        );
    }
    Ok(out)
}

fn format_gb_outputs(
    model: &GradientBoosting,
    design: &[f64],
    rows: usize,
    labels: &[f64],
    reloaded_pred: Vec<Vec<f64>>,
    ctx: &RunContext,
) -> Result<Map<String, Value>, Error> {
    let tr = model.trace(design, rows, labels, ctx)?;
    let mut out = Map::new();
    let nodes: Vec<Vec<ClassicNodeOut>> = tr
        .trees
        .iter()
        .map(|t| t.nodes.iter().map(classic_node_out).collect())
        .collect();
    let thresholds: Vec<Vec<Option<f64>>> = tr.trees.iter().map(|t| t.thresholds.clone()).collect();
    let nv: Vec<Vec<f64>> = tr
        .trees
        .iter()
        .map(|t| t.node_values.iter().map(|v| v[0]).collect())
        .collect();
    let nw: Vec<Vec<f64>> = tr.trees.iter().map(|t| t.node_weights.clone()).collect();
    let leaf: Vec<Vec<usize>> = tr.trees.iter().map(|t| t.leaves.clone()).collect();
    let tp: Vec<Vec<f64>> = tr
        .trees
        .iter()
        .map(|t| t.tree_prediction.iter().map(|v| v[0]).collect())
        .collect();
    let cf: Vec<Vec<Vec<usize>>> = tr
        .trees
        .iter()
        .map(|t| t.candidate_features.clone())
        .collect();
    let rpred: Vec<f64> = reloaded_pred.iter().map(|v| v[0]).collect();

    out.insert(
        "nodes".into(),
        serde_json::to_value(nodes).map_err(json_err)?,
    );
    out.insert(
        "threshold".into(),
        serde_json::to_value(thresholds).map_err(json_err)?,
    );
    out.insert(
        "node_value".into(),
        serde_json::to_value(nv).map_err(json_err)?,
    );
    out.insert(
        "node_weight".into(),
        serde_json::to_value(nw).map_err(json_err)?,
    );
    out.insert("leaf".into(), serde_json::to_value(leaf).map_err(json_err)?);
    out.insert(
        "tree_prediction".into(),
        serde_json::to_value(tp).map_err(json_err)?,
    );
    out.insert("initial".into(), json!(tr.initial));
    out.insert(
        "negative_gradient".into(),
        serde_json::to_value(tr.negative_gradient).map_err(json_err)?,
    );
    out.insert(
        "train_score".into(),
        serde_json::to_value(tr.train_score).map_err(json_err)?,
    );
    out.insert(
        "splitter_seed".into(),
        serde_json::to_value(tr.splitter_seeds).map_err(json_err)?,
    );
    out.insert(
        "candidate_features".into(),
        serde_json::to_value(cf).map_err(json_err)?,
    );
    out.insert(
        "staged".into(),
        serde_json::to_value(tr.staged).map_err(json_err)?,
    );
    out.insert(
        "prediction".into(),
        serde_json::to_value(tr.prediction).map_err(json_err)?,
    );
    out.insert(
        "reloaded_prediction".into(),
        serde_json::to_value(rpred).map_err(json_err)?,
    );
    out.insert("effective_rounds".into(), json!(tr.effective_rounds));
    Ok(out)
}

fn format_hist_outputs(
    model: &HistGradientBoosting,
    design: &[f64],
    rows: usize,
    labels: &[f64],
    weights: Option<&[f64]>,
    reloaded_pred: Vec<Vec<f64>>,
    ctx: &RunContext,
) -> Result<Map<String, Value>, Error> {
    let tr = model.trace(design, rows, labels, weights, ctx)?;
    let mut out = Map::new();
    let nodes: Vec<Vec<HistNodeOut>> = tr
        .trees
        .iter()
        .map(|t| t.nodes.iter().map(hist_node_out).collect())
        .collect();
    let thresholds: Vec<Vec<Option<f64>>> = tr.trees.iter().map(|t| t.thresholds.clone()).collect();
    let nv: Vec<Vec<f64>> = tr.trees.iter().map(|t| t.node_values.clone()).collect();
    let nw: Vec<Vec<f64>> = tr.trees.iter().map(|t| t.node_weights.clone()).collect();
    let leaf: Vec<Vec<usize>> = tr.trees.iter().map(|t| t.leaves.clone()).collect();
    let tp: Vec<Vec<f64>> = tr.trees.iter().map(|t| t.tree_prediction.clone()).collect();
    let rpred: Vec<f64> = reloaded_pred.iter().map(|v| v[0]).collect();

    out.insert(
        "nodes".into(),
        serde_json::to_value(nodes).map_err(json_err)?,
    );
    out.insert(
        "threshold".into(),
        serde_json::to_value(thresholds).map_err(json_err)?,
    );
    out.insert(
        "node_value".into(),
        serde_json::to_value(nv).map_err(json_err)?,
    );
    out.insert(
        "node_weight".into(),
        serde_json::to_value(nw).map_err(json_err)?,
    );
    out.insert("leaf".into(), serde_json::to_value(leaf).map_err(json_err)?);
    out.insert(
        "tree_prediction".into(),
        serde_json::to_value(tp).map_err(json_err)?,
    );
    out.insert("initial".into(), json!(tr.initial));
    out.insert(
        "negative_gradient".into(),
        serde_json::to_value(tr.negative_gradient).map_err(json_err)?,
    );
    out.insert(
        "bin_thresholds".into(),
        serde_json::to_value(tr.bin_thresholds).map_err(json_err)?,
    );
    out.insert(
        "bin_indices".into(),
        serde_json::to_value(tr.bin_indices).map_err(json_err)?,
    );
    out.insert("missing_bin".into(), json!(tr.missing_bin));
    out.insert("bin_seed".into(), json!(tr.bin_seed));
    out.insert(
        "staged".into(),
        serde_json::to_value(tr.staged).map_err(json_err)?,
    );
    out.insert(
        "prediction".into(),
        serde_json::to_value(tr.prediction).map_err(json_err)?,
    );
    out.insert(
        "reloaded_prediction".into(),
        serde_json::to_value(rpred).map_err(json_err)?,
    );
    out.insert("effective_rounds".into(), json!(tr.effective_rounds));
    if let Some(ts) = tr.train_score {
        out.insert(
            "train_score".into(),
            serde_json::to_value(ts).map_err(json_err)?,
        );
    }
    if let Some(vs) = tr.validation_score {
        out.insert(
            "validation_score".into(),
            serde_json::to_value(vs).map_err(json_err)?,
        );
    }
    if let Some(cats) = tr.categories {
        out.insert(
            "categories".into(),
            serde_json::to_value(cats).map_err(json_err)?,
        );
    }
    if let Some(bits) = tr.left_cat_bitsets {
        out.insert(
            "left_cat_bitsets".into(),
            serde_json::to_value(bits).map_err(json_err)?,
        );
    }
    Ok(out)
}

fn metrics(pred: &[f64], truth: &[f64]) -> (f64, f64) {
    let n = truth.len() as f64;
    let mut mae = 0.0;
    let mut mse = 0.0;
    for (&p, &t) in pred.iter().zip(truth) {
        let e = p - t;
        mae += e.abs();
        mse += e * e;
    }
    (mae / n, (mse / n).sqrt())
}

#[allow(clippy::too_many_arguments)]
fn fit_and_trace(
    kind: EnsembleKind,
    structure: Structure,
    transform: TransformSpec,
    train_x: &[f64],
    train_rows: usize,
    cols: usize,
    train_y: &[f64],
    outputs: usize,
    weights: Option<&[f64]>,
    val: Option<(&[f64], usize, &[f64])>,
    eval_x: &[f64],
    eval_rows: usize,
    ctx: &RunContext,
) -> Result<Map<String, Value>, Error> {
    let columns: Vec<String> = (0..cols).map(|i| format!("f{i}")).collect();
    let inner = match kind {
        EnsembleKind::ExtraTrees | EnsembleKind::RandomForest => {
            let params = structure.forest_params()?;
            NativeEnsemble::Forest(Forest::fit(
                train_x, train_rows, cols, train_y, outputs, weights, &params, ctx,
            )?)
        }
        EnsembleKind::GradientBoosting => {
            let params = structure.boosting_params()?;
            NativeEnsemble::GradientBoosting(GradientBoosting::fit(
                train_x, train_rows, cols, train_y, outputs, weights, &params, ctx,
            )?)
        }
        EnsembleKind::HistGradientBoosting => {
            let params = structure.hist_params()?;
            NativeEnsemble::HistGradientBoosting(Box::new(HistGradientBoosting::fit(
                train_x, train_rows, cols, train_y, outputs, weights, val, &params, ctx,
            )?))
        }
    };
    let (model, reloaded) =
        export_and_reload(columns, structure, transform, inner, eval_x, eval_rows, ctx)?;
    match model.inner() {
        NativeEnsemble::Forest(f) => {
            format_forest_outputs(f, eval_x, eval_rows, outputs, reloaded, ctx)
        }
        NativeEnsemble::GradientBoosting(gb) => {
            format_gb_outputs(gb, eval_x, eval_rows, train_y, reloaded, ctx)
        }
        NativeEnsemble::HistGradientBoosting(h) => {
            format_hist_outputs(h, eval_x, eval_rows, train_y, weights, reloaded, ctx)
        }
    }
}

pub fn run_reference_json(raw: &str, ctx: &RunContext) -> Result<Value, Error> {
    ctx.check()?;
    let req: Request = serde_json::from_str(raw).map_err(json_err)?;
    let kind = EnsembleKind::from_id(&req.id)?;
    let inp = req.inputs;

    if req.branch.starts_with("seed_") {
        let values = inp.values.ok_or_else(|| ens_err("values", "缺少 values"))?;
        let history = inp
            .history
            .ok_or_else(|| ens_err("history", "缺少 history"))?;
        let fit_range = inp
            .fit_range
            .ok_or_else(|| ens_err("fit_range", "缺少 fit_range"))?;
        let val_range = inp
            .validation_range
            .ok_or_else(|| ens_err("validation_range", "缺少 validation_range"))?;
        let test_range = inp
            .test_range
            .ok_or_else(|| ens_err("test_range", "缺少 test_range"))?;
        let stdz = Standardize::fit_1d(&values, fit_range, ctx)?;
        let norm = stdz.transform_1d(&values)?;
        let total_w = values.len() - history;
        let mut all_x = Vec::with_capacity(total_w * history);
        let mut all_y = Vec::with_capacity(total_w);
        for i in 0..total_w {
            all_x.extend_from_slice(&norm[i..i + history]);
            all_y.push(norm[i + history]);
        }
        let n_train = fit_range[1] - history;
        let structure = make_structure(
            kind,
            history,
            inp.parameters.pred_len,
            history,
            1,
            &inp.parameters.ml_params,
        );
        let mut out = fit_and_trace(
            kind,
            structure,
            TransformSpec::Standardize(stdz.clone()),
            &all_x[..n_train * history],
            n_train,
            history,
            &all_y[..n_train],
            1,
            None,
            None,
            &all_x,
            total_w,
            ctx,
        )?;
        let pred: Vec<f64> = serde_json::from_value(out["prediction"].clone()).map_err(json_err)?;
        let val_start = val_range[0] - history;
        let val_end = val_range[1] - history;
        let test_end = test_range[1] - history;
        let holdout = stdz.inverse_1d(&pred[val_start..test_end])?;
        let (val_mae, val_rmse) = metrics(
            &holdout[..val_end - val_start],
            &values[val_range[0]..val_range[1]],
        );
        let (test_mae, test_rmse) = metrics(
            &holdout[val_end - val_start..],
            &values[test_range[0]..test_range[1]],
        );
        let design_2d: Vec<Vec<f64>> = all_x[..n_train * history]
            .chunks_exact(history)
            .map(|r| r.to_vec())
            .collect();
        out.insert("mean".into(), json!(stdz.mean[0]));
        out.insert("scale".into(), json!(stdz.scale[0]));
        out.insert(
            "design".into(),
            serde_json::to_value(design_2d).map_err(json_err)?,
        );
        out.insert(
            "labels".into(),
            serde_json::to_value(&all_y[..n_train]).map_err(json_err)?,
        );
        out.insert(
            "holdout".into(),
            serde_json::to_value(holdout).map_err(json_err)?,
        );
        out.insert("validation_mae".into(), json!(val_mae));
        out.insert("validation_rmse".into(), json!(val_rmse));
        out.insert("test_mae".into(), json!(test_mae));
        out.insert("test_rmse".into(), json!(test_rmse));
        return Ok(Value::Object(out));
    }

    match req.branch.as_str() {
        "weighted" | "categorical" => {
            let mut rows = inp.design.ok_or_else(|| ens_err("design", "缺少 design"))?;
            let labels = inp.labels.ok_or_else(|| ens_err("labels", "缺少 labels"))?;
            let n_train = rows.len();
            let probes = inp.probes.unwrap_or_default();
            rows.extend(probes);
            let (eval_x, eval_rows, cols) = flatten_opt(&rows);
            let val_owned = match (inp.validation_design, inp.validation_labels) {
                (Some(vd), Some(vl)) => {
                    let (vx, vr, _) = flatten_opt(&vd);
                    Some((vx, vr, vl))
                }
                _ => None,
            };
            let val_ref = val_owned
                .as_ref()
                .map(|(vx, vr, vl)| (vx.as_slice(), *vr, vl.as_slice()));
            let structure = make_structure(
                kind,
                cols,
                inp.parameters.pred_len,
                cols,
                1,
                &inp.parameters.ml_params,
            );
            fit_and_trace(
                kind,
                structure,
                TransformSpec::None,
                &eval_x[..n_train * cols],
                n_train,
                cols,
                &labels,
                1,
                inp.sample_weight.as_deref(),
                val_ref,
                &eval_x,
                eval_rows,
                ctx,
            )
            .map(Value::Object)
        }
        "multioutput" => {
            let windows = inp
                .windows
                .ok_or_else(|| ens_err("windows", "缺少 windows"))?;
            let targets = inp
                .targets
                .ok_or_else(|| ens_err("targets", "缺少 targets"))?;
            let n_rows = windows.len();
            let cols = windows[0].len();
            let pred_len = inp.parameters.pred_len;
            let mut design_2d = Vec::with_capacity(n_rows);
            let mut design_flat = Vec::with_capacity(n_rows * cols);
            for w in &windows {
                let row: Vec<f64> = w.iter().map(|c| c[0]).collect();
                design_flat.extend_from_slice(&row);
                design_2d.push(row);
            }
            let mut labels_2d = Vec::with_capacity(n_rows);
            let mut labels_flat = Vec::with_capacity(n_rows * pred_len);
            for t in &targets {
                let row: Vec<f64> = t[t.len() - pred_len..].iter().map(|c| c[0]).collect();
                labels_flat.extend_from_slice(&row);
                labels_2d.push(row);
            }
            let structure = make_structure(
                kind,
                cols,
                pred_len,
                cols,
                pred_len,
                &inp.parameters.ml_params,
            );
            let mut out = Map::new();
            match kind {
                EnsembleKind::ExtraTrees | EnsembleKind::RandomForest => {
                    let mut rest = fit_and_trace(
                        kind,
                        structure,
                        TransformSpec::None,
                        &design_flat,
                        n_rows,
                        cols,
                        &labels_flat,
                        pred_len,
                        None,
                        None,
                        &design_flat,
                        n_rows,
                        ctx,
                    )?;
                    out.append(&mut rest);
                }
                EnsembleKind::GradientBoosting => {
                    let params = structure.boosting_params()?;
                    let err = GradientBoosting::fit(
                        &design_flat,
                        n_rows,
                        cols,
                        &labels_flat,
                        pred_len,
                        None,
                        &params,
                        ctx,
                    )
                    .unwrap_err();
                    out.insert("fit_error".into(), json!(err.reason));
                }
                EnsembleKind::HistGradientBoosting => {
                    let params = structure.hist_params()?;
                    let err = HistGradientBoosting::fit(
                        &design_flat,
                        n_rows,
                        cols,
                        &labels_flat,
                        pred_len,
                        None,
                        None,
                        &params,
                        ctx,
                    )
                    .unwrap_err();
                    out.insert("fit_error".into(), json!(err.reason));
                }
            }
            out.insert(
                "design".into(),
                serde_json::to_value(design_2d).map_err(json_err)?,
            );
            out.insert(
                "labels".into(),
                serde_json::to_value(labels_2d).map_err(json_err)?,
            );
            Ok(Value::Object(out))
        }
        "missing" => {
            if kind != EnsembleKind::GradientBoosting {
                return Err(ens_err("branch", "missing 分支仅适用于 GradientBoosting"));
            }
            let rows = inp.design.ok_or_else(|| ens_err("design", "缺少 design"))?;
            let labels = inp.labels.ok_or_else(|| ens_err("labels", "缺少 labels"))?;
            let missing_row = inp
                .missing_row
                .ok_or_else(|| ens_err("missing_row", "缺少 missing_row"))?;
            let probes = inp.probes.ok_or_else(|| ens_err("probes", "缺少 probes"))?;
            let (mut train_x, n_rows, cols) = flatten_opt(&rows);
            let (probe_x, probe_rows, _) = flatten_opt(&probes);
            let structure = make_structure(
                kind,
                cols,
                inp.parameters.pred_len,
                cols,
                1,
                &inp.parameters.ml_params,
            );
            let params = structure.boosting_params()?;
            let model =
                GradientBoosting::fit(&train_x, n_rows, cols, &labels, 1, None, &params, ctx)?;
            let pred_err = model.predict(&probe_x, probe_rows, ctx).unwrap_err();
            for v in &mut train_x[missing_row * cols..(missing_row + 1) * cols] {
                *v = f64::NAN;
            }
            let fit_err =
                GradientBoosting::fit(&train_x, n_rows, cols, &labels, 1, None, &params, ctx)
                    .unwrap_err();
            let mut out = Map::new();
            out.insert("fit_error".into(), json!(fit_err.reason));
            out.insert("predict_error".into(), json!(pred_err.reason));
            Ok(Value::Object(out))
        }
        other => Err(ens_err("branch", format!("未知分支：{other}"))),
    }
}
