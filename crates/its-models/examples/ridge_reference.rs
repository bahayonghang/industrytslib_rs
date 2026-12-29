//! 只接收冻结的输入；不提供模型包时重训，提供包时只加载。

use std::env;
use std::error::Error;
use std::io::{self, Read, Write};
use std::path::Path;

use its_core::RunContext;
use its_models::ridge::{ID, RidgeModel, RidgePlan, Solver, Space, Standardize, Structure};
use serde::{Deserialize, Serialize};

type Result<T, E = Box<dyn Error>> = std::result::Result<T, E>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    id: String,
    branch: String,
    inputs: Inputs,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Inputs {
    windows: Vec<Vec<Vec<f64>>>,
    targets: Vec<Vec<Vec<f64>>>,
    holdout: Vec<Vec<Vec<f64>>>,
    parameters: Parameters,
    mean: f64,
    scale: f64,
    fit_range: [usize; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    pred_len: usize,
    ml_params: MlParams,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MlParams {
    alpha: f64,
    fit_intercept: bool,
    solver: Solver,
}

#[derive(Serialize)]
struct Outputs<'a> {
    design: Vec<&'a [f64]>,
    labels: Vec<&'a [f64]>,
    coefficients: &'a [Vec<f64>],
    intercept: &'a [f64],
    prediction: Vec<&'a [f64]>,
    holdout_first_channel: Vec<Vec<f64>>,
}

fn run(input: impl Read, package: Option<&Path>, output: impl Write) -> Result<()> {
    let request: Request = serde_json::from_reader(input)?;
    if request.id != ID || request.branch != "rank_deficient" {
        return Err("Ridge 规范 ID 或对照分支不匹配".into());
    }
    let data = request.inputs;
    if data.windows.len() != data.targets.len() {
        return Err("输入窗口和目标的样本数不同".into());
    }
    let ml = data.parameters.ml_params;
    let columns = vec!["value".to_owned(), "double_value".to_owned()];
    let seq_len = data.windows.first().ok_or("缺少历史窗口")?.len();
    let structure = Structure {
        seq_len,
        pred_len: data.parameters.pred_len,
        target_columns: columns.clone(),
        alpha: ml.alpha,
        fit_intercept: ml.fit_intercept,
        solver: ml.solver,
    };
    let ctx = RunContext::new(1 << 20, None);
    let matrices = |plan: &RidgePlan| -> Result<_> {
        Ok((
            plan.design(&data.windows, Space::Standardized, &ctx)?,
            plan.labels(&data.targets, Space::Standardized, &ctx)?,
        ))
    };
    let (model, design, labels) = if let Some(path) = package {
        let model = RidgeModel::load(path, columns, &structure, &ctx)?;
        let (x, y) = matrices(model.plan())?;
        (model, x, y)
    } else {
        // 第二列为 2*z，而非分别对两列做标准化。
        let transform = Standardize {
            fit_range: data.fit_range,
            mean: vec![data.mean, 2. * data.mean],
            scale: vec![data.scale, data.scale],
        };
        let plan = RidgePlan::new(columns, structure, transform.into_fitted(&ctx)?, &ctx)?;
        let (x, y) = matrices(&plan)?;
        (plan.fit(&x, &y, &ctx)?, x, y)
    };
    let prediction = model.predict_standardized(&design, &ctx)?;
    let test = model
        .plan()
        .design(&data.holdout, Space::Standardized, &ctx)?;
    let holdout = model.predict_original_units(&test, &ctx)?;
    let outputs = model.intercept().len();
    let result = Outputs {
        design: design.chunks_exact(seq_len * 2).collect(),
        labels: labels.chunks_exact(outputs).collect(),
        coefficients: model.coefficients(),
        intercept: model.intercept(),
        prediction: prediction.chunks_exact(outputs).collect(),
        holdout_first_channel: holdout
            .chunks_exact(outputs)
            .map(|row| row.iter().step_by(2).copied().collect())
            .collect(),
    };
    serde_json::to_writer(output, &result)?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let package = match args.as_slice() {
        [] => None,
        [flag, directory] if flag == "--package" => Some(Path::new(directory)),
        _ => return Err("用法：ridge_reference [--package <目录>]".into()),
    };
    run(io::stdin().lock(), package, io::stdout().lock())
}

#[cfg(test)]
#[path = "../tests/ridge/reference.rs"]
mod tests;
