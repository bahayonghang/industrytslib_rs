//! 冻结输入可重训、导出或加载回放；独立推理只接收结构、列序和特征。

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

enum Mode<'a> {
    Train,
    Export(&'a Path),
    Load(&'a Path),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Inference {
    columns: Vec<String>,
    structure: Structure,
    standardized_windows: Vec<Vec<Vec<f64>>>,
}

// 独立进程不读取训练输入；返回与原回放的 prediction 相同的标准化矩阵。
fn predict(input: impl Read, package: &Path, output: impl Write) -> Result<()> {
    let request: Inference = serde_json::from_reader(input)?;
    let ctx = RunContext::new(1 << 20, None);
    let model = RidgeModel::load(package, request.columns, &request.structure, &ctx)?;
    let design = model
        .plan()
        .design(&request.standardized_windows, Space::Standardized, &ctx)?;
    let values = model.predict_standardized(&design, &ctx)?;
    let rows: Vec<_> = values.chunks_exact(model.intercept().len()).collect();
    serde_json::to_writer(output, &rows)?;
    Ok(())
}

fn run(input: impl Read, mode: Mode<'_>, output: impl Write) -> Result<()> {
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
    let (model, design, labels) = if let Mode::Load(path) = mode {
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
    if let Mode::Export(directory) = mode {
        model.save(directory, "ridge-reference")?;
    }
    serde_json::to_writer(output, &result)?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let input = io::stdin().lock();
    let output = io::stdout().lock();
    let mode = match args.as_slice() {
        [] => Mode::Train,
        [flag, directory] if flag == "--package" => Mode::Load(Path::new(directory)),
        [flag, directory] if flag == "--export" => Mode::Export(Path::new(directory)),
        [flag, directory] if flag == "--predict" => {
            return predict(input, Path::new(directory), output);
        }
        _ => return Err("用法：ridge_reference [--package | --export | --predict <目录>]".into()),
    };
    run(input, mode, output)
}

#[cfg(test)]
#[path = "../tests/ridge/reference.rs"]
mod tests;
