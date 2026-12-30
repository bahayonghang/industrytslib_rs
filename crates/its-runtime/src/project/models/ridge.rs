use std::path::Path;

use its_core::{Error, Object, RunContext};
use its_models::ridge::{ID, RidgeModel, RidgePlan, Solver, Space, Standardize, Structure};
use serde::de::IntoDeserializer;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::{Array, Operation, Output, decode};
use crate::project::number;

type Batch = Vec<Vec<Vec<f64>>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Inputs {
    #[serde(deserialize_with = "number::checked::<_, Batch>")]
    windows: Batch,
    #[serde(deserialize_with = "number::checked::<_, Batch>")]
    targets: Batch,
    #[serde(deserialize_with = "number::checked::<_, Batch>")]
    holdout: Batch,
    parameters: Object<Parameters>,
    #[serde(deserialize_with = "number::checked::<_, f64>")]
    mean: f64,
    #[serde(deserialize_with = "number::checked::<_, f64>")]
    scale: f64,
    fit_range: [usize; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    pred_len: usize,
    ml_params: Object<Regression>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Regression {
    #[serde(deserialize_with = "number::checked::<_, f64>")]
    alpha: f64,
    fit_intercept: bool,
    #[serde(deserialize_with = "solver")]
    solver: Solver,
}

// 项目里 solver 是名称，不接受带空载荷的枚举对象。
fn solver<'de, D: Deserializer<'de>>(input: D) -> Result<Solver, D::Error> {
    Solver::deserialize(String::deserialize(input)?.into_deserializer())
}

fn invalid(field: &str, reason: &str) -> Error {
    Error::new("invalid_ridge", field, ID, reason)
}

fn columns() -> Vec<String> {
    vec!["value".into(), "double_value".into()]
}

impl Inputs {
    fn structure(&self, ctx: &RunContext) -> Result<Structure, Error> {
        let cfg = &self.parameters.0;
        let ml = &cfg.ml_params.0;
        let seq_len = self.windows.first().map_or(0, Vec::len);
        let target_len = self.targets.first().map_or(0, Vec::len);
        if cfg.pred_len == 0 {
            return Err(invalid("parameters.pred_len", "预测长度须为正"));
        }
        if ml.alpha < 0. {
            return Err(invalid(
                "parameters.ml_params.alpha",
                "正则系数须为非负有限数",
            ));
        }
        if self.windows.len() != self.targets.len() || target_len < cfg.pred_len {
            return Err(invalid("targets", "监督批次须与历史一致且包含完整预测区"));
        }
        // 监督可有历史前缀。即使前缀不参与拟合，也要核对列序，不能只验展平后的宽度。
        for (field, samples, steps) in [
            ("windows", &self.windows, seq_len),
            ("targets", &self.targets, target_len),
            ("holdout", &self.holdout, seq_len),
        ] {
            if samples.is_empty() || steps == 0 {
                return Err(invalid(field, "需要非空样本和时间轴"));
            }
            for sample in samples {
                if sample.len() != steps {
                    return Err(invalid(field, "时间轴与窗口定义不一致"));
                }
                for rows in sample.chunks(4096) {
                    ctx.check()?;
                    if rows
                        .iter()
                        .any(|row| row.len() != 2 || row[1] != 2. * row[0])
                    {
                        return Err(invalid(field, "标准化列必须依次为 value 和 double_value"));
                    }
                }
            }
        }
        Ok(Structure {
            seq_len,
            pred_len: cfg.pred_len,
            target_columns: columns(),
            alpha: ml.alpha,
            fit_intercept: ml.fit_intercept,
            solver: ml.solver,
        })
    }
}

#[derive(Serialize)]
struct Outputs<'a> {
    design: Array<'a, f64>,
    labels: Array<'a, f64>,
    coefficients: &'a [Vec<f64>],
    intercept: &'a [f64],
    prediction: Array<'a, f64>,
    holdout_first_channel: FirstChannel<'a>,
}

struct FirstChannel<'a>(&'a [f64], usize);

impl Serialize for FirstChannel<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        struct Row<'a>(&'a [f64]);
        impl Serialize for Row<'_> {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.collect_seq(self.0.iter().step_by(2))
            }
        }
        serializer.collect_seq(self.0.chunks_exact(self.1).map(Row))
    }
}

pub(super) fn run(
    operation: Operation,
    input: &[u8],
    package: &Path,
    ctx: &RunContext,
    out: &mut Output,
) -> Result<(), Error> {
    let data: Inputs = decode(input)?;
    let structure = data.structure(ctx)?;
    let matrices = |plan: &RidgePlan| -> Result<_, Error> {
        Ok((
            plan.design(&data.windows, Space::Standardized, ctx)?,
            plan.labels(&data.targets, Space::Standardized, ctx)?,
        ))
    };
    let training = if operation == Operation::Train {
        // 第二列为 2*z，而非独立缩放，两列的缩放因子相同。
        let transform = Standardize {
            fit_range: data.fit_range,
            mean: vec![data.mean, 2. * data.mean],
            scale: vec![data.scale, data.scale],
        }
        .into_fitted(ctx)?;
        let fit = Structure {
            target_columns: columns(),
            ..structure
        };
        let plan = RidgePlan::new(columns(), fit, transform, ctx)?;
        let (design, labels) = matrices(&plan)?;
        plan.fit(&design, &labels, ctx)?
            .save_with_context(package, "model", ctx)?;
        Some((design, labels))
    } else {
        // 加载只校验回放输入，既不拟合，也不以输入统计量替换包内变换。
        if data.fit_range[0] >= data.fit_range[1] {
            return Err(invalid("fit_range", "拟合区间必须非空且有序"));
        }
        if data.scale <= 0. {
            return Err(invalid("scale", "缩放值必须为正"));
        }
        if !(2. * data.mean).is_finite() {
            return Err(invalid("mean", "两列均值必须有限"));
        }
        None
    };
    let pin = out.package(package)?;
    let model = RidgeModel::load_pinned(package, &columns(), &structure, pin, ctx)?;
    let (design, labels) = match training {
        Some(pair) => pair,
        None => matrices(model.plan())?,
    };
    let rows = data.windows.len();
    let width = model.intercept().len();
    let prediction = model.predict_standardized(&design, ctx)?;
    let test = model
        .plan()
        .design(&data.holdout, Space::Standardized, ctx)?;
    let holdout = model.predict_original_units(&test, ctx)?;
    drop(test);
    out.write(&Outputs {
        design: Array(&design, &[rows, structure.seq_len * 2]),
        labels: Array(&labels, &[rows, width]),
        coefficients: model.coefficients(),
        intercept: model.intercept(),
        prediction: Array(&prediction, &[rows, width]),
        holdout_first_channel: FirstChannel(&holdout, width),
    })
}
