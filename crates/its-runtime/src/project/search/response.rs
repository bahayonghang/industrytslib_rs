//! 独立标定候选响应。历史预测包没有候选列，不能传给组合求解器。
use super::{Search, invalid};
use crate::project::{Output, hex, number};
use its_core::{Error, RunContext};
use its_models::{
    PackagePin,
    ridge::{RidgeModel, RidgePlan, Solver, Standardize, Structure},
};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// 每个标定样本分别给出已知历史、独立动作及响应，不从留出监督反推动作。
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Calibration {
    #[serde(deserialize_with = "number::config::<_, Vec<[f64; 2]>>")]
    design: Vec<[f64; 2]>,
    #[serde(deserialize_with = "number::config::<_, Vec<f64>>")]
    labels: Vec<f64>,
}

fn columns() -> Vec<String> {
    vec!["history".into(), "candidate:action".into()]
}

fn structure() -> Structure {
    Structure {
        seq_len: 1,
        pred_len: 1,
        target_columns: vec!["history".into()],
        alpha: 1.,
        fit_intercept: false,
        solver: Solver::Svd,
    }
}

impl Calibration {
    pub(crate) fn check(&self, search: &Search, ctx: &RunContext) -> Result<(), Error> {
        search.check(ctx)?;
        search.indices(&columns(), &structure())?;
        if self.design.is_empty() {
            return Err(invalid("response.design", "标定输入不能为空"));
        }
        if self.labels.len() != self.design.len() {
            return Err(invalid("response.labels", "响应须与标定输入逐行对应"));
        }
        for (i, (row, label)) in self.design.iter().zip(&self.labels).enumerate() {
            if i.is_multiple_of(4096) {
                ctx.check()?;
            }
            if let Some(j) = row.iter().position(|v| !v.is_finite()) {
                return Err(invalid(
                    &format!("response.design[{i}][{j}]"),
                    "标定输入必须有限",
                ));
            }
            if !label.is_finite() {
                return Err(invalid(
                    &format!("response.labels[{i}]"),
                    "标定响应必须有限",
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn solve(
        &self,
        search: &Search,
        path: &Path,
        ctx: &RunContext,
        out: &mut Output,
    ) -> Result<(), Error> {
        let transform = Standardize {
            mean: vec![0.; 2],
            scale: vec![1.; 2],
            fit_range: [0, self.design.len()],
        }
        .into_fitted(ctx)?;
        let plan = RidgePlan::new(columns(), structure(), transform, ctx)?;
        plan.fit(self.design.as_flattened(), &self.labels, ctx)?
            .save_with_context(path, "response", ctx)?;
        let pin = PackagePin::capture(path, ctx)?;
        let package_sha256 = hex(pin.manifest);
        let reloaded = RidgeModel::load_pinned(path, &columns(), &structure(), pin, ctx)?;
        let report = search.run(&reloaded, ctx)?;
        out.search(&Receipt {
            package_sha256,
            report,
        })
    }
}

#[derive(Serialize)]
struct Receipt {
    package_sha256: String,
    #[serde(flatten)]
    report: super::SearchResult,
}
