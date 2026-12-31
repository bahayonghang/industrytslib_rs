//! 经典线性、正则化、近邻、核回归与 `direct:external:pls` 的模型适配与推理包封装。
//! 注意：`direct:external:pls` 的便携包仅用于当次拟合管道的转换核验，不代表历史归档权重。

use std::path::Path;

use its_core::{Error, RunContext};
pub use its_ml::regression::{
    CvSplit, Fold, Gamma, KNeighbors, LinearRegression, Matrix, MedianImputer, Metrics,
    NeighborWeights, PlsModel, PlsSelection, RegularizedConfig, RegularizedModel, SummaryResult,
    Svr, SvrConfig, column_mean, column_std_pop, regression_metrics, select_pls_grid,
    summarize_control_windows,
};
use serde::{Deserialize, Serialize};

mod package;
pub mod reference;

pub const LINEAR_ID: &str = "MLTrainer:regressor:LinearRegression";
pub const LASSO_ID: &str = "MLTrainer:regressor:Lasso";
pub const ELASTIC_NET_ID: &str = "MLTrainer:regressor:ElasticNet";
pub const KNEIGHBORS_ID: &str = "MLTrainer:regressor:KNeighbors";
pub const SVR_ID: &str = "MLTrainer:regressor:SVR";
pub const PLS_ID: &str = "direct:external:pls";

pub(crate) fn reg_invalid(id: &str, field: &str, reason: impl Into<String>) -> Error {
    Error::new("invalid_regression", field, id, reason)
}

/// 单变量训练区标准化参数（总体标准差，近常量列取 1.0）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Standardize1D {
    pub fit_range: [usize; 2],
    pub mean: f64,
    pub scale: f64,
}

impl Standardize1D {
    pub fn fit(
        raw: &[f64],
        fit_range: [usize; 2],
        origin: &str,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        let [start, end] = fit_range;
        let slice = raw
            .get(start..end)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| reg_invalid(origin, "fit_range", "训练区为空或越界"))?;
        let mean = column_mean(slice.iter().copied(), origin, ctx)?;
        let n = slice.len() as f64;
        let roundoff = n * f64::EPSILON;
        let mut residual = 0.0;
        let mut squares = 0.0;
        for &v in slice {
            let d = v - mean;
            residual += d;
            squares += d * d;
        }
        let variance = (squares - residual * residual / n) / n;
        let bound = roundoff * variance + (roundoff * mean).powi(2);
        let scale = if variance.is_finite() && variance <= bound {
            1.0
        } else {
            variance.sqrt()
        };
        if !mean.is_finite() || !scale.is_finite() || scale <= 0.0 {
            return Err(reg_invalid(origin, "scale", "标准化参数无效"));
        }
        Ok(Self {
            fit_range,
            mean,
            scale,
        })
    }

    pub fn validate(&self, origin: &str) -> Result<(), Error> {
        if self.fit_range[0] >= self.fit_range[1]
            || !self.mean.is_finite()
            || !self.scale.is_finite()
            || self.scale <= 0.0
        {
            return Err(reg_invalid(origin, "standardize", "标准化快照无效"));
        }
        Ok(())
    }
}

/// 按 `regression.py::_windows` 构造行主序设计矩阵与标签矩阵。
/// `horizon == 2` 时特征为 `[z, 2*z, 7.0]`，目标为 `[z, 2*z]`；`horizon == 1` 时仅 `[z]`。
pub fn build_windows(
    raw: &[f64],
    starts: &[usize],
    history: usize,
    horizon: usize,
    mean: f64,
    scale: f64,
) -> Result<(Vec<f64>, usize, Vec<f64>, usize), Error> {
    if history == 0 || (horizon != 1 && horizon != 2) || starts.is_empty() {
        return Err(reg_invalid("windows", "shape", "窗口参数无效"));
    }
    let z: Vec<f64> = raw.iter().map(|&v| (v - mean) / scale).collect();
    let feat_per_step = if horizon == 2 { 3 } else { 1 };
    let tgt_per_step = if horizon == 2 { 2 } else { 1 };
    let x_cols = history * feat_per_step;
    let y_cols = horizon * tgt_per_step;
    let mut x = Vec::with_capacity(starts.len() * x_cols);
    let mut y = Vec::with_capacity(starts.len() * y_cols);

    for &s in starts {
        if s < history || s + horizon > z.len() {
            return Err(reg_invalid("windows", "split", "窗口索引越界"));
        }
        for t in (s - history)..s {
            let val = z[t];
            if horizon == 2 {
                x.push(val);
                x.push(2.0 * val);
                x.push(7.0);
            } else {
                x.push(val);
            }
        }
        for t in s..(s + horizon) {
            let val = z[t];
            if horizon == 2 {
                y.push(val);
                y.push(2.0 * val);
            } else {
                y.push(val);
            }
        }
    }
    Ok((x, x_cols, y, y_cols))
}

pub fn restore_values(values: &[f64], horizon: usize, mean: f64, scale: f64) -> Vec<f64> {
    if horizon == 2 {
        values
            .iter()
            .enumerate()
            .map(|(i, &v)| v * scale + mean * if i % 2 == 0 { 1.0 } else { 2.0 })
            .collect()
    } else {
        values.iter().map(|&v| v * scale + mean).collect()
    }
}

// --- LinearRegression ---

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearStructure {
    pub seq_len: usize,
    pub pred_len: usize,
    pub target_columns: Vec<String>,
    pub fit_intercept: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LinearWeights {
    coefficients: Vec<Vec<f64>>,
    intercept: Vec<f64>,
    rank: usize,
    singular: Vec<f64>,
}

#[derive(Debug)]
pub struct LinearRegressionModel {
    pub columns: Vec<String>,
    pub structure: LinearStructure,
    pub standardize: Standardize1D,
    pub model: LinearRegression,
}

impl LinearRegressionModel {
    pub fn save(&self, dir: &Path, package_id: &str) -> Result<(), Error> {
        let weights = LinearWeights {
            coefficients: self.model.coefficients().to_vec(),
            intercept: self.model.intercept().to_vec(),
            rank: self.model.rank(),
            singular: self.model.singular().to_vec(),
        };
        package::save_bundle(
            dir,
            package_id,
            LINEAR_ID,
            "regressor",
            &self.columns,
            &self.structure,
            Some(("standardize", &self.standardize)),
            &weights,
        )
    }

    pub fn load(
        dir: &Path,
        columns: Vec<String>,
        expected: &LinearStructure,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        let (cols, structure, standardize, weights): (
            _,
            LinearStructure,
            Option<Standardize1D>,
            LinearWeights,
        ) = package::load_bundle(
            dir,
            LINEAR_ID,
            "regressor",
            &columns,
            expected,
            Some("standardize"),
            ctx,
        )?;
        let standardize =
            standardize.ok_or_else(|| reg_invalid(LINEAR_ID, "transform", "缺少标准化文件"))?;
        standardize.validate(LINEAR_ID)?;
        let model = LinearRegression::from_parts(
            weights.coefficients,
            weights.intercept,
            weights.rank,
            weights.singular,
            ctx,
        )?;
        Ok(Self {
            columns: cols,
            structure,
            standardize,
            model,
        })
    }
}

// --- Regularized (Lasso / ElasticNet) ---

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegularizedStructure {
    pub seq_len: usize,
    pub pred_len: usize,
    pub target_columns: Vec<String>,
    pub fit_intercept: bool,
    pub alpha: f64,
    pub l1_ratio: f64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RegularizedWeights {
    coefficients: Vec<f64>,
    intercept: f64,
    alpha: f64,
    l1_ratio: f64,
}

#[derive(Debug)]
pub struct RegularizedRegressionModel {
    pub id: &'static str,
    pub columns: Vec<String>,
    pub structure: RegularizedStructure,
    pub model: RegularizedModel,
}

impl RegularizedRegressionModel {
    pub fn save(&self, dir: &Path, package_id: &str) -> Result<(), Error> {
        let weights = RegularizedWeights {
            coefficients: self.model.coefficients().to_vec(),
            intercept: self.model.intercept(),
            alpha: self.model.alpha(),
            l1_ratio: self.model.l1_ratio(),
        };
        package::save_bundle(
            dir,
            package_id,
            self.id,
            "regressor",
            &self.columns,
            &self.structure,
            None::<(&str, &Standardize1D)>,
            &weights,
        )
    }

    pub fn load(
        dir: &Path,
        id: &'static str,
        columns: Vec<String>,
        expected: &RegularizedStructure,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        let (cols, structure, _, weights): (
            _,
            RegularizedStructure,
            Option<()>,
            RegularizedWeights,
        ) = package::load_bundle(dir, id, "regressor", &columns, expected, None, ctx)?;
        let model = RegularizedModel::from_parts(
            weights.coefficients,
            weights.intercept,
            weights.alpha,
            weights.l1_ratio,
            ctx,
        )?;
        Ok(Self {
            id,
            columns: cols,
            structure,
            model,
        })
    }
}

// --- KNeighbors ---

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WeightsKind {
    Uniform,
    Distance,
}

impl From<WeightsKind> for NeighborWeights {
    fn from(value: WeightsKind) -> Self {
        match value {
            WeightsKind::Uniform => Self::Uniform,
            WeightsKind::Distance => Self::Distance,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KNeighborsStructure {
    pub seq_len: usize,
    pub pred_len: usize,
    pub target_columns: Vec<String>,
    pub n_neighbors: usize,
    pub weights: WeightsKind,
    pub p: u32,
    pub standardized: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct KNeighborsWeights {
    fit_x: Vec<f64>,
    fit_y: Vec<f64>,
    rows: usize,
    features: usize,
    outputs: usize,
}

#[derive(Debug)]
pub struct KNeighborsModel {
    pub columns: Vec<String>,
    pub structure: KNeighborsStructure,
    pub standardize: Option<Standardize1D>,
    pub model: KNeighbors,
}

impl KNeighborsModel {
    pub fn save(&self, dir: &Path, package_id: &str) -> Result<(), Error> {
        let weights = KNeighborsWeights {
            fit_x: self.model.fit_x().to_vec(),
            fit_y: self.model.fit_y().to_vec(),
            rows: self.model.rows(),
            features: self.model.features(),
            outputs: self.model.outputs(),
        };
        if let Some(std) = &self.standardize {
            package::save_bundle(
                dir,
                package_id,
                KNEIGHBORS_ID,
                "regressor",
                &self.columns,
                &self.structure,
                Some(("standardize", std)),
                &weights,
            )
        } else {
            package::save_bundle(
                dir,
                package_id,
                KNEIGHBORS_ID,
                "regressor",
                &self.columns,
                &self.structure,
                None::<(&str, &Standardize1D)>,
                &weights,
            )
        }
    }

    pub fn load(
        dir: &Path,
        columns: Vec<String>,
        expected: &KNeighborsStructure,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        let transform_name = if expected.standardized {
            Some("standardize")
        } else {
            None
        };
        let (cols, structure, standardize, weights): (
            _,
            KNeighborsStructure,
            Option<Standardize1D>,
            KNeighborsWeights,
        ) = package::load_bundle(
            dir,
            KNEIGHBORS_ID,
            "regressor",
            &columns,
            expected,
            transform_name,
            ctx,
        )?;
        if let Some(std) = &standardize {
            std.validate(KNEIGHBORS_ID)?;
        }
        let model = KNeighbors::from_parts(
            weights.fit_x,
            weights.fit_y,
            weights.rows,
            weights.features,
            weights.outputs,
            structure.n_neighbors,
            structure.weights.into(),
            ctx,
        )?;
        Ok(Self {
            columns: cols,
            structure,
            standardize,
            model,
        })
    }
}

// --- SVR ---

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SvrStructure {
    pub seq_len: usize,
    pub pred_len: usize,
    pub target_columns: Vec<String>,
    pub c: f64,
    pub epsilon: f64,
    pub gamma: f64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SvrWeights {
    support: Vec<usize>,
    support_vectors: Vec<Vec<f64>>,
    dual_coefficients: Vec<f64>,
    intercept: f64,
}

#[derive(Debug)]
pub struct SvrModel {
    pub columns: Vec<String>,
    pub structure: SvrStructure,
    pub standardize: Standardize1D,
    pub model: Svr,
}

impl SvrModel {
    pub fn save(&self, dir: &Path, package_id: &str) -> Result<(), Error> {
        let weights = SvrWeights {
            support: self.model.support().to_vec(),
            support_vectors: self.model.support_vectors().to_vec(),
            dual_coefficients: self.model.dual_coefficients().to_vec(),
            intercept: self.model.intercept(),
        };
        package::save_bundle(
            dir,
            package_id,
            SVR_ID,
            "regressor",
            &self.columns,
            &self.structure,
            Some(("standardize", &self.standardize)),
            &weights,
        )
    }

    pub fn load(
        dir: &Path,
        columns: Vec<String>,
        expected: &SvrStructure,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        let (cols, structure, standardize, weights): (
            _,
            SvrStructure,
            Option<Standardize1D>,
            SvrWeights,
        ) = package::load_bundle(
            dir,
            SVR_ID,
            "regressor",
            &columns,
            expected,
            Some("standardize"),
            ctx,
        )?;
        let standardize =
            standardize.ok_or_else(|| reg_invalid(SVR_ID, "transform", "缺少标准化文件"))?;
        standardize.validate(SVR_ID)?;
        let model = Svr::from_parts(
            structure.gamma,
            structure.epsilon,
            weights.support,
            weights.support_vectors,
            weights.dual_coefficients,
            weights.intercept,
            ctx,
        )?;
        Ok(Self {
            columns: cols,
            structure,
            standardize,
            model,
        })
    }
}

// --- PLS (当次拟合管道的便携转换，不代表历史归档权重) ---

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlsStructure {
    pub history: usize,
    pub window: usize,
    pub channel_lags: Vec<usize>,
    pub components: usize,
    pub scale: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlsImputerSnapshot {
    medians: Vec<f32>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlsWeights {
    x_mean: Vec<f64>,
    x_std: Vec<f64>,
    y_mean: Vec<f64>,
    y_std: Vec<f64>,
    coefficients: Vec<Vec<f64>>,
    intercept: Vec<f64>,
}

#[derive(Debug)]
pub struct PlsPipelineModel {
    pub columns: Vec<String>,
    pub structure: PlsStructure,
    pub imputer: MedianImputer,
    pub model: PlsModel,
}

impl PlsPipelineModel {
    pub fn save(&self, dir: &Path, package_id: &str) -> Result<(), Error> {
        let imputer = PlsImputerSnapshot {
            medians: self.imputer.medians().to_vec(),
        };
        let weights = PlsWeights {
            x_mean: self.model.x_mean().to_vec(),
            x_std: self.model.x_std().to_vec(),
            y_mean: self.model.y_mean().to_vec(),
            y_std: self.model.y_std().to_vec(),
            coefficients: self.model.coefficients().to_vec(),
            intercept: self.model.intercept().to_vec(),
        };
        package::save_bundle(
            dir,
            package_id,
            PLS_ID,
            "external",
            &self.columns,
            &self.structure,
            Some(("imputer", &imputer)),
            &weights,
        )
    }

    pub fn load(
        dir: &Path,
        columns: Vec<String>,
        expected: &PlsStructure,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        let (cols, structure, imputer_snap, weights): (
            _,
            PlsStructure,
            Option<PlsImputerSnapshot>,
            PlsWeights,
        ) = package::load_bundle(
            dir,
            PLS_ID,
            "external",
            &columns,
            expected,
            Some("imputer"),
            ctx,
        )?;
        let imputer_snap =
            imputer_snap.ok_or_else(|| reg_invalid(PLS_ID, "transform", "缺少填补器文件"))?;
        let imputer = MedianImputer::from_medians(imputer_snap.medians, ctx)?;
        let model = PlsModel::from_parts(
            weights.x_mean,
            weights.x_std,
            weights.y_mean,
            weights.y_std,
            structure.components,
            weights.coefficients,
            weights.intercept,
            ctx,
        )?;
        Ok(Self {
            columns: cols,
            structure,
            imputer,
            model,
        })
    }
}
