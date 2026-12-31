//! 四个集成回归规范 ID 的时序适配、原生包导出/重载及受检导入接口。

use its_core::{Error, RunContext};
pub use its_ml::ensemble::{
    BinMapper, BoostingTrace, ClassicNode, ClassicTree, ClassicTreeTrace, Forest, ForestKind,
    ForestParams, ForestTrace, GradientBoosting, GradientBoostingParams, HistGradientBoosting,
    HistNode, HistParams, HistTrace, HistTree, HistTreeTrace,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

mod package;
pub mod reference;
#[cfg(test)]
mod tests;

pub const EXTRA_TREES_ID: &str = "MLTrainer:regressor:ExtraTrees";
pub const RANDOM_FOREST_ID: &str = "MLTrainer:regressor:RandomForest";
pub const GRADIENT_BOOSTING_ID: &str = "MLTrainer:regressor:GradientBoosting";
pub const HIST_GRADIENT_BOOSTING_ID: &str = "MLTrainer:regressor:HistGradientBoosting";

pub const IMPLEMENTATION_VERSION: &str = "1";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnsembleKind {
    ExtraTrees,
    RandomForest,
    GradientBoosting,
    HistGradientBoosting,
}

impl EnsembleKind {
    pub fn from_id(id: &str) -> Result<Self, Error> {
        match id {
            EXTRA_TREES_ID => Ok(Self::ExtraTrees),
            RANDOM_FOREST_ID => Ok(Self::RandomForest),
            GRADIENT_BOOSTING_ID => Ok(Self::GradientBoosting),
            HIST_GRADIENT_BOOSTING_ID => Ok(Self::HistGradientBoosting),
            _ => Err(invalid("id", "未知的集成回归规范 ID")),
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Self::ExtraTrees => EXTRA_TREES_ID,
            Self::RandomForest => RANDOM_FOREST_ID,
            Self::GradientBoosting => GRADIENT_BOOSTING_ID,
            Self::HistGradientBoosting => HIST_GRADIENT_BOOSTING_ID,
        }
    }
}

pub(crate) fn invalid(field: &str, reason: impl Into<String>) -> Error {
    Error::new("invalid_ensemble", field, "ensemble", reason)
}

/// 校核待转换源文件的 SHA-256（例如离线导入冻结合成 `seed_17` joblib 前）。
pub fn verify_source_sha256(bytes: &[u8], expected_hex: &str) -> Result<(), Error> {
    if expected_hex.len() != 64 || !expected_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(invalid("source_sha256", "需要 64 位十六进制 SHA-256 摘要"));
    }
    let digest = Sha256::digest(bytes);
    for (i, &byte) in digest.iter().enumerate() {
        if u8::from_str_radix(&expected_hex[2 * i..2 * i + 2], 16) != Ok(byte) {
            return Err(invalid("source_sha256", "源文件 SHA-256 与冻结值不符"));
        }
    }
    Ok(())
}

/// 与 `sklearn.preprocessing.StandardScaler` 一致的总体均值/标准差（近常量列取 1）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Standardize {
    pub fit_range: [usize; 2],
    pub mean: Vec<f64>,
    pub scale: Vec<f64>,
}

impl Standardize {
    pub fn fit_1d(values: &[f64], fit_range: [usize; 2], ctx: &RunContext) -> Result<Self, Error> {
        ctx.check()?;
        let [start, end] = fit_range;
        let slice = values
            .get(start..end)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| invalid("fit_range", "拟合区间为空或越界"))?;
        let n = slice.len() as f64;
        let mut sum = 0.0;
        let mut corr = 0.0;
        for &v in slice {
            if !v.is_finite() {
                return Err(invalid("values", "标准化训练区存在非有限值"));
            }
            let next = sum + v;
            corr += if sum.abs() >= v.abs() {
                (sum - next) + v
            } else {
                (v - next) + sum
            };
            sum = next;
        }
        let mean = sum / n;
        let mean = mean + ((-mean).mul_add(n, sum) + corr) / n;
        let mut squares = 0.0;
        let mut sq_corr = 0.0;
        for &v in slice {
            let d = v - mean;
            let sq = d * d;
            let next = squares + sq;
            sq_corr += if squares.abs() >= sq.abs() {
                (squares - next) + sq
            } else {
                (sq - next) + squares
            };
            squares = next;
        }
        let var = (squares + sq_corr) / n;
        let roundoff = n * f64::EPSILON;
        let bound = roundoff * var + (roundoff * mean).powi(2);
        let scale = if var.is_finite() && var <= bound {
            1.0
        } else {
            var.sqrt()
        };
        Ok(Self {
            fit_range,
            mean: vec![mean],
            scale: vec![scale],
        })
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.fit_range[0] >= self.fit_range[1] {
            return Err(invalid("fit_range", "拟合区间必须非空且有序"));
        }
        if self.mean.is_empty() || self.mean.len() != self.scale.len() {
            return Err(invalid("scale", "mean 与 scale 维度必须非空且一致"));
        }
        if self.mean.iter().any(|v| !v.is_finite())
            || self.scale.iter().any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(invalid("scale", "标准化参数必须有限且 scale > 0"));
        }
        Ok(())
    }

    pub fn transform_1d(&self, values: &[f64]) -> Result<Vec<f64>, Error> {
        self.validate()?;
        if self.mean.len() != 1 {
            return Err(invalid("mean", "单通道标准化参数长度须为 1"));
        }
        Ok(values
            .iter()
            .map(|&v| (v - self.mean[0]) / self.scale[0])
            .collect())
    }

    pub fn inverse_1d(&self, values: &[f64]) -> Result<Vec<f64>, Error> {
        self.validate()?;
        if self.mean.len() != 1 {
            return Err(invalid("mean", "单通道标准化参数长度须为 1"));
        }
        Ok(values
            .iter()
            .map(|&v| v * self.scale[0] + self.mean[0])
            .collect())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TransformSpec {
    None,
    Standardize(Standardize),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Structure {
    pub kind: EnsembleKind,
    pub seq_len: usize,
    pub pred_len: usize,
    pub target_columns: Vec<String>,
    pub n_features: usize,
    pub n_outputs: usize,
    pub random_state: u32,
    pub max_depth: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_estimators: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_features: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iter: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub learning_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_samples_leaf: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bins: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub categorical_features: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub early_stopping: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_iter_no_change: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tol: Option<f64>,
}

impl Structure {
    pub fn validate(&self, columns: &[String]) -> Result<(), Error> {
        if columns.is_empty() || columns.iter().any(|c| c.trim().is_empty()) {
            return Err(invalid("columns", "输入列不能为空"));
        }
        if self.seq_len == 0 || self.pred_len == 0 || self.n_features == 0 || self.n_outputs == 0 {
            return Err(invalid("shape", "模型维度必须为正整数"));
        }
        if self.target_columns.is_empty() {
            return Err(invalid("target_columns", "目标列不能为空"));
        }
        match self.kind {
            EnsembleKind::ExtraTrees | EnsembleKind::RandomForest => {
                let n = self
                    .n_estimators
                    .ok_or_else(|| invalid("n_estimators", "缺少 n_estimators"))?;
                let mf = self
                    .max_features
                    .ok_or_else(|| invalid("max_features", "缺少 max_features"))?;
                if n == 0 || mf == 0 || self.bootstrap.is_none() {
                    return Err(invalid("parameters", "森林结构参数非法"));
                }
            }
            EnsembleKind::GradientBoosting => {
                let n = self
                    .n_estimators
                    .ok_or_else(|| invalid("n_estimators", "缺少 n_estimators"))?;
                let mf = self
                    .max_features
                    .ok_or_else(|| invalid("max_features", "缺少 max_features"))?;
                let lr = self
                    .learning_rate
                    .ok_or_else(|| invalid("learning_rate", "缺少 learning_rate"))?;
                if n == 0 || mf == 0 || !lr.is_finite() || lr <= 0.0 {
                    return Err(invalid("parameters", "GradientBoosting 结构参数非法"));
                }
            }
            EnsembleKind::HistGradientBoosting => {
                let mi = self
                    .max_iter
                    .ok_or_else(|| invalid("max_iter", "缺少 max_iter"))?;
                let lr = self
                    .learning_rate
                    .ok_or_else(|| invalid("learning_rate", "缺少 learning_rate"))?;
                let msl = self
                    .min_samples_leaf
                    .ok_or_else(|| invalid("min_samples_leaf", "缺少 min_samples_leaf"))?;
                let mb = self
                    .max_bins
                    .ok_or_else(|| invalid("max_bins", "缺少 max_bins"))?;
                if mi == 0
                    || msl == 0
                    || !(2..=255).contains(&mb)
                    || !lr.is_finite()
                    || lr <= 0.0
                    || self.early_stopping.is_none()
                {
                    return Err(invalid("parameters", "HistGradientBoosting 结构参数非法"));
                }
            }
        }
        Ok(())
    }

    pub fn forest_params(&self) -> Result<ForestParams, Error> {
        let kind = match self.kind {
            EnsembleKind::ExtraTrees => ForestKind::ExtraTrees,
            EnsembleKind::RandomForest => ForestKind::RandomForest,
            _ => return Err(invalid("kind", "不是森林模型")),
        };
        Ok(ForestParams {
            kind,
            n_estimators: self
                .n_estimators
                .ok_or_else(|| invalid("n_estimators", "缺失"))?,
            max_depth: self.max_depth,
            max_features: self
                .max_features
                .ok_or_else(|| invalid("max_features", "缺失"))?,
            bootstrap: self.bootstrap.ok_or_else(|| invalid("bootstrap", "缺失"))?,
            random_state: self.random_state,
        })
    }

    pub fn boosting_params(&self) -> Result<GradientBoostingParams, Error> {
        if self.kind != EnsembleKind::GradientBoosting {
            return Err(invalid("kind", "不是 GradientBoosting 模型"));
        }
        Ok(GradientBoostingParams {
            n_estimators: self
                .n_estimators
                .ok_or_else(|| invalid("n_estimators", "缺失"))?,
            learning_rate: self
                .learning_rate
                .ok_or_else(|| invalid("learning_rate", "缺失"))?,
            max_depth: self.max_depth,
            max_features: self
                .max_features
                .ok_or_else(|| invalid("max_features", "缺失"))?,
            random_state: self.random_state,
        })
    }

    pub fn hist_params(&self) -> Result<HistParams, Error> {
        if self.kind != EnsembleKind::HistGradientBoosting {
            return Err(invalid("kind", "不是 HistGradientBoosting 模型"));
        }
        Ok(HistParams {
            max_iter: self.max_iter.ok_or_else(|| invalid("max_iter", "缺失"))?,
            learning_rate: self
                .learning_rate
                .ok_or_else(|| invalid("learning_rate", "缺失"))?,
            max_depth: self.max_depth,
            min_samples_leaf: self
                .min_samples_leaf
                .ok_or_else(|| invalid("min_samples_leaf", "缺失"))?,
            max_bins: self.max_bins.ok_or_else(|| invalid("max_bins", "缺失"))?,
            categorical_features: self.categorical_features.clone().unwrap_or_default(),
            early_stopping: self
                .early_stopping
                .ok_or_else(|| invalid("early_stopping", "缺失"))?,
            n_iter_no_change: self.n_iter_no_change.unwrap_or(10),
            tol: self.tol.unwrap_or(1e-7),
            random_state: self.random_state,
        })
    }
}

#[derive(Debug)]
pub enum NativeEnsemble {
    Forest(Forest),
    GradientBoosting(GradientBoosting),
    HistGradientBoosting(Box<HistGradientBoosting>),
}

#[derive(Debug)]
pub struct EnsembleModel {
    columns: Vec<String>,
    structure: Structure,
    transform: TransformSpec,
    inner: NativeEnsemble,
}

/// 供离线 joblib 转换脚本使用的结构化经典树载荷。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClassicTreePayload {
    pub nodes: Vec<ClassicNodePayload>,
    pub thresholds: Vec<Option<f64>>,
    pub values: Vec<Vec<f64>>,
    pub node_weights: Vec<f64>,
    #[serde(default)]
    pub candidate_features: Vec<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_thresholds: Option<Vec<Vec<f64>>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClassicNodePayload {
    pub feature: i64,
    pub left: i64,
    pub right: i64,
    pub count: usize,
    pub missing_left: bool,
    pub missing_only: bool,
}

/// 供离线 joblib 转换脚本使用的结构化直方图树载荷。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HistTreePayload {
    pub nodes: Vec<HistNodePayload>,
    pub thresholds: Vec<Option<f64>>,
    pub values: Vec<f64>,
    #[serde(default)]
    pub left_cat_bitsets: Vec<[u32; 8]>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HistNodePayload {
    pub feature: i64,
    pub left: i64,
    pub right: i64,
    pub count: usize,
    pub missing_left: bool,
    pub missing_only: bool,
    pub bin_threshold: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bitset_idx: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BinMapperPayload {
    pub n_features: usize,
    pub max_bins: usize,
    pub missing_bin: u8,
    pub categorical_features: Vec<usize>,
    pub feature_order: Vec<usize>,
    pub is_categorical_remapped: Vec<bool>,
    pub categories: Vec<Vec<f64>>,
    pub bin_thresholds: Vec<Vec<f64>>,
    pub n_bins_non_missing: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model_kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelPayload {
    Forest {
        trees: Vec<ClassicTreePayload>,
        tree_seeds: Vec<u32>,
        splitter_seeds: Vec<u32>,
        sample_indices: Vec<Vec<usize>>,
    },
    GradientBoosting {
        initial: f64,
        trees: Vec<ClassicTreePayload>,
        splitter_seeds: Vec<u32>,
        train_score: Vec<f64>,
    },
    HistGradientBoosting {
        bin_seed: u64,
        mapper: BinMapperPayload,
        initial: f64,
        trees: Vec<HistTreePayload>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        train_score: Option<Vec<f64>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        validation_score: Option<Vec<f64>>,
    },
}

impl EnsembleModel {
    pub fn from_native(
        columns: Vec<String>,
        structure: Structure,
        transform: TransformSpec,
        inner: NativeEnsemble,
    ) -> Result<Self, Error> {
        structure.validate(&columns)?;
        if let TransformSpec::Standardize(stdz) = &transform {
            stdz.validate()?;
        }
        Ok(Self {
            columns,
            structure,
            transform,
            inner,
        })
    }

    /// 先校验冻结合成 joblib 的 SHA-256，再由已离线转换的结构化载荷构造模型。
    pub fn from_verified_import(
        source_bytes: &[u8],
        expected_sha256: &str,
        columns: Vec<String>,
        structure: Structure,
        transform: TransformSpec,
        payload: ModelPayload,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        verify_source_sha256(source_bytes, expected_sha256)?;
        structure.validate(&columns)?;
        if let TransformSpec::Standardize(stdz) = &transform {
            stdz.validate()?;
        }
        let inner = package::build_native(&structure, payload, ctx)?;
        Ok(Self {
            columns,
            structure,
            transform,
            inner,
        })
    }

    pub fn columns(&self) -> &[String] {
        &self.columns
    }

    pub fn structure(&self) -> &Structure {
        &self.structure
    }

    pub fn transform(&self) -> &TransformSpec {
        &self.transform
    }

    pub fn inner(&self) -> &NativeEnsemble {
        &self.inner
    }

    /// 返回按样本排列的二维预测矩阵（单输出时每行长度为 1）。
    pub fn predict_matrix(
        &self,
        design: &[f64],
        rows: usize,
        ctx: &RunContext,
    ) -> Result<Vec<Vec<f64>>, Error> {
        match &self.inner {
            NativeEnsemble::Forest(m) => m.predict(design, rows, ctx),
            NativeEnsemble::GradientBoosting(m) => Ok(m
                .predict(design, rows, ctx)?
                .into_iter()
                .map(|v| vec![v])
                .collect()),
            NativeEnsemble::HistGradientBoosting(m) => Ok(m
                .predict(design, rows, ctx)?
                .into_iter()
                .map(|v| vec![v])
                .collect()),
        }
    }
}
