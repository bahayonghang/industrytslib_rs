//! Ridge 的单源时序适配。窗口维序为样本、时间、通道，矩阵按行展平。

use std::collections::HashSet;

use its_core::Error;
use its_ml::ridge::{Matrix, Ridge};
use serde::{Deserialize, Serialize};

mod package;

pub const ID: &str = "MLTrainer:regressor:Ridge";

fn invalid(field: &str, reason: &str) -> Error {
    Error::new("invalid_ridge", field, ID, reason)
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Solver {
    Svd,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Structure {
    pub seq_len: usize,
    pub pred_len: usize,
    pub target_columns: Vec<String>,
    pub alpha: f64,
    pub fit_intercept: bool,
    pub solver: Solver,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Space {
    Raw,
    Standardized,
}

/// 按输入列顺序保存总体标准差，拟合区间为左闭右开行号。
#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Standardize {
    pub fit_range: [usize; 2],
    pub mean: Vec<f64>,
    pub scale: Vec<f64>,
}

impl Standardize {
    pub fn fit(rows: &[Vec<f64>], fit_range: [usize; 2]) -> Result<Self, Error> {
        let [start, end] = fit_range;
        let training = rows
            .get(start..end)
            .filter(|rows| !rows.is_empty())
            .ok_or_else(|| invalid("fit_range", "训练区为空或越界"))?;
        let width = training[0].len();
        let mut mean = vec![0.; width];
        let mut scale = vec![0.; width];
        for (i, row) in training.iter().enumerate() {
            if width == 0 || row.len() != width {
                return Err(invalid("columns", "训练区列数为空或不一致"));
            }
            for (j, &value) in row.iter().enumerate() {
                let delta = value - mean[j];
                mean[j] += delta / (i + 1) as f64;
                scale[j] += delta * (value - mean[j]);
            }
        }
        for s in &mut scale {
            *s = if *s == 0. {
                1.
            } else {
                (*s / training.len() as f64).sqrt()
            };
        }
        let transform = Self {
            fit_range,
            mean,
            scale,
        };
        transform.validate(width)?;
        Ok(transform)
    }

    fn validate(&self, width: usize) -> Result<(), Error> {
        if self.fit_range[0] >= self.fit_range[1] {
            return Err(invalid("fit_range", "拟合区间必须非空且有序"));
        }
        if self.mean.len() != width || !self.mean.iter().all(|v| v.is_finite()) {
            return Err(invalid("mean", "每个输入列需要一个有限均值"));
        }
        if self.scale.len() != width || !self.scale.iter().all(|v| v.is_finite() && *v > 0.) {
            return Err(invalid("scale", "每个输入列需要一个正有限缩放值"));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct RidgePlan {
    columns: Vec<String>,
    structure: Structure,
    transform: Standardize,
    targets: Vec<usize>,
}

impl RidgePlan {
    pub fn new(
        columns: Vec<String>,
        structure: Structure,
        transform: Standardize,
    ) -> Result<Self, Error> {
        for (field, names, steps) in [
            ("columns", &columns, structure.seq_len),
            (
                "target_columns",
                &structure.target_columns,
                structure.pred_len,
            ),
        ] {
            let mut seen = HashSet::new();
            if names.is_empty() || names.iter().any(|n| n.trim().is_empty() || !seen.insert(n)) {
                return Err(invalid(field, "列名不能为空或重复"));
            }
            if steps == 0 || steps.checked_mul(names.len()).is_none() {
                return Err(invalid(field, "窗口维度为空或溢出"));
            }
        }
        if !structure.alpha.is_finite() || structure.alpha < 0. {
            return Err(invalid("alpha", "正则系数必须是非负有限数"));
        }
        transform.validate(columns.len())?;
        let targets = structure
            .target_columns
            .iter()
            .map(|name| {
                columns
                    .iter()
                    .position(|column| column == name)
                    .ok_or_else(|| invalid("target_columns", "目标列缺少对应的训练区变换"))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            columns,
            structure,
            transform,
            targets,
        })
    }

    pub fn design(&self, windows: &[Vec<Vec<f64>>], space: Space) -> Result<Vec<f64>, Error> {
        self.flatten(windows, space, false)
    }

    pub fn labels(&self, targets: &[Vec<Vec<f64>>], space: Space) -> Result<Vec<f64>, Error> {
        self.flatten(targets, space, true)
    }

    fn flatten(
        &self,
        samples: &[Vec<Vec<f64>>],
        space: Space,
        labels: bool,
    ) -> Result<Vec<f64>, Error> {
        let (field, steps, channels) = if labels {
            ("targets", self.structure.pred_len, self.targets.len())
        } else {
            ("windows", self.structure.seq_len, self.columns.len())
        };
        let length = samples
            .first()
            .ok_or_else(|| invalid(field, "缺少样本"))?
            .len();
        if length < steps || (!labels && length != steps) {
            return Err(invalid(field, "时间步数与窗口定义不匹配"));
        }
        if samples
            .iter()
            .any(|sample| sample.len() != length || sample.iter().any(|row| row.len() != channels))
        {
            return Err(invalid(field, "样本时间步或通道数不一致"));
        }
        let mut flat = Vec::with_capacity(samples.len() * steps * channels);
        for sample in samples {
            // 标签可含历史，训练只截取末尾 pred_len 步；每步保持目标列顺序。
            for row in &sample[length - steps..] {
                for (i, &value) in row.iter().enumerate() {
                    let value = match space {
                        Space::Standardized => value,
                        Space::Raw => {
                            let j = if labels { self.targets[i] } else { i };
                            (value - self.transform.mean[j]) / self.transform.scale[j]
                        }
                    };
                    if !value.is_finite() {
                        return Err(invalid(field, "样本存在非有限值"));
                    }
                    flat.push(value);
                }
            }
        }
        Ok(flat)
    }

    fn input_size(&self) -> usize {
        self.structure.seq_len * self.columns.len()
    }

    fn output_size(&self) -> usize {
        self.structure.pred_len * self.targets.len()
    }

    /// 只用 design 和 labels 得到的标准化矩阵拟合，不接收测试窗口。
    pub fn fit(self, design: &[f64], labels: &[f64]) -> Result<RidgeModel, Error> {
        let regression = Ridge::fit(
            Matrix::new(design, self.input_size())?,
            Matrix::new(labels, self.output_size())?,
            self.structure.alpha,
            self.structure.fit_intercept,
        )?;
        Ok(RidgeModel {
            plan: self,
            regression,
        })
    }
}

#[derive(Debug)]
pub struct RidgeModel {
    plan: RidgePlan,
    regression: Ridge,
}

impl RidgeModel {
    pub fn plan(&self) -> &RidgePlan {
        &self.plan
    }

    pub fn coefficients(&self) -> &[Vec<f64>] {
        self.regression.coefficients()
    }

    pub fn intercept(&self) -> &[f64] {
        self.regression.intercept()
    }

    /// 由标准化后的行连续矩阵预测，输出仍在标准化空间。
    pub fn predict_standardized(&self, design: &[f64]) -> Result<Vec<f64>, Error> {
        self.regression
            .predict(Matrix::new(design, self.plan.input_size())?)
    }

    /// 输入原始窗口，按预测步、目标列输出原始单位的预测。
    pub fn predict(
        &self,
        columns: &[String],
        windows: &[Vec<Vec<f64>>],
    ) -> Result<Vec<f64>, Error> {
        if columns != self.plan.columns {
            return Err(invalid("columns", "输入列名或顺序与训练时不一致"));
        }
        let design = self.plan.design(windows, Space::Raw)?;
        self.predict_original_units(&design)
    }

    /// 特征已经标准化时不再二次缩放，只对目标做反变换。
    pub fn predict_original_units(&self, design: &[f64]) -> Result<Vec<f64>, Error> {
        let mut values = self.predict_standardized(design)?;
        for step in values.chunks_exact_mut(self.plan.targets.len()) {
            for (value, &j) in step.iter_mut().zip(&self.plan.targets) {
                *value = *value * self.plan.transform.scale[j] + self.plan.transform.mean[j];
                if !value.is_finite() {
                    return Err(invalid("prediction", "反变换结果超出有限数范围"));
                }
            }
        }
        Ok(values)
    }
}
