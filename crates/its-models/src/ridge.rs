//! Ridge 的单源时序适配。窗口维序为样本、时间、通道，矩阵按行展平。

use its_core::{Error, MemoryPermit, RunContext};
pub use its_ml::ridge::{Matrix, Values};
use its_ml::ridge::{Ridge, column_mean};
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

/// 按输入列顺序保存总体标准差（近常量列取 1），拟合区间为左闭右开行号。
#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Standardize {
    pub fit_range: [usize; 2],
    pub mean: Vec<f64>,
    pub scale: Vec<f64>,
}

/// 标准化参数与其底层分配共同持有，仅可借用。
#[derive(Debug)]
pub struct FittedStandardize {
    params: Standardize,
    _permit: MemoryPermit,
}

impl std::ops::Deref for FittedStandardize {
    type Target = Standardize;

    fn deref(&self) -> &Standardize {
        &self.params
    }
}

fn overflow() -> Error {
    invalid("shape", "工作区字节数溢出")
}

impl Standardize {
    pub fn into_fitted(self, ctx: &RunContext) -> Result<FittedStandardize, Error> {
        self.fitted(ctx, |n| ctx.reserve(n))
    }

    fn fitted(
        self,
        ctx: &RunContext,
        reserve: impl FnOnce(usize) -> Result<MemoryPermit, Error>,
    ) -> Result<FittedStandardize, Error> {
        let bytes = self
            .mean
            .capacity()
            .checked_add(self.scale.capacity())
            .and_then(|n| n.checked_mul(size_of::<f64>()))
            .ok_or_else(overflow)?;
        let permit = reserve(bytes)?;
        self.validate(ctx)?;
        Ok(FittedStandardize {
            params: self,
            _permit: permit,
        })
    }

    pub fn fit(
        rows: &[Vec<f64>],
        fit_range: [usize; 2],
        ctx: &RunContext,
    ) -> Result<FittedStandardize, Error> {
        ctx.check()?;
        let [start, end] = fit_range;
        let training = rows
            .get(start..end)
            .filter(|rows| !rows.is_empty())
            .ok_or_else(|| invalid("fit_range", "训练区为空或越界"))?;
        let width = training[0].len();
        for block in training.chunks(4096) {
            ctx.check()?;
            if width == 0 || block.iter().any(|row| row.len() != width) {
                return Err(invalid("columns", "训练区列数为空或不一致"));
            }
        }
        let permit = ctx.reserve(
            width
                .checked_mul(2 * size_of::<f64>())
                .ok_or_else(overflow)?,
        )?;
        let mut mean = Vec::with_capacity(width);
        let mut scale = Vec::with_capacity(width);
        let n = training.len() as f64;
        let roundoff = n * f64::EPSILON;
        for j in 0..width {
            let column = training.iter().map(|row| row[j]);
            let center = column_mean(column.clone(), ctx)?;
            let mut residual = 0.;
            let mut squares = 0.;
            for (i, value) in column.enumerate() {
                if i.is_multiple_of(4096) {
                    ctx.check()?;
                }
                let delta = value - center;
                residual += delta;
                squares += delta * delta;
            }
            // 均值舍入使离差和不再为零，按 StandardScaler 的两遍算法修正总体方差。
            let variance = (squares - residual * residual / n) / n;
            let bound = roundoff * variance + (roundoff * center).powi(2);
            mean.push(center);
            scale.push(if variance.is_finite() && variance <= bound {
                1.
            } else {
                variance.sqrt()
            });
        }
        let transform = Self {
            fit_range,
            mean,
            scale,
        };
        transform.validate(ctx)?;
        Ok(FittedStandardize {
            params: transform,
            _permit: permit,
        })
    }

    fn validate(&self, ctx: &RunContext) -> Result<(), Error> {
        if self.fit_range[0] >= self.fit_range[1] {
            return Err(invalid("fit_range", "拟合区间必须非空且有序"));
        }
        if self.scale.len() != self.mean.len() {
            return Err(invalid("scale", "每个输入列需要一个正有限缩放值"));
        }
        for (i, (mean, scale)) in self.mean.iter().zip(&self.scale).enumerate() {
            if i.is_multiple_of(4096) {
                ctx.check()?;
            }
            if !mean.is_finite() {
                return Err(invalid("mean", "每个输入列需要一个有限均值"));
            }
            if !scale.is_finite() || *scale <= 0. {
                return Err(invalid("scale", "每个输入列需要一个正有限缩放值"));
            }
        }
        ctx.check()
    }
}

impl Structure {
    // 训练和读包都先按调用方声明的列序建立索引。包内列序和结构必须完全相同才能接管它。
    fn target_index(
        &self,
        columns: &[String],
        ctx: &RunContext,
    ) -> Result<(Vec<usize>, MemoryPermit), Error> {
        let sorted = |field: &str, names: &[String], steps: usize| -> Result<Vec<usize>, Error> {
            ctx.check()?;
            let mut order: Vec<_> = (0..names.len()).collect();
            order.sort_unstable_by_key(|&i| &names[i]);
            if names.is_empty()
                || names.iter().any(|n| n.trim().is_empty())
                || order.windows(2).any(|w| names[w[0]] == names[w[1]])
            {
                return Err(invalid(field, "列名不能为空或重复"));
            }
            if steps == 0
                || steps
                    .checked_mul(names.len())
                    .is_none_or(|n| std::alloc::Layout::array::<f64>(n).is_err())
            {
                return Err(invalid(field, "窗口维度为空或溢出"));
            }
            Ok(order)
        };
        let _scratch = ctx.reserve(columns.len() * size_of::<usize>())?;
        let order = sorted("columns", columns, self.seq_len)?;
        let permit = ctx.reserve(self.target_columns.len() * size_of::<usize>())?;
        let mut targets = sorted("target_columns", &self.target_columns, self.pred_len)?;
        if !self.alpha.is_finite() || self.alpha < 0. {
            return Err(invalid("alpha", "正则系数必须是非负有限数"));
        }
        // 去重完成后复用目标轴的排序空间，按原声明顺序记录对应的输入列号。
        for (index, name) in targets.iter_mut().zip(&self.target_columns) {
            ctx.check()?;
            let position = order
                .binary_search_by(|&i| columns[i].cmp(name))
                .map_err(|_| invalid("target_columns", "目标列缺少对应的训练区变换"))?;
            *index = order[position];
        }
        ctx.check()?;
        Ok((targets, permit))
    }
}

#[derive(Debug)]
pub struct RidgePlan {
    columns: Vec<String>,
    structure: Structure,
    transform: FittedStandardize,
    targets: Vec<usize>,
    _columns: MemoryPermit,
    _permit: MemoryPermit,
}

impl RidgePlan {
    pub fn columns(&self) -> &[String] {
        &self.columns
    }

    pub fn structure(&self) -> &Structure {
        &self.structure
    }

    pub fn new(
        columns: Vec<String>,
        structure: Structure,
        transform: FittedStandardize,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        let index = structure.target_index(&columns, ctx)?;
        Self::build(
            columns,
            structure,
            transform,
            index,
            ctx,
            |names, targets| {
                let mut total = ctx.reserve(names.checked_add(targets).ok_or_else(overflow)?)?;
                Ok((total.split_off(names)?, total))
            },
        )
    }

    /// 接管输入列、目标列和标准化快照的许可，按实际容量补足索引与排序工作区。
    pub fn from_snapshot(
        (columns, column_permit): (Vec<String>, MemoryPermit),
        (structure, target_permit): (Structure, MemoryPermit),
        (transform, transform_permit): (Standardize, MemoryPermit),
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        let transform = transform.fitted(ctx, |n| ctx.resize(transform_permit, n))?;
        let index = structure.target_index(&columns, ctx)?;
        Self::build(
            columns,
            structure,
            transform,
            index,
            ctx,
            |names, targets| {
                Ok((
                    ctx.resize(column_permit, names)?,
                    ctx.resize(target_permit, targets)?,
                ))
            },
        )
    }

    fn build(
        columns: Vec<String>,
        structure: Structure,
        transform: FittedStandardize,
        (targets, index_permit): (Vec<usize>, MemoryPermit),
        ctx: &RunContext,
        reserve: impl FnOnce(usize, usize) -> Result<(MemoryPermit, MemoryPermit), Error>,
    ) -> Result<Self, Error> {
        ctx.check()?;
        let allocated = |names: &Vec<String>| -> Result<usize, Error> {
            let mut bytes = names.capacity() * size_of::<String>();
            for (i, name) in names.iter().enumerate() {
                if i.is_multiple_of(4096) {
                    ctx.check()?;
                }
                bytes = bytes.checked_add(name.capacity()).ok_or_else(overflow)?;
            }
            Ok(bytes)
        };
        let column_bytes = allocated(&columns)?;
        let target_bytes = allocated(&structure.target_columns)?;
        let (column_permit, mut permit) = reserve(column_bytes, target_bytes)?;
        permit.merge(index_permit)?;
        if transform.mean.len() != columns.len() {
            return Err(invalid("mean", "每个输入列需要一个有限均值"));
        }
        ctx.check()?;
        Ok(Self {
            columns,
            structure,
            transform,
            targets,
            _columns: column_permit,
            _permit: permit,
        })
    }

    pub fn design(
        &self,
        windows: &[Vec<Vec<f64>>],
        space: Space,
        ctx: &RunContext,
    ) -> Result<Values, Error> {
        self.validate_samples(windows, false, ctx)?;
        let mut values = Values::zeros(windows.len(), self.input_size(), ctx)?;
        self.flatten(windows, space, false, &mut values, ctx)?;
        Ok(values)
    }

    pub fn labels(
        &self,
        targets: &[Vec<Vec<f64>>],
        space: Space,
        ctx: &RunContext,
    ) -> Result<Values, Error> {
        self.validate_samples(targets, true, ctx)?;
        let mut values = Values::zeros(targets.len(), self.output_size(), ctx)?;
        self.flatten(targets, space, true, &mut values, ctx)?;
        Ok(values)
    }

    /// 将调用方独占的行连续窗口原地转换成设计矩阵，不分配嵌套窗口或第二份矩阵。
    pub fn design_in_place(
        &self,
        windows: &mut [f64],
        space: Space,
        ctx: &RunContext,
    ) -> Result<(), Error> {
        self.design_matrix(windows, space, ctx)?;
        Ok(())
    }

    /// 快照经变换后即为已校验的矩阵，拟合和预测无需再次扫描。
    pub fn design_matrix<'a>(
        &self,
        windows: &'a mut [f64],
        space: Space,
        ctx: &RunContext,
    ) -> Result<Matrix<'a>, Error> {
        self.prepare_flat(windows, self.structure.seq_len, space, false, &mut 0, ctx)
    }

    /// 每个标签样本可带历史前缀；只把末尾预测步压到缓冲区前部，返回有效矩阵。
    pub fn labels_in_place<'a>(
        &self,
        targets: &'a mut [f64],
        sample_steps: usize,
        space: Space,
        ctx: &RunContext,
    ) -> Result<&'a mut [f64], Error> {
        let matrix = self.label_matrix(targets, sample_steps, space, &mut 0, ctx)?;
        let len = matrix.as_slice().len();
        Ok(&mut targets[..len])
    }

    /// 标签快照可有历史前缀；矩阵仅借用原地压紧后的有效部分。
    /// `written` 包含失败前已写的元素，直接借用标准化标签时为零。
    pub fn label_matrix<'a>(
        &self,
        targets: &'a mut [f64],
        sample_steps: usize,
        space: Space,
        written: &mut usize,
        ctx: &RunContext,
    ) -> Result<Matrix<'a>, Error> {
        self.prepare_flat(targets, sample_steps, space, true, written, ctx)
    }

    fn prepare_flat<'a>(
        &self,
        values: &'a mut [f64],
        sample_steps: usize,
        space: Space,
        labels: bool,
        written: &mut usize,
        ctx: &RunContext,
    ) -> Result<Matrix<'a>, Error> {
        *written = 0;
        ctx.check()?;
        let (field, steps, channels) = self.shape(labels);
        let stride = sample_steps.checked_mul(channels).ok_or_else(overflow)?;
        let width = steps * channels;
        let matrix = if space == Space::Standardized && stride == width {
            Matrix::new(values, width, ctx)
        } else {
            Matrix::map_tail(values, stride, width, written, ctx, |i, value| {
                self.convert(value, i % channels, space, labels)
            })
        };
        matrix.map_err(|error| match error.field.as_str() {
            "shape" => invalid(field, "样本为空或时间步、通道与窗口定义不匹配"),
            "data" => invalid(field, "样本存在非有限值"),
            _ => error,
        })
    }

    fn shape(&self, labels: bool) -> (&'static str, usize, usize) {
        if labels {
            ("targets", self.structure.pred_len, self.targets.len())
        } else {
            ("windows", self.structure.seq_len, self.columns.len())
        }
    }

    fn validate_samples(
        &self,
        samples: &[Vec<Vec<f64>>],
        labels: bool,
        ctx: &RunContext,
    ) -> Result<(), Error> {
        ctx.check()?;
        let (field, steps, channels) = self.shape(labels);
        let length = samples
            .first()
            .ok_or_else(|| invalid(field, "缺少样本"))?
            .len();
        if length < steps || (!labels && length != steps) {
            return Err(invalid(field, "时间步数与窗口定义不匹配"));
        }
        for sample in samples {
            if sample.len() != length {
                return Err(invalid(field, "样本时间步不一致"));
            }
            for rows in sample.chunks(4096) {
                ctx.check()?;
                if rows.iter().any(|row| row.len() != channels) {
                    return Err(invalid(field, "样本通道数不一致"));
                }
            }
        }
        ctx.check()
    }

    fn flatten(
        &self,
        samples: &[Vec<Vec<f64>>],
        space: Space,
        labels: bool,
        flat: &mut [f64],
        ctx: &RunContext,
    ) -> Result<(), Error> {
        let (field, steps, _) = self.shape(labels);
        let mut index = 0usize;
        for sample in samples {
            // 标签可含历史，训练只截取末尾 pred_len 步；每步保持目标列顺序。
            for row in &sample[sample.len() - steps..] {
                for (i, &value) in row.iter().enumerate() {
                    if index.is_multiple_of(4096) {
                        ctx.check()?;
                    }
                    let value = self.convert(value, i, space, labels);
                    if !value.is_finite() {
                        return Err(invalid(field, "样本存在非有限值"));
                    }
                    flat[index] = value;
                    index += 1;
                }
            }
        }
        ctx.check()
    }

    fn convert(&self, value: f64, channel: usize, space: Space, labels: bool) -> f64 {
        match space {
            Space::Standardized => value,
            Space::Raw => {
                let column = if labels {
                    self.targets[channel]
                } else {
                    channel
                };
                self.standardize(value, column)
            }
        }
    }

    fn standardize(&self, value: f64, column: usize) -> f64 {
        (value - self.transform.mean[column]) / self.transform.scale[column]
    }

    fn input_size(&self) -> usize {
        self.structure.seq_len * self.columns.len()
    }

    fn output_size(&self) -> usize {
        self.structure.pred_len * self.targets.len()
    }

    /// 设计和标签快照另计，计划本身持有的列、索引和标准化参数不重复计费。
    pub fn fit_bytes(&self, rows: usize) -> Result<usize, Error> {
        Ridge::fit_bytes(
            rows,
            self.input_size(),
            self.output_size(),
            self.structure.fit_intercept,
        )
    }

    /// 只用 design 和 labels 得到的标准化矩阵拟合，不接收测试窗口。
    pub fn fit(
        self,
        design: &[f64],
        labels: &[f64],
        ctx: &RunContext,
    ) -> Result<RidgeModel, Error> {
        let design = Matrix::new(design, self.input_size(), ctx)?;
        let labels = Matrix::new(labels, self.output_size(), ctx)?;
        self.fit_reserved(design, labels, ctx, None)
    }

    /// 核对两轴后交给求解器按实际样本数复核预付许可。
    pub fn fit_reserved(
        self,
        design: Matrix<'_>,
        labels: Matrix<'_>,
        ctx: &RunContext,
        prepaid: Option<MemoryPermit>,
    ) -> Result<RidgeModel, Error> {
        ctx.check()?;
        if design.cols() != self.input_size() || labels.cols() != self.output_size() {
            return Err(invalid("shape", "设计矩阵或标签宽度与计划不匹配"));
        }
        let regression = Ridge::fit_reserved(
            design,
            labels,
            self.structure.alpha,
            self.structure.fit_intercept,
            ctx,
            prepaid,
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
    /// 在借用期间独立核算常驻模型。计划、标准化和回归器可能分别由不同请求创建。
    pub fn borrow_model(&self, ctx: &RunContext) -> Result<Option<MemoryPermit>, Error> {
        let bytes = self.borrowed_bytes(ctx)?;
        if bytes == 0 {
            ctx.check()?;
            Ok(None)
        } else {
            ctx.reserve(bytes).map(Some)
        }
    }

    /// 与输入一起预留时，只补计本请求尚未持有的底层分配。
    pub fn borrowed_bytes(&self, ctx: &RunContext) -> Result<usize, Error> {
        let mut bytes = self.regression.borrowed_bytes(ctx);
        for permit in [
            &self.plan._columns,
            &self.plan._permit,
            &self.plan.transform._permit,
        ] {
            bytes = bytes
                .checked_add(permit.bytes() - permit.bytes_in(ctx))
                .ok_or_else(overflow)?;
        }
        Ok(bytes)
    }

    /// 独占窗口可以原地标准化，除窗口外只需借入的模型和连续结果。
    pub fn prediction_bytes(&self, rows: usize, ctx: &RunContext) -> Result<usize, Error> {
        self.borrowed_bytes(ctx)?
            .checked_add(Values::bytes(rows, self.plan.output_size())?)
            .ok_or_else(overflow)
    }

    /// 预测期间保留借入模型的份额，仅将结果许可留给外部视图。
    pub fn predict_reserved(
        &self,
        design: Matrix<'_>,
        original_units: bool,
        ctx: &RunContext,
        mut permit: MemoryPermit,
    ) -> Result<Values, Error> {
        ctx.check()?;
        let _model = permit.split_off(self.borrowed_bytes(ctx)?)?;
        let values = self
            .regression
            .predict_reserved(design, ctx, Some(permit))?;
        if original_units {
            self.inverse(values, ctx)
        } else {
            Ok(values)
        }
    }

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
    pub fn predict_standardized(&self, design: &[f64], ctx: &RunContext) -> Result<Values, Error> {
        self.regression
            .predict(Matrix::new(design, self.plan.input_size(), ctx)?, ctx)
    }

    /// 输入原始窗口，按预测步、目标列输出原始单位的预测。
    pub fn predict(
        &self,
        columns: &[String],
        windows: &[Vec<Vec<f64>>],
        ctx: &RunContext,
    ) -> Result<Values, Error> {
        ctx.check()?;
        if columns != self.plan.columns {
            return Err(invalid("columns", "输入列名或顺序与训练时不一致"));
        }
        self.plan.validate_samples(windows, false, ctx)?;
        let values = self.regression.predict_with(windows.len(), ctx, |i, row| {
            self.plan
                .flatten(&windows[i..=i], Space::Raw, false, row, ctx)
        })?;
        self.inverse(values, ctx)
    }

    /// 连续原始窗口按批、时间、通道排列。仅在预测工作区内标准化当前一行。
    pub fn predict_flat(
        &self,
        columns: &[String],
        windows: &[f64],
        ctx: &RunContext,
    ) -> Result<Values, Error> {
        ctx.check()?;
        if columns != self.plan.columns {
            return Err(invalid("columns", "输入列名或顺序与训练时不一致"));
        }
        let width = self.plan.input_size();
        if !windows.len().is_multiple_of(width) {
            return Err(invalid("windows", "输入不是完整的历史窗口"));
        }
        let values = self
            .regression
            .predict_with(windows.len() / width, ctx, |i, row| {
                let sample = &windows[i * width..(i + 1) * width];
                for (j, (out, &value)) in row.iter_mut().zip(sample).enumerate() {
                    if j.is_multiple_of(4096) {
                        ctx.check()?;
                    }
                    *out = self.plan.standardize(value, j % columns.len());
                    if !out.is_finite() {
                        return Err(invalid("windows", "标准化结果不是有限数"));
                    }
                }
                Ok(())
            })?;
        self.inverse(values, ctx)
    }

    /// 特征已经标准化时不再二次缩放，只对目标做反变换。
    pub fn predict_original_units(
        &self,
        design: &[f64],
        ctx: &RunContext,
    ) -> Result<Values, Error> {
        let values = self.predict_standardized(design, ctx)?;
        self.inverse(values, ctx)
    }

    fn inverse(&self, mut values: Values, ctx: &RunContext) -> Result<Values, Error> {
        for step in values.chunks_exact_mut(self.plan.targets.len()) {
            for (i, (value, &j)) in step.iter_mut().zip(&self.plan.targets).enumerate() {
                if i.is_multiple_of(4096) {
                    ctx.check()?;
                }
                *value = *value * self.plan.transform.scale[j] + self.plan.transform.mean[j];
                if !value.is_finite() {
                    return Err(invalid("prediction", "反变换结果超出有限数范围"));
                }
            }
        }
        ctx.check()?;
        Ok(values)
    }
}
