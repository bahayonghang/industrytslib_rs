//! float64 Ridge：交接独占的三维窗口，模型、标准化和包校验均由 SDK 负责。

use std::num::Saturating as Count;
use std::path::PathBuf;
use std::time::Instant;

use its_core::Error;
use its_models::ridge::{ID, RidgeModel, RidgePlan, Solver, Space, Standardize, Structure};
use numpy::{PyArrayDyn, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyString;

use crate::buffer::{Snapshot, ridge_view, snapshot, view};
use crate::{CancelToken, compute, error};

type Array<'py> = Bound<'py, PyArrayDyn<f64>>;

fn shape_error(field: &str, reason: &str) -> PyErr {
    error(Error::new("invalid_shape", field, ID, reason))
}

fn batch<'a, 'py>(value: &'a Bound<'py, PyAny>, field: &str) -> PyResult<&'a Array<'py>> {
    let array = value
        .cast::<PyArrayDyn<f64>>()
        .map_err(|_| shape_error(field, "需要原生 float64 NumPy 数组"))?;
    if array.shape().len() != 3 || array.shape().contains(&0) {
        return Err(shape_error(field, "需要非空的 [样本, 时间, 通道] 数组"));
    }
    Ok(array)
}

fn config(settings: &Bound<'_, PyAny>, seq_len: usize) -> PyResult<(Vec<String>, Structure)> {
    let (columns, target_columns, pred_len, alpha, fit_intercept, solver) = settings
        .extract::<(Vec<String>, Vec<String>, usize, f64, bool, String)>()
        .map_err(|_| {
            error(Error::new(
                "invalid_config",
                "settings",
                ID,
                "列名、窗口或回归参数类型无效",
            ))
        })?;
    if solver != "svd" {
        return Err(error(Error::new(
            "invalid_config",
            "solver",
            ID,
            "仅支持 svd",
        )));
    }
    Ok((
        columns,
        Structure {
            seq_len,
            pred_len,
            target_columns,
            alpha,
            fit_intercept,
            solver: Solver::Svd,
        },
    ))
}

fn space(standardized: bool) -> Space {
    if standardized {
        Space::Standardized
    } else {
        Space::Raw
    }
}

// 当标签带历史前缀时，原地压紧的目标仍使用快照原有许可，不释放再申请。
fn labels(
    plan: &RidgePlan,
    data: &mut Snapshot<f64>,
    space: Space,
    token: &CancelToken,
) -> Result<(), Error> {
    let start = Instant::now();
    let len = plan
        .labels_in_place(&mut data.values, data.shape[1], space, &token.ctx)?
        .len();
    if len < data.values.len() {
        token.record_copy("ridge_label_tail", len * size_of::<f64>(), start.elapsed());
        data.values.truncate(len);
    }
    Ok(())
}

#[pyclass(name = "Ridge", module = "industrytslib_rs._native", frozen)]
struct PyRidge {
    model: RidgeModel,
    token: CancelToken,
}

impl PyRidge {
    fn read(
        &self,
        value: &Bound<'_, PyAny>,
        columns: &Bound<'_, PyAny>,
        labels: bool,
        copy: bool,
        token: &CancelToken,
    ) -> PyResult<Snapshot<f64>> {
        let plan = self.model.plan();
        let spec = plan.structure();
        let (field, axis, expected) = if labels {
            ("targets", "target_columns", spec.target_columns.as_slice())
        } else {
            ("windows", "columns", plan.columns())
        };
        // 标准化输入也必须核对列序，不能仅靠展平后的元素数判断结构。
        let mismatch = || {
            error(Error::new(
                "invalid_ridge",
                axis,
                ID,
                "列名或顺序与训练时不一致",
            ))
        };
        if columns.is_instance_of::<PyString>()
            || columns.len().map_err(|_| mismatch())? != expected.len()
        {
            return Err(mismatch());
        }
        for (i, name) in expected.iter().enumerate() {
            let item = columns.get_item(i).map_err(|_| mismatch())?;
            if item.extract::<&str>().map_err(|_| mismatch())? != name {
                return Err(mismatch());
            }
        }
        let array = batch(value, field)?;
        let steps = array.shape()[1];
        if array.shape()[2] != expected.len()
            || (labels && steps < spec.pred_len)
            || (!labels && steps != spec.seq_len)
        {
            return Err(shape_error(field, "时间步或通道数与模型结构不匹配"));
        }
        snapshot(array, copy, token)
    }

    fn weights<'py>(&self, py: Python<'py>, coefficients: bool) -> PyResult<Array<'py>> {
        let token = &self.token;
        let model = &self.model;
        let outputs = model.intercept().len();
        let features = model.coefficients()[0].len();
        let shape = [outputs, features];
        let (data, permit) = compute(py, token, |ctx| {
            let len = if coefficients {
                outputs * features
            } else {
                outputs
            };
            let bytes = len * size_of::<f64>();
            let permit = ctx.reserve(bytes)?;
            let start = Instant::now();
            // SDK 权重按输出分行保存；公开连续快照不得暴露可变模型存储。
            let mut data = Vec::with_capacity(len);
            if coefficients {
                for row in model.coefficients() {
                    ctx.check()?;
                    data.extend_from_slice(row);
                }
            } else {
                data.extend_from_slice(model.intercept());
            }
            token.record_copy("ridge_parameters", bytes, start.elapsed());
            Ok((data, permit))
        })?;
        view(
            py,
            data,
            if coefficients { &shape } else { &shape[..1] },
            permit,
        )
    }

    // SDK 依次编码各份 JSON；浮点按最长十进制表示，名字按转义上界，计入 Vec 增长和清单临时对象。
    fn save_budget(&self, package_id: &str) -> usize {
        let plan = self.model.plan();
        let names = plan
            .columns()
            .iter()
            .chain(&plan.structure().target_columns);
        let metadata = names.fold(Count(package_id.len()) * Count(16), |sum, name| {
            sum + Count(64) + Count(name.len()) * Count(16)
        });
        let weights = Count(self.model.intercept().len())
            * (Count(self.model.coefficients()[0].len()) + Count(1));
        (Count(8192) + metadata + (weights + Count(plan.columns().len()) * Count(2)) * Count(64)).0
    }
}

#[pymethods]
impl PyRidge {
    #[staticmethod]
    fn fit(
        windows: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        settings: &Bound<'_, PyAny>,
        transform: &Bound<'_, PyAny>,
        standardized: bool,
        copy: bool,
        token: Option<&CancelToken>,
    ) -> PyResult<Self> {
        let token = token.cloned().unwrap_or_default();
        let x = batch(windows, "windows")?;
        let y = batch(targets, "targets")?;
        let (columns, structure) = config(settings, x.shape()[1])?;
        if x.shape()[2] != columns.len() {
            return Err(shape_error("windows", "输入通道与列名数量不同"));
        }
        if y.shape()[0] != x.shape()[0]
            || y.shape()[1] < structure.pred_len
            || y.shape()[2] != structure.target_columns.len()
        {
            return Err(shape_error("targets", "标签批次、预测步或目标列数不匹配"));
        }
        let (mean, scale, fit_range) = transform
            .extract::<(Vec<f64>, Vec<f64>, [usize; 2])>()
            .map_err(|_| {
                error(Error::new(
                    "invalid_config",
                    "transform",
                    ID,
                    "均值、缩放值或训练区间类型无效",
                ))
            })?;
        let transform = Standardize {
            mean,
            scale,
            fit_range,
        };
        let mut design = snapshot(x, copy, &token)?;
        let mut target = snapshot(y, copy, &token)?;
        let model = compute(windows.py(), &token, |ctx| {
            let plan = RidgePlan::new(columns, structure, transform.into_fitted(ctx)?, ctx)?;
            // 已标准化且无历史前缀时，fit 会校验矩阵的有限性，无需再扫描一次。
            if !standardized {
                plan.design_in_place(&mut design.values, Space::Raw, ctx)?;
            }
            if !standardized || target.shape[1] != plan.structure().pred_len {
                labels(&plan, &mut target, space(standardized), &token)?;
            }
            plan.fit(&design.values, &target.values, ctx)
        })?;
        Ok(Self { model, token })
    }

    #[staticmethod]
    fn load(
        path: PathBuf,
        seq_len: &Bound<'_, PyAny>,
        settings: &Bound<'_, PyAny>,
        token: Option<&CancelToken>,
    ) -> PyResult<Self> {
        let seq_len = seq_len
            .extract::<usize>()
            .map_err(|_| shape_error("seq_len", "历史长度须为非负整数"))?;
        let (columns, structure) = config(settings, seq_len)?;
        let token = token.cloned().unwrap_or_default();
        let model = compute(settings.py(), &token, |ctx| {
            RidgeModel::load(&path, columns, &structure, ctx)
        })?;
        Ok(Self { model, token })
    }

    fn save(
        &self,
        py: Python<'_>,
        path: PathBuf,
        package_id: String,
        token: Option<&CancelToken>,
    ) -> PyResult<()> {
        let token = token.unwrap_or(&self.token);
        let invalid = || {
            Error::new(
                "invalid_package",
                "directory",
                ID,
                "不能创建或覆盖推理包目录",
            )
        };
        // 在同一文件系统暂存；取消、超时或写入失败时不发布半包。
        let (temporary, staged) = compute(py, token, |ctx| {
            let _writing = ctx.reserve(self.save_budget(&package_id))?;
            let temporary =
                tempfile::tempdir_in(path.parent().ok_or_else(invalid)?).map_err(|_| invalid())?;
            let staged = temporary.path().join("ridge");
            self.model.save(&staged, &package_id)?;
            Ok((temporary, staged))
        })?;
        if path.try_exists().map_err(|_| error(invalid()))? {
            return Err(error(invalid()));
        }
        token.ctx.check().map_err(error)?;
        std::fs::rename(staged, path).map_err(|_| error(invalid()))?;
        drop(temporary);
        Ok(())
    }

    fn predict<'py>(
        &self,
        windows: &Bound<'py, PyAny>,
        columns: &Bound<'py, PyAny>,
        standardized: bool,
        original_units: bool,
        copy: bool,
        token: Option<&CancelToken>,
    ) -> PyResult<Array<'py>> {
        let token = token.unwrap_or(&self.token);
        let mut data = self.read(windows, columns, false, copy, token)?;
        let plan = self.model.plan();
        let spec = plan.structure();
        let shape = [data.shape[0], spec.pred_len, spec.target_columns.len()];
        let py = windows.py();
        let output = compute(py, token, |ctx| {
            if !standardized && original_units {
                return self.model.predict_flat(plan.columns(), &data.values, ctx);
            }
            if !standardized {
                plan.design_in_place(&mut data.values, Space::Raw, ctx)?;
            }
            if original_units {
                self.model.predict_original_units(&data.values, ctx)
            } else {
                self.model.predict_standardized(&data.values, ctx)
            }
        })?;
        ridge_view(py, output, &shape)
    }

    fn matrix<'py>(
        &self,
        array: &Bound<'py, PyAny>,
        columns: &Bound<'py, PyAny>,
        target: bool,
        standardized: bool,
        copy: bool,
        token: Option<&CancelToken>,
    ) -> PyResult<Array<'py>> {
        let token = token.unwrap_or(&self.token);
        let mut data = self.read(array, columns, target, copy, token)?;
        let plan = self.model.plan();
        let py = array.py();
        compute(py, token, |ctx| {
            if target {
                labels(plan, &mut data, space(standardized), token)
            } else {
                plan.design_in_place(&mut data.values, space(standardized), ctx)
            }
        })?;
        let shape = [data.shape[0], data.values.len() / data.shape[0]];
        view(py, data.values, &shape, data.permit)
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Array<'py>> {
        self.weights(py, true)
    }

    #[getter]
    fn intercept<'py>(&self, py: Python<'py>) -> PyResult<Array<'py>> {
        self.weights(py, false)
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRidge>()
}
