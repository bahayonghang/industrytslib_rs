//! float64 Ridge：交接独占的三维窗口，模型、标准化和包校验均由 SDK 负责。

use std::num::Saturating as Count;
use std::path::PathBuf;
use std::time::Instant;

use its_core::{Error, MemoryPermit};
use its_models::ridge::{ID, RidgeModel, RidgePlan, Solver, Space, Standardize, Structure};
use numpy::{PyArrayDyn, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyList, PySequence, PyString, PyTuple};

use crate::buffer::{Snapshot, names, require_copy, ridge_view, snapshot, view};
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

struct Settings<'py> {
    columns: Bound<'py, PyAny>,
    target_columns: Bound<'py, PyAny>,
    pred_len: usize,
    alpha: f64,
    fit_intercept: bool,
}

struct Config {
    columns: (Vec<String>, MemoryPermit),
    structure: (Structure, MemoryPermit),
}

fn invalid_settings() -> PyErr {
    error(Error::new(
        "invalid_config",
        "settings",
        ID,
        "列名、窗口或回归参数类型无效",
    ))
}

impl<'py> Settings<'py> {
    fn read(value: &Bound<'py, PyAny>) -> PyResult<Self> {
        type Item<'a> = Bound<'a, PyAny>;
        let (columns, target_columns, pred_len, alpha, fit_intercept, solver) = value
            .extract::<(Item<'py>, Item<'py>, usize, f64, bool, Item<'py>)>()
            .map_err(|_| invalid_settings())?;
        for axis in [&columns, &target_columns] {
            if !(axis.is_exact_instance_of::<PyList>() || axis.is_exact_instance_of::<PyTuple>()) {
                return Err(invalid_settings());
            }
        }
        if solver.extract::<&str>().map_err(|_| invalid_settings())? != "svd" {
            return Err(error(Error::new(
                "invalid_config",
                "solver",
                ID,
                "仅支持 svd",
            )));
        }
        Ok(Self {
            columns,
            target_columns,
            pred_len,
            alpha,
            fit_intercept,
        })
    }

    fn snapshot(&self, seq_len: usize, token: &CancelToken) -> PyResult<Config> {
        let columns = names(&self.columns, "columns", token)?;
        let (target_columns, permit) = names(&self.target_columns, "target_columns", token)?;
        let structure = Structure {
            seq_len,
            pred_len: self.pred_len,
            target_columns,
            alpha: self.alpha,
            fit_intercept: self.fit_intercept,
            solver: Solver::Svd,
        };
        Ok(Config {
            columns,
            structure: (structure, permit),
        })
    }
}

fn transform_snapshot(
    value: &Bound<'_, PyAny>,
    width: usize,
    token: &CancelToken,
) -> PyResult<(Standardize, MemoryPermit)> {
    let invalid = || {
        error(Error::new(
            "invalid_config",
            "transform",
            ID,
            "均值、缩放值或训练区间类型无效",
        ))
    };
    let (mean, scale, fit_range) = value
        .extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>, [usize; 2])>()
        .map_err(|_| invalid())?;
    for (field, values) in [("mean", &mean), ("scale", &scale)] {
        if values.is_instance_of::<PyString>()
            || (values.cast::<PySequence>().is_err() && values.cast::<PyUntypedArray>().is_err())
        {
            return Err(invalid());
        }
        if values.len().map_err(|_| invalid())? != width {
            return Err(error(Error::new(
                "invalid_ridge",
                field,
                ID,
                "标准化参数数量与输入列数不同",
            )));
        }
    }
    let bytes = width
        .checked_mul(2 * size_of::<f64>())
        .ok_or_else(|| shape_error("transform", "标准化快照字节数溢出"))?;
    let permit = token.ctx.reserve(bytes).map_err(error)?;
    let start = Instant::now();
    let copy = |values: &Bound<'_, PyAny>| -> PyResult<Vec<f64>> {
        let mut result = Vec::with_capacity(width);
        // 仅按已计费的维度读取，不采用外部迭代器声明的容量或额外元素。
        for i in 0..width {
            if i.is_multiple_of(4096) {
                token.ctx.check().map_err(error)?;
            }
            let item = values.get_item(i).map_err(|_| invalid())?;
            result.push(item.extract::<f64>().map_err(|_| invalid())?);
        }
        Ok(result)
    };
    let transform = Standardize {
        mean: copy(&mean)?,
        scale: copy(&scale)?,
        fit_range,
    };
    token.record_copy("ridge_transform", bytes, start.elapsed());
    Ok((transform, permit))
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
        token.ctx.check().map_err(error)?;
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
            if i.is_multiple_of(4096) {
                token.ctx.check().map_err(error)?;
            }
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
        token.ctx.check().map_err(error)?;
        require_copy(copy)?;
        let x = batch(windows, "windows")?;
        let y = batch(targets, "targets")?;
        let settings = Settings::read(settings)?;
        if x.shape()[2] != settings.columns.len()? {
            return Err(shape_error("windows", "输入通道与列名数量不同"));
        }
        if y.shape()[0] != x.shape()[0]
            || y.shape()[1] < settings.pred_len
            || y.shape()[2] != settings.target_columns.len()?
        {
            return Err(shape_error("targets", "标签批次、预测步或目标列数不匹配"));
        }
        let transform = transform_snapshot(transform, x.shape()[2], &token)?;
        let config = settings.snapshot(x.shape()[1], &token)?;
        let mut design = snapshot(x, copy, &token)?;
        let mut target = snapshot(y, copy, &token)?;
        let model = compute(windows.py(), &token, |ctx| {
            let plan = RidgePlan::from_snapshot(config.columns, config.structure, transform, ctx)?;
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
        path: &Bound<'_, PyAny>,
        seq_len: &Bound<'_, PyAny>,
        settings: &Bound<'_, PyAny>,
        token: Option<&CancelToken>,
    ) -> PyResult<Self> {
        let token = token.cloned().unwrap_or_default();
        token.ctx.check().map_err(error)?;
        let seq_len = seq_len
            .extract::<usize>()
            .map_err(|_| shape_error("seq_len", "历史长度须为非负整数"))?;
        // 本次期望配置与包内解码的配置是不同分配，前者的许可保留到比对完成。
        let Config {
            columns: (columns, _columns),
            structure: (structure, _targets),
        } = Settings::read(settings)?.snapshot(seq_len, &token)?;
        let path = path.extract::<PathBuf>()?;
        let model = compute(settings.py(), &token, |ctx| {
            RidgeModel::load(&path, columns, &structure, ctx)
        })?;
        Ok(Self { model, token })
    }

    fn save(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyAny>,
        package_id: &Bound<'_, PyAny>,
        token: Option<&CancelToken>,
    ) -> PyResult<()> {
        let token = token.unwrap_or(&self.token);
        token.ctx.check().map_err(error)?;
        let package_id = package_id.extract::<&str>()?;
        let path = path.extract::<PathBuf>()?;
        crate::package::publish(py, token, &path, ID, |ctx, staged| {
            let _writing = ctx.reserve(self.save_budget(package_id))?;
            self.model.save(staged, package_id)
        })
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
