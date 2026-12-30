//! float64 Ridge：交接独占的三维窗口，模型、标准化和包校验均由 SDK 负责。

use std::path::PathBuf;
use std::time::Instant;

use its_core::{Error, MemoryPermit};
use its_models::ridge::{ID, Matrix, RidgeModel, RidgePlan, Solver, Space, Standardize, Structure};
use numpy::{PyArrayDyn, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyList, PySequence, PyString, PyTuple};

use crate::buffer::{
    Snapshot, check_names, input, names, require_copy, ridge_view, snapshot_bytes, snapshot_with,
    view,
};
use crate::text::Text;
use crate::{CancelToken, compute, error};

type Array<'py> = Bound<'py, PyArrayDyn<f64>>;

fn shape_error(field: &str, reason: &str) -> PyErr {
    error(Error::new("invalid_shape", field, ID, reason))
}

fn batch<'a, 'py>(
    value: &'a Bound<'py, PyAny>,
    field: &str,
) -> PyResult<(&'a Array<'py>, [usize; 3])> {
    let array = input(value, field, ID)?;
    match *array.shape() {
        [n, t, c] if n != 0 && t != 0 && c != 0 => Ok((array, [n, t, c])),
        _ => Err(shape_error(field, "需要非空的 [样本, 时间, 通道] 数组")),
    }
}

// 在复制第一份数组前合并所有快照（含原始形状）与 SDK 的同时存活峰值。
fn reserve_batch(
    token: &CancelToken,
    arrays: &[&Array<'_>],
    workspace: usize,
) -> PyResult<MemoryPermit> {
    let mut bytes = workspace;
    for array in arrays {
        bytes = bytes
            .checked_add(snapshot_bytes(array).map_err(error)?)
            .ok_or_else(|| shape_error("array", "快照和工作区字节数溢出"))?;
    }
    token.ctx.reserve(bytes).map_err(error)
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

fn parameter(value: &Bound<'_, PyAny>, field: &str) -> PyResult<f64> {
    crate::scalar::float64(value, || {
        error(Error::new(
            "invalid_config",
            field,
            ID,
            "需要可转换为 float64 的实数，整数必须能精确表示",
        ))
    })
}

impl<'py> Settings<'py> {
    fn read(value: &Bound<'py, PyAny>) -> PyResult<Self> {
        type Item<'a> = Bound<'a, PyAny>;
        let (columns, target_columns, pred_len, alpha, fit_intercept, solver) = value
            .extract::<(Item<'py>, Item<'py>, usize, Item<'py>, bool, Item<'py>)>()
            .map_err(|_| invalid_settings())?;
        let alpha = parameter(&alpha, "alpha")?;
        for axis in [&columns, &target_columns] {
            if !(axis.is_exact_instance_of::<PyList>() || axis.is_exact_instance_of::<PyTuple>()) {
                return Err(invalid_settings());
            }
        }
        if !Text::new(&solver)
            .map_err(|_| invalid_settings())?
            .equals("svd")
        {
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
    let mut progress = token.copying("ridge_transform");
    let mut copy = |values: &Bound<'_, PyAny>, field| -> PyResult<Vec<f64>> {
        let mut result = Vec::with_capacity(width);
        // 仅按已计费的维度读取，不采用外部迭代器声明的容量或额外元素。
        for i in 0..width {
            if i.is_multiple_of(4096) {
                token.ctx.check().map_err(error)?;
            }
            let item = values.get_item(i).map_err(|_| invalid())?;
            progress.push(&mut result, parameter(&item, field)?);
        }
        Ok(result)
    };
    let transform = Standardize {
        mean: copy(&mean, "mean")?,
        scale: copy(&scale, "scale")?,
        fit_range,
    };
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
fn labels<'a>(
    plan: &RidgePlan,
    data: &'a mut Snapshot<f64>,
    space: Space,
    token: &CancelToken,
) -> Result<Matrix<'a>, Error> {
    let steps = data.shape[1];
    let copy = (steps != plan.structure().pred_len).then(|| token.copying("ridge_label_tail"));
    let mut written = 0;
    let matrix = plan.label_matrix(&mut data.values, steps, space, &mut written, &token.ctx);
    if let Some(mut copy) = copy {
        copy.add(written * size_of::<f64>());
    }
    matrix
}

#[pyclass(name = "Ridge", module = "industrytslib_rs._native", frozen)]
struct PyRidge {
    model: RidgeModel,
    token: CancelToken,
}

impl PyRidge {
    fn checked_array<'a, 'py>(
        &self,
        value: &'a Bound<'py, PyAny>,
        columns: &Bound<'_, PyAny>,
        labels: bool,
        copy: bool,
        token: &CancelToken,
    ) -> PyResult<&'a Array<'py>> {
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
        if columns.is_instance_of::<PyString>() {
            return Err(mismatch());
        }
        check_names(&token.ctx, columns, expected, mismatch)?;
        let (array, [_, steps, channels]) = batch(value, field)?;
        if channels != expected.len()
            || (labels && steps < spec.pred_len)
            || (!labels && steps != spec.seq_len)
        {
            return Err(shape_error(field, "时间步或通道数与模型结构不匹配"));
        }
        require_copy(copy)?;
        Ok(array)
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
            let mut copy = token.copying("ridge_parameters");
            // SDK 权重按输出分行保存；公开连续快照不得暴露可变模型存储。
            let mut data = Vec::with_capacity(len);
            if coefficients {
                for row in model.coefficients() {
                    ctx.check()?;
                    data.extend_from_slice(row);
                    copy.add(size_of_val(&row[..]));
                }
            } else {
                data.extend_from_slice(model.intercept());
                copy.add(bytes);
            }
            Ok((data, permit))
        })?;
        token.deliver(view(
            py,
            data,
            if coefficients { &shape } else { &shape[..1] },
            permit,
        )?)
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
        let (_, x_shape) = batch(windows, "windows")?;
        let (_, y_shape) = batch(targets, "targets")?;
        let settings = Settings::read(settings)?;
        if x_shape[2] != settings.columns.len()? {
            return Err(shape_error("windows", "输入通道与列名数量不同"));
        }
        if y_shape[0] != x_shape[0]
            || y_shape[1] < settings.pred_len
            || y_shape[2] != settings.target_columns.len()?
        {
            return Err(shape_error("targets", "标签批次、预测步或目标列数不匹配"));
        }
        let transform = transform_snapshot(transform, x_shape[2], &token)?;
        let config = settings.snapshot(x_shape[1], &token)?;
        let py = windows.py();
        let ctx = &token.ctx;
        let plan = py
            .detach(move || {
                RidgePlan::from_snapshot(config.columns, config.structure, transform, ctx)
            })
            .map_err(error)?;
        py.check_signals()?;

        // 数值提取可能重入 Python，预检期间也已交出解释器。重新核实类型和三轴再取快照。
        let (x, current_x) = batch(windows, "windows")?;
        let (y, current_y) = batch(targets, "targets")?;
        if current_x != x_shape || current_x[2] != plan.columns().len() {
            return Err(shape_error("windows", "配置预检后输入形状与计划不匹配"));
        }
        if current_y != y_shape || current_y[2] != plan.structure().target_columns.len() {
            return Err(shape_error("targets", "配置预检后标签形状与计划不匹配"));
        }
        let workspace = plan.fit_bytes(current_x[0]).map_err(error)?;
        let mut permit = reserve_batch(&token, &[x, y], workspace)?;
        let mut design = snapshot_with(x, &token, |n| permit.split_off(n))?;
        let mut target = snapshot_with(y, &token, |n| permit.split_off(n))?;
        let model = compute(py, &token, |ctx| {
            let space = space(standardized);
            let design = plan.design_matrix(&mut design.values, space, ctx)?;
            let labels = labels(&plan, &mut target, space, &token)?;
            plan.fit_reserved(design, labels, ctx, Some(permit))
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
        let package_id = Text::new(package_id)?;
        let _model = self.model.borrow_model(&token.ctx).map_err(error)?;
        let _id = token.ctx.reserve(package_id.len()).map_err(error)?;
        let start = Instant::now();
        let package_id = package_id.owned();
        token.record_copy("ridge_package_id", package_id.len(), start.elapsed());
        let path = path.extract::<PathBuf>()?;
        crate::package::publish(py, token, &path, ID, move |ctx, staged| {
            self.model.save_with_context(staged, &package_id, ctx)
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
        let array = self.checked_array(windows, columns, false, copy, token)?;
        let rows = array.shape()[0];
        let workspace = self
            .model
            .prediction_bytes(rows, &token.ctx)
            .map_err(error)?;
        let mut permit = reserve_batch(token, &[array], workspace)?;
        let mut data = snapshot_with(array, token, |n| permit.split_off(n))?;
        let plan = self.model.plan();
        let spec = plan.structure();
        let shape = [rows, spec.pred_len, spec.target_columns.len()];
        let py = windows.py();
        let output = compute(py, token, |ctx| {
            let design = plan.design_matrix(&mut data.values, space(standardized), ctx)?;
            self.model
                .predict_reserved(design, original_units, ctx, permit)
        })?;
        token.deliver(ridge_view(py, output, &shape)?)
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
        let array = self.checked_array(array, columns, target, copy, token)?;
        let model = self.model.borrowed_bytes(&token.ctx).map_err(error)?;
        let mut permit = reserve_batch(token, &[array], model)?;
        let mut data = snapshot_with(array, token, |n| permit.split_off(n))?;
        let plan = self.model.plan();
        let py = array.py();
        compute(py, token, |ctx| {
            if target {
                let matrix = labels(plan, &mut data, space(standardized), token)?;
                let len = matrix.as_slice().len();
                data.values.truncate(len);
                Ok(())
            } else {
                plan.design_in_place(&mut data.values, space(standardized), ctx)
            }
        })?;
        let shape = [data.shape[0], data.values.len() / data.shape[0]];
        token.deliver(view(py, data.values, &shape, data.permit)?)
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
