//! CPU float32 DLinear。绑定只负责交接缓冲和提交完整训练结果。

use std::num::Saturating as Count;
use std::path::PathBuf;
use std::time::Instant;

use candle_core::{Device, Tensor};
use its_core::{Error, MemoryPermit, RunContext};
use its_models::dlinear::{Config, DLinear, ID, Named, TensorView, workspace};
use its_train::dlinear::Sgd;
use numpy::{PyArrayDyn, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::buffer::{Snapshot, snapshot, view};
use crate::{CancelToken, compute, error};

type Array<'py> = Bound<'py, PyArrayDyn<f32>>;
type Batch<'py> = (Bound<'py, PyAny>, Option<Bound<'py, PyAny>>);
type Outputs = Vec<(String, Snapshot<f32>)>;

fn invalid(field: &str, reason: &str) -> PyErr {
    error(Error::new("invalid_shape", field, ID, reason))
}

fn config(value: &Bound<'_, PyAny>) -> PyResult<Config> {
    let (seq_len, pred_len, moving_avg, individual, channels) = value
        .extract::<(usize, usize, usize, bool, Vec<String>)>()
        .map_err(|_| {
            error(Error::new(
                "invalid_config",
                "config",
                ID,
                "窗口、投影模式或通道类型无效",
            ))
        })?;
    if seq_len == 0 || pred_len == 0 || moving_avg.is_multiple_of(2) || channels.is_empty() {
        return Err(error(Error::new(
            "invalid_config",
            "config",
            ID,
            "历史、预测和通道数须为正，窗口须为正奇数",
        )));
    }
    Ok(Config {
        seq_len,
        pred_len,
        moving_avg,
        individual,
        channels,
    })
}

// 与原生训练器按同一上界预留一份新模型，覆盖参数、具名索引及投影层。
fn model_permit(config: &Config, ctx: &RunContext) -> Result<MemoryPermit, Error> {
    let (_, model) = workspace::Shapes::new(config, 1).training(false);
    let structure = config.channels.iter().fold(
        Count(size_of::<Config>() + 2 * size_of::<usize>())
            + Count(config.channels.capacity()) * Count(size_of::<String>()),
        |n, name| n + Count(name.capacity()),
    );
    ctx.reserve((Count(workspace::bytes(model)?) + structure).0)
}

fn array<'a, 'py>(value: &'a Bound<'py, PyAny>, field: &str) -> PyResult<&'a Array<'py>> {
    value
        .cast::<PyArrayDyn<f32>>()
        .map_err(|_| invalid(field, "需要 float32 NumPy 数组"))
}

struct Window {
    data: Snapshot<f32>,
    valid: Option<Snapshot<bool>>,
}

impl Window {
    fn read(
        batch: Batch<'_>,
        field: &str,
        steps: usize,
        columns: usize,
        copy: bool,
        token: &CancelToken,
    ) -> PyResult<Self> {
        let values = array(&batch.0, field)?;
        let shape = values.shape();
        if shape.len() != 3 || shape[0] == 0 || shape[1..] != [steps, columns] {
            return Err(invalid(field, "必须按非空批次、时间步、通道排列"));
        }
        let valid = batch
            .1
            .map(|mask| {
                let mask = mask
                    .cast::<PyArrayDyn<bool>>()
                    .map_err(|_| invalid(field, "有效掩码必须是 bool 数组"))?;
                if mask.shape() != shape {
                    return Err(invalid(field, "有效掩码必须与数据逐轴一致"));
                }
                snapshot(mask, copy, token)
            })
            .transpose()?;
        Ok(Self {
            data: snapshot(values, copy, token)?,
            valid,
        })
    }

    fn tensor(self) -> Result<(Tensor, MemoryPermit), Error> {
        if self.valid.is_some_and(|mask| mask.values.contains(&false)) {
            return Err(Error::new(
                "invalid_data",
                "valid",
                ID,
                "DLinear 不接受缺失观测或监督",
            ));
        }
        tensor(self.data)
    }
}

fn backend(_: candle_core::Error) -> Error {
    Error::new("tensor_error", "dlinear", ID, "CPU float32 张量转换失败")
}

fn tensor(data: Snapshot<f32>) -> Result<(Tensor, MemoryPermit), Error> {
    let value = Tensor::from_vec(data.values, data.shape, &Device::Cpu).map_err(backend)?;
    Ok((value, data.permit))
}

// TensorView 只按逻辑维度导出，逐行展开同时保留非连续投影的时间、通道次序。
// Candle 的嵌套 Vec 逐行 push；转成连续数组前，两份数值和各级行头同时存活。
fn export(value: TensorView<'_>, token: &CancelToken) -> Result<Snapshot<f32>, Error> {
    let shape = value.dims();
    let bytes = workspace::bytes(shape.iter().fold(Count(1), |n, &d| n * Count(d)))?;
    let permit = token.ctx.reserve(bytes)?;
    let start = Instant::now();
    let headers = |n: usize| Count(n.max(4).next_power_of_two()) * Count(size_of::<Vec<f32>>());
    let values = match shape {
        [_] => value.to_vec1().map_err(backend)?,
        &[rows, _] => {
            let _temporary = token.ctx.reserve((Count(bytes) + headers(rows)).0)?;
            let mut flat = Vec::with_capacity(bytes / size_of::<f32>());
            for row in value.to_vec2().map_err(backend)? {
                flat.extend(row);
            }
            flat
        }
        &[batch, steps, _] => {
            let _temporary = token
                .ctx
                .reserve((Count(bytes) + headers(batch) + Count(batch) * headers(steps)).0)?;
            let mut flat = Vec::with_capacity(bytes / size_of::<f32>());
            for sample in value.to_vec3().map_err(backend)? {
                for row in sample {
                    flat.extend(row);
                }
            }
            flat
        }
        _ => {
            return Err(Error::new(
                "invalid_shape",
                "output",
                ID,
                "不支持的张量维度",
            ));
        }
    };
    token.record_copy("tensor_to_numpy", bytes, start.elapsed());
    Ok(Snapshot {
        values,
        shape: shape.to_vec(),
        permit,
    })
}

fn named<'a>(
    values: impl Iterator<Item = (&'a str, TensorView<'a>)>,
    token: &CancelToken,
) -> Result<Outputs, Error> {
    values
        .map(|(key, value)| Ok((key.to_owned(), export(value, token)?)))
        .collect()
}

fn freeze(py: Python<'_>, data: Snapshot<f32>) -> PyResult<Array<'_>> {
    view(py, data.values, &data.shape, data.permit)
}

fn dictionary(py: Python<'_>, values: Outputs) -> PyResult<Bound<'_, PyDict>> {
    let result = PyDict::new(py);
    for (name, value) in values {
        result.set_item(name, freeze(py, value)?)?;
    }
    Ok(result)
}

#[pyclass(name = "DLinear", module = "industrytslib_rs._native")]
struct PyDLinear {
    model: DLinear,
    _permit: MemoryPermit,
    token: CancelToken,
}

impl PyDLinear {
    fn history(
        &self,
        batch: Batch<'_>,
        channels: Vec<String>,
        copy: bool,
        token: &CancelToken,
    ) -> PyResult<Window> {
        let cfg = self.model.config();
        if channels != cfg.channels {
            return Err(invalid("channels", "通道名称和顺序须与模型一致"));
        }
        Window::read(batch, "x", cfg.seq_len, channels.len(), copy, token)
    }
}

#[pymethods]
impl PyDLinear {
    #[new]
    fn new(
        settings: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        copy: bool,
        token: Option<&CancelToken>,
    ) -> PyResult<Self> {
        let cfg = config(settings)?;
        let token = token.cloned().unwrap_or_default();
        let incompatible = || {
            error(Error::new(
                "invalid_model",
                "weights",
                ID,
                "需要与投影配置一致的具名参数字典",
            ))
        };
        let weights = weights.cast::<PyDict>().map_err(|_| incompatible())?;
        if weights.len()
            != 4 * if cfg.individual {
                cfg.channels.len()
            } else {
                1
            }
        {
            return Err(incompatible());
        }
        let permit = model_permit(&cfg, &token.ctx).map_err(error)?;
        let mut parameters = Named::new();
        let mut snapshots = Vec::with_capacity(weights.len());
        for (key, value) in weights.iter() {
            let name = key.extract::<String>().map_err(|_| incompatible())?;
            let data = snapshot(array(&value, "weights")?, copy, &token)?;
            let (value, permit) = tensor(data).map_err(error)?;
            parameters.insert(name, value);
            snapshots.push(permit);
        }
        let model = compute(settings.py(), &token, |_| {
            DLinear::from_named(cfg, parameters).map_err(|_| {
                Error::new(
                    "invalid_model",
                    "weights",
                    ID,
                    "通道名、参数名称、形状或数值无效",
                )
            })
        })?;
        Ok(Self {
            model,
            _permit: permit,
            token,
        })
    }

    #[staticmethod]
    fn load_inference(
        settings: &Bound<'_, PyAny>,
        directory: PathBuf,
        token: Option<&CancelToken>,
    ) -> PyResult<Self> {
        let cfg = config(settings)?;
        let token = token.cloned().unwrap_or_default();
        let (model, permit) = compute(settings.py(), &token, |ctx| {
            let permit = model_permit(&cfg, ctx)?;
            Ok((DLinear::load_inference(&directory, &cfg, ctx)?, permit))
        })?;
        Ok(Self {
            model,
            _permit: permit,
            token,
        })
    }

    fn save_inference(
        &self,
        py: Python<'_>,
        directory: PathBuf,
        token: Option<&CancelToken>,
    ) -> PyResult<()> {
        let token = token.unwrap_or(&self.token);
        let model = &self.model;
        // 先按最终目录名生成完整包；计算或取消检查失败时，不发布暂存版本。
        let invalid = || {
            Error::new(
                "invalid_package",
                "directory",
                ID,
                "不能创建或覆盖推理包目录",
            )
        };
        let (temporary, staged) = compute(py, token, |ctx| {
            let _writing = model_permit(model.config(), ctx)?;
            let parent = directory.parent().ok_or_else(invalid)?;
            let temporary = tempfile::tempdir_in(parent).map_err(|_| invalid())?;
            let staged = temporary
                .path()
                .join(directory.file_name().ok_or_else(invalid)?);
            model.save_inference(&staged)?;
            Ok((temporary, staged))
        })?;
        if directory.try_exists().map_err(|_| error(invalid()))? {
            return Err(error(invalid()));
        }
        token.ctx.check().map_err(error)?;
        std::fs::rename(staged, directory).map_err(|_| error(invalid()))?;
        drop(temporary);
        Ok(())
    }

    fn parameters<'py>(
        &self,
        py: Python<'py>,
        token: Option<&CancelToken>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let token = token.unwrap_or(&self.token);
        let model = &self.model;
        let data = compute(py, token, |_| named(model.parameters().iter(), token))?;
        dictionary(py, data)
    }

    fn predict<'py>(
        &self,
        x: Batch<'py>,
        channels: Vec<String>,
        copy: bool,
        token: Option<&CancelToken>,
    ) -> PyResult<Array<'py>> {
        let py = x.0.py();
        let token = token.unwrap_or(&self.token);
        let history = self.history(x, channels, copy, token)?;
        let model = &self.model;
        let data = compute(py, token, |ctx| {
            let (x, _input) = history.tensor()?;
            export(model.forward(&x, ctx)?.values(), token)
        })?;
        freeze(py, data)
    }

    fn step<'py>(
        &mut self,
        x: Batch<'py>,
        target: Batch<'py>,
        channels: Vec<String>,
        lr: f32,
        copy: bool,
        token: Option<&CancelToken>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let py = x.0.py();
        let token = token.unwrap_or(&self.token);
        let history = self.history(x, channels, copy, token)?;
        let cfg = self.model.config();
        let target = Window::read(
            target,
            "target",
            cfg.pred_len,
            cfg.channels.len(),
            copy,
            token,
        )?;
        if target.data.shape[0] != history.data.shape[0] {
            return Err(invalid("target", "监督批次与历史批次不一致"));
        }
        // 浅克隆共享旧投影。更新后的模型、前向、梯度和 Python 视图全部就绪才提交。
        let mut candidate = self.model.clone();
        let (loss, arrays, gradients, _candidate) = compute(py, token, |ctx| {
            let permit = model_permit(cfg, ctx)?;
            let (x, _input) = history.tensor()?;
            let (target, _target) = target.tensor()?;
            let step = Sgd::new(lr, 0.)?.step(ctx, &mut candidate, &x, &target)?;
            let arrays = named(
                [
                    ("padded", step.padded()),
                    ("residual", step.residual()),
                    ("trend", step.trend()),
                    ("seasonal_projection", step.seasonal_projection()),
                    ("trend_projection", step.trend_projection()),
                    ("prediction", step.prediction()),
                    ("input_gradient", step.input_gradient()),
                ]
                .into_iter(),
                token,
            )?;
            Ok((step.loss(), arrays, named(step.gradients(), token)?, permit))
        })?;
        let result = dictionary(py, arrays)?;
        result.set_item("gradients", dictionary(py, gradients)?)?;
        result.set_item("loss", loss)?;
        token.ctx.check().map_err(error)?;
        self.model = candidate;
        Ok(result)
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDLinear>()
}
