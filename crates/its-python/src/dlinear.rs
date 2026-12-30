//! CPU float32 DLinear。绑定只负责交接缓冲和提交完整训练结果。

use std::path::PathBuf;
use std::time::Instant;

use candle_core::{Device, Tensor};
use its_core::{Error, MemoryPermit, RunContext};
use its_models::dlinear::workspace::{self, BatchPermits, Shapes, Workspace, bytes};
use its_models::dlinear::{Config, DLinear, ID, Named, TensorView};
use its_train::dlinear::Sgd;
use numpy::{PyArrayDyn, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

use crate::buffer::{Snapshot, check_names, input, names, require_copy, snapshot_with, view};
use crate::{CancelToken, compute, error, text::Text};

type Array<'py> = Bound<'py, PyArrayDyn<f32>>;
type Batch<'py> = (Bound<'py, PyAny>, Option<Bound<'py, PyAny>>);

struct Outputs<'a> {
    items: Vec<(&'a str, Snapshot<f32>)>,
    _permit: MemoryPermit,
}

fn invalid(field: &str, reason: &str) -> PyErr {
    error(Error::new("invalid_shape", field, ID, reason))
}

fn config(value: &Bound<'_, PyAny>, token: &CancelToken) -> PyResult<(Config, MemoryPermit)> {
    token.ctx.check().map_err(error)?;
    let (seq_len, pred_len, moving_avg, individual, channels) = value
        .extract::<(usize, usize, usize, bool, Bound<'_, PyAny>)>()
        .map_err(|_| {
            error(Error::new(
                "invalid_config",
                "config",
                ID,
                "窗口、投影模式或通道类型无效",
            ))
        })?;
    let mut cfg = Config {
        seq_len,
        pred_len,
        moving_avg,
        individual,
        channels: Vec::new(),
    };
    if !cfg.valid_window() {
        return Err(error(Error::new(
            "invalid_config",
            "config",
            ID,
            "历史、预测和通道数须为正，窗口须为正奇数",
        )));
    }
    let (channels, permit) = names(&channels, "channels", token)?;
    cfg.channels = channels;
    Ok((cfg, permit))
}

struct Window {
    data: Snapshot<f32>,
    valid: Option<Snapshot<bool>>,
}

struct WindowInput<'a, 'py> {
    data: &'a Array<'py>,
    valid: Option<&'a Bound<'py, PyArrayDyn<bool>>>,
}

impl<'a, 'py> WindowInput<'a, 'py> {
    fn check(batch: &'a Batch<'py>, field: &str, steps: usize, columns: usize) -> PyResult<Self> {
        let values = input::<f32>(&batch.0, field, ID)?;
        let shape = values.shape();
        if shape.len() != 3 || shape[0] == 0 || shape[1..] != [steps, columns] {
            return Err(invalid(field, "必须按非空批次、时间步、通道排列"));
        }
        let valid = batch
            .1
            .as_ref()
            .map(|mask| input::<bool>(mask, field, ID))
            .transpose()?;
        if valid.is_some_and(|mask| mask.shape() != shape) {
            return Err(invalid(field, "有效掩码必须与数据逐轴一致"));
        }
        Ok(Self {
            data: values,
            valid,
        })
    }

    fn mask_bytes(&self) -> usize {
        self.valid.map_or(0, |mask| {
            mask.len().saturating_add(size_of_val(mask.shape()))
        })
    }

    // 只有所有轴、列名和整批空间都已通过预检，才能取得数据和掩码。
    fn snapshot(self, token: &CancelToken, work: &mut Workspace) -> PyResult<Window> {
        Ok(Window {
            data: snapshot_with(self.data, token, |n| work.split_off(n))?,
            valid: self
                .valid
                .map(|mask| snapshot_with(mask, token, |n| work.split_off(n)))
                .transpose()?,
        })
    }
}

impl Window {
    fn tensor(self, work: &mut Workspace) -> Result<(Tensor, MemoryPermit), Error> {
        if let Some(mask) = self.valid {
            if mask.values.contains(&false) {
                return Err(Error::new(
                    "invalid_data",
                    "valid",
                    ID,
                    "DLinear 不接受缺失观测或监督",
                ));
            }
            drop((mask.values, mask.shape));
            work.reclaim(mask.permit)?;
            work.reclaim(mask._shape)?;
        }
        // Candle 接收并继续持有该维度向量；映射到模型权重时维度已由参数表预留。
        let mut data = self.data;
        data.permit.merge(data._shape)?;
        tensor(data.values, data.shape, data.permit)
    }
}

fn backend(_: candle_core::Error) -> Error {
    Error::new("tensor_error", "dlinear", ID, "CPU float32 张量转换失败")
}

fn tensor(
    values: Vec<f32>,
    shape: Vec<usize>,
    permit: MemoryPermit,
) -> Result<(Tensor, MemoryPermit), Error> {
    let value = Tensor::from_vec(values, shape, &Device::Cpu).map_err(backend)?;
    Ok((value, permit))
}

const AXES: usize = size_of::<[usize; 3]>();
const TRACE: usize = 7;

fn index_bytes(count: usize) -> usize {
    count.saturating_mul(size_of::<(&str, Snapshot<f32>)>())
}

// 每对投影矩阵和偏置共三个轴；分解、预测及输入梯度各有三个轴。
fn output_headers(parameters: usize, trace: usize) -> usize {
    index_bytes(parameters + trace).saturating_add((parameters / 2 + trace).saturating_mul(AXES))
}

// 掩码只在快照阶段存在，张量交付时复用已经释放的输入和求解工作区。
fn batch_space(
    model: &DLinear,
    history: &WindowInput<'_, '_>,
    training: Option<(&WindowInput<'_, '_>, &Sgd)>,
    ctx: &RunContext,
) -> Result<Workspace, Error> {
    let shape = Shapes::new(model.config(), history.data.shape()[0]);
    let (input, masks, compute, delivery) = if let Some((target, optimizer)) = training {
        let (work, candidate) = optimizer.working_set(&shape);
        let (_, backward) = shape.backward();
        let exported = bytes(candidate + backward + shape.backward_values())?;
        (
            bytes(shape.history + shape.future)?.saturating_add(2 * AXES),
            history.mask_bytes().saturating_add(target.mask_bytes()),
            bytes(work)?,
            exported.saturating_add(output_headers(model.parameters().iter().len(), TRACE)),
        )
    } else {
        (
            bytes(shape.history)?.saturating_add(AXES),
            history.mask_bytes(),
            bytes(shape.inference())?,
            bytes(shape.future + shape.future)?.saturating_add(AXES),
        )
    };
    Workspace::reserve(ctx, input.saturating_add(masks.max(compute)).max(delivery))
}

// 只在导出时复制一次数值，形状和索引的临时空间不随 NumPy 视图常驻。
fn export(
    value: TensorView<'_>,
    token: &CancelToken,
    work: &mut Workspace,
) -> Result<Snapshot<f32>, Error> {
    token.ctx.check()?;
    Snapshot::copy_from(
        token,
        value.dims(),
        "tensor_to_numpy",
        |bytes| work.split_off(bytes),
        || value.to_flat_vec().map_err(backend),
    )
}

fn named<'a, 'v>(
    values: impl ExactSizeIterator<Item = (&'a str, TensorView<'v>)>,
    token: &CancelToken,
    work: &mut Workspace,
) -> Result<Outputs<'a>, Error> {
    let permit = work.split_off(index_bytes(values.len()))?;
    let mut items = Vec::with_capacity(values.len());
    for (key, value) in values {
        items.push((key, export(value, token, work)?));
    }
    Ok(Outputs {
        items,
        _permit: permit,
    })
}

fn freeze(py: Python<'_>, data: Snapshot<f32>) -> PyResult<Array<'_>> {
    view(py, data.values, &data.shape, data.permit)
}

fn dictionary<'py>(
    py: Python<'py>,
    values: Outputs<'_>,
    token: &CancelToken,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    for (name, value) in values.items {
        token.ctx.check().map_err(error)?;
        result.set_item(name, freeze(py, value)?)?;
    }
    token.deliver(result)
}

#[pyclass(name = "DLinear", module = "industrytslib_rs._native")]
struct PyDLinear {
    model: DLinear,
    permit: MemoryPermit,
    token: CancelToken,
}

impl PyDLinear {
    // 模型始终由创建它的令牌持有。不同请求借用同一模型时也要满足自己的整份预算。
    fn borrow_model(&self, ctx: &RunContext) -> PyResult<Option<MemoryPermit>> {
        if self.permit.bytes_in(ctx) != 0 {
            return Ok(None);
        }
        ctx.reserve(self.permit.bytes()).map(Some).map_err(error)
    }

    fn history<'a, 'py>(
        &self,
        batch: &'a Batch<'py>,
        channels: &Bound<'_, PyAny>,
        copy: bool,
        token: &CancelToken,
    ) -> PyResult<WindowInput<'a, 'py>> {
        token.ctx.check().map_err(error)?;
        require_copy(copy)?;
        let cfg = self.model.config();
        let mismatch = || invalid("channels", "通道名称和顺序须与模型一致");
        if !(channels.is_exact_instance_of::<PyList>()
            || channels.is_exact_instance_of::<PyTuple>())
        {
            return Err(mismatch());
        }
        check_names(&token.ctx, channels, &cfg.channels, mismatch)?;
        WindowInput::check(batch, "x", cfg.seq_len, cfg.channels.len())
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
        let token = token.cloned().unwrap_or_default();
        token.ctx.check().map_err(error)?;
        require_copy(copy)?;
        let (cfg, mut permit) = config(settings, &token)?;
        // 脱离解释器时只检查自有配置。回到解释器后才读取参数表及其可变数组。
        let plan = settings
            .py()
            .detach(|| cfg.prepare(&token.ctx))
            .map_err(error)?;
        let incompatible = || {
            error(Error::new(
                "invalid_model",
                "weights",
                ID,
                "需要与投影配置一致的具名参数字典",
            ))
        };
        let weights = weights.cast::<PyDict>().map_err(|_| incompatible())?;
        if weights.len() != plan.parameter_count() {
            return Err(incompatible());
        }
        let mut keys = 0usize;
        for (key, _) in weights.iter() {
            token.ctx.check().map_err(error)?;
            // 后续按投影名称查找，不能让键的相等比较改写已计量的参数表。
            if !key.is_exact_instance_of::<PyString>() {
                return Err(incompatible());
            }
            keys = keys.saturating_add(Text::new(&key).map_err(|_| incompatible())?.len());
        }
        let (metadata, scratch) =
            workspace::construction(plan.config(), weights.len(), keys).map_err(error)?;
        let total = permit.bytes_in(&token.ctx).saturating_add(metadata);
        permit = token.ctx.resize(permit, total).map_err(error)?;
        plan.check_shapes(|name, shape| {
            token.ctx.check().map_err(error)?;
            let value = weights.get_item(name)?.ok_or_else(incompatible)?;
            if input::<f32>(&value, "weights", ID)?.shape() != shape {
                return Err(incompatible());
            }
            Ok(())
        })?;
        // 全部投影验证通过后一次准入权重和替换最大矩阵的工作区。导入前不再申请额度。
        let values = workspace::bytes(workspace::parameters(plan.config())).map_err(error)?;
        let mut prepaid = token
            .ctx
            .reserve(values.saturating_add(scratch))
            .map_err(error)?;
        let mut parameters = Named::new();
        for (key, value) in weights.iter() {
            let array = input::<f32>(&value, "weights", ID)?;
            let data = snapshot_with(array, &token, |bytes| prepaid.split_off(bytes))?;
            let (value, storage) = tensor(data.values, data.shape, data.permit).map_err(error)?;
            permit.merge(storage).map_err(error)?;
            // 张量的形状已计入参数表，归还快照阶段借用的临时额度。
            prepaid.merge(data._shape).map_err(error)?;
            let start = Instant::now();
            let name = Text::new(&key).map_err(|_| incompatible())?.owned();
            token.record_copy("parameter_names", name.len(), start.elapsed());
            parameters.insert(name, value);
        }
        // 构造器逐个用私有变量替换输入张量，常驻部分沿用快照许可。
        let model = compute(settings.py(), &token, |_| {
            plan.import(parameters).map_err(|_| {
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
            permit,
            token,
        })
    }

    #[staticmethod]
    fn load_inference(
        settings: &Bound<'_, PyAny>,
        directory: PathBuf,
        token: Option<&CancelToken>,
    ) -> PyResult<Self> {
        let token = token.cloned().unwrap_or_default();
        let (cfg, _expected) = config(settings, &token)?;
        let (model, permit) = compute(settings.py(), &token, |ctx| {
            DLinear::load_reserved(&directory, &cfg, ctx)
        })?;
        Ok(Self {
            model,
            permit,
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
        let _borrow = self.borrow_model(&token.ctx)?;
        let model = &self.model;
        crate::package::publish(py, token, &directory, ID, |ctx, staged| {
            model.save_inference_with_context(staged, ctx)
        })
    }

    fn parameters<'py>(
        &self,
        py: Python<'py>,
        token: Option<&CancelToken>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let token = token.unwrap_or(&self.token);
        let model = &self.model;
        let _borrow = self.borrow_model(&token.ctx)?;
        let data = compute(py, token, |ctx| {
            let params = model.parameters().iter();
            let capacity = bytes(workspace::parameters(model.config()))?
                .saturating_add(output_headers(params.len(), 0));
            let mut work = Workspace::reserve(ctx, capacity)?;
            named(params, token, &mut work)
        })?;
        dictionary(py, data, token)
    }

    fn predict<'py>(
        &self,
        x: Batch<'py>,
        channels: &Bound<'py, PyAny>,
        copy: bool,
        token: Option<&CancelToken>,
    ) -> PyResult<Array<'py>> {
        let py = x.0.py();
        let token = token.unwrap_or(&self.token);
        let history = self.history(&x, channels, copy, token)?;
        let model = &self.model;
        let borrowed = self.borrow_model(&token.ctx)?;
        let mut work = batch_space(model, &history, None, &token.ctx).map_err(error)?;
        let history = history.snapshot(token, &mut work)?;
        let resident = borrowed.as_ref().unwrap_or(&self.permit);
        let data = compute(py, token, |ctx| {
            let (x, input) = history.tensor(&mut work)?;
            let paid = BatchPermits {
                model: resident,
                data: &input,
            };
            let result = model.forward_reserved(&x, ctx, Some((paid, &mut work)))?;
            drop(x);
            work.reclaim(input)?;
            export(result.values(), token, &mut work)
        })?;
        token.deliver(freeze(py, data)?)
    }

    fn step<'py>(
        &mut self,
        x: Batch<'py>,
        target: Batch<'py>,
        channels: &Bound<'py, PyAny>,
        lr: &Bound<'py, PyAny>,
        copy: bool,
        token: Option<&CancelToken>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let py = x.0.py();
        let token = token.unwrap_or(&self.token);
        token.ctx.check().map_err(error)?;
        let lr = crate::scalar::float32(lr, || {
            error(Error::new(
                "invalid_training",
                "optimizer",
                ID,
                "学习率须为 float32 实数，整数必须能精确表示",
            ))
        })?;
        let mut optimizer = Sgd::new(lr, 0.).map_err(error)?;
        let history = self.history(&x, channels, copy, token)?;
        let cfg = self.model.config();
        let target = WindowInput::check(&target, "target", cfg.pred_len, cfg.channels.len())?;
        if target.data.shape()[0] != history.data.shape()[0] {
            return Err(invalid("target", "监督批次与历史批次不一致"));
        }
        let borrowed = self.borrow_model(&token.ctx)?;
        let mut work = batch_space(
            &self.model,
            &history,
            Some((&target, &optimizer)),
            &token.ctx,
        )
        .map_err(error)?;
        let history = history.snapshot(token, &mut work)?;
        let target = target.snapshot(token, &mut work)?;
        // 浅克隆共享旧投影。更新后的模型、前向、梯度和 Python 视图全部就绪才提交。
        let resident = borrowed.as_ref().unwrap_or(&self.permit);
        let model = &self.model;
        let (loss, arrays, gradients, staged) = compute(py, token, |ctx| {
            let mut candidate = model.clone();
            let (x, mut input) = history.tensor(&mut work)?;
            let (target, supervision) = target.tensor(&mut work)?;
            input.merge(supervision)?;
            let paid = BatchPermits {
                model: resident,
                data: &input,
            };
            let (step, permit) = optimizer.step_reserved(
                ctx,
                &mut candidate,
                &x,
                &target,
                Some((paid, &mut work)),
            )?;
            // 错误或取消时先释放候选，再归还许可；成功时保留到所有视图冻结之后。
            let staged = (candidate, permit);
            drop((x, target));
            work.reclaim(input)?;
            let trace: [(_, _); TRACE] = [
                ("padded", step.padded()),
                ("residual", step.residual()),
                ("trend", step.trend()),
                ("seasonal_projection", step.seasonal_projection()),
                ("trend_projection", step.trend_projection()),
                ("prediction", step.prediction()),
                ("input_gradient", step.input_gradient()),
            ];
            let arrays = named(trace.into_iter(), token, &mut work)?;
            // 梯度按同一具名参数表构造，两张有序表逐项对应；借用模型名称至字典冻结。
            let gradients = model
                .parameters()
                .iter()
                .zip(step.gradients())
                .map(|((key, _), (_, value))| (key, value));
            let gradients = named(gradients, token, &mut work)?;
            Ok((step.loss(), arrays, gradients, staged))
        })?;
        let result = dictionary(py, arrays, token)?;
        result.set_item("gradients", dictionary(py, gradients, token)?)?;
        result.set_item("loss", loss)?;
        token.ctx.check().map_err(error)?;
        self.model = staged.0;
        Ok(result)
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDLinear>()
}
