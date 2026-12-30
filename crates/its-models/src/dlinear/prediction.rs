use candle_core::{CpuStorage, Device, Storage, Tensor, Var};
use its_core::{Error, MemoryPermit, RunContext};

use super::workspace::{BatchPermits, Shapes, Workspace, batch_bytes, bytes, resident, storage};
use super::{DLinear, Forward, ID, Named, NamedView, TensorView, check_finite};

pub(super) fn backend(error: candle_core::Error) -> Error {
    Error::new("tensor_error", "dlinear", ID, error.to_string())
}

/// 数值视图不能移出或克隆底层存储；计算图在归还临时许可之前释放。
///
/// ```compile_fail,E0308
/// use its_models::dlinear::Prediction;
/// fn escape(result: &Prediction) -> candle_core::Tensor {
///     result.values().clone()
/// }
/// ```
pub struct Prediction {
    values: Tensor,
    _permit: MemoryPermit,
}

impl Prediction {
    pub fn values(&self) -> TensorView<'_> {
        TensorView::from(&self.values)
    }
}

/// 仅把连续的预测值交给非张量调用方，输出保留独立的字节许可。
#[derive(Debug)]
pub struct FlatPrediction {
    values: Vec<f64>,
    _permit: MemoryPermit,
}

impl FlatPrediction {
    pub fn values(&self) -> &[f64] {
        &self.values
    }
}

pub(super) struct Derivatives {
    pub forward: Forward,
    pub loss: f32,
    pub input_gradient: Tensor,
    pub gradients: Named,
}

/// 临时梯度需要独占整批工作区，导出时只转交实际结果的份额。
pub struct Pending<'a> {
    workspace: &'a mut Workspace,
    result: usize,
}

/// 独立反传持有结果许可；训练中的临时反传独占本批工作区，不能跨批保留。
pub struct Backward<P = MemoryPermit> {
    data: Derivatives,
    permit: P,
}

impl<P> Backward<P> {
    pub fn loss(&self) -> f32 {
        self.data.loss
    }
    pub fn padded(&self) -> TensorView<'_> {
        TensorView::from(&self.data.forward.parts.padded)
    }
    pub fn residual(&self) -> TensorView<'_> {
        TensorView::from(&self.data.forward.parts.residual)
    }
    pub fn trend(&self) -> TensorView<'_> {
        TensorView::from(&self.data.forward.parts.trend)
    }
    pub fn seasonal_projection(&self) -> TensorView<'_> {
        TensorView::from(&self.data.forward.seasonal_projection)
    }
    pub fn trend_projection(&self) -> TensorView<'_> {
        TensorView::from(&self.data.forward.trend_projection)
    }
    pub fn prediction(&self) -> TensorView<'_> {
        TensorView::from(&self.data.forward.prediction)
    }
    pub fn input_gradient(&self) -> TensorView<'_> {
        TensorView::from(&self.data.input_gradient)
    }
    pub fn gradient(&self, name: &str) -> Option<TensorView<'_>> {
        self.data.gradients.get(name).map(TensorView::from)
    }
    pub fn gradients(&self) -> impl ExactSizeIterator<Item = (&str, TensorView<'_>)> {
        NamedView::from(&self.data.gradients).iter()
    }
}

impl DLinear {
    /// 输入和输出均为连续的批、时间、通道。转换与前向共用一次许可，不重复计算输入。
    pub fn predict_flat(&self, input: &[f64], run: &RunContext) -> Result<FlatPrediction, Error> {
        self.project_flat(input, run, resident(self))
    }

    pub(super) fn project_flat(
        &self,
        input: &[f64],
        run: &RunContext,
        parameters: std::num::Saturating<usize>,
    ) -> Result<FlatPrediction, Error> {
        run.check()?;
        let invalid = |reason| Error::new("invalid_data", "input", ID, reason);
        let channels = self.config.channels.len();
        let steps = self.config.seq_len;
        let width = steps
            .checked_mul(channels)
            .ok_or_else(|| invalid("历史窗口维度溢出"))?;
        if input.is_empty() || !input.len().is_multiple_of(width) {
            return Err(invalid("输入必须包含完整历史窗口"));
        }
        let batch = input.len() / width;
        let shape = Shapes::new(self.config(), batch);
        let result = shape.future + shape.future;
        // 原预测、可能的连续化副本与 f64 结果在拷出时共存。
        let peak = parameters + shape.history + shape.inference().max(result + result);
        let mut permit = run.reserve(bytes(peak)?)?;
        let mut raw = Vec::with_capacity(input.len());
        for block in input.chunks(4096) {
            run.check()?;
            for &x in block {
                let x = x as f32;
                if !x.is_finite() {
                    return Err(invalid("输入超出有限 float32 范围"));
                }
                raw.push(x);
            }
        }
        let x = Tensor::from_vec(raw, (batch, steps, channels), &Device::Cpu).map_err(backend)?;
        run.check()?;
        let prediction = self.evaluate(&x, false).map_err(backend)?.prediction;
        run.check()?;
        let contiguous = prediction.contiguous().map_err(backend)?;
        let (storage, layout) = contiguous.storage_and_layout();
        let Storage::Cpu(CpuStorage::F32(source)) = &*storage else {
            return Err(invalid("预测必须是 CPU float32"));
        };
        let start = layout.start_offset();
        let mut values = Vec::with_capacity(prediction.elem_count());
        for block in source[start..start + prediction.elem_count()].chunks(4096) {
            run.check()?;
            values.extend(block.iter().copied().map(f64::from));
        }
        run.check()?;
        Ok(FlatPrediction {
            values,
            _permit: permit.split_off(bytes(result)?)?,
        })
    }

    /// 独立推理与重载后的推理均在本次请求内核算输入整块、模型及工作区。
    pub fn forward(&self, input: &Tensor, run: &RunContext) -> Result<Prediction, Error> {
        self.forward_reserved(input, run, None)
    }

    /// 借用已有快照和模型许可，不把输入的底层存储再计入前向工作区。
    pub fn forward_reserved(
        &self,
        input: &Tensor,
        run: &RunContext,
        prepaid: Option<(BatchPermits<'_>, &mut Workspace)>,
    ) -> Result<Prediction, Error> {
        run.check()?;
        let shape = Shapes::batch(self, input, None)?;
        let (paid, workspace) = prepaid.unzip();
        let peak = batch_bytes(run, self, [input], shape.inference(), paid)?;
        let mut local;
        let workspace = if let Some(workspace) = workspace {
            workspace.check(run, peak)?;
            workspace
        } else {
            local = Workspace::reserve(run, peak)?;
            &mut local
        };
        let values = self
            .evaluate(&input.detach(), false)
            .map_err(backend)?
            .prediction;
        let result = Prediction {
            values,
            _permit: workspace.split_off(bytes(shape.future)?)?,
        };
        run.check()?;
        Ok(result)
    }

    /// 用调用方指定的预测梯度求输入梯度，既不公开求导图也不对模型参数求导。
    pub fn input_gradient(
        &self,
        input: &Tensor,
        upstream: &Tensor,
        run: &RunContext,
    ) -> Result<Prediction, Error> {
        run.check()?;
        let shape = Shapes::batch(self, input, Some(upstream))?;
        let peak = storage([input, upstream])? + resident(self) + shape.backprop();
        let mut permit = run.reserve(bytes(peak)?)?;
        let compute = || -> candle_core::Result<Tensor> {
            check_finite(upstream)?;
            let x = Var::from_tensor(&input.detach())?;
            let output = self.evaluate(&x, false)?.prediction;
            let grads = output.mul(&upstream.detach())?.sum_all()?.backward()?;
            let Some(gradient) = grads.get(&x) else {
                candle_core::bail!("缺少 DLinear 输入梯度")
            };
            check_finite(gradient)?;
            Ok(gradient.detach())
        };
        let values = compute().map_err(backend)?;
        let result = Prediction {
            values,
            _permit: permit.split_off(bytes(shape.history)?)?,
        };
        run.check()?;
        Ok(result)
    }

    pub fn backward_mse(
        &self,
        input: &Tensor,
        target: &Tensor,
        run: &RunContext,
    ) -> Result<Backward, Error> {
        run.check()?;
        let (peak, result) = backward_plan(run, self, input, target, None)?;
        let mut permit = run.reserve(peak)?;
        let data = self.differentiate(input, target).map_err(backend)?;
        let output = Backward {
            data,
            permit: permit.split_off(result)?,
        };
        run.check()?;
        Ok(output)
    }
}

fn backward_plan(
    run: &RunContext,
    model: &DLinear,
    input: &Tensor,
    target: &Tensor,
    prepaid: Option<BatchPermits<'_>>,
) -> Result<(usize, usize), Error> {
    let shape = Shapes::batch(model, input, Some(target))?;
    let (peak, result) = shape.backward();
    Ok((
        batch_bytes(run, model, [input, target], peak, prepaid)?,
        bytes(result)?,
    ))
}

impl Workspace {
    pub fn backward_mse(
        &mut self,
        model: &DLinear,
        input: &Tensor,
        target: &Tensor,
    ) -> Result<Backward<Pending<'_>>, Error> {
        self.backward_reserved(model, input, target, None)
    }

    /// 工作区的容量复核与训练准入必须引用相同的快照许可。
    pub fn backward_reserved(
        &mut self,
        model: &DLinear,
        input: &Tensor,
        target: &Tensor,
        prepaid: Option<BatchPermits<'_>>,
    ) -> Result<Backward<Pending<'_>>, Error> {
        self.run.check()?;
        let (required, result) = backward_plan(&self.run, model, input, target, prepaid)?;
        self.check(&self.run, required)?;
        let data = model.differentiate(input, target).map_err(backend)?;
        self.run.check()?;
        Ok(Backward {
            data,
            permit: Pending {
                workspace: self,
                result,
            },
        })
    }
}

impl Backward<Pending<'_>> {
    /// 在预留的更新阶段生成独立方向，不向优化器交出梯度或求导图的别名。
    pub fn direction(
        &self,
        name: &str,
        scale: f32,
        previous: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        self.permit.workspace.run.check()?;
        let Some(gradient) = self.data.gradients.get(name) else {
            return Err(Error::new(
                "invalid_training",
                "gradient",
                ID,
                "缺少参数梯度",
            ));
        };
        if let Some(previous) = previous {
            if previous.dims() != gradient.dims() {
                return Err(Error::new(
                    "invalid_training",
                    "optimizer",
                    ID,
                    "更新方向维度不符",
                ));
            }
            let scaled = previous
                .detach()
                .affine(scale.into(), 0.)
                .map_err(backend)?;
            gradient.add(&scaled).map_err(backend)
        } else if scale == 1. {
            gradient.copy().map_err(backend)
        } else {
            gradient.affine(scale.into(), 0.).map_err(backend)
        }
    }

    /// 单步导出时才分离结果许可，整轮内只借用工作区。
    pub fn retain(self) -> Result<Backward, Error> {
        self.permit.workspace.run.check()?;
        let permit = self.permit.workspace.split_off(self.permit.result)?;
        Ok(Backward {
            data: self.data,
            permit,
        })
    }
}
