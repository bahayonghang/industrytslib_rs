use candle_core::{Tensor, Var};
use its_core::{Error, MemoryPermit, RunContext};

use super::workspace::{Shapes, Workspace, bytes, resident, storage};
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
    pub fn gradients(&self) -> impl Iterator<Item = (&str, TensorView<'_>)> {
        NamedView::from(&self.data.gradients).iter()
    }
}

impl DLinear {
    /// 独立推理与重载后的推理均在本次请求内核算输入整块、模型及工作区。
    pub fn forward(&self, input: &Tensor, run: &RunContext) -> Result<Prediction, Error> {
        run.check()?;
        let shape = Shapes::batch(self, input, None)?;
        let peak = storage([input])? + resident(self) + shape.inference();
        let mut permit = run.reserve(bytes(peak)?)?;
        let values = self
            .evaluate(&input.detach(), false)
            .map_err(backend)?
            .prediction;
        let result = Prediction {
            values,
            _permit: permit.split_off(bytes(shape.future)?)?,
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
        let (peak, result) = backward_plan(self, input, target)?;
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
    model: &DLinear,
    input: &Tensor,
    target: &Tensor,
) -> Result<(usize, usize), Error> {
    let shape = Shapes::batch(model, input, Some(target))?;
    let (peak, result) = shape.backward();
    Ok((
        bytes(storage([input, target])? + resident(model) + peak)?,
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
        self.run.check()?;
        let (required, result) = backward_plan(model, input, target)?;
        self.check(required)?;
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
