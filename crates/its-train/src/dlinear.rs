use candle_core::Tensor;
use its_core::{Error, MemoryPermit, RunContext};
use its_models::dlinear::{Backward, DLinear, Forward, ID, Named, NamedView, TensorView};

mod epoch;
mod workspace;
pub use epoch::{Batch, Data, Epoch, Settings, Trainer};

/// 训练结果持有内存许可，不能单独移走前向张量或克隆其共享存储。
///
/// ```compile_fail,E0616
/// use its_train::dlinear::Step;
/// fn take(step: Step) -> candle_core::Tensor {
///     step.forward.prediction
/// }
/// ```
///
/// ```compile_fail,E0616
/// use its_train::dlinear::Step;
/// fn retain(step: &Step) -> candle_core::Tensor {
///     step.input_gradient.clone()
/// }
/// ```
///
/// ```compile_fail,E0308
/// use its_train::dlinear::Step;
/// fn retain(step: &Step) -> candle_core::Tensor {
///     step.input_gradient().clone()
/// }
/// ```
pub struct Step {
    forward: Forward,
    loss: f32,
    input_gradient: Tensor,
    gradients: Named,
    _permit: MemoryPermit,
}

impl Step {
    pub fn loss(&self) -> f32 {
        self.loss
    }

    pub fn padded(&self) -> TensorView<'_> {
        TensorView::from(&self.forward.parts.padded)
    }

    pub fn residual(&self) -> TensorView<'_> {
        TensorView::from(&self.forward.parts.residual)
    }

    pub fn trend(&self) -> TensorView<'_> {
        TensorView::from(&self.forward.parts.trend)
    }

    pub fn seasonal_projection(&self) -> TensorView<'_> {
        TensorView::from(&self.forward.seasonal_projection)
    }

    pub fn trend_projection(&self) -> TensorView<'_> {
        TensorView::from(&self.forward.trend_projection)
    }

    pub fn prediction(&self) -> TensorView<'_> {
        TensorView::from(&self.forward.prediction)
    }

    pub fn input_gradient(&self) -> TensorView<'_> {
        TensorView::from(&self.input_gradient)
    }

    pub fn gradient(&self, name: &str) -> Option<TensorView<'_>> {
        self.gradients.get(name).map(TensorView::from)
    }

    pub fn gradients(&self) -> impl Iterator<Item = (&str, TensorView<'_>)> {
        NamedView::from(&self.gradients).iter()
    }
}

struct Update {
    model: DLinear,
    velocity: Named,
    forward: Forward,
    loss: f32,
    input_gradient: Tensor,
    gradients: Named,
}

#[derive(Clone)]
pub struct Sgd {
    lr: f32,
    momentum: f32,
    velocity: Named,
}

fn invalid(field: &str, reason: &str) -> Error {
    Error::new("invalid_training", field, ID, reason)
}

fn backend(error: candle_core::Error) -> Error {
    Error::new("tensor_error", "dlinear", ID, error.to_string())
}

impl Sgd {
    pub fn new(lr: f32, momentum: f32) -> Result<Self, Error> {
        if !lr.is_finite() || lr <= 0. || !(0.0..1.0).contains(&momentum) {
            return Err(invalid(
                "optimizer",
                "学习率须为有限正数，动量须在 [0, 1) 内",
            ));
        }
        Ok(Self {
            lr,
            momentum,
            velocity: Named::new(),
        })
    }

    /// 全批次均方误差；所有参数、梯度和新动量都通过校验后才提交更新。
    pub fn step(
        &mut self,
        run: &RunContext,
        model: &mut DLinear,
        input: &Tensor,
        target: &Tensor,
    ) -> Result<Step, Error> {
        run.check()?;
        if !self.velocity.is_empty()
            && !model
                .parameters()
                .same_shapes(NamedView::from(&self.velocity))
        {
            return Err(invalid("optimizer", "已有动量的参数名或形状与模型不符"));
        }
        let plan = workspace::step(model, input, target, self)?;
        let mut workspace = run.reserve(plan.peak)?;
        let mut update = self.compute(model, input, target).map_err(backend)?;
        // 首次更新的方向与梯度相同。公开返回梯度时，不能让可克隆的优化器
        // 在 Step 归还许可后继续持有那一块存储；整轮内部不导出梯度，无需拆分。
        if self.velocity.is_empty() {
            for direction in update.velocity.values_mut() {
                *direction = direction.copy().map_err(backend)?;
            }
        }
        let step = Step {
            forward: update.forward,
            loss: update.loss,
            input_gradient: update.input_gradient,
            gradients: update.gradients,
            _permit: workspace.split_off(plan.result)?,
        };
        run.check()?;
        *model = update.model;
        self.velocity = update.velocity;
        Ok(step)
    }

    fn compute(
        &self,
        model: &DLinear,
        input: &Tensor,
        target: &Tensor,
    ) -> candle_core::Result<Update> {
        let Backward {
            forward,
            loss,
            input_gradient,
            gradients,
        } = model.backward_mse(input, target)?;
        let mut velocity = Named::new();
        let mut weights = Named::new();
        for ((name, grad), (_, parameter)) in gradients.iter().zip(model.parameters().iter()) {
            let direction = if let Some(previous) = self.velocity.get(name) {
                grad.add(&previous.affine(self.momentum.into(), 0.)?)?
            } else {
                grad.clone()
            };
            let update = direction.affine(self.lr.into(), 0.)?;
            weights.insert(name.clone(), parameter.subtract(&update)?);
            if self.momentum != 0. {
                velocity.insert(name.clone(), direction);
            }
        }
        Ok(Update {
            model: DLinear::from_named(model.config().clone(), weights)?,
            velocity,
            forward,
            loss,
            input_gradient,
            gradients,
        })
    }
}
