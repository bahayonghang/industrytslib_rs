use candle_core::{Tensor, Var};
use its_core::{Error, MemoryPermit, RunContext};
use its_models::dlinear::{DLinear, Forward, ID, Named, check_finite};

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
pub struct Step {
    forward: Forward,
    loss: f32,
    input_gradient: Tensor,
    gradients: Named,
    _permit: MemoryPermit,
}

/// 只借用张量。`to_vec*` 按逻辑维度拷出独立数值，不转交 Candle 存储。
///
/// ```compile_fail,E0308
/// use its_train::dlinear::Step;
/// fn retain(step: &Step) -> candle_core::Tensor {
///     step.input_gradient().clone()
/// }
/// ```
#[derive(Clone, Copy)]
pub struct TensorView<'a>(&'a Tensor);

impl<'a> From<&'a Tensor> for TensorView<'a> {
    fn from(tensor: &'a Tensor) -> Self {
        Self(tensor)
    }
}

impl TensorView<'_> {
    pub fn dims(&self) -> &[usize] {
        self.0.dims()
    }

    pub fn to_vec1(&self) -> candle_core::Result<Vec<f32>> {
        self.0.to_vec1()
    }

    pub fn to_vec2(&self) -> candle_core::Result<Vec<Vec<f32>>> {
        self.0.to_vec2()
    }

    pub fn to_vec3(&self) -> candle_core::Result<Vec<Vec<Vec<f32>>>> {
        self.0.to_vec3()
    }
}

impl Step {
    pub fn loss(&self) -> f32 {
        self.loss
    }

    pub fn padded(&self) -> TensorView<'_> {
        TensorView(&self.forward.parts.padded)
    }

    pub fn residual(&self) -> TensorView<'_> {
        TensorView(&self.forward.parts.residual)
    }

    pub fn trend(&self) -> TensorView<'_> {
        TensorView(&self.forward.parts.trend)
    }

    pub fn seasonal_projection(&self) -> TensorView<'_> {
        TensorView(&self.forward.seasonal_projection)
    }

    pub fn trend_projection(&self) -> TensorView<'_> {
        TensorView(&self.forward.trend_projection)
    }

    pub fn prediction(&self) -> TensorView<'_> {
        TensorView(&self.forward.prediction)
    }

    pub fn input_gradient(&self) -> TensorView<'_> {
        TensorView(&self.input_gradient)
    }

    pub fn gradient(&self, name: &str) -> Option<TensorView<'_>> {
        self.gradients.get(name).map(TensorView)
    }

    pub fn gradients(&self) -> impl Iterator<Item = (&str, TensorView<'_>)> {
        self.gradients
            .iter()
            .map(|(name, tensor)| (name.as_str(), TensorView(tensor)))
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
        // 外部 Var 仍可被调用方覆写，不能让补边结果共享它的存储。
        let x = Var::from_tensor(&input.detach())?;
        let mut forward = model.forward(&x)?;
        check_finite(target)?;
        // 监督是本步的常量，不沿调用方的计算图反传。
        let mse = candle_nn::loss::mse(&forward.prediction, &target.detach())?;
        check_finite(&mse)?;
        let loss = mse.to_scalar::<f32>()?;
        let grads = mse.backward()?;
        // 输出只保留数值，不能经由求导图继续持有旧权重和滑窗累加中间量。
        drop(mse);
        forward.parts.padded = forward.parts.padded.detach();
        forward.parts.trend = forward.parts.trend.detach();
        forward.parts.residual = forward.parts.residual.detach();
        forward.seasonal_projection = forward.seasonal_projection.detach();
        forward.trend_projection = forward.trend_projection.detach();
        forward.prediction = forward.prediction.detach();
        let gradient = |tensor: &Tensor| -> candle_core::Result<Tensor> {
            let Some(grad) = grads.get(tensor) else {
                candle_core::bail!("缺少 DLinear 反传梯度")
            };
            check_finite(grad)?;
            Ok(grad.detach())
        };
        let input_gradient = gradient(&x)?;
        let mut gradients = Named::new();
        for (name, value) in model.parameters() {
            gradients.insert(name.clone(), gradient(value)?);
        }
        drop(grads);
        drop(x);
        let mut velocity = Named::new();
        let mut weights = Named::new();
        for (name, grad) in &gradients {
            let direction = if let Some(previous) = self.velocity.get(name) {
                grad.add(&previous.affine(self.momentum.into(), 0.)?)?
            } else {
                grad.clone()
            };
            let update = direction.affine(self.lr.into(), 0.)?;
            weights.insert(
                name.clone(),
                model.parameters()[name].detach().sub(&update)?,
            );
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
