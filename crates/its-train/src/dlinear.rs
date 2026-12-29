use candle_core::{Tensor, Var};
use its_core::{Error, RunContext};
use its_models::dlinear::{DLinear, Forward, ID, Named, check_finite};

mod epoch;
pub use epoch::{Batch, Data, Epoch, Settings, Trainer};

pub struct Step {
    pub forward: Forward,
    pub loss: f32,
    pub input_gradient: Tensor,
    pub gradients: Named,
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
        let (step, updated, velocity) = self.compute(model, input, target).map_err(backend)?;
        run.check()?;
        *model = updated;
        self.velocity = velocity;
        Ok(step)
    }

    fn compute(
        &self,
        model: &DLinear,
        input: &Tensor,
        target: &Tensor,
    ) -> candle_core::Result<(Step, DLinear, Named)> {
        let x = Var::from_tensor(input)?;
        let forward = model.forward(&x)?;
        if target.dims() != forward.prediction.dims() {
            candle_core::bail!("监督必须与预测的批次、时间和通道逐轴一致")
        }
        check_finite(target)?;
        let mse = candle_nn::loss::mse(&forward.prediction, target)?;
        check_finite(&mse)?;
        let loss = mse.to_scalar::<f32>()?;
        let grads = mse.backward()?;
        let gradient = |tensor: &Tensor| -> candle_core::Result<Tensor> {
            let Some(grad) = grads.get(tensor) else {
                candle_core::bail!("缺少 DLinear 反传梯度")
            };
            check_finite(grad)?;
            Ok(grad.detach())
        };
        let input_gradient = gradient(&x)?;
        let mut gradients = Named::new();
        let mut velocity = Named::new();
        let mut weights = Named::new();
        for (name, value) in model.parameters() {
            let grad = gradient(value)?;
            let direction = if let Some(previous) = self.velocity.get(name) {
                grad.add(&previous.affine(self.momentum.into(), 0.)?)?
            } else {
                grad.clone()
            };
            let update = direction.affine(self.lr.into(), 0.)?;
            weights.insert(name.clone(), value.detach().sub(&update)?);
            gradients.insert(name.clone(), grad);
            if self.momentum != 0. {
                velocity.insert(name.clone(), direction);
            }
        }
        let updated = DLinear::from_named(model.config().clone(), weights)?;
        let step = Step {
            forward,
            loss,
            input_gradient,
            gradients,
        };
        Ok((step, updated, velocity))
    }
}
