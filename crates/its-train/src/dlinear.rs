use std::sync::Arc;

use candle_core::Tensor;
use its_core::{Error, MemoryPermit, RunContext};
use its_models::dlinear::workspace::{BatchPermits, Workspace};
use its_models::dlinear::{Backward, DLinear, ID, Named, NamedView, Pending};

mod epoch;
mod workspace;
pub use epoch::{Batch, Data, Epoch, Settings, Trainer};

/// 训练结果持有内存许可，不能单独移走前向张量或克隆其共享存储。
///
/// ```compile_fail,E0616
/// use its_train::dlinear::Step;
/// fn take(step: Step) -> candle_core::Tensor {
///     step.backward.data.forward.prediction
/// }
/// ```
///
/// ```compile_fail,E0616
/// use its_train::dlinear::Step;
/// fn retain(step: &Step) -> candle_core::Tensor {
///     step.backward.data.input_gradient.clone()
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
    backward: Backward,
}

impl std::ops::Deref for Step {
    type Target = Backward;

    fn deref(&self) -> &Backward {
        &self.backward
    }
}

struct Update<'a> {
    model: DLinear,
    velocity: Arc<Named>,
    backward: Backward<Pending<'a>>,
}

#[derive(Clone)]
pub struct Sgd {
    lr: f32,
    momentum: f32,
    velocity: Arc<Named>,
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
            velocity: Arc::default(),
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
        self.step_reserved(run, model, input, target, None)
            .map(|(step, _)| step)
    }

    /// 更新许可从同一批工作区分出。调用方在发布候选之前继续持有，提交后由常驻许可接管。
    pub fn step_reserved(
        &mut self,
        run: &RunContext,
        model: &mut DLinear,
        input: &Tensor,
        target: &Tensor,
        prepaid: Option<(BatchPermits<'_>, &mut Workspace)>,
    ) -> Result<(Step, MemoryPermit), Error> {
        run.check()?;
        if !self.velocity.is_empty()
            && !model
                .parameters()
                .same_shapes(NamedView::from(self.velocity.as_ref()))
        {
            return Err(invalid("optimizer", "已有动量的参数名或形状与模型不符"));
        }
        let (paid, workspace) = prepaid.unzip();
        let plan = workspace::step(run, model, input, target, self, paid)?;
        let mut local;
        let workspace = if let Some(workspace) = workspace {
            workspace.check(run, plan.peak)?;
            workspace
        } else {
            local = Workspace::reserve(run, plan.peak)?;
            &mut local
        };
        let backward = workspace.backward_reserved(model, input, target, paid)?;
        let Update {
            model: updated,
            velocity,
            backward,
        } = self.update(model, backward)?;
        let step = Step {
            backward: backward.retain()?,
        };
        let candidate = workspace.split_off(plan.result)?;
        run.check()?;
        *model = updated;
        self.velocity = velocity;
        Ok((step, candidate))
    }

    fn compute<'a>(
        &self,
        workspace: &'a mut Workspace,
        model: &DLinear,
        input: &Tensor,
        target: &Tensor,
    ) -> Result<Update<'a>, Error> {
        self.update(model, workspace.backward_mse(model, input, target)?)
    }

    fn update<'a>(
        &self,
        model: &DLinear,
        backward: Backward<Pending<'a>>,
    ) -> Result<Update<'a>, Error> {
        let mut velocity = Named::new();
        let mut weights = Named::new();
        for (name, parameter) in model.parameters().iter() {
            let update = if self.momentum == 0. {
                backward.direction(name, self.lr, None)?
            } else {
                let direction = match self.velocity.get(name) {
                    Some(previous) => backward.direction(name, self.momentum, Some(previous))?,
                    None => backward.direction(name, 1., None)?,
                };
                let update = direction.affine(self.lr.into(), 0.).map_err(backend)?;
                velocity.insert(name.to_owned(), direction);
                update
            };
            weights.insert(
                name.to_owned(),
                parameter.subtract(&update).map_err(backend)?,
            );
        }
        Ok(Update {
            model: model.with_parameters(weights).map_err(backend)?,
            velocity: if self.momentum == 0. {
                Arc::clone(&self.velocity)
            } else {
                Arc::new(velocity)
            },
            backward,
        })
    }
}
