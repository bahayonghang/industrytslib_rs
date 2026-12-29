use super::{Scan, Signal, State, Weights, finite, invalid};
use its_core::{Error, MemoryPermit};

/// u 同时是跳接输入、状态写入输入和投影输入，因此保留三条路径的梯度和。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepGradient {
    pub u: Signal,
    pub delta: Signal,
    pub b: [f32; 3],
    pub c: [f32; 3],
    pub state: State,
}

/// a 为实际扫描参数的梯度，gradients.a_log 为链式求导后的参数梯度。
#[derive(Debug)]
pub struct Training {
    pub loss: f32,
    pub initial: State,
    pub a: State,
    pub gradients: Weights,
    pub updated_weights: Weights,
    steps: Vec<StepGradient>,
    _permit: MemoryPermit,
}

impl Training {
    pub fn steps(&self) -> &[StepGradient] {
        &self.steps
    }
}

impl Scan<'_> {
    /// 对所有时刻和通道取均方损失，反向贯穿块边界，然后一次性更新共享参数。
    pub fn mse_sgd(&self, target: &[Signal], lr: f32) -> Result<Training, Error> {
        self.context.check()?;
        if target.len() != self.input.len() {
            return Err(invalid("target", "监督长度与输入不一致"));
        }
        if !lr.is_finite() || lr <= 0. {
            return Err(invalid("lr", "学习率必须是有限正数"));
        }
        let count = (target.len() * 2) as f32;
        let permit = self
            .context
            .reserve(target.len() * size_of::<StepGradient>())?;
        let mut steps = vec![StepGradient::default(); target.len()];
        let mut gradients = Weights::default();
        let mut a = State::default();
        let mut carry = State::default();
        let mut loss = 0.;
        let mut end = target.len();
        for &len in self.blocks.iter().rev() {
            self.context.check()?;
            for t in (end - len..end).rev() {
                let step = &self.steps[t];
                let g = &mut steps[t];
                let prev = self.before(t);
                let u = self.input[t];
                finite(target[t], "target")?;
                for d in 0..2 {
                    let residual = step.prediction[d] - target[t][d];
                    loss += residual * residual;
                    let dy = (2. / count) * residual;
                    gradients.d[d] += dy * u[d];
                    let mut d_write = 0.;
                    for n in 0..3 {
                        // 当前读出和下一时刻的递推共同决定状态梯度；块首也不能截断。
                        g.c[n] += dy * step.state[d][n];
                        let ds = carry[d][n] + step.c[n] * dy;
                        g.state[d][n] = ds;
                        carry[d][n] = ds * step.decay[d][n];
                        let exponent = ds * prev[d][n] * step.decay[d][n];
                        a[d][n] += exponent * step.delta[d];
                        g.delta[d] += exponent * self.a[d][n];
                        g.b[n] += ds * (step.delta[d] * u[d]);
                        d_write += ds * step.b[n];
                    }
                    g.delta[d] += d_write * u[d];
                    g.u[d] = dy * self.weights.d[d] + d_write * step.delta[d];
                }
                self.project_backward(u, step.rank, step.delta, g, &mut gradients);
                finite(
                    g.u.into_iter()
                        .chain(g.delta)
                        .chain(g.b)
                        .chain(g.c)
                        .chain(g.state.into_iter().flatten()),
                    "scan_gradients",
                )?;
            }
            end -= len;
        }
        loss /= count;
        finite([loss], "loss")?;
        finite(carry.into_iter().flatten(), "initial_gradient")?;
        for (d, row) in a.iter().enumerate() {
            for (n, da) in row.iter().enumerate() {
                gradients.a_log[d][n] = da * self.a[d][n];
            }
        }
        gradients.check("gradients")?;
        let updated_weights = self.weights.sgd(&gradients, lr);
        updated_weights.check("updated_weights")?;
        self.context.check()?;
        Ok(Training {
            loss,
            initial: carry,
            a,
            gradients,
            updated_weights,
            steps,
            _permit: permit,
        })
    }

    fn project_backward(
        &self,
        u: Signal,
        rank: f32,
        delta: Signal,
        g: &mut StepGradient,
        gradients: &mut Weights,
    ) {
        let mut d_rank = 0.;
        for (d, dt) in delta.into_iter().enumerate() {
            // 由 softplus 输出反推导数 1-exp(-dt)，避免小步长时的相消误差。
            let dz = g.delta[d] * -(-dt).exp_m1();
            gradients.dt_bias[d] += dz;
            gradients.dt_proj[d][0] += dz * rank;
            d_rank += dz * self.weights.dt_proj[d][0];
        }
        for (i, unprojected) in std::iter::once(d_rank).chain(g.b).chain(g.c).enumerate() {
            for (d, input) in u.into_iter().enumerate() {
                gradients.x_proj[i][d] += unprojected * input;
                g.u[d] += unprojected * self.weights.x_proj[i][d];
            }
        }
    }
}

impl Weights {
    fn sgd(&self, g: &Weights, lr: f32) -> Weights {
        let mut out = self.clone();
        let update = |weight: &mut f32, grad| *weight = (-lr).mul_add(grad, *weight);
        for d in 0..2 {
            update(&mut out.d[d], g.d[d]);
            update(&mut out.dt_bias[d], g.dt_bias[d]);
            update(&mut out.dt_proj[d][0], g.dt_proj[d][0]);
            for n in 0..3 {
                update(&mut out.a_log[d][n], g.a_log[d][n]);
            }
            for i in 0..7 {
                update(&mut out.x_proj[i][d], g.x_proj[i][d]);
            }
        }
        out
    }
}
