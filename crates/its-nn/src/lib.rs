//! CPU f32 神经网络基础算子：包含选择性扫描参考算子、注意力共用算子与循环层。

#[cfg(feature = "attention")]
pub mod attention;
#[cfg(any(
    feature = "attention",
    feature = "conv",
    feature = "frequency",
    feature = "fusion"
))]
pub mod batch_norm;
#[cfg(feature = "conv")]
pub mod conv;
#[cfg(feature = "dlinear")]
pub mod decomposition;
#[cfg(feature = "frequency")]
pub mod frequency;
#[cfg(feature = "fusion")]
pub mod fusion;
#[cfg(feature = "mamba")]
pub mod mamba;
#[cfg(feature = "multiscale-mamba")]
pub mod multiscale_mamba;
#[cfg(feature = "recurrent")]
pub mod recurrent;
#[cfg(any(feature = "frequency", feature = "mamba"))]
pub mod revin;
#[cfg(any(feature = "frequency", feature = "mamba"))]
pub mod st_moe;
#[cfg(any(feature = "frequency", feature = "mamba"))]
pub mod tensor_ops;
#[cfg(any(feature = "frequency", feature = "fusion"))]
pub mod wavelet_filters;

use its_core::{Error, MemoryPermit, RunContext};
use serde::{Deserialize, Serialize};

mod backward;
pub use backward::{StepGradient, Training};

pub type Signal = [f32; 2];
pub type State = [[f32; 3]; 2];

/// 与 ssm 的具名参数一一对应；线性层的行是输出维，列是输入维。
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Weights {
    #[serde(rename = "A_log")]
    pub a_log: State,
    #[serde(rename = "D")]
    pub d: Signal,
    #[serde(rename = "x_proj.weight")]
    pub x_proj: [Signal; 7],
    #[serde(rename = "dt_proj.weight")]
    pub dt_proj: [[f32; 1]; 2],
    #[serde(rename = "dt_proj.bias")]
    pub dt_bias: Signal,
}

#[derive(Debug, PartialEq)]
pub struct Step {
    pub rank: f32,
    pub delta: Signal,
    pub b: [f32; 3],
    pub c: [f32; 3],
    pub state: State,
    pub prediction: Signal,
    decay: State,
}

/// 反传保留对同一份权重和输入的借用，避免训练前后混用不同参数。
#[derive(Debug)]
pub struct Scan<'a> {
    context: &'a RunContext,
    weights: &'a Weights,
    input: &'a [Signal],
    blocks: &'a [usize],
    initial: State,
    a: State,
    steps: Vec<Step>,
    _permit: MemoryPermit,
}

impl Scan<'_> {
    pub fn steps(&self) -> &[Step] {
        &self.steps
    }

    pub fn a(&self) -> State {
        self.a
    }

    pub fn final_state(&self) -> State {
        self.steps[self.steps.len() - 1].state
    }

    pub fn block_initial_states(&self) -> impl Iterator<Item = State> + '_ {
        self.blocks.iter().scan(0, |start, len| {
            let state = self.before(*start);
            *start += len;
            Some(state)
        })
    }

    fn before(&self, index: usize) -> State {
        if index == 0 {
            self.initial
        } else {
            self.steps[index - 1].state
        }
    }
}

fn invalid(field: &str, reason: &str) -> Error {
    Error::new("invalid_input", field, "selective_scan", reason)
}

fn finite(values: impl IntoIterator<Item = f32>, field: &str) -> Result<(), Error> {
    if values.into_iter().all(f32::is_finite) {
        Ok(())
    } else {
        Err(Error::new(
            "non_finite",
            field,
            "selective_scan",
            "出现非有限值",
        ))
    }
}

impl Weights {
    fn check(&self, field: &str) -> Result<(), Error> {
        finite(
            self.a_log
                .into_iter()
                .flatten()
                .chain(self.d)
                .chain(self.x_proj.into_iter().flatten())
                .chain(self.dt_proj.into_iter().flatten())
                .chain(self.dt_bias),
            field,
        )
    }

    fn step(&self, a: &State, u: Signal, mut state: State) -> Result<Step, Error> {
        // 首行是低秩步长输入，后两组分别为跨通道共享的写入、读出向量。
        let [rank, b0, b1, b2, c0, c1, c2] = self.x_proj.map(|[w0, w1]| w0 * u[0] + w1 * u[1]);
        let b = [b0, b1, b2];
        let c = [c0, c1, c2];
        let mut delta = [0.; 2];
        let mut prediction = [0.; 2];
        let mut decay = State::default();
        for d in 0..2 {
            let z = self.dt_proj[d][0] * rank + self.dt_bias[d];
            finite([z], "dt_proj")?;
            delta[d] = if z > 20. { z } else { z.exp().ln_1p() };
            if delta[d] == 0. {
                return Err(invalid("delta", "步长下溢为零"));
            }
            // 状态衰减用指数离散化，输入项只乘步长，不对输入项作指数积分。
            let write = delta[d] * u[d];
            for n in 0..3 {
                decay[d][n] = (delta[d] * a[d][n]).exp();
                state[d][n] = decay[d][n] * state[d][n] + write * b[n];
                prediction[d] += state[d][n] * c[n];
            }
            prediction[d] += u[d] * self.d[d];
        }
        finite(prediction, "prediction")?;
        Ok(Step {
            rank,
            delta,
            b,
            c,
            state,
            prediction,
            decay,
        })
    }
}

/// 每块使用上块真实末态；长度必须恰好覆盖序列，第一块接受非零初态。
pub fn forward<'a>(
    context: &'a RunContext,
    weights: &'a Weights,
    input: &'a [Signal],
    initial: State,
    blocks: &'a [usize],
) -> Result<Scan<'a>, Error> {
    context.check()?;
    if input.is_empty()
        || blocks.contains(&0)
        || blocks.iter().copied().try_fold(0usize, usize::checked_add) != Some(input.len())
    {
        return Err(invalid(
            "chunk_lengths",
            "需要非空序列且正分块长度之和须等于序列长度",
        ));
    }
    weights.check("weights")?;
    finite(initial.into_iter().flatten(), "initial_state")?;
    let a = weights.a_log.map(|row| row.map(|v| -v.exp()));
    finite(a.into_iter().flatten(), "A")?;
    let permit = context.reserve(
        std::alloc::Layout::array::<Step>(input.len())
            .map_err(|_| invalid("x", "序列过长"))?
            .size(),
    )?;
    let mut steps = Vec::with_capacity(input.len());
    let mut state = initial;
    for &len in blocks {
        context.check()?;
        let start = steps.len();
        for &u in &input[start..start + len] {
            finite(u, "x")?;
            let step = weights.step(&a, u, state)?;
            state = step.state;
            steps.push(step);
        }
    }
    context.check()?;
    Ok(Scan {
        context,
        weights,
        input,
        blocks,
        initial,
        a,
        steps,
        _permit: permit,
    })
}
