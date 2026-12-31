use crate::{
    Candidate, Direction, Domain, Gene, Objective, Problem, ProblemSpec, ReplyBatch, Result,
    RunContext, Values, Variable, error,
};

/// 两个连续变量、两个最小化目标的 ZDT1 问题。可将搜索范围限制在单位方形内。
pub struct Zdt1(ProblemSpec);

impl Zdt1 {
    pub fn new(bounds: [[f64; 2]; 2]) -> Result<Self> {
        if bounds
            .iter()
            .any(|&[lo, hi]| !(0. <= lo && lo < hi && hi <= 1.))
        {
            return Err(error(
                "invalid_config",
                "bounds",
                "二维 ZDT1 每列须在单位区间内且下界小于上界",
            ));
        }
        let variables = ["x0", "x1"]
            .into_iter()
            .zip(bounds)
            .map(|(name, [min, max])| Variable::new(name, "", Domain::Real { min, max }))
            .collect();
        let objectives = ["f0", "f1"].map(|name| Objective::new(name, "", Direction::Min));
        Ok(Self(ProblemSpec::new(
            "zdt1",
            "1",
            variables,
            objectives.into(),
        )))
    }
}

impl Problem for Zdt1 {
    fn spec(&self) -> &ProblemSpec {
        &self.0
    }

    fn evaluate_batch(
        &mut self,
        batch: &[Candidate],
        _: &ProblemSpec,
        ctx: &RunContext,
    ) -> Result<ReplyBatch> {
        ReplyBatch::try_collect(
            ctx,
            batch.iter().enumerate().map(|(i, candidate)| {
                if i.is_multiple_of(4096) {
                    ctx.check()?;
                }
                let [Gene::Real(x), Gene::Real(y)] = candidate.x() else {
                    return Err(error("shape", "X", "二维 ZDT1 需要两个实数变量"));
                };
                let g = 1. + 9. * *y;
                Ok(candidate.reply(Values::objectives(vec![*x, g * (1. - (*x / g).sqrt())])))
            }),
        )
    }
}
