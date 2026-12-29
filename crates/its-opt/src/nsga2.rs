use crate::*;
use std::sync::Arc;

#[derive(Clone)]
pub struct Nsga2 {
    pub population: usize,
    pub offspring: Option<usize>,
    pub initial: Arc<[Point]>,
    pub operators: Operators,
    /// 作用于亲本对；内置 SBX 再按每个基因 1/2 抽样。
    pub crossover_probability: f64,
    pub crossover_eta: f64,
    /// 作用于个体；内置 PM 再按每个基因 min(1/D, 1/2) 抽样。
    pub mutation_probability: f64,
    pub mutation_eta: f64,
    pub eliminate_duplicates: bool,
    /// 有限域可能无法再生成足够的不同候选，达到上限时明确拒绝整批。
    pub proposal_rounds: usize,
}
impl Default for Nsga2 {
    fn default() -> Self {
        Self::new(100)
    }
}
impl Nsga2 {
    pub fn new(population: usize) -> Self {
        Self {
            population,
            offspring: None,
            initial: Arc::from([]),
            operators: Operators::default(),
            crossover_probability: 0.9,
            crossover_eta: 15.,
            mutation_probability: 0.1,
            mutation_eta: 20.,
            eliminate_duplicates: true,
            proposal_rounds: 100,
        }
    }
    fn insert(
        &self,
        state: &Search<'_>,
        result: &mut Proposals,
        mut proposal: Proposal,
    ) -> Result<()> {
        let ops = &self.operators;
        if let Some(fixed) = (ops.repair.apply)(state.spec, &proposal.x)? {
            proposal.original = Some(std::mem::replace(&mut proposal.x, fixed));
        }
        state.spec.validate_point(&proposal.x)?;
        if self.eliminate_duplicates
            && (result
                .rows
                .iter()
                .any(|p| (ops.duplicate.apply)(&p.x, &proposal.x))
                || state
                    .report
                    .population
                    .iter()
                    .any(|p| (ops.duplicate.apply)(p.candidate.x(), &proposal.x)))
        {
            result.discarded += 1;
        } else {
            result.rows.push(proposal);
        }
        Ok(())
    }
}
impl Solver for Nsga2 {
    fn checkpoint_version(&self) -> Option<String> {
        let op = &self.operators;
        let versions = [
            (op.sampling.id, op.sampling.version),
            (op.parents.id, op.parents.version),
            (op.crossover.id, op.crossover.version),
            (op.mutation.id, op.mutation.version),
            (op.repair.id, op.repair.version),
            (op.duplicate.id, op.duplicate.version),
            (op.survival.id, op.survival.version),
        ];
        let params = (
            self.population,
            self.offspring,
            self.crossover_probability,
            self.crossover_eta,
            self.mutation_probability,
            self.mutation_eta,
            self.eliminate_duplicates,
            self.proposal_rounds,
        );
        Some(format!("NSGA2:1/{versions:?}/{params:?}"))
    }
    fn setup(&self, spec: &ProblemSpec) -> Result<Schedule> {
        let op = &self.operators;
        op.sampling.validate(spec)?;
        op.parents.validate(spec)?;
        op.crossover.validate(spec)?;
        op.mutation.validate(spec)?;
        op.repair.validate(spec)?;
        op.duplicate.validate(spec)?;
        op.survival.validate(spec)?;
        if self.initial.len() > self.population
            || self.proposal_rounds == 0
            || [self.crossover_probability, self.mutation_probability]
                .iter()
                .any(|p| !(0.0..=1.0).contains(p))
            || [self.crossover_eta, self.mutation_eta]
                .iter()
                .any(|p| !p.is_finite() || *p <= 0.)
        {
            return Err(error(
                "config",
                "NSGA2",
                "初代、提议轮数、概率或分布参数非法",
            ));
        }
        Ok(Schedule {
            initial: self.population,
            offspring: self.offspring.unwrap_or(self.population),
            population: self.population,
        })
    }
    fn propose(&mut self, state: Search<'_>, rng: &mut Random) -> Result<Proposals> {
        let first = state.report.snapshots.is_empty();
        let mut batch = Proposals {
            rows: Vec::with_capacity(state.count),
            discarded: 0,
        };
        if first {
            for x in self.initial.iter() {
                self.insert(&state, &mut batch, x.clone().into())?;
            }
        }
        let ops = &self.operators;
        for _ in 0..self.proposal_rounds {
            if batch.rows.len() == state.count {
                break;
            }
            state.context.check()?;
            let need = state.count - batch.rows.len();
            if first {
                let samples = (ops.sampling.apply)(state.spec, need, rng)?;
                if samples.len() != need {
                    return Err(error("shape", ops.sampling.id, "采样行数不符"));
                }
                for point in samples {
                    self.insert(&state, &mut batch, point.into())?;
                }
            } else {
                let pop = &state.report.population;
                for _ in 0..need.div_ceil(2) {
                    let [a, b] = (ops.parents.apply)(state.spec, pop, rng)?;
                    let (Some(left), Some(right)) = (pop.get(a), pop.get(b)) else {
                        return Err(error("parent", ops.parents.id, "亲本行号越界"));
                    };
                    let parents = Some([left.candidate.id, right.candidate.id]);
                    let mut pair = [left.candidate.x().to_vec(), right.candidate.x().to_vec()];
                    if rng.unit() < self.crossover_probability {
                        (ops.crossover.apply)(state.spec, &mut pair, self.crossover_eta, rng)?;
                    }
                    for mut x in pair {
                        if batch.rows.len() == state.count {
                            break;
                        }
                        if rng.unit() < self.mutation_probability {
                            (ops.mutation.apply)(state.spec, &mut x, self.mutation_eta, rng)?;
                        }
                        self.insert(
                            &state,
                            &mut batch,
                            Proposal {
                                x,
                                original: None,
                                parents,
                            },
                        )?;
                    }
                }
            }
        }
        if batch.rows.len() != state.count {
            return Err(error(
                "insufficient_distinct",
                "NSGA2",
                "去重后无法构成完整种群",
            ));
        }
        Ok(batch)
    }
    fn survive(
        &mut self,
        spec: &ProblemSpec,
        pool: &[Individual],
        order: &[Ranked],
        limit: usize,
        rng: &mut Random,
    ) -> Result<Vec<usize>> {
        (self.operators.survival.apply)(spec, pool, order, limit, rng)
    }
}
