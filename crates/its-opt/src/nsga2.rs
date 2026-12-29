use crate::*;
use std::sync::Arc;

/// 由 [`Nsga2::fix_initial`] 按问题规格和算子冻结的初代提议。
pub struct FixedInitial {
    spec: ProblemSpec,
    proposals: Proposals,
}

#[derive(Clone)]
pub struct Nsga2 {
    pub population: usize,
    pub offspring: Option<usize>,
    /// 热启动点。修复、去重后不足种群数时随机补齐。
    pub initial: Arc<[Point]>,
    /// 与热启动互斥；固定初代只发出已保留的提议。
    pub fixed: Option<Arc<FixedInitial>>,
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
            fixed: None,
            operators: Operators::default(),
            crossover_probability: 0.9,
            crossover_eta: 15.,
            mutation_probability: 0.1,
            mutation_eta: 20.,
            eliminate_duplicates: true,
            proposal_rounds: 100,
        }
    }
    /// 使用当前修复和去重算子冻结初代，不随机补齐。返回按初代事件行号索引的原行号。
    /// 在编排预算前处理一次，保证日程和实际发出的候选完全一致。
    pub fn fix_initial(&mut self, spec: &ProblemSpec, points: Vec<Point>) -> Result<Vec<usize>> {
        spec.validate()?;
        self.operators.repair.validate(spec)?;
        self.operators.duplicate.validate(spec)?;
        if !self.initial.is_empty() || points.is_empty() || points.len() > self.population {
            return Err(error("config", "initial", "固定初代规模非法或与热启动冲突"));
        }
        let mut proposals = Proposals {
            rows: Vec::with_capacity(points.len()),
            discarded: 0,
        };
        let mut sources = Vec::with_capacity(points.len());
        for (row, point) in points.into_iter().enumerate() {
            if self.insert(spec, &[], &mut proposals, point.into())? {
                sources.push(row);
            }
        }
        self.fixed = Some(Arc::new(FixedInitial {
            spec: spec.clone(),
            proposals,
        }));
        Ok(sources)
    }
    fn insert(
        &self,
        spec: &ProblemSpec,
        population: &[Individual],
        result: &mut Proposals,
        mut proposal: Proposal,
    ) -> Result<bool> {
        let ops = &self.operators;
        spec.validate_genes(&proposal.x, false)?;
        if let Some(fixed) = (ops.repair.apply)(spec, &proposal.x)? {
            proposal.original = Some(std::mem::replace(&mut proposal.x, fixed));
        }
        spec.validate_point(&proposal.x)?;
        if self.eliminate_duplicates
            && (result
                .rows
                .iter()
                .any(|p| (ops.duplicate.apply)(&p.x, &proposal.x))
                || population
                    .iter()
                    .any(|p| (ops.duplicate.apply)(p.candidate.x(), &proposal.x)))
        {
            result.discarded += 1;
            return Ok(false);
        }
        result.rows.push(proposal);
        Ok(true)
    }
}
impl Solver for Nsga2 {
    fn retained_bytes(&self) -> usize {
        let point = |x: &Point| x.capacity() * size_of::<Gene>();
        let warm =
            size_of_val(self.initial.as_ref()) + self.initial.iter().map(point).sum::<usize>();
        let Some(fixed) = &self.fixed else {
            return warm;
        };
        let rows = &fixed.proposals.rows;
        warm + size_of::<FixedInitial>()
            + crate::protocol::FrozenSpec::heap(&fixed.spec, true).0
            + rows.capacity() * size_of::<Proposal>()
            + rows
                .iter()
                .map(|p| point(&p.x) + p.original.as_ref().map_or(0, point))
                .sum::<usize>()
    }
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
        let mode = if self.fixed.is_some() { "fixed/" } else { "" };
        Some(format!("NSGA2:1/{mode}{versions:?}/{params:?}"))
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
        let initial = if let Some(fixed) = &self.fixed {
            if &fixed.spec != spec
                || !self.initial.is_empty()
                || fixed.proposals.rows.len() > self.population
            {
                return Err(error("config", "initial", "固定初代与问题或种群设置冲突"));
            }
            fixed.proposals.rows.len()
        } else {
            self.population
        };
        Ok(Schedule {
            initial,
            offspring: self.offspring.unwrap_or(self.population),
            population: self.population,
        })
    }
    fn propose(&mut self, state: Search<'_>, rng: &mut Random) -> Result<Proposals> {
        let first = state.report.snapshots.is_empty();
        if first && let Some(fixed) = &self.fixed {
            return Ok(Proposals {
                rows: fixed.proposals.rows.clone(),
                discarded: fixed.proposals.discarded,
            });
        }
        let population = &state.report.population;
        let mut batch = Proposals {
            rows: Vec::with_capacity(state.count),
            discarded: 0,
        };
        if first {
            for x in self.initial.iter() {
                self.insert(state.spec, population, &mut batch, x.clone().into())?;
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
                    self.insert(state.spec, population, &mut batch, point.into())?;
                }
            } else {
                for _ in 0..need.div_ceil(2) {
                    let [a, b] = (ops.parents.apply)(state.spec, population, rng)?;
                    let (Some(left), Some(right)) = (population.get(a), population.get(b)) else {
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
                            state.spec,
                            population,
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
