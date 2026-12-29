//! 用独立依赖图执行第三方问题、采样算子与求解器。整数相邻值超过 f64 的精确整数范围。
use its_opt::*;

const BASE: i64 = (1_i64 << 54) + 1;
struct Dispatch(ProblemSpec);

impl Dispatch {
    fn new(constrained: bool) -> Self {
        let mut spec = ProblemSpec::new(
            "dispatch",
            "1",
            vec![
                Variable::new("比例", "", Domain::Real { min: 0., max: 1. }),
                Variable::new(
                    "批号",
                    "",
                    Domain::Integer {
                        min: BASE,
                        max: BASE + 1,
                        step: 1,
                    },
                ),
                Variable::new("开关", "", Domain::Binary),
                Variable::new("品类", "", Domain::Choice(vec!["甲".into(), "乙".into()])),
            ],
            vec![Objective::new("产量", "t", Direction::Max)],
        );
        if constrained {
            spec.g.push(Constraint::new("负荷", "", 0.5, 2.));
            spec.h.push(Constraint::new("偏差", "", 0.25, 4.));
        }
        Self(spec)
    }
}
impl Problem for Dispatch {
    fn spec(&self) -> &ProblemSpec {
        &self.0
    }
    fn evaluate_batch(
        &mut self,
        batch: &[Candidate],
        spec: &ProblemSpec,
        context: &RunContext,
    ) -> Result<Vec<Reply>> {
        context.check()?;
        batch
            .iter()
            .map(|candidate| {
                let [
                    Gene::Real(ratio),
                    Gene::Integer(id),
                    Gene::Binary(on),
                    Gene::Choice(kind),
                ] = candidate.x()
                else {
                    return Err(Error::new("domain", "X", "dispatch", "输入变量不符"));
                };
                let quantity = ratio * 8.
                    + (id - BASE) as f64 * 4.
                    + if *kind == 1 { 2. } else { 0. }
                    + f64::from(*on);
                let mut row = Values::objectives(vec![quantity]);
                if !spec.g.is_empty() {
                    row.g.push(if *on { 1.5 } else { 0.5 });
                    row.h.push(if *kind == 1 { -1.25 } else { -0.25 });
                }
                Ok(candidate.reply(row))
            })
            .collect()
    }
}

fn enumerate(_: &ProblemSpec, count: usize, _: &mut Random) -> Result<Vec<Point>> {
    if count != 16 {
        return Err(Error::new(
            "count",
            "batch",
            "dispatch",
            "枚举网格须为 16 行",
        ));
    }
    Ok((0..16)
        .map(|i| {
            vec![
                Gene::Real((i >> 3) as f64),
                Gene::Integer(BASE + ((i >> 2) & 1) as i64),
                Gene::Binary(i & 1 != 0),
                Gene::Choice((i >> 1) & 1),
            ]
        })
        .collect())
}

#[derive(Clone)]
struct Enumerate;
impl Solver for Enumerate {
    fn setup(&self, spec: &ProblemSpec) -> Result<Schedule> {
        if spec.variables != Dispatch::new(false).0.variables {
            return Err(Error::new(
                "domain",
                "X",
                "dispatch",
                "枚举器只接受指定混合域",
            ));
        }
        Ok(Schedule {
            initial: 16,
            offspring: 16,
            population: 16,
        })
    }
    fn propose(&mut self, state: Search<'_>, rng: &mut Random) -> Result<Proposals> {
        Ok(Proposals::new(enumerate(state.spec, state.count, rng)?))
    }
}

fn verify(report: &Report, constrained: bool) {
    assert_eq!(report.stop, Some(Stop::Budget));
    assert_eq!(report.stats.issued, 16);
    assert_eq!(report.stats.committed, 16);
    assert_eq!(report.stats.actual_rows, 16);
    assert_eq!(report.stats.unique, 16);
    assert_eq!(report.archive.len(), 1);
    for (i, event) in report.events.iter().enumerate() {
        let Outcome::Valid(values) = &event.evaluation.as_ref().unwrap().outcome else {
            panic!("枚举行不应无效")
        };
        assert_eq!(values.f, [i as f64]);
        let item = report
            .population
            .iter()
            .find(|p| p.candidate.id == event.candidate.id)
            .unwrap();
        if constrained {
            let violation = [0., 0.5, 0.25, 0.75][i % 4];
            assert_eq!(item.cv, violation);
            assert_eq!(item.rank.is_some(), violation == 0.);
        } else {
            assert!(values.g.is_empty() && values.h.is_empty());
            assert_eq!(item.cv, 0.);
        }
    }
    let best = &report.archive[0];
    assert_eq!(best.values.f, [if constrained { 12. } else { 15. }]);
    assert_eq!(best.candidate.x()[1], Gene::Integer(BASE + 1));
}

fn main() -> Result<()> {
    for constrained in [true, false] {
        let mut problem = Dispatch::new(constrained);
        let mut nsga = Nsga2::new(16);
        nsga.operators.sampling = Operator::mixed("dispatch.grid", "1", enumerate);
        let cfg = Config::new(16, 7);
        let ctx = RunContext::new(1 << 20, None);
        verify(
            &nsga.solve(&mut problem, cfg.clone(), ctx.clone())?,
            constrained,
        );
        verify(
            &Enumerate.solve(&mut problem, cfg.clone(), ctx.clone())?,
            constrained,
        );
        let mut session = Enumerate.start(problem.spec().clone(), cfg, ctx.clone())?;
        while let Some(batch) = session.ask()? {
            for part in batch.rchunks(3) {
                session.tell(problem.evaluate_batch(part, session.spec(), &ctx)?)?;
            }
        }
        verify(session.report(), constrained);
    }
    println!("混合域与无约束问题通过，NSGA-II 和自定义求解器每次均提交 16 次评价");
    Ok(())
}
