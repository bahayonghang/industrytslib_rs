//! 用独立依赖图执行第三方问题、采样算子与求解器。整数相邻值超过 f64 的精确整数范围。
use its_opt::*;

const BASE: i64 = (1_i64 << 54) + 1;
const DISPATCH: Registration<'static> = Registration::new("vendor.grid:problem:Dispatch", "1");
const ENUMERATE: Registration<'static> = Registration::new("vendor.grid:solver:Enumerate", "1");
const GRID: Registration<'static> = Registration::new("vendor.grid:sampling:Grid", "1");

struct Dispatch(ProblemSpec);

impl Dispatch {
    fn new(constrained: bool) -> Self {
        let mut spec = ProblemSpec::new(
            DISPATCH.id,
            DISPATCH.version,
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
    ) -> Result<ReplyBatch> {
        ReplyBatch::try_collect(
            context,
            batch.iter().map(|candidate| {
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
            }),
        )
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
struct Enumerate(Operator<Sampling>);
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
        Ok(Proposals::new((self.0.apply)(
            state.spec,
            state.count,
            rng,
        )?))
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

fn reject<T>(result: Result<T>, code: &str) {
    assert_eq!(result.err().expect("错误装配必须被拒绝").code, code);
}

fn main() -> Result<()> {
    let mut registry = Registry::default();
    registry.register_problem(DISPATCH, Dispatch::new)?;
    registry.register_solver(ENUMERATE, Enumerate)?;
    registry.register_operator::<Sampling>(|| Operator::mixed(GRID.id, GRID.version, enumerate))?;

    // 被拒绝的注册不能替换后面真正用于求解的工厂。
    reject(
        registry.register_problem(DISPATCH, |_: bool| Dispatch::new(false)),
        "duplicate_registration",
    );
    reject(
        registry.register_solver(
            Registration::new("vendor.other:solver:Enumerate", "1"),
            Nsga2::new,
        ),
        "duplicate_registration",
    );
    reject(registry.register_solver(DISPATCH, Enumerate), "wrong_role");
    reject(
        registry.register_solver(
            Registration::new("optimization:solver:NSGA2", "1"),
            Nsga2::new,
        ),
        "invalid_descriptor",
    );
    const LATIN: Registration<'static> = Registration::new("vendor.grid:sampling:Latin", "1");
    registry.register_operator::<Sampling>(|| Operator {
        id: LATIN.id,
        ..Operator::latin()
    })?;
    let mislabelled = Registration::new(DISPATCH.id, "2");
    registry.register_problem(mislabelled, Dispatch::new)?;
    let factories = registry.freeze();
    reject(
        factories.problem::<Dispatch, _>(mislabelled, true),
        "factory_identity",
    );
    reject(
        factories.problem::<Dispatch, _>(DISPATCH, 1_u8),
        "factory_type",
    );
    reject(
        factories.problem::<Dispatch, _>(Registration::new(DISPATCH.id, "3"), true),
        "missing_capability",
    );
    reject(factories.solver::<Enumerate, _>(GRID, ()), "wrong_role");

    for constrained in [true, false] {
        let mut problem: Dispatch = factories.problem(DISPATCH, constrained)?;
        reject(
            factories.operator::<Mutation>(GRID, problem.spec()),
            "wrong_role",
        );
        reject(
            factories.operator::<Sampling>(LATIN, problem.spec()),
            "operator_domain",
        );
        let sampling = factories.operator::<Sampling>(GRID, problem.spec())?;
        reject(
            factories.solver::<Nsga2, _>(ENUMERATE, sampling),
            "factory_type",
        );
        let solver: Enumerate = factories.solver(ENUMERATE, sampling)?;
        let mut nsga = Nsga2::new(16);
        nsga.operators.sampling = sampling;
        let cfg = Config::new(16, 7);
        let ctx = RunContext::new(1 << 20, None);
        verify(
            &nsga.solve(&mut problem, cfg.clone(), ctx.clone())?,
            constrained,
        );
        verify(
            &solver.solve(&mut problem, cfg.clone(), ctx.clone())?,
            constrained,
        );
        let external: Enumerate = factories.solver(ENUMERATE, sampling)?;
        let mut session = external.start(problem.spec().clone(), cfg, ctx.clone())?;
        while let Some(batch) = session.ask()? {
            for part in batch.rchunks(3) {
                session.tell_batch(problem.evaluate_batch(part, session.spec(), &ctx)?)?;
            }
        }
        verify(session.report(), constrained);
    }
    println!("混合域与无约束问题通过，NSGA-II 和自定义求解器每次均提交 16 次评价");
    Ok(())
}
