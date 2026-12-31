use its_opt::*;

fn spec() -> ProblemSpec {
    ProblemSpec::new(
        "折中",
        "1",
        vec![Variable::new("x", "", Domain::Real { min: 0., max: 1. })],
        vec![
            Objective::new("左", "", Direction::Min),
            Objective::new("右", "", Direction::Min),
        ],
    )
}
fn ctx() -> RunContext {
    RunContext::new(1 << 24, None)
}

#[test]
fn checkpoint_keeps_history_cache_and_random_stream() -> Result<()> {
    let mut spec = spec();
    spec.deterministic = true;
    spec.context = Some("冻结窗口".into());
    let mut cfg = Config::new(12, 5);
    cfg.cache_capacity = 4;
    let solver = Nsga2::new(4);
    let run = |resume: bool| -> Result<Report> {
        let mut session = solver.clone().start(spec.clone(), cfg.clone(), ctx())?;
        let batch = session.ask()?.unwrap();
        session.tell(
            batch
                .iter()
                .map(|c| c.reply(Values::objectives(vec![x(c), 1. - x(c)])))
                .collect(),
        )?;
        if resume {
            session = session.checkpoint()?.resume(&spec, &solver)?;
        }
        while let Some(batch) = session.ask()? {
            session.tell(
                batch
                    .iter()
                    .map(|c| c.reply(Values::objectives(vec![x(c), 1. - x(c)])))
                    .collect(),
            )?;
        }
        Ok(session.into_report())
    };
    let a = run(false)?;
    let b = run(true)?;
    let path = |r: &Report| {
        r.events
            .iter()
            .map(|e| (e.candidate.id.batch, e.candidate.id.row, x(&e.candidate)))
            .collect::<Vec<_>>()
    };
    assert_eq!(path(&a), path(&b));
    assert_eq!(a.stats.cache_hits, b.stats.cache_hits);
    let mut session = solver.clone().start(spec.clone(), cfg, ctx())?;
    let batch = session.ask()?.unwrap();
    session.tell(
        batch
            .iter()
            .map(|c| c.reply(Values::objectives(vec![x(c), 1. - x(c)])))
            .collect(),
    )?;
    let mut newer = solver;
    newer.operators.crossover.version = "2";
    assert!(session.checkpoint()?.resume(&spec, &newer).is_err());
    Ok(())
}

#[test]
fn sign_sensitive_evaluation_distinguishes_zero_in_cache_after_resume() -> Result<()> {
    #[derive(Clone)]
    struct Signs;
    impl Solver for Signs {
        fn setup(&self, _: &ProblemSpec) -> Result<Schedule> {
            Ok(Schedule {
                initial: 3,
                offspring: 3,
                population: 3,
            })
        }
        fn checkpoint_version(&self) -> Option<String> {
            Some("符号1".into())
        }
        fn propose(&mut self, _: Search<'_>, _: &mut Random) -> Result<Proposals> {
            Ok(Proposals::new([0., -0., -0.].map(|v| vec![Gene::Real(v)])))
        }
    }
    let mut spec = spec();
    spec.deterministic = true;
    spec.context = Some("按符号评分".into());
    let mut config = Config::new(6, 5);
    config.exact = true;
    config.cache_capacity = 2;
    let mut session = Signs.start(spec.clone(), config, ctx())?;
    let batch = session.ask()?.unwrap();
    session.tell(
        batch
            .iter()
            .map(|c| {
                let s = x(c).signum();
                c.reply(Values::objectives(vec![s, -s]))
            })
            .collect(),
    )?;
    let mut session = session.checkpoint()?.resume(&spec, &Signs)?;
    assert!(session.ask()?.is_none());
    let report = session.report();
    let stats = report.stats;
    assert_eq!(
        (
            stats.actual_rows,
            stats.unique,
            stats.merged,
            stats.cache_hits
        ),
        (2, 2, 1, 3)
    );
    assert_eq!(
        (stats.issued, stats.committed, report.remaining()),
        (6, 6, 0)
    );
    for e in &report.events {
        let Outcome::Valid(values) = &e.evaluation.as_ref().unwrap().outcome else {
            panic!("符号输入必须有效")
        };
        assert_eq!(values.f[0], if e.candidate.id.row == 0 { 1. } else { -1. });
    }
    Ok(())
}

#[test]
fn warm_start_repairs_then_deduplicates_before_evaluation() -> Result<()> {
    let mut solver = Nsga2::new(3);
    solver.initial = [-1., 0., 1.].map(|v| vec![Gene::Real(v)]).into();
    let mut session = solver.start(spec(), Config::new(3, 5), ctx())?;
    let points = session.ask()?.unwrap();
    assert_eq!(points[0].original(), [Gene::Real(-1.)]);
    assert_eq!(points[0].x(), [Gene::Real(0.)]);
    assert_eq!(points[1].x(), [Gene::Real(1.)]);
    assert_eq!(session.report().stats.discarded, 1);
    assert_eq!(session.report().stats.issued, 3);
    assert!(session.checkpoint().is_err());
    Ok(())
}
fn x(c: &Candidate) -> f64 {
    let Gene::Real(x) = c.x()[0] else {
        unreachable!()
    };
    x
}

#[test]
fn archive_policy_does_not_change_population_or_event_identity() -> Result<()> {
    let mut solver = Nsga2::new(4);
    solver.initial = [0., 0., 0.5, 1.].map(|v| vec![Gene::Real(v)]).into();
    solver.eliminate_duplicates = false;
    let run = |dedup, tie, capacity| -> Result<Report> {
        let mut cfg = Config::new(4, 7);
        cfg.archive_dedup = dedup;
        cfg.archive_tie = tie;
        cfg.archive_capacity = capacity;
        let mut session = solver.clone().start(spec(), cfg, ctx())?;
        let batch = session.ask()?.unwrap();
        session.tell(
            batch
                .iter()
                .map(|c| c.reply(Values::objectives(vec![x(c), 1. - x(c)])))
                .collect(),
        )?;
        Ok(session.into_report())
    };
    let all = run(ArchiveDedup::None, Order::Earlier, None)?;
    assert_eq!(all.archive.len(), 4);
    let first = run(ArchiveDedup::InputAndObjectives, Order::Earlier, Some(1))?;
    let last = run(ArchiveDedup::InputAndObjectives, Order::Later, Some(1))?;
    assert_eq!(first.snapshots[0].archive_before, 3);
    assert_eq!(x(&first.archive[0].candidate), 0.);
    assert_eq!(x(&last.archive[0].candidate), 1.);
    assert_eq!(first.population.len(), 4);
    assert_eq!(first.stats.issued, 4);
    Ok(())
}

#[test]
fn final_front_uses_survivors_not_the_joint_pool() -> Result<()> {
    let mut solver = Nsga2::new(2);
    solver.operators.survival = Operator::mixed("尾部", "1", |_, pool, _, limit, _| {
        Ok((pool.len() - limit..pool.len()).collect())
    });
    let mut session = solver.start(spec(), Config::new(4, 1), ctx())?;
    for scores in [[0., 1.], [2., 3.]] {
        let batch = session.ask()?.unwrap();
        session.tell(
            batch
                .iter()
                .zip(scores)
                .map(|(c, v)| c.reply(Values::objectives(vec![v, v])))
                .collect(),
        )?;
    }
    let report = session.report();
    assert_eq!(report.archive[0].values.f, [0., 0.]);
    assert_eq!(
        report
            .final_front()
            .map(|p| p.values.f[0])
            .collect::<Vec<_>>(),
        [2.]
    );
    Ok(())
}

#[test]
fn truncated_archive_still_checks_dominance_against_discarded_extremes() -> Result<()> {
    let mut solver = Nsga2::new(2);
    solver.offspring = Some(1);
    let mut config = Config::new(3, 1);
    config.archive_capacity = Some(1);
    let mut session = solver.clone().start(spec(), config, ctx())?;
    let batch = session.ask()?.unwrap();
    session.tell(vec![
        batch[0].reply(Values::objectives(vec![0., 1.])),
        batch[1].reply(Values::objectives(vec![1., 0.])),
    ])?;
    assert_eq!(session.report().archive[0].candidate.id, batch[1].id);
    let mut session = session.checkpoint()?.resume(&spec(), &solver)?;
    let next = session.ask()?.unwrap();
    session.tell(vec![next[0].reply(Values::objectives(vec![0.5, 1.5]))])?;
    assert_eq!(session.report().archive[0].candidate.id, batch[1].id);
    assert_eq!(session.report().snapshots[1].archive_before, 2);
    Ok(())
}

#[test]
fn bounded_sbx_and_polynomial_mutation_match_hand_calculation() -> Result<()> {
    // η=1，父代处于两端时 α=1，u=1/4 对应半倍亲本间距。
    assert_eq!(sbx(0., 1., 0., 1., 1., 0.25)?, (0.25, 0.75));
    // η=1，x=1/2 时左右可变范围均为 1/2；u=0 与 1 正好到达边界。
    assert_eq!(polynomial(0.5, 0., 1., 1., 0.)?, 0.);
    assert_eq!(polynomial(0.5, 0., 1., 1., 1.)?, 1.);
    // u=1/4 的缩放量为 sqrt(5/8)-1。
    assert!((polynomial(0.5, 0., 1., 1., 0.25)? - 0.2905694150420949).abs() < 1e-15);
    assert!(sbx(0., 1., 0., 1., 0., 0.1).is_err());
    assert!(polynomial(0., 0., 1., 1., f64::NAN).is_err());
    Ok(())
}

#[test]
fn fixed_parents_use_feasibility_dominance_then_crowding() -> Result<()> {
    let mut spec = spec();
    spec.g.push(Constraint::new("余量", "", 0., 1.));
    let mut solver = Nsga2::new(5);
    solver.initial = [0., 0.25, 0.5, 0.75, 1.]
        .map(|x| vec![Gene::Real(x)])
        .into();
    let mut session = solver.start(spec, Config::new(10, 7), ctx())?;
    let initial = session.ask()?.unwrap();
    let table = [
        [0., 2., 0.],
        [1., 1., 0.],
        [2., 0., 0.],
        [2., 2., 0.],
        [0., 0., 1.],
    ];
    session.tell(
        initial
            .iter()
            .zip(table)
            .map(|(c, [a, b, g])| c.reply(Values::new(vec![a, b], vec![g], vec![])))
            .collect(),
    )?;
    let pop = &session.report().population;
    for (a, b, tie, expected) in [
        (4, 3, false, 3),
        (1, 3, true, 1),
        (1, 0, false, 0),
        (0, 2, true, 2),
        (0, 2, false, 0),
    ] {
        assert_eq!(tournament(session.spec(), pop, a, b, tie)?, expected);
    }
    let children = session.ask()?.unwrap();
    assert!(children.iter().all(|child| {
        child
            .parents
            .unwrap()
            .iter()
            .all(|p| initial.iter().any(|c| c.id == *p))
    }));
    assert!(
        children
            .iter()
            .all(|child| initial.iter().all(|p| child.content != p.content))
    );
    Ok(())
}

#[test]
fn direct_and_external_generations_agree_even_with_archive_truncation() -> Result<()> {
    struct Trade(ProblemSpec);
    fn evaluate(c: &Candidate) -> Reply {
        c.reply(Values::objectives(vec![x(c), 1. - x(c)]))
    }
    impl Problem for Trade {
        fn spec(&self) -> &ProblemSpec {
            &self.0
        }
        fn evaluate_batch(
            &mut self,
            batch: &[Candidate],
            _: &ProblemSpec,
            ctx: &RunContext,
        ) -> Result<ReplyBatch> {
            ReplyBatch::try_collect(ctx, batch.iter().map(|c| Ok(evaluate(c))))
        }
    }
    let mut config = Config::new(32, 19);
    config.micro_batch = 3;
    config.archive_capacity = Some(3);
    let solver = Nsga2::new(8);
    let mut external = solver.clone().start(spec(), config.clone(), ctx())?;
    while let Some(batch) = external.ask()? {
        for c in batch.iter().rev() {
            external.tell(vec![evaluate(c)])?;
        }
    }
    let direct = solver.solve(&mut Trade(spec()), config, ctx())?;
    assert_eq!(
        direct
            .events
            .iter()
            .map(|e| x(&e.candidate))
            .collect::<Vec<_>>(),
        external
            .report()
            .events
            .iter()
            .map(|e| x(&e.candidate))
            .collect::<Vec<_>>()
    );
    assert_eq!(direct.final_front().count(), 8);
    assert_eq!(direct.archive.len(), 3);
    assert_eq!(direct.stats.issued, 32);
    assert_eq!(direct.stats.calls, 12);
    assert_eq!(direct.snapshots[3].archive_before, direct.stats.unique);
    Ok(())
}
