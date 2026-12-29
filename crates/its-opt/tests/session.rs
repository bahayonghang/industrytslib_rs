use its_opt::*;
use std::time::Instant;

fn spec() -> ProblemSpec {
    ProblemSpec::new(
        "平方",
        "v1",
        vec![Variable::new(
            "输入",
            "",
            Domain::Integer {
                min: -2,
                max: 2,
                step: 1,
            },
        )],
        vec![Objective::new("误差", "", Direction::Min)],
    )
}
fn ctx() -> RunContext {
    RunContext::new(1 << 20, None)
}

#[test]
fn quota_and_stop_conditions_precede_new_work() -> Result<()> {
    let tiny = RunContext::new(1, None);
    let mut s = Grid.start(spec(), Config::new(6, 0), tiny.clone())?;
    assert_eq!(s.ask().unwrap_err().code, "resource_exhausted");
    assert_eq!((s.report().stats.issued, tiny.used_bytes()), (0, 0));
    let mut cfg = Config::new(9, 0);
    cfg.terminate = Some(|r| r.snapshots.len() == 1 && r.archive[0].values.f == [1.]);
    let report = Grid.solve(&mut Square(spec()), cfg, ctx())?;
    assert_eq!(
        (report.stop, report.stats.issued),
        (Some(Stop::Termination), 3)
    );
    let mut latin = Nsga2::new(3);
    latin.operators.sampling = Operator::latin();
    assert!(latin.start(spec(), Config::new(6, 1), ctx()).is_err());
    Ok(())
}

#[test]
fn parallel_results_have_the_same_single_objective_optimum() -> Result<()> {
    let mut session = Grid.start(spec(), Config::new(6, 0), ctx())?;
    while let Some(batch) = session.ask()? {
        let fragments = std::thread::scope(|scope| {
            let a = scope.spawn(|| batch[..1].iter().map(score).collect());
            let b = scope.spawn(|| batch[1..].iter().map(score).collect());
            [b.join().unwrap(), a.join().unwrap()]
        });
        for rows in fragments {
            session.tell(rows)?;
        }
    }
    let report = session.report();
    assert_eq!(report.archive.len(), 1);
    assert_eq!(report.archive[0].candidate.x(), [Gene::Integer(0)]);
    assert_eq!(report.stats.issued, 6);
    Ok(())
}

#[test]
fn interrupted_shards_release_workspace_and_never_publish_evaluations() -> Result<()> {
    use std::time::Duration;
    for timeout in [false, true] {
        let deadline = timeout.then(|| Instant::now() + Duration::from_millis(80));
        let context = RunContext::new(1 << 20, deadline);
        let mut session = Grid.start(spec(), Config::new(6, 1), context.clone())?;
        let batch = session.ask()?.unwrap();
        let active = context.used_bytes();
        assert!(!session.tell(vec![score(&batch[1])])?);
        if let Some(deadline) = deadline {
            std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
        } else {
            context.cancel();
        }
        assert_eq!(
            session.tell(vec![score(&batch[0])]).unwrap_err().code,
            if timeout {
                "deadline_exceeded"
            } else {
                "cancelled"
            }
        );
        assert!(context.used_bytes() < active);
        assert!(
            session
                .report()
                .events
                .iter()
                .all(|e| e.evaluation.is_none())
        );
        assert_eq!(
            session.tell(vec![score(&batch[2])]).unwrap_err().code,
            "closed"
        );
        assert_eq!(session.report().stats.actual_rows, 2);
        assert_eq!(session.report().stats.committed, 0);
        assert!(session.report().archive.is_empty());
        assert!(session.ask()?.is_none());
    }
    Ok(())
}

#[derive(Clone)]
struct Grid;
impl Solver for Grid {
    fn setup(&self, spec: &ProblemSpec) -> Result<Schedule> {
        if spec.variables.len() != 1 || !matches!(spec.variables[0].domain, Domain::Integer { .. })
        {
            return Err(Error::new("domain", "X", "grid", "仅支持一列整数"));
        }
        Ok(Schedule {
            initial: 3,
            offspring: 3,
            population: 3,
        })
    }
    fn propose(&mut self, state: Search<'_>, _: &mut Random) -> Result<Proposals> {
        let grid = if state.report.snapshots.is_empty() {
            [-1, 1, 1]
        } else {
            [1, 2, 0]
        };
        Ok(Proposals::new(grid.map(|x| vec![Gene::Integer(x)])))
    }
}
struct Square(ProblemSpec);

#[test]
fn cache_eviction_and_full_cache_hits_preserve_event_budgets() -> Result<()> {
    let mut frozen = spec();
    frozen.context = Some("窗口1".into());
    frozen.deterministic = true;
    let mut cfg = Config::new(9, 5);
    cfg.cache_capacity = 4;
    let cached = Grid.solve(&mut Square(frozen.clone()), cfg.clone(), ctx())?;
    assert_eq!(
        (
            cached.stats.issued,
            cached.stats.committed,
            cached.stats.actual_rows,
            cached.stats.cache_hits
        ),
        (9, 9, 4, 4)
    );
    cfg.cache_capacity = 1;
    let evicted = Grid.solve(&mut Square(frozen.clone()), cfg.clone(), ctx())?;
    assert_eq!(
        (
            evicted.stats.issued,
            evicted.stats.actual_rows,
            evicted.stats.cache_hits
        ),
        (9, 6, 2)
    );
    frozen.depends_on_proposal = true;
    assert!(Grid.start(frozen, cfg, ctx()).is_err());
    Ok(())
}

#[test]
fn external_failure_rejects_foreign_ids_and_closes_the_whole_batch() -> Result<()> {
    let mut s = Grid.start(spec(), Config::new(6, 10), ctx())?;
    let batch = s.ask()?.unwrap();
    let error = || Error::new("failed", "F", "driver", "远端评价失败");
    assert_eq!(
        s.fail(&[batch[0].id, batch[0].id], error())
            .unwrap_err()
            .code,
        "duplicate"
    );
    s.tell(vec![score(&batch[0])])?;
    assert_eq!(s.fail(&[batch[1].id], error()).unwrap_err().code, "failed");
    assert_eq!(s.report().stop, Some(Stop::Failed));
    assert_eq!(
        (
            s.report().stats.failed,
            s.report().stats.actual_rows,
            s.report().uncommitted()
        ),
        (1, 2, 3)
    );
    assert!(s.report().events.iter().all(|e| e.evaluation.is_none()));
    assert!(s.tell(vec![score(&batch[2])]).is_err());
    Ok(())
}

#[test]
fn diagnostic_rows_do_not_become_a_solution() -> Result<()> {
    let mut problem = spec();
    problem.g.push(Constraint::new("排放", "", 0., 1.));
    let mut session = Grid.start(problem, Config::new(3, 5), ctx())?;
    let batch = session.ask()?.unwrap();
    session.tell(vec![
        batch[0].invalid("物理规则不允许"),
        batch[1].reply(Values::new(vec![0.], vec![2.], vec![])),
        batch[2].reply(Values::new(vec![9.], vec![1.], vec![])),
    ])?;
    assert!(session.ask()?.is_none());
    let report = session.report();
    assert!(report.no_solution());
    assert_eq!(report.infeasible[0].candidate.id, batch[2].id);
    assert_eq!(report.infeasible.len(), 2);
    assert!(report.archive.is_empty());
    assert!(
        matches!(&report.events[0].evaluation.as_ref().unwrap().outcome,Outcome::Invalid(reason) if reason=="物理规则不允许")
    );
    Ok(())
}

#[test]
fn failed_micro_batch_does_not_publish_earlier_valid_rows() -> Result<()> {
    struct Failure(ProblemSpec);
    impl Problem for Failure {
        fn spec(&self) -> &ProblemSpec {
            &self.0
        }
        fn evaluate_batch(
            &mut self,
            batch: &[Candidate],
            _: &ProblemSpec,
            _: &RunContext,
        ) -> Result<Vec<Reply>> {
            if batch[0].id.row == 0 {
                Ok(batch.iter().map(score).collect())
            } else {
                Err(Error::new("broken", "F", "external", "评价计算失败"))
            }
        }
    }
    let mut cfg = Config::new(6, 1);
    cfg.micro_batch = 2;
    let mut session = Grid.start(spec(), cfg, ctx())?;
    assert_eq!(
        session.drive(&mut Failure(spec())).unwrap_err().code,
        "broken"
    );
    let report = session.report();
    assert_eq!(report.stop, Some(Stop::Failed));
    assert_eq!(
        (
            report.stats.issued,
            report.stats.committed,
            report.stats.failed,
            report.stats.completed
        ),
        (3, 0, 1, 2)
    );
    assert!(report.events.iter().all(|e| e.evaluation.is_none()));
    assert!(!report.no_solution());
    Ok(())
}
fn score(c: &Candidate) -> Reply {
    let Gene::Integer(v) = c.x()[0] else {
        unreachable!()
    };
    c.reply(Values::objectives(vec![(v * v) as f64]))
}
impl Problem for Square {
    fn spec(&self) -> &ProblemSpec {
        &self.0
    }
    fn evaluate_batch(
        &mut self,
        batch: &[Candidate],
        _: &ProblemSpec,
        ctx: &RunContext,
    ) -> Result<Vec<Reply>> {
        ctx.check()?;
        Ok(batch.iter().rev().map(score).collect())
    }
}

#[test]
fn invalid_fragments_are_atomic_and_shuffled_commit_matches_solve() -> Result<()> {
    let config = Config::new(7, 4);
    let mut session = Grid.start(spec(), config.clone(), ctx())?;
    let mut other = Grid.start(spec(), config.clone(), ctx())?;
    let foreign = other.ask()?.unwrap();
    let batch = session.ask()?.unwrap();
    assert_eq!(batch[1].content, batch[2].content);
    assert_ne!(batch[1].id, batch[2].id);
    assert!(session.ask().is_err());
    let a = score(&batch[0]);
    let b = score(&batch[1]);
    let c = score(&batch[2]);
    let mut wrong = b.clone();
    std::sync::Arc::make_mut(&mut wrong.columns).f = vec!["别列".into()];
    for bad in [
        a.clone(),
        score(&foreign[1]),
        wrong,
        batch[1].reply(Values::objectives(vec![])),
        batch[1].reply(Values::objectives(vec![f64::NAN])),
    ] {
        assert!(session.tell(vec![a.clone(), bad]).is_err());
        assert_eq!(
            session.missing(),
            batch.iter().map(|v| v.id).collect::<Vec<_>>()
        );
    }
    assert!(!session.tell(vec![c.clone()])?);
    assert!(session.tell(vec![b.clone(), c.clone()]).is_err());
    assert!(session.report().population.is_empty());
    assert_eq!(session.missing(), [a.id, b.id]);
    assert!(session.end_batch().is_err());
    assert!(session.tell(vec![b, a])?);
    assert!(session.tell(vec![c]).is_err());
    let next = session.ask()?.unwrap();
    assert!(
        session
            .tell(vec![score(&next[1]), score(&batch[2])])
            .is_err()
    );
    assert_eq!(session.missing().len(), next.len());
    for candidate in next.iter().rev() {
        session.tell(vec![score(candidate)])?;
    }
    assert!(session.ask()?.is_none());
    let report = session.report();
    assert_eq!(report.stop, Some(Stop::Remainder));
    assert_eq!(report.remaining(), 1);
    assert_eq!(
        (
            report.stats.issued,
            report.stats.committed,
            report.stats.actual_rows
        ),
        (6, 6, 6)
    );
    assert_eq!(report.archive[0].candidate.x(), [Gene::Integer(0)]);
    assert_eq!(report.snapshots.len(), 2);
    let direct = Grid.solve(&mut Square(spec()), config, ctx())?;
    assert_eq!(
        direct
            .events
            .iter()
            .map(|e| e.candidate.x())
            .collect::<Vec<_>>(),
        report
            .events
            .iter()
            .map(|e| e.candidate.x())
            .collect::<Vec<_>>()
    );
    assert_eq!(direct.archive[0].values.f, [0.]);
    Ok(())
}

#[test]
fn cache_expands_events_without_refunding_budget() -> Result<()> {
    let mut frozen = spec();
    frozen.context = Some("批次A".into());
    frozen.deterministic = true;
    let mut config = Config::new(6, 1);
    config.cache_capacity = 3;
    config.micro_batch = 1;
    config.exact = true;
    assert!(Grid.start(spec(), config.clone(), ctx()).is_err());
    let report = Grid.solve(&mut Square(frozen.clone()), config.clone(), ctx())?;
    assert_eq!(report.stop, Some(Stop::Budget));
    let stats = &report.stats;
    assert_eq!(
        (
            stats.issued,
            stats.committed,
            stats.unique,
            stats.merged,
            stats.cache_hits,
            stats.actual_rows,
            stats.calls
        ),
        (6, 6, 4, 1, 1, 4, 4)
    );
    config.budget = 7;
    assert!(Grid.start(frozen, config, ctx()).is_err());
    Ok(())
}

#[test]
fn cancellation_and_expiry_never_publish_late_work() -> Result<()> {
    let context = ctx();
    let mut session = Grid.start(spec(), Config::new(6, 1), context.clone())?;
    let batch = session.ask()?.unwrap();
    context.cancel();
    assert_eq!(
        session
            .tell(batch.iter().map(score).collect())
            .unwrap_err()
            .code,
        "cancelled"
    );
    assert!(session.report().archive.is_empty());
    assert_eq!(session.report().stats.issued, 3);
    assert_eq!(session.report().stats.actual_rows, 3);
    assert_eq!(session.report().uncommitted(), 3);
    assert_eq!(session.report().stop, Some(Stop::Cancelled));
    assert!(
        session
            .report()
            .events
            .iter()
            .all(|e| e.evaluation.is_none())
    );
    assert_eq!(
        session.tell(vec![score(&batch[2])]).unwrap_err().code,
        "closed"
    );
    let expired = RunContext::new(1 << 20, Some(Instant::now()));
    let mut timeout = Grid.start(spec(), Config::new(6, 1), expired)?;
    assert_eq!(timeout.ask().unwrap_err().code, "deadline_exceeded");
    assert_eq!(timeout.report().stop, Some(Stop::Timeout));
    assert_eq!(timeout.report().stats.issued, 0);
    Ok(())
}
