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
fn reserved_spec_is_not_charged_twice_or_transferred_between_requests() -> Result<()> {
    let make = || {
        let mut problem = spec();
        problem.context = Some("x".repeat(65_536));
        problem
    };
    let probe = ctx();
    let config = Config::new(6, 0);
    let baseline = Grid.start(make(), config.clone(), probe.clone())?;
    let tight = RunContext::new(probe.peak_bytes(), None);
    let permit = tight.reserve(65_536)?;
    let session = Grid.start_reserved(make(), config.clone(), tight.clone(), permit)?;
    assert_eq!(tight.used_bytes(), probe.used_bytes());
    assert_eq!(session.spec(), baseline.spec());
    drop(session);
    assert_eq!(tight.used_bytes(), 0);
    let foreign = tight.reserve(65_536)?;
    assert!(matches!(
        Grid.start_reserved(make(), config, probe.clone(), foreign),
        Err(e) if e.code == "invalid_config" && e.field == "memory_bytes"
    ));
    assert_eq!(tight.used_bytes(), 0);
    drop(baseline);
    assert_eq!(probe.used_bytes(), 0);
    Ok(())
}

#[test]
fn zdt1_reply_table_follows_the_evaluated_batch_until_handoff() -> Result<()> {
    let mut problem = Zdt1::new([[0., 1.]; 2])?;
    let ctx = ctx();
    let mut session =
        Nsga2::new(16).start(problem.spec().clone(), Config::new(16, 7), ctx.clone())?;
    let batch = session.ask()?.unwrap();
    let bytes = batch.len() * size_of::<Reply>();
    let before = ctx.used_bytes();
    let other = ctx.reserve(ctx.memory_limit() - before - bytes + 1)?;
    let err = problem
        .evaluate_batch(&batch, session.spec(), &ctx)
        .unwrap_err();
    assert_eq!(err.code, "resource_exhausted");
    assert_eq!(session.report().stats.actual_rows, 0);
    let other = ctx.resize(other, ctx.memory_limit() - before - bytes)?;
    let replies = problem.evaluate_batch(&batch, session.spec(), &ctx)?;
    assert_eq!(ctx.used_bytes(), ctx.memory_limit());
    drop(replies);
    assert_eq!(ctx.used_bytes(), ctx.memory_limit() - bytes);
    drop(other);
    let replies = problem.evaluate_batch(&batch, session.spec(), &ctx)?;
    assert!(session.tell_batch(replies)?);
    assert_eq!(session.report().stats.committed, 16);
    drop((session, batch));
    assert_eq!(ctx.used_bytes(), 0);
    Ok(())
}

#[test]
fn unsubmitted_and_committed_values_keep_only_their_own_allocation() -> Result<()> {
    use std::sync::Arc;
    let mut task = Zdt1::new([[0., 1.]; 2])?;
    for commit in [false, true] {
        let ctx = ctx();
        let mut session =
            Nsga2::new(16).start(task.spec().clone(), Config::new(16, 1), ctx.clone())?;
        let batch = session.ask()?.unwrap();
        let first = task.evaluate_batch(&batch, session.spec(), &ctx)?;
        let second = task.evaluate_batch(&batch, session.spec(), &ctx)?;
        let Outcome::Valid(a) = first[0].outcome.clone() else {
            panic!()
        };
        let Outcome::Valid(b) = second[0].outcome.clone() else {
            panic!()
        };
        assert!(!Arc::ptr_eq(&a, &b));
        if commit {
            assert!(session.tell_batch(first)?);
            let evaluation = session.report().events[0].evaluation.as_ref().unwrap();
            let Outcome::Valid(values) = &evaluation.outcome else {
                panic!()
            };
            assert!(Arc::ptr_eq(values, &a));
        } else {
            drop(first);
        }
        drop((batch, session));
        assert!(ctx.used_bytes() >= 16 * size_of::<Reply>());
        drop(second);
        let one = size_of::<Values>() + 2 * size_of::<f64>();
        assert_eq!(ctx.used_bytes(), 2 * one);
        assert_eq!(a.f, b.f);
        drop(b);
        assert_eq!(ctx.used_bytes(), one);
        assert_eq!(
            ctx.reserve(ctx.memory_limit()).unwrap_err().code,
            "resource_exhausted"
        );
        drop(a);
        assert_eq!(ctx.used_bytes(), 0);
    }
    Ok(())
}

#[test]
fn quota_and_stop_conditions_precede_new_work() -> Result<()> {
    let tiny = RunContext::new(1, None);
    assert!(matches!(
        Grid.start(spec(), Config::new(6, 0), tiny.clone()),
        Err(e) if e.code == "resource_exhausted"
    ));
    assert_eq!(tiny.used_bytes(), 0);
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
fn frozen_spec_and_columns_are_charged_before_start_and_solve() -> Result<()> {
    let mut choice = spec();
    choice.variables[0].domain = Domain::Choice(vec!["x".repeat(1 << 20)]);
    let tiny = RunContext::new(1 << 16, None);
    let solver = Nsga2::new(1);
    let config = Config::new(1, 0);
    assert!(matches!(
        solver.clone().start(choice.clone(), config.clone(), tiny.clone()),
        Err(e) if e.code == "resource_exhausted"
    ));
    assert!(matches!(
        solver.solve(&mut Square(choice), config, tiny.clone()),
        Err(e) if e.code == "resource_exhausted"
    ));
    let mut wide = spec();
    wide.objectives[0].name = "n".repeat(40000);
    assert!(matches!(
        Grid.start(wide, Config::new(3, 1), tiny.clone()),
        Err(e) if e.code == "resource_exhausted"
    ));
    let mut sparse = spec();
    sparse.variables[0].unit = String::with_capacity(1 << 16);
    assert!(matches!(
        Grid.start(sparse, Config::new(3, 1), tiny.clone()),
        Err(e) if e.code == "resource_exhausted"
    ));
    assert_eq!(tiny.used_bytes(), 0);
    Ok(())
}

#[test]
fn isolated_content_and_reply_keep_their_own_spec_allocations() -> Result<()> {
    let context = RunContext::new(1 << 16, None);
    let mut choice = spec();
    choice.variables[0].domain = Domain::Choice(vec!["x".repeat(40000)]);
    let mut session = Nsga2::new(1).start(choice, Config::new(1, 0), context.clone())?;
    let content = session.ask()?.unwrap().pop().unwrap().content;
    drop(session);
    assert!(context.used_bytes() >= 40000);
    drop(content);
    assert_eq!(context.used_bytes(), 0);

    let mut wide = spec();
    wide.objectives[0].name = "f".repeat(24000);
    let mut session = Grid.start(wide, Config::new(3, 1), context.clone())?;
    let reply = score(&session.ask()?.unwrap()[0]);
    drop(session);
    assert!((24000..48000).contains(&context.used_bytes()));
    let columns = reply.columns;
    drop(reply.outcome);
    assert_eq!(columns.f[0].len(), 24000);
    let copy = columns.as_ref().clone();
    drop(columns);
    assert_eq!(context.used_bytes(), 0);
    assert_eq!(copy.f[0].len(), 24000);
    Ok(())
}

#[test]
fn survivor_history_charges_the_whole_population_for_each_small_batch() -> Result<()> {
    #[derive(Clone)]
    struct SteadyState;
    impl Solver for SteadyState {
        fn setup(&self, _: &ProblemSpec) -> Result<Schedule> {
            Ok(Schedule {
                initial: 256,
                offspring: 1,
                population: 256,
            })
        }
        fn propose(&mut self, state: Search<'_>, _: &mut Random) -> Result<Proposals> {
            Ok(Proposals::new(
                (0..state.count).map(|i| vec![Gene::Integer((i % 3) as i64)]),
            ))
        }
    }
    let context = ctx();
    let mut session = SteadyState.start(spec(), Config::new(512, 1), context.clone())?;
    let err = session.drive(&mut Square(spec())).unwrap_err();
    assert_eq!(err.code, "resource_exhausted");
    let mut report = session.into_report();
    assert!(!report.snapshots.is_empty());
    assert!(report.stats.committed < 512);
    let snapshot = report.snapshots.pop().unwrap();
    drop(report);
    assert_eq!(snapshot.survivors.len(), 256);
    assert!(context.used_bytes() >= 256 * size_of::<EventId>());
    drop(snapshot);
    assert_eq!(context.used_bytes(), 0);
    Ok(())
}

#[test]
fn history_capacity_stays_charged_after_moving_rows_out_of_the_report() -> Result<()> {
    let context = ctx();
    let mut report = Grid.solve(&mut Square(spec()), Config::new(6, 7), context.clone())?;
    let survivors = report.snapshots.pop().unwrap().survivors;
    let mut events = std::mem::take(&mut report.events);
    drop(report);
    events.clear();
    assert_eq!(survivors.len(), 3);
    let event_bytes = events.capacity() * size_of::<Event>();
    let id_bytes = survivors.len() * size_of::<EventId>();
    assert!(context.used_bytes() >= event_bytes + id_bytes);
    drop(events);
    assert!(context.used_bytes() >= id_bytes);
    drop(survivors);
    assert_eq!(context.used_bytes(), 0);
    Ok(())
}

#[test]
fn issued_fixed_width_evaluation_already_has_space_for_its_snapshot() -> Result<()> {
    let context = ctx();
    let mut session = Nsga2::new(1).start(spec(), Config::new(1, 0), context.clone())?;
    let batch = session.ask()?.unwrap();
    let elsewhere = context.reserve((1 << 20) - context.used_bytes())?;
    assert!(session.tell(vec![score(&batch[0])])?);
    assert_eq!(session.report().snapshots[0].survivors[0], batch[0].id);
    drop(elsewhere);
    drop(batch);
    drop(session);
    assert_eq!(context.used_bytes(), 0);
    Ok(())
}

#[test]
fn fixed_population_cannot_hide_a_second_large_dictionary() -> Result<()> {
    let mut problem = spec();
    problem.variables[0].domain = Domain::Choice(vec!["x".repeat(40 * 1024)]);
    let mut solver = Nsga2::new(1);
    solver.fix_initial(&problem, vec![vec![Gene::Choice(0)]])?;
    let tiny = RunContext::new(65536, None);
    assert!(matches!(
        solver.clone().start(problem.clone(), Config::new(1, 0), tiny.clone()),
        Err(e) if e.code == "resource_exhausted"
    ));
    assert_eq!(tiny.used_bytes(), 0);
    let mut session = solver.start(problem, Config::new(1, 0), ctx())?;
    let batch = session.ask()?.unwrap();
    assert!(session.tell(vec![score(&batch[0])])?);
    assert_eq!(session.report().stats.committed, 1);
    Ok(())
}

#[test]
fn original_proposal_must_have_one_gene_per_variable() -> Result<()> {
    #[derive(Clone)]
    struct WrongWidth;
    impl Solver for WrongWidth {
        fn setup(&self, _: &ProblemSpec) -> Result<Schedule> {
            Ok(Schedule {
                initial: 1,
                offspring: 1,
                population: 1,
            })
        }
        fn propose(&mut self, _: Search<'_>, _: &mut Random) -> Result<Proposals> {
            let mut rows = Proposals::new([vec![Gene::Integer(1)]]);
            rows.rows[0].original = Some(vec![Gene::Integer(1); 65536]);
            Ok(rows)
        }
    }
    let ctx = RunContext::new(65536, None);
    let mut session = WrongWidth.start(spec(), Config::new(1, 0), ctx.clone())?;
    let used = ctx.used_bytes();
    assert_eq!(session.ask().unwrap_err().code, "shape");
    assert_eq!(ctx.used_bytes(), used);
    assert_eq!(session.report().stats.issued, 0);
    assert!(session.report().events.is_empty());
    Ok(())
}

#[test]
fn oversized_shards_are_rejected_before_deduplication_even_after_failure() -> Result<()> {
    let ctx = RunContext::new(65536, None);
    let mut session = Grid.start(spec(), Config::new(3, 0), ctx.clone())?;
    let rows = session.ask()?.unwrap();
    let err = || Error::new("failed", "F", "driver", "远端失败");
    session.tell(vec![score(&rows[0]), score(&rows[1])])?;
    let peak = ctx.peak_bytes();
    let too_many = vec![rows[2].id; 65536];
    assert_eq!(session.fail(&too_many, err()).unwrap_err().code, "shape");
    assert_eq!(
        session.tell(vec![score(&rows[2]); 2]).unwrap_err().code,
        "shape"
    );
    assert_eq!(session.missing(), [rows[2].id]);
    ctx.cancel();
    assert_eq!(session.ask().unwrap_err().code, "cancelled");
    assert_eq!(session.fail(&too_many, err()).unwrap_err().code, "shape");
    assert_eq!(ctx.peak_bytes(), peak);
    assert_eq!(session.report().stats.actual_rows, 2);
    assert_eq!(
        session.tell(vec![score(&rows[2])]).unwrap_err().code,
        "closed"
    );
    assert_eq!(session.report().stats.actual_rows, 3);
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
        let at_stop = session.report().stats;
        assert_eq!((at_stop.calls, at_stop.actual_rows), (2, 2));
        for index in [0, 1] {
            assert!(session.tell(vec![score(&batch[index])]).is_err());
        }
        assert_eq!(
            session.report().stats.evaluation_time,
            at_stop.evaluation_time
        );
        assert_eq!(session.report().stats.actual_rows, 2);
        std::thread::sleep(Duration::from_millis(2));
        assert_eq!(
            session.tell(vec![score(&batch[2])]).unwrap_err().code,
            "closed"
        );
        let late = session.report().stats;
        assert_eq!((late.calls, late.actual_rows), (3, 3));
        assert!(late.evaluation_time > at_stop.evaluation_time);
        assert!(session.tell(vec![score(&batch[2])]).is_err());
        let stats = session.report().stats;
        assert_eq!((stats.calls, stats.actual_rows, stats.completed), (3, 3, 1));
        assert_eq!(stats.evaluation_time, late.evaluation_time);
        assert_eq!(stats.committed, 0);
        assert!(
            session
                .report()
                .events
                .iter()
                .all(|e| e.evaluation.is_none())
        );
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

#[derive(Clone)]
struct Adaptive {
    round: usize,
}
impl Solver for Adaptive {
    fn iteration(&self, _: &ProblemSpec) -> Result<Iteration<Self>> {
        Ok(Iteration::Dynamic(|solver, report| {
            let count = match solver.round {
                0 => 3,
                1 if report.archive[0].values.f == [1.] => 1,
                2 if report.archive[0].values.f == [0.] => 2,
                _ => return Ok(None),
            };
            Ok(Some(BatchPlan {
                count,
                population: 0,
            }))
        }))
    }
    fn checkpoint_version(&self) -> Option<String> {
        Some("自适应搜索1".into())
    }
    fn propose(&mut self, search: Search<'_>, _: &mut Random) -> Result<Proposals> {
        let x = match self.round {
            0 => vec![-2, -1, 2],
            1 => vec![0],
            _ => vec![0, 1],
        };
        assert_eq!(search.count, x.len());
        self.round += 1;
        Ok(Proposals::new(
            x.into_iter().map(|v| vec![Gene::Integer(v)]),
        ))
    }
}

#[test]
fn adaptive_batches_follow_committed_results_and_stop_without_a_population() -> Result<()> {
    let solver = Adaptive { round: 0 };
    let mut session = solver.clone().start(spec(), Config::new(10, 1), ctx())?;
    for expected in [3, 1, 2] {
        let batch = session.ask()?.unwrap();
        assert_eq!(batch.len(), expected);
        session.tell(batch.iter().rev().map(score).collect())?;
        session = session.checkpoint()?.resume(&spec(), &solver)?;
    }
    assert!(session.ask()?.is_none());
    let report = session.report();
    assert!(report.snapshots.iter().all(|s| s.survivors.is_empty()));
    assert_eq!(report.archive[0].values.f, [0.]);
    assert_eq!(
        (report.stop, report.remaining()),
        (Some(Stop::Termination), 4)
    );
    assert_eq!((report.stats.issued, report.stats.committed), (6, 6));

    let mut frozen = spec();
    frozen.deterministic = true;
    frozen.context = Some("自适应窗口".into());
    let mut cfg = Config::new(6, 1);
    cfg.cache_capacity = 4;
    let direct = solver.clone().solve(&mut Square(frozen), cfg, ctx())?;
    assert_eq!(direct.stop, Some(Stop::Budget));
    assert_eq!(
        (
            direct.stats.committed,
            direct.stats.actual_rows,
            direct.stats.cache_hits
        ),
        (6, 5, 1)
    );
    let short = solver.solve(&mut Square(spec()), Config::new(5, 1), ctx())?;
    assert_eq!((short.stop, short.stats.issued), (Some(Stop::Remainder), 4));
    Ok(())
}

#[test]
fn exact_adaptive_search_cannot_finish_with_unspent_budget() -> Result<()> {
    for budget in [5, 6, 7] {
        let mut cfg = Config::new(budget, 1);
        cfg.exact = true;
        let mut session = Adaptive { round: 0 }.start(spec(), cfg, ctx())?;
        let result = session.drive(&mut Square(spec()));
        if budget == 6 {
            result?;
            assert_eq!(session.report().stop, Some(Stop::Budget));
            assert_eq!(session.report().stats.committed, 6);
        } else {
            assert_eq!(result.unwrap_err().code, "budget");
            assert_eq!(session.report().stop, Some(Stop::Failed));
            assert_eq!(
                session.report().stats.issued,
                if budget == 5 { 4 } else { 6 }
            );
        }
    }
    Ok(())
}

#[test]
fn checkpoint_checks_the_run_and_the_declared_schedule() -> Result<()> {
    #[derive(Clone)]
    struct Fixed(usize);
    impl Solver for Fixed {
        fn checkpoint_version(&self) -> Option<String> {
            Some("网格1".into())
        }
        fn setup(&self, _: &ProblemSpec) -> Result<Schedule> {
            Ok(Schedule {
                initial: 3,
                offspring: self.0,
                population: 3,
            })
        }
        fn propose(&mut self, search: Search<'_>, _: &mut Random) -> Result<Proposals> {
            Ok(Proposals::new(
                (0..search.count).map(|i| vec![Gene::Integer(i as i64)]),
            ))
        }
    }
    let run = || -> Result<AskTell<Fixed>> {
        let mut s = Fixed(3).start(spec(), Config::new(6, 0), ctx())?;
        let batch = s.ask()?.unwrap();
        s.tell(batch.iter().map(score).collect())?;
        Ok(s)
    };
    assert!(run()?.checkpoint()?.resume(&spec(), &Fixed(1)).is_err());
    let session = run()?;
    session.context().cancel();
    assert!(matches!(session.checkpoint(), Err(e) if e.code == "cancelled"));
    Ok(())
}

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
fn reused_values_return_spare_capacity_even_after_sharing_again() -> Result<()> {
    use std::sync::Arc;
    for separate in [false, true] {
        let context = ctx();
        let mut session = Nsga2::new(1).start(spec(), Config::new(1, 0), context.clone())?;
        let batch = session.ask()?.unwrap();
        let before = context.used_bytes();
        // 保留首次评价时，再次评价要为独立的缓冲区付费，不能复用定长份额。
        let earlier = separate.then(|| score(&batch[0]));
        let mut f = Vec::with_capacity(4096);
        f.push(1.);
        let make =
            |values| ReplyBatch::try_collect(&context, [Ok(batch[0].reply(values))].into_iter());
        let first = make(Values::objectives(f))?;
        let Outcome::Valid(values) = first[0].outcome.clone() else {
            panic!()
        };
        drop(first);
        let mut compact = Arc::try_unwrap(values).unwrap();
        compact.f = vec![1.];
        let reply = batch[0].reply(compact);
        let Outcome::Valid(shared) = reply.outcome.clone() else {
            panic!()
        };
        let second = ReplyBatch::try_collect(&context, [Ok(reply)].into_iter())?;
        let one = size_of::<Values>() + size_of::<f64>();
        let retained = before + usize::from(separate) * one + size_of::<Reply>();
        let rest = context.reserve(context.memory_limit() - retained)?;
        assert!(session.tell_batch(second)?);
        let evaluation = session.report().events[0].evaluation.as_ref().unwrap();
        let Outcome::Valid(committed) = &evaluation.outcome else {
            panic!()
        };
        assert!(Arc::ptr_eq(committed, &shared));
        drop((rest, earlier, batch, session));
        assert_eq!(context.used_bytes(), one);
        drop(shared);
        assert_eq!(context.used_bytes(), 0);
    }
    Ok(())
}

#[test]
fn retries_can_use_the_first_replies_reservation_at_handoff() -> Result<()> {
    for native in [false, true] {
        let context = ctx();
        let mut session = Nsga2::new(1).start(spec(), Config::new(1, 0), context.clone())?;
        let batch = session.ask()?.unwrap();
        let table = if native { size_of::<Reply>() } else { 0 };
        let other = context.reserve(context.memory_limit() - context.used_bytes() - table)?;
        let first = score(&batch[0]);
        let retry = batch[0].reply(Values::objectives(vec![7.]));
        drop(first);
        if native {
            let replies = ReplyBatch::try_collect(&context, [Ok(retry)].into_iter())?;
            assert!(session.tell_batch(replies)?);
        } else {
            assert!(session.tell(vec![retry])?);
        }
        assert_eq!(session.report().archive[0].values.f, [7.]);
        drop((other, session, batch));
        assert_eq!(context.used_bytes(), 0);
    }
    Ok(())
}

#[test]
fn either_release_order_reclaims_the_extra_retry_allocation() -> Result<()> {
    for release_first in [true, false] {
        let context = ctx();
        let mut session = Nsga2::new(1).start(spec(), Config::new(1, 0), context.clone())?;
        let batch = session.ask()?.unwrap();
        let before = context.used_bytes();
        let make = || ReplyBatch::try_collect(&context, [Ok(score(&batch[0]))].into_iter());
        let first = make()?;
        let second = make()?;
        let row = size_of::<Values>() + size_of::<f64>();
        assert_eq!(context.used_bytes(), before + 2 * size_of::<Reply>() + row);
        let (discard, keep) = if release_first {
            (first, second)
        } else {
            (second, first)
        };
        drop(discard);
        let remaining = context.reserve(context.memory_limit() - before - size_of::<Reply>())?;
        assert!(session.tell_batch(keep)?);
        drop((batch, session, remaining));
        assert_eq!(context.used_bytes(), 0);
    }
    Ok(())
}

#[test]
fn reused_values_can_grow_into_the_destination_batches_reservation() -> Result<()> {
    use std::sync::Arc;
    let context = ctx();
    let mut wide = spec();
    wide.objectives = (0..64)
        .map(|i| Objective::new(&format!("目标{i}"), "", Direction::Min))
        .collect();
    let mut a = Nsga2::new(1).start(spec(), Config::new(1, 1), context.clone())?;
    let mut b = Nsga2::new(1).start(wide, Config::new(1, 2), context.clone())?;
    let first = a.ask()?.unwrap();
    let second = b.ask()?.unwrap();
    let original = ReplyBatch::try_collect(&context, [Ok(score(&first[0]))].into_iter())?;
    let Outcome::Valid(values) = original[0].outcome.clone() else {
        panic!()
    };
    drop(original);
    let mut values = Arc::try_unwrap(values).unwrap();
    values.f = vec![1.; 64];
    let other =
        context.reserve(context.memory_limit() - context.used_bytes() - size_of::<Reply>())?;
    let wide = ReplyBatch::try_collect(&context, [Ok(second[0].reply(values))].into_iter())?;
    assert!(b.tell_batch(wide)?);
    assert_eq!(b.report().archive[0].values.f, [1.; 64]);
    assert!(a.tell(vec![score(&first[0])])?);
    drop((a, b, first, second, other));
    assert_eq!(context.used_bytes(), 0);
    Ok(())
}

#[test]
fn a_narrow_result_does_not_keep_a_wider_sessions_reservation() -> Result<()> {
    use std::sync::Arc;
    let context = RunContext::new(8 << 20, None);
    let mut wide = spec();
    wide.objectives = (0..4096)
        .map(|i| Objective::new(&format!("目标{i}"), "", Direction::Min))
        .collect();
    let mut a = Nsga2::new(1).start(wide, Config::new(1, 1), context.clone())?;
    let mut b = Nsga2::new(1).start(spec(), Config::new(1, 2), context.clone())?;
    let first = a.ask()?.unwrap();
    let second = b.ask()?.unwrap();
    let repack = |candidate: &Candidate, values| {
        ReplyBatch::try_collect(&context, [Ok(candidate.reply(values))].into_iter())
    };
    let original = repack(&first[0], Values::objectives(vec![1.; 4096]))?;
    let Outcome::Valid(values) = original[0].outcome.clone() else {
        panic!()
    };
    drop(original);
    let mut values = Arc::try_unwrap(values).unwrap();
    values.f = vec![1.];
    let narrow = repack(&second[0], values)?;
    let Outcome::Valid(kept) = narrow[0].outcome.clone() else {
        panic!()
    };
    assert!(b.tell_batch(narrow)?);
    drop((a, b, first, second));
    let one = size_of::<Values>() + size_of::<f64>();
    let remaining = context.reserve(context.memory_limit() - one)?;
    assert_eq!(context.used_bytes(), context.memory_limit());
    assert_eq!(kept.f, [1.]);
    drop((remaining, kept));
    assert_eq!(context.used_bytes(), 0);
    Ok(())
}

#[test]
fn re_expanding_a_short_reply_uses_its_available_reservation() -> Result<()> {
    use std::sync::Arc;
    let context = ctx();
    let mut session = Nsga2::new(1).start(spec(), Config::new(1, 0), context.clone())?;
    let batch = session.ask()?.unwrap();
    let other =
        context.reserve(context.memory_limit() - context.used_bytes() - size_of::<Reply>())?;
    let repack =
        |values| ReplyBatch::try_collect(&context, [Ok(batch[0].reply(values))].into_iter());
    let short = repack(Values::objectives(vec![]))?;
    let Outcome::Valid(v) = short[0].outcome.clone() else {
        panic!()
    };
    drop(short);
    let mut values = Arc::try_unwrap(v).unwrap();
    values.f.push(1.);
    values.f.shrink_to_fit();
    assert!(session.tell_batch(repack(values)?)?);
    drop((other, session, batch));
    assert_eq!(context.used_bytes(), 0);
    Ok(())
}

#[test]
fn invalid_short_row_returns_the_whole_fixed_reservation() -> Result<()> {
    let context = ctx();
    let mut session = Nsga2::new(1).start(spec(), Config::new(1, 0), context.clone())?;
    let batch = session.ask()?.unwrap();
    let before = context.used_bytes();
    let short = batch[0].reply(Values::objectives(vec![]));
    let bad = ReplyBatch::try_collect(&context, [Ok(short)].into_iter())?;
    assert_eq!(session.tell_batch(bad).unwrap_err().code, "shape");
    let other = context.reserve(context.memory_limit() - before)?;
    assert!(session.tell(vec![score(&batch[0])])?);
    drop((other, session, batch));
    assert_eq!(context.used_bytes(), 0);
    Ok(())
}

fn reserved_text(bytes: usize) -> String {
    let mut text = String::with_capacity(bytes);
    text.push('x');
    text
}

#[test]
fn reply_text_follows_unsubmitted_batches_and_transfers_without_a_second_charge() -> Result<()> {
    let context = RunContext::new(1 << 16, None);
    let mut session = Grid.start(spec(), Config::new(3, 0), context.clone())?;
    let batch = session.ask()?.unwrap();
    let before = context.used_bytes();
    let mut excessive = score(&batch[1]);
    excessive.evidence = Some(reserved_text(context.memory_limit()));
    for bad in [
        batch[1].invalid(reserved_text(context.memory_limit())),
        excessive,
    ] {
        let rows = [Ok(batch[0].invalid(reserved_text(100))), Ok(bad)];
        let err = ReplyBatch::try_collect(&context, rows.into_iter()).unwrap_err();
        assert_eq!(err.code, "resource_exhausted");
        assert_eq!(context.used_bytes(), before);
        assert_eq!(session.missing().len(), 3);
    }

    let make = || {
        let mut invalid = batch[0].invalid(reserved_text(1024));
        invalid.evidence = Some(reserved_text(2048));
        let mut valid = score(&batch[1]);
        valid.evidence = Some(reserved_text(4096));
        ReplyBatch::try_collect(
            &context,
            [Ok(invalid), Ok(valid), Ok(score(&batch[2]))].into_iter(),
        )
    };
    let bytes = 3 * size_of::<Reply>() + 1024 + 2048 + 4096;
    let one = make()?;
    assert_eq!(context.used_bytes(), before + bytes);
    let two = make()?;
    // 两次各有两行有效，超过三个候选已预留的空间一行。
    let extra_row = size_of::<Values>() + size_of::<f64>();
    assert_eq!(context.used_bytes(), before + 2 * bytes + extra_row);
    drop((one, two));
    assert_eq!(context.used_bytes(), before);
    let other = context.reserve(context.memory_limit() - before - bytes)?;
    let replies = make()?;
    assert_eq!(context.used_bytes(), context.memory_limit());
    assert!(session.tell_batch(replies)?);
    let events = &session.report().events;
    let invalid = events[0].evaluation.clone().unwrap();
    let valid = events[1].evaluation.clone().unwrap();
    drop((session, batch, other));
    assert!(context.used_bytes() >= 1024 + 2048 + 4096);
    assert_eq!(valid.evidence.as_deref(), Some("x"));
    let retained = context.used_bytes();
    drop(invalid);
    assert_eq!(retained - context.used_bytes(), 1024 + 2048);
    drop(valid);
    assert_eq!(context.used_bytes(), 0);
    Ok(())
}

#[test]
fn shared_reply_columns_have_one_owner_and_foreign_batches_cannot_pay_for_a_session() -> Result<()>
{
    use std::sync::Arc;
    let context = RunContext::new(1 << 16, None);
    let foreign = ctx();
    let mut session = Grid.start(spec(), Config::new(3, 0), context.clone())?;
    let batch = session.ask()?.unwrap();
    let before = context.used_bytes();
    let mut oversized = score(&batch[0]);
    Arc::make_mut(&mut oversized.columns).f[0] = reserved_text(context.memory_limit());
    let err = ReplyBatch::try_collect(&context, [Ok(oversized)].into_iter()).unwrap_err();
    assert_eq!(err.code, "resource_exhausted");
    assert_eq!(context.used_bytes(), before);

    let columns = Arc::new(Columns::from(session.spec()));
    let custom = |candidate: &Candidate| {
        let mut reply = score(candidate);
        reply.columns = columns.clone();
        Ok(reply)
    };
    let replies = ReplyBatch::try_collect(&context, batch.iter().map(custom))?;
    let held = context.used_bytes() - before - 3 * size_of::<Reply>();
    assert_eq!(
        held,
        size_of::<Columns>() + size_of::<String>() + "误差".len()
    );
    drop(replies);
    assert_eq!(context.used_bytes(), before + held);
    let err = ReplyBatch::try_collect(&foreign, batch.iter().map(custom)).unwrap_err();
    assert_eq!(err.code, "invalid_config");
    drop(columns);
    assert_eq!(context.used_bytes(), before);

    let mut reply = batch[0].invalid("无效");
    reply.columns = Arc::new(Columns::from(session.spec()));
    let alien = ReplyBatch::try_collect(&foreign, [Ok(reply)].into_iter())?;
    assert_eq!(
        session.tell_batch(alien).unwrap_err().code,
        "invalid_config"
    );
    assert_eq!(foreign.used_bytes(), 0);
    assert_eq!(session.report().stats.actual_rows, 0);
    assert!(session.tell_batch(ReplyBatch::try_collect(
        &context,
        batch.iter().map(|c| Ok(score(c)))
    )?)?);
    drop((batch, session));
    assert_eq!(context.used_bytes(), 0);
    Ok(())
}

#[test]
fn reply_storage_quota_is_atomic_even_for_spare_capacity() -> Result<()> {
    let context = RunContext::new(1 << 16, None);
    let mut session = Grid.start(spec(), Config::new(3, 0), context.clone())?;
    let batch = session.ask()?.unwrap();
    let before = context.used_bytes();
    let mut with_evidence = score(&batch[1]);
    with_evidence.evidence = Some("a".repeat(1 << 16));
    let mut values = Vec::with_capacity(1 << 13);
    values.push(1.);
    for oversized in [
        with_evidence,
        batch[1].invalid("a".repeat(1 << 16)),
        batch[1].reply(Values::objectives(values)),
    ] {
        let err = session
            .tell(vec![batch[0].invalid("原因"), oversized])
            .unwrap_err();
        assert_eq!(err.code, "resource_exhausted");
        assert_eq!(session.missing().len(), 3);
        assert_eq!(context.used_bytes(), before);
        assert_eq!(session.report().stats.completed, 0);
    }
    assert!(session.tell(batch.iter().map(score).collect())?);
    assert_eq!(session.report().stats.actual_rows, 3);
    Ok(())
}

#[test]
fn shared_reply_allocations_outlive_the_session_but_deep_copies_do_not_pin_it() -> Result<()> {
    let context = ctx();
    let run = || -> Result<Report> {
        let mut session = Grid.start(spec(), Config::new(3, 1), context.clone())?;
        let batch = session.ask()?.unwrap();
        let mut reply = batch[0].invalid("a".repeat(5000));
        reply.evidence = Some("b".repeat(6000));
        let mut f = Vec::with_capacity(1024);
        f.push(1.);
        session.tell(vec![
            reply,
            batch[1].reply(Values::objectives(f)),
            score(&batch[2]),
        ])?;
        Ok(session.into_report())
    };
    let content = run()?.events[0].candidate.content.clone();
    assert!(context.used_bytes() > 0);
    drop(content);
    assert_eq!(context.used_bytes(), 0);
    let evaluation = run()?.events[0].evaluation.clone().unwrap();
    assert!(context.used_bytes() >= 11000);
    drop(evaluation);
    assert_eq!(context.used_bytes(), 0);
    let values = run()?.population[0].values.clone();
    assert!(context.used_bytes() >= 8192);
    let owned = values.as_ref().clone();
    assert_eq!(&owned, values.as_ref());
    drop(values);
    assert_eq!(context.used_bytes(), 0);
    assert_eq!(owned.f, [1.]);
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
    let at_failure = s.report().stats.evaluation_time;
    assert!(s.tell(vec![score(&batch[0])]).is_err());
    assert!(s.fail(&[batch[1].id], error()).is_err());
    assert_eq!(s.report().stats.evaluation_time, at_failure);
    std::thread::sleep(std::time::Duration::from_millis(2));
    assert!(s.tell(vec![score(&batch[2])]).is_err());
    let late = s.report().stats;
    assert_eq!((late.actual_rows, late.calls, late.failed), (3, 3, 1));
    assert!(late.evaluation_time > at_failure);
    assert!(s.tell(vec![score(&batch[2])]).is_err());
    let report = s.report();
    assert_eq!(report.stop, Some(Stop::Failed));
    assert_eq!(report.stats.evaluation_time, late.evaluation_time);
    assert_eq!((report.stats.actual_rows, report.stats.calls), (3, 3));
    assert_eq!((report.stats.completed, report.uncommitted()), (1, 3));
    assert!(report.events.iter().all(|e| e.evaluation.is_none()));
    assert!(report.archive.is_empty() && report.snapshots.is_empty());
    Ok(())
}

#[test]
fn diagnostics_use_quota_while_published_and_while_preparing_the_next_batch() -> Result<()> {
    #[derive(Clone)]
    struct OneAtATime;
    impl Solver for OneAtATime {
        fn iteration(&self, _: &ProblemSpec) -> Result<Iteration<Self>> {
            Ok(Iteration::Dynamic(|_, _| {
                Ok(Some(BatchPlan {
                    count: 1,
                    population: 0,
                }))
            }))
        }
        fn propose(&mut self, _: Search<'_>, _: &mut Random) -> Result<Proposals> {
            Ok(Proposals::new([vec![Gene::Integer(1)]]))
        }
    }
    let mut problem = spec();
    problem.g.push(Constraint::new("排放", "", 0., 1.));
    let mut cfg = Config::new(257, 0);
    cfg.infeasible_capacity = 256;
    let ctx = ctx();
    let mut session = OneAtATime.start(problem, cfg, ctx.clone())?;
    for violation in (1..=256).rev() {
        let batch = session.ask()?.unwrap();
        session.tell(vec![batch[0].reply(Values::new(
            vec![0.],
            vec![violation as f64],
            vec![],
        ))])?;
    }
    assert_eq!(session.report().infeasible[0].cv, 1.);
    assert_eq!(session.report().infeasible[255].cv, 256.);
    let elsewhere = ctx.reserve((1 << 20) - ctx.used_bytes() - 4096)?;
    assert_eq!(session.ask().unwrap_err().code, "resource_exhausted");
    assert_eq!(session.report().stats.issued, 256);
    drop(elsewhere);
    let mut report = session.into_report();
    let retained = ctx.used_bytes();
    let view = report.infeasible.clone();
    drop(std::mem::take(&mut report.infeasible));
    assert_eq!(ctx.used_bytes(), retained);
    assert_eq!(view[255].cv, 256.);
    drop(view);
    assert!(retained - ctx.used_bytes() >= 256 * size_of::<Individual>());
    drop(report);
    assert_eq!(ctx.used_bytes(), 0);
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
fn cancelled_driver_counts_malformed_micro_batch_as_failed_work() -> Result<()> {
    struct Broken(ProblemSpec, bool);
    impl Problem for Broken {
        fn spec(&self) -> &ProblemSpec {
            &self.0
        }
        fn evaluate_batch(
            &mut self,
            batch: &[Candidate],
            _: &ProblemSpec,
            context: &RunContext,
        ) -> Result<ReplyBatch> {
            let count = if self.1 { 2 } else { 1 };
            ReplyBatch::try_collect(
                context,
                (0..count).map(|i| {
                    context.cancel();
                    Ok(if i == 0 {
                        score(&batch[0])
                    } else {
                        batch[1].reply(Values::objectives(vec![f64::NAN]))
                    })
                }),
            )
        }
    }
    for nonfinite in [false, true] {
        let mut cfg = Config::new(3, 1);
        cfg.micro_batch = 2;
        let mut s = Grid.start(spec(), cfg, ctx())?;
        assert_eq!(
            s.drive(&mut Broken(spec(), nonfinite)).unwrap_err().code,
            "cancelled"
        );
        let report = s.report();
        assert_eq!(report.stop, Some(Stop::Cancelled));
        let stats = report.stats;
        assert_eq!((stats.calls, stats.actual_rows, stats.failed), (1, 2, 2));
        assert_eq!(
            (stats.completed, stats.committed, report.uncommitted()),
            (0, 0, 3)
        );
        assert!(report.events.iter().all(|e| e.evaluation.is_none()));
        let retransmit = report.events[..2]
            .iter()
            .map(|e| score(&e.candidate))
            .collect();
        assert!(s.tell(retransmit).is_err());
        assert_eq!(s.report().stats.actual_rows, 2);
    }
    Ok(())
}

#[test]
fn cancellation_seen_by_ask_keeps_only_outstanding_work_for_late_accounting() -> Result<()> {
    let context = ctx();
    let mut s = Grid.start(spec(), Config::new(3, 1), context.clone())?;
    let batch = s.ask()?.unwrap();
    context.cancel();
    assert_eq!(s.ask().unwrap_err().code, "cancelled");
    let error = Error::new("failed", "F", "driver", "执行失败");
    assert!(s.fail(&[batch[1].id], error).is_err());
    assert!(s.tell(vec![score(&batch[1]), score(&batch[0])]).is_err());
    assert!(s.tell(vec![score(&batch[2]), score(&batch[0])]).is_err());
    let report = s.report();
    let stats = report.stats;
    assert_eq!((stats.calls, stats.actual_rows, stats.failed), (2, 3, 1));
    assert_eq!(report.stop, Some(Stop::Cancelled));
    assert_eq!(stats.committed, 0);
    assert!(report.snapshots.is_empty());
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
            ctx: &RunContext,
        ) -> Result<ReplyBatch> {
            if batch[0].id.row == 0 {
                ReplyBatch::try_collect(ctx, batch.iter().map(|c| Ok(score(c))))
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
    let v = match c.x()[0] {
        Gene::Integer(v) => v,
        Gene::Choice(index) => index as i64,
        _ => unreachable!(),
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
    ) -> Result<ReplyBatch> {
        ReplyBatch::try_collect(ctx, batch.iter().rev().map(|c| Ok(score(c))))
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
    assert!(matches!(
        Grid.start(spec(), Config::new(6, 1), expired.clone()),
        Err(e) if e.code == "deadline_exceeded"
    ));
    assert_eq!(expired.used_bytes(), 0);
    Ok(())
}
