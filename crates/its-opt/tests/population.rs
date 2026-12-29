use its_opt::*;

#[test]
fn fixed_initial_charges_only_distinct_repaired_rows() -> Result<()> {
    let spec = ProblemSpec::new(
        "固定初代",
        "1",
        vec![Variable::new("x", "", Domain::Real { min: 0., max: 1. })],
        vec![Objective::new("成本", "", Direction::Min)],
    );
    let mut solver = Nsga2::new(6);
    let points = [2., 1., -1., 0.5, 0.5, 0.].map(|v| vec![Gene::Real(v)]);
    assert_eq!(solver.fix_initial(&spec, points.into())?, [0, 2, 3]);
    let start = |budget, exact| {
        let mut config = Config::new(budget, 7);
        config.exact = exact;
        solver
            .clone()
            .start(spec.clone(), config, RunContext::new(1 << 20, None))
    };
    let mut session = start(3, true)?;
    let batch = session.ask()?.unwrap();
    assert_eq!(batch.len(), 3);
    for (c, (raw, x)) in batch.iter().zip([(2., 1.), (-1., 0.), (0.5, 0.5)]) {
        assert_eq!(c.original(), [Gene::Real(raw)]);
        assert_eq!(c.x(), [Gene::Real(x)]);
    }
    assert_eq!(session.report().stats.discarded, 3);
    assert_eq!(session.report().stats.issued, 3);
    assert_eq!(session.report().remaining(), 0);
    assert!(
        session.tell(
            batch
                .iter()
                .rev()
                .map(|c| c.reply(Values::objectives(vec![c.id.row as f64])))
                .collect(),
        )?
    );
    assert!(session.ask()?.is_none());
    let report = session.report();
    assert_eq!(report.stop, Some(Stop::Budget));
    assert_eq!(report.stats.actual_rows, 3);
    assert_eq!(report.stats.committed, 3);
    assert_eq!(report.archive[0].candidate.original(), [Gene::Real(2.)]);
    assert_eq!(start(2, true).err().unwrap().code, "budget");
    let mut short = start(2, false)?;
    assert!(short.ask()?.is_none());
    assert_eq!(short.report().stop, Some(Stop::Remainder));
    assert_eq!(short.report().stats.issued, 0);
    Ok(())
}

#[test]
fn fixed_initial_uses_configured_duplicate_rule_before_scheduling() -> Result<()> {
    let spec = ProblemSpec::new(
        "自定义去重",
        "1",
        vec![
            Variable::new("主开关", "", Domain::Binary),
            Variable::new("旁路", "", Domain::Binary),
        ],
        vec![Objective::new("成本", "", Direction::Min)],
    );
    let mut solver = Nsga2 {
        operators: Operators {
            duplicate: Operator::mixed("只比较主开关", "1", |a, b| a[0] == b[0]),
            ..Operators::default()
        },
        ..Nsga2::new(4)
    };
    let points = [[true, false], [true, true], [false, true]].map(|x| x.map(Gene::Binary).into());
    assert_eq!(solver.fix_initial(&spec, points.into())?, [0, 2]);
    let mut session = solver.start(spec, Config::new(4, 7), RunContext::new(1 << 20, None))?;
    let batch = session.ask()?.unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0].x(), [Gene::Binary(true), Gene::Binary(false)]);
    assert_eq!(session.report().stats.discarded, 1);
    assert_eq!(session.report().remaining(), 2);
    Ok(())
}

#[test]
fn energy_prefers_larger_first_objective_when_maximizing() -> Result<()> {
    let spec = ProblemSpec::new(
        "选解",
        "1",
        vec![Variable::new("x", "", Domain::Binary)],
        vec![
            Objective::new("发电量", "", Direction::Max),
            Objective::new("成本", "", Direction::Min),
        ],
    );
    let front = [[2., 1.], [5., 3.]].map(|f| Values::objectives(f.into()));
    assert_eq!(spec.select(&front.each_ref(), Selection::Energy)?, 1);
    Ok(())
}

#[test]
fn feasible_layers_crowding_and_offline_choice_keep_source_rows() -> Result<()> {
    let mut spec = ProblemSpec::new(
        "前沿",
        "1",
        vec![Variable::new("x", "", Domain::Real { min: 0., max: 5. })],
        vec![
            Objective::new("能耗", "", Direction::Min),
            Objective::new("产量", "", Direction::Max),
        ],
    );
    spec.g.push(Constraint::new("约束", "", 0., 1.));
    let x: Vec<_> = [0., 1., 2., 3., 1., 4., 5.]
        .map(|x| vec![Gene::Real(x)])
        .into();
    let values = [
        [0., 0.],
        [1., 2.],
        [4., 4.],
        [5., 1.],
        [1., 2.],
        [-1., 4.],
        [0., 2.],
    ]
    .into_iter()
    .enumerate()
    .map(|(i, f)| {
        Values::new(
            f.into(),
            vec![if i >= 5 { (7 - i) as f64 } else { 0. }],
            vec![],
        )
    })
    .collect::<Vec<_>>();
    let order = spec.rank_fixed(&x, &values)?;
    assert_eq!(
        order.iter().map(|r| r.row).collect::<Vec<_>>(),
        [0, 1, 2, 3, 6, 5]
    );
    assert_eq!(order[1].crowding, Some(1.));
    assert_eq!(order[2].crowding, Some(f64::INFINITY));
    assert_eq!(order[3].rank, Some(1));
    assert_eq!(order[4].rank, None);
    assert_eq!(order[5].cv, 2.);
    assert_eq!(
        survivors(&order, 2)
            .iter()
            .map(|r| r.row)
            .collect::<Vec<_>>(),
        [2, 0]
    );
    let front = order[..3]
        .iter()
        .map(|r| &values[r.row])
        .collect::<Vec<_>>();
    assert_eq!(spec.select(&front, Selection::Balanced)?, 1);
    assert_eq!(spec.select(&front, Selection::Energy)?, 0);
    assert!(spec.select(&[], Selection::Balanced).is_err());
    assert!(spec.rank_fixed(&x, &values[..6]).is_err());
    assert_eq!(
        spec.rank_continuous(&[0., 1., 2., 3., 1., 4., 5.], &values)?,
        order
    );
    assert!(spec.rank_continuous(&[0., 1., 2.], &values).is_err());
    Ok(())
}

#[test]
fn mixed_domain_and_constraint_boundaries() -> Result<()> {
    let low = (1_i64 << 54) + 1;
    let mut spec = ProblemSpec::new(
        "混合",
        "1",
        vec![
            Variable::new("速度", "m/s", Domain::Real { min: -1., max: 1. }),
            Variable::new(
                "序号",
                "",
                Domain::Integer {
                    min: low,
                    max: low + 6,
                    step: 3,
                },
            ),
            Variable::new("开关", "", Domain::Binary),
            Variable::new("车间", "", Domain::Choice(vec!["甲".into(), "乙".into()])),
        ],
        vec![Objective::new("产量", "t", Direction::Max)],
    );
    spec.g.push(Constraint::new("损耗", "kg", 0.5, 2.));
    spec.h.push(Constraint::new("偏差", "mm", 0.25, 4.));
    spec.validate()?;
    let point = |i| {
        vec![
            Gene::Real(-0.),
            Gene::Integer(i),
            Gene::Binary(true),
            Gene::Choice(1),
        ]
    };
    spec.validate_point(&point(low + 3))?;
    assert!(spec.validate_point(&point(low + 1)).is_err());
    assert!(spec.validate_point(&point(low + 9)).is_err());
    let mut wrong = point(low);
    wrong[3] = Gene::Integer(1);
    assert!(spec.validate_point(&wrong).is_err());
    let exact = Values::new(vec![2.], vec![0.5], vec![-0.25]);
    assert_eq!(spec.violation(&exact)?, 0.);
    assert_eq!(
        spec.violation(&Values::new(vec![1.], vec![1.5], vec![1.25]))?,
        0.75
    );
    assert!(
        spec.violation(&Values::new(vec![f64::NAN], vec![0.], vec![0.]))
            .is_err()
    );
    assert!(spec.violation(&Values::objectives(vec![1.])).is_err());
    spec.g[0].scale = 0.;
    assert!(spec.validate().is_err());
    Ok(())
}
