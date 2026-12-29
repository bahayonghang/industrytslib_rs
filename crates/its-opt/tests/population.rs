use its_opt::*;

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
