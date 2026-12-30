#![cfg(feature = "project")]

use its_core::{Error, RunContext};
use its_opt::{
    Candidate, Config, Constraint, Direction, Domain, Gene, Nsga2, Objective, Problem, ProblemSpec,
    ReplyBatch, Schedule, Solver, Stop, Values, Variable,
};
use its_runtime::project;
use serde_json::{Value, json};
use std::fs;

fn replay(operation: &str, input: &Value, limit: usize) -> Result<Value, Error> {
    run(operation, input, &RunContext::new(limit, None))
}

fn run(operation: &str, input: &Value, ctx: &RunContext) -> Result<Value, Error> {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("project.toml");
    fs::write(
        &file,
        format!(
            "schema_version = 1\nrun_id = 'solver-test'\nid = 'optimization:solver:NSGA2'\noperation = '{operation}'\ninput = 'input.json'\n"
        ),
    )
    .unwrap();
    fs::write(dir.path().join("input.json"), input.to_string()).unwrap();
    let result = project::run(&file, ctx).map(|run| {
        let mut report: Value = serde_json::from_slice(run.as_bytes()).unwrap();
        report["outputs"].take()
    });
    assert_eq!(ctx.used_bytes(), 0);
    result
}

fn spec(upper: f64, first: Direction) -> ProblemSpec {
    ProblemSpec::new(
        "test",
        "1",
        ["x0", "x1"]
            .map(|name| {
                Variable::new(
                    name,
                    "",
                    Domain::Real {
                        min: 0.,
                        max: upper,
                    },
                )
            })
            .into(),
        vec![
            Objective::new("f0", "", first),
            Objective::new("f1", "", Direction::Min),
        ],
    )
}

struct Table(ProblemSpec);
impl Problem for Table {
    fn spec(&self) -> &ProblemSpec {
        &self.0
    }

    fn evaluate_batch(
        &mut self,
        batch: &[Candidate],
        _: &ProblemSpec,
        ctx: &RunContext,
    ) -> Result<ReplyBatch, Error> {
        // 直接入口按坐标查表，不依赖项目的原行映射或回传顺序。
        ReplyBatch::try_collect(
            ctx,
            batch.iter().map(|c| {
                let [Gene::Real(x), Gene::Real(y)] = c.x() else {
                    panic!("需要二维实数候选")
                };
                assert_eq!(x, y);
                let (f, g, h) = match *x {
                    0. => ([1., 0.], 0.25, 0.),
                    1. => ([2., 1.], 0., 0.),
                    2. => ([4., 0.], 0.5, 0.),
                    3. => ([3., 2.], 0., -0.125),
                    _ => panic!("未经登记的坐标"),
                };
                Ok(c.reply(Values::new(f.into(), vec![g], vec![h])))
            }),
        )
    }
}

#[test]
fn fixed_ask_tell_keeps_original_rows_and_matches_direct_search() {
    let x = [0., 0., 1., 2., 3.].map(|v| [v, v]);
    let input = json!({
        "values": (0..64).collect::<Vec<_>>(), "config": {"pop_size": 5, "seed": 29},
        "generations": 1, "survivor_count": 2, "selection_types": ["能耗"],
        "directions": ["max", "min"], "X": x,
        "F": [[1,0],[99,-99],[2,1],[4,0],[3,2]],
        "G": [[0.25],[0],[0],[0.5],[0]], "H": [[0],[0],[0],[0],[-0.125]],
        "tol_g": 0.25, "tol_h": 0.125,
    });
    let output = replay("fixed_population", &input, 8 << 20).unwrap();
    assert_eq!(output["evaluated_rows"], json!([0, 2, 3, 4]));
    assert_eq!(output["sorted_rows"], json!([0, 2, 4, 3]));
    assert_eq!(output["feasible"], json!([true, true, true, false]));
    assert_eq!(output["CV"], json!([0., 0., 0., 0.25]));
    assert_eq!(output["rank"], json!([0, 0, 0, null]));
    assert_eq!(output["crowding"], json!([null, 1., null, null]));
    assert_eq!(
        output["crowding_infinite"],
        json!([true, false, true, false])
    );
    assert_eq!(output["survivor_rows"], json!([4, 0]));
    assert_eq!(
        output["selected"],
        json!({
            "能耗": {"row": 4, "selected_index": 2, "X": [3.,3.], "F": [3.,2.]}
        })
    );

    let mut problem = Table(spec(3., Direction::Max));
    problem.0.g.push(Constraint::new("G", "", 0.25, 1.));
    problem.0.h.push(Constraint::new("H", "", 0.125, 1.));
    let mut solver = Nsga2::new(x.len());
    let rows = solver
        .fix_initial(
            problem.spec(),
            x.map(|row| row.map(Gene::Real).into()).into(),
        )
        .unwrap();
    let mut config = Config::new(4, 29);
    config.exact = true;
    let report = solver
        .solve(&mut problem, config, RunContext::new(8 << 20, None))
        .unwrap();
    assert_eq!(report.stop, Some(Stop::Budget));
    assert_eq!(report.stats.actual_rows, 4);
    assert_eq!(report.stats.discarded, 1);
    let front: Vec<_> = report
        .final_front()
        .map(|p| rows[p.candidate.id.row])
        .collect();
    assert_eq!(output["pareto_rows"], json!(front));
    assert_eq!(
        output["X"],
        json!(front.iter().map(|&i| x[i]).collect::<Vec<_>>())
    );
    assert_eq!(
        output["F"],
        json!(
            report
                .final_front()
                .map(|p| &p.values.f)
                .collect::<Vec<_>>()
        )
    );
}

#[test]
fn infeasible_initial_population_keeps_diagnostics_without_selecting() {
    let mut input = json!({
        "values": (0..64).collect::<Vec<_>>(), "config": {"pop_size": 3, "seed": 29},
        "generations": 1, "survivor_count": 2, "selection_types": ["均衡", "能耗"],
        "directions": ["min", "min"], "X": [[0,0],[1,1],[2,2]],
        "F": [[0,0],[1,1],[2,2]], "G": [[9],[9],[9]], "H": [[0.625],[0],[-0.375]],
        "tol_g": 0.25, "tol_h": 0.125,
    });
    let output = replay("fixed_population", &input, 8 << 20).unwrap();
    assert_eq!(
        output,
        json!({
            "evaluated_rows": [0,1,2], "sorted_rows": [1,2,0],
            "feasible": [false,false,false], "CV": [8.75,9.0,9.25],
            "rank": [null,null,null], "crowding": [null,null,null],
            "crowding_infinite": [false,false,false], "survivor_rows": [1,2],
            "pareto_rows": [], "X": [], "F": [], "selected": {},
        })
    );
    for modes in [json!(["未知"]), json!(["均衡", "均衡"])] {
        input["selection_types"] = modes;
        let error = replay("fixed_population", &input, 8 << 20).unwrap_err();
        assert_eq!(error.code, "invalid_config");
        assert_eq!(error.field, "selection_types");
    }
}

#[test]
fn duplicate_proposals_transfer_their_reservation_to_the_session() {
    let n = 1024;
    let repeated: Vec<_> = (0..n).map(|i| [i % 2; 2]).collect();
    let mut input = json!({
        "values": (0..64).collect::<Vec<_>>(), "config": {"pop_size": n, "seed": 29},
        "generations": 1, "survivor_count": 3, "selection_types": [],
        "directions": ["min", "min"], "X": repeated, "F": repeated,
        "G": vec![[0]; n], "H": vec![[0]; n], "tol_g": 0, "tol_h": 0,
    });
    // 两个不同点，要求三个幸存者会在去重后退出。测得的点表构建峰值足以交接并求解两行。
    let ctx = RunContext::new(16 << 20, None);
    let invalid = run("fixed_population", &input, &ctx).unwrap_err();
    assert_eq!(invalid.field, "survivor_count");
    input["survivor_count"] = json!(2);
    let tight = ctx.peak_bytes() - 1;
    let err = replay("fixed_population", &input, tight).unwrap_err();
    assert_eq!(err.code, "resource_exhausted");
    // 额度能解码但不足以构造提议。已知非法的配置不能被后续工作区错误遮蔽。
    for (name, value, code, field) in [
        ("tol_g", -1, "invalid_constraint", "tol_g"),
        ("tol_h", -1, "invalid_constraint", "tol_h"),
        ("survivor_count", 0, "invalid_config", "survivor_count"),
        ("survivor_count", 1025, "invalid_config", "survivor_count"),
    ] {
        let original = input[name].take();
        input[name] = json!(value);
        let err = replay("fixed_population", &input, tight).unwrap_err();
        assert_eq!((err.code, err.field.as_str()), (code, field));
        input[name] = original;
    }
    let output = replay("fixed_population", &input, ctx.peak_bytes()).unwrap();
    assert_eq!(output["evaluated_rows"], json!([0, 1]));
    assert_eq!(output["pareto_rows"], json!([0]));
}

#[test]
fn fixed_population_cannot_round_a_violated_constraint_onto_its_limit() {
    let mut input = json!({
        "values": (0..64).collect::<Vec<_>>(), "config": {"pop_size": 2, "seed": 1},
        "generations": 1, "survivor_count": 2, "selection_types": [],
        "directions": ["min", "min"], "X": [[0,0],[1,1]], "F": [[0,0],[1,1]],
        "G": [[9007199254740992_u64],[9007199254740994_u64]], "H": [[0],[0]],
        "tol_g": 9007199254740992_u64, "tol_h": 0,
    });
    let output = replay("fixed_population", &input, 8 << 20).unwrap();
    assert_eq!(output["CV"], json!([0., 2.]));
    for (path, field) in [
        ("/X/1/1", "X[1][1]"),
        ("/F/0/1", "F[0][1]"),
        ("/G/0/0", "G[0][0]"),
        ("/H/1/0", "H[1][0]"),
        ("/values/0", "values[0]"),
        ("/tol_g", "tol_g"),
        ("/tol_h", "tol_h"),
    ] {
        let slot = input.pointer_mut(path).unwrap();
        let original = slot.take();
        *slot = json!(9007199254740993_u64);
        let error = replay("fixed_population", &input, 8 << 20).unwrap_err();
        assert_eq!((error.code, error.field.as_str()), ("invalid_data", field));
        *input.pointer_mut(path).unwrap() = original;
    }
}

#[test]
fn exact_schedule_counts_initial_and_offspring_separately() {
    let schedule = Schedule {
        initial: 3,
        offspring: 2,
        population: 5,
    };
    schedule.check_exact(3).unwrap();
    schedule.check_exact(7).unwrap();
    for budget in [2, 6] {
        assert_eq!(schedule.check_exact(budget).unwrap_err().code, "budget");
    }
    for (plan, budget) in [
        (schedule, 0),
        (
            Schedule {
                initial: 0,
                ..schedule
            },
            7,
        ),
        (
            Schedule {
                offspring: 0,
                ..schedule
            },
            3,
        ),
        (
            Schedule {
                population: 0,
                ..schedule
            },
            7,
        ),
    ] {
        let error = plan.check_exact(budget).unwrap_err();
        assert_eq!(error.code, "invalid_size");
        assert_eq!(error.field, "config");
    }
}

fn experiment() -> Value {
    let mut source: Value =
        serde_json::from_str(include_str!("../../../evidence/references/zdt1.json")).unwrap();
    let mut input =
        source["items"]["optimization:solver:NSGA2"]["synthetic_zdt1_2d"]["inputs"].take();
    input["seeds"] = json!([101, 7, 3, 91, 21]);
    input["population"] = json!(8);
    input["evaluations_per_seed"] = json!(24);
    input
}

#[test]
fn direct_zdt1_matches_reversed_ask_tell_for_every_seed_at_equal_cost() {
    let input = experiment();
    let ctx = RunContext::new(8 << 20, None);
    let output = run("zdt1", &input, &ctx).unwrap();
    assert_eq!(replay("zdt1", &input, ctx.peak_bytes()).unwrap(), output);
    assert_eq!(
        replay("zdt1", &input, ctx.peak_bytes() - 1)
            .unwrap_err()
            .code,
        "resource_exhausted"
    );
    let runs = output["runs"].as_array().unwrap();
    assert_eq!(runs.len(), 5);
    for (run, seed) in runs.iter().zip(input["seeds"].as_array().unwrap()) {
        let mut config = Config::new(24, seed.as_u64().unwrap());
        config.exact = true;
        let mut session = Nsga2::new(8)
            .start(
                spec(1., Direction::Min),
                config,
                RunContext::new(8 << 20, None),
            )
            .unwrap();
        while let Some(batch) = session.ask().unwrap() {
            let replies = batch
                .iter()
                .rev()
                .map(|c| {
                    let [Gene::Real(x), Gene::Real(y)] = c.x() else {
                        panic!("应为二维实数")
                    };
                    let g = 1. + 9. * *y;
                    c.reply(Values::objectives(vec![*x, g * (1. - (*x / g).sqrt())]))
                })
                .collect();
            assert!(session.tell(replies).unwrap());
        }
        let report = session.report();
        assert_eq!(report.stop, Some(Stop::Budget));
        assert_eq!(report.stats.actual_rows, 24);
        assert_eq!(report.stats.committed, 24);
        let mut x = Vec::new();
        let mut f = Vec::new();
        for point in report.final_front() {
            let [Gene::Real(a), Gene::Real(b)] = point.candidate.x() else {
                panic!("应为二维实数")
            };
            x.push([a, b]);
            f.push(&point.values.f);
        }
        assert!(!x.is_empty());
        assert_eq!(
            *run,
            json!({
                "seed": seed, "evaluations": 24, "directions": ["min", "min"],
                "X": x, "F": f, "feasible": vec![true; f.len()],
            })
        );
    }
}

#[test]
fn invalid_seed_group_incomplete_generation_and_excessive_batch_release_quota() {
    let mut input = experiment();
    input["seeds"][4] = json!(7);
    assert_eq!(replay("zdt1", &input, 8 << 20).unwrap_err().field, "seeds");
    let mut input = experiment();
    for budget in [25, 1_000_001] {
        input["evaluations_per_seed"] = json!(budget);
        assert_eq!(replay("zdt1", &input, 8 << 20).unwrap_err().code, "budget");
    }
    input["reference_point"][0] = json!(9007199254740993_u64);
    let error = replay("zdt1", &input, 8 << 20).unwrap_err();
    assert_eq!(
        (error.code, error.field.as_str()),
        ("invalid_data", "reference_point[0]")
    );
    let mut input = experiment();
    input["population"] = json!(1_000_000);
    input["evaluations_per_seed"] = json!(1_000_000);
    assert_eq!(
        replay("zdt1", &input, 8 << 20).unwrap_err().code,
        "resource_exhausted"
    );
}
