//! 从标准输入读取一个冻结问题，只向标准输出写本次原生计算结果。
use its_opt::*;
use serde::Deserialize;
use serde_json::{Value, json};
use std::io;

type Checked<T> = Result<T, Box<dyn std::error::Error>>;
const ID: &str = "optimization:solver:NSGA2";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    id: String,
    branch: String,
    inputs: Value,
}
#[derive(Deserialize)]
struct Initial {
    pop_size: usize,
    seed: u64,
}
#[derive(Deserialize)]
struct Fixed {
    config: Initial,
    generations: usize,
    survivor_count: usize,
    selection_types: Vec<String>,
    directions: [String; 2],
    #[serde(rename = "X")]
    x: Vec<[f64; 2]>,
    #[serde(rename = "F")]
    f: Vec<[f64; 2]>,
    #[serde(rename = "G")]
    g: Vec<[f64; 1]>,
    #[serde(rename = "H")]
    h: Vec<[f64; 1]>,
    tol_g: f64,
    tol_h: f64,
}

fn problem(id: &str, bounds: [[f64; 2]; 2], directions: &[String; 2]) -> Checked<ProblemSpec> {
    let variables = bounds
        .into_iter()
        .enumerate()
        .map(|(i, [min, max])| Variable::new(&format!("x{i}"), "", Domain::Real { min, max }))
        .collect();
    let mut objectives = Vec::new();
    for (i, d) in directions.iter().enumerate() {
        let direction = match d.as_str() {
            "min" => Direction::Min,
            "max" => Direction::Max,
            _ => return Err("未知目标方向".into()),
        };
        objectives.push(Objective::new(&format!("f{i}"), "", direction));
    }
    Ok(ProblemSpec::new(id, "1", variables, objectives))
}

fn fixed(input: Fixed) -> Checked<Value> {
    let n = input.config.pop_size;
    if n == 0
        || [input.x.len(), input.f.len(), input.g.len(), input.h.len()]
            .iter()
            .any(|&len| len != n)
        || input.generations != 1
        || input.config.seed != 1
    {
        return Err("固定初代要求种子 1、一代及逐行对应的 X/F/G/H".into());
    }
    let bounds = std::array::from_fn(|i| {
        input
            .x
            .iter()
            .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], x| {
                [lo.min(x[i]), hi.max(x[i])]
            })
    });
    let mut spec = problem("fixed_population", bounds, &input.directions)?;
    spec.g.push(Constraint::new("G", "", input.tol_g, 1.));
    spec.h.push(Constraint::new("H", "", input.tol_h, 1.));
    let mut solver = Nsga2::new(n);
    let points = input.x.iter().map(|x| x.map(Gene::Real).into()).collect();
    let sources = solver.fix_initial(&spec, points)?;
    if input.survivor_count == 0 || input.survivor_count > sources.len() {
        return Err("生存数量不符合初代规模".into());
    }
    let mut config = Config::new(sources.len(), input.config.seed);
    config.exact = true;
    let mut session = solver
        .clone()
        .start(spec, config, RunContext::new(256 << 20, None))?;
    let batch = session.ask()?.ok_or("未发出固定初代")?;
    let source = |c: &Candidate| sources[c.id.row];
    let mut replies = Vec::with_capacity(batch.len());
    for candidate in &batch {
        let row = source(candidate);
        if coordinates(candidate) != input.x[row] {
            return Err("冻结评价与实际候选不匹配".into());
        }
        replies.push(candidate.reply(Values::new(
            input.f[row].into(),
            input.g[row].into(),
            input.h[row].into(),
        )));
    }
    if !session.tell(replies)? || session.ask()?.is_some() {
        return Err("固定初代未完整提交或发出了后代".into());
    }
    let report = session.report();
    let spec = session.spec();
    if report.stop != Some(Stop::Budget)
        || report.stats.committed != sources.len()
        || report.stats.actual_rows != sources.len()
        || report.stats.discarded != n - sources.len()
    {
        return Err("固定初代评价计数不符".into());
    }
    let evaluated = report
        .events
        .iter()
        .map(|e| source(&e.candidate))
        .collect::<Vec<_>>();
    let pop = &report.population;
    let sorted = pop.iter().map(|p| source(&p.candidate)).collect::<Vec<_>>();
    // 一代、无档案容量限制且输入已去重，末代前沿应与档案逐事件对应。
    if !report
        .final_front()
        .map(|p| p.candidate.id)
        .eq(report.archive.iter().map(|p| p.candidate.id))
    {
        return Err("固定初代的末代前沿与档案不一致".into());
    }
    let front = &report.archive;
    let qualified = front.iter().map(|p| p.values.as_ref()).collect::<Vec<_>>();
    let mut selected = serde_json::Map::new();
    for name in input.selection_types {
        let mode = match name.as_str() {
            "均衡" => Selection::Balanced,
            "能耗" => Selection::Energy,
            _ => return Err("未知选解类型".into()),
        };
        let index = spec.select(&qualified, mode)?;
        let choice = &front[index];
        selected.insert(
            name,
            json!({"selected_index":index,"row":source(&choice.candidate),
                "X":coordinates(&choice.candidate),"F":choice.values.f}),
        );
    }
    // 在完整幸存种群上另做一次截断，不改写会话中的初代和前沿。
    let order = pop
        .iter()
        .enumerate()
        .map(|(row, p)| Ranked {
            row,
            cv: p.cv,
            rank: p.rank,
            crowding: p.crowding,
        })
        .collect::<Vec<_>>();
    let kept = solver.survive(
        spec,
        pop,
        &order,
        input.survivor_count,
        &mut Random::new(input.config.seed),
    )?;
    Ok(json!({
        "evaluated_rows":evaluated,"sorted_rows":sorted,
        "feasible":pop.iter().map(|p|p.cv==0.).collect::<Vec<_>>(),
        "CV":pop.iter().map(|p|p.cv).collect::<Vec<_>>(),
        "rank":pop.iter().map(|p|p.rank).collect::<Vec<_>>(),
        "crowding":pop.iter().map(|p|p.crowding.filter(|v|v.is_finite())).collect::<Vec<_>>(),
        "crowding_infinite":pop.iter().map(|p|p.crowding==Some(f64::INFINITY)).collect::<Vec<_>>(),
        "pareto_rows":front.iter().map(|p|source(&p.candidate)).collect::<Vec<_>>(),
        "X":front.iter().map(|p|coordinates(&p.candidate)).collect::<Vec<_>>(),
        "F":front.iter().map(|p|&p.values.f).collect::<Vec<_>>(),
        "selected":selected,
        "survivor_rows":kept.iter().map(|&i|sorted[i]).collect::<Vec<_>>()
    }))
}

#[derive(Deserialize)]
struct Experiment {
    id: String,
    scope: String,
    objectives: [String; 2],
    bounds: [[f64; 2]; 2],
    population: usize,
    evaluations_per_seed: usize,
    seeds: Vec<u64>,
    precision: String,
    device: String,
}
struct Zdt1(ProblemSpec);
fn coordinates(c: &Candidate) -> [f64; 2] {
    let [Gene::Real(x), Gene::Real(y)] = c.x() else {
        unreachable!()
    };
    [*x, *y]
}
impl Problem for Zdt1 {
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
        Ok(batch
            .iter()
            .map(|c| {
                let [x, y] = coordinates(c);
                let g = 1. + 9. * y;
                c.reply(Values::objectives(vec![x, g * (1. - (x / g).sqrt())]))
            })
            .collect())
    }
}
fn randomized(input: Experiment) -> Checked<Value> {
    if input.id != ID
        || input.scope != "synthetic_zdt1_2d"
        || input.objectives != ["min", "min"]
        || input.precision != "float64"
        || input.device != "cpu"
        || input.seeds.is_empty()
    {
        return Err("协议不符合二维 ZDT1 对照".into());
    }
    let mut task = Zdt1(problem("zdt1", input.bounds, &input.objectives)?);
    let mut runs = Vec::new();
    for seed in input.seeds {
        let mut config = Config::new(input.evaluations_per_seed, seed);
        config.exact = true;
        let report = Nsga2::new(input.population).solve(
            &mut task,
            config,
            RunContext::new(256 << 20, None),
        )?;
        if report.stop != Some(Stop::Budget)
            || report.stats.committed != input.evaluations_per_seed
            || report.final_front().next().is_none()
        {
            return Err("未完成规定评价或末代前沿为空".into());
        }
        runs.push(
            json!({"seed":seed,"evaluations":report.stats.issued,"directions":input.objectives,
            "X":report.final_front().map(|p|coordinates(&p.candidate)).collect::<Vec<_>>(),
            "F":report.final_front().map(|p|&p.values.f).collect::<Vec<_>>(),
            "feasible":report.final_front().map(|p|p.cv==0.).collect::<Vec<_>>() }),
        );
    }
    Ok(json!({"runs":runs}))
}
fn main() -> Checked<()> {
    let request: Request = serde_json::from_reader(io::stdin().lock())?;
    if request.id != ID {
        return Err("规范 ID 不匹配".into());
    }
    let outputs = match request.branch.as_str() {
        "fixed_population" => fixed(serde_json::from_value(request.inputs)?)?,
        "synthetic_zdt1_2d" => randomized(serde_json::from_value(request.inputs)?)?,
        _ => return Err("未知对照分支".into()),
    };
    serde_json::to_writer(io::stdout().lock(), &outputs)?;
    Ok(())
}

#[test]
fn fixed_matches_public_reference_and_tracks_moved_duplicate() -> Checked<()> {
    const REFERENCE: &str = include_str!("../../../evidence/references/synthetic.json");
    let reference: Value = serde_json::from_str(REFERENCE)?;
    let case = &reference["items"][ID]["fixed_population"];
    let input: Fixed = serde_json::from_value(case["inputs"].clone())?;
    assert_eq!(fixed(input)?, case["outputs"]);

    // 把重复行移到首行，只应评价其首次出现的位置，不能按去重后的连续下标取 F/G/H。
    let mut moved: Fixed = serde_json::from_value(case["inputs"].clone())?;
    moved.x.swap(0, 4);
    moved.f.swap(0, 4);
    moved.g.swap(0, 4);
    moved.h.swap(0, 4);
    moved.f[2] = [-1., -1.];
    let output = fixed(moved)?;
    assert_eq!(output["evaluated_rows"], json!([0, 1, 3, 4, 5, 6, 7, 8]));
    assert_eq!(output["sorted_rows"], json!([0, 1, 5, 6, 7, 3, 8, 4]));
    assert_eq!(output["pareto_rows"], json!([0, 1, 5, 6, 7]));
    assert_eq!(output["F"][0], case["inputs"]["F"][4]);
    assert_eq!(output["selected"], case["outputs"]["selected"]);
    Ok(())
}
