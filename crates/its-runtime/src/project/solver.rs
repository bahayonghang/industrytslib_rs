use super::{Operation, Output, decode};
use its_core::{Error, MemoryPermit, RunContext};
use its_opt::{
    Candidate, Config, Constraint, Direction, Domain, Gene, Objective, ProblemSpec, Report, Stop,
    Variable,
};

mod fixed;
mod zdt1;

pub(super) fn run(
    operation: Operation,
    input: &[u8],
    ctx: &RunContext,
    out: &mut Output,
) -> Result<(), Error> {
    // 会话接管前的二维问题、固定初代副本、列名及校验暂存区。行缓冲另按实际规模申请。
    let _spec = ctx.reserve(
        2 * (size_of::<ProblemSpec>()
            + 2 * size_of::<Variable>()
            + 2 * size_of::<Objective>()
            + 8 * size_of::<Constraint>())
            + 1024,
    )?;
    match operation {
        Operation::FixedPopulation => decode::<fixed::Fixed>(input)?.run(ctx, out),
        Operation::Zdt1 => decode::<zdt1::Experiment>(input)?.run(ctx, out),
        _ => Err(invalid("operation", "不支持的求解操作")),
    }
}

fn invalid(field: &str, reason: &str) -> Error {
    Error::new("invalid_config", field, "project.solver", reason)
}

fn reserve_rows(ctx: &RunContext, count: usize, width: usize) -> Result<MemoryPermit, Error> {
    let bytes = count.checked_mul(width).ok_or_else(|| {
        Error::new(
            "resource_exhausted",
            "memory_bytes",
            "project.solver",
            "求解缓冲区字节数溢出",
        )
    })?;
    ctx.reserve(bytes)
}

fn problem(
    id: &str,
    bounds: [[f64; 2]; 2],
    directions: &[String; 2],
) -> Result<ProblemSpec, Error> {
    let variables = ["x0", "x1"]
        .into_iter()
        .zip(bounds)
        .map(|(name, [min, max])| Variable::new(name, "", Domain::Real { min, max }))
        .collect();
    let mut objectives = Vec::with_capacity(2);
    for (name, direction) in ["f0", "f1"].into_iter().zip(directions) {
        let direction = match direction.as_str() {
            "min" => Direction::Min,
            "max" => Direction::Max,
            _ => return Err(invalid("directions", "目标方向须为 min 或 max")),
        };
        objectives.push(Objective::new(name, "", direction));
    }
    Ok(ProblemSpec::new(id, "1", variables, objectives))
}

fn coordinates(candidate: &Candidate) -> [f64; 2] {
    let [Gene::Real(x), Gene::Real(y)] = candidate.x() else {
        unreachable!("问题规格固定为两个实数变量")
    };
    [*x, *y]
}

/// 项目中的两种固定日程都按整代发出，错误须指向各自的配置键。
pub(super) fn check_schedule(
    population: usize,
    budget: usize,
    fields: [&str; 2],
) -> Result<(), Error> {
    its_opt::Schedule {
        initial: population,
        offspring: population,
        population,
    }
    .check_exact(budget)
    .map_err(|mut e| {
        e.field = if population == 0 {
            fields[0]
        } else {
            fields[1]
        }
        .into();
        e
    })
}

fn budget(count: usize, seed: u64) -> Config {
    let mut config = Config::new(count, seed);
    config.exact = true;
    config
}

fn check_budget(report: &Report, count: usize, field: &str) -> Result<(), Error> {
    let stats = &report.stats;
    if report.stop != Some(Stop::Budget)
        || stats.issued != count
        || stats.committed != count
        || stats.actual_rows != count
    {
        return Err(Error::new(
            "budget",
            field,
            "project.solver",
            "发出、提交与实际评价须等于精确预算",
        ));
    }
    Ok(())
}
