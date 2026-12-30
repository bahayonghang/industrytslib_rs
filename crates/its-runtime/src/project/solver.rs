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
    let bytes = count
        .checked_mul(width)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| {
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

// 已校验的有限闭区间。默认去重比较 Gene 的数值，正负零算同一个点。
fn real_count([lo, hi]: [f64; 2]) -> u128 {
    let rank = |x: f64| {
        let magnitude = x.abs().to_bits() as i64;
        if x < 0. { -magnitude } else { magnitude }
    };
    u128::from(rank(hi).abs_diff(rank(lo))) + 1
}

/// 两种随机初始化项目都按整代发出，固定输入初代则按实际去重结果检查。
pub(super) fn check_schedule(
    ctx: &RunContext,
    population: usize,
    budget: usize,
    fields: [&str; 2],
    bounds: &[[f64; 2]],
    error: fn(&str, &str) -> Error,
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
    })?;
    // 子代既不能彼此重复，也不能与当前父代重复。无需排除更早的历史事件。
    let available = bounds
        .iter()
        .copied()
        .map(real_count)
        .fold(1_u128, u128::saturating_mul);
    let required = population as u128 * if budget > population { 2 } else { 1 };
    if available < required {
        return Err(error(
            fields[0],
            "边界内可表示的不同候选不足以按去重规则组成完整种群",
        ));
    }
    // 每次运行保留全部已发事件，不能只看初代。这里仅检查下界，不建表也不占用后续工作区。
    drop(reserve_rows(ctx, budget, size_of::<its_opt::Event>())?);
    Ok(())
}

// 域容量是必要条件，不保证随机提议一定成功。保留运行期错误码，定位到项目种群参数。
pub(super) fn proposal_error(mut error: Error, population: &str) -> Error {
    if error.code == "insufficient_distinct" {
        error.field = population.into();
    }
    error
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
