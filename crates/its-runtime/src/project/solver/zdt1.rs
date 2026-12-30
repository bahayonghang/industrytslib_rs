use super::{Output, budget, check_budget, coordinates, invalid, problem, reserve_rows};
use its_core::{Error, MemoryPermit, RunContext};
use its_opt::{Candidate, Event, Nsga2, Problem, ProblemSpec, Reply, Report, Solver, Values};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Experiment {
    id: String,
    task: String,
    scope: String,
    device: String,
    precision: String,
    bounds: [[f64; 2]; 2],
    objectives: [String; 2],
    seeds: [u64; 5],
    population: usize,
    evaluations_per_seed: usize,
    normalization: String,
    reference_point: [f64; 2],
    metric: String,
    direction: String,
    statistic: String,
    max_absolute_degradation: f64,
    reject_any: [String; 7],
}

impl Experiment {
    fn validate(&self) -> Result<(), Error> {
        if self.id != "optimization:solver:NSGA2"
            || self.task != "solver"
            || self.scope != "synthetic_zdt1_2d"
        {
            return Err(invalid("scope", "须为 NSGA2 二维 ZDT1 求解协议"));
        }
        if self.device != "cpu" || self.precision != "float64" {
            return Err(invalid("device", "ZDT1 仅支持 CPU 双精度"));
        }
        if self.objectives != ["min", "min"] {
            return Err(invalid("objectives", "ZDT1 两个目标均须最小化"));
        }
        if self
            .bounds
            .iter()
            .any(|&[lo, hi]| lo < 0. || lo >= hi || hi > 1.)
        {
            return Err(invalid(
                "bounds",
                "二维 ZDT1 每列须在单位区间内且下界小于上界",
            ));
        }
        if self
            .seeds
            .iter()
            .enumerate()
            .any(|(i, seed)| self.seeds[..i].contains(seed))
        {
            return Err(invalid("seeds", "五个种子不能重复"));
        }
        // 降幅由独立验收端与参考结果配对计算；求解端不读取基线，也不据此提前停机。
        if self.normalization != "none"
            || self.metric != "hypervolume"
            || self.direction != "maximize"
            || self.statistic != "median(candidate - reference)"
            || self.max_absolute_degradation < 0.
            || self.reference_point.iter().any(|&v| v <= 0.)
        {
            return Err(invalid("metric", "超体积的方向、统计量、容差或参考点无效"));
        }
        for rule in [
            "missing_seed",
            "budget_mismatch",
            "empty_front",
            "nonfinite",
            "infeasible",
            "objective_direction_mismatch",
            "outside_reference_point",
        ] {
            if !self.reject_any.iter().any(|name| name == rule) {
                return Err(invalid("reject_any", "拒绝条件缺失或重复"));
            }
        }
        Ok(())
    }

    pub(super) fn run(self, ctx: &RunContext, out: &mut Output) -> Result<(), Error> {
        self.validate()?;
        let mut task = Zdt1(problem("zdt1", self.bounds, &self.objectives)?);
        // SDK 必须保存每个事件。预检单次运行的下界，不按预算分配实际事件表。
        drop(reserve_rows(
            ctx,
            self.evaluations_per_seed,
            size_of::<Event>(),
        )?);
        let _runs = reserve_rows(ctx, self.seeds.len(), size_of::<Run<'_>>())?;
        let mut runs = Vec::with_capacity(self.seeds.len());
        for seed in self.seeds {
            let report = {
                // SDK 在发出时已计入目标数值，评价方只持有额外的批量响应表。
                let _replies = reserve_rows(ctx, self.population, size_of::<Reply>())?;
                Nsga2::new(self.population).solve(
                    &mut task,
                    budget(self.evaluations_per_seed, seed),
                    ctx.clone(),
                )?
            };
            check_budget(&report, self.evaluations_per_seed)?;
            runs.push(self.front(seed, &report, ctx)?);
        }
        ctx.check()?;
        out.write(&Results { runs })
    }

    fn front(&self, seed: u64, report: &Report, ctx: &RunContext) -> Result<Run<'_>, Error> {
        // 不把跨代档案当作末代；只带走前沿三列，整份历史在下一种子启动前释放。
        let count = report.final_front().count();
        if count == 0 {
            return Err(Error::new(
                "no_solution",
                "front",
                "project.solver",
                "末代可行前沿为空",
            ));
        }
        let permit = reserve_rows(ctx, count, 2 * size_of::<[f64; 2]>() + size_of::<bool>())?;
        let mut run = Run {
            seed,
            evaluations: report.stats.issued,
            directions: &self.objectives,
            x: Vec::with_capacity(count),
            f: Vec::with_capacity(count),
            feasible: Vec::with_capacity(count),
            _permit: permit,
        };
        for p in report.final_front() {
            let f = [p.values.f[0], p.values.f[1]];
            if f.iter()
                .zip(self.reference_point)
                .any(|(&v, limit)| v > limit)
            {
                return Err(invalid("reference_point", "末代目标超出超体积参考点"));
            }
            run.x.push(coordinates(&p.candidate));
            run.f.push(f);
            run.feasible.push(p.cv == 0.);
        }
        Ok(run)
    }
}

struct Zdt1(ProblemSpec);

impl Problem for Zdt1 {
    fn spec(&self) -> &ProblemSpec {
        &self.0
    }

    fn evaluate_batch(
        &mut self,
        batch: &[Candidate],
        _: &ProblemSpec,
        ctx: &RunContext,
    ) -> Result<Vec<Reply>, Error> {
        ctx.check()?;
        Ok(batch
            .iter()
            .map(|candidate| {
                let [x, y] = coordinates(candidate);
                let g = 1. + 9. * y;
                candidate.reply(Values::objectives(vec![x, g * (1. - (x / g).sqrt())]))
            })
            .collect())
    }
}

#[derive(Serialize)]
struct Results<'a> {
    runs: Vec<Run<'a>>,
}

#[derive(Serialize)]
struct Run<'a> {
    seed: u64,
    evaluations: usize,
    directions: &'a [String; 2],
    #[serde(rename = "X")]
    x: Vec<[f64; 2]>,
    #[serde(rename = "F")]
    f: Vec<[f64; 2]>,
    feasible: Vec<bool>,
    #[serde(skip)]
    _permit: MemoryPermit,
}
