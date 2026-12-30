//! 用一份冻结的原单位窗口评价候选，求解器只接收联合 F/G/H，不持有模型。

use super::number;
use its_core::{Error, MemoryPermit, RunContext};
use its_models::ridge::{RidgeModel, Structure, Values as MatrixValues};
use its_opt::{
    Candidate, Config, Constraint, Direction, Domain, Gene, Nsga2, Objective, Problem, ProblemSpec,
    Reply, Report, Solver, Stop, Values, Variable,
};
use serde::{Deserialize, Serialize};

mod receipt;
mod response;
pub(super) use response::Calibration;

/// `window` 按训练列序给出，`step` 从零开始。只能改动末行显式声明为 `candidate:<feature>` 的动作列。
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Search {
    pub feature: String,
    #[serde(deserialize_with = "number::config::<_, Vec<Vec<f64>>>")]
    pub window: Vec<Vec<f64>>,
    pub target: String,
    pub step: usize,
    #[serde(deserialize_with = "number::config::<_, f64>")]
    pub lower: f64,
    #[serde(deserialize_with = "number::config::<_, f64>")]
    pub upper: f64,
    #[serde(deserialize_with = "number::config::<_, f64>")]
    pub limit: f64,
    #[serde(deserialize_with = "number::config::<_, f64>")]
    pub aim: f64,
    #[serde(deserialize_with = "number::config::<_, f64>")]
    pub tolerance: f64,
    pub population: usize,
    pub budget: usize,
    pub seed: u64,
}

/// 直接持有求解器已计费的报告，序列化时按事件引用种群和档案。
#[derive(Debug)]
pub struct SearchResult {
    report: Report,
    spec: ProblemSpec,
    _spec_memory: MemoryPermit,
    prediction_calls: usize,
    prediction_rows: usize,
}

fn invalid(field: &str, reason: &str) -> Error {
    Error::new("invalid_search", field, "project", reason)
}

struct RidgeProblem<'a> {
    search: &'a Search,
    model: &'a RidgeModel,
    spec: ProblemSpec,
    input_index: usize,
    output_index: usize,
    current: f64,
    batch: Option<Batch>,
    prediction_calls: usize,
    prediction_rows: usize,
}

// 固定代大小、无缓存和微批。窗口跨代复用，回复向量被求解器接管后仍持有相应临时额度。
struct Batch {
    windows: Vec<f64>,
    _permit: MemoryPermit,
}

impl Batch {
    fn new(search: &Search, width: usize, ctx: &RunContext) -> Result<Self, Error> {
        let bytes = MatrixValues::bytes(search.population, width)?;
        let total = search
            .population
            .checked_mul(size_of::<Reply>())
            .and_then(|n| bytes.checked_add(n))
            .ok_or_else(|| {
                Error::new(
                    "resource_exhausted",
                    "search.population",
                    "project",
                    "候选工作区字节数溢出",
                )
            })?;
        let permit = ctx.reserve(total)?;
        let mut windows = Vec::with_capacity(bytes / size_of::<f64>());
        for row in &search.window {
            ctx.check()?;
            windows.extend_from_slice(row);
        }
        for _ in 1..search.population {
            ctx.check()?;
            windows.extend_from_within(..width);
        }
        Ok(Self {
            windows,
            _permit: permit,
        })
    }
}

impl Search {
    fn indices(&self, columns: &[String], structure: &Structure) -> Result<(usize, usize), Error> {
        // 角色来自拟合与重载都核对过的列序，不能在求解时把历史列临时指定成动作。
        let feature = columns
            .iter()
            .position(|c| c.strip_prefix("candidate:") == Some(self.feature.as_str()))
            .ok_or_else(|| invalid("search.feature", "模型没有声明该候选动作列"))?;
        let target = structure
            .target_columns
            .iter()
            .position(|c| c == &self.target)
            .ok_or_else(|| invalid("search.target", "目标列不在模型输出中"))?;
        if self.step >= structure.pred_len {
            return Err(invalid("search.step", "目标步超出预测窗口"));
        }
        if self.window.len() != structure.seq_len {
            return Err(invalid("search.window", "历史步数与模型不符"));
        }
        if self.window.iter().any(|row| row.len() != columns.len()) {
            return Err(invalid("search.window", "输入列数与模型不符"));
        }
        Ok((feature, target))
    }

    fn check(&self, ctx: &RunContext) -> Result<(), Error> {
        if self.feature.trim().is_empty() {
            return Err(invalid("search.feature", "动作名不能为空"));
        }
        for (i, row) in self.window.iter().enumerate() {
            for (block, values) in row.chunks(4096).enumerate() {
                ctx.check()?;
                if let Some(j) = values.iter().position(|v| !v.is_finite()) {
                    return Err(invalid(
                        &format!("search.window[{i}][{}]", block * 4096 + j),
                        "历史窗口必须全部有限",
                    ));
                }
            }
        }
        if self.population < 2 {
            return Err(invalid("search.population", "初代至少需要两个不同候选"));
        }
        if !self.lower.is_finite() {
            return Err(invalid("search.lower", "候选下界必须有限"));
        }
        if !self.upper.is_finite() {
            return Err(invalid("search.upper", "候选上界必须有限"));
        }
        if self.lower >= self.upper || !(self.upper - self.lower).is_finite() {
            return Err(invalid("search.lower", "候选上下界须递增且跨度有限"));
        }
        if !self.limit.is_finite() {
            return Err(invalid("search.limit", "上限必须有限"));
        }
        if !self.aim.is_finite() {
            return Err(invalid("search.aim", "等式目标必须有限"));
        }
        if !self.tolerance.is_finite() || self.tolerance < 0. {
            return Err(invalid("search.tolerance", "等式容差须为非负有限数"));
        }

        super::solver::check_schedule(
            self.population,
            self.budget,
            ["search.population", "search.budget"],
        )
    }

    pub fn run(&self, model: &RidgeModel, ctx: &RunContext) -> Result<SearchResult, Error> {
        ctx.check()?;
        self.check(ctx)?;
        let plan = model.plan();
        let structure = plan.structure();
        let channels = plan.columns().len();
        let (feature, target) = self.indices(plan.columns(), structure)?;
        let _model_memory = model.borrow_model(ctx)?;
        // 规格列和单位均为固定短字符串，用户列名只借用作索引；求解器另计冻结副本。
        let spec_memory = ctx.reserve(
            size_of::<Variable>() + 2 * size_of::<Objective>() + 2 * size_of::<Constraint>() + 128,
        )?;
        let domain = Domain::Real {
            min: self.lower,
            max: self.upper,
        };
        let mut spec = ProblemSpec::new(
            "ridge_response",
            "1",
            vec![Variable::new("x", "raw", domain)],
            vec![
                Objective::new("y", "raw", Direction::Min),
                Objective::new("movement_squared", "raw^2", Direction::Min),
            ],
        );
        spec.g = vec![Constraint::new("limit", "raw", 0., 1.)];
        spec.h = vec![Constraint::new("aim", "raw", self.tolerance, 1.)];
        spec.deterministic = true;
        let mut problem = RidgeProblem {
            search: self,
            model,
            spec,
            input_index: (structure.seq_len - 1) * channels + feature,
            output_index: self.step * structure.target_columns.len() + target,
            current: self.window[structure.seq_len - 1][feature],
            batch: None,
            prediction_calls: 0,
            prediction_rows: 0,
        };
        let mut config = Config::new(self.budget, self.seed);
        config.exact = true;
        let report = Nsga2::new(self.population).solve(&mut problem, config, ctx.clone())?;
        ctx.check()?;
        if report.stop != Some(Stop::Budget) || report.stats.committed != self.budget {
            return Err(Error::new(
                "budget",
                "search.budget",
                "project",
                "未完成精确评价预算",
            ));
        }
        Ok(SearchResult {
            report,
            spec: problem.spec,
            _spec_memory: spec_memory,
            prediction_calls: problem.prediction_calls,
            prediction_rows: problem.prediction_rows,
        })
    }
}

fn x(candidate: &Candidate) -> f64 {
    let [Gene::Real(value)] = candidate.x() else {
        unreachable!("求解器已按单实数域校验候选");
    };
    *value
}

impl Problem for RidgeProblem<'_> {
    fn spec(&self) -> &ProblemSpec {
        &self.spec
    }

    fn evaluate_batch(
        &mut self,
        candidates: &[Candidate],
        _frozen: &ProblemSpec,
        ctx: &RunContext,
    ) -> Result<Vec<Reply>, Error> {
        let columns = self.model.plan().columns();
        let width = self.search.window.len() * columns.len();
        // 通过整数代预算和求解器工作区准入后才展开窗口，各代只改动候选格。
        let batch = match &mut self.batch {
            Some(batch) => batch,
            slot @ None => slot.insert(Batch::new(self.search, width, ctx)?),
        };
        for (sample, candidate) in batch.windows.chunks_exact_mut(width).zip(candidates) {
            sample[self.input_index] = x(candidate);
        }
        let predictions = self.model.predict_flat(columns, &batch.windows, ctx)?;
        let rows = predictions.chunks_exact(self.model.intercept().len());
        self.prediction_calls += 1;
        self.prediction_rows += rows.len();
        // 初代已去重。同一批只改变一个特征，必须在指定步、指定目标的原单位输出上可区分。
        if self.prediction_calls == 1
            && rows
                .clone()
                .all(|row| row[self.output_index] == predictions[self.output_index])
        {
            return Err(Error::new(
                "candidate_insensitive",
                "search.feature",
                "project",
                "不同候选未改变所选目标响应",
            ));
        }
        let mut replies = Vec::with_capacity(candidates.len());
        for (candidate, row) in candidates.iter().zip(rows) {
            ctx.check()?;
            let y = row[self.output_index];
            let delta = x(candidate) - self.current;
            replies.push(candidate.reply(Values::new(
                vec![y, delta * delta],
                vec![y - self.search.limit],
                vec![y - self.search.aim],
            )));
        }
        Ok(replies)
    }
}
