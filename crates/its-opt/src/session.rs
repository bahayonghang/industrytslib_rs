use crate::{archive::Update, *};
use its_core::MemoryPermit;
use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

static NEXT_RUN: AtomicU64 = AtomicU64::new(1);

struct Pending<S> {
    start: usize,
    remaining: usize,
    solver: S,
    rng: Random,
    since: Instant,
    // 分片暂存区不属于事件产物。整批通过停止检查后才一起发布。
    results: Vec<Option<Arc<Evaluation>>>,
    _workspace: MemoryPermit,
}

pub struct AskTell<S> {
    run: u64,
    spec: ProblemSpec,
    variables: Arc<[Variable]>,
    columns: Arc<Columns>,
    config: Config,
    schedule: Schedule,
    context: RunContext,
    solver: S,
    rng: Random,
    report: Report,
    pending: Option<Pending<S>>,
    unique: HashSet<ContentId>,
    cache: HashMap<ContentId, usize>,
    fifo: VecDeque<usize>,
}

/// 独占式内存断点，不克隆事件身份或解锁仍在使用的内存许可。
/// 原会话整体转移，因此随机流、终止计数、缓存淘汰队列以及下一个事件号保持一致。
pub struct Checkpoint<S> {
    state: AskTell<S>,
    version: String,
}
impl<S: Solver> Checkpoint<S> {
    pub fn resume(self, spec: &ProblemSpec, solver: &S) -> Result<AskTell<S>> {
        if self.state.spec != *spec || solver.checkpoint_version().as_ref() != Some(&self.version) {
            return Err(error(
                "version_mismatch",
                "checkpoint",
                "问题、上下文或算子版本不匹配",
            ));
        }
        self.state.context.check()?;
        Ok(self.state)
    }
}

impl<S: Solver> AskTell<S> {
    pub(crate) fn new(
        solver: S,
        spec: ProblemSpec,
        config: Config,
        context: RunContext,
    ) -> Result<Self> {
        spec.validate()?;
        let schedule = solver.setup(&spec)?;
        if [
            schedule.initial,
            schedule.offspring,
            schedule.population,
            config.micro_batch,
            config.budget,
        ]
        .contains(&0)
            || config.archive_capacity == Some(0)
        {
            return Err(error(
                "invalid_size",
                "config",
                "批次、预算、种群和档案容量必须为正",
            ));
        }
        if config.exact
            && (config.budget < schedule.initial
                || !(config.budget - schedule.initial).is_multiple_of(schedule.offspring))
        {
            return Err(error(
                "budget",
                "budget",
                "精确预算必须覆盖初代和整数批后代",
            ));
        }
        if config.cache_capacity > 0
            && (!spec.deterministic
                || spec.depends_on_proposal
                || spec.context.as_ref().is_none_or(|s| s.trim().is_empty()))
        {
            return Err(error(
                "unsafe_cache",
                "context",
                "只有冻结版本且仅取决于实际输入的确定评价才能缓存",
            ));
        }
        Ok(Self {
            run: NEXT_RUN.fetch_add(1, Ordering::Relaxed),
            columns: Arc::new(Columns::from(&spec)),
            variables: spec.variables.clone().into(),
            rng: Random::new(config.seed),
            report: Report::new(config.budget),
            config,
            context,
            schedule,
            spec,
            solver,
            pending: None,
            unique: HashSet::new(),
            cache: HashMap::new(),
            fifo: VecDeque::new(),
        })
    }
    pub fn checkpoint(self) -> Result<Checkpoint<S>> {
        if self.pending.is_some() || self.report.snapshots.is_empty() || self.report.stop.is_some()
        {
            return Err(error(
                "checkpoint_boundary",
                "batch",
                "只能在整批提交后、任务停止前保存断点",
            ));
        }
        let version = self
            .solver
            .checkpoint_version()
            .filter(|v| !v.trim().is_empty())
            .ok_or_else(|| error("unsupported", "checkpoint", "求解器未声明可恢复版本"))?;
        Ok(Checkpoint {
            state: self,
            version,
        })
    }
    pub fn report(&self) -> &Report {
        &self.report
    }
    pub fn into_report(self) -> Report {
        self.report
    }
    pub fn spec(&self) -> &ProblemSpec {
        &self.spec
    }
    pub fn context(&self) -> &RunContext {
        &self.context
    }
    fn close(&mut self, reason: Stop) {
        if let Some(p) = self.pending.take() {
            self.report.stats.evaluation_time += p.since.elapsed();
        }
        self.report.stop = Some(reason);
    }
    fn check(&mut self) -> Result<()> {
        self.context.check().inspect_err(|e| {
            self.close(if e.code == "cancelled" {
                Stop::Cancelled
            } else {
                Stop::Timeout
            });
        })
    }
    pub fn missing(&self) -> Vec<EventId> {
        let Some(pending) = &self.pending else {
            return Vec::new();
        };
        self.report.events[pending.start..]
            .iter()
            .filter(|e| e.work == Work::Evaluate && pending.results[e.candidate.id.row].is_none())
            .map(|e| e.candidate.id)
            .collect()
    }
    pub fn end_batch(&self) -> Result<()> {
        let missing = self.missing();
        if missing.is_empty() {
            Ok(())
        } else {
            Err(error(
                "missing",
                "events",
                format!("缺失评价事件：{missing:?}"),
            ))
        }
    }

    /// 一批在途。只交给评价方未被合并、未命中历史缓存的输入；全命中时内部完整提交。
    pub fn ask(&mut self) -> Result<Option<Vec<Candidate>>> {
        loop {
            if self.report.stop.is_some() {
                return Ok(None);
            }
            self.check()?;
            if self.pending.is_some() {
                return Err(error("in_flight", "batch", "上一批尚未收齐"));
            }
            let batch = self.report.snapshots.len();
            let (stage, count) = if batch == 0 {
                (Stage::Initial, self.schedule.initial)
            } else {
                (Stage::Offspring, self.schedule.offspring)
            };
            let remaining = self.report.remaining();
            if remaining < count {
                self.report.stop = Some(if remaining == 0 {
                    Stop::Budget
                } else {
                    Stop::Remainder
                });
                return Ok(None);
            }
            if self.config.terminate.is_some_and(|done| done(&self.report)) {
                self.check()?;
                self.report.stop = Some(Stop::Termination);
                return Ok(None);
            }
            let mut solver = self.solver.clone();
            let mut rng = self.rng;
            // 在提议前为批量数值与事件表预留空间，缓存只存事件索引，不复制目标矩阵。
            let width = self.spec.objectives.len() + self.spec.g.len() + self.spec.h.len();
            let bytes = size_of::<Event>()
                + size_of::<Evaluation>()
                + size_of::<Values>()
                + 2 * size_of::<Gene>() * self.variables.len()
                + width * size_of::<f64>()
                + size_of::<EventId>()
                + size_of::<ContentId>() * 2;
            let permit = Arc::new(
                self.context.reserve(
                    count
                        .checked_mul(bytes)
                        .ok_or_else(|| error("resource_exhausted", "batch", "批次字节数溢出"))?,
                )?,
            );
            let workspace = self.context.reserve(
                (count + self.report.population.len() + self.report.archive.len()).saturating_mul(
                    3 * size_of::<Individual>() + size_of::<Ranked>() + size_of::<Candidate>(),
                ),
            )?;
            let proposals = solver.propose(
                Search {
                    spec: &self.spec,
                    report: &self.report,
                    count,
                    context: &self.context,
                },
                &mut rng,
            );
            self.check()?;
            let proposals = proposals?;
            if proposals.rows.len() != count {
                return Err(error("shape", "batch", "提议行数不符合求解日程"));
            }
            for p in &proposals.rows {
                self.spec.validate_point(&p.x)?;
            }
            self.check()?;
            let start = self.report.events.len();
            let mut requested = Vec::new();
            let mut first = HashMap::new();
            let mut results = Vec::with_capacity(count);
            for (row, p) in proposals.rows.into_iter().enumerate() {
                let id = EventId {
                    run: self.run,
                    batch,
                    row,
                    stage,
                };
                let candidate = Candidate::new(
                    id,
                    p,
                    self.variables.clone(),
                    self.columns.clone(),
                    permit.clone(),
                );
                self.unique.insert(candidate.content.clone());
                let (work, evaluation) = if let Some(&i) = self.cache.get(&candidate.content) {
                    self.report.stats.cache_hits += 1;
                    self.report.stats.completed += 1;
                    let event = &self.report.events[i];
                    (Work::Cached(event.candidate.id), event.evaluation.clone())
                } else if let Some(&source) = first.get(&candidate.content) {
                    self.report.stats.merged += 1;
                    (Work::Merged(source), None)
                } else {
                    if self.config.cache_capacity > 0 {
                        first.insert(candidate.content.clone(), id);
                    }
                    requested.push(candidate.clone());
                    (Work::Evaluate, None)
                };
                results.push(evaluation);
                self.report.events.push(Event {
                    candidate,
                    work,
                    evaluation: None,
                    committed: false,
                });
            }
            self.report.stats.discarded += proposals.discarded;
            self.report.stats.issued += count;
            self.report.stats.unique = self.unique.len();
            self.pending = Some(Pending {
                start,
                remaining: requested.len(),
                solver,
                rng,
                since: Instant::now(),
                results,
                _workspace: workspace,
            });
            self.check()?;
            if !requested.is_empty() {
                return Ok(Some(requested));
            }
            self.commit()?;
        }
    }

    fn validate_ids(
        &self,
        ids: impl ExactSizeIterator<Item = EventId>,
        expected: Option<&[Candidate]>,
    ) -> Result<()> {
        let Some(p) = &self.pending else {
            return Err(error("closed", "batch", "没有可提交的批次"));
        };
        if ids.len() == 0 || expected.is_some_and(|b| b.len() != ids.len()) {
            return Err(error("shape", "batch", "评价分片行数不符"));
        }
        let mut seen = HashSet::with_capacity(ids.len());
        for id in ids {
            let event = self.report.events[p.start..]
                .get(id.row)
                .filter(|e| e.candidate.id == id && e.work == Work::Evaluate);
            if event.is_none() {
                return Err(error("unknown", "event", "评价事件不属于当前请求"));
            }
            if p.results[id.row].is_some() || !seen.insert(id) {
                return Err(error("duplicate", "event", "重复回传评价事件"));
            }
            if expected.is_some_and(|b| b.binary_search_by_key(&id.row, |c| c.id.row).is_err()) {
                return Err(error("unknown", "event", "评价事件不属于当前微批"));
            }
        }
        Ok(())
    }
    fn validate(&self, replies: &[Reply], expected: Option<&[Candidate]>) -> Result<()> {
        self.validate_ids(replies.iter().map(|r| r.id), expected)?;
        for reply in replies {
            if reply.columns != self.columns {
                return Err(error("columns", "F/G/H", "评价列名或顺序不符"));
            }
            match &reply.outcome {
                Outcome::Valid(v) => {
                    self.spec.violation(v)?;
                }
                Outcome::Invalid(reason) if reason.trim().is_empty() => {
                    return Err(error("invalid_reason", "status", "无效行须保留原因"));
                }
                Outcome::Invalid(_) => {}
            }
        }
        Ok(())
    }
    /// 先验证整个分片，再写入结果。返回 true 才表示新一代已经可见。
    pub fn tell(&mut self, replies: Vec<Reply>) -> Result<bool> {
        self.accept(replies, None)
    }
    fn accept(&mut self, replies: Vec<Reply>, expected: Option<&[Candidate]>) -> Result<bool> {
        if self.pending.is_none() {
            return Err(error("closed", "batch", "没有可提交的批次"));
        }
        let validation = self.validate(&replies, expected);
        if validation.is_ok() {
            self.report.stats.calls += 1;
            self.report.stats.actual_rows += replies.len();
        }
        self.check()?;
        validation?;
        let p = self.pending.as_mut().unwrap();
        p.remaining -= replies.len();
        self.report.stats.completed += replies.len();
        for r in replies {
            p.results[r.id.row] = Some(Arc::new(Evaluation {
                outcome: r.outcome,
                evidence: r.evidence,
            }));
        }
        let done = p.remaining == 0;
        if done {
            self.commit()?;
        }
        Ok(done)
    }
    fn commit(&mut self) -> Result<()> {
        let mut p = self.pending.take().unwrap();
        self.report.stats.evaluation_time += p.since.elapsed();
        let events = &self.report.events[p.start..];
        for (i, event) in events.iter().enumerate() {
            if let Work::Merged(id) = event.work {
                p.results[i] = p.results[id.row].clone();
                self.report.stats.completed += 1;
            }
        }
        let batch = events
            .iter()
            .zip(&p.results)
            .map(|(e, r)| (e, r.as_deref().unwrap()));
        let update = Update::prepare(
            &self.spec,
            &self.config,
            &self.report,
            batch,
            self.schedule.population,
            &mut p.solver,
            &mut p.rng,
        );
        self.check()?;
        let update = update.inspect_err(|_| self.report.stop = Some(Stop::Failed))?;
        for i in p.start..self.report.events.len() {
            if self.config.cache_capacity > 0 && self.report.events[i].work == Work::Evaluate {
                if self.fifo.len() == self.config.cache_capacity {
                    let old = self.fifo.pop_front().unwrap();
                    self.cache
                        .remove(&self.report.events[old].candidate.content);
                }
                self.cache
                    .insert(self.report.events[i].candidate.content.clone(), i);
                self.fifo.push_back(i);
            }
            self.report.events[i].evaluation = p.results[i - p.start].take();
            self.report.events[i].committed = true;
        }
        self.solver = p.solver;
        self.rng = p.rng;
        self.report.stats.committed = self.report.stats.issued;
        update.publish(&mut self.report);
        if self.report.population.is_empty() {
            self.report.stop = Some(Stop::NoValidRows);
        }
        Ok(())
    }

    /// 外部评价出错时校验实际启动的事件，作废整个在途批次，向调用方返回原始错误。
    pub fn fail(&mut self, ids: &[EventId], cause: Error) -> Result<()> {
        self.validate_ids(ids.iter().copied(), None)?;
        self.record_failure(ids.len(), &cause);
        Err(cause)
    }

    fn record_failure(&mut self, count: usize, cause: &Error) {
        self.report.stats.calls += 1;
        self.report.stats.actual_rows += count;
        self.report.stats.failed += count;
        self.close(match cause.code {
            "cancelled" => Stop::Cancelled,
            "deadline_exceeded" => Stop::Timeout,
            _ => Stop::Failed,
        });
    }

    pub fn drive(&mut self, problem: &mut impl Problem) -> Result<()> {
        if problem.spec() != &self.spec {
            return Err(error(
                "context_changed",
                "problem",
                "评价上下文与冻结规格不符",
            ));
        }
        while let Some(batch) = self.ask()? {
            for chunk in batch.chunks(self.config.micro_batch) {
                self.check()?;
                let replies = problem.evaluate_batch(chunk, &self.spec, &self.context);
                let result = replies.and_then(|rows| {
                    if problem.spec() != &self.spec {
                        return Err(error(
                            "context_changed",
                            "problem",
                            "评价期间上下文发生变化",
                        ));
                    }
                    self.accept(rows, Some(chunk))
                });
                if let Err(e) = result {
                    if self.report.stop.is_none() {
                        self.record_failure(chunk.len(), &e);
                    }
                    return Err(e);
                }
            }
        }
        Ok(())
    }
}
