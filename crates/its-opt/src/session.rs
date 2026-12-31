use crate::{archive::Update, protocol::FrozenSpec, *};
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
    population: usize,
    solver: S,
    rng: Random,
    since: Instant,
    // 分片暂存区不属于事件产物。整批通过停止检查后才一起发布。
    results: Vec<Option<Arc<Evaluation>>>,
    marks: ShardMarks,
    workspace: MemoryPermit,
}

// 中断后只保留核账所需的行标记，不保留暂存评价、求解器或工作区。
struct LateBatch {
    start: usize,
    received: Vec<bool>,
    marks: ShardMarks,
    remaining: usize,
    last: Instant,
}

// 只能用已发出批次的行数分配标记。每个分片换一代，非法分片也不会污染下一次校验。
struct ShardMarks {
    rows: Vec<u32>,
    epoch: u32,
    _permit: MemoryPermit,
}

impl ShardMarks {
    fn new(count: usize, context: &RunContext) -> Result<Self> {
        let permit = context.reserve(count.saturating_mul(size_of::<u32>() + size_of::<bool>()))?;
        Ok(Self {
            rows: vec![0; count],
            epoch: 0,
            _permit: permit,
        })
    }
    fn begin(&mut self) {
        if self.epoch == u32::MAX {
            self.rows.fill(0);
            self.epoch = 0;
        }
        self.epoch += 1;
    }
    fn insert(&mut self, row: usize) -> bool {
        std::mem::replace(&mut self.rows[row], self.epoch) != self.epoch
    }
}

pub struct AskTell<S> {
    run: u64,
    frozen: Arc<FrozenSpec>,
    columns: Arc<Columns>,
    pub(crate) config: Config,
    iteration: Iteration<S>,
    context: RunContext,
    _solver_inputs: MemoryPermit,
    solver: S,
    rng: Random,
    report: Report,
    // 只有发生截断才另存完整前沿；代表集不能作为下一批的支配基准。
    full_archive: Option<SharedRows<Individual>>,
    pending: Option<Pending<S>>,
    late: Option<LateBatch>,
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
        if self.state.spec() != spec || solver.checkpoint_version().as_ref() != Some(&self.version)
        {
            return Err(error(
                "version_mismatch",
                "checkpoint",
                "问题、上下文或算子版本不匹配",
            ));
        }
        self.state.context.check()?;
        // 动态策略的代码版本由扩展指纹标识；固定批量另外核对，避免沿用不同的预算分解。
        match (&self.state.iteration, solver.iteration(spec)?) {
            (Iteration::Fixed(saved), Iteration::Fixed(current)) if *saved == current => {}
            (Iteration::Dynamic(_), Iteration::Dynamic(_)) => {}
            _ => return Err(error("version_mismatch", "schedule", "断点求解日程不匹配")),
        }
        Ok(self.state)
    }
}

impl<S: Solver> AskTell<S> {
    pub(crate) fn new(
        solver: S,
        spec: std::borrow::Cow<'_, ProblemSpec>,
        config: Config,
        context: RunContext,
        prepared: Option<MemoryPermit>,
    ) -> Result<Self> {
        let retained = solver.retained_bytes();
        // 规格容量遍历期间仍须占用原许可，不能先释放再与同一请求的其它工作争抢。
        let mut prepared = prepared;
        let solver_inputs = match &mut prepared {
            Some(permit) => {
                let inputs = permit.split_off(retained.min(permit.bytes()))?;
                context.resize(inputs, retained)?
            }
            None => context.reserve(retained)?,
        };
        let (frozen, columns) = FrozenSpec::freeze(spec, &context, prepared)?;
        let spec = &frozen.spec;
        let iteration = solver.iteration(spec)?;
        if config.micro_batch == 0 || config.budget == 0 || config.archive_capacity == Some(0) {
            return Err(solver::invalid_size());
        }
        if let Iteration::Fixed(schedule) = &iteration {
            if config.exact {
                schedule.check_exact(config.budget)?;
            } else {
                schedule.check_sizes(config.budget)?;
            }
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
            columns,
            frozen,
            rng: Random::new(config.seed),
            report: Report::new(config.budget),
            full_archive: None,
            config,
            context,
            iteration,
            _solver_inputs: solver_inputs,
            solver,
            pending: None,
            late: None,
            unique: HashSet::new(),
            cache: HashMap::new(),
            fifo: VecDeque::new(),
        })
    }
    pub fn checkpoint(self) -> Result<Checkpoint<S>> {
        self.context.check()?;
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
    /// 仍有迟到行时，返回已计入评价耗时的截止点。外部接管核账时从该点继续计时。
    pub fn late_since(&self) -> Option<Instant> {
        self.late.as_ref().map(|batch| batch.last)
    }
    pub(crate) fn archive_front(&self) -> &[Individual] {
        self.full_archive.as_deref().unwrap_or(&self.report.archive)
    }
    pub fn into_report(self) -> Report {
        self.report
    }
    pub fn spec(&self) -> &ProblemSpec {
        &self.frozen.spec
    }
    pub fn context(&self) -> &RunContext {
        &self.context
    }
    fn close(&mut self, reason: Stop) {
        if let Some(p) = self.pending.take() {
            let now = Instant::now();
            self.report.stats.evaluation_time += now.duration_since(p.since);
            if p.remaining > 0 {
                self.late = Some(LateBatch {
                    start: p.start,
                    received: p.results.iter().map(Option::is_some).collect(),
                    marks: p.marks,
                    remaining: p.remaining,
                    last: now,
                });
            }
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

    fn finish(&mut self, reason: Stop) -> Result<Option<Vec<Candidate>>> {
        // 动态日程启动前不能预知总批量，提前停止时必须显式报告未兑现的精确预算。
        if self.config.exact
            && matches!(self.iteration, Iteration::Dynamic(_))
            && self.report.remaining() != 0
        {
            self.report.stop = Some(Stop::Failed);
            return Err(error("budget", "budget", "动态日程停止时未用完精确预算"));
        }
        self.report.stop = Some(reason);
        Ok(None)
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
            let stage = if batch == 0 {
                Stage::Initial
            } else {
                Stage::Offspring
            };
            let remaining = self.report.remaining();
            if remaining == 0 {
                return self.finish(Stop::Budget);
            }
            let plan = match &self.iteration {
                Iteration::Fixed(s) => BatchPlan {
                    count: if batch == 0 { s.initial } else { s.offspring },
                    population: s.population,
                },
                Iteration::Dynamic(next) => {
                    let plan = next(&self.solver, &self.report);
                    self.check()?;
                    let Some(plan) = plan? else {
                        return self.finish(Stop::Termination);
                    };
                    plan
                }
            };
            let BatchPlan { count, population } = plan;
            if count == 0 {
                return Err(error(
                    "invalid_size",
                    "batch",
                    "提议数必须为正，停止请返回 None",
                ));
            }
            if remaining < count {
                return self.finish(Stop::Remainder);
            }
            if self.config.terminate.is_some_and(|done| done(&self.report)) {
                self.check()?;
                return self.finish(Stop::Termination);
            }
            let mut solver = self.solver.clone();
            let mut rng = self.rng;
            // 在提议前为批量数值与事件表预留空间，缓存只存事件索引，不复制目标矩阵。
            let spec = self.spec();
            let width = spec.objectives.len() + spec.g.len() + spec.h.len();
            let bytes = size_of::<Evaluation>()
                + size_of::<Values>()
                + 2 * size_of::<Gene>() * spec.variables.len()
                + width * size_of::<f64>()
                + size_of::<ContentId>() * 2;
            let permit = protocol::BatchPermit::new(
                self.context.reserve(
                    count
                        .checked_mul(bytes)
                        .and_then(|n| n.checked_add(size_of::<protocol::BatchPermit>()))
                        .ok_or_else(|| error("resource_exhausted", "batch", "批次字节数溢出"))?,
                )?,
                count,
                width,
            )?;
            let workspace = Update::reserve(self, count, population)?;
            let marks = ShardMarks::new(count, &self.context)?;
            let proposals = solver.propose(
                Search {
                    spec,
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
                self.spec().validate_point(&p.x)?;
                if let Some(original) = &p.original {
                    self.spec().validate_genes(original, false)?;
                }
            }
            self.check()?;
            self.report.reserve_batch(count, &self.context)?;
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
                    self.frozen.clone(),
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
                population,
                solver,
                rng,
                since: Instant::now(),
                results,
                marks,
                workspace,
            });
            self.check()?;
            if !requested.is_empty() {
                return Ok(Some(requested));
            }
            self.commit()?;
        }
    }

    fn validate_ids(
        &mut self,
        ids: impl ExactSizeIterator<Item = EventId>,
        expected: Option<&[Candidate]>,
    ) -> Result<()> {
        let (start, remaining, seen, pending, late) = match (&mut self.pending, &mut self.late) {
            (Some(p), _) => (p.start, p.remaining, &mut p.marks, Some(&p.results), None),
            (_, Some(p)) => (p.start, p.remaining, &mut p.marks, None, Some(&p.received)),
            _ => return Err(error("closed", "batch", "没有可提交的批次")),
        };
        if ids.len() == 0 || ids.len() > remaining || expected.is_some_and(|b| b.len() != ids.len())
        {
            return Err(error("shape", "batch", "评价分片行数不符"));
        }
        seen.begin();
        for id in ids {
            let event = self.report.events[start..]
                .get(id.row)
                .filter(|e| e.candidate.id == id && e.work == Work::Evaluate);
            if event.is_none() {
                return Err(error("unknown", "event", "评价事件不属于当前请求"));
            }
            let received = pending.is_some_and(|rows| rows[id.row].is_some())
                || late.is_some_and(|rows| rows[id.row]);
            if received || !seen.insert(id.row) {
                return Err(error("duplicate", "event", "重复回传评价事件"));
            }
            if expected.is_some_and(|b| b.binary_search_by_key(&id.row, |c| c.id.row).is_err()) {
                return Err(error("unknown", "event", "评价事件不属于当前微批"));
            }
        }
        Ok(())
    }
    fn validate(&mut self, replies: &[Reply], expected: Option<&[Candidate]>) -> Result<()> {
        self.validate_ids(replies.iter().map(|r| r.id), expected)?;
        for reply in replies {
            if reply.columns != self.columns {
                return Err(error("columns", "F/G/H", "评价列名或顺序不符"));
            }
            match &reply.outcome {
                Outcome::Valid(v) => {
                    self.spec().violation(v)?;
                }
                Outcome::Invalid(reason) if reason.trim().is_empty() => {
                    return Err(error("invalid_reason", "status", "无效行须保留原因"));
                }
                Outcome::Invalid(_) => {}
            }
        }
        Ok(())
    }
    fn record_work(&mut self, ids: impl ExactSizeIterator<Item = EventId>, failed: bool) {
        let stats = &mut self.report.stats;
        stats.calls += 1;
        stats.actual_rows += ids.len();
        if failed {
            stats.failed += ids.len();
        }
        if let Some(late) = &mut self.late {
            // 并发分片的等待时间可能重叠，只把截止点推进到本次首次收到的有效回传。
            let now = Instant::now();
            stats.evaluation_time += now.duration_since(late.last);
            late.last = now;
            late.remaining -= ids.len();
            for id in ids {
                late.received[id.row] = true;
            }
            if late.remaining == 0 {
                self.late = None;
            }
        }
    }
    /// 先验证整个分片，再写入结果。返回 true 才表示新一代已经可见。
    pub fn tell(&mut self, replies: Vec<Reply>) -> Result<bool> {
        self.accept(None, replies, None)
    }

    /// 接管由 Problem 直接返回的回复表，不重复申请外部求值期间已持有的许可。
    pub fn tell_batch(&mut self, batch: ReplyBatch) -> Result<bool> {
        self.accept(Some(batch.permit), batch.rows, None)
    }

    fn accept(
        &mut self,
        mut permit: Option<MemoryPermit>,
        replies: Vec<Reply>,
        expected: Option<&[Candidate]>,
    ) -> Result<bool> {
        let validation = self.validate(&replies, expected).and_then(|()| {
            if let Some(batch) = &permit {
                protocol::check_request(batch, &self.context)?;
            }
            Ok(())
        });
        if self.pending.is_none() {
            validation?;
            self.record_work(replies.iter().map(|r| r.id), false);
            return Err(error("closed", "batch", "迟到评价只核算工作量"));
        }
        if let Err(e) = self.check() {
            if validation.is_ok() {
                self.record_work(replies.iter().map(|r| r.id), false);
            } else if let Some(chunk) = expected {
                // 内部驱动已启动整个微批，异常结果的行数和 ID 都不能用来计费。
                self.record_work(chunk.iter().map(|c| c.id), true);
            }
            return Err(e);
        }
        validation?;
        let p = self.pending.as_mut().unwrap();
        let mut staged = Vec::with_capacity(replies.len());
        for reply in replies {
            let row = reply.id.row;
            let content = &self.report.events[p.start + row].candidate.content;
            let evaluation = Evaluation::retain(reply, content, &self.context, permit.as_mut())?;
            staged.push((row, Arc::new(evaluation)));
        }
        drop(permit);
        self.report.stats.calls += 1;
        self.report.stats.actual_rows += staged.len();
        p.remaining -= staged.len();
        self.report.stats.completed += staged.len();
        for (row, evaluation) in staged {
            p.results[row] = Some(evaluation);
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
            self,
            batch,
            p.population,
            &mut p.solver,
            &mut p.rng,
            &mut p.workspace,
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
            let event = &mut self.report.events.rows_mut()[i];
            event.evaluation = p.results[i - p.start].take();
            event.committed = true;
        }
        self.solver = p.solver;
        self.rng = p.rng;
        self.report.stats.committed = self.report.stats.issued;
        self.full_archive = update.publish(&mut self.report);
        if matches!(self.iteration, Iteration::Fixed(_)) && self.report.population.is_empty() {
            self.report.stop = Some(Stop::NoValidRows);
        }
        Ok(())
    }

    /// 外部评价出错时校验实际启动的事件，作废整个在途批次，向调用方返回原始错误。
    pub fn fail(&mut self, ids: &[EventId], cause: Error) -> Result<()> {
        self.validate_ids(ids.iter().copied(), None)?;
        self.record_failure(ids.iter().copied(), &cause);
        Err(cause)
    }

    fn record_failure(&mut self, ids: impl ExactSizeIterator<Item = EventId>, cause: &Error) {
        if self.pending.is_some() {
            let interrupted = self.context.check().err();
            self.close(match interrupted.as_ref().unwrap_or(cause).code {
                "cancelled" => Stop::Cancelled,
                "deadline_exceeded" => Stop::Timeout,
                _ => Stop::Failed,
            });
        }
        self.record_work(ids, true);
    }

    pub fn drive(&mut self, problem: &mut impl Problem) -> Result<()> {
        if problem.spec() != self.spec() {
            return Err(error(
                "context_changed",
                "problem",
                "评价上下文与冻结规格不符",
            ));
        }
        while let Some(batch) = self.ask()? {
            for chunk in batch.chunks(self.config.micro_batch) {
                self.check()?;
                let replies = problem.evaluate_batch(chunk, self.spec(), &self.context);
                let result = replies.and_then(|batch| {
                    if problem.spec() != self.spec() {
                        return Err(error(
                            "context_changed",
                            "problem",
                            "评价期间上下文发生变化",
                        ));
                    }
                    self.accept(Some(batch.permit), batch.rows, Some(chunk))
                });
                if let Err(e) = result {
                    if self.report.stop.is_none() {
                        self.record_failure(chunk.iter().map(|c| c.id), &e);
                    }
                    return Err(e);
                }
            }
        }
        Ok(())
    }
}
