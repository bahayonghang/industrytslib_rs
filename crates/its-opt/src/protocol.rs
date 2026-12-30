use crate::{
    Constraint, Domain, Gene, Objective, Point, ProblemSpec, Result, RunContext, Values, Variable,
};
use its_core::MemoryPermit;
use std::{
    borrow::Cow,
    hash::{Hash, Hasher},
    sync::Arc,
    time::Duration,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    Initial,
    Offspring,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EventId {
    pub run: u64,
    pub stage: Stage,
    pub batch: usize,
    pub row: usize,
}

/// 内容标识与会话共用同一份变量字典；单独保留标识时仍持有规格许可。
#[derive(Debug)]
pub(crate) struct FrozenSpec {
    pub(crate) spec: ProblemSpec,
    _permit: MemoryPermit,
}

impl FrozenSpec {
    // 接管已有缓冲区时计容量；从评价方借入时只复制已使用的元素。
    pub(crate) fn heap(spec: &ProblemSpec, owned: bool) -> (usize, usize) {
        let retained = |len, capacity| if owned { capacity } else { len };
        let text = |s: &String| retained(s.len(), s.capacity());
        let mut bytes = text(&spec.id)
            + text(&spec.version)
            + spec.context.as_ref().map_or(0, text)
            + retained(spec.variables.len(), spec.variables.capacity()) * size_of::<Variable>()
            + retained(spec.objectives.len(), spec.objectives.capacity()) * size_of::<Objective>()
            + retained(spec.g.len(), spec.g.capacity()) * size_of::<Constraint>()
            + retained(spec.h.len(), spec.h.capacity()) * size_of::<Constraint>();
        for var in &spec.variables {
            bytes += text(&var.name) + text(&var.unit);
            if let Domain::Choice(dictionary) = &var.domain {
                bytes += retained(dictionary.len(), dictionary.capacity()) * size_of::<String>();
                bytes += dictionary.iter().map(text).sum::<usize>();
            }
        }
        let mut columns_bytes = size_of::<Columns>();
        let names = spec
            .objectives
            .iter()
            .map(|v| (&v.name, &v.unit))
            .chain(spec.g.iter().chain(&spec.h).map(|v| (&v.name, &v.unit)));
        for (name, unit) in names {
            bytes += text(name) + text(unit);
            columns_bytes += size_of::<String>() + name.len();
        }
        (bytes, columns_bytes)
    }

    pub(crate) fn freeze(
        spec: Cow<'_, ProblemSpec>,
        ctx: &RunContext,
        prepared: Option<MemoryPermit>,
    ) -> Result<(Arc<Self>, Arc<Columns>)> {
        let (bytes, columns_bytes) = Self::heap(&spec, matches!(spec, Cow::Owned(_)));
        let bytes = bytes + size_of::<Self>();
        let permit = match prepared {
            Some(permit) => ctx.resize(permit, bytes)?,
            None => ctx.reserve(bytes)?,
        };
        spec.validate_in(Some(ctx))?;
        let columns_permit = ctx.reserve(columns_bytes)?;
        let mut columns = Columns::from(spec.as_ref());
        columns._permit = Some(columns_permit);
        let frozen = Self {
            spec: spec.into_owned(),
            _permit: permit,
        };
        Ok((Arc::new(frozen), Arc::new(columns)))
    }
}

/// 比较完整规格和实际输入，不能凭摘要碰撞复用评价。只有通过域校验的有限行能构造此标识。
#[derive(Debug, Clone)]
pub struct ContentId {
    frozen: Arc<FrozenSpec>,
    x: Arc<[Gene]>,
    permit: Arc<its_core::MemoryPermit>,
}
impl PartialEq for ContentId {
    fn eq(&self, other: &Self) -> bool {
        // 评价函数能观察到零的符号，不能按浮点数值相等合并实际输入。
        (Arc::ptr_eq(&self.frozen, &other.frozen)
            || self.frozen.spec.variables == other.frozen.spec.variables)
            && self.x.len() == other.x.len()
            && self
                .x
                .iter()
                .zip(other.x.iter())
                .all(|(a, b)| match (a, b) {
                    (Gene::Real(x), Gene::Real(y)) => x.to_bits() == y.to_bits(),
                    _ => a == b,
                })
    }
}
impl Eq for ContentId {}
impl Hash for ContentId {
    fn hash<H: Hasher>(&self, state: &mut H) {
        // 一次会话只有一种变量规格；跨规格仍由相等判断区分。
        for gene in self.x.iter() {
            std::mem::discriminant(gene).hash(state);
            match gene {
                Gene::Real(x) => x.to_bits().hash(state),
                Gene::Integer(x) => x.hash(state),
                Gene::Binary(x) => x.hash(state),
                Gene::Choice(x) => x.hash(state),
            }
        }
    }
}

#[derive(Debug)]
pub struct Columns {
    pub f: Vec<String>,
    pub g: Vec<String>,
    pub h: Vec<String>,
    _permit: Option<MemoryPermit>,
}
impl Clone for Columns {
    fn clone(&self) -> Self {
        Self {
            f: self.f.clone(),
            g: self.g.clone(),
            h: self.h.clone(),
            _permit: None,
        }
    }
}
impl PartialEq for Columns {
    fn eq(&self, other: &Self) -> bool {
        self.f == other.f && self.g == other.g && self.h == other.h
    }
}
impl Eq for Columns {}
impl From<&ProblemSpec> for Columns {
    fn from(spec: &ProblemSpec) -> Self {
        Self {
            f: spec.objectives.iter().map(|v| v.name.clone()).collect(),
            g: spec.g.iter().map(|v| v.name.clone()).collect(),
            h: spec.h.iter().map(|v| v.name.clone()).collect(),
            _permit: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Proposal {
    pub x: Point,
    /// 无修改时省去第二份输入。
    pub original: Option<Point>,
    pub parents: Option<[EventId; 2]>,
}
impl From<Point> for Proposal {
    fn from(x: Point) -> Self {
        Self {
            x,
            original: None,
            parents: None,
        }
    }
}

pub struct Proposals {
    pub rows: Vec<Proposal>,
    pub discarded: usize,
}
impl Proposals {
    pub fn new(rows: impl IntoIterator<Item = Point>) -> Self {
        Self {
            rows: rows.into_iter().map(Proposal::from).collect(),
            discarded: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Candidate {
    pub id: EventId,
    pub content: ContentId,
    pub parents: Option<[EventId; 2]>,
    original: Option<Arc<[Gene]>>,
    columns: Arc<Columns>,
}
impl Candidate {
    pub(crate) fn new(
        id: EventId,
        proposal: Proposal,
        frozen: Arc<FrozenSpec>,
        columns: Arc<Columns>,
        permit: Arc<its_core::MemoryPermit>,
    ) -> Self {
        Self {
            id,
            content: ContentId {
                frozen,
                x: proposal.x.into(),
                permit,
            },
            columns,
            original: proposal.original.map(Into::into),
            parents: proposal.parents,
        }
    }
    /// 发出时冻结的列和约束。外部评价方在会话关闭后仍可按原规格核对迟到结果。
    pub fn spec(&self) -> &ProblemSpec {
        &self.content.frozen.spec
    }
    pub fn x(&self) -> &[Gene] {
        &self.content.x
    }
    pub fn original(&self) -> &[Gene] {
        self.original.as_deref().unwrap_or(self.x())
    }
    pub fn reply(&self, values: Values) -> Reply {
        self.response(Outcome::Valid(Arc::new(values)))
    }
    pub fn invalid(&self, reason: impl Into<String>) -> Reply {
        self.response(Outcome::Invalid(reason.into()))
    }
    fn response(&self, outcome: Outcome) -> Reply {
        Reply {
            id: self.id,
            columns: self.columns.clone(),
            outcome,
            evidence: None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum Outcome {
    Valid(Arc<Values>),
    Invalid(String),
}
#[derive(Debug, Clone)]
pub struct Reply {
    pub id: EventId,
    pub columns: Arc<Columns>,
    pub outcome: Outcome,
    pub evidence: Option<String>,
}

/// 一次评价的连续回复表。许可跟随表而不是单行，直到求解器接管或整表丢弃。
#[derive(Debug)]
pub struct ReplyBatch {
    pub(crate) rows: Vec<Reply>,
    pub(crate) permit: MemoryPermit,
}

impl ReplyBatch {
    /// 在执行逐行计算前预留整张表。数值列由候选发出时的许可覆盖。
    pub fn try_collect(
        ctx: &RunContext,
        replies: impl ExactSizeIterator<Item = Result<Reply>>,
    ) -> Result<Self> {
        let count = replies.len();
        let bytes = count
            .checked_mul(size_of::<Reply>())
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| crate::error("resource_exhausted", "batch", "回复表字节数溢出"))?;
        let permit = ctx.reserve(bytes)?;
        let mut rows = Vec::with_capacity(count);
        for reply in replies {
            if rows.len() == count {
                return Err(crate::error("shape", "batch", "回复行数超过声明容量"));
            }
            rows.push(reply?);
        }
        if rows.len() != count {
            return Err(crate::error("shape", "batch", "回复行数少于声明容量"));
        }
        Ok(Self { rows, permit })
    }
}

impl std::ops::Deref for ReplyBatch {
    type Target = [Reply];

    fn deref(&self) -> &[Reply] {
        &self.rows
    }
}

pub trait Problem {
    fn spec(&self) -> &ProblemSpec;
    fn evaluate_batch(
        &mut self,
        candidates: &[Candidate],
        frozen: &ProblemSpec,
        ctx: &RunContext,
    ) -> Result<ReplyBatch>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Work {
    Evaluate,
    Merged(EventId),
    Cached(EventId),
}

/// 固定列宽在发出时预留；可变长文本及数值缓冲区的富余容量在接管前另行申请。
#[derive(Debug)]
pub(crate) struct PayloadPermit {
    _batch: Arc<its_core::MemoryPermit>,
    _extra: Option<its_core::MemoryPermit>,
}

#[derive(Debug)]
pub struct Evaluation {
    pub outcome: Outcome,
    pub evidence: Option<String>,
    _permit: Option<PayloadPermit>,
}
impl Clone for Evaluation {
    fn clone(&self) -> Self {
        // 字符串深复制归调用方；共享数值仍由 Arc<Values> 持有原许可。
        Self {
            outcome: self.outcome.clone(),
            evidence: self.evidence.clone(),
            _permit: None,
        }
    }
}
impl Evaluation {
    pub(crate) fn retain(mut reply: Reply, content: &ContentId, ctx: &RunContext) -> Result<Self> {
        let charge = |extra| -> Result<PayloadPermit> {
            Ok(PayloadPermit {
                _batch: content.permit.clone(),
                _extra: (extra > 0).then(|| ctx.reserve(extra)).transpose()?,
            })
        };
        let mut text = reply.evidence.as_ref().map_or(0, String::capacity);
        match &mut reply.outcome {
            Outcome::Invalid(reason) => text = text.saturating_add(reason.capacity()),
            Outcome::Valid(v) => {
                let spare = [&v.f, &v.g, &v.h].into_iter().fold(0usize, |bytes, col| {
                    bytes.saturating_add((col.capacity() - col.len()) * size_of::<f64>())
                });
                let permit = charge(spare)?;
                Arc::make_mut(v).permit = Some(permit);
            }
        }
        Ok(Self {
            outcome: reply.outcome,
            evidence: reply.evidence,
            _permit: Some(charge(text)?),
        })
    }
}

#[derive(Debug, Clone)]
pub struct Event {
    pub candidate: Candidate,
    pub work: Work,
    pub evaluation: Option<Arc<Evaluation>>,
    pub committed: bool,
}

#[derive(Debug, Clone)]
pub struct Individual {
    pub candidate: Candidate,
    pub values: Arc<Values>,
    pub cv: f64,
    pub rank: Option<usize>,
    pub crowding: Option<f64>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Stats {
    pub issued: usize,
    pub committed: usize,
    pub completed: usize,
    pub failed: usize,
    pub discarded: usize,
    pub unique: usize,
    pub merged: usize,
    pub cache_hits: usize,
    pub actual_rows: usize,
    pub calls: usize,
    pub evaluation_time: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    Budget,
    Remainder,
    Termination,
    Cancelled,
    Timeout,
    Failed,
    NoValidRows,
}

#[derive(Debug, Clone)]
pub struct Snapshot {
    pub survivors: SharedRows<EventId>,
    pub archive_before: usize,
    pub archive_after: usize,
}

/// 报告的可增长历史。移出、清空或逐行取走后，原缓冲区仍按容量持有配额。
#[derive(Debug)]
pub struct History<T> {
    rows: Vec<T>,
    permit: Option<MemoryPermit>,
}

impl<T> Default for History<T> {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            permit: None,
        }
    }
}

impl<T: Clone> Clone for History<T> {
    fn clone(&self) -> Self {
        // 行表深复制归调用方。行内共享的结果及许可仍由各自的引用持有。
        Self {
            rows: self.rows.clone(),
            permit: None,
        }
    }
}

impl<T> History<T> {
    pub fn capacity(&self) -> usize {
        self.rows.capacity()
    }

    pub fn clear(&mut self) {
        self.rows.clear();
    }

    pub fn pop(&mut self) -> Option<T> {
        self.rows.pop()
    }

    fn growth(&self, count: usize, ctx: &RunContext) -> Result<Option<(usize, MemoryPermit)>> {
        let needed = self.rows.len().saturating_add(count);
        if needed <= self.capacity() {
            return Ok(None);
        }
        // 扩容时新旧两块可能同时存在，成功后才能释放旧许可。
        let capacity = needed.max(self.capacity().saturating_mul(2));
        Ok(Some((
            capacity,
            ctx.reserve(capacity.saturating_mul(size_of::<T>()))?,
        )))
    }

    fn grow(&mut self, growth: Option<(usize, MemoryPermit)>) {
        if let Some((capacity, permit)) = growth {
            self.rows.reserve_exact(capacity - self.rows.len());
            self.permit = Some(permit);
        }
    }

    pub(crate) fn push(&mut self, row: T) {
        assert!(self.rows.len() < self.capacity());
        self.rows.push(row);
    }

    pub(crate) fn rows_mut(&mut self) -> &mut [T] {
        &mut self.rows
    }
}

impl<T> std::ops::Deref for History<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.rows
    }
}

impl<'a, T> IntoIterator for &'a History<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// 只读集合。复制视图时，底层行缓冲和许可一起共享。
#[derive(Debug, Clone)]
pub struct SharedRows<T>(Option<Arc<History<T>>>);

impl<T> Default for SharedRows<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<T> SharedRows<T> {
    pub(crate) fn retain(rows: Vec<T>, workspace: &mut MemoryPermit) -> Result<Self> {
        if rows.is_empty() {
            return Ok(Self::default());
        }
        let bytes = size_of::<History<T>>() + rows.capacity() * size_of::<T>();
        Ok(Self(Some(Arc::new(History {
            rows,
            permit: Some(workspace.split_off(bytes)?),
        }))))
    }
}

impl<T> std::ops::Deref for SharedRows<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.0.as_ref().map_or(&[], |buffer| &buffer.rows)
    }
}

impl<'a, T> IntoIterator for &'a SharedRows<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[derive(Debug, Clone)]
pub struct Report {
    pub budget: usize,
    pub stop: Option<Stop>,
    pub stats: Stats,
    pub events: History<Event>,
    pub snapshots: History<Snapshot>,
    pub population: SharedRows<Individual>,
    pub archive: SharedRows<Individual>,
    pub infeasible: SharedRows<Individual>,
    pub stagnant_generations: usize,
}
impl Report {
    pub(crate) fn new(budget: usize) -> Self {
        Self {
            budget,
            stop: None,
            stats: Stats::default(),
            events: History::default(),
            snapshots: History::default(),
            population: SharedRows::default(),
            archive: SharedRows::default(),
            infeasible: SharedRows::default(),
            stagnant_generations: 0,
        }
    }
    pub(crate) fn reserve_batch(&mut self, count: usize, ctx: &RunContext) -> Result<()> {
        let events = self.events.growth(count, ctx)?;
        let snapshots = self.snapshots.growth(1, ctx)?;
        self.events.grow(events);
        self.snapshots.grow(snapshots);
        Ok(())
    }
    pub fn remaining(&self) -> usize {
        self.budget - self.stats.issued
    }
    pub fn uncommitted(&self) -> usize {
        self.stats.issued - self.stats.committed
    }
    pub fn no_solution(&self) -> bool {
        self.stop.is_some_and(|s| {
            matches!(
                s,
                Stop::Budget | Stop::Remainder | Stop::Termination | Stop::NoValidRows
            )
        }) && self.archive.is_empty()
    }
    pub fn final_front(&self) -> impl Iterator<Item = &Individual> {
        self.population.iter().filter(|v| v.rank == Some(0))
    }
}
