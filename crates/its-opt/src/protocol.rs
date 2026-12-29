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
    ) -> Result<(Arc<Self>, Arc<Columns>)> {
        let (bytes, columns_bytes) = Self::heap(&spec, matches!(spec, Cow::Owned(_)));
        let permit = ctx.reserve(bytes + size_of::<Self>())?;
        let columns_permit = ctx.reserve(columns_bytes)?;
        spec.validate()?;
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

pub trait Problem {
    fn spec(&self) -> &ProblemSpec;
    fn evaluate_batch(
        &mut self,
        candidates: &[Candidate],
        frozen: &ProblemSpec,
        ctx: &RunContext,
    ) -> Result<Vec<Reply>>;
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

#[derive(Debug)]
pub struct Snapshot {
    pub survivors: Vec<EventId>,
    pub archive_before: usize,
    pub archive_after: usize,
    pub(crate) _permit: Option<MemoryPermit>,
}
impl Clone for Snapshot {
    fn clone(&self) -> Self {
        Self {
            survivors: self.survivors.clone(),
            archive_before: self.archive_before,
            archive_after: self.archive_after,
            _permit: None,
        }
    }
}

/// 只读个体集合。独立保留或复制报告时，底层行缓冲和许可一起共享。
#[derive(Debug, Clone, Default)]
pub struct Individuals(Option<Arc<RetainedRows>>);

#[derive(Debug)]
struct RetainedRows {
    rows: Vec<Individual>,
    _permit: MemoryPermit,
}

impl Individuals {
    pub(crate) fn retain(rows: Vec<Individual>, workspace: &mut MemoryPermit) -> Result<Self> {
        if rows.is_empty() {
            return Ok(Self::default());
        }
        let bytes = size_of::<RetainedRows>() + rows.capacity() * size_of::<Individual>();
        Ok(Self(Some(Arc::new(RetainedRows {
            rows,
            _permit: workspace.split_off(bytes)?,
        }))))
    }
}

impl std::ops::Deref for Individuals {
    type Target = [Individual];
    fn deref(&self) -> &[Individual] {
        self.0.as_ref().map_or(&[], |buffer| &buffer.rows)
    }
}

impl<'a> IntoIterator for &'a Individuals {
    type Item = &'a Individual;
    type IntoIter = std::slice::Iter<'a, Individual>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[derive(Debug, Clone)]
pub struct Report {
    pub budget: usize,
    pub stop: Option<Stop>,
    pub stats: Stats,
    pub events: Vec<Event>,
    pub snapshots: Vec<Snapshot>,
    pub population: Individuals,
    pub archive: Individuals,
    pub infeasible: Individuals,
    pub stagnant_generations: usize,
}
impl Report {
    pub(crate) fn new(budget: usize) -> Self {
        Self {
            budget,
            stop: None,
            stats: Stats::default(),
            events: vec![],
            snapshots: vec![],
            population: Individuals::default(),
            archive: Individuals::default(),
            infeasible: Individuals::default(),
            stagnant_generations: 0,
        }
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
