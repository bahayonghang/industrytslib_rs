use crate::{Gene, Point, ProblemSpec, Result, RunContext, Values, Variable};
use std::{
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

/// 比较完整规格和实际输入，不能凭摘要碰撞复用评价。只有通过域校验的有限行能构造此标识。
#[derive(Debug, Clone, PartialEq)]
pub struct ContentId {
    variables: Arc<[Variable]>,
    x: Arc<[Gene]>,
}
impl Eq for ContentId {}
impl Hash for ContentId {
    fn hash<H: Hasher>(&self, state: &mut H) {
        // 一次会话只有一种变量规格；跨规格仍由相等判断区分。
        for gene in self.x.iter() {
            std::mem::discriminant(gene).hash(state);
            match gene {
                Gene::Real(x) => if *x == 0. { 0_u64 } else { x.to_bits() }.hash(state),
                Gene::Integer(x) => x.hash(state),
                Gene::Binary(x) => x.hash(state),
                Gene::Choice(x) => x.hash(state),
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Columns {
    pub f: Vec<String>,
    pub g: Vec<String>,
    pub h: Vec<String>,
}
impl From<&ProblemSpec> for Columns {
    fn from(spec: &ProblemSpec) -> Self {
        Self {
            f: spec.objectives.iter().map(|v| v.name.clone()).collect(),
            g: spec.g.iter().map(|v| v.name.clone()).collect(),
            h: spec.h.iter().map(|v| v.name.clone()).collect(),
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
    _permit: Arc<its_core::MemoryPermit>,
}
impl Candidate {
    pub(crate) fn new(
        id: EventId,
        proposal: Proposal,
        variables: Arc<[Variable]>,
        columns: Arc<Columns>,
        permit: Arc<its_core::MemoryPermit>,
    ) -> Self {
        Self {
            id,
            content: ContentId {
                variables,
                x: proposal.x.into(),
            },
            columns,
            _permit: permit,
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

#[derive(Debug, Clone)]
pub struct Evaluation {
    pub outcome: Outcome,
    pub evidence: Option<String>,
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
    pub survivors: Vec<EventId>,
    pub archive_before: usize,
    pub archive_after: usize,
}

#[derive(Debug, Clone)]
pub struct Report {
    pub budget: usize,
    pub stop: Option<Stop>,
    pub stats: Stats,
    pub events: Vec<Event>,
    pub snapshots: Vec<Snapshot>,
    pub population: Vec<Individual>,
    pub archive: Vec<Individual>,
    pub infeasible: Vec<Individual>,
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
            population: vec![],
            archive: vec![],
            infeasible: vec![],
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
