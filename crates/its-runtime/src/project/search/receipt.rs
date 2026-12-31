use super::{SearchResult, x};
use its_opt::{EventId, Individual, Outcome, Snapshot, Stage, Stop};
use serde::ser::{Error as _, Serialize, SerializeMap, SerializeSeq, Serializer};

// 项目 run_id 标识本次回放。求解器的进程内会话号只用于拒绝跨会话提交，不能用于跨端对账。
#[derive(serde::Serialize)]
struct Id {
    stage: &'static str,
    batch: usize,
    row: usize,
}

impl From<EventId> for Id {
    fn from(id: EventId) -> Self {
        Self {
            stage: match id.stage {
                Stage::Initial => "initial",
                Stage::Offspring => "offspring",
            },
            batch: id.batch,
            row: id.row,
        }
    }
}

#[derive(serde::Serialize)]
struct Row<'a> {
    id: Id,
    parents: Option<[Id; 2]>,
    x: f64,
    y: f64,
    f: &'a [f64],
    g: &'a [f64],
    h: &'a [f64],
    cv: f64,
    feasible: bool,
}

struct Events<'a>(&'a SearchResult);

impl Serialize for Events<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let events = &self.0.report.events;
        let mut seq = serializer.serialize_seq(Some(events.len()))?;
        for event in events {
            let Some(Outcome::Valid(values)) = event.evaluation.as_ref().map(|e| &e.outcome) else {
                return Err(S::Error::custom("缺少已提交的候选评价"));
            };
            let cv = self.0.spec.violation(values).map_err(S::Error::custom)?;
            seq.serialize_element(&Row {
                id: event.candidate.id.into(),
                parents: event.candidate.parents.map(|ids| ids.map(Id::from)),
                x: x(&event.candidate),
                y: values.f[0],
                f: &values.f,
                g: &values.g,
                h: &values.h,
                cv,
                feasible: cv == 0.,
            })?;
        }
        seq.end()
    }
}

// 只在写出时遍历借用的视图，不按预算另建一份事件表、代际快照或解集。
struct Rows<F>(F);

impl<F, I> Serialize for Rows<F>
where
    F: Fn() -> I,
    I: Iterator,
    I::Item: Serialize,
{
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq((self.0)())
    }
}

#[derive(serde::Serialize)]
struct Generation<T> {
    survivors: T,
    archive_before: usize,
    archive_after: usize,
}

fn generation(snapshot: &Snapshot) -> impl Serialize + '_ {
    Generation {
        survivors: Rows(move || snapshot.survivors.iter().copied().map(Id::from)),
        archive_before: snapshot.archive_before,
        archive_after: snapshot.archive_after,
    }
}

fn id(individual: &Individual) -> Id {
    individual.candidate.id.into()
}

impl Serialize for SearchResult {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let report = &self.report;
        let stats = &report.stats;
        let stop = match report.stop {
            Some(Stop::Budget) => "budget",
            Some(Stop::Remainder) => "remainder",
            Some(Stop::Termination) => "termination",
            Some(Stop::NoValidRows) => "no_valid_rows",
            Some(Stop::Cancelled) => "cancelled",
            Some(Stop::Timeout) => "timeout",
            Some(Stop::Failed) => "failed",
            None => return Err(S::Error::custom("求解器尚未停止")),
        };
        let mut out = serializer.serialize_map(None)?;
        out.serialize_entry("budget", &report.budget)?;
        out.serialize_entry("remaining", &report.remaining())?;
        out.serialize_entry("uncommitted", &report.uncommitted())?;
        out.serialize_entry("issued", &stats.issued)?;
        out.serialize_entry("committed", &stats.committed)?;
        out.serialize_entry("completed", &stats.completed)?;
        out.serialize_entry("failed", &stats.failed)?;
        out.serialize_entry("discarded", &stats.discarded)?;
        out.serialize_entry("unique", &stats.unique)?;
        out.serialize_entry("merged", &stats.merged)?;
        out.serialize_entry("cache_hits", &stats.cache_hits)?;
        out.serialize_entry("actual_rows", &stats.actual_rows)?;
        out.serialize_entry("calls", &stats.calls)?;
        out.serialize_entry("prediction_calls", &self.prediction_calls)?;
        out.serialize_entry("prediction_rows", &self.prediction_rows)?;
        out.serialize_entry("stop", stop)?;
        out.serialize_entry("stagnant_generations", &report.stagnant_generations)?;
        out.serialize_entry("no_solution", &report.no_solution())?;
        out.serialize_entry("events", &Events(self))?;
        out.serialize_entry(
            "snapshots",
            &Rows(|| report.snapshots.iter().map(generation)),
        )?;
        out.serialize_entry("population", &Rows(|| report.population.iter().map(id)))?;
        out.serialize_entry("archive", &Rows(|| report.archive.iter().map(id)))?;
        out.serialize_entry("final_front", &Rows(|| report.final_front().map(id)))?;
        out.serialize_entry("infeasible", &Rows(|| report.infeasible.iter().map(id)))?;
        out.end()
    }
}
