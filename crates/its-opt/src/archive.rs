use crate::{
    ArchiveDedup, AskTell, Event, Individual, Order, Outcome, ProblemSpec, Random, Ranked, Report,
    Result, Snapshot, Solver, error,
};
use std::collections::HashSet;

pub(crate) struct Update {
    population: Vec<Individual>,
    archive: Vec<Individual>,
    full_archive: Option<Vec<Individual>>,
    infeasible: Vec<Individual>,
    snapshot: Snapshot,
}

fn rank(spec: &ProblemSpec, pool: &mut [Individual]) -> Result<Vec<Ranked>> {
    let entries = pool
        .iter()
        .enumerate()
        .map(|(i, p)| (i, p.values.as_ref()))
        .collect::<Vec<_>>();
    let order = spec.rank(&entries)?;
    for row in &order {
        let item = &mut pool[row.row];
        item.cv = row.cv;
        item.rank = row.rank;
        item.crowding = row.crowding;
    }
    Ok(order)
}

impl Update {
    pub(crate) fn prepare<'a, S: Solver>(
        session: &AskTell<S>,
        batch: impl Iterator<Item = (&'a Event, &'a crate::Evaluation)>,
        limit: usize,
        solver: &mut S,
        rng: &mut Random,
    ) -> Result<Self> {
        let spec = session.spec();
        let report = session.report();
        let config = &session.config;
        let previous = report.population.len();
        let mut pool = Vec::with_capacity(previous + batch.size_hint().0);
        pool.extend_from_slice(&report.population);
        for (event, evaluation) in batch {
            if let Outcome::Valid(values) = &evaluation.outcome {
                pool.push(Individual {
                    candidate: event.candidate.clone(),
                    values: values.clone(),
                    cv: 0.,
                    rank: None,
                    crowding: None,
                });
            }
        }
        let (order, indices) = if limit == 0 {
            // 非种群搜索只需本批的可行性诊断与跨批档案，不为联合池计算层级。
            for item in &mut pool[previous..] {
                item.cv = spec.violation(&item.values)?;
            }
            (Vec::new(), Vec::new())
        } else {
            let order = rank(spec, &mut pool)?;
            let indices = solver.survive(spec, &pool, &order, limit.min(pool.len()), rng)?;
            (order, indices)
        };
        let limit = limit.min(pool.len());
        let mut seen = HashSet::new();
        if indices.len() != limit || indices.iter().any(|&i| i >= pool.len() || !seen.insert(i)) {
            return Err(error(
                "invalid_survival",
                "survivors",
                "幸存者数量、索引或唯一性不符合约定",
            ));
        }
        let mut population = indices
            .into_iter()
            .map(|i| pool[i].clone())
            .collect::<Vec<_>>();
        // 自定义选择可能丢弃更优层。只有这时才重排幸存者的层号，保留亲本选择用的联合池拥挤距离。
        if let Some(last) = population.iter().filter_map(|p| p.rank).max()
            && order
                .iter()
                .any(|r| r.rank.is_some_and(|n| n < last) && !seen.contains(&r.row))
        {
            let entries = population
                .iter()
                .enumerate()
                .map(|(i, p)| (i, p.values.as_ref()))
                .collect::<Vec<_>>();
            for row in spec.rank(&entries)? {
                population[row.row].rank = row.rank;
            }
        }
        let mut infeasible = report.infeasible.clone();
        let mut candidates = session.archive_front().to_vec();
        // 先按原始约束和目标支配关系筛选，再对同内容同目标去重；随机重评的更优结果不能被旧事件挡住。
        for item in &pool[previous..] {
            if item.cv > 0. {
                if config.infeasible_capacity > 0 {
                    infeasible.push(item.clone());
                }
                continue;
            }
            if candidates.iter().any(|other| {
                let same = item.values.f == other.values.f
                    && (spec.objectives.len() == 1
                        || match config.archive_dedup {
                            ArchiveDedup::None => false,
                            ArchiveDedup::Objectives => true,
                            ArchiveDedup::InputAndObjectives => {
                                item.candidate.content == other.candidate.content
                            }
                        });
                same || spec.dominance(&other.values, &item.values).is_lt()
            }) {
                continue;
            }
            candidates.retain(|other| !spec.dominance(&item.values, &other.values).is_lt());
            candidates.push(item.clone());
        }
        infeasible.sort_by(|a, b| a.cv.total_cmp(&b.cv));
        infeasible.truncate(config.infeasible_capacity);
        let before = candidates.len();
        rank(spec, &mut candidates)?;
        let (archive, full_archive) =
            if let Some(cap) = config.archive_capacity.filter(|&n| n < before) {
                let event_key = |p: &Individual| (p.candidate.id.batch, p.candidate.id.row);
                let mut indices = (0..before).collect::<Vec<_>>();
                indices.sort_unstable_by(|&i, &j| {
                    let (a, b) = (&candidates[i], &candidates[j]);
                    b.crowding.partial_cmp(&a.crowding).unwrap().then_with(|| {
                        match config.archive_tie {
                            Order::Earlier => event_key(a).cmp(&event_key(b)),
                            Order::Later => event_key(b).cmp(&event_key(a)),
                        }
                    })
                });
                let representatives = indices[..cap]
                    .iter()
                    .map(|&i| candidates[i].clone())
                    .collect();
                (representatives, Some(candidates))
            } else {
                (candidates, None)
            };
        // 稳态算法每次可能只评价一行，却要保存完整种群的事件身份。
        let snapshot_permit = session
            .context()
            .reserve(size_of::<Snapshot>() + population.len() * size_of::<crate::EventId>())?;
        let snapshot = Snapshot {
            survivors: population.iter().map(|p| p.candidate.id).collect(),
            archive_before: before,
            archive_after: archive.len(),
            _permit: Some(snapshot_permit),
        };
        Ok(Self {
            population,
            archive,
            full_archive,
            infeasible,
            snapshot,
        })
    }
    pub(crate) fn publish(self, report: &mut Report) -> Option<Vec<Individual>> {
        let same = report
            .archive
            .iter()
            .map(|p| p.candidate.id)
            .eq(self.archive.iter().map(|p| p.candidate.id));
        report.stagnant_generations = if same {
            report.stagnant_generations + 1
        } else {
            0
        };
        report.population = self.population;
        report.archive = self.archive;
        report.infeasible = self.infeasible;
        report.snapshots.push(self.snapshot);
        self.full_archive
    }
}
