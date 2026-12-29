use crate::{
    ArchiveDedup, AskTell, Candidate, Event, Individual, Order, Outcome, ProblemSpec, Random,
    Ranked, Report, Result, SharedRows, Snapshot, Solver, error,
};
use its_core::MemoryPermit;
use std::collections::HashSet;

pub(crate) struct Update {
    population: SharedRows<Individual>,
    archive: SharedRows<Individual>,
    full_archive: Option<SharedRows<Individual>>,
    infeasible: SharedRows<Individual>,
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
    pub(crate) fn reserve<S: Solver>(
        session: &AskTell<S>,
        count: usize,
        limit: usize,
    ) -> Result<MemoryPermit> {
        let report = session.report();
        let rows = count + report.population.len() + session.archive_front().len();
        // 联合池、幸存者、完整前沿和代表集可能同时存在。无种群时诊断集仍跨批累积。
        let search = rows.saturating_mul(
            4 * size_of::<Individual>() + 2 * size_of::<Ranked>() + size_of::<Candidate>(),
        );
        let diagnostics = report
            .infeasible
            .len()
            .saturating_mul(size_of::<Individual>() + size_of::<&Individual>());
        let survivors = limit.min(count + report.population.len());
        let snapshot =
            size_of::<crate::History<crate::EventId>>() + survivors * size_of::<crate::EventId>();
        session
            .context()
            .reserve(search.saturating_add(diagnostics).saturating_add(snapshot))
    }

    pub(crate) fn prepare<'a, S: Solver>(
        session: &AskTell<S>,
        batch: impl Iterator<Item = (&'a Event, &'a crate::Evaluation)>,
        limit: usize,
        solver: &mut S,
        rng: &mut Random,
        workspace: &mut MemoryPermit,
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
        let added = &pool[previous..];
        let invalid = added.iter().filter(|p| p.cv > 0.).count();
        let infeasible = if invalid == 0 || config.infeasible_capacity == 0 {
            report.infeasible.clone()
        } else {
            // 只排序引用，按发出顺序打破平局。截断后只复制要发布的行。
            let mut rows = Vec::with_capacity(report.infeasible.len() + invalid);
            rows.extend(&report.infeasible);
            rows.extend(added.iter().filter(|p| p.cv > 0.));
            rows.sort_unstable_by(|a, b| {
                let key = |p: &Individual| (p.candidate.id.batch, p.candidate.id.row);
                a.cv.total_cmp(&b.cv).then_with(|| key(a).cmp(&key(b)))
            });
            rows.truncate(config.infeasible_capacity);
            SharedRows::retain(rows.into_iter().cloned().collect(), workspace)?
        };
        let old = session.archive_front();
        let mut candidates = Vec::with_capacity(old.len() + (added.len() - invalid));
        candidates.extend_from_slice(old);
        // 先按原始约束和目标支配关系筛选，再对同内容同目标去重；随机重评的更优结果不能被旧事件挡住。
        for item in added.iter().filter(|p| p.cv == 0.) {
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
        let snapshot = Snapshot {
            survivors: SharedRows::retain(
                population.iter().map(|p| p.candidate.id).collect(),
                workspace,
            )?,
            archive_before: before,
            archive_after: archive.len(),
        };
        Ok(Self {
            population: SharedRows::retain(population, workspace)?,
            archive: SharedRows::retain(archive, workspace)?,
            full_archive: full_archive
                .map(|v| SharedRows::retain(v, workspace))
                .transpose()?,
            infeasible,
            snapshot,
        })
    }
    pub(crate) fn publish(self, report: &mut Report) -> Option<SharedRows<Individual>> {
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
