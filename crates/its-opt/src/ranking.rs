use crate::{Point, ProblemSpec, Result, Values, error};
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ranked {
    pub row: usize,
    pub cv: f64,
    /// 不可行样本不参与非支配分层，也不赋拥挤距离。
    pub rank: Option<usize>,
    pub crowding: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selection {
    Balanced,
    Energy,
}

// 有限目标可能跨越整个浮点范围，先缩放再做差以免极差溢出。
fn fraction(a: f64, b: f64, low: f64, high: f64) -> f64 {
    if low == high {
        0.
    } else if (high - low).is_finite() {
        (b - a) / (high - low)
    } else {
        (b / 2. - a / 2.) / (high / 2. - low / 2.)
    }
}

impl ProblemSpec {
    /// 固定初代保留首个相同输入的行号，不为被剔除的提议创建评价事件。
    pub fn rank_fixed(&self, x: &[Point], values: &[Values]) -> Result<Vec<Ranked>> {
        self.validate()?;
        if x.len() != values.len() || x.is_empty() {
            return Err(error("shape", "X", "种群不能为空且应与评价逐行对应"));
        }
        for point in x {
            self.validate_point(point)?;
        }
        self.rank_unique(values, |i| x[..i].contains(&x[i]))
    }

    /// 直接借用按行连续的实数矩阵，避免另建混合编码副本。
    pub fn rank_continuous(&self, x: &[f64], values: &[Values]) -> Result<Vec<Ranked>> {
        self.validate()?;
        let width = self.variables.len();
        if values.is_empty() || values.len().checked_mul(width) != Some(x.len()) {
            return Err(error("shape", "X", "实数矩阵行列数与评价不符"));
        }
        for (column, variable) in self.variables.iter().enumerate() {
            let crate::Domain::Real { min, max } = variable.domain else {
                return Err(error("domain", &variable.name, "连续矩阵只接受实数变量"));
            };
            if x[column..]
                .iter()
                .step_by(width)
                .any(|v| !(min..=max).contains(v))
            {
                return Err(error(
                    "invalid_point",
                    &variable.name,
                    "实数变量越界或非有限",
                ));
            }
        }
        self.rank_unique(values, |i| {
            let (prefix, rest) = x.split_at(i * width);
            prefix.chunks_exact(width).any(|row| row == &rest[..width])
        })
    }

    fn rank_unique(
        &self,
        values: &[Values],
        duplicate: impl Fn(usize) -> bool,
    ) -> Result<Vec<Ranked>> {
        let mut unique = Vec::with_capacity(values.len());
        for (i, v) in values.iter().enumerate() {
            if duplicate(i) {
                self.violation(v)?;
            } else {
                unique.push((i, v));
            }
        }
        self.rank(&unique)
    }

    pub(crate) fn dominance(&self, a: &Values, b: &Values) -> Ordering {
        let (mut better, mut worse) = (false, false);
        for ((objective, &left), &right) in self.objectives.iter().zip(&a.f).zip(&b.f) {
            let (x, y) = (
                objective.direction.loss(left),
                objective.direction.loss(right),
            );
            better |= x < y;
            worse |= x > y;
            if better && worse {
                return Ordering::Equal;
            }
        }
        worse.cmp(&better)
    }

    pub(crate) fn rank(&self, entries: &[(usize, &Values)]) -> Result<Vec<Ranked>> {
        let mut feasible = Vec::new();
        let mut blocked = Vec::new();
        for (i, &(row, v)) in entries.iter().enumerate() {
            let cv = self.violation(v)?;
            if cv == 0. {
                feasible.push(i);
            } else {
                blocked.push(Ranked {
                    row,
                    cv,
                    rank: None,
                    crowding: None,
                });
            }
        }
        let loss = |i: usize, col: usize| self.objectives[col].direction.loss(entries[i].1.f[col]);
        // 字典序保证支配者已定层。只保留每行层号，避免分配平方大小的支配矩阵。
        feasible.sort_by(|&a, &b| {
            for col in 0..self.objectives.len() {
                let order = loss(a, col).partial_cmp(&loss(b, col)).unwrap();
                if !order.is_eq() {
                    return order;
                }
            }
            Ordering::Equal
        });
        let mut ranks = vec![0; entries.len()];
        for (pos, &i) in feasible.iter().enumerate() {
            for &j in &feasible[..pos] {
                if ranks[j] >= ranks[i] && self.dominance(entries[j].1, entries[i].1).is_lt() {
                    ranks[i] = ranks[j] + 1;
                }
            }
        }
        feasible.sort_unstable_by_key(|&i| (ranks[i], i));
        let mut distances = vec![0.; entries.len()];
        let mut sorted = Vec::new();
        let mut rows = Vec::with_capacity(entries.len());
        for front in feasible.chunk_by(|&a, &b| ranks[a] == ranks[b]) {
            if front.len() <= 2 {
                for &i in front {
                    distances[i] = f64::INFINITY;
                }
            } else {
                for col in 0..self.objectives.len() {
                    sorted.clear();
                    sorted.extend_from_slice(front);
                    sorted.sort_by(|&a, &b| loss(a, col).partial_cmp(&loss(b, col)).unwrap());
                    let (first, last) = (sorted[0], sorted[front.len() - 1]);
                    let (low, high) = (loss(first, col), loss(last, col));
                    if low == high {
                        continue;
                    }
                    distances[first] = f64::INFINITY;
                    distances[last] = f64::INFINITY;
                    for group in sorted.windows(3) {
                        distances[group[1]] +=
                            fraction(loss(group[0], col), loss(group[2], col), low, high);
                    }
                }
            }
            rows.extend(front.iter().map(|&i| Ranked {
                row: entries[i].0,
                cv: 0.,
                rank: Some(ranks[i]),
                crowding: Some(distances[i] / self.objectives.len() as f64),
            }));
        }
        blocked.sort_by(|a, b| a.cv.total_cmp(&b.cv));
        rows.extend(blocked);
        Ok(rows)
    }

    /// 选解只返回传入前沿内的原序号，绝不重排或改写档案。
    pub fn select(&self, front: &[&Values], mode: Selection) -> Result<usize> {
        self.validate()?;
        for row in front {
            if self.violation(row)? != 0. {
                return Err(error("infeasible", "front", "不能在不可行行中选解"));
            }
        }
        if front.is_empty() {
            return Err(error("no_solution", "front", "可行前沿为空"));
        }
        let weights: &[f64] = match (mode, self.objectives.len()) {
            (Selection::Energy, _) => {
                let loss = |i: usize| self.objectives[0].direction.loss(front[i].f[0]);
                return Ok((0..front.len())
                    .min_by(|&i, &j| loss(i).partial_cmp(&loss(j)).unwrap())
                    .unwrap());
            }
            (Selection::Balanced, 2) => &[0.5, 0.5],
            (Selection::Balanced, 3) => &[0.3, 0.3, 0.4],
            _ => return Err(error("objectives", "front", "均衡选解需要两个或三个目标")),
        };
        let mut scores = vec![0_f64; front.len()];
        for (j, &weight) in weights.iter().enumerate() {
            let loss = |v: &Values| self.objectives[j].direction.loss(v.f[j]);
            let (low, high) = front
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                    (lo.min(loss(v)), hi.max(loss(v)))
                });
            for (score, row) in scores.iter_mut().zip(front) {
                *score = score.max(weight * fraction(low, loss(row), low, high));
            }
        }
        Ok((0..scores.len())
            .min_by(|&i, &j| scores[i].total_cmp(&scores[j]))
            .unwrap())
    }
}

/// 只重排切入容量边界的那一层，距离并列时后行优先，完整层仍按原序。
pub fn survivors(order: &[Ranked], capacity: usize) -> Vec<Ranked> {
    let mut selected = Vec::with_capacity(capacity.min(order.len()));
    for layer in order.chunk_by(|a, b| a.rank == b.rank) {
        let start = selected.len();
        if start == capacity {
            break;
        }
        selected.extend_from_slice(layer);
        if selected.len() > capacity {
            if layer[0].rank.is_some() {
                selected[start..].reverse();
                selected[start..].sort_by(|a, b| b.crowding.partial_cmp(&a.crowding).unwrap());
            }
            selected.truncate(capacity);
            break;
        }
    }
    selected
}
