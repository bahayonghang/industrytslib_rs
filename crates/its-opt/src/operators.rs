use crate::*;
use std::num::NonZeroU64;

fn validate_draw(x: f64, lo: f64, hi: f64, eta: f64, u: f64) -> Result<()> {
    if !(lo..=hi).contains(&x)
        || !(hi - lo).is_finite()
        || !(0.0..=1.).contains(&u)
        || !eta.is_finite()
        || eta <= 0.
    {
        Err(error(
            "operator_domain",
            "variation",
            "交叉或变异的输入、边界、分布参数或概率非法",
        ))
    } else {
        Ok(())
    }
}

/// 有界模拟二进制交叉。左右子代共享同一个分位数，按各自边界分别截断分布。
pub fn sbx(a: f64, b: f64, lo: f64, hi: f64, eta: f64, u: f64) -> Result<(f64, f64)> {
    validate_draw(a, lo, hi, eta, u)?;
    validate_draw(b, lo, hi, eta, u)?;
    let (x, y) = (a.min(b), a.max(b));
    let span = y - x;
    if span <= 1e-14 {
        return Ok((a, b));
    }
    let half = span / 2.;
    let mid = x + half;
    let extent = |space: f64| {
        if u == 1. {
            return half + space;
        }
        let alpha = 2. - (1. + space / half).powf(-eta - 1.);
        let p = u * alpha;
        half * if p <= 1. { p } else { 1. / (2. - p) }.powf(1. / (eta + 1.))
    };
    Ok((
        (mid - extent(x - lo)).max(lo),
        (mid + extent(hi - y)).min(hi),
    ))
}

/// 多项式变异使用当前点到两侧边界的距离，不在无界扰动后简单裁剪。
pub fn polynomial(x: f64, lo: f64, hi: f64, eta: f64, u: f64) -> Result<f64> {
    validate_draw(x, lo, hi, eta, u)?;
    if lo == hi {
        return Ok(lo);
    }
    let range = hi - lo;
    let (q, available, sign) = if u <= 0.5 {
        (2. * u, (x - lo) / range, -1.)
    } else {
        (2. * (1. - u), (hi - x) / range, 1.)
    };
    let power = eta + 1.;
    let scale = (q + (1. - q) * (1. - available).max(0.).powf(power)).powf(1. / power);
    Ok((x + sign * (1. - scale) * range).clamp(lo, hi))
}

/// 二元锦标赛：不可行时先比违规量，可行时先比直接支配，再比拥挤距离。
pub fn tournament(
    spec: &ProblemSpec,
    population: &[Individual],
    a: usize,
    b: usize,
    tie_second: bool,
) -> Result<usize> {
    let (Some(left), Some(right)) = (population.get(a), population.get(b)) else {
        return Err(error("parent", "population", "亲本索引越界"));
    };
    let order = if left.cv > 0. || right.cv > 0. {
        left.cv.total_cmp(&right.cv)
    } else {
        spec.dominance(&left.values, &right.values)
            .then_with(|| right.crowding.partial_cmp(&left.crowding).unwrap())
    };
    Ok(if order.is_gt() || order.is_eq() && tie_second {
        b
    } else {
        a
    })
}

fn index(rng: &mut Random, count: usize) -> usize {
    rng.below(NonZeroU64::new(count as u64).unwrap()) as usize
}
fn sample(domain: &Domain, rng: &mut Random) -> Gene {
    match domain {
        Domain::Real { min, max } => Gene::Real((min + (max - min) * rng.unit()).clamp(*min, *max)),
        Domain::Integer { min, max, step } => {
            // i64 全范围含 2^64 个点，此时直接使用随机字，不把整数转为浮点。
            let last = max.abs_diff(*min) / step;
            let offset = match NonZeroU64::new(last.wrapping_add(1)) {
                Some(n) => rng.below(n),
                None => rng.next_u64(),
            };
            Gene::Integer(min.wrapping_add_unsigned(offset * step))
        }
        Domain::Binary => Gene::Binary(rng.unit() < 0.5),
        Domain::Choice(dictionary) => Gene::Choice(index(rng, dictionary.len())),
    }
}
fn independent(spec: &ProblemSpec, count: usize, rng: &mut Random) -> Result<Vec<Point>> {
    Ok((0..count)
        .map(|_| {
            spec.variables
                .iter()
                .map(|v| sample(&v.domain, rng))
                .collect()
        })
        .collect())
}

/// 每列独立洗牌，在每层内均匀抽样。该算子仅声明连续域。
pub fn latin_hypercube(spec: &ProblemSpec, count: usize, rng: &mut Random) -> Result<Vec<Point>> {
    let mut rows: Vec<_> = (0..count)
        .map(|_| Vec::with_capacity(spec.variables.len()))
        .collect();
    let mut strata: Vec<_> = (0..count).collect();
    for column in &spec.variables {
        let Domain::Real { min, max } = column.domain else {
            return Err(error("domain", "sampling", "拉丁超立方采样只支持连续域"));
        };
        for i in (1..count).rev() {
            strata.swap(i, index(rng, i + 1));
        }
        for (row, &k) in rows.iter_mut().zip(&strata) {
            row.push(Gene::Real(
                (min + (max - min) * ((k as f64 + rng.unit()) / count as f64)).clamp(min, max),
            ));
        }
    }
    Ok(rows)
}

fn parents(spec: &ProblemSpec, pop: &[Individual], rng: &mut Random) -> Result<[usize; 2]> {
    let mut one = || {
        let a = index(rng, pop.len());
        let b = if pop.len() == 1 {
            a
        } else {
            (a + 1 + index(rng, pop.len() - 1)) % pop.len()
        };
        tournament(spec, pop, a, b, rng.unit() < 0.5)
    };
    Ok([one()?, one()?])
}
fn cross(spec: &ProblemSpec, children: &mut [Point; 2], eta: f64, rng: &mut Random) -> Result<()> {
    let [left, right] = children;
    for ((a, b), v) in left.iter_mut().zip(right).zip(&spec.variables) {
        if rng.unit() >= 0.5 {
            continue;
        }
        if let (Gene::Real(x), Gene::Real(y), Domain::Real { min, max }) = (*a, *b, &v.domain) {
            let (lo, hi) = sbx(x, y, *min, *max, eta, rng.unit())?;
            (*a, *b) = if rng.unit() < 0.5 {
                (Gene::Real(lo), Gene::Real(hi))
            } else {
                (Gene::Real(hi), Gene::Real(lo))
            };
        } else {
            std::mem::swap(a, b);
        }
    }
    Ok(())
}
fn mutate(spec: &ProblemSpec, point: &mut [Gene], eta: f64, rng: &mut Random) -> Result<()> {
    let probability = (1. / point.len() as f64).min(0.5);
    for (value, v) in point.iter_mut().zip(&spec.variables) {
        if rng.unit() >= probability {
            continue;
        }
        *value = match (*value, &v.domain) {
            (Gene::Real(x), Domain::Real { min, max }) => {
                Gene::Real(polynomial(x, *min, *max, eta, rng.unit())?)
            }
            (Gene::Binary(x), Domain::Binary) => Gene::Binary(!x),
            _ => sample(&v.domain, rng),
        };
    }
    Ok(())
}
fn repair(spec: &ProblemSpec, x: &[Gene]) -> Result<Option<Point>> {
    if x.len() != spec.variables.len() {
        return Err(error("shape", "X", "待修复提议的列数不符"));
    }
    let mut changed = None;
    for (i, (gene, column)) in x.iter().zip(&spec.variables).enumerate() {
        let next = match (*gene, &column.domain) {
            (Gene::Real(v), Domain::Real { min, max }) if v.is_finite() => {
                Gene::Real(v.clamp(*min, *max))
            }
            (Gene::Integer(v), Domain::Integer { min, max, step }) => {
                let offset = v.clamp(*min, *max).abs_diff(*min);
                Gene::Integer(min.wrapping_add_unsigned(offset / step * step))
            }
            _ => *gene,
        };
        if next != *gene {
            changed.get_or_insert_with(|| x.to_vec())[i] = next;
        }
    }
    Ok(changed)
}

/// 插槽类型固定输入输出与亲子数量。算子使用所在会话的随机流，声明能处理的变量域。
#[derive(Clone, Copy)]
pub struct Operator<F> {
    pub id: &'static str,
    pub version: &'static str,
    pub accepts: fn(&Domain) -> bool,
    pub apply: F,
}
impl<F> Operator<F> {
    pub fn mixed(id: &'static str, version: &'static str, apply: F) -> Self {
        Self {
            id,
            version,
            accepts: |_| true,
            apply,
        }
    }
    pub(crate) fn validate(&self, spec: &ProblemSpec) -> Result<()> {
        if self.id.trim().is_empty()
            || self.version.trim().is_empty()
            || spec.variables.iter().any(|v| !(self.accepts)(&v.domain))
        {
            return Err(error(
                "operator_domain",
                self.id,
                "算子缺少版本标识或不支持问题域",
            ));
        }
        Ok(())
    }
}

pub type Sampling = fn(&ProblemSpec, usize, &mut Random) -> Result<Vec<Point>>;
pub type Parents = fn(&ProblemSpec, &[Individual], &mut Random) -> Result<[usize; 2]>;
pub type Crossover = fn(&ProblemSpec, &mut [Point; 2], f64, &mut Random) -> Result<()>;
pub type Mutation = fn(&ProblemSpec, &mut [Gene], f64, &mut Random) -> Result<()>;
pub type Repair = fn(&ProblemSpec, &[Gene]) -> Result<Option<Point>>;
pub type Duplicate = fn(&[Gene], &[Gene]) -> bool;
pub type Survival =
    fn(&ProblemSpec, &[Individual], &[Ranked], usize, &mut Random) -> Result<Vec<usize>>;

pub(crate) fn survivor_rows(order: &[Ranked], limit: usize) -> Vec<usize> {
    survivors(order, limit).into_iter().map(|r| r.row).collect()
}

#[derive(Clone, Copy)]
pub struct Operators {
    pub sampling: Operator<Sampling>,
    pub parents: Operator<Parents>,
    pub crossover: Operator<Crossover>,
    pub mutation: Operator<Mutation>,
    pub repair: Operator<Repair>,
    pub duplicate: Operator<Duplicate>,
    pub survival: Operator<Survival>,
}
impl Default for Operators {
    fn default() -> Self {
        Self {
            sampling: Operator::mixed("uniform", "1", independent),
            parents: Operator::mixed("tournament", "1", parents),
            crossover: Operator::mixed("bounded_sbx_uniform_discrete", "1", cross),
            mutation: Operator::mixed("polynomial_discrete", "1", mutate),
            repair: Operator::mixed("bounds_step", "1", repair),
            duplicate: Operator::mixed("exact", "1", |a, b| a == b),
            survival: Operator::mixed("rank_crowding", "1", |_, _, order, n, _| {
                Ok(survivor_rows(order, n))
            }),
        }
    }
}
impl Operator<Sampling> {
    pub fn latin() -> Self {
        Self {
            id: "latin_hypercube",
            version: "1",
            accepts: |d| matches!(d, Domain::Real { .. }),
            apply: latin_hypercube,
        }
    }
}
