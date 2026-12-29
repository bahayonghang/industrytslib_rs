use crate::invalid;
use its_core::{Error, RunContext};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Direction {
    Both,
    Forward,
    Backward,
}

/// 入口决定是否接收 NaN；两个前填入口共享相同的连续缺口计数规则。
pub(crate) fn forward(
    last: &mut Option<f64>,
    filled: &mut usize,
    limit: Option<usize>,
    value: Option<f64>,
) -> Option<f64> {
    if value.is_some() {
        *last = value;
        *filled = 0;
        value
    } else if last.is_none() || limit.is_some_and(|n| *filled >= n) {
        None
    } else {
        if limit.is_some() {
            *filled += 1;
        }
        *last
    }
}

pub(crate) fn validate_threshold(threshold: f64) -> Result<(), Error> {
    if !(0.0..=1.0).contains(&threshold) {
        return Err(invalid("missing_threshold", "缺失比例必须在 [0,1] 内"));
    }
    Ok(())
}

pub(crate) fn eligible(values: &[Option<f64>], threshold: f64) -> bool {
    // 上游缺失比例使用 null_count，不把浮点 NaN 计入分子。
    threshold == 1.
        || values.iter().filter(|x| x.is_none()).count() as f64 / values.len() as f64 <= threshold
}

pub(crate) fn axis(trend: bool, times: Option<&[i64]>) -> Result<Option<&[i64]>, Error> {
    if !trend {
        return Ok(None);
    }
    let times = times.ok_or_else(|| invalid("times", "按时间插值必须提供时间坐标"))?;
    if times.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(invalid("times", "插值时间坐标必须严格递增"));
    }
    Ok(Some(times))
}

// 先用整数消去时间原点。必须能精确还原每个偏移量，不能把相邻时刻并成一个点。
pub(crate) fn offset(time: i64, origin: i64) -> Result<f64, Error> {
    let ticks = i128::from(time) - i128::from(origin);
    let value = ticks as f64;
    if value as i128 != ticks {
        return Err(invalid("times", "时间偏移量超出插值坐标的精确表示范围"));
    }
    Ok(value)
}

pub(crate) fn linear(
    ctx: &RunContext,
    values: &mut [Option<f64>],
    times: Option<&[i64]>,
    direction: Direction,
    limit: Option<usize>,
    filled: &mut [bool],
) -> Result<(), Error> {
    let known = |v: &Option<f64>| v.is_some_and(|x| times.is_none() || x.is_finite());
    let first = values.iter().position(known);
    let last = values.iter().rposition(known);
    if times.is_some() && first == last {
        return Ok(());
    }
    // 时间插值的方向只决定区间外填充值，内部仍读取右锚点。
    let edge = match direction {
        Direction::Both => None,
        Direction::Forward => last.and_then(|i| values[i]),
        Direction::Backward => first.and_then(|i| values[i]),
    };
    let mut start = 0;
    while start < values.len() {
        if start.is_multiple_of(1024) {
            ctx.check()?;
        }
        if known(&values[start]) {
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end < values.len() && !known(&values[end]) {
            if end.is_multiple_of(1024) {
                ctx.check()?;
            }
            end += 1;
        }
        let left = start.checked_sub(1).and_then(|i| values[i]);
        let right = values.get(end).copied().flatten();
        for i in start..end {
            if i.is_multiple_of(1024) {
                ctx.check()?;
            }
            let value = match (times, direction, left, right) {
                _ if limit.is_some_and(|n| i - start >= n) => None,
                (None, Direction::Forward, _, _) => left,
                (None, Direction::Backward, _, _) => right,
                (_, _, Some(a), Some(b)) => {
                    let distance = |j: usize| match times {
                        Some(t) => offset(t[j], t[start - 1]),
                        None => Ok((j + 1 - start) as f64),
                    };
                    Some(crate::rolling::interpolate(
                        a,
                        b,
                        distance(i)? / distance(end)?,
                    ))
                }
                (Some(_), _, _, _) => edge,
                _ => None,
            };
            filled[i] |= value.is_some_and(f64::is_finite);
            // NumPy 路径会把包括未填边界在内的 null 转成 NaN。
            values[i] = if times.is_some() || limit.is_some() {
                Some(value.unwrap_or(f64::NAN))
            } else {
                value
            };
        }
        start = end;
    }
    Ok(())
}
