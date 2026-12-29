use crate::invalid;
use its_core::Error;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fmt::Write;

/// 原列按原顺序保留，差分列另行追加。损失行数包括内部缺失导致的无效结果。
#[derive(Debug, PartialEq, Serialize)]
pub struct DifferenceInfo {
    pub original_column: String,
    pub differenced_column: String,
    pub difference_order: usize,
    pub seasonal_difference: bool,
    pub seasonal_periods: Option<usize>,
    pub original_length: usize,
    pub differenced_length: usize,
    pub lost_observations: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Difference {
    levels: VecDeque<Option<f64>>,
    seasonal: VecDeque<Option<f64>>,
    rows: usize,
    valid: usize,
}

pub(super) fn lag(period: Option<usize>) -> usize {
    match period {
        Some(n) if n > 1 => n,
        _ => 0,
    }
}

fn subtract(a: Option<f64>, b: Option<f64>) -> Result<Option<f64>, Error> {
    let value = a.zip(b).map(|(x, y)| x - y);
    // 两个有限数相减只可能溢出为无穷；NaN 来自清洗步骤的浮点缺失。
    if value.is_some_and(f64::is_infinite) {
        return Err(invalid("difference", "差分结果溢出"));
    }
    Ok(value)
}

impl Difference {
    pub(super) fn matches(&self, order: usize, period: Option<usize>) -> bool {
        let ready = self.rows.saturating_sub(order);
        period != Some(0)
            && self.levels.len() == self.rows.min(order)
            && self.seasonal.len() == ready.min(lag(period))
            && self.valid <= ready.saturating_sub(lag(period))
            && self
                .levels
                .iter()
                .chain(&self.seasonal)
                .flatten()
                .all(|v| v.is_finite())
    }

    pub(super) fn update(
        &mut self,
        mut value: Option<f64>,
        order: usize,
        period: Option<usize>,
    ) -> Result<Option<f64>, Error> {
        let rows = self
            .rows
            .checked_add(1)
            .ok_or_else(|| invalid("rows", "行数溢出"))?;
        let previous = self.levels.len();
        // 将各阶本行输入追加在上一行之后。所有差值都有效时才移除旧行，溢出不改变历史。
        let result = (|| {
            for i in 0..previous {
                self.levels.push_back(value);
                value = subtract(value, self.levels[i])?;
            }
            if previous < order {
                self.levels.push_back(value);
                return Ok(None);
            }
            let lag = lag(period);
            if lag == 0 {
                return Ok(value);
            }
            // 季节窗口以采样行计数，空值也占一个位置，不能提前压缩。
            let output = if self.seasonal.len() == lag {
                let diff = subtract(value, self.seasonal[0])?;
                self.seasonal.pop_front();
                diff
            } else {
                None
            };
            self.seasonal.push_back(value);
            Ok(output)
        })();
        if result.is_err() {
            self.levels.truncate(previous);
        } else {
            self.levels.drain(..previous);
            self.rows = rows;
            self.valid += usize::from(matches!(result, Ok(Some(_))));
        }
        result
    }

    pub(super) fn info(&self, column: &str, order: usize, period: Option<usize>) -> DifferenceInfo {
        let mut name = format!("{column}_diff_{order}");
        if let Some(n) = period {
            write!(name, "_seasonal_{n}").expect("写入字符串不会失败");
        }
        DifferenceInfo {
            original_column: column.into(),
            differenced_column: name,
            difference_order: order,
            seasonal_difference: period.is_some(),
            seasonal_periods: period,
            original_length: self.rows,
            differenced_length: self.valid,
            lost_observations: self.rows - self.valid,
        }
    }
}
