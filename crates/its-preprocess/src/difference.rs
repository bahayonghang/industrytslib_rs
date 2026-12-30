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

impl DifferenceInfo {
    /// 生成差分列名。传入空前缀可在读取观测前按后缀检查整张表的列名冲突。
    pub fn column_name(column: &str, order: usize, period: Option<usize>) -> String {
        let mut name = format!("{column}_diff_{order}");
        if let Some(n) = period {
            write!(name, "_seasonal_{n}").expect("写入字符串不会失败");
        }
        name
    }
}

#[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Difference {
    levels: VecDeque<Option<f64>>,
    seasonal: VecDeque<Option<f64>>,
    rows: usize,
    valid: usize,
}

impl Clone for Difference {
    fn clone(&self) -> Self {
        Self {
            levels: crate::clone_window(&self.levels),
            seasonal: crate::clone_window(&self.seasonal),
            rows: self.rows,
            valid: self.valid,
        }
    }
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
    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    pub(super) fn storage(&self, rows: usize) -> Option<usize> {
        (self.rows == rows).then_some(
            (self.levels.capacity() + self.seasonal.capacity()) * size_of::<Option<f64>>(),
        )
    }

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

    // 各阶输入暂存在旧行之后；只有整行成功时才淘汰旧行和推进季节窗口。
    pub(super) fn prepare(
        &mut self,
        mut value: Option<f64>,
        order: usize,
        period: Option<usize>,
    ) -> Result<(Option<f64>, Option<f64>), Error> {
        self.rows
            .checked_add(1)
            .ok_or_else(|| invalid("rows", "行数溢出"))?;
        let previous = self.levels.len();
        let result = (|| {
            for i in 0..previous {
                self.levels.push_back(value);
                value = subtract(value, self.levels[i])?;
            }
            if previous < order {
                self.levels.push_back(value);
                return Ok((None, None));
            }
            let lag = lag(period);
            let output = if lag == 0 {
                value
            } else if self.seasonal.len() == lag {
                subtract(value, self.seasonal[0])?
            } else {
                None
            };
            Ok((output, value))
        })();
        result.inspect_err(|_| self.discard(order))
    }

    pub(super) fn discard(&mut self, order: usize) {
        self.levels.truncate(self.rows.min(order));
    }

    pub(super) fn commit(
        &mut self,
        order: usize,
        period: Option<usize>,
        seasonal: Option<f64>,
        valid: bool,
    ) {
        self.levels.drain(..self.rows.min(order));
        let lag = lag(period);
        // 季节窗口以采样行计数，空值也占一个位置，不能提前压缩。
        if self.rows >= order && lag > 0 {
            if self.seasonal.len() == lag {
                self.seasonal.pop_front();
            }
            self.seasonal.push_back(seasonal);
        }
        self.rows += 1;
        self.valid += usize::from(valid);
    }

    pub(super) fn info(&self, column: &str, order: usize, period: Option<usize>) -> DifferenceInfo {
        DifferenceInfo {
            original_column: column.into(),
            differenced_column: DifferenceInfo::column_name(column, order, period),
            difference_order: order,
            seasonal_difference: period.is_some(),
            seasonal_periods: period,
            original_length: self.rows,
            differenced_length: self.valid,
            lost_observations: self.rows - self.valid,
        }
    }
}
