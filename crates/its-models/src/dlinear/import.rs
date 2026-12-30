//! 先校验配置，再按同一份投影布局检查外部参数和构造模型。

use std::collections::HashSet;
use std::fmt::Write;
use std::sync::Arc;

use its_core::{Error, RunContext};

use super::{Config, DLinear, ID, KEY_CAPACITY, Named, SEASONAL, TREND, workspace};

/// 持有已验证的配置，不复制通道名，也不允许在导入参数前修改配置。
pub struct ImportPlan(Config);

impl Config {
    /// 只检查时间轴，可在取得通道和投影权重前调用。
    pub fn valid_window(&self) -> bool {
        self.seq_len != 0 && self.pred_len != 0 && !self.moving_avg.is_multiple_of(2)
    }

    fn valid_channels(&self) -> bool {
        let mut names = HashSet::with_capacity(self.channels.len());
        !self.channels.is_empty()
            && self
                .channels
                .iter()
                .all(|name| !name.trim().is_empty() && names.insert(name))
    }

    pub(super) fn validate(&self) -> candle_core::Result<()> {
        if !self.valid_window() || !self.valid_channels() {
            candle_core::bail!("历史和预测长度须为正，窗口须为正奇数，通道名不能为空或重复")
        }
        Ok(())
    }

    pub(super) fn check_channels(&self, ctx: &RunContext) -> Result<bool, Error> {
        let _scratch = ctx.reserve(workspace::channel_bytes(self)?)?;
        Ok(self.valid_channels())
    }

    /// 去重表只在预检期间持有许可，导入权重时不再同时收费。
    pub fn prepare(self, ctx: &RunContext) -> Result<ImportPlan, Error> {
        if !self.valid_window() || !self.check_channels(ctx)? {
            return Err(Error::new(
                "invalid_model",
                "weights",
                ID,
                "历史和预测长度须为正，窗口须为正奇数，通道名不能为空或重复",
            ));
        }
        Ok(ImportPlan(self))
    }

    pub(super) fn groups(&self) -> usize {
        if self.individual {
            self.channels.len()
        } else {
            1
        }
    }

    // 按分支、通道生成一对投影参数。所有查找共用一个键缓冲，顺序不依赖输入映射。
    pub(super) fn projections<T, E>(
        &self,
        mut read: impl FnMut(&str, &[usize]) -> Result<T, E>,
    ) -> impl Iterator<Item = Result<(usize, T, T), E>> {
        let mut name = String::with_capacity(KEY_CAPACITY);
        let groups = self.groups();
        [SEASONAL, TREND]
            .into_iter()
            .enumerate()
            .flat_map(move |(branch, prefix)| (0..groups).map(move |i| (branch, prefix, i)))
            .map(move |(branch, prefix, i)| {
                name.clear();
                name.push_str(prefix);
                if self.individual {
                    write!(name, ".{i}").unwrap();
                }
                let base = name.len();
                name.push_str(".weight");
                let weight = read(&name, &[self.pred_len, self.seq_len])?;
                name.truncate(base);
                name.push_str(".bias");
                let bias = read(&name, &[self.pred_len])?;
                Ok((branch, weight, bias))
            })
    }
}

impl ImportPlan {
    pub fn config(&self) -> &Config {
        &self.0
    }

    pub fn parameter_count(&self) -> usize {
        4 * self.0.groups()
    }

    /// 在复制前核对整张参数表。复用尚未填充的映射许可存放临时键。
    pub fn check_shapes<E>(
        &self,
        check: impl FnMut(&str, &[usize]) -> Result<(), E>,
    ) -> Result<(), E> {
        for pair in self.0.projections(check) {
            pair?;
        }
        Ok(())
    }

    /// 只信任计划中的配置，仍以交付的张量核对名称、维度和数值。
    pub fn import(self, parameters: Named) -> candle_core::Result<DLinear> {
        DLinear::build(Arc::new(self.0), parameters)
    }
}
