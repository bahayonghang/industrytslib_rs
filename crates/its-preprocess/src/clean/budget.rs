use super::{CleanPlan, CleanStep, Stage};
use crate::{ColumnState, Detection, invalid};
use its_core::{Error, MemoryPermit, RunContext};

fn storage<T>(count: usize) -> usize {
    count.saturating_mul(size_of::<T>())
}

// 动态窗口的队列和已排序视图都按倍增后的容量预留。
fn growing(count: usize) -> usize {
    count
        .max(4)
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX)
}

fn reserve(ctx: &RunContext, bytes: usize) -> Result<MemoryPermit, Error> {
    if bytes > isize::MAX as usize {
        return Err(invalid("memory_bytes", "清洗工作区超出可寻址范围"));
    }
    ctx.reserve(bytes)
}

impl CleanStep {
    // 单步骤同时持有的额外堆空间。流式运行不知道段长，按配置的最大历史预留。
    fn scratch(&self, rows: usize) -> Result<usize, Error> {
        Ok(match self {
            Self::Causal(transform) => transform.requirements(rows)?.1 - size_of::<ColumnState>(),
            Self::Median { window_size, .. } | Self::Quantile { window_size, .. } => {
                let slots = growing(rows.min(*window_size));
                storage::<Option<f64>>(slots).saturating_add(storage::<f64>(slots))
            }
            Self::SavitzkyGolay {
                window_length,
                polyorder,
                ..
            } if *window_length <= rows => {
                // 正交基、中心权重和最长连续段。
                let basis = polyorder + 1;
                storage::<Vec<f64>>(basis)
                    .saturating_add(storage::<f64>(window_length.saturating_mul(basis + 1)))
                    .saturating_add(storage::<f64>(growing(rows)))
            }
            Self::Loess { .. } => storage::<Option<f64>>(rows),
            Self::GaussianKernel { .. } => {
                storage::<Option<f64>>(rows).saturating_add(storage::<f64>(growing(rows)))
            }
            Self::SmoothSpline { degree, .. } | Self::ImputeSpline { degree, .. } => {
                crate::spline::workspace(rows, *degree)?
            }
            Self::SavitzkyGolay { .. }
            | Self::Linear { .. }
            | Self::Iqr { .. }
            | Self::ZScore { .. } => 0,
        })
    }
}

impl CleanPlan {
    pub(super) fn reserve_stream(&self, ctx: &RunContext) -> Result<MemoryPermit, Error> {
        let mut bytes = storage::<Stage>(self.steps.len());
        for step in &self.steps {
            ctx.check()?;
            bytes = bytes.saturating_add(step.scratch(usize::MAX)?);
        }
        reserve(ctx, bytes)
    }

    pub(super) fn reserve_batch(
        &self,
        ctx: &RunContext,
        rows: usize,
        capacity: usize,
        times: Option<&[i64]>,
    ) -> Result<(MemoryPermit, usize), Error> {
        let mut scratch = 0;
        let mut detectors = 0;
        for step in &self.steps {
            ctx.check()?;
            scratch = scratch.max(step.scratch(rows)?);
            if matches!(step, CleanStep::Iqr { .. } | CleanStep::ZScore { .. }) {
                detectors += 1;
            }
        }
        let bytes = result_bytes(rows, capacity, detectors)
            .saturating_add(times.map_or(0, size_of_val))
            .saturating_add(scratch);
        Ok((reserve(ctx, bytes)?, detectors))
    }
}

// 原地变换保留输入容量；平滑重建列后按新容量转交许可。
pub(super) fn result_bytes(rows: usize, capacity: usize, detectors: usize) -> usize {
    let masks = storage::<bool>(rows);
    let detection = size_of::<Detection>()
        .saturating_add(masks)
        .saturating_add(storage::<f64>(rows));
    storage::<Option<f64>>(capacity)
        .saturating_add(masks.saturating_mul(2))
        .saturating_add(detection.saturating_mul(detectors))
}
