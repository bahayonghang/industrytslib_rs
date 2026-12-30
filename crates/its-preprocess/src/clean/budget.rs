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

fn checked(bytes: usize) -> Result<usize, Error> {
    if bytes > isize::MAX as usize {
        return Err(invalid("memory_bytes", "清洗工作区超出可寻址范围"));
    }
    Ok(bytes)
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

pub(super) struct BatchBudget {
    pub result: usize,
    pub scratch: usize,
    pub detectors: usize,
}

impl CleanPlan {
    pub(super) fn reserve_stream(&self, ctx: &RunContext) -> Result<MemoryPermit, Error> {
        let mut bytes = storage::<Stage>(self.steps.len());
        for step in &self.steps {
            ctx.check()?;
            bytes = bytes.saturating_add(step.scratch(usize::MAX)?);
        }
        ctx.reserve(checked(bytes)?)
    }

    /// 按输入恰好容纳整列的情况返回（含原列的结果空间，步骤暂存空间）。
    /// 依次处理多列时结果累加，暂存只取最大值；共享时间轴另计。
    pub fn batch_bytes(&self, ctx: &RunContext, rows: usize) -> Result<(usize, usize), Error> {
        let budget = self.batch_budget(ctx, rows, rows)?;
        Ok((budget.result, budget.scratch))
    }

    pub(super) fn batch_budget(
        &self,
        ctx: &RunContext,
        rows: usize,
        capacity: usize,
    ) -> Result<BatchBudget, Error> {
        let mut scratch = 0;
        let mut detectors = 0;
        for step in &self.steps {
            ctx.check()?;
            scratch = scratch.max(step.scratch(rows)?);
            if matches!(step, CleanStep::Iqr { .. } | CleanStep::ZScore { .. }) {
                detectors += 1;
            }
        }
        let result = result_bytes(rows, capacity, detectors);
        checked(result.saturating_add(scratch))?;
        Ok(BatchBudget {
            result,
            scratch,
            detectors,
        })
    }

    pub(super) fn reserve_batch(
        &self,
        ctx: &RunContext,
        rows: usize,
        capacity: usize,
        times: Option<&[i64]>,
        input: Option<MemoryPermit>,
    ) -> Result<(MemoryPermit, usize), Error> {
        let budget = self.batch_budget(ctx, rows, capacity)?;
        let bytes = budget.result + budget.scratch;
        let permit = match input {
            Some(permit) => ctx.resize(permit, bytes)?,
            None => ctx.reserve(checked(bytes.saturating_add(times.map_or(0, size_of_val)))?)?,
        };
        Ok((permit, budget.detectors))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Direction, Mode};

    #[test]
    fn batch_charges_the_axis_once_and_rejects_foreign_permits() {
        let plan = CleanPlan::new(
            Mode::Offline,
            vec![CleanStep::Linear {
                missing_threshold: 1.,
                consider_trend: true,
                limit_direction: Direction::Both,
                limit: None,
            }],
        )
        .unwrap();
        let times = [0_i64, 1, 3];
        let input = [Some(0.), None, Some(9.)];
        // 输入已占满配额也要先指出坐标问题，不能让工作区不足掩盖缺轴或乱序。
        let full = RunContext::new(size_of_val(&input), None);
        let permit = full.reserve(size_of_val(&input)).unwrap();
        let missing = plan
            .run_reserved(&full, None, input.to_vec(), permit)
            .unwrap_err();
        assert_eq!(
            (missing.code, missing.field.as_str()),
            ("invalid_preprocess", "times")
        );
        assert_eq!(full.used_bytes(), 0);
        let repeated = plan
            .run(&full, Some(&[0, 1, 1]), input.to_vec())
            .unwrap_err();
        assert_eq!(
            (repeated.code, repeated.field.as_str()),
            ("invalid_preprocess", "times")
        );
        let held = size_of_val(&input) + 2 * input.len() * size_of::<bool>();
        let bytes = held + size_of_val(&times);
        let short = RunContext::new(bytes - 1, None);
        assert_eq!(
            plan.run(&short, Some(&times), input.to_vec())
                .unwrap_err()
                .code,
            "resource_exhausted"
        );
        let ctx = RunContext::new(bytes, None);
        let direct = plan.run(&ctx, Some(&times), input.to_vec()).unwrap();
        assert_eq!(direct.values()[1], Some(3.));
        assert_eq!(ctx.used_bytes(), held);
        drop(direct);

        let axis = ctx.reserve(size_of_val(&times)).unwrap();
        let other = RunContext::new(bytes, None);
        let run = |column: &RunContext, time: &MemoryPermit| {
            let permit = column.reserve(size_of_val(&input)).unwrap();
            plan.run_reserved(&ctx, Some((&times, time)), input.to_vec(), permit)
        };
        assert!(run(&other, &axis).is_err());
        assert!(run(&ctx, &other.reserve(size_of_val(&times)).unwrap()).is_err());
        assert_eq!(other.used_bytes(), 0);
        let result = run(&ctx, &axis).unwrap();
        assert_eq!(result.values()[1], Some(3.));
        assert_eq!(ctx.used_bytes(), bytes);
        drop(result);
        assert_eq!(ctx.used_bytes(), size_of_val(&times));
    }
}
