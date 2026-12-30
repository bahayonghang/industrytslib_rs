use crate::{ColumnState, Interpolation, Transform, invalid, rolling::Window};
use crate::{Detection, Direction, Point, impute};
use its_core::{Error, MemoryPermit, RunContext};
use serde::{Deserialize, Serialize};

mod budget;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Online,
    Offline,
}

/// 按列、按声明顺序执行。参数可单独序列化，重载时必须再次构造计划。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum CleanStep {
    Causal(Transform),
    SavitzkyGolay {
        window_length: usize,
        polyorder: usize,
        mode: crate::Boundary,
    },
    /// 4.0.1 使用局部三次权重均值，it 和 delta 只记录，不做鲁棒迭代。
    Loess {
        frac: f64,
        it: usize,
        delta: f64,
    },
    GaussianKernel {
        bandwidth: f64,
    },
    SmoothSpline {
        degree: usize,
        smoothing_factor: Option<f64>,
    },
    ImputeSpline {
        missing_threshold: f64,
        consider_trend: bool,
        degree: usize,
        smoothing_factor: Option<f64>,
    },
    Linear {
        missing_threshold: f64,
        consider_trend: bool,
        limit_direction: Direction,
        limit: Option<usize>,
    },
    Iqr {
        iqr_factor: f64,
    },
    ZScore {
        threshold: f64,
    },
    /// 4.0.1 接收 min_periods 但未传给滚动算子，结果始终要求完整窗口。
    Median {
        window_size: usize,
        center: bool,
        min_periods: Option<usize>,
    },
    /// 与中位数一样，min_periods 只记录，不改变有效样本下限。
    Quantile {
        window_size: usize,
        center: bool,
        min_periods: Option<usize>,
        quantile: f64,
        interpolation: Interpolation,
    },
}

impl CleanStep {
    /// 只有按时间插补的步骤读取坐标，其余步骤按行处理。
    pub fn requires_time(&self) -> bool {
        matches!(
            self,
            Self::Linear {
                consider_trend: true,
                ..
            } | Self::ImputeSpline {
                consider_trend: true,
                ..
            }
        )
    }
}

/// 构造时拒绝非因果组合，不在收到首个采样点后才报错。
#[derive(Debug)]
pub struct CleanPlan {
    mode: Mode,
    steps: Vec<CleanStep>,
}

#[derive(Debug)]
pub struct Cleaned {
    values: Vec<Option<f64>>,
    original_missing: Vec<bool>,
    filled: Vec<bool>,
    detections: Vec<Detection>,
    _permit: MemoryPermit,
}

impl Cleaned {
    /// None 与 Some(NaN) 分别保留空值和浮点缺失的来源。
    pub fn values(&self) -> &[Option<f64>] {
        &self.values
    }

    /// 输入行缺失（null 或 NaN），与最终窗口是否有效无关。
    pub fn original_missing(&self) -> &[bool] {
        &self.original_missing
    }

    /// 任一步实际补出有限观测，即使后续窗口仍在预热也保留该标记。
    pub fn filled(&self) -> &[bool] {
        &self.filled
    }

    /// 各检测步骤的结果按执行顺序保留，不改写原列。
    pub fn detections(&self) -> &[Detection] {
        &self.detections
    }
}

fn nonnegative(field: &'static str, value: f64) -> Result<(), Error> {
    if !value.is_finite() || value < 0. {
        return Err(invalid(field, "参数必须是非负有限数"));
    }
    Ok(())
}

fn validate_spline(degree: usize, smoothing: Option<f64>) -> Result<(), Error> {
    if !(1..=5).contains(&degree) {
        return Err(invalid("degree", "样条阶数必须在 1 到 5 之间"));
    }
    if let Some(s) = smoothing {
        nonnegative("smoothing_factor", s)?;
    }
    Ok(())
}

impl CleanPlan {
    pub fn new(mode: Mode, steps: Vec<CleanStep>) -> Result<Self, Error> {
        if steps.is_empty() {
            return Err(invalid("steps", "清洗计划不能为空"));
        }
        for step in &steps {
            let causal = match step {
                CleanStep::SavitzkyGolay {
                    window_length,
                    polyorder,
                    ..
                } => {
                    if window_length.is_multiple_of(2) {
                        return Err(invalid("window_length", "滤波窗口必须为正奇数"));
                    }
                    if polyorder >= window_length {
                        return Err(invalid("polyorder", "多项式次数必须小于滤波窗口长度"));
                    }
                    false
                }
                CleanStep::Loess { frac, delta, .. } => {
                    if !(*frac > 0. && *frac <= 1.) {
                        return Err(invalid("frac", "局部窗口比例必须在 (0,1] 内"));
                    }
                    nonnegative("delta", *delta)?;
                    false
                }
                CleanStep::GaussianKernel { bandwidth } => {
                    if !bandwidth.is_finite() || *bandwidth <= 0. {
                        return Err(invalid("bandwidth", "高斯核带宽必须为有限正数"));
                    }
                    false
                }
                CleanStep::SmoothSpline {
                    degree,
                    smoothing_factor,
                } => {
                    validate_spline(*degree, *smoothing_factor)?;
                    false
                }
                CleanStep::ImputeSpline {
                    missing_threshold,
                    degree,
                    smoothing_factor,
                    ..
                } => {
                    impute::validate_threshold(*missing_threshold)?;
                    validate_spline(*degree, *smoothing_factor)?;
                    false
                }
                CleanStep::Linear {
                    missing_threshold,
                    consider_trend,
                    limit_direction,
                    ..
                } => {
                    impute::validate_threshold(*missing_threshold)?;
                    !consider_trend
                        && *missing_threshold == 1.
                        && *limit_direction == Direction::Forward
                }
                CleanStep::Iqr { iqr_factor } => {
                    nonnegative("iqr_factor", *iqr_factor)?;
                    false
                }
                CleanStep::ZScore { threshold } => {
                    nonnegative("threshold", *threshold)?;
                    false
                }
                CleanStep::Causal(transform) => {
                    transform.requirements(0)?;
                    true
                }
                CleanStep::Quantile { quantile, .. } if !(0.0..=1.0).contains(quantile) => {
                    return Err(invalid("quantile", "分位数必须在 [0,1] 内"));
                }
                CleanStep::Median {
                    window_size,
                    center,
                    ..
                }
                | CleanStep::Quantile {
                    window_size,
                    center,
                    ..
                } => {
                    if *window_size == 0 {
                        return Err(invalid("window_size", "窗口长度必须大于零"));
                    }
                    !center
                }
            };
            if mode == Mode::Online && !causal {
                return Err(invalid("mode", "在线清洗禁止读取未来样本或拟合整列"));
            }
        }
        Ok(Self { mode, steps })
    }

    pub fn steps(&self) -> &[CleanStep] {
        &self.steps
    }

    /// 读取观测前为整份计划核对一次坐标。仅按行运行的计划无需时间轴。
    pub fn interpolation_axis<'a>(
        &self,
        times: Option<&'a [i64]>,
    ) -> Result<Option<&'a [i64]>, Error> {
        impute::axis(self.steps.iter().any(CleanStep::requires_time), times)
    }

    /// 仅在线计划可按流执行；每个测点、工况段单独创建。
    pub fn stream(&self, ctx: &RunContext) -> Result<OnlineCleaner, Error> {
        if self.mode != Mode::Online {
            return Err(invalid("mode", "离线清洗计划不能接收在线数据"));
        }
        let permit = self.reserve_stream(ctx)?;
        let mut stages = Vec::with_capacity(self.steps.len());
        for step in &self.steps {
            ctx.check()?;
            stages.push(Stage::new(step)?);
        }
        ctx.check()?;
        Ok(OnlineCleaner {
            ctx: ctx.clone(),
            history: Some((stages, permit)),
        })
    }

    /// 处理单个有序工况段。时间坐标使用同一单位的整数时间戳。
    pub fn run(
        &self,
        ctx: &RunContext,
        times: Option<&[i64]>,
        values: Vec<Option<f64>>,
    ) -> Result<Cleaned, Error> {
        self.run_batch(ctx, times, values, None)
    }

    /// 接收已计费的整列及其许可。共享时间轴只借用，调用者须同时持有其许可。
    pub fn run_reserved(
        &self,
        ctx: &RunContext,
        times: Option<(&[i64], &MemoryPermit)>,
        values: Vec<Option<f64>>,
        permit: MemoryPermit,
    ) -> Result<Cleaned, Error> {
        self.run_batch(ctx, reserved_axis(ctx, times)?, values, Some(permit))
    }

    /// 多列共用已计费的时间轴，只在读取首列观测前核对一次坐标。
    /// 每列仅从整批许可转出实际结果，步骤暂存继续留给下一列。
    pub fn prepare_columns<'a>(
        &'a self,
        ctx: &'a RunContext,
        times: Option<(&'a [i64], &'a MemoryPermit)>,
    ) -> Result<impl Fn(Vec<Option<f64>>, &mut MemoryPermit) -> Result<Cleaned, Error> + 'a, Error>
    {
        ctx.check()?;
        let times = reserved_axis(ctx, times)?;
        let coordinates = self.interpolation_axis(times)?;
        Ok(move |values: Vec<Option<f64>>, permit: &mut MemoryPermit| {
            let rows = values.len();
            check_rows(rows, times)?;
            let budget = self.batch_budget(ctx, rows, values.capacity())?;
            if permit.bytes_in(ctx) < budget.result + budget.scratch {
                return Err(invalid("memory_bytes", "整批许可不足以处理当前列"));
            }
            self.clean_column(ctx, coordinates, values, permit, budget.detectors)
        })
    }

    fn run_batch(
        &self,
        ctx: &RunContext,
        times: Option<&[i64]>,
        values: Vec<Option<f64>>,
        input: Option<MemoryPermit>,
    ) -> Result<Cleaned, Error> {
        ctx.check()?;
        let rows = values.len();
        check_rows(rows, times)?;
        let coordinates = self.interpolation_axis(times)?;
        let (mut permit, detectors) =
            self.reserve_batch(ctx, rows, values.capacity(), times, input)?;
        self.clean_column(ctx, coordinates, values, &mut permit, detectors)
    }

    fn clean_column(
        &self,
        ctx: &RunContext,
        coordinates: Option<&[i64]>,
        mut values: Vec<Option<f64>>,
        permit: &mut MemoryPermit,
        detectors: usize,
    ) -> Result<Cleaned, Error> {
        let rows = values.len();
        let mut detections = Vec::with_capacity(detectors);
        let mut original_missing = Vec::with_capacity(rows);
        let mut filled = vec![false; rows];
        let causal_input = matches!(self.steps[0], CleanStep::Causal(_));
        for chunk in values.chunks(1024) {
            ctx.check()?;
            for &value in chunk {
                original_missing.push(input_missing(value, causal_input)?);
            }
        }

        // 批处理一次只持有一个步骤的历史，因果步骤和逐点更新共用同一状态机。
        for (index, step) in self.steps.iter().enumerate() {
            ctx.check()?;
            // 同一计划里，按行插值的步骤不能借用其他步骤需要的时间坐标。
            let axis = coordinates.filter(|_| step.requires_time());
            match step {
                CleanStep::SavitzkyGolay {
                    window_length,
                    polyorder,
                    mode,
                } => crate::savgol::apply(ctx, &mut values, *window_length, *polyorder, *mode)?,
                CleanStep::Loess { frac, .. } => {
                    values = crate::smooth::loess(ctx, &values, *frac, &mut filled)?;
                }
                CleanStep::GaussianKernel { bandwidth } => {
                    values = crate::smooth::gaussian(ctx, values, *bandwidth)?;
                }
                CleanStep::SmoothSpline {
                    degree,
                    smoothing_factor,
                } => {
                    crate::spline::apply(ctx, &mut values, None, *degree, *smoothing_factor, None)?;
                }
                CleanStep::ImputeSpline {
                    missing_threshold,
                    degree,
                    smoothing_factor,
                    ..
                } => {
                    if impute::eligible(&values, *missing_threshold) {
                        crate::spline::apply(
                            ctx,
                            &mut values,
                            axis,
                            *degree,
                            *smoothing_factor,
                            Some(&mut filled),
                        )?;
                    }
                }
                CleanStep::Linear {
                    missing_threshold,
                    limit_direction,
                    limit,
                    ..
                } if self.mode == Mode::Offline => {
                    if impute::eligible(&values, *missing_threshold) {
                        impute::linear(
                            ctx,
                            &mut values,
                            axis,
                            *limit_direction,
                            *limit,
                            &mut filled,
                        )?;
                    }
                }
                CleanStep::Iqr { iqr_factor } => {
                    detections.push(Detection::iqr(ctx, index, &values, *iqr_factor)?);
                }
                CleanStep::ZScore { threshold } => {
                    detections.push(Detection::zscore(ctx, index, &values, *threshold)?);
                }
                _ => {
                    let shift = match step {
                        CleanStep::Median {
                            window_size,
                            center: true,
                            ..
                        }
                        | CleanStep::Quantile {
                            window_size,
                            center: true,
                            ..
                        } => (window_size - 1) / 2,
                        _ => 0,
                    };
                    let mut stage = Stage::new(step)?;
                    for i in 0..rows {
                        if i.is_multiple_of(1024) {
                            ctx.check()?;
                        }
                        let next = stage.prepare(values[i])?;
                        stage.commit();
                        if let Some(row) = i.checked_sub(shift) {
                            replace(&mut values[row], next, &mut filled[row]);
                        }
                    }
                    values[rows.saturating_sub(shift)..].fill(None);
                }
            }
        }
        ctx.check()?;
        let held = budget::result_bytes(rows, values.capacity(), detectors);
        Ok(Cleaned {
            values,
            original_missing,
            filled,
            detections,
            _permit: permit.split_off(held)?,
        })
    }
}

fn reserved_axis<'a>(
    ctx: &RunContext,
    times: Option<(&'a [i64], &MemoryPermit)>,
) -> Result<Option<&'a [i64]>, Error> {
    if times.is_some_and(|(axis, held)| held.bytes_in(ctx) < size_of_val(axis)) {
        return Err(invalid("times", "时间轴未在当前上下文中取得足额许可"));
    }
    Ok(times.map(|(axis, _)| axis))
}

fn check_rows(rows: usize, times: Option<&[i64]>) -> Result<(), Error> {
    if rows == 0 || times.is_some_and(|t| t.len() != rows) {
        return Err(invalid("values", "序列为空或时间坐标长度不匹配"));
    }
    Ok(())
}

/// 跨批次保留已验证计划的历史，不共享别的流的状态。
pub struct OnlineCleaner {
    ctx: RunContext,
    history: Option<(Vec<Stage>, MemoryPermit)>,
}

fn input_missing(value: Option<f64>, causal: bool) -> Result<bool, Error> {
    if value.is_some_and(|x| x.is_infinite() || causal && x.is_nan()) {
        return Err(invalid("value", "观测值不是有限数"));
    }
    Ok(value.is_none_or(f64::is_nan))
}

// 居中窗口在右端采样到达后才写回。应比较输出时间格的旧值，而不是这次送入的采样。
fn replace(value: &mut Option<f64>, next: Option<f64>, filled: &mut bool) {
    *filled |= value.is_none_or(f64::is_nan) && next.is_some_and(f64::is_finite);
    *value = next;
}

impl OnlineCleaner {
    /// 整行成功才推进历史。输入或计算错误不消耗该行，取消或超时释放整条流。
    pub fn update(&mut self, mut value: Option<f64>) -> Result<Point, Error> {
        let result = self.ctx.check().and_then(|()| {
            // 取消与超时不可逆；未停止的流始终持有自己的历史和许可。
            let (stages, _) = self.history.as_mut().unwrap();
            let original_missing = input_missing(
                value,
                matches!(stages[0], Stage::Column { linear: false, .. }),
            )?;
            let mut filled = false;
            for i in 0..stages.len() {
                self.ctx.check()?;
                let next = match stages[i].prepare(value) {
                    Ok(next) => next,
                    Err(error) => {
                        // 失败步骤已撤回自身试算；此前各步也不能消耗本行。
                        for stage in &mut stages[..i] {
                            stage.discard();
                        }
                        return Err(error);
                    }
                };
                replace(&mut value, next, &mut filled);
            }
            self.ctx.check()?;
            for stage in stages {
                stage.commit();
            }
            self.ctx.check()?;
            Ok(Point {
                value,
                original_missing,
                filled,
            })
        });
        if result.is_err() && self.ctx.check().is_err() {
            self.history = None;
        }
        result
    }
}

enum Stage {
    Column {
        state: ColumnState,
        linear: bool,
        pending: Option<crate::ColumnChange>,
    },
    Rolling(Window),
}

impl Stage {
    fn new(step: &CleanStep) -> Result<Self, Error> {
        match step {
            CleanStep::Causal(t) => Ok(Self::Column {
                state: ColumnState::new(t.clone())?,
                linear: false,
                pending: None,
            }),
            CleanStep::Linear { limit, .. } => Ok(Self::Column {
                state: ColumnState::new(Transform::ForwardFill { limit: *limit })?,
                linear: true,
                pending: None,
            }),
            CleanStep::Median { window_size, .. } => Ok(Self::Rolling(Window::new(
                *window_size,
                0.5,
                Interpolation::Linear,
            ))),
            CleanStep::Quantile {
                window_size,
                quantile,
                interpolation,
                ..
            } => Ok(Self::Rolling(Window::new(
                *window_size,
                *quantile,
                *interpolation,
            ))),
            _ => Err(invalid("mode", "离线步骤不能用于流式处理")),
        }
    }

    fn prepare(&mut self, value: Option<f64>) -> Result<Option<f64>, Error> {
        match self {
            Self::Column {
                state,
                linear,
                pending,
            } => {
                let (next, change) = state.prepare(value)?;
                *pending = Some(change);
                // 仅带 limit 的线性插补将未填的 null 转为浮点缺失。
                Ok(
                    if *linear
                        && matches!(state.transform(), Transform::ForwardFill { limit: Some(_) })
                    {
                        Some(next.unwrap_or(f64::NAN))
                    } else {
                        next
                    },
                )
            }
            Self::Rolling(window) => Ok(window.prepare(value)),
        }
    }

    fn commit(&mut self) {
        match self {
            Self::Column { state, pending, .. } => state.commit(pending.take().unwrap()),
            Self::Rolling(window) => window.commit(),
        }
    }

    fn discard(&mut self) {
        match self {
            Self::Column { state, pending, .. } => {
                state.discard();
                *pending = None;
            }
            Self::Rolling(window) => window.discard(),
        }
    }
}
