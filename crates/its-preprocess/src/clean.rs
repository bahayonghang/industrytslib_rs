use crate::{ColumnState, Interpolation, Transform, invalid, rolling::Window};
use crate::{Detection, Direction, impute};
use its_core::Error;
use serde::{Deserialize, Serialize};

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

/// 构造时拒绝非因果组合，不在收到首个采样点后才报错。
#[derive(Debug)]
pub struct CleanPlan {
    mode: Mode,
    steps: Vec<CleanStep>,
}

#[derive(Debug)]
pub struct Cleaned {
    /// None 与 Some(NaN) 分别保留空值和浮点缺失的来源。
    pub values: Vec<Option<f64>>,
    /// 各检测步骤的结果按执行顺序保留，不改写原列。
    pub detections: Vec<Detection>,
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

    /// 仅在线计划可按流执行；每个测点、工况段单独创建。
    pub fn stream(&self) -> Result<OnlineCleaner, Error> {
        if self.mode != Mode::Online {
            return Err(invalid("mode", "离线清洗计划不能接收在线数据"));
        }
        self.steps
            .iter()
            .map(Stage::new)
            .collect::<Result<_, _>>()
            .map(OnlineCleaner)
    }

    /// 处理单个有序工况段。时间坐标使用同一单位的整数时间戳。
    pub fn run(
        &self,
        times: Option<&[i64]>,
        mut values: Vec<Option<f64>>,
    ) -> Result<Cleaned, Error> {
        if values.is_empty() || times.is_some_and(|t| t.len() != values.len()) {
            return Err(invalid("values", "序列为空或时间坐标长度不匹配"));
        }
        let mut detections = Vec::new();
        if self.mode == Mode::Online {
            let mut stream = self.stream()?;
            for value in &mut values {
                *value = stream.update(*value)?;
            }
        } else {
            if values.iter().flatten().any(|x| x.is_infinite()) {
                return Err(invalid("value", "观测值不能为无穷"));
            }
            for (index, step) in self.steps.iter().enumerate() {
                let shift = match step {
                    CleanStep::SavitzkyGolay {
                        window_length,
                        polyorder,
                        mode,
                    } => {
                        crate::savgol::apply(&mut values, *window_length, *polyorder, *mode);
                        continue;
                    }
                    CleanStep::Loess { frac, .. } => {
                        values = crate::smooth::loess(&values, *frac);
                        continue;
                    }
                    CleanStep::GaussianKernel { bandwidth } => {
                        values = crate::smooth::gaussian(values, *bandwidth);
                        continue;
                    }
                    CleanStep::SmoothSpline {
                        degree,
                        smoothing_factor,
                    } => {
                        crate::spline::apply(&mut values, None, *degree, *smoothing_factor, false)?;
                        continue;
                    }
                    CleanStep::ImputeSpline {
                        missing_threshold,
                        consider_trend,
                        degree,
                        smoothing_factor,
                    } => {
                        let times = impute::axis(*consider_trend, times)?;
                        if impute::eligible(&values, *missing_threshold) {
                            crate::spline::apply(
                                &mut values,
                                times,
                                *degree,
                                *smoothing_factor,
                                true,
                            )?;
                        }
                        continue;
                    }
                    CleanStep::Linear {
                        missing_threshold,
                        consider_trend,
                        limit_direction,
                        limit,
                    } => {
                        let axis = impute::axis(*consider_trend, times)?;
                        if impute::eligible(&values, *missing_threshold) {
                            impute::linear(&mut values, axis, *limit_direction, *limit);
                        }
                        continue;
                    }
                    CleanStep::Iqr { iqr_factor } => {
                        detections.push(Detection::iqr(index, &values, *iqr_factor));
                        continue;
                    }
                    CleanStep::ZScore { threshold } => {
                        detections.push(Detection::zscore(index, &values, *threshold));
                        continue;
                    }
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
                for i in 0..values.len() {
                    let next = stage.update(values[i])?;
                    if i >= shift {
                        values[i - shift] = next;
                    }
                }
                let end = values.len().saturating_sub(shift);
                values[end..].fill(None);
            }
        }
        Ok(Cleaned { values, detections })
    }
}

/// 跨批次保留已验证计划的历史，不共享别的流的状态。
pub struct OnlineCleaner(Vec<Stage>);

impl OnlineCleaner {
    pub fn update(&mut self, mut value: Option<f64>) -> Result<Option<f64>, Error> {
        if value.is_some_and(f64::is_infinite) {
            return Err(invalid("value", "观测值不能为无穷"));
        }
        for stage in &mut self.0 {
            value = stage.update(value)?;
        }
        Ok(value)
    }
}

enum Stage {
    Causal(ColumnState),
    Forward {
        last: Option<f64>,
        filled: usize,
        limit: Option<usize>,
    },
    Rolling(Window),
}

impl Stage {
    fn new(step: &CleanStep) -> Result<Self, Error> {
        match step {
            CleanStep::Causal(t) => ColumnState::new(t.clone()).map(Self::Causal),
            CleanStep::Linear { limit, .. } => Ok(Self::Forward {
                last: None,
                filled: 0,
                limit: *limit,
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

    fn update(&mut self, value: Option<f64>) -> Result<Option<f64>, Error> {
        match self {
            Self::Causal(state) => Ok(state.update(value)?.value),
            Self::Forward {
                last,
                filled,
                limit,
            } => {
                let next = impute::forward(last, filled, *limit, value);
                Ok(if limit.is_some() {
                    Some(next.unwrap_or(f64::NAN))
                } else {
                    next
                })
            }
            Self::Rolling(window) => Ok(window.push(value)),
        }
    }
}
