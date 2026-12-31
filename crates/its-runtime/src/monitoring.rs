//! 离线时间折调参、版本化延迟标签只读监测、双样本 KS 漂移检测与离线扩展注册。

pub mod consumer;
pub mod drift;
pub mod events;
pub mod rolling;

pub use consumer::{
    AffinePackage, ConsumerConfig, ConsumerExecution, ConsumerInput, ConsumerOutput,
    ConsumerParameters, ExtensionDescriptor, ExtensionRegistry, ExtensionRole, Metric,
    MetricReport, Model, RegistrationItem, RegistrationStatus, RequiredCapabilities, Source,
    TrainingStrategy, run_consumer, validate_registration_set,
};
pub use drift::{DriftInput, DriftOutput, run_drift, two_sample_ks};
pub use events::{
    Bounds, DelayedLabel, EventOutput, EventsInput, LabelDelivery, LinearModel, MonitoringEvent,
    run_events,
};
pub use rolling::{Fold, RollingInput, RollingOutput, run_rolling};

use its_core::Error;

pub(crate) fn invalid(field: impl Into<String>, origin: &str, reason: impl Into<String>) -> Error {
    Error::new("invalid_monitoring", field, origin, reason)
}

/// Neumaier 补偿求和，降低大偏置或扰动场景下的累加舍入误差。
pub(crate) fn compensated_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = 0.0_f64;
    let mut correction = 0.0_f64;
    for value in values {
        let next = sum + value;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    sum + correction
}

pub(crate) fn mean(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut correction = 0.0_f64;
    for &value in values {
        let next = sum + value;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    let n = values.len() as f64;
    let approx = sum / n;
    approx + ((-approx).mul_add(n, sum) + correction) / n
}

pub(crate) fn mae_rmse(errors: impl IntoIterator<Item = f64>, count: usize) -> (f64, f64) {
    let mut abs_sum = 0.0_f64;
    let mut abs_corr = 0.0_f64;
    let mut sq_sum = 0.0_f64;
    let mut sq_corr = 0.0_f64;
    for err in errors {
        let a = err.abs();
        let next_a = abs_sum + a;
        abs_corr += if abs_sum.abs() >= a.abs() {
            (abs_sum - next_a) + a
        } else {
            (a - next_a) + abs_sum
        };
        abs_sum = next_a;

        let s = err * err;
        let next_s = sq_sum + s;
        sq_corr += if sq_sum.abs() >= s.abs() {
            (sq_sum - next_s) + s
        } else {
            (s - next_s) + sq_sum
        };
        sq_sum = next_s;
    }
    let n = count as f64;
    let abs_mean = abs_sum / n;
    let mae = abs_mean + ((-abs_mean).mul_add(n, abs_sum) + abs_corr) / n;
    let sq_mean = sq_sum / n;
    let rmse = (sq_mean + ((-sq_mean).mul_add(n, sq_sum) + sq_corr) / n).sqrt();
    (mae, rmse)
}
