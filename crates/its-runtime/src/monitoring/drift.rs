//! 双样本 Kolmogorov-Smirnov 经验分布距离与漂移阈值判定。

use super::invalid;
use crate::Error;
use serde::{Deserialize, Serialize};

const ORIGIN: &str = "monitoring.drift";

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DriftInput {
    pub version: String,
    pub column: String,
    pub statistic: String,
    pub reference: Vec<f64>,
    pub windows: Vec<Vec<f64>>,
    pub threshold: f64,
    pub comparison: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DriftOutput {
    pub ks: Vec<f64>,
    pub drifted: Vec<bool>,
}

fn normalized_sorted(field: &str, values: &[f64]) -> Result<Vec<f64>, Error> {
    if values.is_empty() {
        return Err(invalid(field, ORIGIN, "样本不能为空"));
    }
    let mut out = Vec::with_capacity(values.len());
    for &v in values {
        if !v.is_finite() {
            return Err(invalid(field, ORIGIN, "样本包含非有限值"));
        }
        // 将 -0.0 归并为 +0.0，确保经验分布按数学 <= 等价处理。
        out.push(if v == 0.0 { 0.0 } else { v });
    }
    out.sort_unstable_by(f64::total_cmp);
    Ok(out)
}

pub fn two_sample_ks(reference: &[f64], window: &[f64]) -> Result<f64, Error> {
    let a = normalized_sorted("reference", reference)?;
    let b = normalized_sorted("window", window)?;
    let n = a.len() as f64;
    let m = b.len() as f64;

    let mut i = 0usize;
    let mut j = 0usize;
    let mut max_diff = 0.0_f64;

    while i < a.len() || j < b.len() {
        let next = match (a.get(i), b.get(j)) {
            (Some(&va), Some(&vb)) => {
                if va <= vb {
                    va
                } else {
                    vb
                }
            }
            (Some(&va), None) => va,
            (None, Some(&vb)) => vb,
            (None, None) => unreachable!(),
        };
        while i < a.len() && a[i] <= next {
            i += 1;
        }
        while j < b.len() && b[j] <= next {
            j += 1;
        }
        let diff = (i as f64 / n - j as f64 / m).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }

    Ok(max_diff)
}

pub fn run_drift(input: &DriftInput) -> Result<DriftOutput, Error> {
    if input.version.trim().is_empty() {
        return Err(invalid("version", ORIGIN, "version 不能为空"));
    }
    if input.column.trim().is_empty() {
        return Err(invalid("column", ORIGIN, "column 不能为空"));
    }
    if input.statistic != "two_sample_ks" {
        return Err(invalid(
            "statistic",
            ORIGIN,
            "statistic 必须为 two_sample_ks",
        ));
    }
    if input.comparison != "gt" {
        return Err(invalid("comparison", ORIGIN, "comparison 必须为 gt"));
    }
    if !input.threshold.is_finite() || !(0.0..=1.0).contains(&input.threshold) {
        return Err(invalid(
            "threshold",
            ORIGIN,
            "threshold 必须位于 [0, 1] 之间",
        ));
    }
    if input.windows.is_empty() {
        return Err(invalid("windows", ORIGIN, "windows 不能为空"));
    }

    let mut ks = Vec::with_capacity(input.windows.len());
    let mut drifted = Vec::with_capacity(input.windows.len());
    for window in &input.windows {
        let dist = two_sample_ks(&input.reference, window)?;
        ks.push(dist);
        drifted.push(dist > input.threshold);
    }

    Ok(DriftOutput { ks, drifted })
}
