//! 分钟级因果化验解析与追溯元数据（显式分离 `sample_time_ms` 与 `available_time_ms`）。

use serde::{Deserialize, Serialize};

use super::{FusionError, FusionErrorKind};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssayRecord {
    pub assay_id: i64,
    pub feature_idx: usize,
    pub sample_time_ms: i64,
    pub available_time_ms: i64,
    pub value: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CausalQualityResolution {
    pub values: Vec<Vec<f32>>,
    pub masks: Vec<Vec<f32>>,
    pub ages_min: Vec<Vec<f64>>,
    pub available_time_ms: Vec<Vec<Option<i64>>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MinuteTraceRecord {
    pub generator_model_id: String,
    pub fit_range: [usize; 2],
    pub source: String,
    pub cutoff_ms: i64,
    pub probe_time_ms: i64,
    pub timestamps_ms: Vec<i64>,
    pub quality_available_time_ms: Vec<Vec<Option<i64>>>,
    pub quality_age_minutes: Vec<Vec<Option<f64>>>,
}

/// 在每个预测时刻 `t_ms` 仅选择 `available_time_ms <= t_ms` 的化验记录，
/// 按 `(available_time_ms, sample_time_ms, assay_id)` 取最新值。
pub fn resolve_causal_quality(
    timestamps_ms: &[i64],
    assays: &[AssayRecord],
    quality_dim: usize,
    max_age_min: f64,
) -> Result<CausalQualityResolution, FusionError> {
    if quality_dim == 0 || !max_age_min.is_finite() || max_age_min <= 0.0 {
        return Err(FusionError::new(
            FusionErrorKind::InvalidConfig,
            "quality",
            "minute_trace",
            "quality_dim 与 max_age_min 须为正有限值",
        ));
    }
    let mut values = Vec::with_capacity(timestamps_ms.len());
    let mut masks = Vec::with_capacity(timestamps_ms.len());
    let mut ages_min = Vec::with_capacity(timestamps_ms.len());
    let mut available_time_ms = Vec::with_capacity(timestamps_ms.len());

    for &t_ms in timestamps_ms {
        let mut v_row = vec![0.0_f32; quality_dim];
        let mut m_row = vec![0.0_f32; quality_dim];
        let mut a_row = vec![max_age_min; quality_dim];
        let mut av_row: Vec<Option<i64>> = vec![None; quality_dim];

        for j in 0..quality_dim {
            let best = assays
                .iter()
                .filter(|rec| rec.feature_idx == j && rec.available_time_ms <= t_ms)
                .max_by_key(|rec| (rec.available_time_ms, rec.sample_time_ms, rec.assay_id));
            if let Some(rec) = best {
                if !rec.value.is_finite() {
                    return Err(FusionError::new(
                        FusionErrorKind::InvalidInput,
                        "assays",
                        "minute_trace",
                        "化验记录 value 含非有限值",
                    ));
                }
                v_row[j] = rec.value as f32;
                m_row[j] = 1.0;
                a_row[j] = ((t_ms - rec.available_time_ms) as f64) / 60000.0;
                av_row[j] = Some(rec.available_time_ms);
            }
        }
        values.push(v_row);
        masks.push(m_row);
        ages_min.push(a_row);
        available_time_ms.push(av_row);
    }

    Ok(CausalQualityResolution {
        values,
        masks,
        ages_min,
        available_time_ms,
    })
}
