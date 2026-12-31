//! 版本化延迟标签、修订、重复、陈旧与物理硬约束只读监测。

use std::collections::{BTreeMap, HashSet};

use super::{compensated_sum, invalid, mae_rmse};
use crate::Error;
use serde::{Deserialize, Serialize};

const ORIGIN: &str = "monitoring.events";

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearModel {
    pub weights: Vec<f64>,
    pub bias: f64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MonitoringEvent {
    pub version: String,
    pub event: String,
    pub minute: i64,
    pub x: Vec<f64>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DelayedLabel {
    pub version: String,
    pub event: String,
    pub revision: i64,
    pub available: i64,
    pub value: f64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LabelDelivery {
    pub minute: i64,
    pub label_index: usize,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bounds {
    pub min: f64,
    pub max: f64,
    pub unit: String,
    pub role: String,
    pub residual_order: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EventsInput {
    pub models: BTreeMap<String, LinearModel>,
    pub columns: Vec<String>,
    pub events: Vec<MonitoringEvent>,
    pub labels: Vec<DelayedLabel>,
    pub deliveries: Vec<LabelDelivery>,
    pub bounds: Bounds,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct EventOutput {
    pub event_keys: Vec<[String; 2]>,
    pub contributions: Vec<Vec<f64>>,
    pub prediction: Vec<f64>,
    pub final_prediction: Vec<f64>,
    pub residual: Vec<[f64; 2]>,
    pub residual_unit: String,
    pub feasible: Vec<bool>,
    pub reason: Vec<&'static str>,
    pub actions: Vec<&'static str>,
    pub counts: Vec<BTreeMap<String, usize>>,
    pub mae: Vec<BTreeMap<String, f64>>,
    pub rmse: Vec<BTreeMap<String, f64>>,
    pub active_revisions: Vec<Option<i64>>,
}

fn validate_static(input: &EventsInput) -> Result<(), Error> {
    if input.columns.is_empty() {
        return Err(invalid("columns", ORIGIN, "特征列不能为空"));
    }
    let mut seen_cols = HashSet::with_capacity(input.columns.len());
    for col in &input.columns {
        if col.trim().is_empty() || !seen_cols.insert(col.as_str()) {
            return Err(invalid("columns", ORIGIN, "特征列名不能为空或重复"));
        }
    }
    if input.models.is_empty() {
        return Err(invalid("models", ORIGIN, "模型版本映射不能为空"));
    }
    let width = input.columns.len();
    for (version, model) in &input.models {
        if version.trim().is_empty() {
            return Err(invalid("models", ORIGIN, "模型版本标识不能为空"));
        }
        if model.weights.len() != width
            || model.weights.iter().any(|w| !w.is_finite())
            || !model.bias.is_finite()
        {
            return Err(invalid("models", ORIGIN, "模型权重维度不匹配或含非有限值"));
        }
    }
    if !input.bounds.min.is_finite()
        || !input.bounds.max.is_finite()
        || input.bounds.min > input.bounds.max
    {
        return Err(invalid(
            "bounds",
            ORIGIN,
            "物理硬约束边界必须有限且 min <= max",
        ));
    }
    if input.bounds.unit.trim().is_empty() {
        return Err(invalid("bounds", ORIGIN, "物理硬约束单位不能为空"));
    }
    if input.bounds.role != "decision_hard" {
        return Err(invalid(
            "bounds",
            ORIGIN,
            "bounds.role 必须为 decision_hard",
        ));
    }
    if input.bounds.residual_order.len() != 2
        || input.bounds.residual_order[0] != "min_minus_prediction"
        || input.bounds.residual_order[1] != "prediction_minus_max"
    {
        return Err(invalid(
            "bounds",
            ORIGIN,
            "residual_order 必须为 [min_minus_prediction, prediction_minus_max]",
        ));
    }
    if input.events.is_empty() {
        return Err(invalid("events", ORIGIN, "监测事件列表不能为空"));
    }
    Ok(())
}

pub fn run_events(input: &EventsInput) -> Result<EventOutput, Error> {
    validate_static(input)?;

    let width = input.columns.len();
    let mut event_keys = Vec::with_capacity(input.events.len());
    let mut contributions = Vec::with_capacity(input.events.len());
    let mut prediction = Vec::with_capacity(input.events.len());
    let mut residual = Vec::with_capacity(input.events.len());
    let mut feasible = Vec::with_capacity(input.events.len());
    let mut reason = Vec::with_capacity(input.events.len());
    let mut pred_by_key: BTreeMap<(String, String), f64> = BTreeMap::new();

    for ev in &input.events {
        if ev.version.trim().is_empty() || ev.event.trim().is_empty() {
            return Err(invalid("events", ORIGIN, "事件 version/event 不能为空"));
        }
        let model = input
            .models
            .get(&ev.version)
            .ok_or_else(|| invalid("events", ORIGIN, "事件引用了未登记的模型版本"))?;
        if ev.x.len() != width || ev.x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("events", ORIGIN, "事件特征维度不匹配或含非有限值"));
        }
        let key = (ev.version.clone(), ev.event.clone());
        if pred_by_key.contains_key(&key) {
            return Err(invalid("events", ORIGIN, "事件 (version, event) 键重复"));
        }
        let contrib: Vec<f64> =
            ev.x.iter()
                .zip(&model.weights)
                .map(|(&a, &b)| a * b)
                .collect();
        let y = compensated_sum(std::iter::once(model.bias).chain(contrib.iter().copied()));
        if !y.is_finite() {
            return Err(invalid("events", ORIGIN, "预测值超出有限数范围"));
        }
        let res = [input.bounds.min - y, y - input.bounds.max];
        if !res[0].is_finite() || !res[1].is_finite() {
            return Err(invalid("bounds", ORIGIN, "硬约束残差超出有限数范围"));
        }
        let is_feasible = res[0] <= 0.0 && res[1] <= 0.0;
        let state = if y < input.bounds.min {
            "below_min"
        } else if y > input.bounds.max {
            "above_max"
        } else {
            "within_bounds"
        };

        event_keys.push([ev.version.clone(), ev.event.clone()]);
        contributions.push(contrib);
        prediction.push(y);
        residual.push(res);
        feasible.push(is_feasible);
        reason.push(state);
        pred_by_key.insert(key, y);
    }

    for label in &input.labels {
        if !label.value.is_finite() {
            return Err(invalid("labels", ORIGIN, "延迟标签数值必须为有限数"));
        }
        let key = (label.version.clone(), label.event.clone());
        if !pred_by_key.contains_key(&key) {
            return Err(invalid("labels", ORIGIN, "延迟标签找不到对应事件键"));
        }
    }

    let mut revisions: BTreeMap<(String, String), i64> = BTreeMap::new();
    let mut errors: BTreeMap<String, BTreeMap<String, f64>> = input
        .models
        .keys()
        .map(|v| (v.clone(), BTreeMap::new()))
        .collect();
    let init_counts: BTreeMap<String, usize> =
        input.models.keys().map(|v| (v.clone(), 0usize)).collect();

    let mut counts = Vec::with_capacity(input.deliveries.len() + 1);
    let mut mae = Vec::with_capacity(input.deliveries.len() + 1);
    let mut rmse = Vec::with_capacity(input.deliveries.len() + 1);
    let mut actions = Vec::with_capacity(input.deliveries.len());
    counts.push(init_counts);
    mae.push(BTreeMap::new());
    rmse.push(BTreeMap::new());

    for delivery in &input.deliveries {
        let label = input
            .labels
            .get(delivery.label_index)
            .ok_or_else(|| invalid("deliveries", ORIGIN, "label_index 越界"))?;
        if delivery.minute < label.available {
            return Err(invalid("deliveries", ORIGIN, "投递时刻早于化验可用时刻"));
        }
        let key = (label.version.clone(), label.event.clone());
        let previous = revisions.get(&key).copied();
        let mut next_counts = counts.last().expect("已初始化第零帧").clone();
        let mut next_mae = mae.last().expect("已初始化第零帧").clone();
        let mut next_rmse = rmse.last().expect("已初始化第零帧").clone();

        if let Some(prev) = previous
            && label.revision <= prev
        {
            actions.push(if label.revision == prev {
                "duplicate"
            } else {
                "stale"
            });
            counts.push(next_counts);
            mae.push(next_mae);
            rmse.push(next_rmse);
            continue;
        }

        actions.push(if previous.is_none() {
            "accepted"
        } else {
            "revised"
        });
        revisions.insert(key.clone(), label.revision);
        let pred = pred_by_key[&key];
        let version_errors = errors
            .get_mut(&label.version)
            .expect("事件校验已保证版本存在");
        version_errors.insert(label.event.clone(), pred - label.value);
        let (v_mae, v_rmse) = mae_rmse(version_errors.values().copied(), version_errors.len());
        next_counts.insert(label.version.clone(), version_errors.len());
        next_mae.insert(label.version.clone(), v_mae);
        next_rmse.insert(label.version.clone(), v_rmse);

        counts.push(next_counts);
        mae.push(next_mae);
        rmse.push(next_rmse);
    }

    let active_revisions = event_keys
        .iter()
        .map(|[v, e]| revisions.get(&(v.clone(), e.clone())).copied())
        .collect();
    let final_prediction = prediction.clone();

    Ok(EventOutput {
        event_keys,
        contributions,
        prediction,
        final_prediction,
        residual,
        residual_unit: input.bounds.unit.clone(),
        feasible,
        reason,
        actions,
        counts,
        mae,
        rmse,
        active_revisions,
    })
}
