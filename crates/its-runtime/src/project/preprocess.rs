//! 项目只负责列式快照和 SDK 状态之间的转换，不按对照分支选择算法。

mod config;
mod frame;

use super::{Output, decode, number};
use frame::{Cell, Frame, Info, Selection, Summary};
use its_core::{Error, RunContext};
use its_preprocess::{CleanPlan, CleanStep, ColumnState, Transform};
use serde_json::value::RawValue;
use std::collections::BTreeMap;

pub(super) fn supports(id: &str) -> bool {
    config::entry(id).is_some()
}

fn invalid(field: impl Into<String>, reason: &'static str) -> Error {
    Error::new(
        "invalid_preprocess",
        field,
        "its-runtime.preprocess",
        reason,
    )
}

fn exact_number(field: impl FnOnce() -> String, raw: &RawValue) -> Result<f64, Error> {
    number::float64(raw)
        .ok_or_else(|| invalid(field(), "需要有限的 Float64 数值，整数须能精确表示"))
}

pub(super) fn run(id: &str, input: &[u8], ctx: &RunContext, out: &mut Output) -> Result<(), Error> {
    let mut frame: Frame<'_> = decode(input)?;
    let mut settings = ctx.reserve(size_of::<CleanStep>())?;
    let (names, step) = config::parse(id, &mut frame, ctx, &mut settings)?;
    // 先拒绝非因果组合和非法配置，再读取任何一列的观测和坐标。
    let plan = CleanPlan::new(frame.mode, vec![step]).map_err(config::parameter_path)?;
    let step = &plan.steps()[0];
    let selected = frame.validate(&names, step, ctx)?;
    let _outputs = frame.reserve_outputs(step, &selected, ctx)?;
    match step {
        CleanStep::Causal(transform) => transform_columns(&mut frame, &selected, transform, ctx)?,
        _ => clean_columns(&mut frame, &selected, &plan, ctx)?,
    }
    drop(selected);
    drop(plan);
    drop(settings);
    ctx.check()?;
    out.write(&frame)
}

fn observation_error(mut e: Error, name: &str, row: Option<usize>) -> Error {
    if e.code == "invalid_preprocess" && e.field != "memory_bytes" {
        e.field = match row {
            Some(i) => format!("values.{name}[{i}]"),
            None => format!("values.{name}"),
        };
    }
    e
}

fn transform_columns(
    frame: &mut Frame<'_>,
    selected: &Selection,
    transform: &Transform,
    ctx: &RunContext,
) -> Result<(), Error> {
    let _history = ctx.reserve(transform.requirements(selected.rows)?.1)?;
    let mut details = BTreeMap::new();
    for &i in &selected.indices {
        ctx.check()?;
        let name = &frame.columns[i];
        let mut state = ColumnState::new(transform.clone())?;
        if matches!(transform, Transform::Difference { .. }) {
            let mut values = Vec::with_capacity(selected.rows);
            let mut mask = Vec::with_capacity(selected.rows);
            for (row, value) in frame.values[name].iter().enumerate() {
                if row.is_multiple_of(1024) {
                    ctx.check()?;
                }
                let next = state
                    .update(value.as_f64())
                    .map_err(|e| observation_error(e, name, Some(row)))?
                    .value;
                mask.push(next.is_none());
                values.push(finite(next).map_err(|e| observation_error(e, name, Some(row)))?);
            }
            let info = state.difference_info(name).expect("差分状态具有逐列统计");
            let column = info.differenced_column.clone();
            details.insert(name.clone(), info);
            frame.append(column, "Float64", values, mask)?;
        } else {
            let values = frame.values.get_mut(name).expect("已核对值列");
            let mask = frame.missing.get_mut(name).expect("已核对掩码列");
            for (row, value) in values.iter_mut().enumerate() {
                if row.is_multiple_of(1024) {
                    ctx.check()?;
                }
                let next = state
                    .update(value.as_f64())
                    .map_err(|e| observation_error(e, name, Some(row)))?
                    .value;
                mask[row] = next.is_none();
                *value = finite(next).map_err(|e| observation_error(e, name, Some(row)))?;
            }
        }
    }
    if let Transform::Difference {
        order,
        seasonal_periods,
    } = *transform
    {
        frame.info = Some(Info {
            summary: Summary {
                difference_order: order,
                seasonal_difference: seasonal_periods.is_some(),
                seasonal_periods,
                total_columns: selected.indices.len(),
                successful_difference: details.len(),
            },
            columns: details,
        });
    }
    Ok(())
}

fn finite(value: Option<f64>) -> Result<Cell<'static>, Error> {
    if value.is_some_and(|v| !v.is_finite()) {
        return Err(invalid("values", "变换结果不是有限数"));
    }
    Ok(Cell::Number(value))
}

fn clean_columns(
    frame: &mut Frame<'_>,
    selected: &Selection,
    plan: &CleanPlan,
    ctx: &RunContext,
) -> Result<(), Error> {
    let times = selected
        .times
        .as_ref()
        .map(|(ticks, permit)| (ticks.as_slice(), permit));
    let time = &frame.constructor.0.time_column;
    let run = plan.prepare_columns(ctx, times).map_err(|e| {
        if e.field == "times" {
            observation_error(e, time, None)
        } else {
            e
        }
    })?;
    let (result, scratch) = plan.batch_bytes(ctx, selected.rows)?;
    for &i in &selected.indices {
        // 每次只复制待清洗的一列；SDK 接管结果许可，输出写回快照后释放它。
        let mut permit = ctx.reserve(result + scratch)?;
        let name = &frame.columns[i];
        let mut values = Vec::with_capacity(selected.rows);
        for chunk in frame.values[name].chunks(1024) {
            ctx.check()?;
            values.extend(chunk.iter().map(Cell::as_f64));
        }
        if let Some(indices) = frame.nan_indices.get(name) {
            for &row in indices {
                values[row] = Some(f64::NAN);
            }
        }
        let output = run(values, &mut permit).map_err(|e| {
            let column = if e.field == "times" {
                &frame.constructor.0.time_column
            } else {
                name
            };
            observation_error(e, column, None)
        })?;
        if let Some(detection) = output.detections().first() {
            let flag = format!("{name}_outlier_flag");
            let score = format!("{name}_outlier_score");
            frame.append(
                flag,
                "Boolean",
                detection.flags.iter().copied().map(Cell::Flag).collect(),
                vec![false; selected.rows],
            )?;
            let mut values = vec![Cell::Number(None); selected.rows];
            let mut mask = vec![false; selected.rows];
            let nan = write_cleaned(
                detection.scores.iter().copied().map(Some),
                &mut values,
                &mut mask,
                ctx,
            )?;
            if !nan.is_empty() {
                frame.nan_indices.insert(score.clone(), nan);
            }
            frame.append(score, "Float64", values, mask)?;
        } else {
            let values = frame.values.get_mut(name).expect("已核对值列");
            let mask = frame.missing.get_mut(name).expect("已核对掩码列");
            let nan = write_cleaned(output.values().iter().copied(), values, mask, ctx)?;
            if nan.is_empty() {
                frame.nan_indices.remove(name);
            } else {
                frame.nan_indices.insert(name.clone(), nan);
            }
        }
    }
    Ok(())
}

// SDK 的 Some(NaN) 表示带来源的浮点缺失。它和 None 都写 null，只有前者记入行号。
fn write_cleaned(
    mut output: impl Iterator<Item = Option<f64>> + Clone,
    values: &mut [Cell<'_>],
    mask: &mut [bool],
    ctx: &RunContext,
) -> Result<Vec<usize>, Error> {
    let mut nan = Vec::new();
    for (row, cell) in values.iter_mut().enumerate() {
        if row.is_multiple_of(1024) {
            ctx.check()?;
        }
        let value = output.next().expect("清洗结果与输入等长");
        if value.is_some_and(f64::is_nan) {
            if nan.is_empty() {
                let remaining = output
                    .clone()
                    .filter(|v| v.is_some_and(f64::is_nan))
                    .count();
                nan.reserve_exact(1 + remaining);
            }
            nan.push(row);
            *cell = Cell::Number(None);
        } else {
            *cell = finite(value)?;
        }
        mask[row] = value.is_none_or(f64::is_nan);
    }
    Ok(nan)
}
