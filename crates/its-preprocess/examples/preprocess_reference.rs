//! 从标准输入接收一个在线变换请求，标准输出仅写结果快照。

use its_preprocess::{ColumnState, Transform};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::io;

type Result<T, E = Box<dyn std::error::Error>> = std::result::Result<T, E>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    id: String,
    branch: String,
    inputs: Inputs,
}

#[derive(Deserialize)]
struct Inputs {
    mode: String,
    entrypoint: String,
    constructor: Constructor,
    parameters: Parameters,
    #[serde(flatten)]
    frame: Frame,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Constructor {
    time_column: String,
    missing_threshold: Option<f64>,
}

#[derive(Deserialize)]
struct Parameters {
    columns: Vec<String>,
    #[serde(flatten)]
    algorithm: Algorithm,
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Algorithm {
    Forward {
        limit: Option<usize>,
    },
    Difference {
        order: usize,
        seasonal: bool,
        seasonal_periods: usize,
    },
    Auto {
        order: String,
    },
    Window {
        method: String,
        center: bool,
        window_size: usize,
        weights: Option<Vec<f64>>,
        min_periods: Option<usize>,
    },
    Exponential {
        method: String,
        alpha: f64,
        adjust: bool,
    },
}

impl Algorithm {
    fn transform(
        self,
        id: &str,
        branch: &str,
        entrypoint: &str,
        threshold: Option<f64>,
    ) -> Result<Transform> {
        let entry = entrypoint
            .strip_prefix("industrytslib.utils.ts_process.")
            .ok_or("不支持的对照入口")?;
        match (id, entry, self) {
            (
                "direct:preprocess:impute_forward_fill",
                "missing_values.ForwardFillHandler.handle_missing_values",
                Self::Forward { limit },
            ) if threshold == Some(1.)
                && branch
                    == if limit.is_some() {
                        "limited"
                    } else {
                        "unlimited"
                    } =>
            {
                Ok(Transform::ForwardFill { limit })
            }
            (
                "direct:preprocess:series_difference",
                "stationarity.DifferenceProcessor.auto_difference"
                | "stationarity.DifferenceProcessor.difference",
                Self::Auto { order },
            ) if order == "auto" => Ok(Transform::AutoDifference),
            (
                "direct:preprocess:series_difference",
                "stationarity.DifferenceProcessor.difference",
                Self::Difference {
                    order,
                    seasonal,
                    seasonal_periods,
                },
            ) if threshold.is_none() => {
                let period = seasonal.then_some(seasonal_periods);
                let valid = match branch {
                    "first" => order == 1 && !seasonal,
                    "second" => order == 2 && !seasonal,
                    "seasonal" => seasonal && seasonal_periods > 1,
                    "period_one" => period == Some(1),
                    _ => false,
                };
                if !valid {
                    return Err("差分分支与参数不一致".into());
                }
                Ok(Transform::Difference {
                    order,
                    seasonal_periods: period,
                })
            }
            (
                "direct:preprocess:smooth_moving_average",
                "smoothing.MovingAverageSmoothing.smooth",
                Self::Window {
                    method,
                    center: false,
                    window_size,
                    weights,
                    min_periods: None,
                },
            ) if threshold.is_none() && method == branch => match (branch, weights) {
                ("simple", None) => Ok(Transform::Simple {
                    window: window_size,
                }),
                ("weighted", weights) => Ok(Transform::weighted(window_size, weights)?),
                _ => Err("窗口与权重不匹配".into()),
            },
            (
                "direct:preprocess:smooth_moving_average",
                "smoothing.MovingAverageSmoothing.smooth",
                Self::Exponential {
                    method,
                    alpha,
                    adjust,
                },
            ) if threshold.is_none() && branch == "exponential" && method == branch => {
                Ok(Transform::Exponential { alpha, adjust })
            }
            _ => Err("在线变换参数、入口或分支不受支持".into()),
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    columns: Vec<String>,
    dtypes: Vec<String>,
    values: BTreeMap<String, Vec<Value>>,
    missing: BTreeMap<String, Vec<bool>>,
    nan_indices: BTreeMap<String, Vec<usize>>,
    #[serde(skip_deserializing, skip_serializing_if = "Option::is_none")]
    info: Option<Value>,
}

impl Frame {
    fn validate(&self, time: &str, selected: &[String]) -> Result<()> {
        let rows = self.values.get(time).ok_or("缺少时间列")?.len();
        let count = self.columns.len();
        if rows == 0
            || count != self.dtypes.len()
            || count != self.values.len()
            || count != self.missing.len()
            || count != self.columns.iter().collect::<BTreeSet<_>>().len()
            || selected.is_empty()
            || selected.len() != selected.iter().collect::<BTreeSet<_>>().len()
        {
            return Err("列或行数无效".into());
        }
        for name in &self.columns {
            let values = self.values.get(name).ok_or("缺少值列")?;
            let missing = self.missing.get(name).ok_or("缺少掩码列")?;
            if values.len() != rows
                || missing.len() != rows
                || values.iter().zip(missing).any(|(v, m)| v.is_null() != *m)
            {
                return Err("列长或缺失掩码不匹配".into());
            }
        }
        for name in selected {
            let index = self
                .columns
                .iter()
                .position(|n| n == name)
                .ok_or("未找到所选列")?;
            if name == time
                || self.dtypes[index] != "Float64"
                || self.nan_indices.get(name).is_some_and(|v| !v.is_empty())
            {
                return Err("所选列须为不含 NaN 的数值列".into());
            }
        }
        Ok(())
    }
}

fn update(state: &mut ColumnState, value: &Value) -> Result<Value> {
    let value = if value.is_null() {
        None
    } else {
        Some(value.as_f64().ok_or("输入不是数值")?)
    };
    Ok(Value::from(state.update(value)?.value))
}

fn process(request: Request) -> Result<Frame> {
    let Inputs {
        mode,
        entrypoint,
        constructor,
        parameters,
        mut frame,
    } = request.inputs;
    if mode != "online" {
        return Err("只支持在线变换".into());
    }
    let transform = parameters.algorithm.transform(
        &request.id,
        &request.branch,
        &entrypoint,
        constructor.missing_threshold,
    )?;
    let selected = parameters.columns;
    frame.validate(&constructor.time_column, &selected)?;
    let mut details = BTreeMap::new();
    for name in &selected {
        let mut state = ColumnState::new(transform.clone())?;
        if matches!(transform, Transform::Difference { .. }) {
            // 差分另加一列，不覆盖原始观测。
            let source = &frame.values[name];
            let values = source
                .iter()
                .map(|v| update(&mut state, v))
                .collect::<Result<Vec<_>>>()?;
            let missing = values.iter().map(Value::is_null).collect();
            let info = state.difference_info(name).expect("差分状态包含统计信息");
            if frame.values.contains_key(&info.differenced_column) {
                return Err("差分列与已有列重名".into());
            }
            frame.columns.push(info.differenced_column.clone());
            frame.dtypes.push("Float64".into());
            frame.values.insert(info.differenced_column.clone(), values);
            frame
                .missing
                .insert(info.differenced_column.clone(), missing);
            details.insert(name, info);
        } else {
            let values = frame.values.get_mut(name).ok_or("缺少值列")?;
            let mask = frame.missing.get_mut(name).ok_or("缺少掩码列")?;
            for (value, missing) in values.iter_mut().zip(mask) {
                *value = update(&mut state, value)?;
                *missing = value.is_null();
            }
        }
    }
    if let Transform::Difference {
        order,
        seasonal_periods,
    } = transform
    {
        frame.info = Some(json!({
            "columns": details,
            "summary": {
                "difference_order": order,
                "seasonal_difference": seasonal_periods.is_some(),
                "seasonal_periods": seasonal_periods,
                "total_columns": selected.len(),
                "successful_difference": details.len(),
            }
        }));
    }
    Ok(frame)
}

fn main() -> Result<()> {
    let request = serde_json::from_reader(io::stdin().lock())?;
    serde_json::to_writer(io::stdout().lock(), &process(request)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> Value {
        json!({
            "id": "direct:preprocess:impute_forward_fill", "branch":"limited",
            "inputs": {
                "mode":"online", "entrypoint":"industrytslib.utils.ts_process.missing_values.ForwardFillHandler.handle_missing_values",
                "constructor":{"time_column":"at", "missing_threshold":1.0},
                "parameters":{"columns":["measured"],"limit":1},
                "columns":["other","at","measured"],
                "dtypes":["Float64","Datetime(time_unit='us', time_zone='UTC')","Float64"],
                "values":{"at":["a","b","c","d"],"measured":[null,7.,null,null],"other":[2.,null,null,5.]},
                "missing":{"at":[false,false,false,false],"measured":[true,false,true,true],"other":[false,true,true,false]},
                "nan_indices": {"other":[2]}
            }
        })
    }

    #[test]
    fn only_selected_columns_change_and_time_stays_in_place() {
        let input = request();
        let output =
            serde_json::to_value(process(serde_json::from_value(input.clone()).unwrap()).unwrap())
                .unwrap();
        for key in ["columns", "dtypes", "nan_indices"] {
            assert_eq!(output[key], input["inputs"][key]);
        }
        for key in ["values", "missing"] {
            for column in ["other", "at"] {
                assert_eq!(output[key][column], input["inputs"][key][column]);
            }
        }
        assert_eq!(output["values"]["measured"], json!([null, 7., 7., null]));
        assert_eq!(
            output["missing"]["measured"],
            json!([true, false, false, true])
        );
        assert!(output.get("info").is_none());
    }

    #[test]
    fn automatic_order_cannot_be_interpreted_as_a_fixed_difference() {
        let mut input = request();
        input["id"] = json!("direct:preprocess:series_difference");
        input["branch"] = json!("auto");
        let data = &mut input["inputs"];
        data["entrypoint"] = json!(
            "industrytslib.utils.ts_process.stationarity.DifferenceProcessor.auto_difference"
        );
        data["constructor"] = json!({"time_column":"at"});
        data["parameters"] = json!({"columns":["measured"],"order":"auto"});
        let err = process(serde_json::from_value(input).unwrap())
            .err()
            .unwrap();
        assert_eq!(
            err.downcast_ref::<its_core::Error>().unwrap().code,
            "unsupported_preprocess"
        );
    }

    #[test]
    fn weighted_windows_cannot_read_future_or_misalign_weights() {
        let mut input = request();
        input["id"] = json!("direct:preprocess:smooth_moving_average");
        input["branch"] = json!("weighted");
        let data = &mut input["inputs"];
        data["entrypoint"] =
            json!("industrytslib.utils.ts_process.smoothing.MovingAverageSmoothing.smooth");
        data["constructor"] = json!({"time_column":"at"});
        data["values"]["measured"] = json!([1., 2., 3., 1.]);
        data["missing"]["measured"] = json!([false, false, false, false]);
        data["parameters"] = json!({"columns":["measured"],"method":"weighted","center":false,"window_size":3,"weights":null});
        let output = process(serde_json::from_value(input.clone()).unwrap()).unwrap();
        let value = output.values["measured"][2].as_f64().unwrap();
        assert!((value - 14. / 6.).abs() < 1e-14);
        input["inputs"]["parameters"]["weights"] = json!([1., 2.]);
        assert!(process(serde_json::from_value(input.clone()).unwrap()).is_err());
        input["inputs"]["parameters"]["weights"] = json!([1., 2., 3.]);
        input["inputs"]["parameters"]["center"] = json!(true);
        assert!(process(serde_json::from_value(input).unwrap()).is_err());
    }

    #[test]
    fn online_processing_rejects_future_dependent_or_inconsistent_requests() {
        for (field, value) in [
            ("/inputs/constructor/missing_threshold", json!(0.5)),
            ("/inputs/parameters/columns", json!(["at"])),
            ("/inputs/missing/measured/0", json!(false)),
            ("/inputs/mode", json!("offline")),
            ("/branch", json!("unsupported")),
        ] {
            let mut input = request();
            *input.pointer_mut(field).unwrap() = value;
            assert!(
                process(serde_json::from_value(input).unwrap()).is_err(),
                "{field}"
            );
        }
    }
}
