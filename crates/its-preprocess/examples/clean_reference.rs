//! 标准输入只接收一个清洗请求；标准输出仅包含重算的完整列快照。

use chrono::DateTime;
use its_core::RunContext;
use its_preprocess::{CleanPlan, CleanStep, Mode};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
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
    mode: Mode,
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
    options: Map<String, Value>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    columns: Vec<String>,
    dtypes: Vec<String>,
    values: BTreeMap<String, Vec<Value>>,
    missing: BTreeMap<String, Vec<bool>>,
    nan_indices: BTreeMap<String, Vec<usize>>,
}

impl Frame {
    fn validate(&self, time: &str, selected: &[String]) -> Result<()> {
        let rows = self.values.get(time).ok_or("缺少时间列")?.len();
        let count = self.columns.len();
        if rows == 0
            || count != self.values.len()
            || count != self.dtypes.len()
            || count != self.missing.len()
            || self.columns.iter().collect::<BTreeSet<_>>().len() != count
            || selected.is_empty()
            || selected.iter().collect::<BTreeSet<_>>().len() != selected.len()
            || selected
                .iter()
                .any(|name| name == time || !self.values.contains_key(name))
        {
            return Err("列选择或行数无效".into());
        }
        for (name, ty) in self.columns.iter().zip(&self.dtypes) {
            let values = self.values.get(name).ok_or("缺少值列")?;
            let mask = self.missing.get(name).ok_or("缺少掩码列")?;
            if values.len() != rows
                || mask.len() != rows
                || values.iter().zip(mask).any(|(v, m)| v.is_null() != *m)
                || (selected.contains(name) && ty != "Float64")
            {
                return Err("列类型、长度或缺失掩码不匹配".into());
            }
        }
        for (name, indices) in &self.nan_indices {
            let mask = self.missing.get(name).ok_or("NaN 列不存在")?;
            if indices.iter().any(|&i| mask.get(i) != Some(&true))
                || indices.windows(2).any(|w| w[0] >= w[1])
            {
                return Err("NaN 行号与缺失掩码不匹配".into());
            }
        }
        Ok(())
    }

    fn numeric(&self, name: &str) -> Result<Vec<Option<f64>>> {
        let mut result = self.values[name]
            .iter()
            .map(|value| {
                if value.is_null() {
                    Ok(None)
                } else {
                    value.as_f64().map(Some).ok_or("数值列包含非数值")
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(indices) = self.nan_indices.get(name) {
            for &i in indices {
                result[i] = Some(f64::NAN);
            }
        }
        Ok(result)
    }

    fn set_numeric(
        &mut self,
        name: String,
        column: impl Iterator<Item = Option<f64>>,
    ) -> Result<()> {
        let mut nan = Vec::new();
        let mut mask = Vec::with_capacity(column.size_hint().0);
        let mut values = Vec::with_capacity(column.size_hint().0);
        for (i, v) in column.enumerate() {
            if v.is_some_and(f64::is_infinite) {
                return Err("输出含无穷值".into());
            }
            if v.is_some_and(f64::is_nan) {
                nan.push(i);
            }
            let value = Value::from(v);
            mask.push(value.is_null());
            values.push(value);
        }
        if nan.is_empty() {
            self.nan_indices.remove(&name);
        } else {
            self.nan_indices.insert(name.clone(), nan);
        }
        self.missing.insert(name.clone(), mask);
        self.values.insert(name, values);
        Ok(())
    }
}

// 分支仅用于校验来源，不决定数值；所有运算参数均由输入提供。
fn parse_step(
    id: &str,
    branch: &str,
    entrypoint: &str,
    constructor: &Constructor,
    mut options: Map<String, Value>,
) -> Result<CleanStep> {
    let id = id
        .strip_prefix("direct:preprocess:")
        .ok_or("规范 ID 无效")?;
    let entry = entrypoint
        .strip_prefix("industrytslib.utils.ts_process.")
        .ok_or("清洗入口无效")?;
    let variant = match (id, entry, branch) {
        (
            "impute_linear",
            "missing_values.LinearInterpolationHandler.handle_missing_values",
            "row" | "time",
        ) => "Linear",
        (
            "impute_spline",
            "missing_values.SplineInterpolationHandler.handle_missing_values",
            "cubic" | "insufficient",
        ) => "ImputeSpline",
        ("outlier_iqr", "outliers.IQROutlierDetector.detect", "spikes" | "edges") => "Iqr",
        ("outlier_zscore", "outliers.ZScoreOutlierDetector.detect", "spikes" | "edges") => "ZScore",
        (
            "smooth_median",
            "smoothing.MedianSmoothing.smooth",
            "odd" | "even" | "gaps" | "centered",
        ) => "Median",
        ("smooth_quantile", "smoothing.QuantileSmoothing.smooth", "linear" | "centered") => {
            "Quantile"
        }
        (
            "smooth_gaussian_kernel",
            "smoothing.GaussianKernelSmoothing.smooth",
            "three" | "full" | "gaps",
        ) => "GaussianKernel",
        ("smooth_loess", "smoothing.LOESSSmoothing.smooth", "full" | "gaps") => "Loess",
        ("smooth_savgol", "smoothing.SavitzkyGolaySmoothing.smooth", "short" | "full" | "gaps") => {
            "SavitzkyGolay"
        }
        ("smooth_spline", "smoothing.SplineSmoothing.smooth", "full" | "gaps") => "SmoothSpline",
        _ => return Err("不支持的清洗 ID、入口或分支".into()),
    };
    if options.contains_key("missing_threshold")
        || id.starts_with("impute_") != constructor.missing_threshold.is_some()
    {
        return Err("缺失比例必须由插补构造参数单独指定".into());
    }
    if let Some(t) = constructor.missing_threshold {
        options.insert("missing_threshold".into(), Value::from(t));
    }
    let tagged = Map::from_iter([(variant.to_owned(), Value::Object(options))]);
    Ok(serde_json::from_value(Value::Object(tagged))?)
}

fn process(request: Request) -> Result<Frame> {
    let Inputs {
        mode,
        entrypoint,
        constructor,
        parameters,
        mut frame,
    } = request.inputs;
    let step = parse_step(
        &request.id,
        &request.branch,
        &entrypoint,
        &constructor,
        parameters.options,
    )?;
    let plan = CleanPlan::new(mode, vec![step])?;
    let selected = parameters.columns;
    let time = &constructor.time_column;
    frame.validate(time, &selected)?;
    let times = match plan.steps()[0] {
        CleanStep::Linear {
            consider_trend: true,
            ..
        }
        | CleanStep::ImputeSpline {
            consider_trend: true,
            ..
        } => Some(
            frame.values[time]
                .iter()
                .map(|v| -> Result<i64> {
                    let text = v.as_str().ok_or("时间列必须为带时区的时间字符串")?;
                    Ok(DateTime::parse_from_rfc3339(text)?.timestamp_micros())
                })
                .collect::<Result<Vec<_>>>()?,
        ),
        _ => None,
    };
    let ctx = RunContext::new(64 << 20, None);
    for i in 0..frame.columns.len() {
        if !selected.contains(&frame.columns[i]) {
            continue;
        }
        let name = frame.columns[i].clone();
        let output = plan.run(&ctx, times.as_deref(), frame.numeric(&name)?)?;
        if let Some(detection) = output.detections().first() {
            let flag = format!("{name}_outlier_flag");
            let score = format!("{name}_outlier_score");
            if frame.values.contains_key(&flag) || frame.values.contains_key(&score) {
                return Err("检测结果与已有列重名".into());
            }
            frame.columns.extend([flag.clone(), score.clone()]);
            frame.dtypes.extend(["Boolean".into(), "Float64".into()]);
            frame
                .missing
                .insert(flag.clone(), vec![false; detection.flags.len()]);
            frame.values.insert(
                flag,
                detection.flags.iter().copied().map(Value::Bool).collect(),
            );
            frame.set_numeric(score, detection.scores.iter().copied().map(Some))?;
        } else {
            frame.set_numeric(name, output.values().iter().copied())?;
        }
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
    use serde_json::json;

    fn request() -> Value {
        json!({
            "id": "direct:preprocess:outlier_zscore", "branch": "edges",
            "inputs": {
                "mode":"offline",
                "entrypoint":"industrytslib.utils.ts_process.outliers.ZScoreOutlierDetector.detect",
                "constructor":{"time_column":"ts"},
                "parameters":{"columns":["a", "b"], "threshold":1.},
                "columns":["b", "ts", "other", "a"],
                "dtypes":["Float64", "Datetime(time_unit='us', time_zone='UTC')", "Float64", "Float64"],
                "values":{"ts":["2000-01-01T00:00:00+00:00", "2000-01-01T00:01:00+00:00", "2000-01-01T00:03:00+00:00", "2000-01-01T00:07:00+00:00"], "a":[0.,0.,9.,null], "b":[4.,null,4.,4.], "other":[null,3.,7.,9.]},
                "missing":{"ts":[false,false,false,false], "a":[false,false,false,true], "b":[false,true,false,false], "other":[true,false,false,false]},
                "nan_indices":{"other":[0], "b":[1]}
            }
        })
    }

    #[test]
    fn time_interpolation_uses_irregular_timestamps_and_rejects_online_mode() {
        let mut input = request();
        input["id"] = json!("direct:preprocess:impute_linear");
        input["branch"] = json!("time");
        let data = &mut input["inputs"];
        data["entrypoint"] = json!(
            "industrytslib.utils.ts_process.missing_values.LinearInterpolationHandler.handle_missing_values"
        );
        data["constructor"]["missing_threshold"] = json!(1.);
        data["parameters"] =
            json!({"columns":["a"],"limit_direction":"both", "limit":null, "consider_trend":true});
        data["values"]["a"] = json!([0., null, 9., null]);
        data["missing"]["a"] = json!([false, true, false, true]);
        let out = process(serde_json::from_value(input.clone()).unwrap()).unwrap();
        assert_eq!(json!(out.values["a"]), json!([0., 3., 9., null]));
        assert_eq!(out.nan_indices["a"], [3]);
        assert_eq!(out.nan_indices["other"], [0]);
        input["inputs"]["mode"] = json!("online");
        assert!(process(serde_json::from_value(input).unwrap()).is_err());
    }
    #[test]
    fn scores_follow_frame_order_and_keep_all_original_columns() {
        let input = request();
        let out = process(serde_json::from_value(input.clone()).unwrap()).unwrap();
        assert_eq!(
            out.columns,
            [
                "b",
                "ts",
                "other",
                "a",
                "b_outlier_flag",
                "b_outlier_score",
                "a_outlier_flag",
                "a_outlier_score"
            ]
        );
        assert_eq!(
            out.dtypes[4..],
            ["Boolean", "Float64", "Boolean", "Float64"]
        );
        assert_eq!(out.nan_indices["a_outlier_score"], [3]);
        assert_eq!(out.nan_indices["b"], [1]);
        assert_eq!(out.nan_indices["other"], [0]);
        assert_eq!(out.missing["a_outlier_score"], [false, false, false, true]);
        assert_eq!(out.values["a_outlier_flag"], [false, false, true, false]);
        for name in ["a", "b", "ts", "other"] {
            assert_eq!(json!(out.values[name]), input["inputs"]["values"][name]);
        }
    }
}
