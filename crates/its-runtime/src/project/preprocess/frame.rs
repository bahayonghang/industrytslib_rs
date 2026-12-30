//! 快照的列序由 columns 固定，映射中的键仅用于对齐。浮点缺失另记行号。

use super::{config::Constructor, exact_number, invalid};
use chrono::DateTime;
use its_core::{Error, MemoryPermit, Object, RunContext};
use its_preprocess::{CleanStep, DifferenceInfo, Mode, Transform};
use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{MapAccess, Visitor},
};
use serde_json::value::RawValue;
use std::{collections::BTreeMap, fmt, marker::PhantomData};

// 不能让同名列或同名参数在反序列化时被后一个值覆盖。
fn unique<'de, D, T>(input: D) -> Result<BTreeMap<String, T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct Fields<T>(PhantomData<T>);
    impl<'de, T: Deserialize<'de>> Visitor<'de> for Fields<T> {
        type Value = BTreeMap<String, T>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("键唯一的对象")
        }

        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
            let mut values = BTreeMap::new();
            while let Some((key, value)) = map.next_entry()? {
                if values.insert(key, value).is_some() {
                    return Err(serde::de::Error::custom("字段重复"));
                }
            }
            Ok(values)
        }
    }
    input.deserialize_map(Fields(PhantomData))
}

// 原列借用快照中的完整字面量，避免未选列、差分或检测保留的原列经浮点重编码。
// 仅选中列在整帧检查时缓存一次已核对的数值；变换和清洗不再解析原文。
#[derive(Clone)]
pub(super) enum Cell<'a> {
    Source(&'a RawValue, Option<f64>),
    Number(Option<f64>),
    Flag(bool),
}

impl<'de: 'a, 'a> Deserialize<'de> for Cell<'a> {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        let raw = <&RawValue>::deserialize(input)?;
        if raw.get().starts_with(['[', '{']) {
            return Err(serde::de::Error::custom("单元格必须是标量或空值"));
        }
        Ok(Self::Source(raw, None))
    }
}

impl Serialize for Cell<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Source(raw, _) => raw.serialize(serializer),
            Self::Number(value) => value.serialize(serializer),
            Self::Flag(flag) => flag.serialize(serializer),
        }
    }
}

impl Cell<'_> {
    pub(super) fn as_f64(&self) -> Option<f64> {
        let Self::Source(_, value) = self else {
            unreachable!("只读取已校验的原始观测列")
        };
        *value
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Frame<'a> {
    #[serde(skip_serializing)]
    pub mode: Mode,
    #[serde(skip_serializing)]
    pub entrypoint: String,
    #[serde(borrow, skip_serializing)]
    pub constructor: Object<Constructor<'a>>,
    #[serde(borrow, skip_serializing, deserialize_with = "unique")]
    pub parameters: BTreeMap<String, &'a RawValue>,
    pub columns: Vec<String>,
    dtypes: Vec<String>,
    #[serde(borrow, deserialize_with = "unique")]
    pub values: BTreeMap<String, Vec<Cell<'a>>>,
    #[serde(deserialize_with = "unique")]
    pub missing: BTreeMap<String, Vec<bool>>,
    #[serde(deserialize_with = "unique")]
    pub nan_indices: BTreeMap<String, Vec<usize>>,
    #[serde(skip_deserializing, skip_serializing_if = "Option::is_none")]
    pub info: Option<Info>,
}

#[derive(Serialize)]
pub(super) struct Info {
    pub columns: BTreeMap<String, DifferenceInfo>,
    pub summary: Summary,
}

#[derive(Serialize)]
pub(super) struct Summary {
    pub difference_order: usize,
    pub seasonal_difference: bool,
    pub seasonal_periods: Option<usize>,
    pub total_columns: usize,
    pub successful_difference: usize,
}

const DATETIME: &str = "Datetime(time_unit='us', time_zone='UTC')";

// 普通字符串直接借用；只有含 JSON 转义的文本才需要解码缓冲。
#[derive(Deserialize)]
struct Text<'a>(#[serde(borrow)] std::borrow::Cow<'a, str>);

fn timestamp(dtype: &str, value: &str, field: impl Fn() -> String) -> Result<i64, Error> {
    let bad = || invalid(field(), "时间须为微秒整数或带时区的微秒时间戳");
    match dtype {
        "Int64" => serde_json::from_str(value).map_err(|_| bad()),
        DATETIME => {
            let Text(text) = serde_json::from_str(value).map_err(|_| bad())?;
            // Chrono 只保留到纳秒。先检查原始小数秒，微秒以后的尾零不改变坐标。
            if let Some((_, fraction)) = text.split_once('.')
                && fraction
                    .bytes()
                    .take_while(u8::is_ascii_digit)
                    .skip(6)
                    .any(|d| d != b'0')
            {
                return Err(bad());
            }
            let dt = DateTime::parse_from_rfc3339(&text).map_err(|_| bad())?;
            // 闰秒不能无歧义地映射到 Unix 微秒轴。
            if dt.timestamp_subsec_nanos() >= 1_000_000_000 {
                return Err(bad());
            }
            Ok(dt.timestamp_micros())
        }
        _ => Err(bad()),
    }
}

pub(super) struct Selection {
    pub rows: usize,
    pub indices: Vec<usize>,
    pub times: Option<(Vec<i64>, MemoryPermit)>,
    _index: MemoryPermit,
}

impl<'a> Frame<'a> {
    pub fn validate(
        &mut self,
        names: &[String],
        step: &CleanStep,
        ctx: &RunContext,
    ) -> Result<Selection, Error> {
        let time = &self.constructor.0.time_column;
        let rows = self
            .values
            .get(time)
            .ok_or_else(|| invalid("constructor.time_column", "缺少时间列"))?
            .len();
        let n = self.columns.len();
        if rows == 0 {
            return Err(invalid("values", "快照没有数据行"));
        }
        for (field, len) in [
            ("dtypes", self.dtypes.len()),
            ("values", self.values.len()),
            ("missing", self.missing.len()),
        ] {
            if len != n {
                return Err(invalid(field, "列数与 columns 不一致"));
            }
        }
        if names.is_empty() || names.len() >= n {
            return Err(invalid(
                "parameters.columns",
                "需选择非空观测列，且不能包含时间列",
            ));
        }
        let index = ctx.reserve(n.saturating_mul(2 * size_of::<usize>() + size_of::<bool>()))?;
        let mut sorted: Vec<_> = (0..n).collect();
        sorted.sort_unstable_by_key(|&i| &self.columns[i]);
        if sorted
            .windows(2)
            .any(|pair| self.columns[pair[0]] == self.columns[pair[1]])
        {
            return Err(invalid("columns", "列名重复"));
        }
        if self
            .nan_indices
            .keys()
            .any(|k| !self.values.contains_key(k))
        {
            return Err(invalid("nan_indices", "NaN 行号引用未知列"));
        }
        let mut selected = vec![false; n];
        let mut indices = Vec::with_capacity(names.len());
        for name in names {
            let pos = sorted
                .binary_search_by_key(&name, |&i| &self.columns[i])
                .map_err(|_| invalid("parameters.columns", "所选列不存在"))?;
            let i = sorted[pos];
            if selected[i] || name == time || self.dtypes[i] != "Float64" {
                return Err(invalid(
                    "parameters.columns",
                    "只允许选择不重复的 Float64 观测列",
                ));
            }
            selected[i] = true;
            indices.push(i);
        }
        if matches!(step, CleanStep::Iqr { .. } | CleanStep::ZScore { .. }) {
            // 检测结果按原表顺序追加，差分列则按请求顺序追加。
            indices.sort_unstable();
        }
        let mut times = if step.requires_time() {
            let permit = ctx.reserve(rows.saturating_mul(size_of::<i64>()))?;
            Some((Vec::with_capacity(rows), permit))
        } else {
            None
        };
        for (i, name) in self.columns.iter().enumerate() {
            let dtype = self.dtypes[i].as_str();
            let values = self
                .values
                .get_mut(name)
                .ok_or_else(|| invalid("values", "缺少值列"))?;
            let mask = self
                .missing
                .get(name)
                .ok_or_else(|| invalid("missing", "缺少掩码列"))?;
            if name.trim().is_empty() {
                return Err(invalid("columns", "列名不能为空"));
            }
            if values.len() != rows {
                return Err(invalid("values", "观测行数与时间轴不一致"));
            }
            if mask.len() != rows {
                return Err(invalid("missing", "掩码行数与时间轴不一致"));
            }
            if !matches!(
                dtype,
                "Float64" | "Int64" | "UInt64" | "Boolean" | "String" | DATETIME
            ) || (name == time && !matches!(dtype, "Int64" | DATETIME))
            {
                return Err(invalid(format!("dtypes[{i}]"), "不支持的快照列类型"));
            }
            if let Some(nan) = self.nan_indices.get(name)
                && !nan.is_empty()
                && (dtype != "Float64"
                    || nan.windows(2).any(|p| p[0] >= p[1])
                    || nan.iter().any(|&row| mask.get(row) != Some(&true))
                    || (selected[i] && matches!(step, CleanStep::Causal(_))))
            {
                return Err(invalid("nan_indices", "NaN 位置无效或增量变换不接受 NaN"));
            }
            let mut previous = None;
            for (row, cell) in values.iter_mut().enumerate() {
                if row.is_multiple_of(1024) {
                    ctx.check()?;
                }
                let Cell::Source(raw, observation) = cell else {
                    unreachable!("只校验输入快照")
                };
                let value = raw.get();
                let field = || format!("values.{name}[{row}]");
                if (value == "null") != mask[row] {
                    return Err(invalid(
                        format!("missing.{name}[{row}]"),
                        "空值与缺失掩码错位",
                    ));
                }
                if name == time {
                    let tick = timestamp(dtype, value, field)?;
                    if previous.is_some_and(|last| last >= tick) {
                        return Err(invalid(field(), "时间轴必须严格递增"));
                    }
                    previous = Some(tick);
                    if let Some((ticks, _)) = &mut times {
                        ticks.push(tick);
                    }
                } else if value != "null" {
                    match dtype {
                        "Float64" if selected[i] => *observation = Some(exact_number(field, raw)?),
                        "Float64" if value.parse::<f64>().is_ok_and(f64::is_finite) => {}
                        "Boolean" if matches!(value, "true" | "false") => {}
                        "String" if serde_json::from_str::<Text<'_>>(value).is_ok() => {}
                        "Int64" if serde_json::from_str::<i64>(value).is_ok() => {}
                        "UInt64" if serde_json::from_str::<u64>(value).is_ok() => {}
                        DATETIME => {
                            timestamp(dtype, value, field)?;
                        }
                        _ => return Err(invalid(field(), "观测值与声明类型不匹配")),
                    }
                }
            }
        }
        Ok(Selection {
            rows,
            indices,
            times,
            _index: index,
        })
    }

    pub fn reserve_outputs(
        &mut self,
        step: &CleanStep,
        selected: &Selection,
        ctx: &RunContext,
    ) -> Result<MemoryPermit, Error> {
        let n = selected.indices.len();
        let extra = match step {
            CleanStep::Causal(Transform::Difference { .. }) => n,
            CleanStep::Causal(_) => return ctx.reserve(0),
            CleanStep::Iqr { .. } | CleanStep::ZScore { .. } => n.saturating_mul(2),
            _ => 0,
        };
        let rows = selected.rows;
        let mut bytes = extra
            .saturating_mul(rows)
            .saturating_mul(size_of::<Cell<'_>>() + size_of::<bool>());
        if !matches!(step, CleanStep::Causal(_)) {
            bytes = bytes.saturating_add(n.saturating_mul(rows).saturating_mul(size_of::<usize>()));
        }
        // 计入新增映射的 B 树节点、列头及派生列名。原表的值和掩码由解析许可持有。
        let nodes = |count: usize, value: usize| {
            if count == 0 {
                0
            } else {
                (1 + count / 5)
                    .saturating_mul(11 * (size_of::<String>() + value) + 14 * size_of::<usize>())
            }
        };
        let total = self.columns.len().saturating_add(extra);
        if extra != 0 {
            bytes = bytes
                .saturating_add(total.saturating_mul(2 * size_of::<String>()))
                .saturating_add(nodes(total, size_of::<Vec<Cell<'_>>>()).saturating_mul(2));
        }
        bytes = bytes.saturating_add(if matches!(step, CleanStep::Causal(_)) {
            nodes(n, size_of::<DifferenceInfo>())
        } else {
            nodes(
                self.nan_indices.len().saturating_add(n),
                size_of::<Vec<usize>>(),
            )
        });
        for &i in &selected.indices {
            let name = &self.columns[i];
            let copies = if extra == 0 { 1 } else { 10 };
            bytes = bytes.saturating_add(name.len().saturating_add(64).saturating_mul(copies));
        }
        let permit = ctx.reserve(bytes)?;
        self.columns.reserve_exact(extra);
        self.dtypes.reserve_exact(extra);
        Ok(permit)
    }

    pub fn append(
        &mut self,
        name: String,
        dtype: &str,
        values: Vec<Cell<'a>>,
        missing: Vec<bool>,
    ) -> Result<(), Error> {
        if self.values.contains_key(&name) {
            return Err(invalid("columns", "派生列与原列重名"));
        }
        self.values.insert(name.clone(), values);
        self.missing.insert(name.clone(), missing);
        self.columns.push(name);
        self.dtypes.push(dtype.into());
        Ok(())
    }
}
