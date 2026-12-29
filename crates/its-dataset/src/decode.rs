//! 只遍历重载格式的动态字段，不构建 JSON 值树或权重副本。
use super::{Column, Feature, Stats, invalid};
use its_core::{Error, MemoryPermit, RunContext};
use its_preprocess::Transform;
use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::fmt;

#[derive(Clone, Copy, Deserialize, PartialEq)]
#[serde(field_identifier, rename_all = "snake_case")]
enum Field {
    Plan,
    Fit,
    Features,
    Targets,
    Column,
    Transforms,
    #[serde(rename = "Weighted")]
    Weighted,
    Weights,
    Source,
    Signal,
    #[serde(other)]
    Other,
}

#[derive(Clone, Copy)]
enum Layout {
    Fixed,
    Text,
    Record(&'static [(Field, usize, Layout)]),
    Vector(usize, &'static Layout),
}

// 字段名和位置分别覆盖 serde 接受的对象和嵌套结构体序列写法。
use Layout::{Fixed, Record, Text, Vector};
const COLUMN: Layout = Record(&[(Field::Source, 0, Text), (Field::Signal, 1, Text)]);
const WEIGHTED: Layout = Record(&[(Field::Weights, 0, Vector(size_of::<f64>(), &Fixed))]);
const TRANSFORM: Layout = Record(&[(Field::Weighted, 0, WEIGHTED)]);
const FEATURE: Layout = Record(&[
    (Field::Column, 0, COLUMN),
    (
        Field::Transforms,
        1,
        Vector(size_of::<Transform>(), &TRANSFORM),
    ),
]);
const PLAN: Layout = Record(&[
    (Field::Features, 7, Vector(size_of::<Feature>(), &FEATURE)),
    (Field::Targets, 8, Vector(size_of::<Column>(), &COLUMN)),
]);
const FIT: Layout = Record(&[
    (Field::Features, 0, Vector(size_of::<Stats>(), &Fixed)),
    (Field::Targets, 1, Vector(size_of::<Stats>(), &Fixed)),
]);
const SAVED: Layout = Record(&[(Field::Plan, 1, PLAN), (Field::Fit, 2, FIT)]);

struct Measure<'a> {
    layout: Layout,
    bytes: &'a mut usize,
}

impl<'de> DeserializeSeed<'de> for Measure<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, input: D) -> Result<(), D::Error> {
        match self.layout {
            Fixed => IgnoredAny::deserialize(input).map(|_| ()),
            Text => input.deserialize_str(self),
            Vector(..) => input.deserialize_seq(self),
            Record(_) => input.deserialize_any(self),
        }
    }
}

impl<'de> Visitor<'de> for Measure<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("数据集配置字段")
    }

    fn visit_str<E>(self, value: &str) -> Result<(), E> {
        if matches!(self.layout, Text) {
            *self.bytes = self.bytes.saturating_add(value.len());
        }
        Ok(())
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<(), M::Error> {
        let Record(fields) = self.layout else {
            return Err(serde::de::Error::custom("需要数组或字符串"));
        };
        while let Some(key) = map.next_key::<Field>()? {
            let layout = fields.iter().find(|f| f.0 == key).map_or(Fixed, |f| f.2);
            map.next_value_seed(Measure {
                layout,
                bytes: self.bytes,
            })?;
        }
        Ok(())
    }

    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<(), S::Error> {
        let mut count = 0usize;
        loop {
            let layout = match self.layout {
                Vector(_, item) => *item,
                Record(fields) => fields.iter().find(|f| f.1 == count).map_or(Fixed, |f| f.2),
                _ => return Err(serde::de::Error::custom("需要字符串")),
            };
            if seq
                .next_element_seed(Measure {
                    layout,
                    bytes: self.bytes,
                })?
                .is_none()
            {
                break;
            }
            count += 1;
        }
        if let Vector(width, _) = self.layout {
            // JSON 不预告数组长度，serde 逐项 push；这些元素的 Vec 从 4 项开始倍增。
            if count != 0 {
                let capacity = count.next_power_of_two().max(4);
                *self.bytes = self.bytes.saturating_add(capacity.saturating_mul(width));
            }
        }
        Ok(())
    }
}

pub(super) fn reserve(bytes: &[u8], ctx: &RunContext) -> Result<MemoryPermit, Error> {
    let mut heap = 0;
    let scan = Measure {
        layout: SAVED,
        bytes: &mut heap,
    }
    .deserialize(&mut serde_json::Deserializer::from_slice(bytes));
    let permit = ctx.reserve(heap)?;
    scan.map_err(|_| invalid("fit", "参数格式无效"))?;
    Ok(permit)
}
