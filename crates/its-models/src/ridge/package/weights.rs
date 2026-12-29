use std::cell::Cell;
use std::fmt;
use std::marker::PhantomData;
use std::path::Path;

use its_core::{Error, RunContext};
use its_ml::ridge::Ridge;
use serde::de::{DeserializeSeed, Error as _, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};

use super::{Weights, reserve};
use crate::FileSpec;
use crate::payload::payload;

// JSON 没有可信的数组长度提示。只接受配置指定的元素数，交由反序列化器核对紧随其后的 ]。
#[derive(Clone, Copy)]
struct Exact<'a, T> {
    count: usize,
    element: T,
    ctx: &'a RunContext,
}

impl<'de, T: DeserializeSeed<'de> + Copy> DeserializeSeed<'de> for Exact<'_, T> {
    type Value = Vec<T::Value>;

    fn deserialize<D: Deserializer<'de>>(self, input: D) -> Result<Self::Value, D::Error> {
        input.deserialize_seq(self)
    }
}

impl<'de, T: DeserializeSeed<'de> + Copy> Visitor<'de> for Exact<'_, T> {
    type Value = Vec<T::Value>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("与模型维度一致的数组")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut values = Vec::with_capacity(self.count);
        for i in 0..self.count {
            if i.is_multiple_of(4096) {
                self.ctx.check().map_err(A::Error::custom)?;
            }
            let value = seq
                .next_element_seed(self.element)?
                .ok_or_else(|| A::Error::invalid_length(i, &self))?;
            values.push(value);
        }
        Ok(values)
    }
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "lowercase")]
enum Field {
    Coefficients,
    Intercept,
}

struct MatrixReader<'a> {
    features: usize,
    outputs: usize,
    ctx: &'a RunContext,
    field: &'a Cell<&'static str>,
}

impl<'de> Visitor<'de> for MatrixReader<'_> {
    type Value = Weights<Vec<Vec<f64>>, Vec<f64>>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("具名的系数和截距")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let row = Exact {
            count: self.features,
            element: PhantomData::<f64>,
            ctx: self.ctx,
        };
        let mut coefficients = None;
        let mut intercept = None;
        while let Some(key) = map.next_key::<Field>()? {
            match key {
                Field::Coefficients => {
                    self.field.set("coefficients");
                    if coefficients.is_some() {
                        return Err(A::Error::duplicate_field("coefficients"));
                    }
                    coefficients = Some(map.next_value_seed(Exact {
                        count: self.outputs,
                        element: row,
                        ctx: self.ctx,
                    })?);
                }
                Field::Intercept => {
                    self.field.set("intercept");
                    if intercept.is_some() {
                        return Err(A::Error::duplicate_field("intercept"));
                    }
                    intercept = Some(map.next_value_seed(Exact {
                        count: self.outputs,
                        ..row
                    })?);
                }
            }
            self.field.set("weights");
        }
        self.field.set("coefficients");
        let coefficients = coefficients.ok_or_else(|| A::Error::missing_field("coefficients"))?;
        self.field.set("intercept");
        let intercept = intercept.ok_or_else(|| A::Error::missing_field("intercept"))?;
        self.field.set("weights");
        Ok(Weights {
            coefficients,
            intercept,
        })
    }
}

pub(super) fn load(
    directory: &Path,
    file: &FileSpec,
    features: usize,
    outputs: usize,
    ctx: &RunContext,
) -> Result<Ridge, Error> {
    let invalid =
        |field: &str, reason: &str| Error::new("invalid_package", field, &file.path, reason);
    let headers = std::alloc::Layout::array::<Vec<f64>>(outputs)
        .map_err(|_| invalid("coefficients", "系数行数溢出"))?;
    let bytes = features
        .checked_add(1)
        .and_then(|n| n.checked_mul(size_of::<f64>()))
        .and_then(|n| n.checked_mul(outputs))
        .and_then(|n| n.checked_add(headers.size()))
        .ok_or_else(|| invalid("coefficients", "矩阵维度溢出"))?;
    // 行、列和截距均按确切数量分配。另含原始文件及最长数字或转义字段的解析暂存。
    let mut permit = reserve(file, 4, bytes, ctx)?;
    // 每个数字至少占一字节，另有逗号或数组边界。拒绝用极短文件声明超大矩阵。
    if (features * outputs) as u64 > file.length / 2 {
        return Err(invalid("coefficients", "系数维度与文件长度不符"));
    }
    let data = payload(directory, file, Some(ctx))?;
    ctx.check()?;
    let mut input = serde_json::Deserializer::from_slice(&data);
    let field = Cell::new("weights");
    let result = input.deserialize_map(MatrixReader {
        features,
        outputs,
        ctx,
        field: &field,
    });
    ctx.check()?;
    let weights = result.map_err(|e| {
        invalid(
            field.get(),
            &format!(
                "参数、维度或 JSON 格式无效（第 {} 行，第 {} 列）",
                e.line(),
                e.column()
            ),
        )
    })?;
    input
        .end()
        .map_err(|_| invalid("weights", "文件末尾存在多余内容"))?;
    Ridge::from_reserved_parts(weights.coefficients, weights.intercept, ctx, &mut permit).map_err(
        |e| {
            if e.code == "invalid_ridge" {
                invalid(&e.field, &e.reason)
            } else {
                e
            }
        },
    )
}
