//! 在 JSON 整数字面量仍可借用时，按消费端的实际精度检查；小数和指数按浮点语义解析。

use serde::de::{Error as _, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::value::RawValue;
use std::{fmt, io::Write, marker::PhantomData};

fn exact(raw: &RawValue, value: f64, precision: u32) -> bool {
    if !value.is_finite() {
        return false;
    }
    let text = raw.get();
    if value.abs() < (1_u64 << precision) as f64 || text.contains(['.', 'e', 'E']) {
        return true;
    }
    // JSON 整数没有前导零。按零位小数写回完整整数，避免强转整数时饱和，也不限制在 i128 内。
    // 最大有限 f64 是 309 位整数，另留一位符号；f32 提升为 f64 不损失任何位。
    const CAPACITY: usize = 310;
    let mut digits = [0_u8; CAPACITY];
    let mut rest = &mut digits[..];
    write!(&mut rest, "{value:.0}").expect("有限浮点整数的十进制表示不超过 310 字节");
    let used = CAPACITY - rest.len();
    &digits[..used] == text.as_bytes()
}

pub(super) fn float64(raw: &RawValue) -> Option<f64> {
    let value = raw.get().parse().ok()?;
    exact(raw, value, f64::MANTISSA_DIGITS).then_some(value)
}

// 嵌套窗口逐轴反序列化到最终容器。失败位置由项目解码器记录，不构建中间数值树。
pub(super) struct Checked<T, const CONFIG: bool = false>(pub(super) T);

impl<'de> Deserialize<'de> for Checked<f64> {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        float64(<&RawValue>::deserialize(input)?)
            .map(Self)
            .ok_or_else(|| D::Error::custom("需要有限 Float64 数值，整数须能精确表示"))
    }
}

impl<'de> Deserialize<'de> for Checked<f32> {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        let raw = <&RawValue>::deserialize(input)?;
        raw.get()
            .parse::<f32>()
            .ok()
            .filter(|&value| exact(raw, f64::from(value), f32::MANTISSA_DIGITS))
            .map(Self)
            .ok_or_else(|| D::Error::custom("需要有限 Float32 数值，整数须能精确表示"))
    }
}

// TOML 整数由解析器按有符号 64 位交付。在浮点转换前保留整数，避免容差或动作边界静默舍入。
impl<'de> Deserialize<'de> for Checked<f64, true> {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        struct Scalar;
        impl Visitor<'_> for Scalar {
            type Value = Checked<f64, true>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("浮点数或能精确表示的整数")
            }

            fn visit_f64<E: serde::de::Error>(self, value: f64) -> Result<Self::Value, E> {
                Ok(Checked(value))
            }

            fn visit_i64<E: serde::de::Error>(self, value: i64) -> Result<Self::Value, E> {
                self.visit_i128(i128::from(value))
            }

            fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<Self::Value, E> {
                self.visit_i128(i128::from(value))
            }

            fn visit_i128<E: serde::de::Error>(self, value: i128) -> Result<Self::Value, E> {
                let number = value as f64;
                if number as i128 != value {
                    return Err(E::custom("整数无法精确表示为 Float64"));
                }
                Ok(Checked(number))
            }
        }
        input.deserialize_any(Scalar)
    }
}

impl<'de, T, const N: usize, const CONFIG: bool> Deserialize<'de> for Checked<[T; N], CONFIG>
where
    [Checked<T, CONFIG>; N]: Deserialize<'de>,
{
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        let values = <[Checked<T, CONFIG>; N]>::deserialize(input)?;
        Ok(Checked(values.map(|v| v.0)))
    }
}

impl<'de, T, const CONFIG: bool> Deserialize<'de> for Checked<Vec<T>, CONFIG>
where
    Checked<T, CONFIG>: Deserialize<'de>,
{
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        struct Axis<T, const CONFIG: bool>(PhantomData<T>);
        impl<'de, T, const CONFIG: bool> Visitor<'de> for Axis<T, CONFIG>
        where
            Checked<T, CONFIG>: Deserialize<'de>,
        {
            type Value = Checked<Vec<T>, CONFIG>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("数值数组")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut values = Vec::new();
                while let Some(Checked(value)) = seq.next_element::<Checked<T, CONFIG>>()? {
                    values.push(value);
                }
                Ok(Checked(values))
            }
        }
        input.deserialize_seq(Axis::<T, CONFIG>(PhantomData))
    }
}

pub(super) fn checked<'de, D: Deserializer<'de>, T>(input: D) -> Result<T, D::Error>
where
    Checked<T>: Deserialize<'de>,
{
    Checked::<T>::deserialize(input).map(|value| value.0)
}

pub(super) fn config<'de, D: Deserializer<'de>, T>(input: D) -> Result<T, D::Error>
where
    Checked<T, true>: Deserialize<'de>,
{
    Checked::<T, true>::deserialize(input).map(|value| value.0)
}
