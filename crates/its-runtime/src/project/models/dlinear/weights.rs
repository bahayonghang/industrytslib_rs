use std::collections::BTreeMap;
use std::fmt;

use crate::project::number::Checked;
use candle_core::{Device, Tensor};
use its_core::{Error, MemoryPermit, RunContext};
use its_models::dlinear::{DLinear, ID, ImportPlan, Named, workspace};
use serde::de::{Error as _, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};

enum Parameter {
    Weight(Vec<Vec<f32>>),
    Bias(Vec<f32>),
}

pub(super) struct Weights(BTreeMap<String, Parameter>);

// 直接按参数种类读取数值，避免中间 JSON 树。普通映射会静默覆盖重复键。
impl<'de> Deserialize<'de> for Weights {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        struct Parameters;
        impl<'de> Visitor<'de> for Parameters {
            type Value = Weights;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("具名投影参数")
            }

            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Weights, M::Error> {
                let mut values = BTreeMap::new();
                while let Some(key) = map.next_key::<String>()? {
                    let entry = crate::project::vacant_field(&mut values, key)?;
                    let parameter = if entry.key().ends_with(".weight") {
                        Parameter::Weight(map.next_value::<Checked<Vec<Vec<f32>>>>()?.0)
                    } else if entry.key().ends_with(".bias") {
                        Parameter::Bias(map.next_value::<Checked<Vec<f32>>>()?.0)
                    } else {
                        return Err(M::Error::custom(format_args!(
                            "unknown map key `{}`",
                            entry.key()
                        )));
                    };
                    entry.insert(parameter);
                }
                Ok(Weights(values))
            }
        }
        input.deserialize_map(Parameters)
    }
}

fn invalid() -> Error {
    Error::new(
        "invalid_model",
        "weights",
        ID,
        "投影参数名称、形状或数值无效",
    )
}

impl Weights {
    pub(super) fn import(
        self,
        plan: ImportPlan,
        ctx: &RunContext,
    ) -> Result<(DLinear, MemoryPermit), Error> {
        if self.0.len() != plan.parameter_count() {
            return Err(invalid());
        }
        let keys = self.0.keys().map(String::capacity).sum();
        let (metadata, scratch) = workspace::construction(plan.config(), self.0.len(), keys)?;
        let mut resident = ctx.reserve(metadata)?;
        plan.check_shapes(|name, shape| {
            ctx.check()?;
            let valid = match (self.0.get(name), shape) {
                (Some(Parameter::Weight(rows)), &[height, width]) => {
                    rows.len() == height && rows.iter().all(|row| row.len() == width)
                }
                (Some(Parameter::Bias(values)), &[length]) => values.len() == length,
                _ => false,
            };
            if valid { Ok(()) } else { Err(invalid()) }
        })?;
        // 原始嵌套数组归输入许可。额外预留常驻参数、映射及逐个替换变量时的最大矩阵。
        resident.merge(ctx.reserve(workspace::bytes(workspace::parameters(plan.config()))?)?)?;
        let _scratch = ctx.reserve(scratch)?;
        let mut parameters = Named::new();
        for (name, parameter) in self.0 {
            ctx.check()?;
            let tensor = match parameter {
                Parameter::Weight(rows) => {
                    let shape = (plan.config().pred_len, plan.config().seq_len);
                    let mut values = Vec::with_capacity(shape.0 * shape.1);
                    for row in rows {
                        values.extend_from_slice(&row);
                    }
                    Tensor::from_vec(values, shape, &Device::Cpu)
                }
                Parameter::Bias(values) => {
                    Tensor::from_vec(values, plan.config().pred_len, &Device::Cpu)
                }
            }
            .map_err(|_| invalid())?;
            parameters.insert(name, tensor);
        }
        let model = plan.import(parameters).map_err(|_| invalid())?;
        ctx.check()?;
        Ok((model, resident))
    }
}
