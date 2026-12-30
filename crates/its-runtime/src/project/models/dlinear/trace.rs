use its_models::dlinear::{DLinear, TensorView};
use its_train::dlinear::Step;
use serde::ser::{Error as _, SerializeStruct};
use serde::{Serialize, Serializer};

use super::Array;

pub(super) struct Trace<'a> {
    pub step: &'a Step,
    pub model: &'a DLinear,
    pub updated: TensorView<'a>,
    pub reloaded: Array<'a, f64>,
}

struct Values<'a>(TensorView<'a>);

impl Serialize for Values<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let values = self
            .0
            .to_flat_vec()
            .map_err(|_| S::Error::custom("张量导出失败"))?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(S::Error::custom("训练轨迹包含非有限值"));
        }
        Array(&values, self.0.dims()).serialize(serializer)
    }
}

struct Gradients<'a>(&'a Step);
struct Parameters<'a>(&'a DLinear);

impl Serialize for Gradients<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(
            self.0
                .gradients()
                .map(|(name, value)| (name, Values(value))),
        )
    }
}

impl Serialize for Parameters<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(
            self.0
                .parameters()
                .iter()
                .map(|(name, value)| (name, Values(value))),
        )
    }
}

impl Serialize for Trace<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let step = self.step;
        let mut output = serializer.serialize_struct("Trace", 12)?;
        output.serialize_field("padded", &Values(step.padded()))?;
        output.serialize_field("residual", &Values(step.residual()))?;
        output.serialize_field("trend", &Values(step.trend()))?;
        output.serialize_field("seasonal_projection", &Values(step.seasonal_projection()))?;
        output.serialize_field("trend_projection", &Values(step.trend_projection()))?;
        output.serialize_field("prediction", &Values(step.prediction()))?;
        output.serialize_field("loss", &f64::from(step.loss()))?;
        output.serialize_field("input_gradient", &Values(step.input_gradient()))?;
        output.serialize_field("gradients", &Gradients(step))?;
        output.serialize_field("updated_weights", &Parameters(self.model))?;
        output.serialize_field("updated_prediction", &Values(self.updated))?;
        output.serialize_field("reloaded_prediction", &self.reloaded)?;
        output.end()
    }
}
