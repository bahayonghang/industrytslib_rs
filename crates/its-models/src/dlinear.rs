//! DLinear 的 CPU float32 预测与可微前向。参数行是预测步，列是历史步。

use std::collections::{BTreeMap, HashSet};

use candle_core::{CpuStorage, Device, Module, Result, Storage, Tensor, Var};
use candle_nn::Linear;
use its_nn::decomposition::{Components, moving_average};
use serde::{Deserialize, Serialize};

mod package;
pub use package::TrainingPackage;

pub const ID: &str = "time_series:forecasting:DLinear";
pub type Named = BTreeMap<String, Tensor>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub seq_len: usize,
    pub pred_len: usize,
    pub moving_avg: usize,
    pub individual: bool,
    pub channels: Vec<String>,
}

pub struct Forward {
    pub parts: Components,
    pub seasonal_projection: Tensor,
    pub trend_projection: Tensor,
    pub prediction: Tensor,
}

#[derive(Clone)]
pub struct DLinear {
    config: Config,
    parameters: Named,
    seasonal: Vec<Linear>,
    trend: Vec<Linear>,
}

/// 直接检查底层有效范围，不把整个张量拷出到 Vec。
pub fn check_finite(tensor: &Tensor) -> Result<()> {
    let contiguous = tensor.contiguous()?;
    let (storage, layout) = contiguous.storage_and_layout();
    let Storage::Cpu(CpuStorage::F32(values)) = &*storage else {
        candle_core::bail!("DLinear 仅支持 CPU float32")
    };
    let start = layout.start_offset();
    if !values[start..start + tensor.elem_count()]
        .iter()
        .all(|x| x.is_finite())
    {
        candle_core::bail!("DLinear 张量包含非有限值")
    }
    Ok(())
}

impl DLinear {
    pub fn from_named(config: Config, mut parameters: Named) -> Result<Self> {
        let mut names = HashSet::new();
        if config.seq_len == 0
            || config.pred_len == 0
            || config.moving_avg.is_multiple_of(2)
            || config.channels.is_empty()
            || config
                .channels
                .iter()
                .any(|name| name.trim().is_empty() || !names.insert(name))
        {
            candle_core::bail!("历史和预测长度须为正，窗口须为正奇数，通道名不能为空或重复")
        }
        let count = if config.individual {
            config.channels.len()
        } else {
            1
        };
        if parameters.len() != 4 * count {
            candle_core::bail!("DLinear 具名参数数量与投影配置不符")
        }
        let mut parameter = |name: String, shape: &[usize]| -> Result<Tensor> {
            let Some(value) = parameters.get_mut(&name) else {
                candle_core::bail!("缺少参数 {name}")
            };
            if value.dims() != shape {
                candle_core::bail!("参数 {name} 的维度不符")
            }
            check_finite(value)?;
            *value = Var::from_tensor(&value.detach())?.into_inner();
            Ok(value.clone())
        };
        let mut layers = |branch: &str| -> Result<Vec<Linear>> {
            (0..count)
                .map(|i| {
                    let prefix = if config.individual {
                        format!("{branch}.{i}")
                    } else {
                        branch.into()
                    };
                    let weight = parameter(
                        format!("{prefix}.weight"),
                        &[config.pred_len, config.seq_len],
                    )?;
                    let bias = parameter(format!("{prefix}.bias"), &[config.pred_len])?;
                    Ok(Linear::new(weight, Some(bias)))
                })
                .collect()
        };
        let seasonal = layers("Linear_Seasonal")?;
        let trend = layers("Linear_Trend")?;
        Ok(Self {
            config,
            parameters,
            seasonal,
            trend,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn parameters(&self) -> &Named {
        &self.parameters
    }

    /// 仅为具名权重分区；不含优化器和训练进度。
    pub fn encode(&self) -> Result<Vec<u8>> {
        Ok(safetensors::serialize(&self.parameters, None)?)
    }

    pub fn decode(config: Config, bytes: &[u8]) -> Result<Self> {
        let weights = candle_core::safetensors::load_buffer(bytes, &Device::Cpu)?;
        Self::from_named(config, weights.into_iter().collect())
    }

    fn project(&self, x: &Tensor, layers: &[Linear]) -> Result<Tensor> {
        let (batch, length, channels) = x.dims3()?;
        if !self.config.individual {
            let rows = x.t()?.contiguous()?.reshape((batch * channels, length))?;
            return layers[0]
                .forward(&rows)?
                .reshape((batch, channels, self.config.pred_len))?
                .t();
        }
        let columns = layers
            .iter()
            .enumerate()
            .map(|(i, layer)| layer.forward(&x.narrow(2, i, 1)?.squeeze(2)?.contiguous()?))
            .collect::<Result<Vec<_>>>()?;
        Tensor::stack(&columns, 2)
    }

    pub fn forward(&self, input: &Tensor) -> Result<Forward> {
        let (_, length, channels) = input.dims3()?;
        if length != self.config.seq_len || channels != self.config.channels.len() {
            candle_core::bail!("历史长度或通道数与模型不符")
        }
        check_finite(input)?;
        let parts = moving_average(input, self.config.moving_avg)?;
        let seasonal_projection = self.project(&parts.residual, &self.seasonal)?;
        let trend_projection = self.project(&parts.trend, &self.trend)?;
        let prediction = seasonal_projection.add(&trend_projection)?;
        check_finite(&prediction)?;
        Ok(Forward {
            parts,
            seasonal_projection,
            trend_projection,
            prediction,
        })
    }
}
