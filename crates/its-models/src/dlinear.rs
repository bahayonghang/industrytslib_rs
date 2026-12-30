//! DLinear 的 CPU float32 预测与可微前向。参数行是预测步，列是历史步。

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write;
use std::sync::Arc;

use candle_core::{CpuStorage, Device, Module, Result, Storage, Tensor, Var};
use candle_nn::Linear;
pub use its_nn::decomposition::check_finite;
use its_nn::decomposition::{Components, moving_average};
use serde::{Deserialize, Serialize};

mod package;
mod prediction;
pub mod workspace;
pub use package::{InferencePackage, TrainingPackage};
pub use prediction::{Backward, FlatPrediction, Pending, Prediction};

pub const ID: &str = "time_series:forecasting:DLinear";
pub type Named = BTreeMap<String, Tensor>;

const SEASONAL: &str = "Linear_Seasonal";
const TREND: &str = "Linear_Trend";
const KEY_CAPACITY: usize = SEASONAL.len() + ".0.weight".len() + usize::MAX.ilog10() as usize;

/// 借用张量，不交出可通过 Candle 原地写入的句柄。数值按逻辑维度拷出。
#[derive(Clone, Copy)]
pub struct TensorView<'a>(&'a Tensor);

impl<'a> From<&'a Tensor> for TensorView<'a> {
    fn from(tensor: &'a Tensor) -> Self {
        Self(tensor)
    }
}

impl TensorView<'_> {
    pub fn dims(&self) -> &[usize] {
        self.0.dims()
    }

    /// 直接从 CPU 存储按逻辑轴序拷出。转置视图只遍历步幅，不构造连续化副本。
    pub fn to_flat_vec(&self) -> Result<Vec<f32>> {
        let (storage, layout) = self.0.storage_and_layout();
        let Storage::Cpu(CpuStorage::F32(values)) = &*storage else {
            candle_core::bail!("仅支持 CPU float32 张量")
        };
        Ok(match layout.contiguous_offsets() {
            Some((start, end)) => values[start..end].to_vec(),
            None => {
                let mut flat = Vec::with_capacity(self.0.elem_count());
                flat.extend(self.0.strided_index().map(|i| values[i]));
                flat
            }
        })
    }

    pub fn to_vec1(&self) -> Result<Vec<f32>> {
        self.0.to_vec1()
    }

    pub fn to_vec2(&self) -> Result<Vec<Vec<f32>>> {
        self.0.to_vec2()
    }

    pub fn to_vec3(&self) -> Result<Vec<Vec<Vec<f32>>>> {
        self.0.to_vec3()
    }

    /// 求新权重，不把原参数或更新方向接到结果的求导图上。
    pub fn subtract(&self, update: &Tensor) -> Result<Tensor> {
        self.0.detach().sub(&update.detach())
    }
}

#[derive(Clone, Copy)]
pub struct NamedView<'a>(&'a Named);

impl<'a> From<&'a Named> for NamedView<'a> {
    fn from(named: &'a Named) -> Self {
        Self(named)
    }
}

impl<'a> NamedView<'a> {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn get(&self, name: &str) -> Option<TensorView<'a>> {
        self.0.get(name).map(TensorView)
    }

    pub fn iter(self) -> impl ExactSizeIterator<Item = (&'a str, TensorView<'a>)> {
        self.0
            .iter()
            .map(|(name, tensor)| (name.as_str(), TensorView(tensor)))
    }

    pub fn same_shapes(self, other: Self) -> bool {
        self.iter()
            .map(|(k, v)| (k, v.0.dims()))
            .eq(other.iter().map(|(k, v)| (k, v.0.dims())))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub seq_len: usize,
    pub pred_len: usize,
    pub moving_avg: usize,
    pub individual: bool,
    pub channels: Vec<String>,
}

struct Forward {
    parts: Components,
    seasonal_projection: Tensor,
    trend_projection: Tensor,
    prediction: Tensor,
}

#[derive(Clone)]
pub struct DLinear {
    config: Arc<Config>,
    // 选优和回滚只保留引用；映射、键和投影数组随最后一个模型引用一起释放。
    parameters: Arc<Named>,
    layers: Arc<[Vec<Linear>; 2]>,
}

impl DLinear {
    pub fn from_named(config: Config, parameters: Named) -> Result<Self> {
        let mut names = HashSet::with_capacity(config.channels.len());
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
        drop(names);
        Self::build(Arc::new(config), parameters)
    }

    /// 训练更新复用已验证的不可变结构，仅替换具名参数。
    pub fn with_parameters(&self, parameters: Named) -> Result<Self> {
        Self::build(Arc::clone(&self.config), parameters)
    }

    fn build(config: Arc<Config>, mut parameters: Named) -> Result<Self> {
        let count = if config.individual {
            config.channels.len()
        } else {
            1
        };
        if parameters.len() != 4 * count {
            candle_core::bail!("DLinear 具名参数数量与投影配置不符")
        }
        let mut name = String::with_capacity(KEY_CAPACITY);
        let mut parameter =
            |branch: &str, i: usize, suffix: &str, shape: &[usize]| -> Result<Tensor> {
                name.clear();
                name.push_str(branch);
                if config.individual {
                    write!(name, ".{i}").unwrap();
                }
                name.push_str(suffix);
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
            let mut layers = Vec::with_capacity(count);
            for i in 0..count {
                let weight = parameter(branch, i, ".weight", &[config.pred_len, config.seq_len])?;
                let bias = parameter(branch, i, ".bias", &[config.pred_len])?;
                layers.push(Linear::new(weight, Some(bias)));
            }
            Ok(layers)
        };
        let seasonal = layers(SEASONAL)?;
        let trend = layers(TREND)?;
        Ok(Self {
            config,
            parameters: Arc::new(parameters),
            layers: Arc::new([seasonal, trend]),
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// 只能读取参数数值，不能用 `Var::set` 获得原权重的写权限。
    ///
    /// ```compile_fail,E0308
    /// use its_models::dlinear::DLinear;
    /// fn rewrite(model: &DLinear) -> candle_core::Result<()> {
    ///     let bias = model.parameters().get("Linear_Trend.bias").unwrap();
    ///     let var = candle_core::Var::from_tensor(bias)?;
    ///     var.set(&var.zeros_like()?)
    /// }
    /// ```
    pub fn parameters(&self) -> NamedView<'_> {
        NamedView(&self.parameters)
    }

    /// 同一结构的参数由构造器连续化；恢复时逐位比较，区分正负零。
    pub fn same_parameters(&self, other: &Self) -> bool {
        self.config == other.config
            && self
                .parameters
                .values()
                .zip(other.parameters.values())
                .all(|(a, b)| {
                    if a.id() == b.id() {
                        return true;
                    }
                    let (a, _) = a.storage_and_layout();
                    let (b, _) = b.storage_and_layout();
                    let (Storage::Cpu(CpuStorage::F32(a)), Storage::Cpu(CpuStorage::F32(b))) =
                        (&*a, &*b)
                    else {
                        return false;
                    };
                    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
                })
    }

    /// 仅为具名权重分区；不含优化器和训练进度。
    pub fn encode(&self) -> Result<Vec<u8>> {
        Ok(safetensors::serialize(self.parameters.as_ref(), None)?)
    }

    pub fn decode(config: Config, bytes: &[u8]) -> Result<Self> {
        let weights = candle_core::safetensors::load_buffer(bytes, &Device::Cpu)?;
        Self::from_named(config, weights.into_iter().collect())
    }

    fn project(&self, x: &Tensor, layers: &[Linear], train: bool) -> Result<Tensor> {
        // 推理不保留求导图；训练变量和可写张量句柄均不离开计算工作区。
        let apply = |layer: &Linear, rows: &Tensor| {
            if train {
                layer.forward(rows)
            } else {
                Linear::new(layer.weight().detach(), layer.bias().map(Tensor::detach)).forward(rows)
            }
        };
        let (batch, length, channels) = x.dims3()?;
        if !self.config.individual {
            let rows = x.t()?.contiguous()?.reshape((batch * channels, length))?;
            return apply(&layers[0], &rows)?
                .reshape((batch, channels, self.config.pred_len))?
                .t();
        }
        let mut columns = Vec::with_capacity(channels);
        for (i, layer) in layers.iter().enumerate() {
            columns.push(apply(layer, &x.narrow(2, i, 1)?.squeeze(2)?.contiguous()?)?);
        }
        Tensor::stack(&columns, 2)
    }

    fn evaluate(&self, input: &Tensor, train: bool) -> Result<Forward> {
        let (_, length, channels) = input.dims3()?;
        if length != self.config.seq_len || channels != self.config.channels.len() {
            candle_core::bail!("历史长度或通道数与模型不符")
        }
        check_finite(input)?;
        let parts = moving_average(input, self.config.moving_avg)?;
        let [seasonal, trend] = self.layers.as_ref();
        let seasonal_projection = self.project(&parts.residual, seasonal, train)?;
        let trend_projection = self.project(&parts.trend, trend, train)?;
        let prediction = seasonal_projection.add(&trend_projection)?;
        check_finite(&prediction)?;
        Ok(Forward {
            parts,
            seasonal_projection,
            trend_projection,
            prediction,
        })
    }

    fn differentiate(&self, input: &Tensor, target: &Tensor) -> Result<prediction::Derivatives> {
        let x = Var::from_tensor(&input.detach())?;
        let mut forward = self.evaluate(&x, true)?;
        if target.dims() != forward.prediction.dims() {
            candle_core::bail!("监督必须与预测的批次、时间和通道逐轴一致")
        }
        check_finite(target)?;
        let mse = candle_nn::loss::mse(&forward.prediction, &target.detach())?;
        check_finite(&mse)?;
        let loss = mse.to_scalar::<f32>()?;
        let grads = mse.backward()?;
        let gradient = |tensor: &Tensor| -> Result<Tensor> {
            let Some(grad) = grads.get(tensor) else {
                candle_core::bail!("缺少 DLinear 反传梯度")
            };
            check_finite(grad)?;
            Ok(grad.detach())
        };
        let input_gradient = gradient(&x)?;
        let mut gradients = Named::new();
        for (name, value) in self.parameters.iter() {
            gradients.insert(name.clone(), gradient(value)?);
        }
        forward.parts.padded = forward.parts.padded.detach();
        forward.parts.trend = forward.parts.trend.detach();
        forward.parts.residual = forward.parts.residual.detach();
        forward.seasonal_projection = forward.seasonal_projection.detach();
        forward.trend_projection = forward.trend_projection.detach();
        forward.prediction = forward.prediction.detach();
        Ok(prediction::Derivatives {
            forward,
            loss,
            input_gradient,
            gradients,
        })
    }
}
