use std::collections::BTreeMap;

use candle_core::{DType, Device, Result, Tensor};

use super::{AttentionModel, Buffers, Config, Named, PatchKwargs};

pub fn encode(model: &AttentionModel) -> Result<Vec<u8>> {
    let mut tensors: BTreeMap<String, Tensor> = BTreeMap::new();
    for (name, tensor) in model.parameters() {
        tensors.insert(name.clone(), tensor.detach().contiguous()?);
    }
    let buffers = model.buffers();
    for (name, tensor) in buffers.floats {
        tensors.insert(name, tensor.detach().contiguous()?);
    }
    for (name, value) in buffers.ints {
        tensors.insert(name, Tensor::new(value, &Device::Cpu)?);
    }
    for (name, tensor) in model.position_tensors() {
        tensors.insert(name, tensor.detach().contiguous()?);
    }
    Ok(safetensors::serialize(&tensors, None)?)
}

pub fn decode(
    model_name: &str,
    config: Config,
    kwargs: PatchKwargs,
    bytes: &[u8],
) -> Result<AttentionModel> {
    let loaded = candle_core::safetensors::load_buffer(bytes, &Device::Cpu)?;
    let mut weights = Named::new();
    let mut buffers = Buffers::default();
    let mut position_keys = Vec::new();
    for (name, tensor) in loaded {
        if name.ends_with(".pe") {
            if tensor.dtype() != DType::F32 {
                candle_core::bail!("位置表 {name} 须为 float32")
            }
            position_keys.push((name, tensor));
        } else if name.ends_with(".num_batches_tracked") {
            if tensor.dtype() != DType::I64 || tensor.rank() != 0 {
                candle_core::bail!("缓冲 {name} 须为 int64 标量")
            }
            buffers.ints.insert(name, tensor.to_scalar::<i64>()?);
        } else if name.ends_with(".running_mean") || name.ends_with(".running_var") {
            if tensor.dtype() != DType::F32 {
                candle_core::bail!("缓冲 {name} 须为 float32")
            }
            buffers.floats.insert(name, tensor);
        } else {
            weights.insert(name, tensor);
        }
    }
    let model = AttentionModel::from_named(
        model_name,
        config,
        kwargs,
        weights,
        &buffers,
        &BTreeMap::new(),
    )?;
    let expected_positions = model.position_tensors();
    if position_keys.len() != expected_positions.len() {
        candle_core::bail!("检查点位置表数量不符")
    }
    for (name, tensor) in position_keys {
        let Some(expected) = expected_positions.get(&name) else {
            candle_core::bail!("检查点包含多余位置表：{name}")
        };
        if tensor.dims() != expected.dims() {
            candle_core::bail!("检查点位置表 {name} 形状不符")
        }
        let a = tensor.flatten_all()?.to_vec1::<f32>()?;
        let b = expected.flatten_all()?.to_vec1::<f32>()?;
        if a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-6) {
            candle_core::bail!("检查点位置表 {name} 数值不匹配")
        }
    }
    Ok(model)
}
