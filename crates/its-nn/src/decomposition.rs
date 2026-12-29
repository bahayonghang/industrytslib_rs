use candle_core::{DType, Device, Result, Tensor};

pub struct Components {
    pub padded: Tensor,
    pub trend: Tensor,
    pub residual: Tensor,
}

/// 输入与分量均为 [批次, 时间, 通道]；复制端点也保留在求导图里。
pub fn moving_average(x: &Tensor, window: usize) -> Result<Components> {
    let (batch, length, channels) = x.dims3()?;
    if window.is_multiple_of(2) || x.elem_count() == 0 {
        candle_core::bail!("滑动平均需要非空输入和正奇数窗口")
    }
    if x.dtype() != DType::F32 || !x.device().is_cpu() {
        candle_core::bail!("滑动平均仅支持 CPU float32")
    }
    let radius = window / 2;
    let padded = if radius == 0 {
        x.clone()
    } else {
        let edge = |i| x.narrow(1, i, 1)?.broadcast_as((batch, radius, channels));
        Tensor::cat(&[&edge(0)?, x, &edge(length - 1)?], 1)?
    };
    // 按池化窗口的原始顺序累加，避免前缀差分在大基值上损失精度。
    let mut sum = padded.narrow(1, 0, length)?;
    for offset in 1..window {
        sum = sum.add(&padded.narrow(1, offset, length)?)?;
    }
    let trend = sum.broadcast_div(&Tensor::new(window as f32, &Device::Cpu)?)?;
    Ok(Components {
        padded,
        residual: x.sub(&trend)?,
        trend,
    })
}
