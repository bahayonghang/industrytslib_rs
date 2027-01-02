//! 可逆实例归一化（`RevIN`），精确匹配上游 `layers/RevIN.py`。

use candle_core::{Result, Tensor};

#[derive(Clone, Debug)]
pub struct RevinStats {
    pub anchor: Tensor,
    pub stdev: Tensor,
}

#[derive(Clone, Debug)]
pub struct RevIN {
    pub num_features: usize,
    pub eps: f64,
    pub subtract_last: bool,
    pub affine_weight: Option<Tensor>,
    pub affine_bias: Option<Tensor>,
}

impl RevIN {
    pub fn norm(&self, x: &Tensor) -> Result<(Tensor, RevinStats)> {
        let (batch, seq_len, features) = x.dims3()?;
        if seq_len == 0 {
            candle_core::bail!("RevIN 输入序列长度不能为 0");
        }
        if features != self.num_features {
            candle_core::bail!(
                "RevIN 输入特征数不符：期望 {}，实际 {features}",
                self.num_features
            );
        }
        // 在 f64 中累加已 detach 的统计量：均值先转 f32 再除以 seq_len as f32 以逐位对齐
        // PyTorch CPU torch.mean 的 f32 除法舍入；方差按 f64 均值中心化以保持常量窗口 var == 0。
        let x_rows = x.detach().contiguous()?.to_vec3::<f32>()?;
        let n_f64 = seq_len as f64;
        let n_f32 = seq_len as f32;
        let mut mean_vals = vec![0.0_f32; batch * features];
        let mut stdev_vals = vec![0.0_f32; batch * features];
        for b in 0..batch {
            for f in 0..features {
                let mut sum = 0.0_f64;
                for row in &x_rows[b] {
                    sum += row[f] as f64;
                }
                let mean = sum / n_f64;
                let mut var_sum = 0.0_f64;
                for row in &x_rows[b] {
                    let d = (row[f] as f64) - mean;
                    var_sum += d * d;
                }
                let var = var_sum / n_f64;
                mean_vals[b * features + f] = (sum as f32) / n_f32;
                stdev_vals[b * features + f] = (var + self.eps).sqrt() as f32;
            }
        }
        let anchor = if self.subtract_last {
            x.narrow(1, seq_len - 1, 1)?.detach()
        } else {
            Tensor::from_vec(mean_vals, (batch, 1, features), x.device())?
        };
        let stdev = Tensor::from_vec(stdev_vals, (batch, 1, features), x.device())?;
        let mut y = x.broadcast_sub(&anchor)?.broadcast_div(&stdev)?;
        if let (Some(w), Some(b)) = (&self.affine_weight, &self.affine_bias) {
            let ws = w.reshape((1, 1, features))?;
            let bs = b.reshape((1, 1, features))?;
            y = y.broadcast_mul(&ws)?.broadcast_add(&bs)?;
        }
        Ok((y, RevinStats { anchor, stdev }))
    }

    pub fn denorm(&self, x: &Tensor, stats: &RevinStats) -> Result<Tensor> {
        let (_, _, features) = x.dims3()?;
        if features != self.num_features {
            candle_core::bail!(
                "RevIN 反归一化特征数不符：期望 {}，实际 {features}",
                self.num_features
            );
        }
        let mut y = x.clone();
        if let (Some(w), Some(b)) = (&self.affine_weight, &self.affine_bias) {
            let ws = w
                .affine(1.0, self.eps * self.eps)?
                .reshape((1, 1, features))?;
            let bs = b.reshape((1, 1, features))?;
            y = y.broadcast_sub(&bs)?.broadcast_div(&ws)?;
        }
        y.broadcast_mul(&stats.stdev)?.broadcast_add(&stats.anchor)
    }

    /// 残差模式反归一化（精确匹配 `qc_mtwave_sme.py::_decode_main_output`）：
    /// 先逆仿射再乘 `stats.stdev`，不加回 `stats.anchor`。
    pub fn denorm_delta(&self, x: &Tensor, stats: &RevinStats) -> Result<Tensor> {
        let (_, _, features) = x.dims3()?;
        if features != self.num_features {
            candle_core::bail!(
                "RevIN denorm_delta 特征数不符：期望 {}，实际 {features}",
                self.num_features
            );
        }
        let mut y = x.clone();
        if let (Some(w), Some(b)) = (&self.affine_weight, &self.affine_bias) {
            let ws = w
                .affine(1.0, self.eps * self.eps)?
                .reshape((1, 1, features))?;
            let bs = b.reshape((1, 1, features))?;
            y = y.broadcast_sub(&bs)?.broadcast_div(&ws)?;
        }
        y.broadcast_mul(&stats.stdev)
    }
}
