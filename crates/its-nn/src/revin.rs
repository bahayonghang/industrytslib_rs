//! 可逆实例归一化（`RevIN`），精确匹配上游 `layers/RevIN.py`。

use candle_core::{Result, Tensor};

use crate::tensor_ops::var_along_dim;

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
        let (_, seq_len, features) = x.dims3()?;
        if seq_len == 0 {
            candle_core::bail!("RevIN 输入序列长度不能为 0");
        }
        if features != self.num_features {
            candle_core::bail!(
                "RevIN 输入特征数不符：期望 {}，实际 {features}",
                self.num_features
            );
        }
        let anchor = if self.subtract_last {
            x.narrow(1, seq_len - 1, 1)?
        } else {
            let denom_n = Tensor::full(seq_len as f32, (1, 1, 1), x.device())?;
            x.sum_keepdim(1)?.broadcast_div(&denom_n)?.detach()
        };
        let stdev = var_along_dim(x, 1, false)?
            .affine(1.0, self.eps)?
            .sqrt()?
            .detach();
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
