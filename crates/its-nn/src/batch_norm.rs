//! 一维批归一化算子（供注意力骨干与卷积分类骨干共用）。

use candle_core::{Result, Tensor};

#[derive(Clone, Debug)]
pub struct BatchNormState {
    pub running_mean: Tensor,
    pub running_var: Tensor,
    pub num_batches_tracked: i64,
}

#[derive(Clone, Debug)]
pub struct BatchNorm1d {
    pub weight: Tensor,
    pub bias: Tensor,
    pub state: BatchNormState,
    pub eps: f64,
    pub momentum: f64,
}

impl BatchNorm1d {
    /// 输入形状 `[B, C, L]`；训练态用有偏方差归一化，并按无偏方差更新 `running_var` 与 `num_batches_tracked`。
    pub fn forward(&mut self, x: &Tensor, train: bool) -> Result<Tensor> {
        let (batch, channels, length) = x.dims3()?;
        let w = self.weight.reshape((1, channels, 1))?;
        let b = self.bias.reshape((1, channels, 1))?;
        if train {
            let n = batch * length;
            if n <= 1 {
                candle_core::bail!("BatchNorm1d 训练态需要 B*L > 1，实际 {n}")
            }
            let mean = x
                .sum_keepdim(0)?
                .sum_keepdim(2)?
                .affine(1.0 / n as f64, 0.0)?;
            let diff = x.broadcast_sub(&mean)?;
            let sq_sum = diff.sqr()?.sum_keepdim(0)?.sum_keepdim(2)?;
            let var_biased = sq_sum.affine(1.0 / n as f64, 0.0)?;
            let var_unbiased = sq_sum.affine(1.0 / (n - 1) as f64, 0.0)?;

            let m = self.momentum;
            let bm = mean.detach().reshape(channels)?;
            let vu = var_unbiased.detach().reshape(channels)?;
            self.state.running_mean = self
                .state
                .running_mean
                .detach()
                .affine(1.0 - m, 0.0)?
                .add(&bm.affine(m, 0.0)?)?;
            self.state.running_var = self
                .state
                .running_var
                .detach()
                .affine(1.0 - m, 0.0)?
                .add(&vu.affine(m, 0.0)?)?;
            self.state.num_batches_tracked += 1;

            let denom = var_biased.affine(1.0, self.eps)?.sqrt()?;
            diff.broadcast_div(&denom)?
                .broadcast_mul(&w)?
                .broadcast_add(&b)
        } else {
            let rm = self.state.running_mean.detach().reshape((1, channels, 1))?;
            let rv = self.state.running_var.detach().reshape((1, channels, 1))?;
            let denom = rv.affine(1.0, self.eps)?.sqrt()?;
            x.broadcast_sub(&rm)?
                .broadcast_div(&denom)?
                .broadcast_mul(&w)?
                .broadcast_add(&b)
        }
    }

    pub fn forward_eval(&self, x: &Tensor) -> Result<Tensor> {
        let (_, channels, _) = x.dims3()?;
        let w = self.weight.reshape((1, channels, 1))?;
        let b = self.bias.reshape((1, channels, 1))?;
        let rm = self.state.running_mean.detach().reshape((1, channels, 1))?;
        let rv = self.state.running_var.detach().reshape((1, channels, 1))?;
        let denom = rv.affine(1.0, self.eps)?.sqrt()?;
        x.broadcast_sub(&rm)?
            .broadcast_div(&denom)?
            .broadcast_mul(&w)?
            .broadcast_add(&b)
    }
}

#[derive(Clone, Debug)]
pub struct BatchNorm2d {
    pub weight: Tensor,
    pub bias: Tensor,
    pub state: BatchNormState,
    pub eps: f64,
    pub momentum: f64,
}

impl BatchNorm2d {
    /// 输入形状 `[B, C, H, W]`；训练态用有偏方差归一化，并按无偏方差更新 `running_var` 与 `num_batches_tracked`。
    pub fn forward(&mut self, x: &Tensor, train: bool) -> Result<Tensor> {
        let (batch, channels, h, w_dim) = x.dims4()?;
        let w = self.weight.reshape((1, channels, 1, 1))?;
        let b = self.bias.reshape((1, channels, 1, 1))?;
        if train {
            let n = batch * h * w_dim;
            if n <= 1 {
                candle_core::bail!("BatchNorm2d 训练态需要 B*H*W > 1，实际 {n}")
            }
            let mean = x
                .sum_keepdim(0)?
                .sum_keepdim(2)?
                .sum_keepdim(3)?
                .affine(1.0 / n as f64, 0.0)?;
            let diff = x.broadcast_sub(&mean)?;
            let sq_sum = diff
                .sqr()?
                .sum_keepdim(0)?
                .sum_keepdim(2)?
                .sum_keepdim(3)?;
            let var_biased = sq_sum.affine(1.0 / n as f64, 0.0)?;
            let var_unbiased = sq_sum.affine(1.0 / (n - 1) as f64, 0.0)?;

            let m = self.momentum;
            let bm = mean.detach().reshape(channels)?;
            let vu = var_unbiased.detach().reshape(channels)?;
            self.state.running_mean = self
                .state
                .running_mean
                .detach()
                .affine(1.0 - m, 0.0)?
                .add(&bm.affine(m, 0.0)?)?;
            self.state.running_var = self
                .state
                .running_var
                .detach()
                .affine(1.0 - m, 0.0)?
                .add(&vu.affine(m, 0.0)?)?;
            self.state.num_batches_tracked += 1;

            let denom = var_biased.affine(1.0, self.eps)?.sqrt()?;
            diff.broadcast_div(&denom)?
                .broadcast_mul(&w)?
                .broadcast_add(&b)
        } else {
            self.forward_eval(x)
        }
    }

    pub fn forward_eval(&self, x: &Tensor) -> Result<Tensor> {
        let (_, channels, _, _) = x.dims4()?;
        let w = self.weight.reshape((1, channels, 1, 1))?;
        let b = self.bias.reshape((1, channels, 1, 1))?;
        let rm = self
            .state
            .running_mean
            .detach()
            .reshape((1, channels, 1, 1))?;
        let rv = self
            .state
            .running_var
            .detach()
            .reshape((1, channels, 1, 1))?;
        let denom = rv.affine(1.0, self.eps)?.sqrt()?;
        x.broadcast_sub(&rm)?
            .broadcast_div(&denom)?
            .broadcast_mul(&w)?
            .broadcast_add(&b)
    }
}
