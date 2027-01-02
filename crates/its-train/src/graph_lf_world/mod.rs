//! 图预测、TimeMixer、低频条件骨干与 FutureCV 适配器（#25）训练与参考运行器。

use candle_core::{Device, Tensor};
use its_models::graph_lf_world::{GraphLfWorldError, GraphLfWorldErrorKind, InitSpec};
use serde_json::Value;

use crate::mamba::{c_err, multichannel};

pub mod dag;
pub mod fcv_timemixer;
pub mod gcgnet;
pub mod gtfts;
pub mod lfcond_mamba;
pub mod lfcond_patchtst;
pub mod lfcond_timemixer;
pub mod reference;
pub mod timemixer;

pub fn glw_c_err(origin: &str, field: &str, e: candle_core::Error) -> GraphLfWorldError {
    c_err(origin, field, e).into()
}

pub fn parse_init_spec(inputs: &Value, origin: &str) -> Result<InitSpec, GraphLfWorldError> {
    match inputs.get("init_spec") {
        Some(v) => {
            let spec: InitSpec = serde_json::from_value(v.clone()).map_err(|_| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidConfig,
                    "init_spec",
                    origin,
                    "init_spec 字段类型无效或含未知字段",
                )
            })?;
            spec.validate(origin).map_err(GraphLfWorldError::from)?;
            Ok(spec)
        }
        None => Ok(InitSpec::default()),
    }
}

pub fn build_lf_from_window(win: &[Vec<f32>], d_lf: usize) -> Vec<f32> {
    let n_steps = win.len();
    let n_cols = if n_steps > 0 { win[0].len() } else { 0 };
    if n_steps == 0 || n_cols == 0 {
        return vec![0.0; d_lf];
    }
    let mut out = Vec::with_capacity(d_lf);
    for j in 0..d_lf {
        let col = j % n_cols;
        let mean_v: f64 = win.iter().map(|r| r[col] as f64).sum::<f64>() / (n_steps as f64);
        if j == 0 {
            out.push(mean_v as f32);
        } else if j == 1 {
            let half = (n_steps / 2).max(1);
            let m_tail: f64 = win[half..].iter().map(|r| r[col] as f64).sum::<f64>()
                / ((n_steps - half).max(1) as f64);
            let m_head: f64 =
                win[..half].iter().map(|r| r[col] as f64).sum::<f64>() / (half as f64);
            out.push((m_tail - m_head) as f32);
        } else {
            let var: f64 = win
                .iter()
                .map(|r| {
                    let d = (r[col] as f64) - mean_v;
                    d * d
                })
                .sum::<f64>()
                / (n_steps as f64);
            out.push(var.sqrt() as f32);
        }
    }
    out
}

pub fn build_lf_seq_from_window(win: &[Vec<f32>], d_lf: usize) -> Vec<Vec<f32>> {
    let mut out = Vec::with_capacity(win.len());
    for (t, row) in win.iter().enumerate() {
        let mut step = Vec::with_capacity(d_lf);
        for j in 0..d_lf {
            let col = j % row.len();
            let v = (row[col] as f64) + 0.05 * (0.4 * (t as f64) + (j as f64)).sin();
            step.push(v as f32);
        }
        out.push(step);
    }
    out
}

pub fn build_timef_marks_tensor(
    batch: usize,
    seq_len: usize,
    width: usize,
    seed_offset: f64,
    origin: &str,
) -> Result<Tensor, GraphLfWorldError> {
    let total = batch
        .checked_mul(seq_len)
        .and_then(|v| v.checked_mul(width))
        .ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "timef_marks",
                origin,
                "时间标记维度溢出",
            )
        })?;
    let mut data = Vec::with_capacity(total);
    for b in 0..batch {
        for t in 0..seq_len {
            for j in 0..width {
                let v = 0.5 * (0.25 * ((t + b) as f64) + 0.4 * (j as f64) + seed_offset).sin();
                data.push(v as f32);
            }
        }
    }
    Tensor::from_vec(data, (batch, seq_len, width), &Device::Cpu)
        .map_err(|e| glw_c_err(origin, "timef_marks", e))
}

pub fn build_fixed_marks_tensor(
    batch: usize,
    seq_len: usize,
    offset: usize,
    origin: &str,
) -> Result<Tensor, GraphLfWorldError> {
    let total = batch
        .checked_mul(seq_len)
        .and_then(|v| v.checked_mul(5))
        .ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "fixed_marks",
                origin,
                "时间标记维度溢出",
            )
        })?;
    let mut data = Vec::with_capacity(total);
    for b in 0..batch {
        for t in 0..seq_len {
            let k = offset + b * 3 + t;
            data.push(((k % 12) + 1) as f32);
            data.push(((k % 28) + 1) as f32);
            data.push((k % 7) as f32);
            data.push((k % 24) as f32);
            data.push((k % 4) as f32);
        }
    }
    Tensor::from_vec(data, (batch, seq_len, 5), &Device::Cpu)
        .map_err(|e| glw_c_err(origin, "fixed_marks", e))
}

pub fn build_windows(
    series: &[f64],
    seq_len: usize,
    pred_len: usize,
    channels: usize,
    seed_offset: f64,
) -> (Vec<Vec<Vec<f32>>>, Vec<Vec<Vec<f32>>>) {
    let mc = multichannel(series, channels, seed_offset);
    let n = mc.len().saturating_sub(seq_len + pred_len) + 1;
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    if mc.len() >= seq_len + pred_len {
        for i in 0..=(mc.len() - seq_len - pred_len) {
            xs.push(mc[i..i + seq_len].to_vec());
            ys.push(mc[i + seq_len..i + seq_len + pred_len].to_vec());
        }
    }
    (xs, ys)
}
