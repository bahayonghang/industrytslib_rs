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

pub fn build_lf_from_window(win: &[Vec<f32>], d_lf: usize) -> Result<Vec<f32>, GraphLfWorldError> {
    let Some(first) = win.first() else {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "window",
            "graph_lf_world",
            "输入窗口不能为空",
        ));
    };
    let n_steps = win.len();
    let n_cols = first.len();
    if n_cols == 0 || win.iter().any(|r| r.len() != n_cols) {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "window",
            "graph_lf_world",
            "输入窗口含空行或列宽不一致",
        ));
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
    Ok(out)
}

pub fn build_lf_seq_from_window(
    win: &[Vec<f32>],
    d_lf: usize,
) -> Result<Vec<Vec<f32>>, GraphLfWorldError> {
    let Some(first) = win.first() else {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "window",
            "graph_lf_world",
            "输入窗口不能为空",
        ));
    };
    let n_cols = first.len();
    if n_cols == 0 || win.iter().any(|r| r.len() != n_cols) {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "window",
            "graph_lf_world",
            "输入窗口含空行或列宽不一致",
        ));
    }
    let mut out = Vec::with_capacity(win.len());
    for (t, row) in win.iter().enumerate() {
        let mut step = Vec::with_capacity(d_lf);
        for j in 0..d_lf {
            let col = j % n_cols;
            let v = (row[col] as f64) + 0.05 * (0.4 * (t as f64) + (j as f64)).sin();
            step.push(v as f32);
        }
        out.push(step);
    }
    Ok(out)
}

pub(crate) fn check_indices(
    indices: &[usize],
    win_count: usize,
    field: &str,
    origin: &str,
) -> Result<(), GraphLfWorldError> {
    if indices.is_empty() || indices.iter().any(|&i| i >= win_count) {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            field,
            origin,
            "窗口索引为空或越界",
        ));
    }
    Ok(())
}

pub(crate) fn slice_batch_3d(
    windows: &[Vec<Vec<f32>>],
    indices: &[usize],
    rows: usize,
    cols: usize,
    field: &str,
    origin: &str,
) -> Result<Tensor, GraphLfWorldError> {
    let cap = indices
        .len()
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(cols))
        .ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                field,
                origin,
                "批次张量元素数溢出",
            )
        })?;
    let mut flat = Vec::with_capacity(cap);
    for &idx in indices {
        let win = windows.get(idx).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                field,
                origin,
                "窗口索引越界",
            )
        })?;
        if win.len() != rows {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                field,
                origin,
                "窗口时间步长度与配置不符",
            ));
        }
        for step in win {
            if step.len() < cols {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    field,
                    origin,
                    "窗口通道宽不足以切片目标通道数",
                ));
            }
            flat.extend_from_slice(&step[..cols]);
        }
    }
    Tensor::from_vec(flat, (indices.len(), rows, cols), &Device::Cpu)
        .map_err(|e| glw_c_err(origin, field, e))
}

pub(crate) fn slice_lf_batch(
    xs: &[Vec<Vec<f32>>],
    indices: &[usize],
    d_lf: usize,
    is_seq: bool,
    seq_len: usize,
    origin: &str,
) -> Result<Tensor, GraphLfWorldError> {
    if is_seq {
        let cap = indices
            .len()
            .checked_mul(seq_len)
            .and_then(|v| v.checked_mul(d_lf))
            .ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    "lf_seq",
                    origin,
                    "低频序列张量元素数溢出",
                )
            })?;
        let mut flat = Vec::with_capacity(cap);
        for &idx in indices {
            let win = xs.get(idx).ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    "lf_seq",
                    origin,
                    "窗口索引越界",
                )
            })?;
            if win.len() != seq_len {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    "lf_seq",
                    origin,
                    "窗口时间步长度与配置不符",
                ));
            }
            for step in build_lf_seq_from_window(win, d_lf)? {
                flat.extend_from_slice(&step);
            }
        }
        Tensor::from_vec(flat, (indices.len(), seq_len, d_lf), &Device::Cpu)
            .map_err(|e| glw_c_err(origin, "lf_seq", e))
    } else {
        let cap = indices.len().checked_mul(d_lf).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "lf_vec",
                origin,
                "低频向量张量元素数溢出",
            )
        })?;
        let mut flat = Vec::with_capacity(cap);
        for &idx in indices {
            let win = xs.get(idx).ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    "lf_vec",
                    origin,
                    "窗口索引越界",
                )
            })?;
            flat.extend_from_slice(&build_lf_from_window(win, d_lf)?);
        }
        Tensor::from_vec(flat, (indices.len(), d_lf), &Device::Cpu)
            .map_err(|e| glw_c_err(origin, "lf_vec", e))
    }
}

pub(crate) fn slice_qual_batch(
    ys_full: &[Vec<Vec<f32>>],
    indices: &[usize],
    pred_len: usize,
    origin: &str,
) -> Result<Tensor, GraphLfWorldError> {
    let cap = indices.len().checked_mul(pred_len).ok_or_else(|| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "ys_qual",
            origin,
            "质量目标张量元素数溢出",
        )
    })?;
    let mut flat = Vec::with_capacity(cap);
    for &idx in indices {
        let win = ys_full.get(idx).ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "ys_qual",
                origin,
                "窗口索引越界",
            )
        })?;
        if win.len() != pred_len {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "ys_qual",
                origin,
                "窗口时间步长度与配置不符",
            ));
        }
        for row in win {
            let first = *row.first().ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    "ys_qual",
                    origin,
                    "质量目标窗口包含空行",
                )
            })?;
            flat.push(((first as f64) * 0.5 + 0.1) as f32);
        }
    }
    Tensor::from_vec(flat, (indices.len(), pred_len, 1), &Device::Cpu)
        .map_err(|e| glw_c_err(origin, "ys_qual", e))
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
    let Some(win_len) = seq_len.checked_add(pred_len) else {
        return (Vec::new(), Vec::new());
    };
    if mc.len() < win_len {
        return (Vec::new(), Vec::new());
    }
    let count = mc.len() - win_len + 1;
    let mut xs = Vec::with_capacity(count);
    let mut ys = Vec::with_capacity(count);
    for i in 0..count {
        xs.push(mc[i..i + seq_len].to_vec());
        ys.push(mc[i + seq_len..i + win_len].to_vec());
    }
    (xs, ys)
}

#[cfg(test)]
mod tests {
    use its_models::graph_lf_world::GraphLfWorldErrorKind;

    use super::{build_lf_from_window, build_lf_seq_from_window, slice_batch_3d, slice_qual_batch};

    #[test]
    fn lf_window_builders_reject_empty_and_jagged_inputs_without_panic() {
        let empty: Vec<Vec<f32>> = vec![];
        assert_eq!(
            build_lf_from_window(&empty, 3).unwrap_err().kind,
            GraphLfWorldErrorKind::InvalidInput
        );
        assert_eq!(
            build_lf_seq_from_window(&empty, 3).unwrap_err().kind,
            GraphLfWorldErrorKind::InvalidInput
        );

        let empty_row = vec![vec![]];
        assert_eq!(
            build_lf_from_window(&empty_row, 3).unwrap_err().kind,
            GraphLfWorldErrorKind::InvalidInput
        );
        assert_eq!(
            build_lf_seq_from_window(&empty_row, 3).unwrap_err().kind,
            GraphLfWorldErrorKind::InvalidInput
        );

        let jagged = vec![vec![1.0_f32, 2.0], vec![3.0]];
        assert_eq!(
            build_lf_from_window(&jagged, 3).unwrap_err().kind,
            GraphLfWorldErrorKind::InvalidInput
        );
        assert_eq!(
            build_lf_seq_from_window(&jagged, 3).unwrap_err().kind,
            GraphLfWorldErrorKind::InvalidInput
        );

        let jagged_empty = vec![vec![1.0_f32], vec![]];
        assert_eq!(
            build_lf_from_window(&jagged_empty, 3).unwrap_err().kind,
            GraphLfWorldErrorKind::InvalidInput
        );
        assert_eq!(
            build_lf_seq_from_window(&jagged_empty, 3).unwrap_err().kind,
            GraphLfWorldErrorKind::InvalidInput
        );

        // 合法矩形窗口（含单步窗口）正常返回。
        let single_row = vec![vec![1.0_f32, 2.0]];
        assert_eq!(build_lf_from_window(&single_row, 3).expect("ok").len(), 3);
        let rect = vec![vec![1.0_f32, 2.0], vec![3.0, 4.0]];
        assert_eq!(build_lf_from_window(&rect, 3).expect("ok").len(), 3);
        assert_eq!(build_lf_seq_from_window(&rect, 3).expect("ok").len(), 2);
    }

    #[test]
    fn batch_slicers_reject_narrow_rows_and_overflow_without_panic() {
        let windows = vec![vec![vec![1.0_f32, 2.0], vec![3.0, 4.0]]];
        let err = slice_batch_3d(&windows, &[0], 2, 3, "bym", "test").unwrap_err();
        assert_eq!(err.kind, GraphLfWorldErrorKind::InvalidInput);

        let row_err = slice_batch_3d(&windows, &[0], 3, 2, "bym", "test").unwrap_err();
        assert_eq!(row_err.kind, GraphLfWorldErrorKind::InvalidInput);

        let ovf_err = slice_batch_3d(&windows, &[0], usize::MAX, 2, "bym", "test").unwrap_err();
        assert_eq!(ovf_err.kind, GraphLfWorldErrorKind::InvalidInput);

        let empty_row_win = vec![vec![vec![]]];
        let qual_err = slice_qual_batch(&empty_row_win, &[0], 1, "test").unwrap_err();
        assert_eq!(qual_err.kind, GraphLfWorldErrorKind::InvalidInput);
    }
}
