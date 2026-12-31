//! 通用时序分类契约（供 #17 `CNN1D` 及后续分类模型 #56 复用）。

use candle_core::Tensor;
use its_core::Error;
use its_nn::conv::softmax_last_dim;
use serde::{Deserialize, Serialize};

const ORIGIN: &str = "classification_contract";

/// 有序类别标签表，拒绝重复或空标签，编码未知标签显式报错。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LabelTable {
    labels: Vec<String>,
}

impl LabelTable {
    pub fn new<S: AsRef<str>>(labels: &[S]) -> Result<Self, Error> {
        if labels.is_empty() {
            return Err(Error::new(
                "invalid_config",
                "label_table",
                ORIGIN,
                "标签表不能为空",
            ));
        }
        let mut out = Vec::with_capacity(labels.len());
        for raw in labels {
            let s = raw.as_ref();
            if s.is_empty() {
                return Err(Error::new(
                    "invalid_config",
                    "label_table",
                    ORIGIN,
                    "标签名不能为空串",
                ));
            }
            if out.iter().any(|existing: &String| existing == s) {
                return Err(Error::new(
                    "invalid_config",
                    "label_table",
                    ORIGIN,
                    format!("标签重复：{s}"),
                ));
            }
            out.push(s.to_owned());
        }
        Ok(Self { labels: out })
    }

    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    pub fn len(&self) -> usize {
        self.labels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    pub fn encode<S: AsRef<str>>(&self, names: &[S]) -> Result<Vec<usize>, Error> {
        let mut out = Vec::with_capacity(names.len());
        for raw in names {
            let s = raw.as_ref();
            let Some(idx) = self.labels.iter().position(|x| x == s) else {
                return Err(Error::new(
                    "unknown_label",
                    "label",
                    ORIGIN,
                    format!("未知分类标签：{s}"),
                ));
            };
            out.push(idx);
        }
        Ok(out)
    }

    pub fn decode(&self, indices: &[usize]) -> Result<Vec<String>, Error> {
        indices
            .iter()
            .map(|&idx| {
                self.labels.get(idx).cloned().ok_or_else(|| {
                    Error::new(
                        "invalid_label",
                        "index",
                        ORIGIN,
                        format!("类别索引越界：{idx} >= {}", self.labels.len()),
                    )
                })
            })
            .collect()
    }
}

/// 严格禁止广播的分类标签形状校验（要求 1D `[batch_size]`）。
pub fn validate_classification_target_shape(
    batch_size: usize,
    target_shape: &[usize],
) -> Result<(), Error> {
    if target_shape.len() != 1 || target_shape[0] != batch_size {
        return Err(Error::new(
            "shape_mismatch",
            "target",
            ORIGIN,
            format!("分类标签形状须为 [{batch_size}]，收到 {target_shape:?}"),
        ));
    }
    Ok(())
}

/// 严格禁止广播的回归标签形状校验（要求完全相等）。
pub fn validate_regression_target_shape(
    pred_shape: &[usize],
    target_shape: &[usize],
) -> Result<(), Error> {
    if pred_shape != target_shape {
        return Err(Error::new(
            "shape_mismatch",
            "target",
            ORIGIN,
            format!("回归标签形状须为 {pred_shape:?}，收到 {target_shape:?}"),
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassificationPrediction {
    pub logits: Vec<Vec<f32>>,
    pub probabilities: Vec<Vec<f32>>,
    pub predicted_indices: Vec<usize>,
    pub predicted_labels: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassificationMetrics {
    pub confusion_matrix: Vec<Vec<i64>>,
    pub macro_f1: f32,
}

/// 按 PyTorch `_macro_f1` 规则计算 logits、softmax 概率、首最大值 argmax、混淆矩阵与 macro-F1。
pub fn evaluate_classification(
    logits: &Tensor,
    targets: &[usize],
    table: &LabelTable,
) -> Result<(ClassificationPrediction, ClassificationMetrics), Error> {
    let (batch, classes) = logits
        .dims2()
        .map_err(|e| Error::new("tensor_error", "logits", ORIGIN, e.to_string()))?;
    if classes != table.len() {
        return Err(Error::new(
            "shape_mismatch",
            "logits",
            ORIGIN,
            format!("logits 类别数 {classes} 与标签表长度 {} 不符", table.len()),
        ));
    }
    validate_classification_target_shape(batch, &[targets.len()])?;
    let probs = softmax_last_dim(logits)
        .map_err(|e| Error::new("tensor_error", "probabilities", ORIGIN, e.to_string()))?;
    let logits_vec = logits
        .to_vec2::<f32>()
        .map_err(|e| Error::new("tensor_error", "logits", ORIGIN, e.to_string()))?;
    let probs_vec = probs
        .to_vec2::<f32>()
        .map_err(|e| Error::new("tensor_error", "probabilities", ORIGIN, e.to_string()))?;

    let mut predicted_indices = Vec::with_capacity(batch);
    let mut confusion = vec![vec![0_i64; classes]; classes];
    for (row, &label) in targets.iter().enumerate() {
        if label >= classes {
            return Err(Error::new(
                "invalid_label",
                "target",
                ORIGIN,
                format!("标签索引越界：{label} >= {classes}"),
            ));
        }
        let mut best_idx = 0usize;
        let mut best_val = logits_vec[row][0];
        for (idx, &v) in logits_vec[row].iter().enumerate().skip(1) {
            if v > best_val {
                best_val = v;
                best_idx = idx;
            }
        }
        predicted_indices.push(best_idx);
        confusion[label][best_idx] += 1;
    }

    let mut f1_sum = 0.0_f32;
    for c in 0..classes {
        let row_sum: i64 = confusion[c].iter().sum();
        let col_sum: i64 = (0..classes).map(|r| confusion[r][c]).sum();
        let denom = (row_sum + col_sum).max(1) as f32;
        f1_sum += (2.0_f32 * confusion[c][c] as f32) / denom;
    }
    let macro_f1 = f1_sum / classes as f32;
    let predicted_labels = table.decode(&predicted_indices)?;
    Ok((
        ClassificationPrediction {
            logits: logits_vec,
            probabilities: probs_vec,
            predicted_indices,
            predicted_labels,
        },
        ClassificationMetrics {
            confusion_matrix: confusion,
            macro_f1,
        },
    ))
}
