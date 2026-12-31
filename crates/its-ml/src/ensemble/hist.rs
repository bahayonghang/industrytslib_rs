//! `HistGradientBoosting` 原生实现（分箱器、类别位图、`f32` 梯度直方图、早停与缺失路由）。

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use its_core::{Error, MemoryPermit, RunContext};

use super::classic::{TREE_LEAF, TREE_UNDEFINED};
use super::rng::Mt19937;
use super::{
    checkpoint, invalid, multioutput_error, overflow, validate_weights, value_error, weighted_mean,
};

const ALMOST_INF: f64 = 1e300;
const MIN_HESSIAN_TO_SPLIT: f64 = 1e-3;
const MIN_GAIN_TO_SPLIT: f64 = 0.0;
const MAX_LEAF_NODES: usize = 31;

#[derive(Clone, Debug, PartialEq)]
pub struct HistParams {
    pub max_iter: usize,
    pub learning_rate: f64,
    pub max_depth: usize,
    pub min_samples_leaf: usize,
    pub max_bins: usize,
    pub categorical_features: Vec<usize>,
    pub early_stopping: bool,
    pub n_iter_no_change: usize,
    pub tol: f64,
    pub random_state: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HistNode {
    pub feature: i64,
    pub left: i64,
    pub right: i64,
    pub count: usize,
    pub missing_left: bool,
    pub missing_only: bool,
    pub bin_threshold: u8,
    pub bitset_idx: Option<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HistTreeTrace {
    pub nodes: Vec<HistNode>,
    pub thresholds: Vec<Option<f64>>,
    pub node_values: Vec<f64>,
    pub node_weights: Vec<f64>,
    pub leaves: Vec<usize>,
    pub tree_prediction: Vec<f64>,
    pub left_cat_bitsets: Option<Vec<[u32; 8]>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HistTrace {
    pub trees: Vec<HistTreeTrace>,
    pub initial: f64,
    pub bin_seed: u64,
    pub bin_thresholds: Vec<Vec<f64>>,
    pub bin_indices: Vec<Vec<u8>>,
    pub missing_bin: u8,
    pub categories: Option<Vec<Vec<f64>>>,
    pub left_cat_bitsets: Option<Vec<Vec<[u32; 8]>>>,
    pub negative_gradient: Vec<Vec<f64>>,
    pub train_score: Option<Vec<f64>>,
    pub validation_score: Option<Vec<f64>>,
    pub staged: Vec<Vec<f64>>,
    pub prediction: Vec<f64>,
    pub effective_rounds: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BinMapper {
    pub n_features: usize,
    pub max_bins: usize,
    pub missing_bin: u8,
    pub categorical_features: Vec<usize>,
    /// `ColumnTransformer` 重排后：前段为类别列（按原下标升序），后段为数值列。
    pub feature_order: Vec<usize>,
    pub is_categorical_remapped: Vec<bool>,
    pub categories: Vec<Vec<f64>>,
    pub bin_thresholds: Vec<Vec<f64>>,
    pub n_bins_non_missing: Vec<usize>,
}

impl BinMapper {
    pub fn fit(
        x: &[f64],
        rows: usize,
        cols: usize,
        weights: Option<&[f64]>,
        max_bins: usize,
        categorical_features: &[usize],
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        if !(2..=255).contains(&max_bins) {
            return Err(invalid("max_bins", "max_bins 必须在 [2, 255] 内"));
        }
        let mut cat_sorted = categorical_features.to_vec();
        cat_sorted.sort_unstable();
        cat_sorted.dedup();
        if cat_sorted.len() != categorical_features.len() || cat_sorted.iter().any(|&c| c >= cols) {
            return Err(invalid("categorical_features", "类别特征索引重复或越界"));
        }
        let has_cat = !cat_sorted.is_empty();
        let mut feature_order = Vec::with_capacity(cols);
        let mut is_categorical_remapped = vec![false; cols];
        if has_cat {
            for &c in &cat_sorted {
                is_categorical_remapped[feature_order.len()] = true;
                feature_order.push(c);
            }
            for f in 0..cols {
                if cat_sorted.binary_search(&f).is_err() {
                    feature_order.push(f);
                }
            }
        } else {
            feature_order.extend(0..cols);
        }

        let mut categories = Vec::new();
        let mut bin_thresholds = Vec::with_capacity(cols);
        let mut n_bins_non_missing = Vec::with_capacity(cols);
        for (mapped_f, &orig_f) in feature_order.iter().enumerate() {
            ctx.check()?;
            let col: Vec<f64> = (0..rows).map(|r| x[r * cols + orig_f]).collect();
            if is_categorical_remapped[mapped_f] {
                let mut cats: Vec<f64> = col.into_iter().filter(|v| !v.is_nan()).collect();
                cats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
                cats.dedup();
                if cats.len() > max_bins {
                    return Err(value_error(
                        "categorical_features",
                        format!(
                            "ValueError: Categorical feature at index {orig_f} is expected to have a cardinality <= {max_bins} but actually has a cardinality of {}.",
                            cats.len()
                        ),
                    ));
                }
                let encoded: Vec<f64> = (0..cats.len()).map(|i| i as f64).collect();
                n_bins_non_missing.push(encoded.len());
                bin_thresholds.push(encoded);
                categories.push(cats);
            } else {
                let thr = find_binning_thresholds(&col, weights, max_bins)?;
                n_bins_non_missing.push(thr.len() + 1);
                bin_thresholds.push(thr);
            }
        }

        Ok(Self {
            n_features: cols,
            max_bins,
            missing_bin: max_bins as u8,
            categorical_features: cat_sorted,
            feature_order,
            is_categorical_remapped,
            categories,
            bin_thresholds,
            n_bins_non_missing,
        })
    }

    pub fn validate(&self) -> Result<(), Error> {
        if !(2..=255).contains(&self.max_bins) || self.missing_bin != self.max_bins as u8 {
            return Err(invalid("missing_bin", "max_bins 或 missing_bin 不一致"));
        }
        if self.n_features == 0
            || self.feature_order.len() != self.n_features
            || self.is_categorical_remapped.len() != self.n_features
            || self.bin_thresholds.len() != self.n_features
            || self.n_bins_non_missing.len() != self.n_features
        {
            return Err(invalid("bin_thresholds", "分箱器特征维度不一致"));
        }
        let n_cats = self.is_categorical_remapped.iter().filter(|&&c| c).count();
        if self.categories.len() != n_cats {
            return Err(invalid("categories", "类别表数量与类别特征数不符"));
        }
        let mut seen = vec![false; self.n_features];
        for &idx in &self.feature_order {
            if idx >= self.n_features || seen[idx] {
                return Err(invalid("bin_thresholds", "feature_order 含重复或越界索引"));
            }
            seen[idx] = true;
        }
        let mut cat_slot = 0usize;
        for (f, thrs) in self.bin_thresholds.iter().enumerate() {
            if thrs.iter().any(|v| !v.is_finite()) || thrs.windows(2).any(|w| w[0] >= w[1]) {
                return Err(invalid("bin_thresholds", "分箱阈值必须严格递增且有限"));
            }
            let expected = if self.is_categorical_remapped[f] {
                let len = self.categories[cat_slot].len();
                cat_slot += 1;
                len
            } else {
                thrs.len() + 1
            };
            if self.n_bins_non_missing[f] != expected {
                return Err(invalid("bin_thresholds", "非缺失分箱数与阈值表不符"));
            }
        }
        Ok(())
    }

    pub fn preprocess_row(&self, raw: &[f64], out: &mut [f64]) {
        let mut cat_slot = 0usize;
        for (mapped_f, &orig_f) in self.feature_order.iter().enumerate() {
            let v = raw[orig_f];
            if self.is_categorical_remapped[mapped_f] {
                out[mapped_f] = if v.is_nan() {
                    f64::NAN
                } else {
                    self.categories[cat_slot]
                        .iter()
                        .position(|&c| c == v)
                        .map_or(f64::NAN, |i| i as f64)
                };
                cat_slot += 1;
            } else {
                out[mapped_f] = v;
            }
        }
    }

    pub fn transform(&self, x: &[f64], rows: usize) -> Vec<Vec<u8>> {
        let mut pre = vec![0.0; self.n_features];
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            self.preprocess_row(&x[r * self.n_features..(r + 1) * self.n_features], &mut pre);
            let mut binned = Vec::with_capacity(self.n_features);
            for (f, &v) in pre.iter().enumerate() {
                if v.is_nan() {
                    binned.push(self.missing_bin);
                } else if self.is_categorical_remapped[f] {
                    binned.push(v as u8);
                } else {
                    let thrs = &self.bin_thresholds[f];
                    binned.push(thrs.partition_point(|&t| t < v) as u8);
                }
            }
            out.push(binned);
        }
        out
    }

    fn has_categorical(&self) -> bool {
        !self.categorical_features.is_empty()
    }
}

fn weighted_percentile_avg(sorted_vals: &[f64], sorted_w: &[f64], p_rank: f64) -> f64 {
    let mut cdf = Vec::with_capacity(sorted_w.len());
    let mut acc = 0.0;
    for &w in sorted_w {
        acc += w;
        cdf.push(acc);
    }
    let total = *cdf.last().expect("non-empty weights");
    let mut adj = p_rank / 100.0 * total;
    if adj == 0.0 {
        adj = f64::from_bits(1);
    }
    let max_idx = sorted_vals.len() - 1;
    let idx = cdf.partition_point(|&c| c < adj).min(max_idx);
    let frac_above = cdf[idx] - adj;
    if frac_above > f64::EPSILON {
        sorted_vals[idx]
    } else {
        let next_idx = (idx + 1).min(max_idx);
        (sorted_vals[idx] + sorted_vals[next_idx]) / 2.0
    }
}

fn find_binning_thresholds(
    col: &[f64],
    weights: Option<&[f64]>,
    max_bins: usize,
) -> Result<Vec<f64>, Error> {
    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(col.len());
    for (i, &v) in col.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        let w = weights.map_or(1.0, |ws| ws[i]);
        if w == 0.0 {
            continue;
        }
        pairs.push((v, w));
    }
    if pairs.is_empty() {
        return Ok(Vec::new());
    }
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    let mut distinct = Vec::new();
    for &(v, _) in &pairs {
        if distinct.last() != Some(&v) {
            distinct.push(v);
        }
    }
    if distinct.len() <= 1 {
        return Ok(Vec::new());
    }
    let mut thresholds = if distinct.len() <= max_bins {
        distinct
            .windows(2)
            .map(|w| (w[0] + w[1]) / 2.0)
            .collect::<Vec<_>>()
    } else {
        let vals: Vec<f64> = pairs.iter().map(|&(v, _)| v).collect();
        let ws: Vec<f64> = pairs.iter().map(|&(_, w)| w).collect();
        (1..max_bins)
            .map(|i| {
                let p = 100.0 * (i as f64) / (max_bins as f64);
                weighted_percentile_avg(&vals, &ws, p)
            })
            .collect()
    };
    thresholds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    thresholds.dedup();
    for t in &mut thresholds {
        if *t > ALMOST_INF {
            *t = ALMOST_INF;
        }
    }
    Ok(thresholds)
}

#[derive(Debug)]
pub struct HistTree {
    n_features: usize,
    nodes: Vec<HistNode>,
    raw_thresholds: Vec<f64>,
    values: Vec<f64>,
    left_cat_bitsets: Vec<[u32; 8]>,
    _permit: MemoryPermit,
}

impl HistTree {
    pub fn from_parts(
        n_features: usize,
        nodes: Vec<HistNode>,
        thresholds: Vec<Option<f64>>,
        values: Vec<f64>,
        left_cat_bitsets: Vec<[u32; 8]>,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        let n = nodes.len();
        if n_features == 0 || n == 0 || thresholds.len() != n || values.len() != n {
            return Err(invalid("nodes", "HistTree 节点数组长度不一致"));
        }
        let mut raw_thresholds = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        let mut stack = vec![0usize];
        while let Some(idx) = stack.pop() {
            checkpoint(idx, ctx)?;
            if idx >= n || seen[idx] {
                return Err(invalid("nodes", "HistTree 节点索引越界或成环"));
            }
            seen[idx] = true;
            let node = &nodes[idx];
            if node.left == TREE_LEAF && node.right == TREE_LEAF {
                if node.feature != TREE_UNDEFINED || node.missing_only || node.bitset_idx.is_some()
                {
                    return Err(invalid("nodes", "HistTree 叶节点字段非法"));
                }
            } else {
                if node.feature < 0 || node.feature as usize >= n_features {
                    return Err(invalid("nodes", "HistTree 分裂特征越界"));
                }
                if node.left <= idx as i64
                    || node.right <= idx as i64
                    || node.left as usize >= n
                    || node.right as usize >= n
                {
                    return Err(invalid("nodes", "HistTree 子节点索引非法"));
                }
                if let Some(bi) = node.bitset_idx
                    && bi >= left_cat_bitsets.len()
                {
                    return Err(invalid("left_cat_bitsets", "位图索引越界"));
                }
                stack.push(node.right as usize);
                stack.push(node.left as usize);
            }
        }
        if seen.iter().any(|&v| !v) {
            return Err(invalid("nodes", "HistTree 存在不可达节点"));
        }
        for i in 0..n {
            if !values[i].is_finite() {
                return Err(invalid("node_value", "HistTree 节点值非有限"));
            }
            let node = &nodes[i];
            let thr = if node.left == TREE_LEAF || node.bitset_idx.is_some() {
                0.0
            } else if node.missing_only {
                if thresholds[i].is_some() {
                    return Err(invalid("threshold", "missing_only 节点阈值必须为空"));
                }
                f64::INFINITY
            } else {
                let t =
                    thresholds[i].ok_or_else(|| invalid("threshold", "数值分裂节点缺少阈值"))?;
                if !t.is_finite() {
                    return Err(invalid("threshold", "数值分裂节点阈值非有限"));
                }
                t
            };
            raw_thresholds.push(thr);
        }
        let bytes = n
            .checked_mul(size_of::<HistNode>() + size_of::<f64>() * 2)
            .and_then(|b| b.checked_add(left_cat_bitsets.capacity() * size_of::<[u32; 8]>()))
            .ok_or_else(overflow)?;
        let permit = ctx.reserve(bytes)?;
        Ok(Self {
            n_features,
            nodes,
            raw_thresholds,
            values,
            left_cat_bitsets,
            _permit: permit,
        })
    }

    pub fn nodes(&self) -> &[HistNode] {
        &self.nodes
    }

    pub fn thresholds(&self) -> Vec<Option<f64>> {
        self.nodes
            .iter()
            .zip(&self.raw_thresholds)
            .map(|(n, &t)| {
                if n.left == TREE_LEAF || n.missing_only {
                    None
                } else {
                    Some(t)
                }
            })
            .collect()
    }

    pub fn node_values(&self) -> &[f64] {
        &self.values
    }

    pub fn left_cat_bitsets(&self) -> &[[u32; 8]] {
        &self.left_cat_bitsets
    }

    pub fn apply_preprocessed(&self, pre: &[f64]) -> Result<usize, Error> {
        if pre.len() != self.n_features {
            return Err(invalid("design", "预测特征数与直方图树不符"));
        }
        let mut idx = 0usize;
        loop {
            let node = &self.nodes[idx];
            if node.left == TREE_LEAF {
                return Ok(idx);
            }
            let val = pre[node.feature as usize];
            let go_left = if val.is_nan() {
                node.missing_left
            } else if let Some(bi) = node.bitset_idx {
                let code = val as usize;
                code < 256 && (self.left_cat_bitsets[bi][code / 32] & (1u32 << (code % 32))) != 0
            } else if node.missing_only {
                true
            } else {
                val <= self.raw_thresholds[idx]
            };
            idx = if go_left {
                node.left as usize
            } else {
                node.right as usize
            };
        }
    }
}

#[derive(Clone, Debug)]
struct SplitInfo {
    gain: f64,
    feature: usize,
    bin_idx: u8,
    missing_left: bool,
    is_categorical: bool,
    left_cat_bitset: [u32; 8],
    g_left: f64,
    h_left: f64,
    g_right: f64,
    h_right: f64,
    val_left: f64,
    val_right: f64,
}

#[derive(Clone, Copy, Default)]
struct HistBin {
    g: f64,
    h: f64,
    count: usize,
}

struct GrowNode {
    depth: usize,
    samples: Vec<usize>,
    sum_g: f64,
    sum_h: f64,
    value: f64,
    is_leaf: bool,
    split: Option<SplitInfo>,
    left: Option<usize>,
    right: Option<usize>,
}

struct HeapItem {
    gain: f64,
    order: usize,
    node_idx: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.gain == other.gain && self.order == other.order
    }
}

impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.gain
            .partial_cmp(&other.gain)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.order.cmp(&self.order))
    }
}

fn bitset_set(bits: &mut [u32; 8], idx: usize) {
    if idx < 256 {
        bits[idx / 32] |= 1u32 << (idx % 32);
    }
}

fn bitset_has(bits: &[u32; 8], idx: usize) -> bool {
    idx < 256 && (bits[idx / 32] & (1u32 << (idx % 32))) != 0
}

fn compute_histograms(
    binned: &[Vec<u8>],
    samples: &[usize],
    grad: &[f32],
    hess: &[f32],
    n_features: usize,
    n_bins: usize,
) -> Vec<Vec<HistBin>> {
    let mut hists = vec![vec![HistBin::default(); n_bins]; n_features];
    for &row in samples {
        let g = f64::from(grad[row]);
        let h = f64::from(hess[row]);
        let br = &binned[row];
        for f in 0..n_features {
            let b = &mut hists[f][br[f] as usize];
            b.g += g;
            b.h += h;
            b.count += 1;
        }
    }
    hists
}

fn find_best_split(
    hists: &[Vec<HistBin>],
    mapper: &BinMapper,
    has_missing: &[bool],
    sum_g: f64,
    sum_h: f64,
    n_samples: usize,
    min_samples_leaf: usize,
) -> Option<SplitInfo> {
    let parent_score = sum_g * sum_g / sum_h;
    let miss_bin = mapper.missing_bin as usize;
    let mut best: Option<SplitInfo> = None;

    for f in 0..mapper.n_features {
        let n_non_miss = mapper.n_bins_non_missing[f];
        if n_non_miss == 0 {
            continue;
        }
        let hist = &hists[f];
        let miss = hist[miss_bin];
        let f_has_miss = has_missing[f];

        if mapper.is_categorical_remapped[f] {
            let mut active: Vec<usize> = (0..n_non_miss).filter(|&b| hist[b].count > 0).collect();
            if active.is_empty() {
                continue;
            }
            active.sort_by(|&a, &b| {
                let ra = hist[a].g / hist[a].h;
                let rb = hist[b].g / hist[b].h;
                ra.partial_cmp(&rb).unwrap_or(Ordering::Equal)
            });
            let mut scan = |miss_left: bool, order: &[usize]| {
                if miss_left {
                    let mut bits = [0u32; 8];
                    for &b in order {
                        bitset_set(&mut bits, b);
                    }
                    let mut g_r = 0.0;
                    let mut h_r = 0.0;
                    let mut c_r = 0usize;
                    for &b in order.iter().rev() {
                        bits[b / 32] &= !(1u32 << (b % 32));
                        g_r += hist[b].g;
                        h_r += hist[b].h;
                        c_r += hist[b].count;
                        let g_l = sum_g - g_r;
                        let h_l = sum_h - h_r;
                        let c_l = n_samples - c_r;
                        if c_l < min_samples_leaf || c_r < min_samples_leaf {
                            continue;
                        }
                        if h_l < MIN_HESSIAN_TO_SPLIT || h_r < MIN_HESSIAN_TO_SPLIT {
                            continue;
                        }
                        let gain = g_l * g_l / h_l + g_r * g_r / h_r - parent_score;
                        if gain > MIN_GAIN_TO_SPLIT
                            && best.as_ref().is_none_or(|cur| gain > cur.gain)
                        {
                            best = Some(SplitInfo {
                                gain,
                                feature: f,
                                bin_idx: 0,
                                missing_left: true,
                                is_categorical: true,
                                left_cat_bitset: bits,
                                g_left: g_l,
                                h_left: h_l,
                                g_right: g_r,
                                h_right: h_r,
                                val_left: -g_l / h_l,
                                val_right: -g_r / h_r,
                            });
                        }
                    }
                } else {
                    let mut g_l = 0.0;
                    let mut h_l = 0.0;
                    let mut c_l = 0usize;
                    let mut bits = [0u32; 8];
                    for &b in order {
                        bitset_set(&mut bits, b);
                        g_l += hist[b].g;
                        h_l += hist[b].h;
                        c_l += hist[b].count;
                        let c_r = n_samples - c_l;
                        if c_l < min_samples_leaf || c_r < min_samples_leaf {
                            continue;
                        }
                        let g_r = sum_g - g_l;
                        let h_r = sum_h - h_l;
                        if h_l < MIN_HESSIAN_TO_SPLIT || h_r < MIN_HESSIAN_TO_SPLIT {
                            continue;
                        }
                        let gain = g_l * g_l / h_l + g_r * g_r / h_r - parent_score;
                        if gain > MIN_GAIN_TO_SPLIT
                            && best.as_ref().is_none_or(|cur| gain > cur.gain)
                        {
                            best = Some(SplitInfo {
                                gain,
                                feature: f,
                                bin_idx: 0,
                                missing_left: false,
                                is_categorical: true,
                                left_cat_bitset: bits,
                                g_left: g_l,
                                h_left: h_l,
                                g_right: g_r,
                                h_right: h_r,
                                val_left: -g_l / h_l,
                                val_right: -g_r / h_r,
                            });
                        }
                    }
                }
            };
            scan(false, &active);
            if f_has_miss {
                scan(true, &active);
            }
            continue;
        }

        let directions: &[bool] = if f_has_miss { &[false, true] } else { &[false] };
        for &miss_left in directions {
            let mut g_l = if miss_left { miss.g } else { 0.0 };
            let mut h_l = if miss_left { miss.h } else { 0.0 };
            let mut c_l = if miss_left { miss.count } else { 0 };
            let limit = if miss_left {
                n_non_miss.saturating_sub(1)
            } else {
                n_non_miss
            };
            for (bin_idx, bucket) in hist.iter().enumerate().take(limit) {
                if !f_has_miss && bin_idx + 1 == n_non_miss {
                    break;
                }
                g_l += bucket.g;
                h_l += bucket.h;
                c_l += bucket.count;
                let c_r = n_samples - c_l;
                if c_l < min_samples_leaf || c_r < min_samples_leaf {
                    continue;
                }
                let g_r = sum_g - g_l;
                let h_r = sum_h - h_l;
                if h_l < MIN_HESSIAN_TO_SPLIT || h_r < MIN_HESSIAN_TO_SPLIT {
                    continue;
                }
                let gain = g_l * g_l / h_l + g_r * g_r / h_r - parent_score;
                if gain > MIN_GAIN_TO_SPLIT && best.as_ref().is_none_or(|cur| gain > cur.gain) {
                    best = Some(SplitInfo {
                        gain,
                        feature: f,
                        bin_idx: bin_idx as u8,
                        missing_left: miss_left,
                        is_categorical: false,
                        left_cat_bitset: [0u32; 8],
                        g_left: g_l,
                        h_left: h_l,
                        g_right: g_r,
                        h_right: h_r,
                        val_left: -g_l / h_l,
                        val_right: -g_r / h_r,
                    });
                }
            }
        }
    }
    best
}

fn grow_hist_tree(
    binned: &[Vec<u8>],
    grad: &[f32],
    hess: &[f32],
    mapper: &BinMapper,
    has_missing: &[bool],
    params: &HistParams,
    ctx: &RunContext,
) -> Result<HistTree, Error> {
    let n_samples = binned.len();
    let n_bins = mapper.max_bins + 1;
    let root_samples: Vec<usize> = (0..n_samples).collect();
    let root_hists =
        compute_histograms(binned, &root_samples, grad, hess, mapper.n_features, n_bins);
    let sum_g: f64 = root_hists[0].iter().map(|b| b.g).sum();
    let sum_h: f64 = root_hists[0].iter().map(|b| b.h).sum();

    let mut arena = vec![GrowNode {
        depth: 0,
        samples: root_samples,
        sum_g,
        sum_h,
        value: 0.0,
        is_leaf: false,
        split: None,
        left: None,
        right: None,
    }];
    let mut heap = BinaryHeap::new();
    let mut order = 0usize;
    let mut n_leaves_finalized = 0usize;

    if n_samples < 2 * params.min_samples_leaf || sum_h < MIN_HESSIAN_TO_SPLIT {
        arena[0].is_leaf = true;
        n_leaves_finalized += 1;
    } else if let Some(split) = find_best_split(
        &root_hists,
        mapper,
        has_missing,
        sum_g,
        sum_h,
        n_samples,
        params.min_samples_leaf,
    ) {
        heap.push(HeapItem {
            gain: split.gain,
            order,
            node_idx: 0,
        });
        order += 1;
        arena[0].split = Some(split);
    } else {
        arena[0].is_leaf = true;
        n_leaves_finalized += 1;
    }

    while let Some(item) = heap.pop() {
        ctx.check()?;
        let ni = item.node_idx;
        let mut split = arena[ni].split.clone().expect("heap node has split");
        let samples = std::mem::take(&mut arena[ni].samples);
        let mut left_samples = Vec::with_capacity(samples.len());
        let mut right_samples = Vec::with_capacity(samples.len());
        for row in samples {
            let bin = binned[row][split.feature];
            let go_left = if bin == mapper.missing_bin {
                split.missing_left
            } else if split.is_categorical {
                bitset_has(&split.left_cat_bitset, bin as usize)
            } else {
                bin <= split.bin_idx
            };
            if go_left {
                left_samples.push(row);
            } else {
                right_samples.push(row);
            }
        }
        if !has_missing[split.feature] {
            split.missing_left = left_samples.len() > right_samples.len();
        }
        arena[ni].split = Some(split.clone());
        let depth = arena[ni].depth + 1;

        let left_idx = arena.len();
        arena.push(GrowNode {
            depth,
            samples: left_samples,
            sum_g: split.g_left,
            sum_h: split.h_left,
            value: split.val_left,
            is_leaf: false,
            split: None,
            left: None,
            right: None,
        });
        let right_idx = arena.len();
        arena.push(GrowNode {
            depth,
            samples: right_samples,
            sum_g: split.g_right,
            sum_h: split.h_right,
            value: split.val_right,
            is_leaf: false,
            split: None,
            left: None,
            right: None,
        });
        arena[ni].left = Some(left_idx);
        arena[ni].right = Some(right_idx);
        arena[ni].samples =
            vec![0usize; arena[left_idx].samples.len() + arena[right_idx].samples.len()];

        let leaf_count = n_leaves_finalized + heap.len() + 2;
        if leaf_count == MAX_LEAF_NODES || depth == params.max_depth {
            arena[left_idx].is_leaf = true;
            arena[right_idx].is_leaf = true;
            n_leaves_finalized += 2;
            if leaf_count == MAX_LEAF_NODES {
                while let Some(rem) = heap.pop() {
                    arena[rem.node_idx].is_leaf = true;
                    n_leaves_finalized += 1;
                }
            }
            continue;
        }

        for child_idx in [left_idx, right_idx] {
            if arena[child_idx].samples.len() < 2 * params.min_samples_leaf {
                arena[child_idx].is_leaf = true;
                n_leaves_finalized += 1;
                continue;
            }
            let hists = compute_histograms(
                binned,
                &arena[child_idx].samples,
                grad,
                hess,
                mapper.n_features,
                n_bins,
            );
            if let Some(child_split) = find_best_split(
                &hists,
                mapper,
                has_missing,
                arena[child_idx].sum_g,
                arena[child_idx].sum_h,
                arena[child_idx].samples.len(),
                params.min_samples_leaf,
            ) {
                heap.push(HeapItem {
                    gain: child_split.gain,
                    order,
                    node_idx: child_idx,
                });
                order += 1;
                arena[child_idx].split = Some(child_split);
            } else {
                arena[child_idx].is_leaf = true;
                n_leaves_finalized += 1;
            }
        }
    }

    for node in &mut arena {
        if node.is_leaf {
            node.value *= params.learning_rate;
        }
    }

    let mut nodes = Vec::with_capacity(arena.len());
    let mut thresholds = Vec::with_capacity(arena.len());
    let mut values = Vec::with_capacity(arena.len());
    let mut bitsets = Vec::new();
    flatten_hist(
        &arena,
        0,
        mapper,
        &mut nodes,
        &mut thresholds,
        &mut values,
        &mut bitsets,
    );
    HistTree::from_parts(mapper.n_features, nodes, thresholds, values, bitsets, ctx)
}

fn flatten_hist(
    arena: &[GrowNode],
    idx: usize,
    mapper: &BinMapper,
    nodes: &mut Vec<HistNode>,
    thresholds: &mut Vec<Option<f64>>,
    values: &mut Vec<f64>,
    bitsets: &mut Vec<[u32; 8]>,
) -> usize {
    let cur = &arena[idx];
    let out_idx = nodes.len();
    nodes.push(HistNode {
        feature: TREE_UNDEFINED,
        left: TREE_LEAF,
        right: TREE_LEAF,
        count: cur.samples.len(),
        missing_left: false,
        missing_only: false,
        bin_threshold: 0,
        bitset_idx: None,
    });
    thresholds.push(None);
    values.push(cur.value);
    if cur.is_leaf {
        return out_idx;
    }
    let split = cur.split.as_ref().expect("internal node has split");
    let missing_only = !split.is_categorical
        && usize::from(split.bin_idx) + 1 == mapper.n_bins_non_missing[split.feature];
    let bitset_idx = if split.is_categorical {
        let bi = bitsets.len();
        bitsets.push(split.left_cat_bitset);
        Some(bi)
    } else {
        None
    };
    let thr = if missing_only || split.is_categorical {
        None
    } else {
        Some(mapper.bin_thresholds[split.feature][usize::from(split.bin_idx)])
    };
    let left_id = flatten_hist(
        arena,
        cur.left.expect("left"),
        mapper,
        nodes,
        thresholds,
        values,
        bitsets,
    );
    let right_id = flatten_hist(
        arena,
        cur.right.expect("right"),
        mapper,
        nodes,
        thresholds,
        values,
        bitsets,
    );
    nodes[out_idx] = HistNode {
        feature: split.feature as i64,
        left: left_id as i64,
        right: right_id as i64,
        count: cur.samples.len(),
        missing_left: split.missing_left,
        missing_only,
        bin_threshold: split.bin_idx,
        bitset_idx,
    };
    thresholds[out_idx] = thr;
    out_idx
}

fn should_stop(scores: &[f64], n_iter_no_change: usize, tol: f64) -> bool {
    let ref_pos = n_iter_no_change + 1;
    if scores.len() < ref_pos {
        return false;
    }
    let ref_score = scores[scores.len() - ref_pos] + tol;
    !scores[scores.len() - ref_pos + 1..]
        .iter()
        .any(|&s| s > ref_score)
}

fn half_mse(y: &[f64], pred: &[f64], weights: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for ((&yi, &pi), &wi) in y.iter().zip(pred).zip(weights) {
        let d = yi - pi;
        num += wi * 0.5 * d * d;
        den += wi;
    }
    num / den
}

#[derive(Debug)]
pub struct HistGradientBoosting {
    params: HistParams,
    bin_seed: u64,
    mapper: BinMapper,
    initial: f64,
    trees: Vec<HistTree>,
    train_score: Option<Vec<f64>>,
    validation_score: Option<Vec<f64>>,
}

impl HistGradientBoosting {
    #[allow(clippy::too_many_arguments)]
    pub fn fit(
        x: &[f64],
        rows: usize,
        cols: usize,
        y: &[f64],
        outputs: usize,
        sample_weight: Option<&[f64]>,
        val: Option<(&[f64], usize, &[f64])>,
        params: &HistParams,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        if rows == 0 || cols == 0 {
            return Err(invalid("shape", "训练矩阵维度必须非空"));
        }
        if outputs != 1 {
            return Err(value_error("labels", multioutput_error(rows, outputs)));
        }
        if x.len() != rows * cols || y.len() != rows {
            return Err(invalid("shape", "特征或标签元素总数与维度不符"));
        }
        if params.max_iter == 0 || params.max_depth == 0 || params.min_samples_leaf == 0 {
            return Err(invalid("parameters", "HistGradientBoosting 超参数必须为正"));
        }
        if !params.learning_rate.is_finite() || params.learning_rate <= 0.0 {
            return Err(invalid("learning_rate", "学习率必须为正有限数"));
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(invalid("labels", "回归标签必须为有限数"));
        }
        if params.early_stopping && val.is_none() {
            return Err(invalid("validation_design", "早停模式需要显式验证集"));
        }
        if !params.early_stopping && val.is_some() {
            return Err(invalid("early_stopping", "关闭早停时不能传入验证集"));
        }
        let weights = validate_weights(sample_weight, rows, ctx)?;
        let mut rng = Mt19937::new(params.random_state);
        let bin_seed = rng.randint_u64(u64::from(u32::MAX))?;
        let _feature_seed = rng.randint_u64(u64::from(u32::MAX))?;

        let mapper = BinMapper::fit(
            x,
            rows,
            cols,
            sample_weight,
            params.max_bins,
            &params.categorical_features,
            ctx,
        )?;
        let binned_train = mapper.transform(x, rows);
        let mut has_missing = vec![false; cols];
        for row in &binned_train {
            for (f, &b) in row.iter().enumerate() {
                if b == mapper.missing_bin {
                    has_missing[f] = true;
                }
            }
        }
        let val_state = match val {
            Some((xv, rv, yv)) => {
                if rv == 0 || xv.len() != rv * cols || yv.len() != rv {
                    return Err(invalid("validation_design", "验证集维度不符"));
                }
                if yv.iter().any(|v| !v.is_finite()) {
                    return Err(invalid("validation_labels", "验证标签必须有限"));
                }
                Some((xv, rv, yv, mapper.transform(xv, rv)))
            }
            None => None,
        };

        let initial = weighted_mean(y, &weights)?;
        let mut raw_train = vec![initial; rows];
        let mut raw_val = val_state.as_ref().map(|(_, rv, _, _)| vec![initial; *rv]);
        let mut train_score = params.early_stopping.then(Vec::new);
        let mut validation_score = params.early_stopping.then(Vec::new);
        if params.early_stopping {
            train_score
                .as_mut()
                .expect("some")
                .push(-half_mse(y, &raw_train, &weights));
            let (_, rv, yv, _) = val_state.as_ref().expect("val checked");
            let vw = vec![1.0; *rv];
            validation_score.as_mut().expect("some").push(-half_mse(
                yv,
                raw_val.as_ref().expect("some"),
                &vw,
            ));
        }

        let weighted = sample_weight.is_some();
        let hess: Vec<f32> = if weighted {
            weights.iter().map(|&w| w as f32).collect()
        } else {
            vec![1.0f32; rows]
        };
        let mut grad = vec![0.0f32; rows];
        let mut pre = vec![0.0; cols];
        let mut trees = Vec::with_capacity(params.max_iter);

        for _ in 0..params.max_iter {
            ctx.check()?;
            for i in 0..rows {
                let g = if weighted {
                    weights[i] * (raw_train[i] - y[i])
                } else {
                    raw_train[i] - y[i]
                };
                grad[i] = g as f32;
            }
            let tree = grow_hist_tree(
                &binned_train,
                &grad,
                &hess,
                &mapper,
                &has_missing,
                params,
                ctx,
            )?;
            for i in 0..rows {
                mapper.preprocess_row(&x[i * cols..(i + 1) * cols], &mut pre);
                let leaf = tree.apply_preprocessed(&pre)?;
                raw_train[i] += tree.values[leaf];
            }
            let mut stop = false;
            if let (Some(ts), Some(vs), Some((xv, rv, yv, _)), Some(rval)) = (
                train_score.as_mut(),
                validation_score.as_mut(),
                val_state.as_ref(),
                raw_val.as_mut(),
            ) {
                for i in 0..*rv {
                    mapper.preprocess_row(&xv[i * cols..(i + 1) * cols], &mut pre);
                    let leaf = tree.apply_preprocessed(&pre)?;
                    rval[i] += tree.values[leaf];
                }
                ts.push(-half_mse(y, &raw_train, &weights));
                let vw = vec![1.0; *rv];
                vs.push(-half_mse(yv, rval, &vw));
                stop = should_stop(vs, params.n_iter_no_change, params.tol);
            }
            trees.push(tree);
            if stop {
                break;
            }
        }

        Ok(Self {
            params: params.clone(),
            bin_seed,
            mapper,
            initial,
            trees,
            train_score,
            validation_score,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        params: &HistParams,
        bin_seed: u64,
        mapper: BinMapper,
        initial: f64,
        trees: Vec<HistTree>,
        train_score: Option<Vec<f64>>,
        validation_score: Option<Vec<f64>>,
    ) -> Result<Self, Error> {
        mapper.validate()?;
        if trees.is_empty() || trees.len() > params.max_iter {
            return Err(invalid("trees", "HistGradientBoosting 树数量越界"));
        }
        if !initial.is_finite() {
            return Err(invalid("initial", "初始预测值必须有限"));
        }
        if params.early_stopping {
            let expected = trees.len() + 1;
            if train_score.as_ref().is_none_or(|v| v.len() != expected)
                || validation_score
                    .as_ref()
                    .is_none_or(|v| v.len() != expected)
            {
                return Err(invalid(
                    "validation_score",
                    "早停轨迹长度必须为有效轮数加 1",
                ));
            }
        }
        Ok(Self {
            params: params.clone(),
            bin_seed,
            mapper,
            initial,
            trees,
            train_score,
            validation_score,
        })
    }

    pub fn params(&self) -> &HistParams {
        &self.params
    }

    pub fn bin_seed(&self) -> u64 {
        self.bin_seed
    }

    pub fn mapper(&self) -> &BinMapper {
        &self.mapper
    }

    pub fn initial(&self) -> f64 {
        self.initial
    }

    pub fn trees(&self) -> &[HistTree] {
        &self.trees
    }

    pub fn train_score(&self) -> Option<&[f64]> {
        self.train_score.as_deref()
    }

    pub fn validation_score(&self) -> Option<&[f64]> {
        self.validation_score.as_deref()
    }

    pub fn predict(&self, x: &[f64], rows: usize, ctx: &RunContext) -> Result<Vec<f64>, Error> {
        ctx.check()?;
        let cols = self.mapper.n_features;
        if rows == 0 || x.len() != rows * cols {
            return Err(invalid("design", "预测矩阵维度与模型不符"));
        }
        let mut pre = vec![0.0; cols];
        let mut out = vec![self.initial; rows];
        for i in 0..rows {
            checkpoint(i, ctx)?;
            self.mapper
                .preprocess_row(&x[i * cols..(i + 1) * cols], &mut pre);
            for tree in &self.trees {
                let leaf = tree.apply_preprocessed(&pre)?;
                out[i] += tree.values[leaf];
            }
        }
        Ok(out)
    }

    pub fn trace(
        &self,
        x: &[f64],
        rows: usize,
        labels: &[f64],
        weights: Option<&[f64]>,
        ctx: &RunContext,
    ) -> Result<HistTrace, Error> {
        ctx.check()?;
        let cols = self.mapper.n_features;
        if rows == 0 || x.len() != rows * cols {
            return Err(invalid("design", "预测矩阵维度与模型不符"));
        }
        if labels.len() > rows {
            return Err(invalid("labels", "标签数量超过样本数"));
        }
        let bin_indices = self.mapper.transform(x, rows);
        let n_train = labels.len();
        let w = validate_weights(weights, n_train, ctx)?;
        let weighted = weights.is_some();

        let mut pre_rows = vec![vec![0.0; cols]; rows];
        for (i, pr) in pre_rows.iter_mut().enumerate() {
            self.mapper.preprocess_row(&x[i * cols..(i + 1) * cols], pr);
        }
        let mut prev = vec![self.initial; rows];
        let mut trees = Vec::with_capacity(self.trees.len());
        let mut negative_gradient = Vec::with_capacity(self.trees.len());
        let mut staged = Vec::with_capacity(self.trees.len());
        let mut all_bitsets = self.mapper.has_categorical().then(Vec::new);

        for tree in &self.trees {
            ctx.check()?;
            let mut neg_g = Vec::with_capacity(n_train);
            for i in 0..n_train {
                let g = if weighted {
                    w[i] * (prev[i] - labels[i])
                } else {
                    prev[i] - labels[i]
                };
                neg_g.push(-f64::from(g as f32));
            }
            let mut leaves = Vec::with_capacity(rows);
            let mut tree_prediction = Vec::with_capacity(rows);
            for i in 0..rows {
                let leaf = tree.apply_preprocessed(&pre_rows[i])?;
                let val = tree.values[leaf];
                leaves.push(leaf);
                tree_prediction.push(val);
                prev[i] += val;
            }
            let mut mass = vec![0.0; tree.nodes.len()];
            for i in 0..n_train {
                mass[leaves[i]] += w[i];
            }
            for i in (0..tree.nodes.len()).rev() {
                if tree.nodes[i].left != TREE_LEAF {
                    let l = tree.nodes[i].left as usize;
                    let r = tree.nodes[i].right as usize;
                    mass[i] = mass[l] + mass[r];
                }
            }
            let left_cat = self
                .mapper
                .has_categorical()
                .then(|| tree.left_cat_bitsets.clone());
            if let (Some(dst), Some(src)) = (all_bitsets.as_mut(), left_cat.as_ref()) {
                dst.push(src.clone());
            }
            trees.push(HistTreeTrace {
                nodes: tree.nodes.clone(),
                thresholds: tree.thresholds(),
                node_values: tree.values.clone(),
                node_weights: mass,
                leaves,
                tree_prediction,
                left_cat_bitsets: left_cat,
            });
            negative_gradient.push(neg_g);
            staged.push(prev.clone());
        }

        let categories = self
            .mapper
            .has_categorical()
            .then(|| self.mapper.categories.clone());
        Ok(HistTrace {
            trees,
            initial: self.initial,
            bin_seed: self.bin_seed,
            bin_thresholds: self.mapper.bin_thresholds.clone(),
            bin_indices,
            missing_bin: self.mapper.missing_bin,
            categories,
            left_cat_bitsets: all_bitsets,
            negative_gradient,
            train_score: self.train_score.clone(),
            validation_score: self.validation_score.clone(),
            staged,
            prediction: prev,
            effective_rounds: self.trees.len(),
        })
    }
}
