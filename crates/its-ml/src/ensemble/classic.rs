//! 经典回归树（`BestSplitter` / `RandomSplitter`），特征按 `f32` 比较，阈值与叶值按 `f64` 保存。

use std::cmp::Ordering;

use its_core::{Error, MemoryPermit, RunContext};

use super::rng::Xorshift32;
use super::{FEATURE_THRESHOLD_F32, RAND_R_MAX, checkpoint, invalid, overflow};

pub const TREE_LEAF: i64 = -1;
pub const TREE_UNDEFINED: i64 = -2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SplitterMode {
    Best,
    Random,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClassicNode {
    pub feature: i64,
    pub left: i64,
    pub right: i64,
    pub count: usize,
    pub missing_left: bool,
    pub missing_only: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClassicTreeTrace {
    pub nodes: Vec<ClassicNode>,
    pub thresholds: Vec<Option<f64>>,
    pub node_values: Vec<Vec<f64>>,
    pub node_weights: Vec<f64>,
    pub leaves: Vec<usize>,
    pub tree_prediction: Vec<Vec<f64>>,
    pub candidate_features: Vec<Vec<usize>>,
    pub candidate_thresholds: Option<Vec<Vec<f64>>>,
}

/// 占位导出兼容别名。
pub type ClassicTrace = ClassicTreeTrace;

#[derive(Debug)]
pub struct ClassicTree {
    n_features: usize,
    n_outputs: usize,
    nodes: Vec<ClassicNode>,
    raw_thresholds: Vec<f64>,
    values: Vec<Vec<f64>>,
    node_weights: Vec<f64>,
    candidate_features: Vec<Vec<usize>>,
    candidate_thresholds: Option<Vec<Vec<f64>>>,
    _permit: MemoryPermit,
}

struct SplitCandidate {
    feature: usize,
    threshold: f64,
    missing_left: bool,
    missing_only: bool,
    proxy: f64,
    improvement: f64,
    left_samples: Vec<usize>,
    right_samples: Vec<usize>,
    left_sum: Vec<f64>,
    left_sq: f64,
    left_w: f64,
    right_sum: Vec<f64>,
    right_sq: f64,
    right_w: f64,
}

struct FitData<'a> {
    x: &'a [f32],
    cols: usize,
    y: &'a [f64],
    outputs: usize,
    weights: &'a [f64],
    total_weight: f64,
    max_depth: usize,
    max_features: usize,
    mode: SplitterMode,
}

fn node_stats(data: &FitData<'_>, members: &[usize]) -> (Vec<f64>, f64, f64, f64) {
    let mut sum = vec![0.0; data.outputs];
    let mut sq_sum = 0.0;
    let mut w_sum = 0.0;
    for &row in members {
        let w = data.weights[row];
        w_sum += w;
        let y_row = &data.y[row * data.outputs..(row + 1) * data.outputs];
        for (s, &yv) in sum.iter_mut().zip(y_row) {
            *s += w * yv;
            sq_sum += w * yv * yv;
        }
    }
    let imp = impurity(sq_sum, &sum, w_sum, data.outputs);
    (sum, sq_sum, w_sum, imp)
}

fn impurity(sq_sum: f64, sum: &[f64], w_sum: f64, outputs: usize) -> f64 {
    if w_sum <= 0.0 {
        return 0.0;
    }
    let mut mean_sq = 0.0;
    for &s in sum {
        let m = s / w_sum;
        mean_sq += m * m;
    }
    let raw = sq_sum / w_sum - mean_sq / (outputs as f64);
    if raw > 0.0 { raw } else { 0.0 }
}

fn proxy_gain(sum_left: &[f64], w_left: f64, sum_right: &[f64], w_right: f64) -> f64 {
    let mut ls = 0.0;
    let mut rs = 0.0;
    for (&sl, &sr) in sum_left.iter().zip(sum_right) {
        ls += sl * sl;
        rs += sr * sr;
    }
    ls / w_left + rs / w_right
}

#[allow(clippy::too_many_arguments)]
fn eval_partition(
    data: &FitData<'_>,
    parent_imp: f64,
    parent_w: f64,
    feature: usize,
    threshold: f64,
    missing_left: bool,
    missing_only: bool,
    members: &[usize],
    total_sum: &[f64],
    total_sq: f64,
) -> Option<SplitCandidate> {
    let mut left_samples = Vec::with_capacity(members.len());
    let mut right_samples = Vec::with_capacity(members.len());
    let mut left_sum = vec![0.0; data.outputs];
    let mut left_sq = 0.0;
    let mut left_w = 0.0;

    for &row in members {
        let val = data.x[row * data.cols + feature];
        let go_left = if val.is_nan() {
            missing_left
        } else if missing_only {
            true
        } else {
            f64::from(val) <= threshold
        };
        if go_left {
            left_samples.push(row);
            let w = data.weights[row];
            left_w += w;
            let y_row = &data.y[row * data.outputs..(row + 1) * data.outputs];
            for (s, &yv) in left_sum.iter_mut().zip(y_row) {
                *s += w * yv;
                left_sq += w * yv * yv;
            }
        } else {
            right_samples.push(row);
        }
    }

    if left_samples.is_empty() || right_samples.is_empty() {
        return None;
    }
    let right_w = parent_w - left_w;
    if left_w <= 0.0 || right_w <= 0.0 {
        return None;
    }
    let mut right_sum = Vec::with_capacity(data.outputs);
    for (&tot, &ls) in total_sum.iter().zip(&left_sum) {
        right_sum.push(tot - ls);
    }
    let right_sq = (total_sq - left_sq).max(0.0);
    let proxy = proxy_gain(&left_sum, left_w, &right_sum, right_w);
    let imp_l = impurity(left_sq, &left_sum, left_w, data.outputs);
    let imp_r = impurity(right_sq, &right_sum, right_w, data.outputs);
    let improvement = (parent_w / data.total_weight)
        * (parent_imp - (left_w / parent_w) * imp_l - (right_w / parent_w) * imp_r);
    Some(SplitCandidate {
        feature,
        threshold,
        missing_left,
        missing_only,
        proxy,
        improvement,
        left_samples,
        right_samples,
        left_sum,
        left_sq,
        left_w,
        right_sum,
        right_sq,
        right_w,
    })
}

fn best_split_for_feature(
    data: &FitData<'_>,
    feature: usize,
    members: &[usize],
    total_sum: &[f64],
    total_sq: f64,
    parent_w: f64,
    parent_imp: f64,
) -> Option<SplitCandidate> {
    let mut finite = Vec::with_capacity(members.len());
    let mut missing = Vec::new();
    for &row in members {
        let v = data.x[row * data.cols + feature];
        if v.is_nan() {
            missing.push(row);
        } else {
            finite.push((v, row));
        }
    }
    if finite.is_empty() {
        return None;
    }
    finite.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));

    let mut best: Option<(f64, bool, bool)> = None;
    let mut best_proxy = f64::NEG_INFINITY;
    let consider = |thr: f64,
                    ml: bool,
                    mo: bool,
                    ls: &[f64],
                    lw: f64,
                    rs: &[f64],
                    rw: f64,
                    best: &mut Option<(f64, bool, bool)>,
                    best_proxy: &mut f64| {
        if lw <= 0.0 || rw <= 0.0 {
            return;
        }
        let proxy = proxy_gain(ls, lw, rs, rw);
        if proxy > *best_proxy {
            *best_proxy = proxy;
            *best = Some((thr, ml, mo));
        }
    };

    let has_missing = !missing.is_empty();
    let mut miss_sum = vec![0.0; data.outputs];
    let mut miss_w = 0.0;
    for &row in &missing {
        let w = data.weights[row];
        miss_w += w;
        let y_row = &data.y[row * data.outputs..(row + 1) * data.outputs];
        for (s, &yv) in miss_sum.iter_mut().zip(y_row) {
            *s += w * yv;
        }
    }

    let directions: &[bool] = if has_missing { &[false, true] } else { &[false] };
    for &miss_left in directions {
        let mut left_sum = if miss_left {
            miss_sum.clone()
        } else {
            vec![0.0; data.outputs]
        };
        let mut left_w = if miss_left { miss_w } else { 0.0 };
        let mut right_sum = vec![0.0; data.outputs];

        for i in 0..finite.len() {
            let (val, row) = finite[i];
            let w = data.weights[row];
            left_w += w;
            let y_row = &data.y[row * data.outputs..(row + 1) * data.outputs];
            for (s, &yv) in left_sum.iter_mut().zip(y_row) {
                *s += w * yv;
            }
            if i + 1 < finite.len() {
                let next_val = finite[i + 1].0;
                if next_val <= val + FEATURE_THRESHOLD_F32 {
                    continue;
                }
                let mut thr = (f64::from(val) + f64::from(next_val)) / 2.0;
                if thr == f64::from(next_val) {
                    thr = f64::from(val);
                }
                let right_w = parent_w - left_w;
                for (rs, (&tot, &ls)) in right_sum.iter_mut().zip(total_sum.iter().zip(&left_sum)) {
                    *rs = tot - ls;
                }
                consider(
                    thr,
                    miss_left,
                    false,
                    &left_sum,
                    left_w,
                    &right_sum,
                    right_w,
                    &mut best,
                    &mut best_proxy,
                );
            }
        }
        // missing_only：所有非缺失值去左，缺失值去右（以 +inf 表示）。
        if has_missing && !miss_left {
            let right_w = parent_w - left_w;
            for (rs, (&tot, &ls)) in right_sum.iter_mut().zip(total_sum.iter().zip(&left_sum)) {
                *rs = tot - ls;
            }
            consider(
                f64::INFINITY,
                false,
                true,
                &left_sum,
                left_w,
                &right_sum,
                right_w,
                &mut best,
                &mut best_proxy,
            );
        }
    }

    let (thr, mut miss_left, miss_only) = best?;
    let mut cand = eval_partition(
        data,
        parent_imp,
        parent_w,
        feature,
        thr,
        miss_left,
        miss_only,
        members,
        total_sum,
        total_sq,
    )?;
    if !has_missing {
        miss_left = cand.left_samples.len() > cand.right_samples.len();
        cand.missing_left = miss_left;
    }
    Some(cand)
}

fn tree_bytes(
    nodes: &Vec<ClassicNode>,
    values: &Vec<Vec<f64>>,
    candidate_features: &Vec<Vec<usize>>,
    candidate_thresholds: &Option<Vec<Vec<f64>>>,
) -> Result<usize, Error> {
    let mut bytes = nodes
        .capacity()
        .checked_mul(size_of::<ClassicNode>())
        .and_then(|b| b.checked_add(nodes.capacity() * size_of::<f64>() * 2))
        .and_then(|b| b.checked_add(values.capacity() * size_of::<Vec<f64>>()))
        .and_then(|b| b.checked_add(candidate_features.capacity() * size_of::<Vec<usize>>()))
        .ok_or_else(overflow)?;
    for row in values {
        bytes = bytes
            .checked_add(row.capacity() * size_of::<f64>())
            .ok_or_else(overflow)?;
    }
    for row in candidate_features {
        bytes = bytes
            .checked_add(row.capacity() * size_of::<usize>())
            .ok_or_else(overflow)?;
    }
    if let Some(thrs) = candidate_thresholds {
        bytes = bytes
            .checked_add(thrs.capacity() * size_of::<Vec<f64>>())
            .ok_or_else(overflow)?;
        for row in thrs {
            bytes = bytes
                .checked_add(row.capacity() * size_of::<f64>())
                .ok_or_else(overflow)?;
        }
    }
    Ok(bytes)
}

impl ClassicTree {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fit(
        x: &[f32],
        rows: usize,
        cols: usize,
        y: &[f64],
        outputs: usize,
        weights: &[f64],
        max_depth: usize,
        max_features: usize,
        mode: SplitterMode,
        splitter_seed: u32,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        if rows == 0 || cols == 0 || outputs == 0 {
            return Err(invalid("shape", "经典树输入维度必须非空"));
        }
        if max_depth == 0 || max_features == 0 {
            return Err(invalid("parameters", "max_depth 或 max_features 必须为正"));
        }
        let members: Vec<usize> = (0..rows).filter(|&i| weights[i] > 0.0).collect();
        if members.is_empty() {
            return Err(invalid("sample_weight", "正权重样本为空"));
        }
        let data = FitData {
            x,
            cols,
            y,
            outputs,
            weights,
            total_weight: members.iter().map(|&i| weights[i]).sum(),
            max_depth,
            max_features,
            mode,
        };
        let mut rng = Xorshift32::new(splitter_seed);
        let mut features: Vec<usize> = (0..cols).collect();
        let mut nodes = Vec::new();
        let mut raw_thresholds = Vec::new();
        let mut values = Vec::new();
        let mut node_weights = Vec::new();
        let mut candidate_features = Vec::new();
        let mut candidate_thresholds = (mode == SplitterMode::Random).then(Vec::new);

        let (root_sum, root_sq, root_w, root_imp) = node_stats(&data, &members);
        build_node(
            &data,
            &mut rng,
            &mut features,
            members,
            root_sum,
            root_sq,
            root_w,
            root_imp,
            0,
            0,
            &mut nodes,
            &mut raw_thresholds,
            &mut values,
            &mut node_weights,
            &mut candidate_features,
            candidate_thresholds.as_mut(),
            ctx,
        )?;

        let bytes = tree_bytes(&nodes, &values, &candidate_features, &candidate_thresholds)?;
        let permit = ctx.reserve(bytes)?;
        Ok(Self {
            n_features: cols,
            n_outputs: outputs,
            nodes,
            raw_thresholds,
            values,
            node_weights,
            candidate_features,
            candidate_thresholds,
            _permit: permit,
        })
    }

    /// 由离线导入或包加载构造经典回归树，严格核对结构与数值边界。
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        n_features: usize,
        n_outputs: usize,
        nodes: Vec<ClassicNode>,
        thresholds: Vec<Option<f64>>,
        values: Vec<Vec<f64>>,
        node_weights: Vec<f64>,
        candidate_features: Vec<Vec<usize>>,
        candidate_thresholds: Option<Vec<Vec<f64>>>,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        let n = nodes.len();
        if n_features == 0 || n_outputs == 0 || n == 0 {
            return Err(invalid("nodes", "树结构、特征数和输出数必须非空"));
        }
        if thresholds.len() != n || values.len() != n || node_weights.len() != n {
            return Err(invalid("nodes", "节点属性数组长度不一致"));
        }
        if !candidate_features.is_empty() && candidate_features.len() != n {
            return Err(invalid("candidate_features", "候选特征数组长度与节点数不符"));
        }
        if let Some(ct) = &candidate_thresholds
            && !ct.is_empty()
            && ct.len() != n
        {
            return Err(invalid("candidate_threshold", "候选阈值数组长度与节点数不符"));
        }
        let mut raw_thresholds = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        let mut stack = vec![0usize];
        while let Some(idx) = stack.pop() {
            checkpoint(idx, ctx)?;
            if idx >= n || seen[idx] {
                return Err(invalid("nodes", "树节点索引越界或存在环"));
            }
            seen[idx] = true;
            let node = &nodes[idx];
            if node.left == TREE_LEAF && node.right == TREE_LEAF {
                if node.feature != TREE_UNDEFINED {
                    return Err(invalid("nodes", "叶节点 feature 必须为 -2"));
                }
                if node.missing_only {
                    return Err(invalid("nodes", "叶节点不能标记 missing_only"));
                }
            } else {
                if node.feature < 0 || node.feature as usize >= n_features {
                    return Err(invalid("nodes", "分裂节点特征索引越界"));
                }
                if node.left <= idx as i64
                    || node.right <= idx as i64
                    || node.left as usize >= n
                    || node.right as usize >= n
                {
                    return Err(invalid("nodes", "子节点索引非法或非前序"));
                }
                stack.push(node.right as usize);
                stack.push(node.left as usize);
            }
        }
        if seen.iter().any(|&v| !v) {
            return Err(invalid("nodes", "存在不可达节点"));
        }
        for i in 0..n {
            checkpoint(i, ctx)?;
            let node = &nodes[i];
            if values[i].len() != n_outputs || values[i].iter().any(|v| !v.is_finite()) {
                return Err(invalid("node_value", "节点叶值维度不符或非有限"));
            }
            if !node_weights[i].is_finite() || node_weights[i] < 0.0 {
                return Err(invalid("node_weight", "节点权重必须为非负有限数"));
            }
            let raw = if node.left == TREE_LEAF {
                if thresholds[i].is_some() {
                    return Err(invalid("threshold", "叶节点阈值必须为空"));
                }
                -2.0
            } else if node.missing_only {
                if thresholds[i].is_some() {
                    return Err(invalid("threshold", "missing_only 节点阈值必须为空"));
                }
                f64::INFINITY
            } else {
                let t = thresholds[i]
                    .ok_or_else(|| invalid("threshold", "普通分裂节点缺少阈值"))?;
                if !t.is_finite() {
                    return Err(invalid("threshold", "普通分裂节点阈值必须有限"));
                }
                t
            };
            raw_thresholds.push(raw);
        }
        let bytes = tree_bytes(&nodes, &values, &candidate_features, &candidate_thresholds)?;
        let permit = ctx.reserve(bytes)?;
        Ok(Self {
            n_features,
            n_outputs,
            nodes,
            raw_thresholds,
            values,
            node_weights,
            candidate_features,
            candidate_thresholds,
            _permit: permit,
        })
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    pub fn n_outputs(&self) -> usize {
        self.n_outputs
    }

    pub fn nodes(&self) -> &[ClassicNode] {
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

    pub fn node_values(&self) -> &[Vec<f64>] {
        &self.values
    }

    pub fn node_weights(&self) -> &[f64] {
        &self.node_weights
    }

    pub fn candidate_features(&self) -> &[Vec<usize>] {
        &self.candidate_features
    }

    pub fn candidate_thresholds(&self) -> Option<&[Vec<f64>]> {
        self.candidate_thresholds.as_deref()
    }

    pub fn apply_row(&self, row: &[f32]) -> Result<usize, Error> {
        if row.len() != self.n_features {
            return Err(invalid("design", "预测特征数与树结构不匹配"));
        }
        let mut idx = 0usize;
        loop {
            let node = &self.nodes[idx];
            if node.left == TREE_LEAF {
                return Ok(idx);
            }
            let val = row[node.feature as usize];
            let go_left = if val.is_nan() {
                node.missing_left
            } else if node.missing_only {
                true
            } else {
                f64::from(val) <= self.raw_thresholds[idx]
            };
            idx = if go_left {
                node.left as usize
            } else {
                node.right as usize
            };
        }
    }

    pub fn trace(
        &self,
        x: &[f32],
        rows: usize,
        ctx: &RunContext,
    ) -> Result<ClassicTreeTrace, Error> {
        ctx.check()?;
        let mut leaves = Vec::with_capacity(rows);
        let mut tree_prediction = Vec::with_capacity(rows);
        for i in 0..rows {
            checkpoint(i, ctx)?;
            let leaf = self.apply_row(&x[i * self.n_features..(i + 1) * self.n_features])?;
            leaves.push(leaf);
            tree_prediction.push(self.values[leaf].clone());
        }
        Ok(ClassicTreeTrace {
            nodes: self.nodes.clone(),
            thresholds: self.thresholds(),
            node_values: self.values.clone(),
            node_weights: self.node_weights.clone(),
            leaves,
            tree_prediction,
            candidate_features: self.candidate_features.clone(),
            candidate_thresholds: self.candidate_thresholds.clone(),
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn build_node(
    data: &FitData<'_>,
    rng: &mut Xorshift32,
    features: &mut [usize],
    members: Vec<usize>,
    sum: Vec<f64>,
    sq_sum: f64,
    w_sum: f64,
    node_imp: f64,
    depth: usize,
    known: usize,
    nodes: &mut Vec<ClassicNode>,
    raw_thresholds: &mut Vec<f64>,
    values: &mut Vec<Vec<f64>>,
    node_weights: &mut Vec<f64>,
    candidate_features: &mut Vec<Vec<usize>>,
    mut candidate_thresholds: Option<&mut Vec<Vec<f64>>>,
    ctx: &RunContext,
) -> Result<usize, Error> {
    ctx.check()?;
    let node_id = nodes.len();
    let leaf_value: Vec<f64> = sum.iter().map(|&s| s / w_sum).collect();
    nodes.push(ClassicNode {
        feature: TREE_UNDEFINED,
        left: TREE_LEAF,
        right: TREE_LEAF,
        count: members.len(),
        missing_left: false,
        missing_only: false,
    });
    raw_thresholds.push(-2.0);
    values.push(leaf_value);
    node_weights.push(w_sum);
    candidate_features.push(Vec::new());
    if let Some(ct) = candidate_thresholds.as_deref_mut() {
        ct.push(Vec::new());
    }

    if depth >= data.max_depth || members.len() < 2 || node_imp <= f64::EPSILON {
        return Ok(node_id);
    }

    let saved: Vec<usize> = features[..known].to_vec();
    let mut end = features.len();
    let mut constants = known;
    let mut skipped = 0usize;
    let mut visited = 0usize;
    let mut sampled = Vec::new();
    let mut sampled_cuts = (data.mode == SplitterMode::Random).then(Vec::new);
    let mut best: Option<SplitCandidate> = None;

    while end > constants && (visited < data.max_features || sampled.is_empty()) {
        visited += 1;
        let span = end - constants + known - skipped;
        let mut pos = skipped + (rng.next_draw() as usize) % span;
        if pos < known {
            features.swap(pos, skipped);
            skipped += 1;
            continue;
        }
        pos += constants - known;
        let feature = features[pos];

        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        let mut n_finite = 0usize;
        let mut has_missing = false;
        for &row in &members {
            let v = data.x[row * data.cols + feature];
            if v.is_nan() {
                has_missing = true;
            } else {
                n_finite += 1;
                if v < min_val {
                    min_val = v;
                }
                if v > max_val {
                    max_val = v;
                }
            }
        }
        if n_finite == 0 || (!has_missing && max_val <= min_val + FEATURE_THRESHOLD_F32) {
            features.swap(pos, constants);
            constants += 1;
            continue;
        }
        sampled.push(feature);
        end -= 1;
        features.swap(pos, end);

        let cand = match data.mode {
            SplitterMode::Random => {
                let low = f64::from(min_val);
                let high = f64::from(max_val);
                let mut cut =
                    low + (high - low) * f64::from(rng.next_draw()) / f64::from(RAND_R_MAX);
                if cut == high {
                    cut = low;
                }
                let miss_left = if has_missing {
                    (rng.next_draw() % 2) == 1
                } else {
                    false
                };
                if let Some(cuts) = sampled_cuts.as_mut() {
                    cuts.push(cut);
                }
                eval_partition(
                    data,
                    node_imp,
                    w_sum,
                    feature,
                    cut,
                    miss_left,
                    false,
                    &members,
                    &sum,
                    sq_sum,
                )
                .map(|mut c| {
                    if !has_missing {
                        c.missing_left = c.left_samples.len() > c.right_samples.len();
                    }
                    c
                })
            }
            SplitterMode::Best => {
                best_split_for_feature(data, feature, &members, &sum, sq_sum, w_sum, node_imp)
            }
        };
        if let Some(c) = cand
            && best.as_ref().is_none_or(|b| c.proxy > b.proxy)
        {
            best = Some(c);
        }
    }

    features[..known].copy_from_slice(&saved);
    candidate_features[node_id] = sampled;
    if let (Some(ct), Some(cuts)) = (candidate_thresholds.as_deref_mut(), sampled_cuts) {
        ct[node_id] = cuts;
    }

    let Some(split) = best else {
        return Ok(node_id);
    };
    if split.improvement <= 0.0 {
        return Ok(node_id);
    }

    let left_imp = impurity(split.left_sq, &split.left_sum, split.left_w, data.outputs);
    let right_imp = impurity(split.right_sq, &split.right_sum, split.right_w, data.outputs);
    let left_id = build_node(
        data,
        rng,
        features,
        split.left_samples,
        split.left_sum,
        split.left_sq,
        split.left_w,
        left_imp,
        depth + 1,
        constants,
        nodes,
        raw_thresholds,
        values,
        node_weights,
        candidate_features,
        candidate_thresholds.as_deref_mut(),
        ctx,
    )?;
    let right_id = build_node(
        data,
        rng,
        features,
        split.right_samples,
        split.right_sum,
        split.right_sq,
        split.right_w,
        right_imp,
        depth + 1,
        constants,
        nodes,
        raw_thresholds,
        values,
        node_weights,
        candidate_features,
        candidate_thresholds,
        ctx,
    )?;

    nodes[node_id] = ClassicNode {
        feature: split.feature as i64,
        left: left_id as i64,
        right: right_id as i64,
        count: members.len(),
        missing_left: split.missing_left,
        missing_only: split.missing_only,
    };
    raw_thresholds[node_id] = split.threshold;
    Ok(node_id)
}
