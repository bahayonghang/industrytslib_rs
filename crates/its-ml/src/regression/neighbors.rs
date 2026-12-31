use its_core::{Error, MemoryPermit, RunContext};

use super::{Matrix, add_bytes, checkpoint, invalid, overflow, vec_bytes};

const ORIGIN: &str = "KNeighbors";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeighborWeights {
    Uniform,
    Distance,
}

/// 暴力欧氏近邻回归（`algorithm='brute'`, `metric='minkowski'`, `p=2`），
/// 严格保留训练行序并复现 scikit-learn `ArgKmin` 最大堆与堆排平局行为。
#[derive(Debug)]
pub struct KNeighbors {
    fit_x: Vec<f64>,
    fit_y: Vec<f64>,
    x_norm_sq: Vec<f64>,
    rows: usize,
    features: usize,
    outputs: usize,
    n_neighbors: usize,
    weights: NeighborWeights,
    _permit: MemoryPermit,
}

impl KNeighbors {
    pub fn fit(
        design: Matrix<'_>,
        labels: Matrix<'_>,
        n_neighbors: usize,
        weights: NeighborWeights,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        let rows = design.rows();
        let features = design.cols();
        let outputs = labels.cols();
        if rows != labels.rows() {
            return Err(invalid("labels", ORIGIN, "特征和标签的样本数不同"));
        }
        Self::from_parts(
            design.as_slice().to_vec(),
            labels.as_slice().to_vec(),
            rows,
            features,
            outputs,
            n_neighbors,
            weights,
            ctx,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        fit_x: Vec<f64>,
        fit_y: Vec<f64>,
        rows: usize,
        features: usize,
        outputs: usize,
        n_neighbors: usize,
        weights: NeighborWeights,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        if rows == 0 || features == 0 || outputs == 0 {
            return Err(invalid("shape", ORIGIN, "矩阵行列必须非空"));
        }
        if n_neighbors == 0 || n_neighbors > rows {
            return Err(invalid(
                "n_neighbors",
                ORIGIN,
                "近邻数必须位于 [1, n_samples]",
            ));
        }
        let expected_x = rows.checked_mul(features).ok_or_else(|| overflow(ORIGIN))?;
        let expected_y = rows.checked_mul(outputs).ok_or_else(|| overflow(ORIGIN))?;
        if fit_x.len() != expected_x || fit_y.len() != expected_y {
            return Err(invalid("shape", ORIGIN, "存储矩阵长度与维度不符"));
        }
        if !fit_x.iter().all(|v| v.is_finite()) || !fit_y.iter().all(|v| v.is_finite()) {
            return Err(invalid("data", ORIGIN, "训练数据或目标含非有限值"));
        }
        let mut bytes = vec_bytes::<f64>(expected_x, ORIGIN)?;
        bytes = add_bytes(bytes, vec_bytes::<f64>(expected_y, ORIGIN)?, ORIGIN)?;
        bytes = add_bytes(bytes, vec_bytes::<f64>(rows, ORIGIN)?, ORIGIN)?;
        let permit = ctx.reserve(bytes)?;
        let x_norm_sq: Vec<f64> = fit_x
            .chunks_exact(features)
            .map(|row| neumaier_sum(row.iter().map(|v| v * v)))
            .collect();
        Ok(Self {
            fit_x,
            fit_y,
            x_norm_sq,
            rows,
            features,
            outputs,
            n_neighbors,
            weights,
            _permit: permit,
        })
    }

    pub fn fit_x(&self) -> &[f64] {
        &self.fit_x
    }

    pub fn fit_y(&self) -> &[f64] {
        &self.fit_y
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn features(&self) -> usize {
        self.features
    }

    pub fn outputs(&self) -> usize {
        self.outputs
    }

    pub fn n_neighbors(&self) -> usize {
        self.n_neighbors
    }

    pub fn weights(&self) -> NeighborWeights {
        self.weights
    }

    pub fn kneighbors(
        &self,
        queries: Matrix<'_>,
        ctx: &RunContext,
    ) -> Result<(Vec<Vec<f64>>, Vec<Vec<usize>>), Error> {
        ctx.check()?;
        if queries.cols() != self.features {
            return Err(invalid("queries", ORIGIN, "查询特征数与训练集不匹配"));
        }
        let n_queries = queries.rows();
        let k = self.n_neighbors;
        let mut distances = Vec::with_capacity(n_queries);
        let mut indices = Vec::with_capacity(n_queries);
        let mut keys = vec![f64::INFINITY; k];
        let mut idxs = vec![usize::MAX; k];

        for qi in 0..n_queries {
            checkpoint(qi, ctx)?;
            let q = queries.row(qi);
            let q_norm_sq = neumaier_sum(q.iter().map(|v| v * v));
            keys.fill(f64::INFINITY);
            idxs.fill(usize::MAX);

            for idx in 0..self.rows {
                let x = &self.fit_x[idx * self.features..(idx + 1) * self.features];
                // 与 sklearn euclidean_distances/ArgKmin 对齐：相同向量返回精确 0，
                // 其余按 Neumaier 补偿求和计算 ||x||^2 + ||q||^2 - 2 x·q，再以 heap_push 入堆。
                let dist2 = if x == q {
                    0.0
                } else {
                    let dot = neumaier_sum(x.iter().zip(q).map(|(a, b)| a * b));
                    (self.x_norm_sq[idx] + q_norm_sq - 2.0 * dot).max(0.0)
                };
                if dist2 >= keys[0] {
                    continue;
                }
                heap_push(&mut keys, &mut idxs, dist2, idx, k);
            }

            // 与 sklearn simultaneous_sort 一致对前 k 项按距离排序。
            simultaneous_sort(&mut keys, &mut idxs, 0, k);
            let row_d: Vec<f64> = keys.iter().map(|&d2| d2.sqrt()).collect();
            distances.push(row_d);
            indices.push(idxs.clone());
        }
        Ok((distances, indices))
    }

    pub fn predict(&self, queries: Matrix<'_>, ctx: &RunContext) -> Result<Vec<f64>, Error> {
        let (distances, indices) = self.kneighbors(queries, ctx)?;
        let n_queries = queries.rows();
        let total = n_queries
            .checked_mul(self.outputs)
            .ok_or_else(|| overflow(ORIGIN))?;
        let _permit = ctx.reserve(vec_bytes::<f64>(total, ORIGIN)?)?;
        let mut out = vec![0.0; total];

        for qi in 0..n_queries {
            checkpoint(qi, ctx)?;
            let row_d = &distances[qi];
            let row_i = &indices[qi];
            let dest = &mut out[qi * self.outputs..(qi + 1) * self.outputs];
            match self.weights {
                NeighborWeights::Uniform => {
                    let denom = self.n_neighbors as f64;
                    for &idx in row_i {
                        let y = &self.fit_y[idx * self.outputs..(idx + 1) * self.outputs];
                        for (acc, &val) in dest.iter_mut().zip(y) {
                            *acc += val;
                        }
                    }
                    for acc in dest.iter_mut() {
                        *acc /= denom;
                    }
                }
                NeighborWeights::Distance => {
                    let zero_count = row_d.iter().filter(|&&d| d == 0.0).count();
                    if zero_count > 0 {
                        // 存在零距离近邻时仅对全部零距离近邻等权平均，忽略其余非零近邻。
                        let denom = zero_count as f64;
                        for (&d, &idx) in row_d.iter().zip(row_i) {
                            if d == 0.0 {
                                let y = &self.fit_y[idx * self.outputs..(idx + 1) * self.outputs];
                                for (acc, &val) in dest.iter_mut().zip(y) {
                                    *acc += val;
                                }
                            }
                        }
                        for acc in dest.iter_mut() {
                            *acc /= denom;
                        }
                    } else {
                        let mut weight_sum = 0.0;
                        for (&d, &idx) in row_d.iter().zip(row_i) {
                            let w = 1.0 / d;
                            weight_sum += w;
                            let y = &self.fit_y[idx * self.outputs..(idx + 1) * self.outputs];
                            for (acc, &val) in dest.iter_mut().zip(y) {
                                *acc += w * val;
                            }
                        }
                        for acc in dest.iter_mut() {
                            *acc /= weight_sum;
                        }
                    }
                }
            }
            if !dest.iter().all(|v| v.is_finite()) {
                return Err(invalid("prediction", ORIGIN, "预测值超出有限数范围"));
            }
        }
        Ok(out)
    }
}

fn neumaier_sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for value in values {
        let next = sum + value;
        comp += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    sum + comp
}

fn dot_neumaier(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut corr = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        let v = x * y;
        let t = sum + v;
        corr += if sum.abs() >= v.abs() {
            (sum - t) + v
        } else {
            (v - t) + sum
        };
        sum = t;
    }
    sum + corr
}

fn heap_push(keys: &mut [f64], idxs: &mut [usize], val: f64, idx: usize, k: usize) {
    let mut i = 0usize;
    loop {
        let ic1 = 2 * i + 1;
        let ic2 = ic1 + 1;
        if ic1 >= k {
            break;
        }
        let swap = if ic2 >= k || keys[ic1] >= keys[ic2] {
            if keys[ic1] > val { ic1 } else { break }
        } else if keys[ic2] > val {
            ic2
        } else {
            break;
        };
        keys[i] = keys[swap];
        idxs[i] = idxs[swap];
        i = swap;
    }
    keys[i] = val;
    idxs[i] = idx;
}

fn simultaneous_sort(keys: &mut [f64], idxs: &mut [usize], lo: usize, hi: usize) {
    let size = hi - lo;
    if size <= 1 {
        return;
    }
    let mid = lo + size / 2;
    let pivot = keys[mid];
    keys.swap(mid, hi - 1);
    idxs.swap(mid, hi - 1);
    let mut store = lo;
    for i in lo..(hi - 1) {
        if keys[i] <= pivot {
            keys.swap(store, i);
            idxs.swap(store, i);
            store += 1;
        }
    }
    keys.swap(store, hi - 1);
    idxs.swap(store, hi - 1);
    simultaneous_sort(keys, idxs, lo, store);
    simultaneous_sort(keys, idxs, store + 1, hi);
}
