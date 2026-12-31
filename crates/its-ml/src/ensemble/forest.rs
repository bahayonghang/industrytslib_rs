//! `ExtraTrees` 与 `RandomForest` 原生实现（支持多输出、加权自助抽样与缺失值）。

use its_core::{Error, RunContext};

use super::classic::{ClassicTree, ClassicTreeTrace, SplitterMode};
use super::rng::Mt19937;
use super::{RAND_R_MAX, checkpoint, invalid, validate_weights};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ForestKind {
    ExtraTrees,
    RandomForest,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ForestParams {
    pub kind: ForestKind,
    pub n_estimators: usize,
    pub max_depth: usize,
    pub max_features: usize,
    pub bootstrap: bool,
    pub random_state: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ForestTrace {
    pub trees: Vec<ClassicTreeTrace>,
    pub tree_seeds: Vec<u32>,
    pub splitter_seeds: Vec<u32>,
    pub sample_indices: Vec<Vec<usize>>,
    pub staged: Vec<Vec<Vec<f64>>>,
    pub prediction: Vec<Vec<f64>>,
    pub effective_rounds: usize,
}

#[derive(Debug)]
pub struct Forest {
    kind: ForestKind,
    n_features: usize,
    n_outputs: usize,
    max_depth: usize,
    max_features: usize,
    bootstrap: bool,
    random_state: u32,
    trees: Vec<ClassicTree>,
    tree_seeds: Vec<u32>,
    splitter_seeds: Vec<u32>,
    sample_indices: Vec<Vec<usize>>,
}

impl Forest {
    #[allow(clippy::too_many_arguments)]
    pub fn fit(
        x: &[f64],
        rows: usize,
        cols: usize,
        y: &[f64],
        outputs: usize,
        sample_weight: Option<&[f64]>,
        params: &ForestParams,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        if rows == 0 || cols == 0 || outputs == 0 {
            return Err(invalid("shape", "训练矩阵维度必须非空"));
        }
        if x.len() != rows * cols || y.len() != rows * outputs {
            return Err(invalid("shape", "特征或标签元素总数与维度不符"));
        }
        if params.n_estimators == 0 || params.max_depth == 0 || params.max_features == 0 {
            return Err(invalid("parameters", "森林超参数必须为正整数"));
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(invalid("labels", "回归标签必须为有限数"));
        }
        let weights = validate_weights(sample_weight, rows, ctx)?;
        let weighted = sample_weight.is_some();
        let x_f32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        if x_f32.iter().any(|v| v.is_infinite()) {
            return Err(invalid("design", "特征不能包含无穷值"));
        }

        let mode = match params.kind {
            ForestKind::ExtraTrees => SplitterMode::Random,
            ForestKind::RandomForest => SplitterMode::Best,
        };
        let mut master = Mt19937::new(params.random_state);
        let mut tree_seeds = Vec::with_capacity(params.n_estimators);
        for _ in 0..params.n_estimators {
            tree_seeds.push(master.randint_i32(RAND_R_MAX)? as u32);
        }
        let mut splitter_seeds = Vec::with_capacity(params.n_estimators);
        let mut sample_indices = Vec::with_capacity(params.n_estimators);
        let mut trees = Vec::with_capacity(params.n_estimators);

        for &tree_seed in &tree_seeds {
            ctx.check()?;
            let mut tree_rng = Mt19937::new(tree_seed);
            let splitter_seed = tree_rng.randint_i32(RAND_R_MAX)? as u32;
            let (indices, tree_weights) = if params.bootstrap {
                let mut boot_rng = Mt19937::new(tree_seed);
                let indices = if weighted {
                    boot_rng.choice_weighted(&weights, rows)?
                } else {
                    let mut out = Vec::with_capacity(rows);
                    for _ in 0..rows {
                        out.push(boot_rng.randint_i32(rows as i32)? as usize);
                    }
                    out
                };
                // 关键契约：自助抽样计数本身即树权重，绝不二次乘以原始 sample_weight。
                let mut counts = vec![0.0; rows];
                for &idx in &indices {
                    counts[idx] += 1.0;
                }
                (indices, counts)
            } else {
                ((0..rows).collect(), weights.clone())
            };
            let tree = ClassicTree::fit(
                &x_f32,
                rows,
                cols,
                y,
                outputs,
                &tree_weights,
                params.max_depth,
                params.max_features,
                mode,
                splitter_seed,
                ctx,
            )?;
            splitter_seeds.push(splitter_seed);
            sample_indices.push(indices);
            trees.push(tree);
        }

        Ok(Self {
            kind: params.kind,
            n_features: cols,
            n_outputs: outputs,
            max_depth: params.max_depth,
            max_features: params.max_features,
            bootstrap: params.bootstrap,
            random_state: params.random_state,
            trees,
            tree_seeds,
            splitter_seeds,
            sample_indices,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        params: &ForestParams,
        n_features: usize,
        n_outputs: usize,
        trees: Vec<ClassicTree>,
        tree_seeds: Vec<u32>,
        splitter_seeds: Vec<u32>,
        sample_indices: Vec<Vec<usize>>,
    ) -> Result<Self, Error> {
        if trees.is_empty() || trees.len() != params.n_estimators {
            return Err(invalid("trees", "森林树数量与配置不符"));
        }
        if tree_seeds.len() != trees.len()
            || splitter_seeds.len() != trees.len()
            || sample_indices.len() != trees.len()
        {
            return Err(invalid("trees", "树种子或抽样索引数量不符"));
        }
        for tree in &trees {
            if tree.n_features() != n_features || tree.n_outputs() != n_outputs {
                return Err(invalid("trees", "单棵树输入或输出维度不一致"));
            }
        }
        Ok(Self {
            kind: params.kind,
            n_features,
            n_outputs,
            max_depth: params.max_depth,
            max_features: params.max_features,
            bootstrap: params.bootstrap,
            random_state: params.random_state,
            trees,
            tree_seeds,
            splitter_seeds,
            sample_indices,
        })
    }

    pub fn kind(&self) -> ForestKind {
        self.kind
    }

    pub fn params(&self) -> ForestParams {
        ForestParams {
            kind: self.kind,
            n_estimators: self.trees.len(),
            max_depth: self.max_depth,
            max_features: self.max_features,
            bootstrap: self.bootstrap,
            random_state: self.random_state,
        }
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    pub fn n_outputs(&self) -> usize {
        self.n_outputs
    }

    pub fn trees(&self) -> &[ClassicTree] {
        &self.trees
    }

    pub fn tree_seeds(&self) -> &[u32] {
        &self.tree_seeds
    }

    pub fn splitter_seeds(&self) -> &[u32] {
        &self.splitter_seeds
    }

    pub fn sample_indices(&self) -> &[Vec<usize>] {
        &self.sample_indices
    }

    pub fn predict(
        &self,
        x: &[f64],
        rows: usize,
        ctx: &RunContext,
    ) -> Result<Vec<Vec<f64>>, Error> {
        ctx.check()?;
        if rows == 0 || x.len() != rows * self.n_features {
            return Err(invalid("design", "预测矩阵维度与模型不符"));
        }
        let x_f32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let n_trees = self.trees.len() as f64;
        let mut out = vec![vec![0.0; self.n_outputs]; rows];
        for i in 0..rows {
            checkpoint(i, ctx)?;
            let row = &x_f32[i * self.n_features..(i + 1) * self.n_features];
            for tree in &self.trees {
                let leaf = tree.apply_row(row)?;
                let vals = &tree.node_values()[leaf];
                for (acc, &v) in out[i].iter_mut().zip(vals) {
                    *acc += v;
                }
            }
            for acc in &mut out[i] {
                *acc /= n_trees;
            }
        }
        Ok(out)
    }

    pub fn trace(&self, x: &[f64], rows: usize, ctx: &RunContext) -> Result<ForestTrace, Error> {
        ctx.check()?;
        if rows == 0 || x.len() != rows * self.n_features {
            return Err(invalid("design", "预测矩阵维度与模型不符"));
        }
        let x_f32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let mut trees = Vec::with_capacity(self.trees.len());
        let mut running = vec![vec![0.0; self.n_outputs]; rows];
        let mut staged = Vec::with_capacity(self.trees.len());
        for (k, tree) in self.trees.iter().enumerate() {
            let t = tree.trace(&x_f32, rows, ctx)?;
            for (acc_row, pred_row) in running.iter_mut().zip(&t.tree_prediction) {
                for (acc, &v) in acc_row.iter_mut().zip(pred_row) {
                    *acc += v;
                }
            }
            let denom = (k + 1) as f64;
            let avg = running
                .iter()
                .map(|r| r.iter().map(|&v| v / denom).collect())
                .collect();
            staged.push(avg);
            trees.push(t);
        }
        let prediction = staged.last().cloned().unwrap_or_default();
        Ok(ForestTrace {
            trees,
            tree_seeds: self.tree_seeds.clone(),
            splitter_seeds: self.splitter_seeds.clone(),
            sample_indices: self.sample_indices.clone(),
            staged,
            prediction,
            effective_rounds: self.trees.len(),
        })
    }
}
