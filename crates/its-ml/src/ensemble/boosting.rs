//! `GradientBoosting` 原生实现（支持加权、负梯度轨迹、拒收多输出与缺失值）。

use its_core::{Error, RunContext};

use super::classic::{ClassicTree, ClassicTreeTrace, SplitterMode};
use super::rng::Mt19937;
use super::{
    MISSING_X_ERROR, RAND_R_MAX, checkpoint, invalid, multioutput_error, validate_weights,
    value_error, weighted_mean,
};

#[derive(Clone, Debug, PartialEq)]
pub struct GradientBoostingParams {
    pub n_estimators: usize,
    pub learning_rate: f64,
    pub max_depth: usize,
    pub max_features: usize,
    pub random_state: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BoostingTrace {
    pub trees: Vec<ClassicTreeTrace>,
    pub initial: f64,
    pub splitter_seeds: Vec<u32>,
    pub negative_gradient: Vec<Vec<f64>>,
    pub train_score: Vec<f64>,
    pub staged: Vec<Vec<f64>>,
    pub prediction: Vec<f64>,
    pub effective_rounds: usize,
}

#[derive(Debug)]
pub struct GradientBoosting {
    n_features: usize,
    learning_rate: f64,
    max_depth: usize,
    max_features: usize,
    random_state: u32,
    initial: f64,
    trees: Vec<ClassicTree>,
    splitter_seeds: Vec<u32>,
    train_score: Vec<f64>,
}

impl GradientBoosting {
    #[allow(clippy::too_many_arguments)]
    pub fn fit(
        x: &[f64],
        rows: usize,
        cols: usize,
        y: &[f64],
        outputs: usize,
        sample_weight: Option<&[f64]>,
        params: &GradientBoostingParams,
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
        if params.n_estimators == 0 || params.max_depth == 0 || params.max_features == 0 {
            return Err(invalid("parameters", "GradientBoosting 超参数必须为正"));
        }
        if !params.learning_rate.is_finite() || params.learning_rate <= 0.0 {
            return Err(invalid("learning_rate", "学习率必须为正有限数"));
        }
        if x.iter().any(|v| v.is_nan()) {
            return Err(value_error("design", MISSING_X_ERROR));
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(invalid("labels", "回归标签必须为有限数"));
        }
        let x_f32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        if x_f32.iter().any(|v| v.is_infinite()) {
            return Err(invalid("design", "特征不能包含无穷值"));
        }
        let weights = validate_weights(sample_weight, rows, ctx)?;
        let total_w: f64 = weights.iter().sum();
        let initial = weighted_mean(y, &weights)?;

        let mut rng = Mt19937::new(params.random_state);
        let mut raw_pred = vec![initial; rows];
        let mut residual = vec![0.0; rows];
        let mut trees = Vec::with_capacity(params.n_estimators);
        let mut splitter_seeds = Vec::with_capacity(params.n_estimators);
        let mut train_score = Vec::with_capacity(params.n_estimators);

        for _ in 0..params.n_estimators {
            ctx.check()?;
            for ((r, &yi), &pi) in residual.iter_mut().zip(y).zip(&raw_pred) {
                *r = yi - pi;
            }
            let splitter_seed = rng.randint_i32(RAND_R_MAX)? as u32;
            let tree = ClassicTree::fit(
                &x_f32,
                rows,
                cols,
                &residual,
                1,
                &weights,
                params.max_depth,
                params.max_features,
                SplitterMode::Best,
                splitter_seed,
                ctx,
            )?;
            let mut mse_sum = 0.0;
            for i in 0..rows {
                checkpoint(i, ctx)?;
                let leaf = tree.apply_row(&x_f32[i * cols..(i + 1) * cols])?;
                raw_pred[i] += params.learning_rate * tree.node_values()[leaf][0];
                let diff = y[i] - raw_pred[i];
                mse_sum += weights[i] * diff * diff;
            }
            train_score.push(mse_sum / total_w);
            splitter_seeds.push(splitter_seed);
            trees.push(tree);
        }

        Ok(Self {
            n_features: cols,
            learning_rate: params.learning_rate,
            max_depth: params.max_depth,
            max_features: params.max_features,
            random_state: params.random_state,
            initial,
            trees,
            splitter_seeds,
            train_score,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        params: &GradientBoostingParams,
        n_features: usize,
        initial: f64,
        trees: Vec<ClassicTree>,
        splitter_seeds: Vec<u32>,
        train_score: Vec<f64>,
    ) -> Result<Self, Error> {
        if trees.is_empty() || trees.len() != params.n_estimators {
            return Err(invalid("trees", "GradientBoosting 树数量与配置不符"));
        }
        if !initial.is_finite() {
            return Err(invalid("initial", "初始预测值必须有限"));
        }
        if splitter_seeds.len() != trees.len()
            || (!train_score.is_empty() && train_score.len() != trees.len())
        {
            return Err(invalid("trees", "种子或训练损失轨迹长度不符"));
        }
        if train_score.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(invalid("train_score", "训练损失必须为非负有限数"));
        }
        for tree in &trees {
            if tree.n_features() != n_features || tree.n_outputs() != 1 {
                return Err(invalid("trees", "GradientBoosting 单树维度不符"));
            }
        }
        Ok(Self {
            n_features,
            learning_rate: params.learning_rate,
            max_depth: params.max_depth,
            max_features: params.max_features,
            random_state: params.random_state,
            initial,
            trees,
            splitter_seeds,
            train_score,
        })
    }

    pub fn params(&self) -> GradientBoostingParams {
        GradientBoostingParams {
            n_estimators: self.trees.len(),
            learning_rate: self.learning_rate,
            max_depth: self.max_depth,
            max_features: self.max_features,
            random_state: self.random_state,
        }
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    pub fn initial(&self) -> f64 {
        self.initial
    }

    pub fn trees(&self) -> &[ClassicTree] {
        &self.trees
    }

    pub fn splitter_seeds(&self) -> &[u32] {
        &self.splitter_seeds
    }

    pub fn train_score(&self) -> &[f64] {
        &self.train_score
    }

    pub fn predict(&self, x: &[f64], rows: usize, ctx: &RunContext) -> Result<Vec<f64>, Error> {
        ctx.check()?;
        if rows == 0 || x.len() != rows * self.n_features {
            return Err(invalid("design", "预测矩阵维度与模型不符"));
        }
        if x.iter().any(|v| v.is_nan()) {
            return Err(value_error("design", MISSING_X_ERROR));
        }
        let x_f32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let mut out = vec![self.initial; rows];
        for i in 0..rows {
            checkpoint(i, ctx)?;
            let row = &x_f32[i * self.n_features..(i + 1) * self.n_features];
            for tree in &self.trees {
                let leaf = tree.apply_row(row)?;
                out[i] += self.learning_rate * tree.node_values()[leaf][0];
            }
        }
        Ok(out)
    }

    pub fn trace(
        &self,
        x: &[f64],
        rows: usize,
        labels: &[f64],
        ctx: &RunContext,
    ) -> Result<BoostingTrace, Error> {
        ctx.check()?;
        if rows == 0 || x.len() != rows * self.n_features {
            return Err(invalid("design", "预测矩阵维度与模型不符"));
        }
        if labels.len() > rows {
            return Err(invalid("labels", "标签数量超过样本数"));
        }
        if x.iter().any(|v| v.is_nan()) {
            return Err(value_error("design", MISSING_X_ERROR));
        }
        let x_f32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let mut prev = vec![self.initial; rows];
        let mut trees = Vec::with_capacity(self.trees.len());
        let mut negative_gradient = Vec::with_capacity(self.trees.len());
        let mut staged = Vec::with_capacity(self.trees.len());

        for tree in &self.trees {
            let neg_g: Vec<f64> = labels
                .iter()
                .zip(&prev[..labels.len()])
                .map(|(&y, &p)| y - p)
                .collect();
            let t = tree.trace(&x_f32, rows, ctx)?;
            for (p, tp) in prev.iter_mut().zip(&t.tree_prediction) {
                *p += self.learning_rate * tp[0];
            }
            negative_gradient.push(neg_g);
            staged.push(prev.clone());
            trees.push(t);
        }
        Ok(BoostingTrace {
            trees,
            initial: self.initial,
            splitter_seeds: self.splitter_seeds.clone(),
            negative_gradient,
            train_score: self.train_score.clone(),
            staged,
            prediction: prev,
            effective_rounds: self.trees.len(),
        })
    }
}
