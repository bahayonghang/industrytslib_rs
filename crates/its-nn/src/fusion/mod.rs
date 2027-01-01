//! 分钟级质量融合模型（#27）共用纯 `candle-core` CPU `f32` 基础算子。

pub mod attention;
pub mod conv1d;
pub mod dwt1d;
pub mod film;
pub mod norm;

pub use crate::batch_norm::{BatchNorm1d, BatchNormState};
pub use attention::MultiheadSelfAttention;
pub use conv1d::{conv1d_f32, conv1d_k1_f32, linear_nd_f32};
pub use dwt1d::{Dwt1d, Dwt1dMode};
pub use film::FiLM;
pub use norm::{
    GroupNorm, LayerNorm, adaptive_avg_pool1d_1, adaptive_max_pool1d_1, gcd, l2_normalize_last_dim,
    sigmoid_f32, softmax_last_dim, softplus_f32, wafinet_v2_groups,
};
