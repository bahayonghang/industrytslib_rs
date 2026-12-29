use std::alloc::Layout;
use std::ops::{Deref, DerefMut};

use faer::linalg::svd::{ComputeSvdVectors::Thin, svd_scratch};
use its_core::{Error, MemoryPermit, RunContext};

pub(super) fn overflow() -> Error {
    super::invalid("shape", "矩阵维度或工作区字节数溢出")
}

/// 行连续的展平数据或预测值。只暴露切片，不能取走分配或改变容量。
#[derive(Debug)]
pub struct Values {
    data: Vec<f64>,
    _permit: MemoryPermit,
}

impl Values {
    pub fn zeros(rows: usize, cols: usize, ctx: &RunContext) -> Result<Self, Error> {
        let n = rows.checked_mul(cols).ok_or_else(overflow)?;
        let permit = ctx.reserve(bytes::<f64>(n).ok_or_else(overflow)?)?;
        Ok(Self {
            data: vec![0.; n],
            _permit: permit,
        })
    }

    pub(super) fn prediction(
        rows: usize,
        outputs: usize,
        features: usize,
        ctx: &RunContext,
    ) -> Result<(Self, MemoryPermit), Error> {
        let n = rows.checked_mul(outputs).ok_or_else(overflow)?;
        let kept = bytes::<f64>(n).ok_or_else(overflow)?;
        let scratch = bytes::<f64>(features).ok_or_else(overflow)?;
        let mut permit = ctx.reserve(kept.checked_add(scratch).ok_or_else(overflow)?)?;
        let values = Self {
            data: vec![0.; n],
            _permit: permit.split_off(kept)?,
        };
        Ok((values, permit))
    }
}

impl Deref for Values {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        &self.data
    }
}

impl DerefMut for Values {
    fn deref_mut(&mut self) -> &mut [f64] {
        &mut self.data
    }
}

fn bytes<T>(len: usize) -> Option<usize> {
    Some(Layout::array::<T>(len).ok()?.size())
}

// faer 的 f64 Mat/Diag 每列按 64 字节对齐；先校验列跨度与容量，不能只算逻辑元素。
fn matrix(rows: usize, cols: usize) -> Option<usize> {
    let stride = rows.checked_next_multiple_of(64 / size_of::<f64>())?;
    bytes::<f64>(stride.checked_mul(cols)?)
}

/// 返回各阶段同时存活的最大字节数，以及训练完成后仍由模型持有的部分。
pub(super) fn fit_bytes(
    rows: usize,
    features: usize,
    outputs: usize,
    center: bool,
) -> Option<(usize, usize)> {
    let rank = rows.min(features);
    let kept = bytes::<Vec<f64>>(outputs)?
        .checked_add(bytes::<f64>(features.checked_mul(outputs)?)?)?
        .checked_add(bytes::<f64>(outputs)?)?;
    let centered = if center {
        bytes::<f64>(
            features
                .checked_add(outputs)?
                .checked_mul(rows.checked_add(1)?)?,
        )?
    } else {
        0
    };
    let vectors = matrix(rows, rank)?
        .checked_add(matrix(features, rank)?)?
        .checked_add(matrix(rank, 1)?)?;
    // 与 thin_svd 使用相同的向量模式、并行度和默认参数。分解暂存先于投影释放。
    let scratch = svd_scratch::<f64>(
        rows,
        features,
        Thin,
        Thin,
        faer::get_global_parallelism(),
        Default::default(),
    )
    .layout()
    .ok()?
    .size();
    let weights = matrix(features, outputs)?;
    let products = matrix(rank, outputs)?.checked_add(weights)?;
    let solve = vectors.checked_add(scratch.max(products))?;
    let peak = centered.checked_add(solve.max(weights.checked_add(kept)?))?;
    Some((peak, kept))
}
