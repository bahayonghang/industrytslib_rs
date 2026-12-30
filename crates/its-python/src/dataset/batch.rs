//! 分区仅保存索引范围，取下一批时才请 SDK 还原可见版本及其监督标签。
use super::{Store, invalid};
use crate::{buffer::view, compute, context::CopyProgress, error};
use its_core::{Error, MemoryPermit, RunContext};
use its_dataset::{Cell, Partition};
use numpy::PyArrayDyn;
use pyo3::prelude::*;
use std::{ops::Range, sync::Arc};

#[pyclass(frozen, module = "industrytslib_rs.dataset")]
pub(super) struct DatasetPartition {
    store: Arc<Store>,
    range: Range<usize>,
}

impl DatasetPartition {
    pub(super) fn new(store: &Arc<Store>, partition: Partition) -> Self {
        let windows = store.data().windows();
        let range = match partition {
            Partition::Train => 0..windows.partition_point(|w| w.partition == Partition::Train),
            Partition::Validation => {
                windows.partition_point(|w| w.partition == Partition::Train)
                    ..windows.partition_point(|w| w.partition != Partition::Test)
            }
            Partition::Test => {
                windows.partition_point(|w| w.partition != Partition::Test)..windows.len()
            }
        };
        Self {
            store: Arc::clone(store),
            range,
        }
    }
}

#[pymethods]
impl DatasetPartition {
    fn __len__(&self) -> usize {
        self.range.len()
    }

    fn batches(&self, batch_size: usize) -> PyResult<DatasetBatches> {
        if batch_size == 0 {
            return Err(error(invalid("batch_size", "批次大小必须为正")));
        }
        Ok(DatasetBatches {
            store: Arc::clone(&self.store),
            range: self.range.clone(),
            size: batch_size,
        })
    }
}

#[pyclass(module = "industrytslib_rs.dataset")]
struct DatasetBatches {
    store: Arc<Store>,
    range: Range<usize>,
    size: usize,
}

/// 输入轴 [批, 历史, 特征]，标签轴 [批, 预测步, 目标]。无效格数值为零，以掩码为准。
#[pyclass(frozen, get_all, module = "industrytslib_rs.dataset")]
pub(super) struct DatasetBatch {
    anchors: Py<PyArrayDyn<i64>>,
    inputs: Py<PyArrayDyn<f64>>,
    valid: Py<PyArrayDyn<bool>>,
    labels: Py<PyArrayDyn<f64>>,
    label_valid: Py<PyArrayDyn<bool>>,
}

struct Dense {
    values: Vec<f64>,
    valid: Vec<bool>,
    shape: [usize; 3],
    data_permit: MemoryPermit,
    valid_permit: MemoryPermit,
}

impl Dense {
    const CELL_BYTES: usize = size_of::<f64>() + size_of::<bool>();

    fn extract(
        cells: &[Cell],
        shape: [usize; 3],
        ctx: &RunContext,
        output: &mut MemoryPermit,
        copy: &mut CopyProgress<'_>,
    ) -> Result<Self, Error> {
        let data_permit = output.split_off(cells.len() * size_of::<f64>())?;
        let valid_permit = output.split_off(cells.len() * size_of::<bool>())?;
        let mut values = Vec::with_capacity(cells.len());
        let mut valid = Vec::with_capacity(cells.len());
        for chunk in cells.chunks(1024) {
            ctx.check()?;
            for cell in chunk {
                values.push(cell.value.unwrap_or_default());
                valid.push(cell.valid());
            }
            copy.add(chunk.len() * Self::CELL_BYTES);
        }
        Ok(Self {
            values,
            valid,
            shape,
            data_permit,
            valid_permit,
        })
    }
}

#[pymethods]
impl DatasetBatches {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<DatasetBatch>> {
        let count = self.size.min(self.range.len());
        if count == 0 {
            return Ok(None);
        }
        let end = self.range.start + count;
        let token = &self.store.token;
        let (anchors, permit, x, y) = compute(py, token, |ctx| {
            let data = self.store.data();
            let cfg = data.config();
            let (batch, mut output) =
                data.batch_for_export(self.range.start..end, Dense::CELL_BYTES)?;
            let mut copy = token.copying("dataset_batch_to_numpy");
            let inputs = Dense::extract(
                batch.history(),
                [count, cfg.history, cfg.features.len()],
                ctx,
                &mut output,
                &mut copy,
            )?;
            let labels = Dense::extract(
                batch.labels(),
                [count, cfg.horizon, cfg.targets.len()],
                ctx,
                &mut output,
                &mut copy,
            )?;
            drop(copy);
            let (anchors, permit) = batch.into_anchors()?;
            Ok((anchors, permit, inputs, labels))
        })?;
        // 许可逐数组移交，切片不会钉住同批的其余数组、窗口索引或数据源。
        let batch = DatasetBatch {
            anchors: view(py, anchors, &[count], permit)?.unbind(),
            inputs: view(py, x.values, &x.shape, x.data_permit)?.unbind(),
            valid: view(py, x.valid, &x.shape, x.valid_permit)?.unbind(),
            labels: view(py, y.values, &y.shape, y.data_permit)?.unbind(),
            label_valid: view(py, y.valid, &y.shape, y.valid_permit)?.unbind(),
        };
        token.ctx.check().map_err(error)?;
        self.range.start = end;
        Ok(Some(batch))
    }
}
