use candle_core::{CpuStorage, Device, Storage, Tensor};
use its_core::{Error, MemoryPermit, RunContext};
use its_models::dlinear::workspace::{Validation, Workspace};
use its_models::dlinear::{Config, DLinear, NamedView, check_finite};
use rand::{RngCore, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::{Sgd, backend, invalid, workspace};

mod checkpoint;

pub struct Batch {
    pub input: Tensor,
    pub target: Tensor,
}

pub struct Data {
    pub train: Batch,
    pub validation: Batch,
}

#[derive(Clone, Copy, Serialize)]
pub struct Settings {
    pub seed: u64,
    pub batch_size: usize,
    pub lr: f32,
    pub momentum: f32,
}

/// 顺序和损失只能随轮次结果借用，不能在归还配额后继续持有原数组。
///
/// ```compile_fail,E0616
/// use its_train::dlinear::Epoch;
/// fn take(epoch: Epoch) -> Vec<u32> {
///     epoch.order
/// }
/// ```
#[derive(Debug)]
pub struct Epoch {
    number: u64,
    order: Vec<u32>,
    losses: Vec<f32>,
    lr: f32,
    validation_mse: f32,
    best_epoch: u64,
    best_mse: f32,
    _permit: MemoryPermit,
}

impl Epoch {
    pub fn number(&self) -> u64 {
        self.number
    }

    pub fn order(&self) -> &[u32] {
        &self.order
    }

    pub fn losses(&self) -> &[f32] {
        &self.losses
    }

    pub fn lr(&self) -> f32 {
        self.lr
    }

    pub fn validation_mse(&self) -> f32 {
        self.validation_mse
    }

    pub fn best_epoch(&self) -> u64 {
        self.best_epoch
    }

    pub fn best_mse(&self) -> f32 {
        self.best_mse
    }
}

impl PartialEq for Epoch {
    fn eq(&self, other: &Self) -> bool {
        self.number == other.number
            && self.order == other.order
            && self.losses == other.losses
            && self.lr == other.lr
            && self.validation_mse == other.validation_mse
            && self.best_epoch == other.best_epoch
            && self.best_mse == other.best_mse
    }
}

struct Best {
    model: DLinear,
    epoch: u64,
    mse: f32,
}

pub struct Trainer {
    model: DLinear,
    optimizer: Sgd,
    settings: Settings,
    data: Data,
    snapshot: [u8; 32],
    rng: ChaCha8Rng,
    completed: u64,
    best: Option<Best>,
}

impl Batch {
    fn prepare(
        &mut self,
        config: &Config,
        hash: &mut Sha256,
        run: &RunContext,
    ) -> Result<(), Error> {
        let count = self.input.dim(0).map_err(backend)?;
        if count == 0 || count > u32::MAX as usize {
            return Err(invalid("samples", "训练和验证分区都需要非空且可索引的样本"));
        }
        for (tensor, len) in [
            (&mut self.input, config.seq_len),
            (&mut self.target, config.pred_len),
        ] {
            if tensor.dims() != [count, len, config.channels.len()] {
                return Err(invalid("data", "输入或监督的批次、时间、通道与配置不符"));
            }
            run.check()?;
            // 连续视图也可能与外部 Var 共享存储。按逻辑视图只复制一次，再对私有副本取摘要。
            *tensor = tensor.detach().force_contiguous().map_err(backend)?;
            check_finite(tensor).map_err(backend)?;
            for dim in tensor.dims() {
                hash.update((*dim as u64).to_le_bytes());
            }
            let (storage, layout) = tensor.storage_and_layout();
            let Storage::Cpu(CpuStorage::F32(values)) = &*storage else {
                return Err(invalid("data", "仅接受 CPU float32 数据"));
            };
            let start = layout.start_offset();
            for chunk in values[start..start + tensor.elem_count()].chunks(4096) {
                run.check()?;
                for x in chunk {
                    hash.update(x.to_le_bytes());
                }
            }
        }
        Ok(())
    }

    fn select(&self, ids: &[u32]) -> candle_core::Result<Self> {
        let indices = Tensor::from_slice(ids, ids.len(), &Device::Cpu)?;
        Ok(Self {
            input: self.input.index_select(&indices, 0)?,
            target: self.target.index_select(&indices, 0)?,
        })
    }
}

impl Trainer {
    fn score(
        &self,
        model: &DLinear,
        run: &RunContext,
        scoring: &mut Validation<'_>,
    ) -> Result<f32, Error> {
        let validation = &self.data.validation;
        let samples = validation.input.dims()[0];
        let batch = self.settings.batch_size;
        let mut weighted = 0.;
        for start in (0..samples).step_by(batch) {
            run.check()?;
            let count = batch.min(samples - start);
            let input = validation.input.narrow(0, start, count).map_err(backend)?;
            let target = validation.target.narrow(0, start, count).map_err(backend)?;
            let loss = scoring.mse(model, &input, &target)?;
            // 各样本的时间和通道数相同，按实际行数还原尾批权重。
            weighted += f64::from(loss) * count as f64;
        }
        Ok((weighted / samples as f64) as f32)
    }

    /// 先核算输入、模型和冻结副本，恢复路径已持有相应分区的许可。
    pub fn new(
        run: &RunContext,
        model: DLinear,
        data: Data,
        settings: Settings,
    ) -> Result<Self, Error> {
        run.check()?;
        let _snapshot = run.reserve(workspace::snapshot(&data, Some(&model))?)?;
        Self::initialize(run, model, data, settings)
    }

    fn initialize(
        run: &RunContext,
        model: DLinear,
        mut data: Data,
        settings: Settings,
    ) -> Result<Self, Error> {
        if settings.batch_size == 0 {
            return Err(invalid("batch_size", "批次大小必须为正"));
        }
        let optimizer = Sgd::new(settings.lr, settings.momentum)?;
        let mut hash = Sha256::new();
        data.train.prepare(model.config(), &mut hash, run)?;
        data.validation.prepare(model.config(), &mut hash, run)?;
        run.check()?;
        Ok(Self {
            model,
            optimizer,
            settings,
            data,
            snapshot: hash.finalize().into(),
            rng: ChaCha8Rng::seed_from_u64(settings.seed),
            completed: 0,
            best: None,
        })
    }

    pub fn model(&self) -> &DLinear {
        &self.model
    }

    pub fn best(&self) -> Option<&DLinear> {
        self.best.as_ref().map(|best| &best.model)
    }

    /// 只读动量，不向调用方交出可原地修改的 Candle 张量。
    ///
    /// ```compile_fail,E0599
    /// use its_train::dlinear::Trainer;
    /// fn rewrite(trainer: &Trainer, ids: &candle_core::Tensor, src: &candle_core::Tensor) {
    ///     let bias = trainer.velocity().get("Linear_Trend.bias").unwrap();
    ///     bias.scatter_set(ids, src, 0).unwrap();
    /// }
    /// ```
    pub fn velocity(&self) -> NamedView<'_> {
        NamedView::from(self.optimizer.velocity.as_ref())
    }

    fn samples(&self) -> usize {
        self.data.train.input.dims()[0]
    }

    fn batches(&self) -> usize {
        self.samples().div_ceil(self.settings.batch_size)
    }

    // 每轮主随机流消耗两个 32 位字。提交和恢复共用同一组可序列化的计数器边界。
    fn checked_position(&self, epochs: u64) -> Result<u64, Error> {
        epochs
            .checked_mul(self.batches() as u64)
            .and_then(|_| epochs.checked_mul(2))
            .ok_or_else(|| invalid("progress", "累计训练步数或随机流位置溢出"))
    }

    pub fn steps(&self) -> u64 {
        self.completed * self.batches() as u64
    }

    /// 只提交完整轮次。模型和优化器共享只读旧张量，途中取消不会推进随机流或覆盖最佳结果。
    pub fn epoch(&mut self, run: &RunContext) -> Result<Epoch, Error> {
        run.check()?;
        let number = self.completed + 1;
        self.checked_position(number)?;
        let plan = workspace::epoch(
            &self.model,
            &self.data,
            self.settings,
            &self.optimizer.velocity,
            self.best
                .as_ref()
                .filter(|b| b.epoch < self.completed)
                .map(|b| &b.model),
        )?;
        let mut workspace = Workspace::reserve(run, plan.peak)?;
        let permit = workspace.split_off(plan.result)?;
        let mut rng = self.rng.clone();
        let mut order: Vec<_> = (0..self.samples() as u32).collect();
        // 每轮恰好从主流取一个种子，洗牌所需随机字数不影响后续轮次。
        order.shuffle(&mut ChaCha8Rng::seed_from_u64(rng.next_u64()));
        let mut model = self.model.clone();
        let mut optimizer = self.optimizer.clone();
        let mut losses = Vec::with_capacity(self.batches());
        for ids in order.chunks(self.settings.batch_size) {
            run.check()?;
            let batch = self.data.train.select(ids).map_err(backend)?;
            let update = optimizer.compute(&mut workspace, &model, &batch.input, &batch.target)?;
            losses.push(update.backward.loss());
            model = update.model;
            optimizer.velocity = update.velocity;
        }
        let validation_mse = self.score(&model, run, &mut workspace.validation())?;
        run.check()?;
        if self
            .best
            .as_ref()
            .is_none_or(|best| validation_mse < best.mse)
        {
            self.best = Some(Best {
                model: model.clone(),
                epoch: number,
                mse: validation_mse,
            });
        }
        self.completed = number;
        self.rng = rng;
        self.model = model;
        self.optimizer = optimizer;
        let best = self.best.as_ref().unwrap();
        Ok(Epoch {
            number,
            order,
            losses,
            lr: self.optimizer.lr,
            validation_mse,
            best_epoch: best.epoch,
            best_mse: best.mse,
            _permit: permit,
        })
    }
}
