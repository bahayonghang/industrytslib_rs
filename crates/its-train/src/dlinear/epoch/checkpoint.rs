use std::path::Path;

use candle_core::{CpuStorage, Storage};
use its_core::{Error, RunContext};
use its_models::dlinear::{Config, DLinear, TrainingPackage, check_finite};
use serde_json::{Value, json};

use super::{Best, Data, Settings, Trainer, backend, invalid, workspace};

impl Trainer {
    fn state(&self, best: &Best) -> Value {
        json!({
            "scheduler": {"type":"constant", "lr":self.optimizer.lr},
            "scaler": {"enabled":false, "dtype":"float32"},
            "rng": {"type":"ChaCha8", "seed":self.settings.seed, "word_pos":self.rng.get_word_pos()},
            "sampler": {"type":"shuffle", "samples":self.samples(), "cursor":0, "next_epoch":self.completed + 1},
            "progress": {"epochs":self.completed, "steps":self.steps(), "boundary":"epoch"},
            "selection": {
                "metric":"validation_mse", "direction":"min", "ties":"first", "partition":"best",
                "best_epoch":best.epoch, "best_mse":best.mse, "stale_epochs":self.completed - best.epoch,
            },
            "snapshot": {"sha256":self.snapshot},
            "config": {"version":1, "device":"cpu", "loss":"mse_mean", "optimizer":"SGD", "settings":self.settings},
        })
    }

    pub fn save(&self, directory: &Path) -> Result<(), Error> {
        let best = self
            .best
            .as_ref()
            .ok_or_else(|| invalid("progress", "只能在完成整轮后保存"))?;
        self.model
            .save_training(directory, &best.model, self.velocity(), &self.state(best))
    }

    /// 仅接受同一数据、网络结构与训练配置的整轮包，不将缺失状态解释为初始状态。
    pub fn resume(
        run: &RunContext,
        directory: &Path,
        network: &Config,
        data: Data,
        settings: Settings,
    ) -> Result<Self, Error> {
        run.check()?;
        let restoring = workspace::restore(network, &data)?;
        let _restore = run.reserve(restoring)?;
        let TrainingPackage {
            model,
            best,
            velocity,
            state,
        } = DLinear::load_training(directory, network, run)?;
        run.check()?;
        let mut trainer = Self::new(model, data, settings)?;
        run.check()?;
        let integer = |section: &str, key: &str| {
            state[section][key]
                .as_u64()
                .ok_or_else(|| invalid(section, "缺少有效的训练计数器"))
        };
        let completed = integer("progress", "epochs")?;
        let best_epoch = integer("selection", "best_epoch")?;
        let position = integer("rng", "word_pos")?;
        if !(1..=completed).contains(&best_epoch)
            || completed.checked_mul(2) != Some(position)
            || completed.checked_mul(trainer.batches() as u64).is_none()
        {
            return Err(invalid("progress", "轮次、随机流和训练步数不一致"));
        }
        if best_epoch == completed {
            // 两个分区均已按同一配置解码为独立的连续 CPU 参数；精确恢复还要区分正负零。
            for (name, current) in trainer.model.parameters() {
                let (current, _) = current.storage_and_layout();
                let (selected, _) = best.parameters()[name].storage_and_layout();
                let (Storage::Cpu(CpuStorage::F32(a)), Storage::Cpu(CpuStorage::F32(b))) =
                    (&*current, &*selected)
                else {
                    return Err(invalid("weights", "仅接受 CPU float32 参数"));
                };
                if !a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()) {
                    return Err(invalid("selection", "当前轮为最佳轮，两组参数必须一致"));
                }
            }
        }
        if settings.momentum == 0. {
            if !velocity.is_empty() {
                return Err(invalid("optimizer", "无动量 SGD 不应含动量张量"));
            }
        } else {
            let parameters = trainer.model.parameters();
            if !parameters.keys().eq(velocity.keys()) {
                return Err(invalid("optimizer", "优化器动量与参数名不匹配"));
            }
            for (name, value) in &velocity {
                if value.dims() != parameters[name].dims() {
                    return Err(invalid("optimizer", "优化器动量形状与参数不匹配"));
                }
                check_finite(value).map_err(backend)?;
            }
        }
        trainer.completed = completed;
        trainer.rng.set_word_pos(position.into());
        let mse = state["selection"]["best_mse"]
            .as_f64()
            .map(|value| value as f32)
            .filter(|value| value.is_finite() && *value >= 0.)
            .ok_or_else(|| invalid("selection", "缺少有效的最佳分数"))?;
        let best = Best {
            epoch: best_epoch,
            model: if best_epoch == completed {
                drop(best);
                trainer.model.clone()
            } else {
                best
            },
            mse,
        };
        // 先核对冻结配置、数据摘要、调度器、精度、游标和选优规则，再按已核对的批量验证。
        if trainer.state(&best) != state {
            return Err(invalid(
                "training_state",
                "训练配置、数据快照或恢复状态不一致",
            ));
        }
        let scoring =
            workspace::restored_score(network, &trainer.data, settings, best_epoch < completed)?;
        let _validation = run.reserve(scoring.saturating_sub(restoring))?;
        if trainer.score(&best.model, run)? != mse {
            return Err(invalid("selection", "最佳模型与记录的验证误差不符"));
        }
        if best_epoch < completed && trainer.score(&trainer.model, run)? < mse {
            return Err(invalid("selection", "当前模型优于记录的最佳模型"));
        }
        run.check()?;
        trainer.best = Some(best);
        trainer.optimizer.velocity = velocity;
        Ok(trainer)
    }
}
