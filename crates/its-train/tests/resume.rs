#![cfg(feature = "dlinear")]

use candle_core::{Device, Tensor};
use its_core::RunContext;
use its_models::dlinear::{Config, DLinear, Named};
use its_models::{Expected, PackageKind, check_package};
use its_train::dlinear::{Batch, Data, Settings, Trainer};

fn config() -> Config {
    Config {
        seq_len: 2,
        pred_len: 1,
        moving_avg: 3,
        individual: false,
        channels: vec!["a".into(), "b".into()],
    }
}

fn model() -> candle_core::Result<DLinear> {
    let mut weights = Named::new();
    for branch in ["Linear_Trend", "Linear_Seasonal"] {
        weights.insert(
            format!("{branch}.weight"),
            Tensor::new(&[[0.5f32, 0.5]], &Device::Cpu)?,
        );
        weights.insert(
            format!("{branch}.bias"),
            Tensor::new(&[0f32], &Device::Cpu)?,
        );
    }
    DLinear::from_named(config(), weights)
}

fn data() -> candle_core::Result<Data> {
    // 训练和验证都是带行间隔的切片，尾批仅有一个样本。
    let series = Tensor::arange(0f32, 42., &Device::Cpu)?
        .reshape((7, 3, 2))?
        .affine(0.05, -1.)?;
    let batch = |start, count| -> candle_core::Result<Batch> {
        let rows = series.narrow(0, start, count)?;
        Ok(Batch {
            input: rows.narrow(1, 0, 2)?,
            target: rows.narrow(1, 2, 1)?,
        })
    };
    Ok(Data {
        train: batch(0, 5)?,
        validation: batch(5, 2)?,
    })
}

fn settings() -> Settings {
    Settings {
        seed: 401,
        batch_size: 2,
        lr: 0.05,
        momentum: 0.8,
    }
}

fn values(named: &Named) -> Vec<(&str, Vec<f32>)> {
    named
        .iter()
        .map(|(k, v)| (k.as_str(), v.flatten_all().unwrap().to_vec1().unwrap()))
        .collect()
}

#[test]
fn epoch_quota_failure_preserves_progress_and_retries_the_same_shuffle()
-> Result<(), Box<dyn std::error::Error>> {
    let run = RunContext::new(1 << 20, None);
    let mut trainer = Trainer::new(model()?, data()?, settings())?;
    let mut control = Trainer::new(model()?, data()?, settings())?;
    assert_eq!(trainer.epoch(&run)?, control.epoch(&run)?);
    let result_bytes = 5 * size_of::<u32>() + 3 * size_of::<f32>();
    for bytes in [0, result_bytes, result_bytes + 1] {
        let limited = RunContext::new(bytes, None);
        assert_eq!(
            trainer.epoch(&limited).unwrap_err().code,
            "resource_exhausted"
        );
        assert_eq!(limited.used_bytes(), 0);
        assert_eq!(limited.peak_bytes(), 0, "启动洗牌前就要预留整个工作区");
        assert_eq!(trainer.steps(), control.steps());
        assert_eq!(values(trainer.velocity()), values(control.velocity()));
        assert_eq!(trainer.model().encode()?, control.model().encode()?);
        assert_eq!(
            trainer.best().unwrap().encode()?,
            control.best().unwrap().encode()?
        );
    }
    let actual = trainer.epoch(&run)?;
    assert_eq!(run.used_bytes(), result_bytes);
    assert_eq!(actual, control.epoch(&run)?);
    assert_eq!(trainer.model().encode()?, control.model().encode()?);
    assert_eq!(values(trainer.velocity()), values(control.velocity()));
    drop(actual);
    assert_eq!(run.used_bytes(), 0);
    Ok(())
}

#[test]
fn validation_bounds_the_workspace_and_weights_the_tail_batch()
-> Result<(), Box<dyn std::error::Error>> {
    let make_data = |rows: usize| -> candle_core::Result<Data> {
        let zeros = |n| Tensor::from_vec(vec![0f32; n * 4], (n, 2, 2), &Device::Cpu);
        let mut targets = vec![0f32; rows * 2];
        targets[(rows - 1) * 2..].fill(10.);
        Ok(Data {
            train: Batch {
                input: zeros(1)?,
                target: Tensor::new(&[[[0f32, 0.]]], &Device::Cpu)?,
            },
            validation: Batch {
                input: zeros(rows)?,
                target: Tensor::from_vec(targets, (rows, 1, 2), &Device::Cpu)?,
            },
        })
    };
    let settings = Settings {
        batch_size: 8,
        ..settings()
    };
    let run = RunContext::new(1 << 20, None);
    let mut small = Trainer::new(model()?, make_data(9)?, settings)?;
    assert!((small.epoch(&run)?.validation_mse() - 100. / 9.).abs() < 2e-6);
    // 多出的快照每行四个历史值、两个监督值，批内工作区不能跟着分区长度增长。
    let budget = run.peak_bytes() + (257 - 9) * 6 * size_of::<f32>();
    let bounded = RunContext::new(budget, None);
    let mut large = Trainer::new(model()?, make_data(257)?, settings)?;
    assert!((large.epoch(&bounded)?.validation_mse() - 100. / 257.).abs() < 1e-7);
    let root = tempfile::tempdir()?;
    let path = root.path().join("validation-tail");
    large.save(&path)?;
    let mut resumed = Trainer::resume(&run, &path, &config(), make_data(257)?, settings)?;
    assert_eq!(resumed.epoch(&run)?, large.epoch(&run)?);
    Ok(())
}

#[test]
fn resume_matches_next_batch_momentum_and_best_across_epochs()
-> Result<(), Box<dyn std::error::Error>> {
    let run = RunContext::new(1 << 20, None);
    let root = tempfile::tempdir()?;
    let checkpoint = root.path().join("epoch-2");
    let mut continuous = Trainer::new(model()?, data()?, settings())?;
    {
        let mut interrupted = Trainer::new(model()?, data()?, settings())?;
        for _ in 0..2 {
            assert_eq!(continuous.epoch(&run)?, interrupted.epoch(&run)?);
        }
        interrupted.save(&checkpoint)?;
    }
    check_package(
        &checkpoint,
        &Expected {
            id: "time_series:forecasting:DLinear",
            task: "forecasting",
            implementation_version: "1",
            kind: PackageKind::Training,
            columns: &config().channels,
            transforms: &[],
            partitions: &["weights".into(), "best".into()],
        },
    )?;
    let mut resumed = Trainer::resume(&run, &checkpoint, &config(), data()?, settings())?;
    assert!(DLinear::load_inference(&checkpoint, &config(), &run).is_err());
    assert_eq!(resumed.steps(), 6);
    assert!(
        values(resumed.velocity())
            .iter()
            .any(|(_, v)| v.iter().any(|x| *x != 0.))
    );
    for _ in 0..3 {
        assert_eq!(values(continuous.velocity()), values(resumed.velocity()));
        let expected = continuous.epoch(&run)?;
        let actual = resumed.epoch(&run)?;
        assert_eq!(&actual.order()[..2], &expected.order()[..2]);
        assert_eq!(actual.losses(), expected.losses());
        assert_eq!(actual, expected);
        assert_eq!(
            values(continuous.model().parameters()),
            values(resumed.model().parameters())
        );
        assert_eq!(
            values(continuous.best().unwrap().parameters()),
            values(resumed.best().unwrap().parameters())
        );
    }
    Ok(())
}

#[test]
fn resume_reserves_validation_and_honors_stop_before_loading()
-> Result<(), Box<dyn std::error::Error>> {
    let run = RunContext::new(1 << 20, None);
    let root = tempfile::tempdir()?;
    let path = root.path().join("resume");
    let mut trainer = Trainer::new(model()?, data()?, settings())?;
    trainer.epoch(&run)?;
    let cancelled = RunContext::new(1 << 20, None);
    cancelled.cancel();
    let expired = RunContext::new(1 << 20, Some(std::time::Instant::now()));
    for (context, code) in [(cancelled, "cancelled"), (expired, "deadline_exceeded")] {
        let error = Trainer::resume(&context, &path, &config(), data()?, settings())
            .err()
            .unwrap();
        assert_eq!(error.code, code);
        assert_eq!(context.peak_bytes(), 0);
    }
    trainer.save(&path)?;
    for bytes in [0, 1, 42 * size_of::<f32>()] {
        let limited = RunContext::new(bytes, None);
        let error = Trainer::resume(&limited, &path, &config(), data()?, settings())
            .err()
            .unwrap();
        assert_eq!(error.code, "resource_exhausted");
        assert_eq!(limited.used_bytes(), 0);
    }
    let loaded = RunContext::new(1 << 20, None);
    let mut resumed = Trainer::resume(&loaded, &path, &config(), data()?, settings())?;
    assert!(loaded.peak_bytes() > 42 * size_of::<f32>());
    let tight = RunContext::new(loaded.peak_bytes() - 1, None);
    let error = Trainer::resume(&tight, &path, &config(), data()?, settings())
        .err()
        .unwrap();
    assert_eq!(error.code, "resource_exhausted");
    assert_eq!(tight.used_bytes(), 0);
    assert_eq!(resumed.epoch(&run)?, trainer.epoch(&run)?);
    Ok(())
}

#[test]
fn resume_limits_serialized_state_before_decoding() -> Result<(), Box<dyn std::error::Error>> {
    let run = RunContext::new(1 << 20, None);
    let root = tempfile::tempdir()?;
    let path = root.path().join("original");
    let mut trainer = Trainer::new(model()?, data()?, settings())?;
    trainer.epoch(&run)?;
    trainer.save(&path)?;
    let mut bundle = DLinear::load_training(&path, &config(), &run)?;
    // 权重、形状与数据都很小，但状态对象本身已超过本次恢复的全部额度。
    let oversized = root.path().join("oversized");
    bundle.state["config"]["extra"] = "x".repeat(1 << 20).into();
    bundle
        .model
        .save_training(&oversized, &bundle.best, &bundle.velocity, &bundle.state)?;
    let error = Trainer::resume(&run, &oversized, &config(), data()?, settings())
        .err()
        .unwrap();
    assert_eq!(error.code, "resource_exhausted");
    assert_eq!(run.used_bytes(), 0);
    Ok(())
}

#[test]
fn resume_checks_frozen_state_before_validation() -> Result<(), Box<dyn std::error::Error>> {
    let run = RunContext::new(1 << 20, None);
    let mut trainer = Trainer::new(model()?, data()?, settings())?;
    trainer.epoch(&run)?;
    let root = tempfile::tempdir()?;
    let path = root.path().join("frozen");
    trainer.save(&path)?;
    // 错误配置和数据摘要在计算前即可识别；若先做验证，平方会溢出。
    let mut changed = data()?;
    changed.validation.target = Tensor::new(&[[[f32::MAX; 2]]; 2], &Device::Cpu)?;
    let options = Settings {
        batch_size: usize::MAX,
        ..settings()
    };
    let error = Trainer::resume(&run, &path, &config(), changed, options)
        .err()
        .unwrap();
    assert_eq!(error.code, "invalid_training");
    assert_eq!(error.field, "training_state");
    Ok(())
}

#[test]
fn refuses_partial_corrupt_or_incompatible_training_packages()
-> Result<(), Box<dyn std::error::Error>> {
    let run = RunContext::new(1 << 20, None);
    let root = tempfile::tempdir()?;
    let path = root.path().join("valid");
    let mut trainer = Trainer::new(model()?, data()?, settings())?;
    assert!(trainer.save(&path).is_err());
    trainer.epoch(&run)?;
    trainer.save(&path)?;
    let mut changed = data()?;
    changed.train.input = changed.train.input.affine(1., 0.125)?;
    assert!(Trainer::resume(&run, &path, &config(), changed, settings()).is_err());
    let mut options = settings();
    options.seed += 1;
    assert!(Trainer::resume(&run, &path, &config(), data()?, options).is_err());
    let mut bundle = DLinear::load_training(&path, &config(), &run)?;
    // 重新封包使文件摘要仍然成立，验证语义校验不会只依赖校验和。
    let broken = root.path().join("missing-position");
    bundle.state["rng"]
        .as_object_mut()
        .unwrap()
        .remove("word_pos");
    bundle
        .model
        .save_training(&broken, &bundle.best, &bundle.velocity, &bundle.state)?;
    assert!(Trainer::resume(&run, &broken, &config(), data()?, settings()).is_err());
    let bytes = std::fs::read(path.join("optimizer.safetensors"))?;
    let mut damaged = bytes;
    *damaged.last_mut().unwrap() ^= 1;
    std::fs::write(path.join("optimizer.safetensors"), damaged)?;
    assert!(Trainer::resume(&run, &path, &config(), data()?, settings()).is_err());
    let missing = root.path().join("missing-file");
    trainer.save(&missing)?;
    std::fs::remove_file(missing.join("sampler.json"))?;
    assert!(Trainer::resume(&run, &missing, &config(), data()?, settings()).is_err());
    Ok(())
}

#[test]
fn current_best_epoch_requires_the_same_weights() -> Result<(), Box<dyn std::error::Error>> {
    let run = RunContext::new(1 << 20, None);
    let root = tempfile::tempdir()?;
    let path = root.path().join("first");
    let initial = model()?;
    let mut trainer = Trainer::new(initial.clone(), data()?, settings())?;
    assert_eq!(trainer.epoch(&run)?.best_epoch(), 1);
    trainer.save(&path)?;
    let bundle = DLinear::load_training(&path, &config(), &run)?;
    assert_ne!(
        values(initial.parameters()),
        values(bundle.best.parameters())
    );
    let mixed = root.path().join("mixed");
    initial.save_training(&mixed, &bundle.best, &bundle.velocity, &bundle.state)?;
    assert!(Trainer::resume(&run, &mixed, &config(), data()?, settings()).is_err());

    let mut resumed = Trainer::resume(&run, &path, &config(), data()?, settings())?;
    assert_eq!(resumed.epoch(&run)?, trainer.epoch(&run)?);
    assert_eq!(values(resumed.velocity()), values(trainer.velocity()));
    Ok(())
}

#[test]
fn latest_score_cannot_beat_a_recorded_earlier_best() -> Result<(), Box<dyn std::error::Error>> {
    let zeros = || -> candle_core::Result<Data> {
        let mut batch = data()?;
        batch.validation.input = batch.validation.input.zeros_like()?;
        batch.validation.target = batch.validation.target.zeros_like()?;
        Ok(batch)
    };
    let run = RunContext::new(1 << 20, None);
    let root = tempfile::tempdir()?;
    let path = root.path().join("second");
    let mut trainer = Trainer::new(model()?, zeros()?, settings())?;
    trainer.epoch(&run)?;
    assert!(trainer.epoch(&run)?.best_mse() > 0.);
    trainer.save(&path)?;
    let mut bundle = DLinear::load_training(&path, &config(), &run)?;
    bundle.state["selection"]["best_epoch"] = 1.into();
    bundle.state["selection"]["stale_epochs"] = 1.into();
    let mixed = root.path().join("better");
    // 初始偏置为零，在全零验证集上误差为零，不能比登记的最佳误差更小。
    model()?.save_training(&mixed, &bundle.best, &bundle.velocity, &bundle.state)?;
    assert!(Trainer::resume(&run, &mixed, &config(), zeros()?, settings()).is_err());
    Ok(())
}

#[test]
fn plain_sgd_restores_without_inventing_momentum() -> Result<(), Box<dyn std::error::Error>> {
    let run = RunContext::new(1 << 20, None);
    let root = tempfile::tempdir()?;
    let path = root.path().join("sgd");
    let settings = Settings {
        momentum: 0.,
        ..settings()
    };
    let mut trainer = Trainer::new(model()?, data()?, settings)?;
    trainer.epoch(&run)?;
    trainer.save(&path)?;
    let mut restored = Trainer::resume(&run, &path, &config(), data()?, settings)?;
    assert!(restored.velocity().is_empty());
    assert_eq!(restored.epoch(&run)?, trainer.epoch(&run)?);
    Ok(())
}
