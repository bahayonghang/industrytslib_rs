#![cfg(feature = "dlinear")]

use candle_core::{DType, Device, Tensor, Var};
use its_core::RunContext;
use its_models::dlinear::{Config, DLinear, Named, NamedView};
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

fn values(named: NamedView<'_>) -> Vec<(&str, Vec<f32>)> {
    named
        .iter()
        .map(|(k, v)| {
            let values = match v.dims() {
                [_] => v.to_vec1().unwrap(),
                [_, _] => v.to_vec2().unwrap().into_iter().flatten().collect(),
                _ => panic!("参数只能是向量或矩阵"),
            };
            (k, values)
        })
        .collect()
}

#[test]
fn prediction_graph_cannot_rewrite_current_or_best_weights()
-> Result<(), Box<dyn std::error::Error>> {
    let run = RunContext::new(1 << 20, None);
    let mut trainer = Trainer::new(&run, model()?, data()?, settings())?;
    trainer.epoch(&run)?;
    let saved = trainer.model().encode()?;
    let x = data()?.validation.input;
    let prediction = trainer.best().unwrap().forward(&x, &run)?;
    let mut copy = prediction.values().to_vec3()?;
    copy[0][0][0] += 1.;
    assert_ne!(prediction.values().to_vec3()?, copy);
    assert_eq!(trainer.model().encode()?, saved);
    assert_eq!(trainer.best().unwrap().encode()?, saved);
    let root = tempfile::tempdir()?;
    let path = root.path().join("best");
    trainer.best().unwrap().save_inference(&path)?;
    let loaded = DLinear::load_inference(&path, &config(), &run)?;
    assert_eq!(
        loaded.forward(&x, &run)?.values().to_vec3()?,
        prediction.values().to_vec3()?
    );
    Ok(())
}

#[test]
fn frozen_batches_survive_overwrites_of_variables_and_views()
-> Result<(), Box<dyn std::error::Error>> {
    let run = RunContext::new(1 << 20, None);
    let root = tempfile::tempdir()?;
    let path = root.path().join("frozen-inputs");
    let target = Var::zeros((2, 1, 2), DType::F32, &Device::Cpu)?;
    let history = Var::zeros((4, 2, 2), DType::F32, &Device::Cpu)?;
    let series = Var::zeros((2, 3, 2), DType::F32, &Device::Cpu)?;
    let views = || -> candle_core::Result<Data> {
        Ok(Data {
            train: Batch {
                input: series.narrow(1, 0, 2)?,
                target: target.as_tensor().clone(),
            },
            validation: Batch {
                input: history.narrow(0, 1, 2)?,
                target: series.narrow(1, 2, 1)?,
            },
        })
    };
    let mut continuous = Trainer::new(&run, model()?, views()?, settings())?;
    assert_eq!(continuous.epoch(&run)?.losses(), [0.]);
    continuous.save(&path)?;
    let mut resumed = Trainer::resume(&run, &path, &config(), views()?, settings())?;
    target.set(&target.ones_like()?)?;
    history.set(&history.ones_like()?)?;
    series.set(&series.ones_like()?.affine(3., 0.)?)?;
    // 新读取的视图已变化，不再匹配快照；已冻结的两份数据仍须保持原始全零值。
    assert!(Trainer::resume(&run, &path, &config(), views()?, settings()).is_err());
    let next = continuous.epoch(&run)?;
    assert_eq!(next.losses(), [0.]);
    assert_eq!(next.validation_mse(), 0.);
    assert_eq!(resumed.epoch(&run)?, next);
    assert_eq!(
        values(continuous.model().parameters()),
        values(model()?.parameters())
    );
    assert_eq!(values(continuous.velocity()), values(resumed.velocity()));
    Ok(())
}

#[test]
fn resume_reserves_independent_copies_even_for_contiguous_data()
-> Result<(), Box<dyn std::error::Error>> {
    let run = RunContext::new(1 << 20, None);
    let root = tempfile::tempdir()?;
    let path = root.path().join("contiguous");
    let mut trainer = Trainer::new(&run, model()?, data()?, settings())?;
    trainer.epoch(&run)?;
    trainer.save(&path)?;
    let mut source = data()?;
    for batch in [&mut source.train, &mut source.validation] {
        batch.input = batch.input.force_contiguous()?;
        batch.target = batch.target.force_contiguous()?;
    }
    // 七行各含四个历史值和两个监督值，连输入及其副本都放不下时不能开始加载。
    let bytes = 7 * 6 * size_of::<f32>();
    let limited = RunContext::new(bytes * 2 - 1, None);
    let error = Trainer::resume(&limited, &path, &config(), source, settings())
        .err()
        .unwrap();
    assert_eq!(error.code, "resource_exhausted");
    assert_eq!(limited.peak_bytes(), 0);
    Ok(())
}

#[test]
fn creating_a_trainer_reserves_the_snapshot_before_copying()
-> Result<(), Box<dyn std::error::Error>> {
    let small = RunContext::new(7 * 6 * size_of::<f32>(), None);
    let result = Trainer::new(&small, model()?, data()?, settings());
    assert_eq!(result.err().unwrap().code, "resource_exhausted");
    assert_eq!(small.peak_bytes(), 0);
    let stopped = RunContext::new(1 << 20, None);
    stopped.cancel();
    let result = Trainer::new(&stopped, model()?, data()?, settings());
    assert_eq!(result.err().unwrap().code, "cancelled");
    Ok(())
}

#[test]
fn epoch_quota_failure_preserves_progress_and_retries_the_same_shuffle()
-> Result<(), Box<dyn std::error::Error>> {
    let run = RunContext::new(1 << 20, None);
    let mut trainer = Trainer::new(&run, model()?, data()?, settings())?;
    let mut control = Trainer::new(&run, model()?, data()?, settings())?;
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
    let mut small = Trainer::new(&run, model()?, make_data(9)?, settings)?;
    assert!((small.epoch(&run)?.validation_mse() - 100. / 9.).abs() < 2e-6);
    // 多出的快照每行四个历史值、两个监督值，批内工作区不能跟着分区长度增长。
    let budget = run.peak_bytes() + (257 - 9) * 6 * size_of::<f32>();
    let bounded = RunContext::new(budget, None);
    let mut large = Trainer::new(&run, model()?, make_data(257)?, settings)?;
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
    let mut continuous = Trainer::new(&run, model()?, data()?, settings())?;
    {
        let mut interrupted = Trainer::new(&run, model()?, data()?, settings())?;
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
fn restoration_credits_only_weights_from_the_active_package()
-> Result<(), Box<dyn std::error::Error>> {
    let run = RunContext::new(1 << 20, None);
    let root = tempfile::tempdir()?;
    let path = root.path().join("scoring");
    let mut trainer = Trainer::new(&run, model()?, data()?, settings())?;
    trainer.epoch(&run)?;
    trainer.save(&path)?;
    let x = Tensor::new(&[[[0f32, 1.], [1., 0.]]], &Device::Cpu)?;
    let y = Tensor::new(&[[[1f32, 2.]]], &Device::Cpu)?;
    // 仅够一行验证输入、监督和工作区，不能再放下一份权重。
    let required = its_models::dlinear::workspace::Shapes::new(&config(), 1)
        .validation()
        .0;
    let mut workspace = its_models::dlinear::workspace::Workspace::reserve(
        &run,
        (required + 6) * size_of::<f32>(),
    )?;
    workspace.restore(&path, &config(), |current, best, _, _, scoring| {
        assert_eq!(scoring.mse(&current, &x, &y)?, scoring.mse(&best, &x, &y)?);
        let other = trainer.model();
        assert!(other.same_parameters(&current));
        assert_eq!(
            scoring.mse(other, &x, &y).unwrap_err().code,
            "resource_exhausted"
        );
        Ok(())
    })?;
    assert_eq!(
        workspace
            .validation()
            .mse(trainer.model(), &x, &y)
            .unwrap_err()
            .code,
        "resource_exhausted"
    );
    drop(workspace);
    assert_eq!(run.used_bytes(), 0);
    Ok(())
}

#[test]
fn resume_reserves_validation_and_honors_stop_before_loading()
-> Result<(), Box<dyn std::error::Error>> {
    let run = RunContext::new(1 << 20, None);
    let root = tempfile::tempdir()?;
    let path = root.path().join("resume");
    let mut trainer = Trainer::new(&run, model()?, data()?, settings())?;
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
    let mut trainer = Trainer::new(&run, model()?, data()?, settings())?;
    trainer.epoch(&run)?;
    trainer.save(&path)?;
    // 权重、形状与数据都很小，但状态对象本身已超过本次恢复的全部额度。
    let oversized = root.path().join("oversized");
    DLinear::load_training(&path, &config(), &run)?.restore(
        |current, best, velocity, mut state| {
            state["config"]["extra"] = "x".repeat(1 << 20).into();
            current.save_training(&oversized, &best, &velocity, &state)
        },
    )?;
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
    let mut trainer = Trainer::new(&run, model()?, data()?, settings())?;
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
    let mut trainer = Trainer::new(&run, model()?, data()?, settings())?;
    assert!(trainer.save(&path).is_err());
    trainer.epoch(&run)?;
    trainer.save(&path)?;
    let mut changed = data()?;
    changed.train.input = changed.train.input.affine(1., 0.125)?;
    assert!(Trainer::resume(&run, &path, &config(), changed, settings()).is_err());
    let mut options = settings();
    options.seed += 1;
    assert!(Trainer::resume(&run, &path, &config(), data()?, options).is_err());
    // 重新封包使文件摘要仍然成立，验证语义校验不会只依赖校验和。
    let broken = root.path().join("missing-position");
    DLinear::load_training(&path, &config(), &run)?.restore(
        |current, best, velocity, mut state| {
            state["rng"].as_object_mut().unwrap().remove("word_pos");
            current.save_training(&broken, &best, &velocity, &state)
        },
    )?;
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
    let mut trainer = Trainer::new(&run, initial.clone(), data()?, settings())?;
    assert_eq!(trainer.epoch(&run)?.best_epoch(), 1);
    trainer.save(&path)?;
    let mixed = root.path().join("mixed");
    DLinear::load_training(&path, &config(), &run)?.restore(|_, best, velocity, state| {
        assert_ne!(values(initial.parameters()), values(best.parameters()));
        initial.save_training(&mixed, &best, &velocity, &state)
    })?;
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
    let mut trainer = Trainer::new(&run, model()?, zeros()?, settings())?;
    trainer.epoch(&run)?;
    assert!(trainer.epoch(&run)?.best_mse() > 0.);
    trainer.save(&path)?;
    let mixed = root.path().join("better");
    // 初始偏置为零，在全零验证集上误差为零，不能比登记的最佳误差更小。
    let initial = model()?;
    DLinear::load_training(&path, &config(), &run)?.restore(|_, best, velocity, mut state| {
        state["selection"]["best_epoch"] = 1.into();
        state["selection"]["stale_epochs"] = 1.into();
        initial.save_training(&mixed, &best, &velocity, &state)
    })?;
    assert!(Trainer::resume(&run, &mixed, &config(), zeros()?, settings()).is_err());
    Ok(())
}

#[test]
fn epoch_refuses_unrepresentable_steps_or_rng_before_shuffling()
-> Result<(), Box<dyn std::error::Error>> {
    let zeros = || -> candle_core::Result<Data> {
        let batch = Batch {
            input: Tensor::zeros((3, 2, 2), DType::F32, &Device::Cpu)?,
            target: Tensor::zeros((3, 1, 2), DType::F32, &Device::Cpu)?,
        };
        Ok(Data {
            train: batch,
            validation: data()?.validation,
        })
    };
    let run = RunContext::new(1 << 20, None);
    for (batch_size, completed, steps) in
        [(1, u64::MAX / 3, u64::MAX), (3, u64::MAX / 2, u64::MAX / 2)]
    {
        let settings = Settings {
            batch_size,
            momentum: 0.,
            ..settings()
        };
        let root = tempfile::tempdir()?;
        let original = root.path().join("original");
        let boundary = root.path().join("boundary");
        let mut trainer = Trainer::new(&run, model()?, zeros()?, settings)?;
        trainer.epoch(&run)?;
        trainer.save(&original)?;
        DLinear::load_training(&original, &config(), &run)?.restore(
            |current, best, velocity, mut state| {
                state["progress"]["epochs"] = completed.into();
                state["progress"]["steps"] = steps.into();
                state["rng"]["word_pos"] = (completed * 2).into();
                state["sampler"]["next_epoch"] = (completed + 1).into();
                state["selection"]["stale_epochs"] = (completed - 1).into();
                current.save_training(&boundary, &best, &velocity, &state)
            },
        )?;
        let mut restored = Trainer::resume(&run, &boundary, &config(), zeros()?, settings)?;
        assert_eq!(restored.steps(), steps);
        let attempt = RunContext::new(1 << 20, None);
        assert_eq!(restored.epoch(&attempt).unwrap_err().field, "progress");
        assert_eq!(attempt.peak_bytes(), 0);
        assert_eq!(restored.steps(), steps);
        let saved = root.path().join("unchanged");
        restored.save(&saved)?;
        assert_eq!(
            Trainer::resume(&run, &saved, &config(), zeros()?, settings)?.steps(),
            steps
        );
    }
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
    let mut trainer = Trainer::new(&run, model()?, data()?, settings)?;
    trainer.epoch(&run)?;
    trainer.save(&path)?;
    let mut restored = Trainer::resume(&run, &path, &config(), data()?, settings)?;
    assert!(restored.velocity().is_empty());
    assert_eq!(restored.epoch(&run)?, trainer.epoch(&run)?);
    Ok(())
}
