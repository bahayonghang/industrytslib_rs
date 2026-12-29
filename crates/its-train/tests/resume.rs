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
    let mut resumed = Trainer::resume(&checkpoint, &config(), data()?, settings())?;
    assert!(DLinear::load_inference(&checkpoint, &config()).is_err());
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
        assert_eq!(&actual.order[..2], &expected.order[..2]);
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
    assert!(Trainer::resume(&path, &config(), changed, settings()).is_err());
    let mut options = settings();
    options.seed += 1;
    assert!(Trainer::resume(&path, &config(), data()?, options).is_err());
    let mut bundle = DLinear::load_training(&path, &config())?;
    // 重新封包使文件摘要仍然成立，验证语义校验不会只依赖校验和。
    let broken = root.path().join("missing-position");
    bundle.state["rng"]
        .as_object_mut()
        .unwrap()
        .remove("word_pos");
    bundle
        .model
        .save_training(&broken, &bundle.best, &bundle.velocity, &bundle.state)?;
    assert!(Trainer::resume(&broken, &config(), data()?, settings()).is_err());
    let bytes = std::fs::read(path.join("optimizer.safetensors"))?;
    let mut damaged = bytes;
    *damaged.last_mut().unwrap() ^= 1;
    std::fs::write(path.join("optimizer.safetensors"), damaged)?;
    assert!(Trainer::resume(&path, &config(), data()?, settings()).is_err());
    let missing = root.path().join("missing-file");
    trainer.save(&missing)?;
    std::fs::remove_file(missing.join("sampler.json"))?;
    assert!(Trainer::resume(&missing, &config(), data()?, settings()).is_err());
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
    let mut restored = Trainer::resume(&path, &config(), data()?, settings)?;
    assert!(restored.velocity().is_empty());
    assert_eq!(restored.epoch(&run)?, trainer.epoch(&run)?);
    Ok(())
}
