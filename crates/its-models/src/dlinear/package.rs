use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use its_core::{Error, Object};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{Config, DLinear, ID, Named};
use crate::{Expected, MANIFEST, Manifest, PackageKind, check_package, invalid};

fn io(error: std::io::Error) -> Error {
    invalid("directory", error.to_string())
}

fn encode(value: &impl serde::Serialize) -> Result<Vec<u8>, Error> {
    serde_json::to_vec(value).map_err(|e| invalid("structure", e.to_string()))
}

fn write(dir: &Path, name: &str, bytes: &[u8]) -> Result<Value, Error> {
    let mut file = File::create_new(dir.join(name)).map_err(io)?;
    file.write_all(bytes).map_err(io)?;
    file.sync_all().map_err(io)?;
    use std::fmt::Write as _;
    let mut digest = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(digest, "{byte:02x}").expect("写入字符串不会失败");
    }
    Ok(json!({"path":name, "length":bytes.len(), "sha256":digest}))
}

fn identity(directory: &Path) -> Result<&str, Error> {
    directory
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| invalid("package_id", "需要有效的包目录名"))
}

pub struct TrainingPackage {
    pub model: DLinear,
    pub best: DLinear,
    pub velocity: Named,
    pub state: Value,
}

struct Training<'a> {
    best: &'a DLinear,
    velocity: &'a Named,
    state: &'a Value,
}

fn expected<'a>(config: &'a Config, kind: PackageKind, partitions: &'a [String]) -> Expected<'a> {
    Expected {
        id: ID,
        task: "forecasting",
        implementation_version: "1",
        kind,
        columns: &config.channels,
        transforms: &[],
        partitions,
    }
}

impl DLinear {
    /// 写入同级临时目录，全部文件落盘且清单检查通过后再整体发布。
    pub fn save_inference(&self, directory: &Path) -> Result<(), Error> {
        self.save_bundle(directory, None)
    }

    /// 训练器提供已冻结的最佳模型、具名动量和逐项结构化状态。
    pub fn save_training(
        &self,
        directory: &Path,
        best: &DLinear,
        velocity: &Named,
        state: &Value,
    ) -> Result<(), Error> {
        if self.config() != best.config() {
            return Err(invalid("best", "最佳模型结构与当前模型不一致"));
        }
        self.save_bundle(
            directory,
            Some(Training {
                best,
                velocity,
                state,
            }),
        )
    }

    fn save_bundle(&self, directory: &Path, training: Option<Training<'_>>) -> Result<(), Error> {
        if directory.try_exists().map_err(io)? {
            return Err(invalid("directory", "不能覆盖已存在的包"));
        }
        let parent = directory
            .parent()
            .ok_or_else(|| invalid("directory", "缺少父目录"))?;
        let temporary = tempfile::tempdir_in(parent).map_err(io)?;
        let dir = temporary.path();
        let structure = write(dir, "structure.json", &encode(self.config())?)?;
        let bytes = self
            .encode()
            .map_err(|e| invalid("weights", e.to_string()))?;
        let weights = write(dir, "weights.safetensors", &bytes)?;
        let mut manifest = json!({
            "schema_version":1, "package_id":identity(directory)?, "kind":"inference",
            "id":ID, "task":"forecasting", "implementation_version":"1", "structure_version":1,
            "columns":self.config().channels, "structure":structure, "transforms":[],
            "partitions":[{"name":"weights", "file":weights}],
        });
        let mut partitions = vec!["weights".into()];
        let mut kind = PackageKind::Inference;
        if let Some(training) = training {
            kind = PackageKind::Training;
            partitions.push("best".into());
            manifest["kind"] = json!("training");
            let best = training
                .best
                .encode()
                .map_err(|e| invalid("best", e.to_string()))?;
            let file = write(dir, "best.safetensors", &best)?;
            manifest["partitions"]
                .as_array_mut()
                .unwrap()
                .push(json!({"name":"best", "file":file}));
            let velocity = safetensors::serialize(training.velocity, None)
                .map_err(|e| invalid("optimizer", e.to_string()))?;
            let mut files = json!({"optimizer":write(dir, "optimizer.safetensors", &velocity)?});
            for name in [
                "scheduler",
                "scaler",
                "rng",
                "sampler",
                "progress",
                "selection",
                "snapshot",
                "config",
            ] {
                let value = training
                    .state
                    .get(name)
                    .ok_or_else(|| invalid(name, "缺少训练状态"))?;
                files[name] = write(dir, &format!("{name}.json"), &encode(value)?)?;
            }
            manifest["training_state"] = files;
        }
        write(dir, MANIFEST, &encode(&manifest)?)?;
        check_package(dir, &expected(self.config(), kind, &partitions))?;
        fs::rename(dir, directory).map_err(io)
    }

    pub fn load_inference(directory: &Path, config: &Config) -> Result<Self, Error> {
        let (model, _) = Self::load_bundle(
            directory,
            &expected(config, PackageKind::Inference, &["weights".into()]),
            config,
        )?;
        Ok(model)
    }

    pub fn load_training(directory: &Path, config: &Config) -> Result<TrainingPackage, Error> {
        let (model, manifest) = Self::load_bundle(
            directory,
            &expected(
                config,
                PackageKind::Training,
                &["weights".into(), "best".into()],
            ),
            config,
        )?;
        let best = fs::read(directory.join(&manifest.partitions[1].0.file.0.path)).map_err(io)?;
        let best =
            Self::decode(config.clone(), &best).map_err(|e| invalid("best", e.to_string()))?;
        let files = manifest
            .training_state
            .ok_or_else(|| invalid("training_state", "缺少训练状态"))?;
        let bytes = fs::read(directory.join(files.optimizer.0.path)).map_err(io)?;
        let velocity = candle_core::safetensors::load_buffer(&bytes, &candle_core::Device::Cpu)
            .map_err(|e| invalid("optimizer", e.to_string()))?
            .into_iter()
            .collect();
        let mut state = json!({});
        for (name, Object(file)) in [
            ("scheduler", files.scheduler),
            ("scaler", files.scaler),
            ("rng", files.rng),
            ("sampler", files.sampler),
            ("progress", files.progress),
            ("selection", files.selection),
            ("snapshot", files.snapshot),
            ("config", files.config),
        ] {
            state[name] = serde_json::from_slice(&fs::read(directory.join(file.path)).map_err(io)?)
                .map_err(|_| invalid(name, "训练状态不是有效的 JSON"))?;
        }
        Ok(TrainingPackage {
            model,
            best,
            velocity,
            state,
        })
    }

    fn load_bundle(
        directory: &Path,
        wanted: &Expected<'_>,
        config: &Config,
    ) -> Result<(Self, Manifest), Error> {
        check_package(directory, wanted)?;
        let Object(manifest): Object<Manifest> =
            serde_json::from_slice(&fs::read(directory.join(MANIFEST)).map_err(io)?)
                .map_err(|e| invalid(MANIFEST, e.to_string()))?;
        if manifest.package_id != identity(directory)? {
            return Err(invalid("package_id", "包目录与发布标识不符"));
        }
        let structure: Config = serde_json::from_slice(
            &fs::read(directory.join(&manifest.structure.0.path)).map_err(io)?,
        )
        .map_err(|e| invalid("structure", e.to_string()))?;
        if structure != *config {
            return Err(invalid("structure", "模型结构与配置不一致"));
        }
        let weights =
            fs::read(directory.join(&manifest.partitions[0].0.file.0.path)).map_err(io)?;
        let model =
            Self::decode(structure, &weights).map_err(|e| invalid("weights", e.to_string()))?;
        Ok((model, manifest))
    }
}
