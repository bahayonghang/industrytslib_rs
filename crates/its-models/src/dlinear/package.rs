use std::fs;
use std::path::Path;

use its_core::{Error, Object};
use serde_json::{Value, json};

use super::{Config, DLinear, ID, Named};
use crate::{
    Expected, FileSpec, MANIFEST, Manifest, PackageKind, check_package, checked_manifest, invalid,
    parse_error,
    payload::{encode, payload, write},
};

mod state;

#[cfg(test)]
mod tests;

fn io(error: std::io::Error) -> Error {
    invalid("directory", error.to_string())
}

fn structure(directory: &Path, file: &FileSpec) -> Result<Config, Error> {
    let bytes = payload(directory, file, None)?;
    let mut input = serde_json::Deserializer::from_slice(&bytes);
    let Object(config) = serde_path_to_error::deserialize(&mut input).map_err(|e| {
        let mut error = parse_error(e);
        if error.field == MANIFEST {
            error.field = "structure".into();
        }
        error.origin = file.path.clone();
        error
    })?;
    input.end().map_err(|_| {
        Error::new(
            "invalid_package",
            "structure",
            &file.path,
            "模型结构末尾存在多余内容",
        )
    })?;
    Ok(config)
}

fn load_model(
    directory: &Path,
    file: &FileSpec,
    field: &str,
    config: Config,
) -> Result<DLinear, Error> {
    let bytes = payload(directory, file, None)?;
    DLinear::decode(config, &bytes).map_err(|_| {
        Error::new(
            "invalid_package",
            field,
            &file.path,
            "权重格式、参数名称、维度或数值无效",
        )
    })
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
        let structure = write(dir, "structure.json", &encode("structure", self.config())?)?;
        let bytes = self
            .encode()
            .map_err(|_| invalid("weights", "无法编码模型权重"))?;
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
                .map_err(|_| invalid("best", "无法编码最佳模型权重"))?;
            let file = write(dir, "best.safetensors", &best)?;
            manifest["partitions"]
                .as_array_mut()
                .unwrap()
                .push(json!({"name":"best", "file":file}));
            let velocity = safetensors::serialize(training.velocity, None)
                .map_err(|_| invalid("optimizer", "无法编码优化器动量"))?;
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
                files[name] = write(dir, &format!("{name}.json"), &encode(name, value)?)?;
            }
            manifest["training_state"] = files;
        }
        write(dir, MANIFEST, &encode(MANIFEST, &manifest)?)?;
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
        let best = load_model(
            directory,
            &manifest.partitions[1].0.file.0,
            "best",
            config.clone(),
        )?;
        let files = manifest
            .training_state
            .ok_or_else(|| invalid("training_state", "缺少训练状态"))?;
        let velocity = candle_core::safetensors::load_buffer(
            &payload(directory, &files.optimizer.0, None)?,
            &candle_core::Device::Cpu,
        )
        .map_err(|_| {
            Error::new(
                "invalid_package",
                "optimizer",
                &files.optimizer.0.path,
                "优化器动量格式无效",
            )
        })?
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
            state[name] = state::decode(&payload(directory, &file, None)?).map_err(|_| {
                Error::new(
                    "invalid_package",
                    name,
                    &file.path,
                    "训练状态不是有效的 JSON 或存在重复字段",
                )
            })?;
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
        let (manifest, _) = checked_manifest(directory, wanted, None)?;
        #[cfg(test)]
        tests::replace_after_check(directory);
        if manifest.package_id != identity(directory)? {
            return Err(invalid("package_id", "包目录与发布标识不符"));
        }
        let structure = structure(directory, &manifest.structure.0)?;
        if structure != *config {
            return Err(Error::new(
                "invalid_package",
                "structure",
                manifest.structure.0.path,
                "模型结构与配置不一致",
            ));
        }
        let model = load_model(
            directory,
            &manifest.partitions[0].0.file.0,
            "weights",
            structure,
        )?;
        Ok((model, manifest))
    }
}
