//! 循环与线性基线模型的推理包导出与严格重载（复用 `manifest.json` 校验）。

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use its_core::{Error, Object, RunContext};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{ErrorKind, ModelConfig, ModelKind, RecurrentError, RecurrentModel};
use crate::{
    Expected, FileSpec, MANIFEST, PackageKind, checked_manifest, invalid, metadata, open_file,
    parse_error,
};

fn io_err(err: std::io::Error) -> Error {
    invalid("directory", err.to_string())
}

fn write_file(dir: &Path, name: &str, bytes: &[u8]) -> Result<Value, Error> {
    let io = |e: std::io::Error| invalid(name, e.to_string());
    let path = dir.join(name);
    let mut file = File::create_new(&path).map_err(io)?;
    if let Err(reason) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        return Err(match fs::remove_file(path) {
            Ok(()) => io(reason),
            Err(cleanup) => invalid(name, format!("{reason}；清理未写完的文件失败：{cleanup}")),
        });
    }
    let mut digest = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(digest, "{byte:02x}").expect("写入字符串不会失败");
    }
    Ok(json!({ "path": name, "length": bytes.len(), "sha256": digest }))
}

fn read_bytes(dir: &Path, spec: &FileSpec, ctx: &RunContext) -> Result<Vec<u8>, Error> {
    let error =
        |field: &str, reason: &str| Error::new("invalid_package", field, &spec.path, reason);
    let mut path = dir.to_owned();
    let mut parts = spec.path.split('/').peekable();
    while let Some(part) = parts.next() {
        path.push(part);
        if parts.peek().is_some() && !metadata(&path, &spec.path)?.is_dir() {
            return Err(error("path", "路径中存在链接或非目录项"));
        }
    }
    let file = open_file(&path, &spec.path)?;
    let len =
        usize::try_from(spec.length).map_err(|_| error("length", "文件长度超出可读取范围"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| error("length", "无法分配文件缓冲区"))?;
    spec.verify(file, None, Some(ctx), Some(&mut bytes))?;
    ctx.check()?;
    Ok(bytes)
}

fn read_config(dir: &Path, spec: &FileSpec, ctx: &RunContext) -> Result<ModelConfig, Error> {
    let bytes = read_bytes(dir, spec, ctx)?;
    let mut input = serde_json::Deserializer::from_slice(&bytes);
    let Object(config): Object<ModelConfig> = serde_path_to_error::deserialize(&mut input)
        .map_err(|e| {
            let mut err = parse_error(e);
            if err.field == MANIFEST {
                err.field = "structure".into();
            }
            err.origin = spec.path.clone();
            err
        })?;
    input.end().map_err(|_| {
        Error::new(
            "invalid_package",
            "structure",
            &spec.path,
            "文件末尾存在多余内容",
        )
    })?;
    Ok(config)
}

fn columns_for(config: &ModelConfig) -> Vec<String> {
    (0..config.channel_count())
        .map(|i| format!("ch_{i}"))
        .collect()
}

fn package_id(directory: &Path) -> Result<&str, Error> {
    directory
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| invalid("package_id", "需要有效的包目录名"))
}

impl RecurrentModel {
    /// 写入版本化推理包（`manifest.json` + `structure.json` + `weights.safetensors`）。
    pub fn save_inference(
        &self,
        directory: &Path,
        ctx: Option<&RunContext>,
    ) -> Result<(), RecurrentError> {
        if let Some(ctx) = ctx {
            ctx.check()?;
        }
        if directory.try_exists().map_err(io_err)? {
            return Err(invalid("directory", "不能覆盖已存在的包").into());
        }
        let parent = directory
            .parent()
            .ok_or_else(|| invalid("directory", "缺少父目录"))?;
        let pkg_id = package_id(directory)?;
        let cols = columns_for(self.config());
        let partitions = vec!["weights".to_owned()];
        let expected = Expected {
            id: self.kind().id(),
            task: self.kind().category(),
            implementation_version: "1",
            kind: PackageKind::Inference,
            columns: &cols,
            transforms: &[],
            partitions: &partitions,
        };
        let temporary = tempfile::tempdir_in(parent).map_err(io_err)?;
        let dir = temporary.path();
        let struct_bytes =
            serde_json::to_vec(self.config()).map_err(|e| invalid("structure", e.to_string()))?;
        let structure = write_file(dir, "structure.json", &struct_bytes)?;
        let weights_bytes = self.encode_safetensors()?;
        let weights = write_file(dir, "weights.safetensors", &weights_bytes)?;
        let manifest = json!({
            "schema_version": 1,
            "package_id": pkg_id,
            "kind": "inference",
            "id": self.kind().id(),
            "task": self.kind().category(),
            "implementation_version": "1",
            "structure_version": 1,
            "columns": cols,
            "structure": structure,
            "transforms": [],
            "partitions": [{ "name": "weights", "file": weights }],
        });
        let manifest_bytes =
            serde_json::to_vec(&manifest).map_err(|e| invalid(MANIFEST, e.to_string()))?;
        write_file(dir, MANIFEST, &manifest_bytes)?;
        checked_manifest(dir, &expected, ctx, None)?;
        fs::rename(dir, directory).map_err(|e| {
            RecurrentError::new(ErrorKind::Io, "directory", self.kind().id(), e.to_string())
        })?;
        Ok(())
    }

    /// 校验包身份、结构与 SHA-256 后严格重载权重（缺键/多键/错形均拒）。
    pub fn load_inference(
        directory: &Path,
        kind: ModelKind,
        config: &ModelConfig,
        ctx: &RunContext,
    ) -> Result<Self, RecurrentError> {
        ctx.check()?;
        config.validate(kind)?;
        let cols = columns_for(config);
        let partitions = vec!["weights".to_owned()];
        let expected = Expected {
            id: kind.id(),
            task: kind.category(),
            implementation_version: "1",
            kind: PackageKind::Inference,
            columns: &cols,
            transforms: &[],
            partitions: &partitions,
        };
        let (manifest, _permit) = checked_manifest(directory, &expected, Some(ctx), None)?;
        if manifest.package_id != package_id(directory)? {
            return Err(invalid("package_id", "包目录与发布标识不符").into());
        }
        let pkg_cfg = read_config(directory, &manifest.structure.0, ctx)?;
        if &pkg_cfg != config {
            return Err(RecurrentError::new(
                ErrorKind::IncompatibleCheckpoint,
                "structure",
                kind.id(),
                "推理包结构与期望配置不一致",
            ));
        }
        let weights_bytes = read_bytes(directory, &manifest.partitions[0].0.file.0, ctx)?;
        Self::decode_safetensors_strict(kind, pkg_cfg, &weights_bytes)
    }
}
