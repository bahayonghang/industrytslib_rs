//! 候选响应模型（#20）的 safetensors 编解码与版本化推理包往返。

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use candle_core::{Device, Tensor};
use its_core::{Error, RunContext};
use safetensors::{Dtype, SafeTensors, View};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{Buffers, FutureCvConfig, FutureCvError, FutureCvErrorKind, FutureCvModel, Named};
use crate::{
    Expected, FileSpec, MANIFEST, PackageKind, PackagePin, checked_manifest, invalid, metadata,
    open_file, parse_error,
};

struct RawTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl View for &RawTensor {
    fn dtype(&self) -> Dtype {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.data)
    }

    fn data_len(&self) -> usize {
        self.data.len()
    }
}

fn push_f32(
    entries: &mut BTreeMap<String, RawTensor>,
    name: &str,
    tensor: &Tensor,
) -> Result<(), FutureCvError> {
    let flat = tensor
        .detach()
        .contiguous()
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| {
            FutureCvError::new(
                FutureCvErrorKind::Tensor,
                name,
                "safetensors",
                e.to_string(),
            )
        })?;
    let mut bytes = Vec::with_capacity(flat.len() * 4);
    for v in flat {
        if !v.is_finite() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::Tensor,
                name,
                "safetensors",
                "权重或缓冲区包含非有限值",
            ));
        }
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    entries.insert(
        name.to_owned(),
        RawTensor {
            dtype: Dtype::F32,
            shape: tensor.dims().to_vec(),
            data: bytes,
        },
    );
    Ok(())
}

pub fn encode(model: &FutureCvModel) -> Result<Vec<u8>, FutureCvError> {
    let mut entries = BTreeMap::new();
    for (name, tensor) in model.parameters() {
        push_f32(&mut entries, name, tensor)?;
    }
    let buffers = model.buffers();
    for (name, tensor) in &buffers.floats {
        push_f32(&mut entries, name, tensor)?;
    }
    for (name, &val) in &buffers.ints {
        entries.insert(
            name.clone(),
            RawTensor {
                dtype: Dtype::I64,
                shape: Vec::new(),
                data: val.to_le_bytes().to_vec(),
            },
        );
    }
    for (name, tensor) in &model.positions() {
        push_f32(&mut entries, name, tensor)?;
    }
    safetensors::tensor::serialize(entries.iter().map(|(k, v)| (k.as_str(), v)), None).map_err(
        |e| {
            FutureCvError::new(
                FutureCvErrorKind::IncompatibleCheckpoint,
                "weights",
                "safetensors",
                e.to_string(),
            )
        },
    )
}

pub fn decode(
    id: &str,
    config: FutureCvConfig,
    bytes: &[u8],
) -> Result<FutureCvModel, FutureCvError> {
    let origin = FutureCvModel::canonical_id_for(id)?;
    let parsed = SafeTensors::deserialize(bytes).map_err(|e| {
        FutureCvError::new(
            FutureCvErrorKind::IncompatibleCheckpoint,
            "weights",
            origin,
            e.to_string(),
        )
    })?;
    let mut weights = Named::new();
    let mut buffers = Buffers::default();
    let mut position_keys = Vec::new();
    for name in parsed.names() {
        let view = parsed.tensor(name).map_err(|e| {
            FutureCvError::new(
                FutureCvErrorKind::IncompatibleCheckpoint,
                name,
                origin,
                e.to_string(),
            )
        })?;
        match view.dtype() {
            Dtype::F32 => {
                let raw = view.data();
                if raw.len() % 4 != 0 {
                    return Err(FutureCvError::new(
                        FutureCvErrorKind::IncompatibleCheckpoint,
                        name,
                        origin,
                        "F32 字节长度不是 4 的倍数",
                    ));
                }
                let mut vals = Vec::with_capacity(raw.len() / 4);
                for chunk in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if !v.is_finite() {
                        return Err(FutureCvError::new(
                            FutureCvErrorKind::IncompatibleCheckpoint,
                            name,
                            origin,
                            "F32 张量包含非有限值",
                        ));
                    }
                    vals.push(v);
                }
                let t = Tensor::from_vec(vals, view.shape(), &Device::Cpu).map_err(|e| {
                    FutureCvError::new(FutureCvErrorKind::Tensor, name, origin, e.to_string())
                })?;
                if name.ends_with(".pe") {
                    position_keys.push((name.to_owned(), t));
                } else if name.ends_with(".running_mean") || name.ends_with(".running_var") {
                    buffers.floats.insert(name.to_owned(), t);
                } else {
                    weights.insert(name.to_owned(), t);
                }
            }
            Dtype::I64 => {
                let raw = view.data();
                if !view.shape().is_empty()
                    || raw.len() != 8
                    || !name.ends_with(".num_batches_tracked")
                {
                    return Err(FutureCvError::new(
                        FutureCvErrorKind::IncompatibleCheckpoint,
                        name,
                        origin,
                        "I64 缓冲须为 num_batches_tracked 标量",
                    ));
                }
                let mut buf = [0u8; 8];
                buf.copy_from_slice(raw);
                buffers
                    .ints
                    .insert(name.to_owned(), i64::from_le_bytes(buf));
            }
            other => {
                return Err(FutureCvError::new(
                    FutureCvErrorKind::IncompatibleCheckpoint,
                    name,
                    origin,
                    format!("不支持的 dtype：{other:?}"),
                ));
            }
        }
    }
    let model = FutureCvModel::from_named(origin, config, weights, &buffers, &BTreeMap::new())?;
    let expected_positions = model.positions();
    if position_keys.len() != expected_positions.len() {
        return Err(FutureCvError::new(
            FutureCvErrorKind::IncompatibleCheckpoint,
            "positions",
            origin,
            "检查点位置表数量不符",
        ));
    }
    for (name, tensor) in position_keys {
        let Some(expected) = expected_positions.get(&name) else {
            return Err(FutureCvError::new(
                FutureCvErrorKind::IncompatibleCheckpoint,
                name,
                origin,
                "检查点包含多余位置表",
            ));
        };
        if tensor.dims() != expected.dims() {
            return Err(FutureCvError::new(
                FutureCvErrorKind::IncompatibleCheckpoint,
                name,
                origin,
                "检查点位置表形状不符",
            ));
        }
        let a = tensor
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| {
                FutureCvError::new(FutureCvErrorKind::Tensor, &name, origin, e.to_string())
            })?;
        let b = expected
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| {
                FutureCvError::new(FutureCvErrorKind::Tensor, &name, origin, e.to_string())
            })?;
        if a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-6) {
            return Err(FutureCvError::new(
                FutureCvErrorKind::IncompatibleCheckpoint,
                name,
                origin,
                "检查点位置表数值不匹配",
            ));
        }
    }
    Ok(model)
}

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
            Err(cleanup) => invalid(name, format!("{reason}；清理失败：{cleanup}")),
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
    let len = usize::try_from(spec.length).map_err(|_| error("length", "文件长度超出范围"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| error("length", "无法分配文件缓冲区"))?;
    spec.verify(file, None, Some(ctx), Some(&mut bytes))?;
    ctx.check()?;
    Ok(bytes)
}

fn read_config(dir: &Path, spec: &FileSpec, ctx: &RunContext) -> Result<FutureCvConfig, Error> {
    let bytes = read_bytes(dir, spec, ctx)?;
    let mut input = serde_json::Deserializer::from_slice(&bytes);
    let config: FutureCvConfig = serde_path_to_error::deserialize(&mut input).map_err(|e| {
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

fn columns_for(config: &FutureCvConfig) -> Vec<String> {
    (0..config.n_hist_features)
        .map(|i| format!("hist_{i}"))
        .collect()
}

pub fn save_inference(
    model: &FutureCvModel,
    directory: &Path,
    ctx: &RunContext,
) -> Result<(), FutureCvError> {
    ctx.check()?;
    if directory
        .try_exists()
        .map_err(|e| FutureCvError::from(io_err(e)))?
    {
        return Err(invalid("directory", "不能覆盖已存在的包").into());
    }
    let parent = directory
        .parent()
        .ok_or_else(|| FutureCvError::from(invalid("directory", "缺少父目录")))?;
    let dir_name = directory
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| FutureCvError::from(invalid("package_id", "需要有效的包目录名")))?;
    let config = model.config();
    let cols = columns_for(config);
    let partitions = vec!["weights".to_owned()];
    let expected = Expected {
        id: model.id(),
        task: "forecasting",
        implementation_version: "1",
        kind: PackageKind::Inference,
        columns: &cols,
        transforms: &[],
        partitions: &partitions,
    };
    let temporary = tempfile::tempdir_in(parent).map_err(|e| FutureCvError::from(io_err(e)))?;
    let dir = temporary.path();
    let struct_bytes = serde_json::to_vec(config)
        .map_err(|e| FutureCvError::from(invalid("structure", e.to_string())))?;
    let structure = write_file(dir, "structure.json", &struct_bytes)?;
    let weights_bytes = encode(model)?;
    let weights = write_file(dir, "weights.safetensors", &weights_bytes)?;
    let manifest = json!({
        "schema_version": 1,
        "package_id": dir_name,
        "kind": "inference",
        "id": model.id(),
        "task": "forecasting",
        "implementation_version": "1",
        "structure_version": 1,
        "columns": cols,
        "structure": structure,
        "transforms": [],
        "partitions": [{ "name": "weights", "file": weights }],
    });
    let manifest_bytes = serde_json::to_vec(&manifest)
        .map_err(|e| FutureCvError::from(invalid(MANIFEST, e.to_string())))?;
    write_file(dir, MANIFEST, &manifest_bytes)?;
    checked_manifest(dir, &expected, Some(ctx), None)?;
    fs::rename(dir, directory).map_err(|e| {
        FutureCvError::new(
            FutureCvErrorKind::Io,
            "directory",
            model.id(),
            e.to_string(),
        )
    })?;
    Ok(())
}

pub fn load_inference(
    directory: &Path,
    id: &str,
    config: FutureCvConfig,
    pin: &PackagePin<'_>,
    ctx: &RunContext,
) -> Result<FutureCvModel, FutureCvError> {
    ctx.check()?;
    let origin = FutureCvModel::canonical_id_for(id)?;
    let cols = columns_for(&config);
    let partitions = vec!["weights".to_owned()];
    let expected = Expected {
        id: origin,
        task: "forecasting",
        implementation_version: "1",
        kind: PackageKind::Inference,
        columns: &cols,
        transforms: &[],
        partitions: &partitions,
    };
    let (manifest, _permit) = checked_manifest(
        directory,
        &expected,
        Some(ctx),
        Some(PackagePin {
            version: pin.version,
            manifest: pin.manifest,
        }),
    )?;
    let dir_name = directory
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| FutureCvError::from(invalid("package_id", "需要有效的包目录名")))?;
    if manifest.package_id != dir_name {
        return Err(invalid("package_id", "包目录与发布标识不符").into());
    }
    let pkg_cfg = read_config(directory, &manifest.structure.0, ctx)?;
    if pkg_cfg != config {
        return Err(FutureCvError::new(
            FutureCvErrorKind::IncompatibleCheckpoint,
            "structure",
            origin,
            "推理包结构与期望配置不一致",
        ));
    }
    let weight_bytes = read_bytes(directory, &manifest.partitions[0].0.file.0, ctx)?;
    decode(origin, pkg_cfg, &weight_bytes)
}
