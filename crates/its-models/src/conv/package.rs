//! 卷积与分类模型的版本化推理包导出与严格重载（支持 f32 参数与 i64 标量 `num_batches_tracked`）。

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use candle_core::{Device, Tensor};
use its_core::{Error, Object, RunContext};
use its_nn::recurrent::NamedTensors;
use safetensors::{Dtype, SafeTensors, View};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{ConvConfig, ConvError, ConvErrorKind, ConvModel, ConvModelKind};
use crate::{
    Expected, FileSpec, MANIFEST, PackageKind, checked_manifest, invalid, metadata, open_file,
    parse_error,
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

pub fn encode_conv_safetensors(
    params: &NamedTensors,
    f32_buffers: &NamedTensors,
    i64_buffers: &BTreeMap<String, i64>,
) -> Result<Vec<u8>, ConvError> {
    let mut entries = BTreeMap::<String, RawTensor>::new();
    for (name, tensor) in params.iter().chain(f32_buffers.iter()) {
        let flat = tensor
            .contiguous()
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| {
                ConvError::new(ConvErrorKind::Tensor, name, "safetensors", e.to_string())
            })?;
        let mut bytes = Vec::with_capacity(flat.len() * 4);
        for v in flat {
            if !v.is_finite() {
                return Err(ConvError::new(
                    ConvErrorKind::Tensor,
                    name,
                    "safetensors",
                    "权重或缓冲区包含非有限值",
                ));
            }
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        entries.insert(
            name.clone(),
            RawTensor {
                dtype: Dtype::F32,
                shape: tensor.dims().to_vec(),
                data: bytes,
            },
        );
    }
    for (name, &val) in i64_buffers {
        entries.insert(
            name.clone(),
            RawTensor {
                dtype: Dtype::I64,
                shape: Vec::new(),
                data: val.to_le_bytes().to_vec(),
            },
        );
    }
    safetensors::tensor::serialize(entries.iter().map(|(k, v)| (k.as_str(), v)), None).map_err(
        |e| {
            ConvError::new(
                ConvErrorKind::IncompatibleCheckpoint,
                "weights",
                "safetensors",
                e.to_string(),
            )
        },
    )
}

pub fn decode_conv_safetensors(
    bytes: &[u8],
) -> Result<(NamedTensors, BTreeMap<String, i64>), ConvError> {
    let tensors = SafeTensors::deserialize(bytes).map_err(|e| {
        ConvError::new(
            ConvErrorKind::IncompatibleCheckpoint,
            "weights",
            "safetensors",
            e.to_string(),
        )
    })?;
    let mut f32_map = NamedTensors::new();
    let mut i64_map = BTreeMap::new();
    for name in tensors.names() {
        let view = tensors.tensor(name).map_err(|e| {
            ConvError::new(
                ConvErrorKind::IncompatibleCheckpoint,
                name,
                "safetensors",
                e.to_string(),
            )
        })?;
        match view.dtype() {
            Dtype::F32 => {
                let raw = view.data();
                if raw.len() % 4 != 0 {
                    return Err(ConvError::new(
                        ConvErrorKind::IncompatibleCheckpoint,
                        name,
                        "safetensors",
                        "F32 字节长度不是 4 的倍数",
                    ));
                }
                let mut vals = Vec::with_capacity(raw.len() / 4);
                for chunk in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if !v.is_finite() {
                        return Err(ConvError::new(
                            ConvErrorKind::IncompatibleCheckpoint,
                            name,
                            "safetensors",
                            "F32 张量包含非有限值",
                        ));
                    }
                    vals.push(v);
                }
                let t = Tensor::from_vec(vals, view.shape(), &Device::Cpu).map_err(|e| {
                    ConvError::new(ConvErrorKind::Tensor, name, "safetensors", e.to_string())
                })?;
                f32_map.insert(name.to_owned(), t);
            }
            Dtype::I64 => {
                let raw = view.data();
                if !view.shape().is_empty() || raw.len() != 8 {
                    return Err(ConvError::new(
                        ConvErrorKind::IncompatibleCheckpoint,
                        name,
                        "safetensors",
                        format!(
                            "I64 缓冲须为标量：shape={:?}, len={}",
                            view.shape(),
                            raw.len()
                        ),
                    ));
                }
                let mut buf = [0u8; 8];
                buf.copy_from_slice(raw);
                i64_map.insert(name.to_owned(), i64::from_le_bytes(buf));
            }
            other => {
                return Err(ConvError::new(
                    ConvErrorKind::IncompatibleCheckpoint,
                    name,
                    "safetensors",
                    format!("不支持的 safetensors dtype：{other:?}"),
                ));
            }
        }
    }
    Ok((f32_map, i64_map))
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

fn read_config(dir: &Path, spec: &FileSpec, ctx: &RunContext) -> Result<ConvConfig, Error> {
    let bytes = read_bytes(dir, spec, ctx)?;
    let mut input = serde_json::Deserializer::from_slice(&bytes);
    let Object(config): Object<ConvConfig> =
        serde_path_to_error::deserialize(&mut input).map_err(|e| {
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

fn columns_for(config: &ConvConfig) -> Vec<String> {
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

impl ConvModel {
    pub fn encode_safetensors(&self) -> Result<Vec<u8>, ConvError> {
        encode_conv_safetensors(
            &self.named_parameters(),
            &self.f32_buffers(),
            &self.i64_buffers(),
        )
    }

    pub fn save_inference(
        &self,
        directory: &Path,
        ctx: Option<&RunContext>,
    ) -> Result<(), ConvError> {
        if let Some(ctx) = ctx {
            ctx.check().map_err(ConvError::from)?;
        }
        if directory
            .try_exists()
            .map_err(|e| ConvError::from(io_err(e)))?
        {
            return Err(invalid("directory", "不能覆盖已存在的包").into());
        }
        let parent = directory
            .parent()
            .ok_or_else(|| ConvError::from(invalid("directory", "缺少父目录")))?;
        let pkg_id = package_id(directory).map_err(ConvError::from)?;
        let config = self.config();
        let cols = columns_for(&config);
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
        let temporary = tempfile::tempdir_in(parent).map_err(|e| ConvError::from(io_err(e)))?;
        let dir = temporary.path();
        let struct_bytes = serde_json::to_vec(&config)
            .map_err(|e| ConvError::from(invalid("structure", e.to_string())))?;
        let structure =
            write_file(dir, "structure.json", &struct_bytes).map_err(ConvError::from)?;
        let weights_bytes = self.encode_safetensors()?;
        let weights =
            write_file(dir, "weights.safetensors", &weights_bytes).map_err(ConvError::from)?;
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
        let manifest_bytes = serde_json::to_vec(&manifest)
            .map_err(|e| ConvError::from(invalid(MANIFEST, e.to_string())))?;
        write_file(dir, MANIFEST, &manifest_bytes).map_err(ConvError::from)?;
        checked_manifest(dir, &expected, ctx, None).map_err(ConvError::from)?;
        fs::rename(dir, directory).map_err(|e| {
            ConvError::new(
                ConvErrorKind::Io,
                "directory",
                self.kind().id(),
                e.to_string(),
            )
        })?;
        Ok(())
    }

    pub fn load_inference(
        directory: &Path,
        kind: ConvModelKind,
        config: &ConvConfig,
        ctx: &RunContext,
    ) -> Result<Self, ConvError> {
        ctx.check().map_err(ConvError::from)?;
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
        let (manifest, _permit) =
            checked_manifest(directory, &expected, Some(ctx), None).map_err(ConvError::from)?;
        if manifest.package_id != package_id(directory).map_err(ConvError::from)? {
            return Err(invalid("package_id", "包目录与发布标识不符").into());
        }
        let pkg_cfg =
            read_config(directory, &manifest.structure.0, ctx).map_err(ConvError::from)?;
        if &pkg_cfg != config {
            return Err(ConvError::new(
                ConvErrorKind::IncompatibleCheckpoint,
                "structure",
                kind.id(),
                "推理包结构与期望配置不一致",
            ));
        }
        let weight_bytes = read_bytes(directory, &manifest.partitions[0].0.file.0, ctx)
            .map_err(ConvError::from)?;
        let (f32_map, i64_map) = decode_conv_safetensors(&weight_bytes)?;
        Self::from_config_and_state(kind, pkg_cfg, f32_map, i64_map)
    }
}
