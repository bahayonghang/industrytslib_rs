//! 分钟级质量融合模型（#27）`.safetensors` 编解码与版本化推理包保存/加载。

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use candle_core::{Device, Tensor};
use its_core::{Error, Object, RunContext};
use safetensors::{Dtype, SafeTensors, View};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{
    FusionError, FusionErrorKind, FusionModel, NamedTensors, OAMNET_ID, OAMNet, OAMNetConfig,
    WAFINET_CTRL_ID, WAFINET_ID, WAFINET_V2_ID, WaFiNet, WaFiNetConfig, WaFiNetControlOnly,
    WaFiNetControlOnlyConfig, WaFiNetV2, WaFiNetV2Config,
};
use crate::{
    Expected, FileSpec, MANIFEST, PackageKind, checked_manifest, invalid, metadata, open_file,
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

pub fn encode_fusion_safetensors(
    params: &NamedTensors,
    f32_buffers: &NamedTensors,
    i64_buffers: &BTreeMap<String, i64>,
) -> Result<Vec<u8>, FusionError> {
    let mut entries = BTreeMap::<String, RawTensor>::new();
    for (name, tensor) in params.iter().chain(f32_buffers.iter()) {
        let flat = tensor
            .detach()
            .contiguous()
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| {
                FusionError::new(FusionErrorKind::Tensor, name, "safetensors", e.to_string())
            })?;
        let mut bytes = Vec::with_capacity(flat.len() * 4);
        for v in flat {
            if !v.is_finite() {
                return Err(FusionError::new(
                    FusionErrorKind::Tensor,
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
            FusionError::new(
                FusionErrorKind::IncompatibleCheckpoint,
                "weights",
                "safetensors",
                e.to_string(),
            )
        },
    )
}

pub fn decode_fusion_safetensors(
    bytes: &[u8],
) -> Result<(NamedTensors, BTreeMap<String, i64>), FusionError> {
    let tensors = SafeTensors::deserialize(bytes).map_err(|e| {
        FusionError::new(
            FusionErrorKind::IncompatibleCheckpoint,
            "weights",
            "safetensors",
            e.to_string(),
        )
    })?;
    let mut f32_map = NamedTensors::new();
    let mut i64_map = BTreeMap::new();
    for name in tensors.names() {
        let view = tensors.tensor(name).map_err(|e| {
            FusionError::new(
                FusionErrorKind::IncompatibleCheckpoint,
                name,
                "safetensors",
                e.to_string(),
            )
        })?;
        match view.dtype() {
            Dtype::F32 => {
                let raw = view.data();
                if raw.len() % 4 != 0 {
                    return Err(FusionError::new(
                        FusionErrorKind::IncompatibleCheckpoint,
                        name,
                        "safetensors",
                        "F32 字节长度不是 4 的倍数",
                    ));
                }
                let mut vals = Vec::with_capacity(raw.len() / 4);
                for chunk in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if !v.is_finite() {
                        return Err(FusionError::new(
                            FusionErrorKind::IncompatibleCheckpoint,
                            name,
                            "safetensors",
                            "F32 张量包含非有限值",
                        ));
                    }
                    vals.push(v);
                }
                let t = Tensor::from_vec(vals, view.shape(), &Device::Cpu).map_err(|e| {
                    FusionError::new(FusionErrorKind::Tensor, name, "safetensors", e.to_string())
                })?;
                f32_map.insert(name.to_owned(), t);
            }
            Dtype::I64 => {
                let raw = view.data();
                if !view.shape().is_empty() || raw.len() != 8 {
                    return Err(FusionError::new(
                        FusionErrorKind::IncompatibleCheckpoint,
                        name,
                        "safetensors",
                        "I64 缓冲须为标量",
                    ));
                }
                let mut buf = [0u8; 8];
                buf.copy_from_slice(raw);
                i64_map.insert(name.to_owned(), i64::from_le_bytes(buf));
            }
            other => {
                return Err(FusionError::new(
                    FusionErrorKind::IncompatibleCheckpoint,
                    name,
                    "safetensors",
                    format!("不支持的 safetensors dtype：{other:?}"),
                ));
            }
        }
    }
    Ok((f32_map, i64_map))
}

fn split_params_and_buffers(all: NamedTensors) -> (NamedTensors, NamedTensors) {
    let mut params = NamedTensors::new();
    let mut bufs = NamedTensors::new();
    for (k, v) in all {
        let is_buf = k == "wavelet_encoder.dwt.lo_d"
            || k == "wavelet_encoder.dwt.hi_d"
            || k.ends_with(".running_mean")
            || k.ends_with(".running_var");
        if is_buf {
            bufs.insert(k, v);
        } else {
            params.insert(k, v);
        }
    }
    (params, bufs)
}

pub fn decode_model_safetensors(
    id: &str,
    config_json: &Value,
    bytes: &[u8],
) -> Result<FusionModel, FusionError> {
    let (all_f32, i64_buf) = decode_fusion_safetensors(bytes)?;
    let (params, f32_buf) = split_params_and_buffers(all_f32);
    match id {
        OAMNET_ID => {
            if !f32_buf.is_empty() || !i64_buf.is_empty() {
                return Err(FusionError::new(
                    FusionErrorKind::IncompatibleCheckpoint,
                    "buffers",
                    id,
                    "OAMNet 不应包含额外缓冲区",
                ));
            }
            let cfg: OAMNetConfig = serde_json::from_value(config_json.clone()).map_err(|_| {
                FusionError::new(
                    FusionErrorKind::InvalidConfig,
                    "config",
                    id,
                    "OAMNet 配置字段类型无效或含未知字段",
                )
            })?;
            Ok(FusionModel::OAMNet(OAMNet::from_state(cfg, &params)?))
        }
        WAFINET_ID => {
            let cfg: WaFiNetConfig = serde_json::from_value(config_json.clone()).map_err(|_| {
                FusionError::new(
                    FusionErrorKind::InvalidConfig,
                    "config",
                    id,
                    "WaFiNet 配置字段类型无效或含未知字段",
                )
            })?;
            Ok(FusionModel::WaFiNet(WaFiNet::from_state(
                cfg, &params, &f32_buf, &i64_buf,
            )?))
        }
        WAFINET_CTRL_ID => {
            let cfg: WaFiNetControlOnlyConfig = serde_json::from_value(config_json.clone())
                .map_err(|_| {
                    FusionError::new(
                        FusionErrorKind::InvalidConfig,
                        "config",
                        id,
                        "WaFiNetControlOnly 配置字段类型无效或含未知字段",
                    )
                })?;
            Ok(FusionModel::WaFiNetControlOnly(
                WaFiNetControlOnly::from_state(cfg, &params, &f32_buf, &i64_buf)?,
            ))
        }
        WAFINET_V2_ID => {
            let cfg: WaFiNetV2Config =
                serde_json::from_value(config_json.clone()).map_err(|_| {
                    FusionError::new(
                        FusionErrorKind::InvalidConfig,
                        "config",
                        id,
                        "WaFiNetV2 配置字段类型无效或含未知字段",
                    )
                })?;
            Ok(FusionModel::WaFiNetV2(WaFiNetV2::from_state(
                cfg, &params, &f32_buf, &i64_buf,
            )?))
        }
        other => Err(FusionError::new(
            FusionErrorKind::InvalidConfig,
            "id",
            "fusion",
            format!("未知融合模型 ID：{other}"),
        )),
    }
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
        let _ = write!(digest, "{byte:02x}");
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
    let _permit = ctx.reserve(len)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| error("length", "无法分配文件缓冲区"))?;
    spec.verify(file, None, Some(ctx), Some(&mut bytes))?;
    ctx.check()?;
    Ok(bytes)
}

fn package_id(directory: &Path) -> Result<&str, Error> {
    directory
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| invalid("package_id", "需要有效的包目录名"))
}

impl FusionModel {
    pub fn encode_safetensors(&self) -> Result<Vec<u8>, FusionError> {
        encode_fusion_safetensors(
            &self.named_parameters(),
            &self.f32_buffers(),
            &self.i64_buffers(),
        )
    }

    pub fn save_inference(
        &self,
        directory: &Path,
        ctx: Option<&RunContext>,
    ) -> Result<(), FusionError> {
        if let Some(ctx) = ctx {
            ctx.check().map_err(FusionError::from)?;
        }
        match fs::symlink_metadata(directory) {
            Ok(_) => return Err(invalid("directory", "不能覆盖已存在的包或链接").into()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(FusionError::new(
                    FusionErrorKind::Io,
                    "directory",
                    self.id(),
                    e.to_string(),
                ));
            }
        }
        let raw_parent = directory
            .parent()
            .ok_or_else(|| FusionError::from(invalid("directory", "缺少父目录")))?;
        let parent = if raw_parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            raw_parent
        };
        if !metadata(parent, "directory")
            .map_err(FusionError::from)?
            .is_dir()
        {
            return Err(invalid("directory", "父目录不能是链接或非目录项").into());
        }
        let pkg_id = package_id(directory).map_err(FusionError::from)?;
        let cols: Vec<String> = (0..self.control_channel_count())
            .map(|i| format!("ctrl_{i}"))
            .collect();
        let partitions = vec!["weights".to_owned()];
        let expected = Expected {
            id: self.id(),
            task: "soft_sensor",
            implementation_version: "1",
            kind: PackageKind::Inference,
            columns: &cols,
            transforms: &[],
            partitions: &partitions,
        };
        let temporary = tempfile::tempdir_in(parent).map_err(|e| {
            FusionError::new(FusionErrorKind::Io, "directory", self.id(), e.to_string())
        })?;
        let dir = temporary.path();
        let weights_payload = self
            .named_parameters()
            .into_iter()
            .chain(self.f32_buffers())
            .fold(8usize, |acc, (k, t)| {
                acc.saturating_add(t.elem_count().saturating_mul(4))
                    .saturating_add(k.len().saturating_mul(2))
                    .saturating_add(128)
            })
            .saturating_add(self.i64_buffers().into_keys().fold(0usize, |acc, k| {
                acc.saturating_add(8)
                    .saturating_add(k.len().saturating_mul(2))
                    .saturating_add(128)
            }));
        // encode_fusion_safetensors 同时持有 BTreeMap<String, RawTensor> 与 serialize 输出 Vec<u8>
        let weights_est = weights_payload.saturating_mul(2);
        let cfg_val = self.config_json()?;
        struct ByteCounter(usize);
        impl Write for ByteCounter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0 = self.0.saturating_add(buf.len());
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut counter = ByteCounter(0);
        serde_json::to_writer(&mut counter, &cfg_val)
            .map_err(|_| FusionError::from(invalid("structure", "结构 JSON 序列化失败")))?;
        let cfg_est = counter.0.saturating_mul(2).saturating_add(256);
        let manifest_est = cols
            .iter()
            .fold(1024usize, |acc, c| {
                acc.saturating_add(c.len().saturating_mul(6))
                    .saturating_add(std::mem::size_of::<Value>())
            })
            .saturating_add(pkg_id.len().saturating_mul(6))
            .saturating_add(self.id().len().saturating_mul(6));
        let _save_permit = match ctx {
            Some(ctx) => Some(
                ctx.reserve(
                    weights_est
                        .saturating_add(cfg_est)
                        .saturating_add(manifest_est),
                )
                .map_err(FusionError::from)?,
            ),
            None => None,
        };
        let struct_bytes = serde_json::to_vec(&cfg_val)
            .map_err(|_| FusionError::from(invalid("structure", "结构 JSON 序列化失败")))?;
        let structure =
            write_file(dir, "structure.json", &struct_bytes).map_err(FusionError::from)?;
        let weights_bytes = self.encode_safetensors()?;
        let weights =
            write_file(dir, "weights.safetensors", &weights_bytes).map_err(FusionError::from)?;
        let manifest = json!({
            "schema_version": 1,
            "package_id": pkg_id,
            "kind": "inference",
            "id": self.id(),
            "task": "soft_sensor",
            "implementation_version": "1",
            "structure_version": 1,
            "columns": cols,
            "structure": structure,
            "transforms": [],
            "partitions": [{ "name": "weights", "file": weights }],
        });
        let manifest_bytes = serde_json::to_vec(&manifest)
            .map_err(|_| FusionError::from(invalid(MANIFEST, "清单 JSON 序列化失败")))?;
        write_file(dir, MANIFEST, &manifest_bytes).map_err(FusionError::from)?;
        checked_manifest(dir, &expected, ctx, None).map_err(FusionError::from)?;
        if fs::symlink_metadata(directory).is_ok() {
            return Err(invalid("directory", "不能覆盖已存在的包或链接").into());
        }
        fs::rename(dir, directory).map_err(|e| {
            FusionError::new(FusionErrorKind::Io, "directory", self.id(), e.to_string())
        })?;
        Ok(())
    }

    pub fn load_inference(
        directory: &Path,
        expected_id: &str,
        expected_config: &Value,
        expected_channels: usize,
        ctx: &RunContext,
    ) -> Result<Self, FusionError> {
        ctx.check().map_err(FusionError::from)?;
        if !metadata(directory, "directory")
            .map_err(FusionError::from)?
            .is_dir()
        {
            return Err(invalid("directory", "包目录不能是链接或非目录项").into());
        }
        let cols: Vec<String> = (0..expected_channels)
            .map(|i| format!("ctrl_{i}"))
            .collect();
        let partitions = vec!["weights".to_owned()];
        let expected = Expected {
            id: expected_id,
            task: "soft_sensor",
            implementation_version: "1",
            kind: PackageKind::Inference,
            columns: &cols,
            transforms: &[],
            partitions: &partitions,
        };
        let (manifest, _permit) =
            checked_manifest(directory, &expected, Some(ctx), None).map_err(FusionError::from)?;
        if manifest.package_id != package_id(directory).map_err(FusionError::from)? {
            return Err(invalid("package_id", "包目录与发布标识不符").into());
        }
        let struct_bytes =
            read_bytes(directory, &manifest.structure.0, ctx).map_err(FusionError::from)?;
        let Object(pkg_cfg): Object<Value> =
            serde_json::from_slice(&struct_bytes).map_err(|_| {
                FusionError::new(
                    FusionErrorKind::IncompatibleCheckpoint,
                    "structure",
                    expected_id,
                    "推理包结构 JSON 无效",
                )
            })?;
        if &pkg_cfg != expected_config {
            return Err(FusionError::new(
                FusionErrorKind::IncompatibleCheckpoint,
                "structure",
                expected_id,
                "推理包结构与期望配置不一致",
            ));
        }
        let weight_bytes = read_bytes(directory, &manifest.partitions[0].0.file.0, ctx)
            .map_err(FusionError::from)?;
        decode_model_safetensors(expected_id, &pkg_cfg, &weight_bytes)
    }
}
