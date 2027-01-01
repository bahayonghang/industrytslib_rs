//! Mamba-1 模型（#22）`.safetensors` 编解码与版本化推理包安全保存/加载。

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
    ITRANSFORMER_MAMBA_MOE_ID, ITransformerMambaMoe, ITransformerMambaMoeConfig, MAMBA_ID,
    MAMBA_SIMPLE_ID, MAMBA_SOFT_ID, Mamba, MambaConfig, MambaError, MambaErrorKind, MambaModel,
    MambaSimple, MambaSimpleConfig, MambaSoftSensor, MambaSoftSensorConfig, NamedTensors,
    POWER_MAMBA_ID, PowerMamba, PowerMambaConfig,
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

pub fn encode_mamba_safetensors(
    params: &NamedTensors,
    f32_buffers: &NamedTensors,
) -> Result<Vec<u8>, MambaError> {
    let mut entries = BTreeMap::<String, RawTensor>::new();
    for (name, tensor) in params.iter().chain(f32_buffers.iter()) {
        let flat = tensor
            .detach()
            .contiguous()
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| {
                MambaError::new(MambaErrorKind::Tensor, name, "safetensors", e.to_string())
            })?;
        let mut bytes = Vec::with_capacity(flat.len() * 4);
        for v in flat {
            if !v.is_finite() {
                return Err(MambaError::new(
                    MambaErrorKind::Tensor,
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
    safetensors::tensor::serialize(entries.iter().map(|(k, v)| (k.as_str(), v)), None).map_err(
        |e| {
            MambaError::new(
                MambaErrorKind::IncompatibleCheckpoint,
                "weights",
                "safetensors",
                e.to_string(),
            )
        },
    )
}

pub fn decode_mamba_safetensors(bytes: &[u8]) -> Result<NamedTensors, MambaError> {
    let tensors = SafeTensors::deserialize(bytes).map_err(|e| {
        MambaError::new(
            MambaErrorKind::IncompatibleCheckpoint,
            "weights",
            "safetensors",
            e.to_string(),
        )
    })?;
    let mut out = NamedTensors::new();
    for name in tensors.names() {
        let view = tensors.tensor(name).map_err(|e| {
            MambaError::new(
                MambaErrorKind::IncompatibleCheckpoint,
                name,
                "safetensors",
                e.to_string(),
            )
        })?;
        if view.dtype() != Dtype::F32 {
            return Err(MambaError::new(
                MambaErrorKind::IncompatibleCheckpoint,
                name,
                "safetensors",
                format!("仅支持 F32 张量，实际 {:?}", view.dtype()),
            ));
        }
        let raw = view.data();
        if raw.len() % 4 != 0 {
            return Err(MambaError::new(
                MambaErrorKind::IncompatibleCheckpoint,
                name,
                "safetensors",
                "F32 字节长度不是 4 的倍数",
            ));
        }
        let mut vals = Vec::with_capacity(raw.len() / 4);
        for chunk in raw.chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return Err(MambaError::new(
                    MambaErrorKind::IncompatibleCheckpoint,
                    name,
                    "safetensors",
                    "F32 张量包含非有限值",
                ));
            }
            vals.push(v);
        }
        let t = Tensor::from_vec(vals, view.shape(), &Device::Cpu).map_err(|e| {
            MambaError::new(MambaErrorKind::Tensor, name, "safetensors", e.to_string())
        })?;
        out.insert(name.to_owned(), t);
    }
    Ok(out)
}

pub enum AnyMambaModel {
    Mamba(Mamba),
    MambaSimple(MambaSimple),
    MambaSoftSensor(MambaSoftSensor),
    PowerMamba(PowerMamba),
    ITransformerMambaMoe(ITransformerMambaMoe),
}

impl AnyMambaModel {
    pub fn as_model(&self) -> &dyn MambaModel {
        match self {
            Self::Mamba(m) => m,
            Self::MambaSimple(m) => m,
            Self::MambaSoftSensor(m) => m,
            Self::PowerMamba(m) => m,
            Self::ITransformerMambaMoe(m) => m,
        }
    }

    pub fn decode_from_safetensors(
        id: &str,
        config: &Value,
        bytes: &[u8],
    ) -> Result<Self, MambaError> {
        let all = decode_mamba_safetensors(bytes)?;
        let mut params = NamedTensors::new();
        let mut buffers = NamedTensors::new();
        for (k, v) in all {
            if k.ends_with(".pe")
                || k == "pe"
                || k.ends_with(".threshold_train")
                || k.ends_with(".threshold_eval")
            {
                buffers.insert(k, v);
            } else {
                params.insert(k, v);
            }
        }
        match id {
            MAMBA_ID => {
                let cfg: MambaConfig = serde_json::from_value(config.clone()).map_err(|_| {
                    MambaError::new(
                        MambaErrorKind::InvalidConfig,
                        "config",
                        id,
                        "Mamba 配置解码失败",
                    )
                })?;
                Ok(Self::Mamba(Mamba::from_state(
                    cfg,
                    &params,
                    Some(&buffers),
                )?))
            }
            MAMBA_SIMPLE_ID => {
                let cfg: MambaSimpleConfig =
                    serde_json::from_value(config.clone()).map_err(|_| {
                        MambaError::new(
                            MambaErrorKind::InvalidConfig,
                            "config",
                            id,
                            "MambaSimple 配置解码失败",
                        )
                    })?;
                Ok(Self::MambaSimple(MambaSimple::from_state(
                    cfg,
                    &params,
                    Some(&buffers),
                )?))
            }
            MAMBA_SOFT_ID => {
                let cfg: MambaSoftSensorConfig =
                    serde_json::from_value(config.clone()).map_err(|_| {
                        MambaError::new(
                            MambaErrorKind::InvalidConfig,
                            "config",
                            id,
                            "MambaSoftSensor 配置解码失败",
                        )
                    })?;
                Ok(Self::MambaSoftSensor(MambaSoftSensor::from_state(
                    cfg,
                    &params,
                    Some(&buffers),
                )?))
            }
            POWER_MAMBA_ID => {
                let cfg: PowerMambaConfig =
                    serde_json::from_value(config.clone()).map_err(|_| {
                        MambaError::new(
                            MambaErrorKind::InvalidConfig,
                            "config",
                            id,
                            "PowerMamba 配置解码失败",
                        )
                    })?;
                if !buffers.is_empty() {
                    return Err(MambaError::new(
                        MambaErrorKind::IncompatibleCheckpoint,
                        "buffers",
                        id,
                        "PowerMamba 不含缓冲区",
                    ));
                }
                Ok(Self::PowerMamba(PowerMamba::from_state(cfg, &params)?))
            }
            ITRANSFORMER_MAMBA_MOE_ID => {
                let cfg: ITransformerMambaMoeConfig = serde_json::from_value(config.clone())
                    .map_err(|_| {
                        MambaError::new(
                            MambaErrorKind::InvalidConfig,
                            "config",
                            id,
                            "iTransformer_Mamba_MOE 配置解码失败",
                        )
                    })?;
                Ok(Self::ITransformerMambaMoe(
                    ITransformerMambaMoe::from_state(cfg, &params, Some(&buffers))?,
                ))
            }
            other => Err(MambaError::new(
                MambaErrorKind::InvalidConfig,
                "id",
                other,
                "未知 Mamba 模型 ID",
            )),
        }
    }

    pub fn encode_safetensors(&self) -> Result<Vec<u8>, MambaError> {
        let m = self.as_model();
        encode_mamba_safetensors(&m.named_parameters(), &m.f32_buffers())
    }

    pub fn save_inference(
        &self,
        directory: &Path,
        ctx: Option<&RunContext>,
    ) -> Result<(), MambaError> {
        let m = self.as_model();
        if let Some(ctx) = ctx {
            ctx.check().map_err(MambaError::from)?;
        }
        match fs::symlink_metadata(directory) {
            Ok(_) => return Err(invalid("directory", "不能覆盖已存在的包或链接").into()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(MambaError::new(
                    MambaErrorKind::Io,
                    "directory",
                    m.id(),
                    e.to_string(),
                ));
            }
        }
        let raw_parent = directory
            .parent()
            .ok_or_else(|| invalid("directory", "缺少父目录"))?;
        let parent = if raw_parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            raw_parent
        };
        if !metadata(parent, "directory")
            .map_err(MambaError::from)?
            .is_dir()
        {
            return Err(invalid("directory", "父目录不能是链接或非目录项").into());
        }
        let pkg_id = package_id(directory).map_err(MambaError::from)?;
        let cols: Vec<String> = (0..m.input_channels()).map(|i| format!("ch_{i}")).collect();
        let partitions = vec!["weights".to_owned()];
        let expected = Expected {
            id: m.id(),
            task: m.task(),
            implementation_version: "1",
            kind: PackageKind::Inference,
            columns: &cols,
            transforms: &[],
            partitions: &partitions,
        };
        let temporary = tempfile::tempdir_in(parent)
            .map_err(|e| MambaError::new(MambaErrorKind::Io, "directory", m.id(), e.to_string()))?;
        let dir = temporary.path();

        let weights_payload = m
            .named_parameters()
            .into_iter()
            .chain(m.f32_buffers())
            .fold(8usize, |acc, (k, t)| {
                acc.saturating_add(t.elem_count().saturating_mul(4))
                    .saturating_add(k.len().saturating_mul(2))
                    .saturating_add(128)
            });
        let weights_est = weights_payload.saturating_mul(2);
        let cfg_val = m.config_json()?;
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
            .map_err(|_| MambaError::from(invalid("structure", "结构 JSON 序列化失败")))?;
        let cfg_est = counter.0.saturating_mul(2).saturating_add(256);
        let manifest_est = cols
            .iter()
            .fold(1024usize, |acc, c| {
                acc.saturating_add(c.len().saturating_mul(6))
                    .saturating_add(std::mem::size_of::<Value>())
            })
            .saturating_add(pkg_id.len().saturating_mul(6))
            .saturating_add(m.id().len().saturating_mul(6));
        let _save_permit = match ctx {
            Some(ctx) => Some(
                ctx.reserve(
                    weights_est
                        .saturating_add(cfg_est)
                        .saturating_add(manifest_est),
                )
                .map_err(MambaError::from)?,
            ),
            None => None,
        };
        let struct_bytes = serde_json::to_vec(&cfg_val)
            .map_err(|_| MambaError::from(invalid("structure", "结构 JSON 序列化失败")))?;
        let structure =
            write_file(dir, "structure.json", &struct_bytes).map_err(MambaError::from)?;
        let weights_bytes = self.encode_safetensors()?;
        let weights =
            write_file(dir, "weights.safetensors", &weights_bytes).map_err(MambaError::from)?;
        let manifest = json!({
            "schema_version": 1,
            "package_id": pkg_id,
            "kind": "inference",
            "id": m.id(),
            "task": m.task(),
            "implementation_version": "1",
            "structure_version": 1,
            "columns": cols,
            "structure": structure,
            "transforms": [],
            "partitions": [{ "name": "weights", "file": weights }],
        });
        let manifest_bytes = serde_json::to_vec(&manifest)
            .map_err(|_| MambaError::from(invalid(MANIFEST, "清单 JSON 序列化失败")))?;
        write_file(dir, MANIFEST, &manifest_bytes).map_err(MambaError::from)?;
        checked_manifest(dir, &expected, ctx, None).map_err(MambaError::from)?;
        match fs::symlink_metadata(directory) {
            Ok(_) => return Err(invalid("directory", "不能覆盖已存在的包或链接").into()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(MambaError::new(
                    MambaErrorKind::Io,
                    "directory",
                    m.id(),
                    e.to_string(),
                ));
            }
        }
        fs::rename(dir, directory)
            .map_err(|e| MambaError::new(MambaErrorKind::Io, "directory", m.id(), e.to_string()))?;
        Ok(())
    }

    pub fn load_inference(
        directory: &Path,
        expected_id: &str,
        expected_task: &str,
        expected_config: &Value,
        expected_channels: usize,
        ctx: &RunContext,
    ) -> Result<Self, MambaError> {
        ctx.check().map_err(MambaError::from)?;
        if !metadata(directory, "directory")
            .map_err(MambaError::from)?
            .is_dir()
        {
            return Err(invalid("directory", "包目录不能是链接或非目录项").into());
        }
        let cols: Vec<String> = (0..expected_channels).map(|i| format!("ch_{i}")).collect();
        let partitions = vec!["weights".to_owned()];
        let expected = Expected {
            id: expected_id,
            task: expected_task,
            implementation_version: "1",
            kind: PackageKind::Inference,
            columns: &cols,
            transforms: &[],
            partitions: &partitions,
        };
        let (manifest, _permit) =
            checked_manifest(directory, &expected, Some(ctx), None).map_err(MambaError::from)?;
        if manifest.package_id != package_id(directory).map_err(MambaError::from)? {
            return Err(invalid("package_id", "包目录与发布标识不符").into());
        }
        let struct_bytes =
            read_bytes(directory, &manifest.structure.0, ctx).map_err(MambaError::from)?;
        let Object(pkg_cfg): Object<Value> =
            serde_json::from_slice(&struct_bytes).map_err(|_| {
                MambaError::new(
                    MambaErrorKind::IncompatibleCheckpoint,
                    "structure",
                    expected_id,
                    "推理包结构 JSON 无效",
                )
            })?;
        if &pkg_cfg != expected_config {
            return Err(MambaError::new(
                MambaErrorKind::IncompatibleCheckpoint,
                "structure",
                expected_id,
                "推理包结构与期望配置不一致",
            ));
        }
        let weight_bytes = read_bytes(directory, &manifest.partitions[0].0.file.0, ctx)
            .map_err(MambaError::from)?;
        Self::decode_from_safetensors(expected_id, &pkg_cfg, &weight_bytes)
    }
}

fn package_id(directory: &Path) -> Result<String, Error> {
    let name = directory
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| invalid("package_id", "包目录名须是有效非空字符串"))?;
    Ok(name.to_owned())
}

fn write_file(dir: &Path, name: &str, bytes: &[u8]) -> Result<Value, Error> {
    let path = dir.join(name);
    let mut f = File::create_new(&path).map_err(|e| invalid(name, e.to_string()))?;
    f.write_all(bytes)
        .map_err(|e| invalid(name, e.to_string()))?;
    f.sync_all().map_err(|e| invalid(name, e.to_string()))?;
    let mut sha = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        let _ = write!(&mut sha, "{b:02x}");
    }
    Ok(json!({ "path": name, "length": bytes.len(), "sha256": sha }))
}

fn read_bytes(dir: &Path, spec: &FileSpec, ctx: &RunContext) -> Result<Vec<u8>, Error> {
    let cap =
        usize::try_from(spec.length).map_err(|_| invalid(&spec.path, "文件大小超出 usize"))?;
    let _permit = ctx.reserve(cap)?;
    let mut bytes = Vec::with_capacity(cap);
    let file = open_file(&dir.join(&spec.path), &spec.path)?;
    spec.verify(file, None, Some(ctx), Some(&mut bytes))?;
    Ok(bytes)
}
