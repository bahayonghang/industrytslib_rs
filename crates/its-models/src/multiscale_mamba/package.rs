//! 多尺度 Mamba 模型（#24）`.safetensors` 编解码与版本化推理包安全保存/加载。

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use candle_core::{Device, Tensor};
use its_core::{Error, MemoryPermit, Object, RunContext};
use safetensors::{Dtype, SafeTensors, View};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{
    MTMAMBA_BASE_ID, MTMAMBA_DWT_ID, MTMAMBA_MOE_ID, MTMAMBA_REVIN_ID, MTWAVEMAMBA_ID,
    MTWAVEMAMBA_MOE_ID, MTWaveMamba, MTWaveMambaConfig, MTWaveMambaMoe, MTWaveMambaMoeConfig,
    MtMambaBase, MtMambaBaseConfig, MtMambaDwt, MtMambaDwtConfig, MtMambaMoe, MtMambaMoeConfig,
    MtMambaRevin, MtMambaRevinConfig, MultiscaleMambaError, MultiscaleMambaErrorKind,
    MultiscaleMambaModel, NamedTensors, QC_MTWAVE_SME_ID, QcMtWaveSme, QcMtWaveSmeConfig,
    WAVEMAMBA_ID, WaveMamba, WaveMambaConfig,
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

pub fn encode_multiscale_mamba_safetensors(
    params: &NamedTensors,
    f32_buffers: &NamedTensors,
) -> Result<Vec<u8>, MultiscaleMambaError> {
    let mut entries = BTreeMap::<String, RawTensor>::new();
    for (name, tensor) in params.iter().chain(f32_buffers.iter()) {
        let flat = tensor
            .detach()
            .contiguous()
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|_| {
                MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::Tensor,
                    name,
                    "safetensors",
                    "张量序列化读取失败",
                )
            })?;
        let mut bytes = Vec::with_capacity(flat.len() * 4);
        for v in flat {
            if !v.is_finite() {
                return Err(MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::Tensor,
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
        |_| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::IncompatibleCheckpoint,
                "weights",
                "safetensors",
                "safetensors 序列化失败",
            )
        },
    )
}

pub fn decode_multiscale_mamba_safetensors(
    bytes: &[u8],
) -> Result<NamedTensors, MultiscaleMambaError> {
    let tensors = SafeTensors::deserialize(bytes).map_err(|_| {
        MultiscaleMambaError::new(
            MultiscaleMambaErrorKind::IncompatibleCheckpoint,
            "weights",
            "safetensors",
            "safetensors 解析失败",
        )
    })?;
    let mut out = NamedTensors::new();
    for name in tensors.names() {
        let view = tensors.tensor(name).map_err(|_| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::IncompatibleCheckpoint,
                name,
                "safetensors",
                "读取张量视图失败",
            )
        })?;
        if view.dtype() != Dtype::F32 {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::IncompatibleCheckpoint,
                name,
                "safetensors",
                "仅支持 F32 张量",
            ));
        }
        let raw = view.data();
        if raw.len() % 4 != 0 {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::IncompatibleCheckpoint,
                name,
                "safetensors",
                "F32 字节长度不是 4 的倍数",
            ));
        }
        let mut vals = Vec::with_capacity(raw.len() / 4);
        for chunk in raw.chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return Err(MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::IncompatibleCheckpoint,
                    name,
                    "safetensors",
                    "F32 张量包含非有限值",
                ));
            }
            vals.push(v);
        }
        let t = Tensor::from_vec(vals, view.shape(), &Device::Cpu).map_err(|_| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::Tensor,
                name,
                "safetensors",
                "张量重建失败",
            )
        })?;
        out.insert(name.to_owned(), t);
    }
    Ok(out)
}

pub enum AnyMultiscaleMambaModel {
    WaveMamba(WaveMamba),
    MTWaveMamba(MTWaveMamba),
    MTWaveMambaMoe(MTWaveMambaMoe),
    MtMambaBase(MtMambaBase),
    MtMambaRevin(MtMambaRevin),
    MtMambaDwt(MtMambaDwt),
    MtMambaMoe(MtMambaMoe),
    QcMtWaveSme(QcMtWaveSme),
}

fn is_buffer_key(key: &str) -> bool {
    matches!(key, "dwt.h0" | "dwt.h1" | "idwt.g0" | "idwt.g1")
        || key.ends_with(".threshold_train")
        || key.ends_with(".threshold_eval")
}

impl AnyMultiscaleMambaModel {
    pub fn as_model(&self) -> &dyn MultiscaleMambaModel {
        match self {
            Self::WaveMamba(m) => m,
            Self::MTWaveMamba(m) => m,
            Self::MTWaveMambaMoe(m) => m,
            Self::MtMambaBase(m) => m,
            Self::MtMambaRevin(m) => m,
            Self::MtMambaDwt(m) => m,
            Self::MtMambaMoe(m) => m,
            Self::QcMtWaveSme(m) => m,
        }
    }

    pub fn decode_from_safetensors(
        id: &str,
        config: &Value,
        bytes: &[u8],
    ) -> Result<Self, MultiscaleMambaError> {
        let all = decode_multiscale_mamba_safetensors(bytes)?;
        let mut params = NamedTensors::new();
        let mut buffers = NamedTensors::new();
        for (k, v) in all {
            if is_buffer_key(&k) {
                buffers.insert(k, v);
            } else {
                params.insert(k, v);
            }
        }
        let cfg_err = || {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "config",
                id,
                "模型配置解码失败",
            )
        };
        match id {
            WAVEMAMBA_ID => {
                let cfg: WaveMambaConfig =
                    serde_json::from_value(config.clone()).map_err(|_| cfg_err())?;
                Ok(Self::WaveMamba(WaveMamba::from_state(
                    cfg,
                    &params,
                    Some(&buffers),
                )?))
            }
            MTWAVEMAMBA_ID => {
                let cfg: MTWaveMambaConfig =
                    serde_json::from_value(config.clone()).map_err(|_| cfg_err())?;
                Ok(Self::MTWaveMamba(MTWaveMamba::from_state(
                    cfg,
                    &params,
                    Some(&buffers),
                )?))
            }
            MTWAVEMAMBA_MOE_ID => {
                let cfg: MTWaveMambaMoeConfig =
                    serde_json::from_value(config.clone()).map_err(|_| cfg_err())?;
                Ok(Self::MTWaveMambaMoe(MTWaveMambaMoe::from_state(
                    cfg,
                    &params,
                    Some(&buffers),
                )?))
            }
            MTMAMBA_BASE_ID => {
                let cfg: MtMambaBaseConfig =
                    serde_json::from_value(config.clone()).map_err(|_| cfg_err())?;
                if !buffers.is_empty() {
                    return Err(MultiscaleMambaError::new(
                        MultiscaleMambaErrorKind::IncompatibleCheckpoint,
                        "buffers",
                        id,
                        "MTMambaBase 不含缓冲区",
                    ));
                }
                Ok(Self::MtMambaBase(MtMambaBase::from_state(cfg, &params)?))
            }
            MTMAMBA_REVIN_ID => {
                let cfg: MtMambaRevinConfig =
                    serde_json::from_value(config.clone()).map_err(|_| cfg_err())?;
                if !buffers.is_empty() {
                    return Err(MultiscaleMambaError::new(
                        MultiscaleMambaErrorKind::IncompatibleCheckpoint,
                        "buffers",
                        id,
                        "MTMambaRevIN 不含缓冲区",
                    ));
                }
                Ok(Self::MtMambaRevin(MtMambaRevin::from_state(cfg, &params)?))
            }
            MTMAMBA_DWT_ID => {
                let cfg: MtMambaDwtConfig =
                    serde_json::from_value(config.clone()).map_err(|_| cfg_err())?;
                Ok(Self::MtMambaDwt(MtMambaDwt::from_state(
                    cfg,
                    &params,
                    Some(&buffers),
                )?))
            }
            MTMAMBA_MOE_ID => {
                let cfg: MtMambaMoeConfig =
                    serde_json::from_value(config.clone()).map_err(|_| cfg_err())?;
                Ok(Self::MtMambaMoe(MtMambaMoe::from_state(
                    cfg,
                    &params,
                    Some(&buffers),
                )?))
            }
            QC_MTWAVE_SME_ID => {
                let cfg: QcMtWaveSmeConfig =
                    serde_json::from_value(config.clone()).map_err(|_| cfg_err())?;
                Ok(Self::QcMtWaveSme(QcMtWaveSme::from_state(
                    cfg,
                    &params,
                    Some(&buffers),
                )?))
            }
            other => Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::InvalidConfig,
                "id",
                other,
                "未知多尺度 Mamba 模型 ID",
            )),
        }
    }

    pub fn encode_safetensors(&self) -> Result<Vec<u8>, MultiscaleMambaError> {
        let m = self.as_model();
        let bufs = m.f32_buffers()?;
        encode_multiscale_mamba_safetensors(&m.named_parameters(), &bufs)
    }

    pub fn save_inference(
        &self,
        directory: &Path,
        ctx: Option<&RunContext>,
    ) -> Result<(), MultiscaleMambaError> {
        let m = self.as_model();
        if let Some(ctx) = ctx {
            ctx.check().map_err(MultiscaleMambaError::from)?;
        }
        match fs::symlink_metadata(directory) {
            Ok(_) => return Err(invalid("directory", "不能覆盖已存在的包或链接").into()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => {
                return Err(MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::Io,
                    "directory",
                    m.id(),
                    "检查目标包目录失败",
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
            .map_err(MultiscaleMambaError::from)?
            .is_dir()
        {
            return Err(invalid("directory", "父目录不能是链接或非目录项").into());
        }
        let pkg_id = package_id(directory).map_err(MultiscaleMambaError::from)?;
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
        let temporary = tempfile::tempdir_in(parent).map_err(|_| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::Io,
                "directory",
                m.id(),
                "创建临时推理包目录失败",
            )
        })?;
        let dir = temporary.path();

        let params = m.named_parameters();
        let bufs = m.f32_buffers()?;
        let weights_payload = params
            .iter()
            .chain(bufs.iter())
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
        serde_json::to_writer(&mut counter, &cfg_val).map_err(|_| {
            MultiscaleMambaError::from(invalid("structure", "结构 JSON 序列化失败"))
        })?;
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
                .map_err(MultiscaleMambaError::from)?,
            ),
            None => None,
        };
        let struct_bytes = serde_json::to_vec(&cfg_val).map_err(|_| {
            MultiscaleMambaError::from(invalid("structure", "结构 JSON 序列化失败"))
        })?;
        let structure =
            write_file(dir, "structure.json", &struct_bytes).map_err(MultiscaleMambaError::from)?;
        let weights_bytes = encode_multiscale_mamba_safetensors(&params, &bufs)?;
        let weights = write_file(dir, "weights.safetensors", &weights_bytes)
            .map_err(MultiscaleMambaError::from)?;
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
            .map_err(|_| MultiscaleMambaError::from(invalid(MANIFEST, "清单 JSON 序列化失败")))?;
        write_file(dir, MANIFEST, &manifest_bytes).map_err(MultiscaleMambaError::from)?;
        checked_manifest(dir, &expected, ctx, None).map_err(MultiscaleMambaError::from)?;
        match fs::symlink_metadata(directory) {
            Ok(_) => return Err(invalid("directory", "不能覆盖已存在的包或链接").into()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => {
                return Err(MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::Io,
                    "directory",
                    m.id(),
                    "检查目标包目录失败",
                ));
            }
        }
        fs::rename(dir, directory).map_err(|_| {
            MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::Io,
                "directory",
                m.id(),
                "提交推理包目录失败",
            )
        })?;
        Ok(())
    }

    pub fn load_inference(
        directory: &Path,
        expected_id: &str,
        expected_task: &str,
        expected_config: &Value,
        expected_channels: usize,
        ctx: &RunContext,
    ) -> Result<Self, MultiscaleMambaError> {
        ctx.check().map_err(MultiscaleMambaError::from)?;
        if !metadata(directory, "directory")
            .map_err(MultiscaleMambaError::from)?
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
        let (manifest, _permit) = checked_manifest(directory, &expected, Some(ctx), None)
            .map_err(MultiscaleMambaError::from)?;
        if manifest.package_id != package_id(directory).map_err(MultiscaleMambaError::from)? {
            return Err(invalid("package_id", "包目录与发布标识不符").into());
        }
        let (struct_bytes, _struct_permit) = read_bytes(directory, &manifest.structure.0, ctx)
            .map_err(MultiscaleMambaError::from)?;
        let _struct_decode_permit = ctx
            .reserve(struct_bytes.len())
            .map_err(MultiscaleMambaError::from)?;
        let Object(pkg_cfg): Object<Value> =
            serde_json::from_slice(&struct_bytes).map_err(|_| {
                MultiscaleMambaError::new(
                    MultiscaleMambaErrorKind::IncompatibleCheckpoint,
                    "structure",
                    expected_id,
                    "推理包结构 JSON 无效",
                )
            })?;
        drop(_struct_decode_permit);
        drop(_struct_permit);
        if &pkg_cfg != expected_config {
            return Err(MultiscaleMambaError::new(
                MultiscaleMambaErrorKind::IncompatibleCheckpoint,
                "structure",
                expected_id,
                "推理包结构与期望配置不一致",
            ));
        }
        let (weight_bytes, _weight_permit) =
            read_bytes(directory, &manifest.partitions[0].0.file.0, ctx)
                .map_err(MultiscaleMambaError::from)?;
        // 预留解码后的 F32 缓冲区与张量副本配额，直至 decode_from_safetensors 完成。
        let _weight_decode_permit = ctx
            .reserve(weight_bytes.len().saturating_mul(2))
            .map_err(MultiscaleMambaError::from)?;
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
    let mut f = File::create_new(&path).map_err(|_| invalid(name, "创建推理包文件失败"))?;
    f.write_all(bytes)
        .map_err(|_| invalid(name, "写入推理包文件失败"))?;
    f.sync_all()
        .map_err(|_| invalid(name, "刷盘推理包文件失败"))?;
    let mut sha = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        let _ = write!(&mut sha, "{b:02x}");
    }
    Ok(json!({ "path": name, "length": bytes.len(), "sha256": sha }))
}

fn read_bytes(
    dir: &Path,
    spec: &FileSpec,
    ctx: &RunContext,
) -> Result<(Vec<u8>, MemoryPermit), Error> {
    let cap =
        usize::try_from(spec.length).map_err(|_| invalid(&spec.path, "文件大小超出 usize"))?;
    let permit = ctx.reserve(cap)?;
    let mut bytes = Vec::with_capacity(cap);
    let file = open_file(&dir.join(&spec.path), &spec.path)?;
    spec.verify(file, None, Some(ctx), Some(&mut bytes))?;
    Ok((bytes, permit))
}
