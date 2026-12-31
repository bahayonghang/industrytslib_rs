//! 频域与小波模型的 `.safetensors` 编解码与版本化推理包保存/加载。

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
    FREQMOE_ID, FreqMoE, FreqMoEConfig, FrequencyError, FrequencyErrorKind, FrequencyModel,
    MTWAVEMOE_ID, NamedTensors, WAVEFORM_ID, WAVEFORM_SHARED_ID, WAVEMOE_ID, WPMIXER_ID, WPMixer,
    WPMixerConfig, WaveForM, WaveForMConfig, WaveMoe, WaveMoeConfig,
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

pub fn encode_frequency_safetensors(
    params: &NamedTensors,
    f32_buffers: &NamedTensors,
    i64_buffers: &BTreeMap<String, i64>,
) -> Result<Vec<u8>, FrequencyError> {
    let mut entries = BTreeMap::<String, RawTensor>::new();
    for (name, tensor) in params.iter().chain(f32_buffers.iter()) {
        let flat = tensor
            .detach()
            .contiguous()
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| {
                FrequencyError::new(
                    FrequencyErrorKind::Tensor,
                    name,
                    "safetensors",
                    e.to_string(),
                )
            })?;
        let mut bytes = Vec::with_capacity(flat.len() * 4);
        for v in flat {
            if !v.is_finite() {
                return Err(FrequencyError::new(
                    FrequencyErrorKind::Tensor,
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
            FrequencyError::new(
                FrequencyErrorKind::IncompatibleCheckpoint,
                "weights",
                "safetensors",
                e.to_string(),
            )
        },
    )
}

pub fn decode_frequency_safetensors(
    bytes: &[u8],
) -> Result<(NamedTensors, BTreeMap<String, i64>), FrequencyError> {
    let tensors = SafeTensors::deserialize(bytes).map_err(|e| {
        FrequencyError::new(
            FrequencyErrorKind::IncompatibleCheckpoint,
            "weights",
            "safetensors",
            e.to_string(),
        )
    })?;
    let mut f32_map = NamedTensors::new();
    let mut i64_map = BTreeMap::new();
    for name in tensors.names() {
        let view = tensors.tensor(name).map_err(|e| {
            FrequencyError::new(
                FrequencyErrorKind::IncompatibleCheckpoint,
                name,
                "safetensors",
                e.to_string(),
            )
        })?;
        match view.dtype() {
            Dtype::F32 => {
                let raw = view.data();
                if raw.len() % 4 != 0 {
                    return Err(FrequencyError::new(
                        FrequencyErrorKind::IncompatibleCheckpoint,
                        name,
                        "safetensors",
                        "F32 字节长度不是 4 的倍数",
                    ));
                }
                let mut vals = Vec::with_capacity(raw.len() / 4);
                for chunk in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if !v.is_finite() {
                        return Err(FrequencyError::new(
                            FrequencyErrorKind::IncompatibleCheckpoint,
                            name,
                            "safetensors",
                            "F32 张量包含非有限值",
                        ));
                    }
                    vals.push(v);
                }
                let t = Tensor::from_vec(vals, view.shape(), &Device::Cpu).map_err(|e| {
                    FrequencyError::new(
                        FrequencyErrorKind::Tensor,
                        name,
                        "safetensors",
                        e.to_string(),
                    )
                })?;
                f32_map.insert(name.to_owned(), t);
            }
            Dtype::I64 => {
                let raw = view.data();
                if !view.shape().is_empty() || raw.len() != 8 {
                    return Err(FrequencyError::new(
                        FrequencyErrorKind::IncompatibleCheckpoint,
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
                return Err(FrequencyError::new(
                    FrequencyErrorKind::IncompatibleCheckpoint,
                    name,
                    "safetensors",
                    format!("不支持的 safetensors dtype：{other:?}"),
                ));
            }
        }
    }
    Ok((f32_map, i64_map))
}

fn split_params_and_buffers(id: &str, all: NamedTensors) -> (NamedTensors, NamedTensors) {
    let mut params = NamedTensors::new();
    let mut bufs = NamedTensors::new();
    for (k, v) in all {
        let is_buf = k.ends_with("dwt.h0")
            || k.ends_with("dwt.h1")
            || k.ends_with("idwt.g0")
            || k.ends_with("idwt.g1")
            || k.ends_with(".running_mean")
            || k.ends_with(".running_var")
            || k == "moe.gate.threshold_train"
            || k == "moe.gate.threshold_eval";
        if is_buf && id != FREQMOE_ID {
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
) -> Result<FrequencyModel, FrequencyError> {
    let (all_f32, i64_buf) = decode_frequency_safetensors(bytes)?;
    let (params, f32_buf) = split_params_and_buffers(id, all_f32);
    match id {
        FREQMOE_ID => {
            let cfg: FreqMoEConfig = serde_json::from_value(config_json.clone()).map_err(|e| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidConfig,
                    "config",
                    id,
                    e.to_string(),
                )
            })?;
            Ok(FrequencyModel::FreqMoE(FreqMoE::from_state(cfg, &params)?))
        }
        WAVEFORM_ID | WAVEFORM_SHARED_ID => {
            let mut cfg: WaveForMConfig =
                serde_json::from_value(config_json.clone()).map_err(|e| {
                    FrequencyError::new(
                        FrequencyErrorKind::InvalidConfig,
                        "config",
                        id,
                        e.to_string(),
                    )
                })?;
            cfg.shared_adjacency = id == WAVEFORM_SHARED_ID;
            let buf_opt = if f32_buf.is_empty() {
                None
            } else {
                Some(&f32_buf)
            };
            Ok(FrequencyModel::WaveForM(WaveForM::from_state(
                cfg, &params, buf_opt,
            )?))
        }
        WAVEMOE_ID | MTWAVEMOE_ID => {
            let mut cfg: WaveMoeConfig =
                serde_json::from_value(config_json.clone()).map_err(|e| {
                    FrequencyError::new(
                        FrequencyErrorKind::InvalidConfig,
                        "config",
                        id,
                        e.to_string(),
                    )
                })?;
            cfg.is_mt = id == MTWAVEMOE_ID;
            let buf_opt = if f32_buf.is_empty() {
                None
            } else {
                Some(&f32_buf)
            };
            Ok(FrequencyModel::WaveMOE(WaveMoe::from_state(
                cfg, &params, buf_opt,
            )?))
        }
        WPMIXER_ID => {
            let cfg: WPMixerConfig = serde_json::from_value(config_json.clone()).map_err(|e| {
                FrequencyError::new(
                    FrequencyErrorKind::InvalidConfig,
                    "config",
                    id,
                    e.to_string(),
                )
            })?;
            Ok(FrequencyModel::WPMixer(WPMixer::from_state(
                cfg, &params, &f32_buf, &i64_buf,
            )?))
        }
        other => Err(FrequencyError::new(
            FrequencyErrorKind::InvalidConfig,
            "id",
            "frequency",
            format!("未知模型 ID：{other}"),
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

impl FrequencyModel {
    pub fn encode_safetensors(&self) -> Result<Vec<u8>, FrequencyError> {
        encode_frequency_safetensors(
            &self.named_parameters(),
            &self.f32_buffers(),
            &self.i64_buffers(),
        )
    }

    pub fn save_inference(
        &self,
        directory: &Path,
        ctx: Option<&RunContext>,
    ) -> Result<(), FrequencyError> {
        if let Some(ctx) = ctx {
            ctx.check().map_err(FrequencyError::from)?;
        }
        if directory.try_exists().map_err(|e| {
            FrequencyError::new(
                FrequencyErrorKind::Io,
                "directory",
                self.id(),
                e.to_string(),
            )
        })? {
            return Err(invalid("directory", "不能覆盖已存在的包").into());
        }
        let parent = directory
            .parent()
            .ok_or_else(|| FrequencyError::from(invalid("directory", "缺少父目录")))?;
        let pkg_id = package_id(directory).map_err(FrequencyError::from)?;
        let cols: Vec<String> = (0..self.channel_count())
            .map(|i| format!("ch_{i}"))
            .collect();
        let partitions = vec!["weights".to_owned()];
        let expected = Expected {
            id: self.id(),
            task: "forecasting",
            implementation_version: "1",
            kind: PackageKind::Inference,
            columns: &cols,
            transforms: &[],
            partitions: &partitions,
        };
        let temporary = tempfile::tempdir_in(parent).map_err(|e| {
            FrequencyError::new(
                FrequencyErrorKind::Io,
                "directory",
                self.id(),
                e.to_string(),
            )
        })?;
        let dir = temporary.path();
        let struct_bytes = serde_json::to_vec(&self.config_json()?)
            .map_err(|e| FrequencyError::from(invalid("structure", e.to_string())))?;
        let structure =
            write_file(dir, "structure.json", &struct_bytes).map_err(FrequencyError::from)?;
        let weights_bytes = self.encode_safetensors()?;
        let weights =
            write_file(dir, "weights.safetensors", &weights_bytes).map_err(FrequencyError::from)?;
        let manifest = json!({
            "schema_version": 1,
            "package_id": pkg_id,
            "kind": "inference",
            "id": self.id(),
            "task": "forecasting",
            "implementation_version": "1",
            "structure_version": 1,
            "columns": cols,
            "structure": structure,
            "transforms": [],
            "partitions": [{ "name": "weights", "file": weights }],
        });
        let manifest_bytes = serde_json::to_vec(&manifest)
            .map_err(|e| FrequencyError::from(invalid(MANIFEST, e.to_string())))?;
        write_file(dir, MANIFEST, &manifest_bytes).map_err(FrequencyError::from)?;
        checked_manifest(dir, &expected, ctx, None).map_err(FrequencyError::from)?;
        fs::rename(dir, directory).map_err(|e| {
            FrequencyError::new(
                FrequencyErrorKind::Io,
                "directory",
                self.id(),
                e.to_string(),
            )
        })?;
        Ok(())
    }

    pub fn load_inference(
        directory: &Path,
        expected_id: &str,
        expected_config: &Value,
        expected_channels: usize,
        ctx: &RunContext,
    ) -> Result<Self, FrequencyError> {
        ctx.check().map_err(FrequencyError::from)?;
        let cols: Vec<String> = (0..expected_channels).map(|i| format!("ch_{i}")).collect();
        let partitions = vec!["weights".to_owned()];
        let expected = Expected {
            id: expected_id,
            task: "forecasting",
            implementation_version: "1",
            kind: PackageKind::Inference,
            columns: &cols,
            transforms: &[],
            partitions: &partitions,
        };
        let (manifest, _permit) = checked_manifest(directory, &expected, Some(ctx), None)
            .map_err(FrequencyError::from)?;
        if manifest.package_id != package_id(directory).map_err(FrequencyError::from)? {
            return Err(invalid("package_id", "包目录与发布标识不符").into());
        }
        let struct_bytes =
            read_bytes(directory, &manifest.structure.0, ctx).map_err(FrequencyError::from)?;
        let Object(pkg_cfg): Object<Value> =
            serde_json::from_slice(&struct_bytes).map_err(|e| {
                FrequencyError::new(
                    FrequencyErrorKind::IncompatibleCheckpoint,
                    "structure",
                    expected_id,
                    e.to_string(),
                )
            })?;
        if &pkg_cfg != expected_config {
            return Err(FrequencyError::new(
                FrequencyErrorKind::IncompatibleCheckpoint,
                "structure",
                expected_id,
                "推理包结构与期望配置不一致",
            ));
        }
        let weight_bytes = read_bytes(directory, &manifest.partitions[0].0.file.0, ctx)
            .map_err(FrequencyError::from)?;
        decode_model_safetensors(expected_id, &pkg_cfg, &weight_bytes)
    }
}
