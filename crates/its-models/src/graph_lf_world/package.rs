//! 图预测、TimeMixer、低频条件世界模型与 FutureCV 适配器（#25）`.safetensors` 编解码与版本化推理包安全保存/加载。

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use candle_core::{DType, Device, Tensor};
use its_core::{Error, MemoryPermit, Object, RunContext};
use safetensors::{Dtype, SafeTensors, View};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::dag::{Dag, DagConfig};
use super::fcv_timemixer::{FutureCvAdapterTimeMixer, FutureCvAdapterTimeMixerConfig};
use super::gcgnet::{GcgNet, GcgNetConfig, PE_BUFFER_KEY as GCGNET_PE_KEY};
use super::gtfts::{Gtfts, GtftsConfig};
use super::lfcond_mamba::{LFCondMambaMoEWorld, LFCondMambaMoEWorldConfig};
use super::lfcond_patchtst::{LFCondPatchTSTWorld, LFCondPatchTSTWorldConfig};
use super::lfcond_timemixer::{LfCondTimeMixerWorld, LfCondTimeMixerWorldConfig};
use super::timemixer::{TimeMixer, TimeMixerConfig};
use super::{
    DAG_ID, FUTURE_CV_ADAPTER_TIMEMIXER_ID, GCGNET_ID, GTFTS_ID, GraphLfWorldError,
    GraphLfWorldErrorKind, GraphLfWorldModel, LFCOND_MAMBA_MOE_WORLD_ID, LFCOND_PATCHTST_WORLD_ID,
    LFCOND_TIMEMIXER_WORLD_ID, NamedTensors, TIMEMIXER_ID, check_exact_keys, require_f32,
};
use crate::{
    Expected, FileSpec, MANIFEST, PackageKind, checked_manifest, invalid, metadata, open_file,
};

const PE_MAX_LEN: usize = 5000;
const DAG_EXOG_PE_KEY: &str = "temporal_encoder.exog_patch_embedding.position_embedding.pe";
const DAG_X_PE_KEY: &str = "temporal_encoder.x_patch_embedding.position_embedding.pe";
const PE_TOL: f32 = 1e-4;
const PATCHTST_BN_MEAN_KEY: &str = "backbone.encoder.norm.1.running_mean";
const PATCHTST_BN_VAR_KEY: &str = "backbone.encoder.norm.1.running_var";
const PATCHTST_PE_KEY: &str = "backbone.patch_embedding.position_embedding.pe";
const OOD_SUPPORT_COUNT_KEY: &str = "ood_head.support_count";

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

/// 将 `f32` 参数/缓冲区与受限 `i64` 标量/单元素缓冲区编码为 `.safetensors` 字节流。
pub fn encode_graph_lf_world_safetensors(
    params: &NamedTensors,
    f32_buffers: &NamedTensors,
    i64_buffers: &BTreeMap<String, i64>,
) -> Result<Vec<u8>, GraphLfWorldError> {
    let mut entries = BTreeMap::<String, RawTensor>::new();
    for (name, tensor) in params.iter().chain(f32_buffers.iter()) {
        if entries.contains_key(name) {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                name.clone(),
                "safetensors",
                "参数与缓冲区存在重复键",
            ));
        }
        if tensor.dtype() != DType::F32 || !tensor.device().is_cpu() {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::Tensor,
                name.clone(),
                "safetensors",
                "浮点张量须为 CPU F32",
            ));
        }
        let flat = tensor
            .detach()
            .contiguous()
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|_| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::Tensor,
                    name.clone(),
                    "safetensors",
                    "张量序列化读取失败",
                )
            })?;
        let mut bytes = Vec::with_capacity(flat.len().saturating_mul(4));
        for v in flat {
            if !v.is_finite() {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::Tensor,
                    name.clone(),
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
    for (name, &value) in i64_buffers {
        if entries.contains_key(name) {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                name.clone(),
                "safetensors",
                "整数缓冲区与浮点张量键冲突",
            ));
        }
        let shape = if name == OOD_SUPPORT_COUNT_KEY {
            vec![1]
        } else {
            Vec::new()
        };
        entries.insert(
            name.clone(),
            RawTensor {
                dtype: Dtype::I64,
                shape,
                data: value.to_le_bytes().to_vec(),
            },
        );
    }
    safetensors::tensor::serialize(entries.iter().map(|(k, v)| (k.as_str(), v)), None).map_err(
        |_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                "weights",
                "safetensors",
                "safetensors 序列化失败",
            )
        },
    )
}

/// 从 `.safetensors` 字节流解码全部有限 `F32` 张量与受限 `I64`（0D 标量或 `[1]`）缓冲。
pub fn decode_graph_lf_world_safetensors(
    bytes: &[u8],
) -> Result<(NamedTensors, BTreeMap<String, i64>), GraphLfWorldError> {
    let tensors = SafeTensors::deserialize(bytes).map_err(|_| {
        GraphLfWorldError::new(
            GraphLfWorldErrorKind::IncompatibleCheckpoint,
            "weights",
            "safetensors",
            "safetensors 解析失败",
        )
    })?;
    let mut f32_out = NamedTensors::new();
    let mut i64_out = BTreeMap::new();
    for name in tensors.names() {
        if f32_out.contains_key(name) || i64_out.contains_key(name) {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                name,
                "safetensors",
                "检测到重复张量键",
            ));
        }
        let view = tensors.tensor(name).map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                name,
                "safetensors",
                "读取张量视图失败",
            )
        })?;
        match view.dtype() {
            Dtype::F32 => {
                let raw = view.data();
                if !raw.len().is_multiple_of(4) {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::IncompatibleCheckpoint,
                        name,
                        "safetensors",
                        "F32 字节长度不是 4 的倍数",
                    ));
                }
                let expected_elems = view
                    .shape()
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| {
                        GraphLfWorldError::new(
                            GraphLfWorldErrorKind::IncompatibleCheckpoint,
                            name,
                            "safetensors",
                            "F32 张量形状元素计数溢出",
                        )
                    })?;
                if expected_elems != raw.len() / 4 {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::IncompatibleCheckpoint,
                        name,
                        "safetensors",
                        "F32 张量形状与字节长度不匹配",
                    ));
                }
                let mut vals = Vec::with_capacity(expected_elems);
                for chunk in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if !v.is_finite() {
                        return Err(GraphLfWorldError::new(
                            GraphLfWorldErrorKind::IncompatibleCheckpoint,
                            name,
                            "safetensors",
                            "F32 张量包含非有限值",
                        ));
                    }
                    vals.push(v);
                }
                let tensor = Tensor::from_vec(vals, view.shape(), &Device::Cpu).map_err(|_| {
                    GraphLfWorldError::new(
                        GraphLfWorldErrorKind::Tensor,
                        name,
                        "safetensors",
                        "F32 张量重建失败",
                    )
                })?;
                f32_out.insert(name.to_owned(), tensor);
            }
            Dtype::I64 => {
                let shape = view.shape();
                let raw = view.data();
                let expected_shape: &[usize] = if name == OOD_SUPPORT_COUNT_KEY {
                    &[1]
                } else {
                    &[]
                };
                if raw.len() != 8 || shape != expected_shape {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::IncompatibleCheckpoint,
                        name,
                        "safetensors",
                        "I64 缓冲形状与键契约不符",
                    ));
                }
                let val = i64::from_le_bytes([
                    raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                ]);
                i64_out.insert(name.to_owned(), val);
            }
            _ => {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    name,
                    "safetensors",
                    "仅支持 F32 与受限 I64 张量",
                ));
            }
        }
    }
    Ok((f32_out, i64_out))
}

/// 覆盖 4.0.1-cpu-8（#25）全部 8 个模型的统一枚举句柄。
pub enum AnyGraphLfWorldModel {
    TimeMixer(TimeMixer),
    GcgNet(GcgNet),
    Gtfts(Gtfts),
    Dag(Dag),
    LFCondMambaMoEWorld(LFCondMambaMoEWorld),
    LFCondPatchTSTWorld(LFCondPatchTSTWorld),
    LfCondTimeMixerWorld(LfCondTimeMixerWorld),
    FutureCvAdapterTimeMixer(FutureCvAdapterTimeMixer),
}

fn reject_i64_buffers(
    i64_bufs: &BTreeMap<String, i64>,
    origin: &str,
) -> Result<(), GraphLfWorldError> {
    if let Some(key) = i64_bufs.keys().next() {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::IncompatibleCheckpoint,
            key.clone(),
            origin,
            "该模型不包含整数缓冲区",
        ));
    }
    Ok(())
}

fn is_lfcond_mamba_f32_buffer_key(key: &str) -> bool {
    matches!(
        key,
        "dwt.h0"
            | "dwt.h1"
            | "idwt.g0"
            | "idwt.g1"
            | "moe.gate.threshold_train"
            | "moe.gate.threshold_eval"
            | "ood_head.support_mean"
            | "ood_head.support_m2"
    )
}

pub(super) fn verify_tensor_close(
    actual: &Tensor,
    expected: &Tensor,
    tol: f32,
    key: &str,
    origin: &str,
) -> Result<(), GraphLfWorldError> {
    if actual.dims() != expected.dims() {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::IncompatibleCheckpoint,
            key,
            origin,
            "缓冲区形状与期望不符",
        ));
    }
    let a = actual
        .detach()
        .contiguous()
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::Tensor,
                key,
                origin,
                "读取缓冲区张量失败",
            )
        })?;
    let b = expected
        .detach()
        .contiguous()
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::Tensor,
                key,
                origin,
                "读取期望缓冲区张量失败",
            )
        })?;
    for (va, vb) in a.iter().zip(&b) {
        if !va.is_finite() || !vb.is_finite() || (va - vb).abs() > tol {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                key,
                origin,
                "固定位置编码缓冲区内容被篡改或与配置不符",
            ));
        }
    }
    Ok(())
}

/// 按规范模型 ID 与 JSON 配置从 `.safetensors` 字节流严格解码任一 #25 模型。
pub fn decode_from_safetensors(
    id: &str,
    config_json: &Value,
    bytes: &[u8],
) -> Result<AnyGraphLfWorldModel, GraphLfWorldError> {
    AnyGraphLfWorldModel::decode_from_safetensors(id, config_json, bytes)
}

impl AnyGraphLfWorldModel {
    pub fn as_model(&self) -> &dyn GraphLfWorldModel {
        match self {
            Self::TimeMixer(m) => m,
            Self::GcgNet(m) => m,
            Self::Gtfts(m) => m,
            Self::Dag(m) => m,
            Self::LFCondMambaMoEWorld(m) => m,
            Self::LFCondPatchTSTWorld(m) => m,
            Self::LfCondTimeMixerWorld(m) => m,
            Self::FutureCvAdapterTimeMixer(m) => m,
        }
    }

    pub fn decode_from_safetensors(
        id: &str,
        config: &Value,
        bytes: &[u8],
    ) -> Result<Self, GraphLfWorldError> {
        let (f32_all, i64_bufs) = decode_graph_lf_world_safetensors(bytes)?;
        let cfg_err = |origin: &'static str| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "config",
                origin,
                "模型配置解码失败",
            )
        };
        match id {
            TIMEMIXER_ID => {
                let cfg: TimeMixerConfig =
                    serde_json::from_value(config.clone()).map_err(|_| cfg_err(TIMEMIXER_ID))?;
                cfg.validate(TIMEMIXER_ID)?;
                reject_i64_buffers(&i64_bufs, TIMEMIXER_ID)?;
                let param_keys: BTreeSet<String> = TimeMixer::param_specs(&cfg)?
                    .into_iter()
                    .map(|(k, _)| k)
                    .collect();
                let buf_keys: BTreeSet<String> = TimeMixer::buffer_specs(&cfg)?
                    .into_iter()
                    .map(|(k, _)| k)
                    .collect();
                let mut params = NamedTensors::new();
                let mut buffers = NamedTensors::new();
                for (k, v) in f32_all {
                    if param_keys.contains(&k) {
                        params.insert(k, v);
                    } else if buf_keys.contains(&k) {
                        buffers.insert(k, v);
                    } else {
                        return Err(GraphLfWorldError::new(
                            GraphLfWorldErrorKind::IncompatibleCheckpoint,
                            k,
                            TIMEMIXER_ID,
                            "存在未登记的检查点键",
                        ));
                    }
                }
                Ok(Self::TimeMixer(TimeMixer::from_named(
                    cfg,
                    &params,
                    Some(&buffers),
                )?))
            }
            GCGNET_ID => {
                let cfg: GcgNetConfig =
                    serde_json::from_value(config.clone()).map_err(|_| cfg_err(GCGNET_ID))?;
                reject_i64_buffers(&i64_bufs, GCGNET_ID)?;
                let mut params = NamedTensors::new();
                let mut buffers = NamedTensors::new();
                for (k, v) in f32_all {
                    if k == GCGNET_PE_KEY {
                        buffers.insert(k, v);
                    } else {
                        params.insert(k, v);
                    }
                }
                Ok(Self::GcgNet(GcgNet::from_named(
                    cfg,
                    &params,
                    Some(&buffers),
                )?))
            }
            GTFTS_ID => {
                let cfg: GtftsConfig =
                    serde_json::from_value(config.clone()).map_err(|_| cfg_err(GTFTS_ID))?;
                reject_i64_buffers(&i64_bufs, GTFTS_ID)?;
                Ok(Self::Gtfts(Gtfts::from_named(cfg, &f32_all)?))
            }
            DAG_ID => {
                let cfg: DagConfig =
                    serde_json::from_value(config.clone()).map_err(|_| cfg_err(DAG_ID))?;
                cfg.validate()?;
                reject_i64_buffers(&i64_bufs, DAG_ID)?;
                let mut params = NamedTensors::new();
                let mut buffers = NamedTensors::new();
                for (k, v) in f32_all {
                    if k == DAG_EXOG_PE_KEY || k == DAG_X_PE_KEY {
                        buffers.insert(k, v);
                    } else {
                        params.insert(k, v);
                    }
                }
                let expected_bufs =
                    BTreeSet::from([DAG_EXOG_PE_KEY.to_owned(), DAG_X_PE_KEY.to_owned()]);
                check_exact_keys(&buffers, &expected_bufs, DAG_ID, "浮点缓冲")?;
                let exog_pe = require_f32(
                    &buffers,
                    DAG_EXOG_PE_KEY,
                    &[1, PE_MAX_LEN, cfg.d_model],
                    DAG_ID,
                )?;
                let x_pe = require_f32(
                    &buffers,
                    DAG_X_PE_KEY,
                    &[1, PE_MAX_LEN, cfg.d_model],
                    DAG_ID,
                )?;
                let model = Dag::from_named(cfg, &params)?;
                let model_bufs = model.f32_buffers()?;
                let expected_exog = model_bufs.get(DAG_EXOG_PE_KEY).ok_or_else(|| {
                    GraphLfWorldError::new(
                        GraphLfWorldErrorKind::Tensor,
                        DAG_EXOG_PE_KEY,
                        DAG_ID,
                        "缺少期望位置编码缓冲",
                    )
                })?;
                let expected_x = model_bufs.get(DAG_X_PE_KEY).ok_or_else(|| {
                    GraphLfWorldError::new(
                        GraphLfWorldErrorKind::Tensor,
                        DAG_X_PE_KEY,
                        DAG_ID,
                        "缺少期望位置编码缓冲",
                    )
                })?;
                verify_tensor_close(&exog_pe, expected_exog, PE_TOL, DAG_EXOG_PE_KEY, DAG_ID)?;
                verify_tensor_close(&x_pe, expected_x, PE_TOL, DAG_X_PE_KEY, DAG_ID)?;
                Ok(Self::Dag(model))
            }
            LFCOND_MAMBA_MOE_WORLD_ID => {
                let cfg = LFCondMambaMoEWorldConfig::from_json_checked(config)?;
                let mut params = NamedTensors::new();
                let mut buffers = NamedTensors::new();
                for (k, v) in f32_all {
                    if is_lfcond_mamba_f32_buffer_key(&k) {
                        buffers.insert(k, v);
                    } else {
                        params.insert(k, v);
                    }
                }
                Ok(Self::LFCondMambaMoEWorld(LFCondMambaMoEWorld::from_state(
                    cfg,
                    &params,
                    Some(&buffers),
                    Some(&i64_bufs),
                )?))
            }
            LFCOND_PATCHTST_WORLD_ID => {
                let cfg: LFCondPatchTSTWorldConfig = serde_json::from_value(config.clone())
                    .map_err(|_| cfg_err(LFCOND_PATCHTST_WORLD_ID))?;
                cfg.validate()?;
                let mut params = NamedTensors::new();
                let mut buffers = NamedTensors::new();
                for (k, v) in f32_all {
                    if matches!(
                        k.as_str(),
                        PATCHTST_BN_MEAN_KEY | PATCHTST_BN_VAR_KEY | PATCHTST_PE_KEY
                    ) {
                        buffers.insert(k, v);
                    } else {
                        params.insert(k, v);
                    }
                }
                let expected_bufs = BTreeSet::from([
                    PATCHTST_BN_MEAN_KEY.to_owned(),
                    PATCHTST_BN_VAR_KEY.to_owned(),
                    PATCHTST_PE_KEY.to_owned(),
                ]);
                check_exact_keys(
                    &buffers,
                    &expected_bufs,
                    LFCOND_PATCHTST_WORLD_ID,
                    "浮点缓冲",
                )?;
                let pe = require_f32(
                    &buffers,
                    PATCHTST_PE_KEY,
                    &[1, PE_MAX_LEN, cfg.d_model],
                    LFCOND_PATCHTST_WORLD_ID,
                )?;
                let expected_pe = its_nn::attention::sinusoidal_pe(PE_MAX_LEN, cfg.d_model)
                    .map_err(|_| {
                        GraphLfWorldError::new(
                            GraphLfWorldErrorKind::Tensor,
                            PATCHTST_PE_KEY,
                            LFCOND_PATCHTST_WORLD_ID,
                            "生成期望位置编码缓冲失败",
                        )
                    })?;
                verify_tensor_close(
                    &pe,
                    &expected_pe,
                    PE_TOL,
                    PATCHTST_PE_KEY,
                    LFCOND_PATCHTST_WORLD_ID,
                )?;
                Ok(Self::LFCondPatchTSTWorld(LFCondPatchTSTWorld::from_state(
                    cfg,
                    &params,
                    Some(&buffers),
                    Some(&i64_bufs),
                )?))
            }
            LFCOND_TIMEMIXER_WORLD_ID => {
                let cfg: LfCondTimeMixerWorldConfig = serde_json::from_value(config.clone())
                    .map_err(|_| cfg_err(LFCOND_TIMEMIXER_WORLD_ID))?;
                cfg.validate()?;
                reject_i64_buffers(&i64_bufs, LFCOND_TIMEMIXER_WORLD_ID)?;
                let param_keys = LfCondTimeMixerWorld::expected_param_keys(&cfg)?;
                let buf_keys = LfCondTimeMixerWorld::expected_buffer_keys(&cfg)?;
                let mut params = NamedTensors::new();
                let mut buffers = NamedTensors::new();
                for (k, v) in f32_all {
                    if param_keys.contains(&k) {
                        params.insert(k, v);
                    } else if buf_keys.contains(&k) {
                        buffers.insert(k, v);
                    } else {
                        return Err(GraphLfWorldError::new(
                            GraphLfWorldErrorKind::IncompatibleCheckpoint,
                            k,
                            LFCOND_TIMEMIXER_WORLD_ID,
                            "存在未登记的检查点键",
                        ));
                    }
                }
                Ok(Self::LfCondTimeMixerWorld(
                    LfCondTimeMixerWorld::from_named(cfg, &params, Some(&buffers))?,
                ))
            }
            FUTURE_CV_ADAPTER_TIMEMIXER_ID => {
                let cfg: FutureCvAdapterTimeMixerConfig = serde_json::from_value(config.clone())
                    .map_err(|_| cfg_err(FUTURE_CV_ADAPTER_TIMEMIXER_ID))?;
                cfg.validate(FUTURE_CV_ADAPTER_TIMEMIXER_ID)?;
                reject_i64_buffers(&i64_bufs, FUTURE_CV_ADAPTER_TIMEMIXER_ID)?;
                let param_keys = FutureCvAdapterTimeMixer::expected_param_keys(&cfg)?;
                let buf_keys = FutureCvAdapterTimeMixer::expected_buffer_keys(&cfg)?;
                let mut params = NamedTensors::new();
                let mut buffers = NamedTensors::new();
                for (k, v) in f32_all {
                    if param_keys.contains(&k) {
                        params.insert(k, v);
                    } else if buf_keys.contains(&k) {
                        buffers.insert(k, v);
                    } else {
                        return Err(GraphLfWorldError::new(
                            GraphLfWorldErrorKind::IncompatibleCheckpoint,
                            k,
                            FUTURE_CV_ADAPTER_TIMEMIXER_ID,
                            "存在未登记的检查点键",
                        ));
                    }
                }
                Ok(Self::FutureCvAdapterTimeMixer(
                    FutureCvAdapterTimeMixer::from_named(cfg, &params, Some(&buffers))?,
                ))
            }
            _ => Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "id",
                "graph_lf_world",
                "未知图预测或低频条件世界模型 ID",
            )),
        }
    }

    pub fn encode_safetensors(&self) -> Result<Vec<u8>, GraphLfWorldError> {
        let m = self.as_model();
        let f32_bufs = m.f32_buffers()?;
        let i64_bufs = m.i64_buffers();
        encode_graph_lf_world_safetensors(&m.named_parameters(), &f32_bufs, &i64_bufs)
    }

    pub fn save_inference(
        &self,
        directory: &Path,
        ctx: Option<&RunContext>,
    ) -> Result<(), GraphLfWorldError> {
        let m = self.as_model();
        if let Some(ctx) = ctx {
            ctx.check().map_err(GraphLfWorldError::from)?;
        }
        check_target_not_exists(directory, m.id())?;

        let raw_parent = directory
            .parent()
            .ok_or_else(|| invalid("directory", "缺少父目录"))?;
        let parent = if raw_parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            raw_parent
        };
        if !metadata(parent, "directory")
            .map_err(GraphLfWorldError::from)?
            .is_dir()
        {
            return Err(invalid("directory", "父目录不能是链接或非目录项").into());
        }
        let pkg_id = package_id(directory).map_err(GraphLfWorldError::from)?;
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
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::Io,
                "directory",
                m.id(),
                "创建临时推理包目录失败",
            )
        })?;
        let dir = temporary.path();

        let params = m.named_parameters();
        let f32_bufs = m.f32_buffers()?;
        let i64_bufs = m.i64_buffers();
        let weights_payload = params
            .iter()
            .chain(f32_bufs.iter())
            .fold(8usize, |acc, (k, t)| {
                acc.saturating_add(t.elem_count().saturating_mul(4))
                    .saturating_add(k.len().saturating_mul(2))
                    .saturating_add(128)
            })
            .saturating_add(i64_bufs.keys().fold(0usize, |acc, k| {
                acc.saturating_add(8)
                    .saturating_add(k.len().saturating_mul(2))
                    .saturating_add(128)
            }));
        let weights_est = weights_payload.saturating_mul(2);

        let cfg_val = m.config_json()?;
        let mut cfg_counter = ByteCounter(0);
        serde_json::to_writer(&mut cfg_counter, &cfg_val)
            .map_err(|_| GraphLfWorldError::from(invalid("structure", "结构 JSON 序列化失败")))?;
        let cfg_est = cfg_counter.0.saturating_mul(2).saturating_add(256);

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
                .map_err(GraphLfWorldError::from)?,
            ),
            None => None,
        };
        if let Some(ctx) = ctx {
            ctx.check().map_err(GraphLfWorldError::from)?;
        }

        let struct_bytes = serde_json::to_vec(&cfg_val)
            .map_err(|_| GraphLfWorldError::from(invalid("structure", "结构 JSON 序列化失败")))?;
        let structure =
            write_file(dir, "structure.json", &struct_bytes).map_err(GraphLfWorldError::from)?;
        let weights_bytes = encode_graph_lf_world_safetensors(&params, &f32_bufs, &i64_bufs)?;
        let weights = write_file(dir, "weights.safetensors", &weights_bytes)
            .map_err(GraphLfWorldError::from)?;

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
        let mut manifest_counter = ByteCounter(0);
        serde_json::to_writer(&mut manifest_counter, &manifest)
            .map_err(|_| GraphLfWorldError::from(invalid(MANIFEST, "清单 JSON 序列化失败")))?;
        let _manifest_permit = match ctx {
            Some(ctx) => Some(
                ctx.reserve(manifest_counter.0)
                    .map_err(GraphLfWorldError::from)?,
            ),
            None => None,
        };
        let manifest_bytes = serde_json::to_vec(&manifest)
            .map_err(|_| GraphLfWorldError::from(invalid(MANIFEST, "清单 JSON 序列化失败")))?;
        write_file(dir, MANIFEST, &manifest_bytes).map_err(GraphLfWorldError::from)?;
        checked_manifest(dir, &expected, ctx, None).map_err(GraphLfWorldError::from)?;

        check_target_not_exists(directory, m.id())?;
        fs::rename(dir, directory).map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::Io,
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
    ) -> Result<Self, GraphLfWorldError> {
        ctx.check().map_err(GraphLfWorldError::from)?;
        if !metadata(directory, "directory")
            .map_err(GraphLfWorldError::from)?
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
            .map_err(GraphLfWorldError::from)?;
        if manifest.package_id != package_id(directory).map_err(GraphLfWorldError::from)? {
            return Err(invalid("package_id", "包目录与发布标识不符").into());
        }
        let (struct_bytes, _struct_permit) =
            read_bytes(directory, &manifest.structure.0, ctx).map_err(GraphLfWorldError::from)?;
        let _struct_decode_permit = ctx
            .reserve(struct_bytes.len())
            .map_err(GraphLfWorldError::from)?;
        let Object(pkg_cfg): Object<Value> =
            serde_json::from_slice(&struct_bytes).map_err(|_| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    "structure",
                    "graph_lf_world",
                    "推理包结构 JSON 无效",
                )
            })?;
        drop(_struct_decode_permit);
        drop(_struct_permit);
        if &pkg_cfg != expected_config {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                "structure",
                "graph_lf_world",
                "推理包结构与期望配置不一致",
            ));
        }
        let weights_part = manifest
            .partitions
            .first()
            .ok_or_else(|| invalid("partitions", "缺少权重分区"))?;
        let (weight_bytes, _weight_permit) =
            read_bytes(directory, &weights_part.0.file.0, ctx).map_err(GraphLfWorldError::from)?;
        let _weight_decode_permit = ctx
            .reserve(weight_bytes.len().saturating_mul(2))
            .map_err(GraphLfWorldError::from)?;
        Self::decode_from_safetensors(expected_id, &pkg_cfg, &weight_bytes)
    }
}

fn check_target_not_exists(directory: &Path, origin: &str) -> Result<(), GraphLfWorldError> {
    match fs::symlink_metadata(directory) {
        Ok(_) => Err(invalid("directory", "不能覆盖已存在的包或链接").into()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(_) => Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::Io,
            "directory",
            origin,
            "检查目标包目录失败",
        )),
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
