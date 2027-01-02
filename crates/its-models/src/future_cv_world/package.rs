//! `4.0.1-cpu-9`（#26）FutureCV 条件世界模型族统一 `.safetensors` 编解码与版本化安全推理包。

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::Path;

use candle_core::{DType, Device, Tensor};
use its_core::{Error, MemoryPermit, Object, RunContext};
use safetensors::{Dtype, SafeTensors, View};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::future_cv::{FutureCvError, FutureCvErrorKind, Respond};
use crate::{
    Expected, FileSpec, MANIFEST, PackageKind, checked_manifest, invalid, metadata, open_file,
};

use super::cond_mamba_moe::{FutureCVCondMambaMoEWorld, FutureCVCondMambaMoEWorldConfig};
use super::direct_fusion::{Config as DirectFusionConfig, FutureCVDirectFusionWorldModel};
use super::inverted::{Config as InvertedConfig, FutureCVInvertedWorldModel};
use super::mamba_cross_attn::{
    FutureCVMambaCrossAttnOnly, FutureCVMambaCrossAttnOnlyConfig, MambaCrossAttnOutput,
};
use super::paper_aligned::{
    FutureCVPaperAlignedConfig, FutureCVPaperAlignedWorldModel,
    FutureCVPaperAlignedWorldModelConcatFusion, FutureCVPaperAlignedWorldModelOracleZeroed,
};
use super::{
    FUTURE_CV_COND_MAMBA_MOE_WORLD_ID, FUTURE_CV_DIRECT_FUSION_WORLD_MODEL_ID,
    FUTURE_CV_INVERTED_WORLD_MODEL_ID, FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID,
    FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID, FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID,
    FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID, FutureCvWorldError, FutureCvWorldErrorKind,
    FutureCvWorldModel, NamedTensors,
};

const ORIGIN: &str = "future_cv_world";

/// `#26` 唯一允许的整数缓冲键（仅归属开启 `enable_ood_head` 的 `FutureCVCondMambaMoEWorld`，精确形状 `[1]`）。
pub const OOD_SUPPORT_COUNT_KEY: &str = "ood_head.support_count";

/// `4.0.1-cpu-9`（#26）全部 7 个规范模型 ID。
pub const ALL_FUTURE_CV_WORLD_IDS: [&str; 7] = [
    FUTURE_CV_COND_MAMBA_MOE_WORLD_ID,
    FUTURE_CV_DIRECT_FUSION_WORLD_MODEL_ID,
    FUTURE_CV_INVERTED_WORLD_MODEL_ID,
    FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID,
    FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID,
    FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID,
    FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID,
];

/// 按白名单解析规范模型 ID；未知 ID 返回静态脱敏错误，不回显用户输入。
pub fn canonical_id_for(id: &str) -> Result<&'static str, FutureCvWorldError> {
    match id {
        FUTURE_CV_COND_MAMBA_MOE_WORLD_ID => Ok(FUTURE_CV_COND_MAMBA_MOE_WORLD_ID),
        FUTURE_CV_DIRECT_FUSION_WORLD_MODEL_ID => Ok(FUTURE_CV_DIRECT_FUSION_WORLD_MODEL_ID),
        FUTURE_CV_INVERTED_WORLD_MODEL_ID => Ok(FUTURE_CV_INVERTED_WORLD_MODEL_ID),
        FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID => Ok(FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID),
        FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID => Ok(FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID),
        FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID => Ok(FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID),
        FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID => Ok(FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID),
        _ => Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "id",
            ORIGIN,
            "未知 FutureCV 条件世界模型 ID",
        )),
    }
}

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

#[derive(Serialize)]
struct HeaderEntry<'a> {
    dtype: &'static str,
    shape: &'a [usize],
    data_offsets: [usize; 2],
}

fn measure_json_bytes(val: &Value, field: &str) -> Result<usize, FutureCvWorldError> {
    let mut counter = ByteCounter(0);
    serde_json::to_writer(&mut counter, val)
        .map_err(|_| FutureCvWorldError::from(invalid(field, "JSON 序列化长度测算失败")))?;
    Ok(counter.0)
}

/// 零数据拷贝测算 `.safetensors` 字节流精确大小（利用 `ByteCounter` 测算头部 JSON + 数据负载）。
fn measure_safetensors_bytes(
    params: &NamedTensors,
    f32_buffers: &NamedTensors,
    i64_buffers: &BTreeMap<String, i64>,
) -> Result<usize, FutureCvWorldError> {
    const OOD_SHAPE: [usize; 1] = [1];
    let mut header = BTreeMap::<&str, HeaderEntry<'_>>::new();
    let mut offset = 0usize;

    for (name, tensor) in params.iter().chain(f32_buffers.iter()) {
        if header.contains_key(name.as_str()) {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                name.clone(),
                "safetensors",
                "参数与缓冲区存在重复键",
            ));
        }
        let byte_len = tensor.elem_count().checked_mul(4).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                name.clone(),
                "safetensors",
                "F32 张量字节大小溢出",
            )
        })?;
        let end = offset.checked_add(byte_len).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                name.clone(),
                "safetensors",
                "safetensors 数据偏移溢出",
            )
        })?;
        header.insert(
            name.as_str(),
            HeaderEntry {
                dtype: "F32",
                shape: tensor.dims(),
                data_offsets: [offset, end],
            },
        );
        offset = end;
    }

    for name in i64_buffers.keys() {
        if name != OOD_SUPPORT_COUNT_KEY {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                name.clone(),
                "safetensors",
                "仅允许白名单整数缓冲区",
            ));
        }
        if header.contains_key(name.as_str()) {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                name.clone(),
                "safetensors",
                "整数缓冲区与浮点张量键冲突",
            ));
        }
        let end = offset.checked_add(8).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                name.clone(),
                "safetensors",
                "safetensors 数据偏移溢出",
            )
        })?;
        header.insert(
            name.as_str(),
            HeaderEntry {
                dtype: "I64",
                shape: &OOD_SHAPE,
                data_offsets: [offset, end],
            },
        );
        offset = end;
    }

    let mut header_counter = ByteCounter(0);
    serde_json::to_writer(&mut header_counter, &header).map_err(|_| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::IncompatibleCheckpoint,
            "weights",
            "safetensors",
            "safetensors 头部长度测算失败",
        )
    })?;
    let padded_header = header_counter
        .0
        .checked_add(7)
        .map(|n| n & !7)
        .ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                "weights",
                "safetensors",
                "safetensors 头部长度溢出",
            )
        })?;
    8usize
        .checked_add(padded_header)
        .and_then(|n| n.checked_add(offset))
        .ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                "weights",
                "safetensors",
                "safetensors 总长度溢出",
            )
        })
}

/// 将有限 `F32` 参数/缓冲区与白名单 `I64` 缓冲（仅 `ood_head.support_count` 形状 `[1]`）编码为 `.safetensors` 字节流。
pub fn encode_future_cv_world_safetensors(
    params: &NamedTensors,
    f32_buffers: &NamedTensors,
    i64_buffers: &BTreeMap<String, i64>,
) -> Result<Vec<u8>, FutureCvWorldError> {
    let mut entries = BTreeMap::<String, RawTensor>::new();
    for (name, tensor) in params.iter().chain(f32_buffers.iter()) {
        if entries.contains_key(name) {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                name.clone(),
                "safetensors",
                "参数与缓冲区存在重复键",
            ));
        }
        if tensor.dtype() != DType::F32 || !tensor.device().is_cpu() {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::Tensor,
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
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::Tensor,
                    name.clone(),
                    "safetensors",
                    "张量序列化读取失败",
                )
            })?;
        let byte_len = flat.len().checked_mul(4).ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                name.clone(),
                "safetensors",
                "浮点张量字节长度溢出",
            )
        })?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(byte_len).map_err(|_| {
            FutureCvWorldError::from(Error::new(
                "resource_exhausted",
                name.clone(),
                "safetensors",
                "无法分配张量编码缓冲区",
            ))
        })?;
        for v in flat {
            if !v.is_finite() {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::Tensor,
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
        if name != OOD_SUPPORT_COUNT_KEY {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                name.clone(),
                "safetensors",
                "仅允许白名单整数缓冲区",
            ));
        }
        if entries.contains_key(name) {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                name.clone(),
                "safetensors",
                "整数缓冲区与浮点张量键冲突",
            ));
        }
        entries.insert(
            name.clone(),
            RawTensor {
                dtype: Dtype::I64,
                shape: vec![1],
                data: value.to_le_bytes().to_vec(),
            },
        );
    }
    safetensors::tensor::serialize(entries.iter().map(|(k, v)| (k.as_str(), v)), None).map_err(
        |_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                "weights",
                "safetensors",
                "safetensors 序列化失败",
            )
        },
    )
}

/// 从 `.safetensors` 字节流严格解码全部有限 `F32` 张量与白名单 `I64` 缓冲（仅允许 `ood_head.support_count` 精确形状 `[1]`）。
pub fn decode_future_cv_world_safetensors(
    bytes: &[u8],
) -> Result<(NamedTensors, BTreeMap<String, i64>), FutureCvWorldError> {
    let tensors = SafeTensors::deserialize(bytes).map_err(|_| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::IncompatibleCheckpoint,
            "weights",
            "safetensors",
            "safetensors 解析失败",
        )
    })?;
    let mut f32_out = NamedTensors::new();
    let mut i64_out = BTreeMap::new();
    for name in tensors.names() {
        if f32_out.contains_key(name) || i64_out.contains_key(name) {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                name,
                "safetensors",
                "检测到重复张量键",
            ));
        }
        let view = tensors.tensor(name).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                name,
                "safetensors",
                "读取张量视图失败",
            )
        })?;
        match view.dtype() {
            Dtype::F32 => {
                let raw = view.data();
                if !raw.len().is_multiple_of(4) {
                    return Err(FutureCvWorldError::new(
                        FutureCvWorldErrorKind::IncompatibleCheckpoint,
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
                        FutureCvWorldError::new(
                            FutureCvWorldErrorKind::IncompatibleCheckpoint,
                            name,
                            "safetensors",
                            "F32 张量形状元素计数溢出",
                        )
                    })?;
                if expected_elems != raw.len() / 4 {
                    return Err(FutureCvWorldError::new(
                        FutureCvWorldErrorKind::IncompatibleCheckpoint,
                        name,
                        "safetensors",
                        "F32 张量形状与字节长度不匹配",
                    ));
                }
                let mut vals = Vec::new();
                vals.try_reserve_exact(expected_elems).map_err(|_| {
                    FutureCvWorldError::from(Error::new(
                        "resource_exhausted",
                        name,
                        "safetensors",
                        "无法分配张量解码缓冲区",
                    ))
                })?;
                for chunk in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if !v.is_finite() {
                        return Err(FutureCvWorldError::new(
                            FutureCvWorldErrorKind::IncompatibleCheckpoint,
                            name,
                            "safetensors",
                            "F32 张量包含非有限值",
                        ));
                    }
                    vals.push(v);
                }
                let tensor = Tensor::from_vec(vals, view.shape(), &Device::Cpu).map_err(|_| {
                    FutureCvWorldError::new(
                        FutureCvWorldErrorKind::Tensor,
                        name,
                        "safetensors",
                        "F32 张量重建失败",
                    )
                })?;
                f32_out.insert(name.to_owned(), tensor);
            }
            Dtype::I64 => {
                let raw = view.data();
                if name != OOD_SUPPORT_COUNT_KEY || raw.len() != 8 || view.shape() != [1] {
                    return Err(FutureCvWorldError::new(
                        FutureCvWorldErrorKind::IncompatibleCheckpoint,
                        name,
                        "safetensors",
                        "I64 缓冲键或形状不符合白名单契约",
                    ));
                }
                let val = i64::from_le_bytes([
                    raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                ]);
                i64_out.insert(name.to_owned(), val);
            }
            _ => {
                return Err(FutureCvWorldError::new(
                    FutureCvWorldErrorKind::IncompatibleCheckpoint,
                    name,
                    "safetensors",
                    "仅支持 F32 与白名单 I64 张量",
                ));
            }
        }
    }
    Ok((f32_out, i64_out))
}

fn reject_i64_buffers(
    i64_bufs: &BTreeMap<String, i64>,
    origin: &str,
) -> Result<(), FutureCvWorldError> {
    if let Some(key) = i64_bufs.keys().next() {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::IncompatibleCheckpoint,
            key.clone(),
            origin,
            "该模型不包含整数缓冲区",
        ));
    }
    Ok(())
}

fn split_f32_strict(
    f32_all: NamedTensors,
    param_keys: &BTreeSet<String>,
    buf_keys: &BTreeSet<String>,
    origin: &str,
) -> Result<(NamedTensors, NamedTensors), FutureCvWorldError> {
    let mut params = NamedTensors::new();
    let mut buffers = NamedTensors::new();
    for (k, v) in f32_all {
        if param_keys.contains(&k) {
            params.insert(k, v);
        } else if buf_keys.contains(&k) {
            buffers.insert(k, v);
        } else {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                k,
                origin,
                "存在未登记的检查点键",
            ));
        }
    }
    Ok((params, buffers))
}

/// 统一前向输出结构体，便于 `its-python/src/cpu9.rs` 等调用方直接消费。
#[derive(Clone, Debug)]
pub struct AnyFutureCvWorldOutput {
    pub y_main: Tensor,
    pub y_quality: Option<Tensor>,
}

/// 覆盖 `4.0.1-cpu-9`（#26）全部 7 个规范 ID 的统一模型枚举句柄。
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum AnyFutureCvWorldModel {
    FutureCVCondMambaMoEWorld(FutureCVCondMambaMoEWorld),
    FutureCVDirectFusionWorldModel(FutureCVDirectFusionWorldModel),
    FutureCVInvertedWorldModel(FutureCVInvertedWorldModel),
    FutureCVMambaCrossAttnOnly(FutureCVMambaCrossAttnOnly),
    FutureCVPaperAlignedWorldModel(FutureCVPaperAlignedWorldModel),
    FutureCVPaperAlignedWorldModelConcatFusion(FutureCVPaperAlignedWorldModelConcatFusion),
    FutureCVPaperAlignedWorldModelOracleZeroed(FutureCVPaperAlignedWorldModelOracleZeroed),
}

/// 按规范模型 ID 与 JSON 配置从 `.safetensors` 字节流严格解码任一 #26 模型。
pub fn decode_from_safetensors(
    id: &str,
    config_json: &Value,
    bytes: &[u8],
) -> Result<AnyFutureCvWorldModel, FutureCvWorldError> {
    AnyFutureCvWorldModel::decode_from_safetensors(id, config_json, bytes)
}

impl AnyFutureCvWorldModel {
    pub fn as_model(&self) -> &dyn FutureCvWorldModel {
        match self {
            Self::FutureCVCondMambaMoEWorld(m) => m,
            Self::FutureCVDirectFusionWorldModel(m) => m,
            Self::FutureCVInvertedWorldModel(m) => m,
            Self::FutureCVMambaCrossAttnOnly(m) => m,
            Self::FutureCVPaperAlignedWorldModel(m) => m,
            Self::FutureCVPaperAlignedWorldModelConcatFusion(m) => m,
            Self::FutureCVPaperAlignedWorldModelOracleZeroed(m) => m,
        }
    }

    pub fn id(&self) -> &'static str {
        self.as_model().id()
    }

    pub fn task(&self) -> &str {
        self.as_model().task()
    }

    pub fn input_channels(&self) -> usize {
        match self {
            Self::FutureCVCondMambaMoEWorld(m) => m.config.n_hist_features,
            Self::FutureCVDirectFusionWorldModel(m) => m.input_channels(),
            Self::FutureCVInvertedWorldModel(m) => m.input_channels(),
            Self::FutureCVMambaCrossAttnOnly(m) => m.config.n_hist_features,
            Self::FutureCVPaperAlignedWorldModel(m) => m.config.n_hist_features,
            Self::FutureCVPaperAlignedWorldModelConcatFusion(m) => m.inner.config.n_hist_features,
            Self::FutureCVPaperAlignedWorldModelOracleZeroed(m) => m.inner.config.n_hist_features,
        }
    }

    pub fn config_json(&self) -> Result<Value, FutureCvWorldError> {
        self.as_model().config_json()
    }

    pub fn weights_sha256(&self) -> Result<String, FutureCvWorldError> {
        self.as_model().weights_sha256()
    }

    pub fn named_parameters(&self) -> NamedTensors {
        self.as_model().named_parameters()
    }

    pub fn f32_buffers(&self) -> Result<NamedTensors, FutureCvWorldError> {
        self.as_model().f32_buffers()
    }

    pub fn i64_buffers(&self) -> BTreeMap<String, i64> {
        self.as_model().i64_buffers()
    }

    pub fn respond_eligible(&self) -> bool {
        match self {
            Self::FutureCVCondMambaMoEWorld(m) => m.can_respond(),
            Self::FutureCVDirectFusionWorldModel(m) => m.can_respond(),
            Self::FutureCVInvertedWorldModel(m) => m.can_respond(),
            Self::FutureCVMambaCrossAttnOnly(m) => m.can_respond(),
            Self::FutureCVPaperAlignedWorldModel(m) => m.can_respond(),
            Self::FutureCVPaperAlignedWorldModelConcatFusion(m) => m.can_respond(),
            Self::FutureCVPaperAlignedWorldModelOracleZeroed(m) => m.can_respond(),
        }
    }

    pub fn require_respond(&self) -> Result<&dyn Respond, FutureCvError> {
        match self {
            Self::FutureCVCondMambaMoEWorld(m) => m.require_respond(),
            Self::FutureCVDirectFusionWorldModel(m) => Ok(m),
            Self::FutureCVInvertedWorldModel(m) => Ok(m),
            Self::FutureCVMambaCrossAttnOnly(m) => m.require_respond(),
            Self::FutureCVPaperAlignedWorldModel(m) => m.require_respond(),
            Self::FutureCVPaperAlignedWorldModelConcatFusion(m) => m.require_respond(),
            Self::FutureCVPaperAlignedWorldModelOracleZeroed(m) => match m.require_respond() {
                Err(err) => Err(err),
                Ok(()) => Err(FutureCvError::new(
                    FutureCvErrorKind::UnsupportedCapability,
                    "Respond",
                    FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID,
                    "OracleZeroed 负对照模型屏蔽 future_cv 通道，禁止声明 Respond",
                )),
            },
        }
    }

    pub fn forward(
        &self,
        x_hist: &Tensor,
        quality_ctx: &Tensor,
        future_cv: &Tensor,
        y_baseline: Option<&Tensor>,
        y_history: Option<&Tensor>,
    ) -> Result<AnyFutureCvWorldOutput, FutureCvWorldError> {
        match self {
            Self::FutureCVCondMambaMoEWorld(m) => {
                let out = m.forward(x_hist, quality_ctx, future_cv, y_baseline, y_history)?;
                Ok(AnyFutureCvWorldOutput {
                    y_main: out.y_main,
                    y_quality: Some(out.y_quality),
                })
            }
            Self::FutureCVDirectFusionWorldModel(m) => {
                let out = m.forward(x_hist, quality_ctx, future_cv, y_baseline, y_history)?;
                Ok(AnyFutureCvWorldOutput {
                    y_main: out.y_main,
                    y_quality: Some(out.y_fcao_alias),
                })
            }
            Self::FutureCVInvertedWorldModel(m) => {
                let out = m.forward(x_hist, quality_ctx, future_cv, y_baseline, y_history)?;
                Ok(AnyFutureCvWorldOutput {
                    y_main: out.y_main,
                    y_quality: Some(out.y_fcao_alias),
                })
            }
            Self::FutureCVMambaCrossAttnOnly(m) => {
                let out = m.forward(x_hist, quality_ctx, future_cv, y_baseline, y_history)?;
                match out {
                    MambaCrossAttnOutput::ProcessOnly { y_main, .. } => {
                        Ok(AnyFutureCvWorldOutput {
                            y_main,
                            y_quality: None,
                        })
                    }
                    MambaCrossAttnOutput::Joint {
                        y_main, y_quality, ..
                    } => Ok(AnyFutureCvWorldOutput {
                        y_main,
                        y_quality: Some(y_quality),
                    }),
                }
            }
            Self::FutureCVPaperAlignedWorldModel(m) => {
                let out = m.forward(x_hist, quality_ctx, future_cv, y_baseline, y_history)?;
                Ok(AnyFutureCvWorldOutput {
                    y_main: out.y_main,
                    y_quality: Some(out.y_fcao),
                })
            }
            Self::FutureCVPaperAlignedWorldModelConcatFusion(m) => {
                let out = m.forward(x_hist, quality_ctx, future_cv, y_baseline, y_history)?;
                Ok(AnyFutureCvWorldOutput {
                    y_main: out.y_main,
                    y_quality: Some(out.y_fcao),
                })
            }
            Self::FutureCVPaperAlignedWorldModelOracleZeroed(m) => {
                let out = m.forward(x_hist, quality_ctx, future_cv, y_baseline, y_history)?;
                Ok(AnyFutureCvWorldOutput {
                    y_main: out.y_main,
                    y_quality: Some(out.y_fcao),
                })
            }
        }
    }

    pub fn decode_from_safetensors(
        id: &str,
        config_json: &Value,
        bytes: &[u8],
    ) -> Result<Self, FutureCvWorldError> {
        let canonical = canonical_id_for(id)?;
        if !config_json.is_object() {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "config",
                canonical,
                "模型配置须为 JSON 对象",
            ));
        }
        let (f32_all, i64_bufs) = decode_future_cv_world_safetensors(bytes)?;
        let cfg_err = |origin: &'static str| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "config",
                origin,
                "模型配置解码失败",
            )
        };
        match canonical {
            FUTURE_CV_COND_MAMBA_MOE_WORLD_ID => {
                let cfg = FutureCVCondMambaMoEWorldConfig::from_json_checked(config_json)?;
                let param_keys = FutureCVCondMambaMoEWorld::expected_param_keys(&cfg)?;
                let buf_keys = FutureCVCondMambaMoEWorld::expected_f32_buffer_keys(&cfg);
                let (params, f32_bufs) = split_f32_strict(
                    f32_all,
                    &param_keys,
                    &buf_keys,
                    FUTURE_CV_COND_MAMBA_MOE_WORLD_ID,
                )?;
                Ok(Self::FutureCVCondMambaMoEWorld(
                    FutureCVCondMambaMoEWorld::from_named_and_buffers(
                        cfg,
                        &params,
                        Some(&f32_bufs),
                        Some(&i64_bufs),
                    )?,
                ))
            }
            FUTURE_CV_DIRECT_FUSION_WORLD_MODEL_ID => {
                let cfg: DirectFusionConfig = serde_json::from_value(config_json.clone())
                    .map_err(|_| cfg_err(FUTURE_CV_DIRECT_FUSION_WORLD_MODEL_ID))?;
                cfg.validate()?;
                reject_i64_buffers(&i64_bufs, FUTURE_CV_DIRECT_FUSION_WORLD_MODEL_ID)?;
                let empty_bufs = NamedTensors::new();
                Ok(Self::FutureCVDirectFusionWorldModel(
                    FutureCVDirectFusionWorldModel::from_named_and_buffers(
                        cfg,
                        &f32_all,
                        &empty_bufs,
                    )?,
                ))
            }
            FUTURE_CV_INVERTED_WORLD_MODEL_ID => {
                let cfg: InvertedConfig = serde_json::from_value(config_json.clone())
                    .map_err(|_| cfg_err(FUTURE_CV_INVERTED_WORLD_MODEL_ID))?;
                cfg.validate()?;
                reject_i64_buffers(&i64_bufs, FUTURE_CV_INVERTED_WORLD_MODEL_ID)?;
                let param_keys = FutureCVInvertedWorldModel::expected_param_keys(&cfg)?;
                let buf_keys = FutureCVInvertedWorldModel::expected_f32_buffer_keys(&cfg)?;
                let (params, buffers) = split_f32_strict(
                    f32_all,
                    &param_keys,
                    &buf_keys,
                    FUTURE_CV_INVERTED_WORLD_MODEL_ID,
                )?;
                Ok(Self::FutureCVInvertedWorldModel(
                    FutureCVInvertedWorldModel::from_named_and_buffers(cfg, &params, &buffers)?,
                ))
            }
            FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID => {
                let cfg = FutureCVMambaCrossAttnOnlyConfig::from_json_checked(config_json)?;
                reject_i64_buffers(&i64_bufs, FUTURE_CV_MAMBA_CROSS_ATTN_ONLY_ID)?;
                let buf_keys = FutureCVMambaCrossAttnOnly::expected_buffer_keys();
                let mut params = NamedTensors::new();
                let mut buffers = NamedTensors::new();
                for (k, v) in f32_all {
                    if buf_keys.contains(&k) {
                        buffers.insert(k, v);
                    } else {
                        params.insert(k, v);
                    }
                }
                Ok(Self::FutureCVMambaCrossAttnOnly(
                    FutureCVMambaCrossAttnOnly::from_named_and_buffers(
                        cfg,
                        &params,
                        Some(&buffers),
                    )?,
                ))
            }
            FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID => {
                let cfg = FutureCVPaperAlignedConfig::from_json_checked(
                    config_json,
                    FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID,
                )?;
                reject_i64_buffers(&i64_bufs, FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID)?;
                let param_keys = FutureCVPaperAlignedWorldModel::expected_param_keys(&cfg)?;
                let buf_keys = FutureCVPaperAlignedWorldModel::expected_buffer_keys();
                let (params, buffers) = split_f32_strict(
                    f32_all,
                    &param_keys,
                    &buf_keys,
                    FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID,
                )?;
                Ok(Self::FutureCVPaperAlignedWorldModel(
                    FutureCVPaperAlignedWorldModel::from_named_and_buffers(
                        cfg,
                        &params,
                        Some(&buffers),
                    )?,
                ))
            }
            FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID => {
                let cfg = FutureCVPaperAlignedConfig::from_json_checked(
                    config_json,
                    FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID,
                )?;
                reject_i64_buffers(&i64_bufs, FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID)?;
                let param_keys =
                    FutureCVPaperAlignedWorldModelConcatFusion::expected_param_keys(&cfg)?;
                let buf_keys = FutureCVPaperAlignedWorldModelConcatFusion::expected_buffer_keys();
                let (params, buffers) = split_f32_strict(
                    f32_all,
                    &param_keys,
                    &buf_keys,
                    FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID,
                )?;
                Ok(Self::FutureCVPaperAlignedWorldModelConcatFusion(
                    FutureCVPaperAlignedWorldModelConcatFusion::from_named_and_buffers(
                        cfg,
                        &params,
                        Some(&buffers),
                    )?,
                ))
            }
            FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID => {
                let cfg = FutureCVPaperAlignedConfig::from_json_checked(
                    config_json,
                    FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID,
                )?;
                reject_i64_buffers(&i64_bufs, FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID)?;
                let param_keys =
                    FutureCVPaperAlignedWorldModelOracleZeroed::expected_param_keys(&cfg)?;
                let buf_keys = FutureCVPaperAlignedWorldModelOracleZeroed::expected_buffer_keys();
                let (params, buffers) = split_f32_strict(
                    f32_all,
                    &param_keys,
                    &buf_keys,
                    FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID,
                )?;
                Ok(Self::FutureCVPaperAlignedWorldModelOracleZeroed(
                    FutureCVPaperAlignedWorldModelOracleZeroed::from_named_and_buffers(
                        cfg,
                        &params,
                        Some(&buffers),
                    )?,
                ))
            }
            _ => Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::InvalidConfig,
                "id",
                ORIGIN,
                "未知 FutureCV 条件世界模型 ID",
            )),
        }
    }

    pub fn encode_safetensors(&self) -> Result<Vec<u8>, FutureCvWorldError> {
        let f32_bufs = self.f32_buffers()?;
        let i64_bufs = self.i64_buffers();
        encode_future_cv_world_safetensors(&self.named_parameters(), &f32_bufs, &i64_bufs)
    }

    /// 安全保存版本化推理包（`manifest.json` + `structure.json` + `weights.safetensors`）。
    pub fn save_package(
        &self,
        directory: &Path,
        ctx: &RunContext,
    ) -> Result<(), FutureCvWorldError> {
        self.save_inference(directory, Some(ctx))
    }

    /// 安全保存版本化推理包（支持可选 `RunContext`，与 `graph_lf_world` 接口对称）。
    pub fn save_inference(
        &self,
        directory: &Path,
        ctx: Option<&RunContext>,
    ) -> Result<(), FutureCvWorldError> {
        if let Some(ctx) = ctx {
            ctx.check().map_err(FutureCvWorldError::from)?;
        }
        check_target_not_exists(directory, self.id())?;

        let raw_parent = directory
            .parent()
            .ok_or_else(|| invalid("directory", "缺少父目录"))?;
        let parent = if raw_parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            raw_parent
        };
        if !metadata(parent, "directory")
            .map_err(FutureCvWorldError::from)?
            .is_dir()
        {
            return Err(invalid("directory", "父目录不能是链接或非目录项").into());
        }
        let pkg_id = package_id(directory).map_err(FutureCvWorldError::from)?;
        let cols: Vec<String> = (0..self.input_channels())
            .map(|i| format!("ch_{i}"))
            .collect();
        let partitions = vec!["weights".to_owned()];
        let expected = Expected {
            id: self.id(),
            task: self.task(),
            implementation_version: "1",
            kind: PackageKind::Inference,
            columns: &cols,
            transforms: &[],
            partitions: &partitions,
        };

        let params = self.named_parameters();
        let f32_bufs = self.f32_buffers()?;
        let i64_bufs = self.i64_buffers();
        let weights_exact = measure_safetensors_bytes(&params, &f32_bufs, &i64_bufs)?;
        let weights_est = weights_exact.saturating_mul(2);

        let cfg_val = self.config_json()?;
        let cfg_exact = measure_json_bytes(&cfg_val, "structure")?;
        let cfg_est = cfg_exact.saturating_mul(2).saturating_add(256);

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
                .map_err(FutureCvWorldError::from)?,
            ),
            None => None,
        };
        if let Some(ctx) = ctx {
            ctx.check().map_err(FutureCvWorldError::from)?;
        }

        let temporary = tempfile::tempdir_in(parent).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::Io,
                "directory",
                self.id(),
                "创建临时推理包目录失败",
            )
        })?;
        let dir = temporary.path();

        let struct_bytes = serde_json::to_vec(&cfg_val)
            .map_err(|_| FutureCvWorldError::from(invalid("structure", "结构 JSON 序列化失败")))?;
        let structure =
            write_file(dir, "structure.json", &struct_bytes).map_err(FutureCvWorldError::from)?;
        if let Some(ctx) = ctx {
            ctx.check().map_err(FutureCvWorldError::from)?;
        }

        let weights_bytes = encode_future_cv_world_safetensors(&params, &f32_bufs, &i64_bufs)?;
        let weights = write_file(dir, "weights.safetensors", &weights_bytes)
            .map_err(FutureCvWorldError::from)?;

        let manifest = json!({
            "schema_version": 1,
            "package_id": pkg_id,
            "kind": "inference",
            "id": self.id(),
            "task": self.task(),
            "implementation_version": "1",
            "structure_version": 1,
            "columns": cols,
            "structure": structure,
            "transforms": [],
            "partitions": [{ "name": "weights", "file": weights }],
        });
        let manifest_exact = measure_json_bytes(&manifest, MANIFEST)?;
        let _manifest_permit = match ctx {
            Some(ctx) => Some(
                ctx.reserve(manifest_exact)
                    .map_err(FutureCvWorldError::from)?,
            ),
            None => None,
        };
        let manifest_bytes = serde_json::to_vec(&manifest)
            .map_err(|_| FutureCvWorldError::from(invalid(MANIFEST, "清单 JSON 序列化失败")))?;
        write_file(dir, MANIFEST, &manifest_bytes).map_err(FutureCvWorldError::from)?;
        checked_manifest(dir, &expected, ctx, None).map_err(FutureCvWorldError::from)?;

        if let Some(ctx) = ctx {
            ctx.check().map_err(FutureCvWorldError::from)?;
        }
        check_target_not_exists(directory, self.id())?;
        fs::rename(dir, directory).map_err(|_| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::Io,
                "directory",
                self.id(),
                "提交推理包目录失败",
            )
        })?;
        if let Some(ctx) = ctx {
            ctx.check().map_err(FutureCvWorldError::from)?;
        }
        Ok(())
    }

    /// 按白名单身份与全包完整性校验安全加载版本化推理包。
    pub fn load_package(directory: &Path, ctx: &RunContext) -> Result<Self, FutureCvWorldError> {
        ctx.check().map_err(FutureCvWorldError::from)?;
        if !metadata(directory, "directory")
            .map_err(FutureCvWorldError::from)?
            .is_dir()
        {
            return Err(invalid("directory", "包目录不能是链接或非目录项").into());
        }
        let (canonical_id, task, cols) = peek_manifest_identity(directory, ctx)?;
        let partitions = vec!["weights".to_owned()];
        let expected = Expected {
            id: canonical_id,
            task: &task,
            implementation_version: "1",
            kind: PackageKind::Inference,
            columns: &cols,
            transforms: &[],
            partitions: &partitions,
        };
        let (manifest, _manifest_permit) = checked_manifest(directory, &expected, Some(ctx), None)
            .map_err(FutureCvWorldError::from)?;
        if manifest.package_id != package_id(directory).map_err(FutureCvWorldError::from)? {
            return Err(invalid("package_id", "包目录与发布标识不符").into());
        }
        let (struct_bytes, _struct_permit) =
            read_bytes(directory, &manifest.structure.0, ctx).map_err(FutureCvWorldError::from)?;
        let _struct_decode_permit = ctx
            .reserve(struct_bytes.len())
            .map_err(FutureCvWorldError::from)?;
        let Object(pkg_cfg): Object<Value> =
            serde_json::from_slice(&struct_bytes).map_err(|_| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::IncompatibleCheckpoint,
                    "structure",
                    ORIGIN,
                    "推理包结构 JSON 无效",
                )
            })?;
        drop(_struct_decode_permit);
        drop(_struct_permit);

        let weights_part = manifest
            .partitions
            .first()
            .ok_or_else(|| invalid("partitions", "缺少权重分区"))?;
        let (weight_bytes, _weight_permit) =
            read_bytes(directory, &weights_part.0.file.0, ctx).map_err(FutureCvWorldError::from)?;
        let _weight_decode_permit = ctx
            .reserve(weight_bytes.len().saturating_mul(2))
            .map_err(FutureCvWorldError::from)?;
        ctx.check().map_err(FutureCvWorldError::from)?;
        let model = Self::decode_from_safetensors(canonical_id, &pkg_cfg, &weight_bytes)?;
        if model.task() != manifest.task {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                "task",
                canonical_id,
                "推理包清单任务与模型配置不一致",
            ));
        }
        if model.input_channels() != manifest.columns.len() {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                "columns",
                canonical_id,
                "推理包清单输入通道数与模型配置不一致",
            ));
        }
        ctx.check().map_err(FutureCvWorldError::from)?;
        Ok(model)
    }

    /// 按调用方钉死的期望 ID/任务/配置/通道数安全加载版本化推理包。
    pub fn load_inference(
        directory: &Path,
        expected_id: &str,
        expected_task: &str,
        expected_config: &Value,
        expected_channels: usize,
        ctx: &RunContext,
    ) -> Result<Self, FutureCvWorldError> {
        ctx.check().map_err(FutureCvWorldError::from)?;
        let canonical_id = canonical_id_for(expected_id)?;
        if !metadata(directory, "directory")
            .map_err(FutureCvWorldError::from)?
            .is_dir()
        {
            return Err(invalid("directory", "包目录不能是链接或非目录项").into());
        }
        let cols: Vec<String> = (0..expected_channels).map(|i| format!("ch_{i}")).collect();
        let partitions = vec!["weights".to_owned()];
        let expected = Expected {
            id: canonical_id,
            task: expected_task,
            implementation_version: "1",
            kind: PackageKind::Inference,
            columns: &cols,
            transforms: &[],
            partitions: &partitions,
        };
        let (manifest, _permit) = checked_manifest(directory, &expected, Some(ctx), None)
            .map_err(FutureCvWorldError::from)?;
        if manifest.package_id != package_id(directory).map_err(FutureCvWorldError::from)? {
            return Err(invalid("package_id", "包目录与发布标识不符").into());
        }
        let (struct_bytes, _struct_permit) =
            read_bytes(directory, &manifest.structure.0, ctx).map_err(FutureCvWorldError::from)?;
        let _struct_decode_permit = ctx
            .reserve(struct_bytes.len())
            .map_err(FutureCvWorldError::from)?;
        let Object(pkg_cfg): Object<Value> =
            serde_json::from_slice(&struct_bytes).map_err(|_| {
                FutureCvWorldError::new(
                    FutureCvWorldErrorKind::IncompatibleCheckpoint,
                    "structure",
                    ORIGIN,
                    "推理包结构 JSON 无效",
                )
            })?;
        drop(_struct_decode_permit);
        drop(_struct_permit);
        if &pkg_cfg != expected_config {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                "structure",
                ORIGIN,
                "推理包结构与期望配置不一致",
            ));
        }
        let weights_part = manifest
            .partitions
            .first()
            .ok_or_else(|| invalid("partitions", "缺少权重分区"))?;
        let (weight_bytes, _weight_permit) =
            read_bytes(directory, &weights_part.0.file.0, ctx).map_err(FutureCvWorldError::from)?;
        let _weight_decode_permit = ctx
            .reserve(weight_bytes.len().saturating_mul(2))
            .map_err(FutureCvWorldError::from)?;
        ctx.check().map_err(FutureCvWorldError::from)?;
        let model = Self::decode_from_safetensors(canonical_id, &pkg_cfg, &weight_bytes)?;
        if model.task() != expected_task || model.input_channels() != expected_channels {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::IncompatibleCheckpoint,
                "structure",
                canonical_id,
                "推理包模型元信息与期望契约不一致",
            ));
        }
        ctx.check().map_err(FutureCvWorldError::from)?;
        Ok(model)
    }
}

#[derive(Deserialize)]
struct ManifestPeek {
    id: String,
    task: String,
    columns: Vec<String>,
}

fn peek_manifest_identity(
    directory: &Path,
    ctx: &RunContext,
) -> Result<(&'static str, String, Vec<String>), FutureCvWorldError> {
    ctx.check().map_err(FutureCvWorldError::from)?;
    let path = directory.join(MANIFEST);
    let file = open_file(&path, MANIFEST).map_err(FutureCvWorldError::from)?;
    let len = file
        .metadata()
        .map_err(|_| FutureCvWorldError::from(invalid(MANIFEST, "读取清单元数据失败")))?
        .len();
    let reserve_bytes = usize::try_from(len)
        .ok()
        .and_then(|n| n.checked_mul(2 * std::mem::size_of::<String>()))
        .and_then(|n| n.checked_add(8192))
        .ok_or_else(|| FutureCvWorldError::from(invalid(MANIFEST, "清单大小溢出")))?;
    let _permit = ctx
        .reserve(reserve_bytes)
        .map_err(FutureCvWorldError::from)?;
    let limit = len
        .checked_add(1)
        .ok_or_else(|| FutureCvWorldError::from(invalid(MANIFEST, "清单大小溢出")))?;
    let mut reader = BufReader::with_capacity(8192, file.take(limit));
    let mut de = serde_json::Deserializer::from_reader(&mut reader);
    let Object(peek): Object<ManifestPeek> = serde::Deserialize::deserialize(&mut de)
        .map_err(|_| FutureCvWorldError::from(invalid(MANIFEST, "清单 JSON 格式或核心字段无效")))?;
    de.end()
        .map_err(|_| FutureCvWorldError::from(invalid(MANIFEST, "清单末尾存在多余内容")))?;
    if reader.into_inner().limit() != 1 {
        return Err(invalid(MANIFEST, "读取期间清单长度改变").into());
    }
    let canonical_id = canonical_id_for(&peek.id)?;
    if !matches!(
        peek.task.as_str(),
        "long_term_forecast" | "short_term_forecast"
    ) {
        return Err(invalid("task", "推理包任务类型不受支持").into());
    }
    if peek.columns.is_empty()
        || peek
            .columns
            .iter()
            .enumerate()
            .any(|(i, col)| col != &format!("ch_{i}"))
    {
        return Err(invalid("columns", "推理包列清单格式与约定不符").into());
    }
    Ok((canonical_id, peek.task, peek.columns))
}

fn check_target_not_exists(directory: &Path, origin: &str) -> Result<(), FutureCvWorldError> {
    match fs::symlink_metadata(directory) {
        Ok(_) => Err(invalid("directory", "不能覆盖已存在的包或链接").into()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(_) => Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::Io,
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
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(cap).map_err(|_| {
        Error::new(
            "resource_exhausted",
            &spec.path,
            ORIGIN,
            "无法分配推理包文件读取缓冲区",
        )
    })?;
    let file = open_file(&dir.join(&spec.path), &spec.path)?;
    spec.verify(file, None, Some(ctx), Some(&mut bytes))?;
    Ok((bytes, permit))
}
