//! TimeMixer 多尺度可分解混合模型（#25，4.0.1-cpu-8）。
//!
//! 对齐上游 `forecasting/decomposition/TimeMixer.py` 与 `layers/Embed.py`，
//! 支持 `long_term_forecast`、`short_term_forecast`、`imputation`、`anomaly_detection`、`classification`
//! 全部 5 类任务，并为 `LFCondTimeMixerWorld` 与 `FutureCVAdapterTimeMixer` 提供前缀初始化与变量重绑定复用接口。

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use candle_core::{Device, Tensor};
use its_nn::attention::{
    DataEmbeddingWoPos, ForwardOptions, LayerNorm, LinearParams, TEMPORAL_DAY_SIZE,
    TEMPORAL_HOUR_SIZE, TEMPORAL_MINUTE_SIZE, TEMPORAL_MONTH_SIZE, TEMPORAL_WEEKDAY_SIZE,
    TemporalEmbedding, TemporalEmbeddingKind, TimeFeatureEmbedding, TokenEmbedding, sinusoidal_pe,
};
use its_nn::decomposition::moving_average;
use its_nn::revin::{RevIN, RevinStats};
use safetensors::{Dtype as SafeDtype, SafeTensors, View};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    GraphLfWorldError, GraphLfWorldErrorKind, GraphLfWorldModel, InitSpec, NamedTensors,
    TIMEMIXER_ID, check_dropout_zero, check_exact_keys, check_finite_f32, require_f32, tensor_err,
};

pub const TIMEMIXER_PE_MAX_LEN: usize = 5000;

fn default_task_name() -> String {
    "long_term_forecast".to_owned()
}
fn default_down_sampling_window() -> usize {
    2
}
fn default_down_sampling_layers() -> usize {
    1
}
fn default_down_sampling_method() -> String {
    "avg".to_owned()
}
fn default_e_layers() -> usize {
    2
}
fn default_d_model() -> usize {
    64
}
fn default_d_ff() -> usize {
    128
}
fn default_c_out() -> usize {
    1
}
fn default_embed() -> String {
    "fixed".to_owned()
}
fn default_freq() -> String {
    "h".to_owned()
}
fn default_use_norm() -> usize {
    1
}
fn default_decomp_method() -> String {
    "moving_avg".to_owned()
}
fn default_moving_avg() -> usize {
    25
}
fn default_top_k() -> usize {
    5
}
fn default_num_class() -> usize {
    1
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimeMixerConfig {
    #[serde(default = "default_task_name")]
    pub task_name: String,
    pub seq_len: usize,
    #[serde(default)]
    pub label_len: usize,
    #[serde(default)]
    pub pred_len: usize,
    #[serde(default = "default_down_sampling_window")]
    pub down_sampling_window: usize,
    #[serde(default = "default_down_sampling_layers")]
    pub down_sampling_layers: usize,
    #[serde(default = "default_down_sampling_method")]
    pub down_sampling_method: String,
    #[serde(default)]
    pub channel_independence: usize,
    #[serde(default = "default_e_layers")]
    pub e_layers: usize,
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    #[serde(default = "default_d_ff")]
    pub d_ff: usize,
    pub enc_in: usize,
    #[serde(default = "default_c_out")]
    pub c_out: usize,
    #[serde(default = "default_embed")]
    pub embed: String,
    #[serde(default = "default_freq")]
    pub freq: String,
    #[serde(default)]
    pub dropout: f64,
    #[serde(default = "default_use_norm")]
    pub use_norm: usize,
    #[serde(default = "default_decomp_method")]
    pub decomp_method: String,
    #[serde(default = "default_moving_avg")]
    pub moving_avg: usize,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_num_class")]
    pub num_class: usize,
}

impl TimeMixerConfig {
    pub fn is_channel_independent(&self) -> bool {
        self.channel_independence != 0
    }

    pub fn is_forecast(&self) -> bool {
        self.task_name == "long_term_forecast" || self.task_name == "short_term_forecast"
    }

    pub fn time_mark_width(&self, origin: &str) -> Result<usize, GraphLfWorldError> {
        if self.embed == "timeF" {
            TimeFeatureEmbedding::input_dim(&self.freq).map_err(|_| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidConfig,
                    "freq",
                    origin,
                    "不支持的时间特征频率",
                )
            })
        } else if self.freq == "t" {
            Ok(5)
        } else {
            Ok(4)
        }
    }

    pub fn scale_lengths(&self, origin: &str) -> Result<Vec<usize>, GraphLfWorldError> {
        if self.down_sampling_window == 0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "down_sampling_window",
                origin,
                "下采样窗口须大于 0",
            ));
        }
        let mut lens = Vec::with_capacity(self.down_sampling_layers + 1);
        let mut denom = 1usize;
        for i in 0..=self.down_sampling_layers {
            if i > 0 {
                denom = denom
                    .checked_mul(self.down_sampling_window)
                    .ok_or_else(|| {
                        GraphLfWorldError::new(
                            GraphLfWorldErrorKind::InvalidConfig,
                            "down_sampling_layers",
                            origin,
                            "下采样尺度因子溢出",
                        )
                    })?;
            }
            let len = self.seq_len / denom;
            if len == 0 {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidConfig,
                    "seq_len",
                    origin,
                    "下采样后序列长度不能为 0",
                ));
            }
            lens.push(len);
        }
        Ok(lens)
    }

    pub fn validate(&self, origin: &str) -> Result<(), GraphLfWorldError> {
        match self.task_name.as_str() {
            "long_term_forecast"
            | "short_term_forecast"
            | "imputation"
            | "anomaly_detection"
            | "classification" => {}
            _ => {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::UnsupportedTask,
                    "task_name",
                    origin,
                    "不支持的 TimeMixer 任务类型",
                ));
            }
        }
        match self.down_sampling_method.as_str() {
            "avg" | "max" => {}
            "conv" => {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidConfig,
                    "down_sampling_method",
                    origin,
                    "TimeMixer 暂不支持未注册参数的 conv 下采样方式",
                ));
            }
            _ => {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidConfig,
                    "down_sampling_method",
                    origin,
                    "不支持的下采样方式，仅支持 avg 或 max",
                ));
            }
        }
        if self.down_sampling_layers == 0 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "down_sampling_layers",
                origin,
                "down_sampling_layers 须大于 0",
            ));
        }
        check_dropout_zero(self.dropout, origin)?;
        if self.seq_len == 0
            || self.enc_in == 0
            || self.d_model == 0
            || self.d_ff == 0
            || self.e_layers == 0
            || self.down_sampling_window == 0
        {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "config",
                origin,
                "TimeMixer 维度与层数参数须为正整数",
            ));
        }
        if self.channel_independence > 1 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "channel_independence",
                origin,
                "channel_independence 仅支持 0 或 1",
            ));
        }
        if self.use_norm > 1 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "use_norm",
                origin,
                "use_norm 仅支持 0 或 1",
            ));
        }
        if self.decomp_method != "moving_avg" {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "decomp_method",
                origin,
                "当前仅支持 moving_avg 序列分解方式",
            ));
        }
        if self.moving_avg == 0 || self.moving_avg.is_multiple_of(2) {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "moving_avg",
                origin,
                "moving_avg 须为正奇数",
            ));
        }
        match self.embed.as_str() {
            "timeF" => {
                let _ = self.time_mark_width(origin)?;
            }
            "fixed" | "learned" => {}
            _ => {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidConfig,
                    "embed",
                    origin,
                    "不支持的时间嵌入类型，仅支持 timeF、fixed 或 learned",
                ));
            }
        }
        let _ = self.scale_lengths(origin)?;
        match self.task_name.as_str() {
            "long_term_forecast" | "short_term_forecast" => {
                if self.pred_len == 0 || self.c_out == 0 {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::InvalidConfig,
                        "pred_len",
                        origin,
                        "预测任务要求 pred_len 与 c_out 为正整数",
                    ));
                }
                if self.is_channel_independent() && self.enc_in != self.c_out {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::InvalidConfig,
                        "c_out",
                        origin,
                        "通道独立预测模式要求 enc_in 与 c_out 一致",
                    ));
                }
            }
            "imputation" | "anomaly_detection" => {
                if self.c_out == 0 {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::InvalidConfig,
                        "c_out",
                        origin,
                        "插补与异常检测任务要求 c_out 为正整数",
                    ));
                }
                if self.is_channel_independent() && self.enc_in != self.c_out {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::InvalidConfig,
                        "c_out",
                        origin,
                        "通道独立重构模式要求 enc_in 与 c_out 一致",
                    ));
                }
            }
            "classification" => {
                if self.num_class == 0 {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::InvalidConfig,
                        "num_class",
                        origin,
                        "分类任务要求 num_class 为正整数",
                    ));
                }
                self.d_model.checked_mul(self.seq_len).ok_or_else(|| {
                    GraphLfWorldError::new(
                        GraphLfWorldErrorKind::InvalidConfig,
                        "d_model",
                        origin,
                        "分类头输入维度溢出",
                    )
                })?;
            }
            _ => {}
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct ScaleNormalize {
    pub revin: RevIN,
    pub non_norm: bool,
}

impl ScaleNormalize {
    pub fn norm(
        &self,
        x: &Tensor,
        origin: &str,
    ) -> Result<(Tensor, Option<RevinStats>), GraphLfWorldError> {
        if self.non_norm {
            return Ok((x.clone(), None));
        }
        let (y, stats) = self
            .revin
            .norm(x)
            .map_err(|e| tensor_err(origin, "normalize_layers.norm", e))?;
        Ok((y, Some(stats)))
    }

    pub fn denorm(
        &self,
        x: &Tensor,
        stats: Option<&RevinStats>,
        origin: &str,
    ) -> Result<Tensor, GraphLfWorldError> {
        if self.non_norm {
            return Ok(x.clone());
        }
        let st = stats.ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::Tensor,
                "normalize_layers.denorm",
                origin,
                "缺少归一化统计量",
            )
        })?;
        self.revin
            .denorm(x, st)
            .map_err(|e| tensor_err(origin, "normalize_layers.denorm", e))
    }
}

#[derive(Clone, Debug)]
pub struct Mlp2 {
    pub fc1: LinearParams,
    pub fc2: LinearParams,
}

impl Mlp2 {
    pub fn forward(
        &self,
        x: &Tensor,
        origin: &str,
        field: &str,
    ) -> Result<Tensor, GraphLfWorldError> {
        let h = self
            .fc1
            .forward(x)
            .and_then(|t| t.gelu_erf())
            .map_err(|e| tensor_err(origin, field, e))?;
        self.fc2
            .forward(&h)
            .map_err(|e| tensor_err(origin, field, e))
    }
}

#[derive(Clone, Debug)]
pub struct PdmCapture {
    pub pdm_season_l0: Tensor,
    pub pdm_trend_l0: Tensor,
    pub pdm_out_l0: Tensor,
}

#[derive(Clone, Debug)]
pub struct PastDecomposableMixing {
    pub moving_avg: usize,
    pub channel_independence: bool,
    pub layer_norm: LayerNorm,
    pub cross_layer: Option<Mlp2>,
    pub season_down_layers: Vec<Mlp2>,
    pub trend_up_layers: Vec<Mlp2>,
    pub out_cross_layer: Mlp2,
}

impl PastDecomposableMixing {
    pub fn forward(
        &self,
        x_list: &[Tensor],
        origin: &str,
        capture: bool,
    ) -> Result<(Vec<Tensor>, Option<PdmCapture>), GraphLfWorldError> {
        if x_list.len() < 2 {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "pdm.x_list",
                origin,
                "多尺度混合至少需要 2 个尺度序列",
            ));
        }
        let transitions = x_list.len() - 1;
        if self.season_down_layers.len() != transitions || self.trend_up_layers.len() != transitions
        {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "pdm.x_list",
                origin,
                "多尺度输入尺度数与下采样或上采样层数不匹配",
            ));
        }
        let mut length_list = Vec::with_capacity(x_list.len());
        let mut season_list = Vec::with_capacity(x_list.len());
        let mut trend_list = Vec::with_capacity(x_list.len());
        let mut raw_s0 = None;
        let mut raw_t0 = None;

        for (idx, x) in x_list.iter().enumerate() {
            let (_, seq_t, _) = x.dims3().map_err(|e| tensor_err(origin, "pdm.x_dims", e))?;
            length_list.push(seq_t);
            let comp = moving_average(x, self.moving_avg)
                .map_err(|e| tensor_err(origin, "pdm.decompsition", e))?;
            let mut season = comp.residual;
            let mut trend = comp.trend;
            if capture && idx == 0 {
                raw_s0 = Some(season.clone());
                raw_t0 = Some(trend.clone());
            }
            if !self.channel_independence {
                let cl = self.cross_layer.as_ref().ok_or_else(|| {
                    GraphLfWorldError::new(
                        GraphLfWorldErrorKind::InvalidConfig,
                        "pdm.cross_layer",
                        origin,
                        "通道非独立模式缺少 cross_layer",
                    )
                })?;
                season = cl.forward(&season, origin, "pdm.cross_layer.season")?;
                trend = cl.forward(&trend, origin, "pdm.cross_layer.trend")?;
            }
            season_list.push(
                season
                    .permute((0, 2, 1))
                    .map_err(|e| tensor_err(origin, "pdm.season_permute", e))?,
            );
            trend_list.push(
                trend
                    .permute((0, 2, 1))
                    .map_err(|e| tensor_err(origin, "pdm.trend_permute", e))?,
            );
        }

        // 自底向上多尺度季节性混合（高分辨率 -> 低分辨率）
        let mut out_high = season_list[0].clone();
        let mut out_low = season_list[1].clone();
        let mut out_season_list = Vec::with_capacity(season_list.len());
        out_season_list.push(
            out_high
                .permute((0, 2, 1))
                .map_err(|e| tensor_err(origin, "pdm.season_out", e))?,
        );
        for i in 0..(season_list.len() - 1) {
            let out_low_res = self.season_down_layers[i].forward(
                &out_high,
                origin,
                "pdm.mixing_multi_scale_season",
            )?;
            out_low = out_low
                .add(&out_low_res)
                .map_err(|e| tensor_err(origin, "pdm.season_res", e))?;
            out_high = out_low.clone();
            if i + 2 <= season_list.len() - 1 {
                out_low = season_list[i + 2].clone();
            }
            out_season_list.push(
                out_high
                    .permute((0, 2, 1))
                    .map_err(|e| tensor_err(origin, "pdm.season_out", e))?,
            );
        }

        // 自上而下多尺度趋势混合（低分辨率 -> 高分辨率）
        let mut trend_rev = trend_list;
        trend_rev.reverse();
        let mut t_low = trend_rev[0].clone();
        let mut t_high = trend_rev[1].clone();
        let mut out_trend_list = Vec::with_capacity(trend_rev.len());
        out_trend_list.push(
            t_low
                .permute((0, 2, 1))
                .map_err(|e| tensor_err(origin, "pdm.trend_out", e))?,
        );
        for i in 0..(trend_rev.len() - 1) {
            let out_high_res =
                self.trend_up_layers[i].forward(&t_low, origin, "pdm.mixing_multi_scale_trend")?;
            t_high = t_high
                .add(&out_high_res)
                .map_err(|e| tensor_err(origin, "pdm.trend_res", e))?;
            t_low = t_high.clone();
            if i + 2 <= trend_rev.len() - 1 {
                t_high = trend_rev[i + 2].clone();
            }
            out_trend_list.push(
                t_low
                    .permute((0, 2, 1))
                    .map_err(|e| tensor_err(origin, "pdm.trend_out", e))?,
            );
        }
        out_trend_list.reverse();

        // 季节与趋势融合；channel_independence == 0 严格按上游省略残差与 out_cross_layer。
        let mut out_list = Vec::with_capacity(x_list.len());
        for i in 0..x_list.len() {
            let mut out = out_season_list[i]
                .add(&out_trend_list[i])
                .map_err(|e| tensor_err(origin, "pdm.fuse", e))?;
            if self.channel_independence {
                let crossed = self
                    .out_cross_layer
                    .forward(&out, origin, "pdm.out_cross_layer")?;
                out = x_list[i]
                    .add(&crossed)
                    .map_err(|e| tensor_err(origin, "pdm.residual", e))?;
            }
            out_list.push(
                out.narrow(1, 0, length_list[i])
                    .map_err(|e| tensor_err(origin, "pdm.trim", e))?,
            );
        }

        let cap = if capture {
            let s0 = raw_s0.ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::Tensor,
                    "pdm_season_l0",
                    origin,
                    "缺少尺度 0 季节分量捕获",
                )
            })?;
            let t0 = raw_t0.ok_or_else(|| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::Tensor,
                    "pdm_trend_l0",
                    origin,
                    "缺少尺度 0 趋势分量捕获",
                )
            })?;
            Some(PdmCapture {
                pdm_season_l0: s0,
                pdm_trend_l0: t0,
                pdm_out_l0: out_list[0].clone(),
            })
        } else {
            None
        };
        Ok((out_list, cap))
    }
}

#[derive(Clone, Debug)]
pub enum TimeMixerHead {
    Forecast {
        predict_layers: Vec<LinearParams>,
        projection_layer: LinearParams,
        out_res_layers: Option<Vec<LinearParams>>,
        regression_layers: Option<Vec<LinearParams>>,
    },
    Recon {
        projection_layer: LinearParams,
    },
    Classification {
        projection: LinearParams,
    },
}

#[derive(Clone, Debug)]
pub struct TimeMixer {
    pub config: TimeMixerConfig,
    pub enc_embedding: DataEmbeddingWoPos,
    pub normalize_layers: Vec<ScaleNormalize>,
    pub pdm_blocks: Vec<PastDecomposableMixing>,
    pub head: TimeMixerHead,
}

fn qualify(prefix: &str, key: &str) -> String {
    if prefix.is_empty() {
        key.to_owned()
    } else {
        format!("{prefix}.{key}")
    }
}

fn load_linear(
    params: &NamedTensors,
    prefix: &str,
    base: &str,
    out_dim: usize,
    in_dim: usize,
    origin: &str,
) -> Result<LinearParams, GraphLfWorldError> {
    let w_key = qualify(prefix, &format!("{base}.weight"));
    let b_key = qualify(prefix, &format!("{base}.bias"));
    Ok(LinearParams {
        weight: require_f32(params, &w_key, &[out_dim, in_dim], origin)?,
        bias: Some(require_f32(params, &b_key, &[out_dim], origin)?),
    })
}

fn load_mlp2(
    params: &NamedTensors,
    prefix: &str,
    base: &str,
    in_dim: usize,
    mid_dim: usize,
    out_dim: usize,
    origin: &str,
) -> Result<Mlp2, GraphLfWorldError> {
    Ok(Mlp2 {
        fc1: load_linear(
            params,
            prefix,
            &format!("{base}.0"),
            mid_dim,
            in_dim,
            origin,
        )?,
        fc2: load_linear(
            params,
            prefix,
            &format!("{base}.2"),
            out_dim,
            mid_dim,
            origin,
        )?,
    })
}

fn insert_linear(prefix: &str, base: &str, lin: &LinearParams, out: &mut NamedTensors) {
    out.insert(
        qualify(prefix, &format!("{base}.weight")),
        lin.weight.clone(),
    );
    if let Some(b) = &lin.bias {
        out.insert(qualify(prefix, &format!("{base}.bias")), b.clone());
    }
}

fn insert_mlp2(prefix: &str, base: &str, mlp: &Mlp2, out: &mut NamedTensors) {
    insert_linear(prefix, &format!("{base}.0"), &mlp.fc1, out);
    insert_linear(prefix, &format!("{base}.2"), &mlp.fc2, out);
}

fn avg_pool1d_stride(x: &Tensor, window: usize, origin: &str) -> Result<Tensor, GraphLfWorldError> {
    let (b, c, length) = x.dims3().map_err(|e| tensor_err(origin, "avg_pool1d", e))?;
    let l_out = length / window;
    if l_out == 0 {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "avg_pool1d",
            origin,
            "池化窗口大于输入序列长度",
        ));
    }
    let usable = l_out * window;
    let reshaped = x
        .narrow(2, 0, usable)
        .and_then(|t| t.contiguous())
        .and_then(|t| t.reshape((b, c, l_out, window)))
        .map_err(|e| tensor_err(origin, "avg_pool1d.reshape", e))?;
    let denom = Tensor::new(window as f32, x.device())
        .map_err(|e| tensor_err(origin, "avg_pool1d.denom", e))?;
    reshaped
        .sum(3)
        .and_then(|s| s.broadcast_div(&denom))
        .map_err(|e| tensor_err(origin, "avg_pool1d.mean", e))
}

/// 可微且与 PyTorch `MaxPool1d` 首次极大值平局规则一致的一维最大池化。
fn max_pool1d_stride(x: &Tensor, window: usize, origin: &str) -> Result<Tensor, GraphLfWorldError> {
    let (b, c, length) = x.dims3().map_err(|e| tensor_err(origin, "max_pool1d", e))?;
    let l_out = length / window;
    if l_out == 0 {
        return Err(GraphLfWorldError::new(
            GraphLfWorldErrorKind::InvalidInput,
            "max_pool1d",
            origin,
            "池化窗口大于输入序列长度",
        ));
    }
    let usable = l_out * window;
    let reshaped = x
        .narrow(2, 0, usable)
        .and_then(|t| t.contiguous())
        .and_then(|t| t.reshape((b, c, l_out, window)))
        .map_err(|e| tensor_err(origin, "max_pool1d.reshape", e))?;
    let vals = reshaped
        .detach()
        .flatten_all()
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| tensor_err(origin, "max_pool1d.read", e))?;
    let windows = b * c * l_out;
    let mut mask_data = vec![0.0_f32; vals.len()];
    for w_idx in 0..windows {
        let base = w_idx * window;
        let mut best_k = 0usize;
        let mut best_v = vals[base];
        for k in 1..window {
            let v = vals[base + k];
            if v > best_v {
                best_v = v;
                best_k = k;
            }
        }
        mask_data[base + best_k] = 1.0;
    }
    let mask = Tensor::from_vec(mask_data, (b, c, l_out, window), x.device())
        .map_err(|e| tensor_err(origin, "max_pool1d.mask", e))?;
    reshaped
        .mul(&mask)
        .and_then(|t| t.sum(3))
        .map_err(|e| tensor_err(origin, "max_pool1d.apply", e))
}

fn stride_slice_time(x: &Tensor, step: usize, origin: &str) -> Result<Tensor, GraphLfWorldError> {
    let (_, length, _) = x
        .dims3()
        .map_err(|e| tensor_err(origin, "x_mark.stride", e))?;
    let indices: Vec<u32> = (0..length)
        .step_by(step)
        .map(|i| {
            u32::try_from(i).map_err(|_| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    "x_mark",
                    origin,
                    "时间步索引超出范围",
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let idx = Tensor::from_vec(indices.clone(), (indices.len(),), x.device())
        .map_err(|e| tensor_err(origin, "x_mark.idx", e))?;
    x.index_select(&idx, 1)
        .map_err(|e| tensor_err(origin, "x_mark.select", e))
}

struct RawSafeTensor {
    dtype: SafeDtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl View for &RawSafeTensor {
    fn dtype(&self) -> SafeDtype {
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

impl TimeMixer {
    /// 返回全部可训练参数（`requires_grad=True`）的键名与形状清单（不含冻结缓冲）。
    pub fn param_specs(
        cfg: &TimeMixerConfig,
    ) -> Result<Vec<(String, Vec<usize>)>, GraphLfWorldError> {
        cfg.validate(TIMEMIXER_ID)?;
        let scale_lens = cfg.scale_lengths(TIMEMIXER_ID)?;
        let num_scales = cfg.down_sampling_layers + 1;
        let c_in = if cfg.is_channel_independent() {
            1
        } else {
            cfg.enc_in
        };
        let mut specs = Vec::new();
        specs.push((
            "enc_embedding.value_embedding.tokenConv.weight".to_owned(),
            vec![cfg.d_model, c_in, 3],
        ));
        match cfg.embed.as_str() {
            "timeF" => {
                let d_inp = cfg.time_mark_width(TIMEMIXER_ID)?;
                specs.push((
                    "enc_embedding.temporal_embedding.embed.weight".to_owned(),
                    vec![cfg.d_model, d_inp],
                ));
            }
            "fixed" => {}
            "learned" => {
                if cfg.freq == "t" {
                    specs.push((
                        "enc_embedding.temporal_embedding.minute_embed.weight".to_owned(),
                        vec![TEMPORAL_MINUTE_SIZE, cfg.d_model],
                    ));
                }
                specs.push((
                    "enc_embedding.temporal_embedding.hour_embed.weight".to_owned(),
                    vec![TEMPORAL_HOUR_SIZE, cfg.d_model],
                ));
                specs.push((
                    "enc_embedding.temporal_embedding.weekday_embed.weight".to_owned(),
                    vec![TEMPORAL_WEEKDAY_SIZE, cfg.d_model],
                ));
                specs.push((
                    "enc_embedding.temporal_embedding.day_embed.weight".to_owned(),
                    vec![TEMPORAL_DAY_SIZE, cfg.d_model],
                ));
                specs.push((
                    "enc_embedding.temporal_embedding.month_embed.weight".to_owned(),
                    vec![TEMPORAL_MONTH_SIZE, cfg.d_model],
                ));
            }
            _ => {}
        }
        for i in 0..num_scales {
            specs.push((
                format!("normalize_layers.{i}.affine_weight"),
                vec![cfg.enc_in],
            ));
            specs.push((
                format!("normalize_layers.{i}.affine_bias"),
                vec![cfg.enc_in],
            ));
        }
        for l in 0..cfg.e_layers {
            specs.push((
                format!("pdm_blocks.{l}.layer_norm.weight"),
                vec![cfg.d_model],
            ));
            specs.push((format!("pdm_blocks.{l}.layer_norm.bias"), vec![cfg.d_model]));
            if !cfg.is_channel_independent() {
                specs.push((
                    format!("pdm_blocks.{l}.cross_layer.0.weight"),
                    vec![cfg.d_ff, cfg.d_model],
                ));
                specs.push((format!("pdm_blocks.{l}.cross_layer.0.bias"), vec![cfg.d_ff]));
                specs.push((
                    format!("pdm_blocks.{l}.cross_layer.2.weight"),
                    vec![cfg.d_model, cfg.d_ff],
                ));
                specs.push((
                    format!("pdm_blocks.{l}.cross_layer.2.bias"),
                    vec![cfg.d_model],
                ));
            }
            for i in 0..cfg.down_sampling_layers {
                let l_high = scale_lens[i];
                let l_low = scale_lens[i + 1];
                let base =
                    format!("pdm_blocks.{l}.mixing_multi_scale_season.down_sampling_layers.{i}");
                specs.push((format!("{base}.0.weight"), vec![l_low, l_high]));
                specs.push((format!("{base}.0.bias"), vec![l_low]));
                specs.push((format!("{base}.2.weight"), vec![l_low, l_low]));
                specs.push((format!("{base}.2.bias"), vec![l_low]));
            }
            for j in 0..cfg.down_sampling_layers {
                let i = cfg.down_sampling_layers - 1 - j;
                let l_low = scale_lens[i + 1];
                let l_high = scale_lens[i];
                let base =
                    format!("pdm_blocks.{l}.mixing_multi_scale_trend.up_sampling_layers.{j}");
                specs.push((format!("{base}.0.weight"), vec![l_high, l_low]));
                specs.push((format!("{base}.0.bias"), vec![l_high]));
                specs.push((format!("{base}.2.weight"), vec![l_high, l_high]));
                specs.push((format!("{base}.2.bias"), vec![l_high]));
            }
            specs.push((
                format!("pdm_blocks.{l}.out_cross_layer.0.weight"),
                vec![cfg.d_ff, cfg.d_model],
            ));
            specs.push((
                format!("pdm_blocks.{l}.out_cross_layer.0.bias"),
                vec![cfg.d_ff],
            ));
            specs.push((
                format!("pdm_blocks.{l}.out_cross_layer.2.weight"),
                vec![cfg.d_model, cfg.d_ff],
            ));
            specs.push((
                format!("pdm_blocks.{l}.out_cross_layer.2.bias"),
                vec![cfg.d_model],
            ));
        }
        match cfg.task_name.as_str() {
            "long_term_forecast" | "short_term_forecast" => {
                for (i, &l_i) in scale_lens.iter().enumerate() {
                    specs.push((
                        format!("predict_layers.{i}.weight"),
                        vec![cfg.pred_len, l_i],
                    ));
                    specs.push((format!("predict_layers.{i}.bias"), vec![cfg.pred_len]));
                }
                let proj_out = if cfg.is_channel_independent() {
                    1
                } else {
                    cfg.c_out
                };
                specs.push((
                    "projection_layer.weight".to_owned(),
                    vec![proj_out, cfg.d_model],
                ));
                specs.push(("projection_layer.bias".to_owned(), vec![proj_out]));
                if !cfg.is_channel_independent() {
                    for (i, &l_i) in scale_lens.iter().enumerate() {
                        specs.push((format!("out_res_layers.{i}.weight"), vec![l_i, l_i]));
                        specs.push((format!("out_res_layers.{i}.bias"), vec![l_i]));
                        specs.push((
                            format!("regression_layers.{i}.weight"),
                            vec![cfg.pred_len, l_i],
                        ));
                        specs.push((format!("regression_layers.{i}.bias"), vec![cfg.pred_len]));
                    }
                }
            }
            "imputation" | "anomaly_detection" => {
                let proj_out = if cfg.is_channel_independent() {
                    1
                } else {
                    cfg.c_out
                };
                specs.push((
                    "projection_layer.weight".to_owned(),
                    vec![proj_out, cfg.d_model],
                ));
                specs.push(("projection_layer.bias".to_owned(), vec![proj_out]));
            }
            "classification" => {
                let flat_in = cfg.d_model.checked_mul(cfg.seq_len).ok_or_else(|| {
                    GraphLfWorldError::new(
                        GraphLfWorldErrorKind::InvalidConfig,
                        "d_model",
                        TIMEMIXER_ID,
                        "分类头输入维度溢出",
                    )
                })?;
                specs.push(("projection.weight".to_owned(), vec![cfg.num_class, flat_in]));
                specs.push(("projection.bias".to_owned(), vec![cfg.num_class]));
            }
            _ => {}
        }
        Ok(specs)
    }

    /// 返回全部 `f32` 缓冲区（含未调用但已注册的 `position_embedding.pe` 与冻结 `FixedEmbedding` 表）的键名与形状清单。
    pub fn buffer_specs(
        cfg: &TimeMixerConfig,
    ) -> Result<Vec<(String, Vec<usize>)>, GraphLfWorldError> {
        cfg.validate(TIMEMIXER_ID)?;
        let mut specs = vec![(
            "enc_embedding.position_embedding.pe".to_owned(),
            vec![1, TIMEMIXER_PE_MAX_LEN, cfg.d_model],
        )];
        if cfg.embed == "fixed" {
            if cfg.freq == "t" {
                specs.push((
                    "enc_embedding.temporal_embedding.minute_embed.emb.weight".to_owned(),
                    vec![TEMPORAL_MINUTE_SIZE, cfg.d_model],
                ));
            }
            specs.push((
                "enc_embedding.temporal_embedding.hour_embed.emb.weight".to_owned(),
                vec![TEMPORAL_HOUR_SIZE, cfg.d_model],
            ));
            specs.push((
                "enc_embedding.temporal_embedding.weekday_embed.emb.weight".to_owned(),
                vec![TEMPORAL_WEEKDAY_SIZE, cfg.d_model],
            ));
            specs.push((
                "enc_embedding.temporal_embedding.day_embed.emb.weight".to_owned(),
                vec![TEMPORAL_DAY_SIZE, cfg.d_model],
            ));
            specs.push((
                "enc_embedding.temporal_embedding.month_embed.emb.weight".to_owned(),
                vec![TEMPORAL_MONTH_SIZE, cfg.d_model],
            ));
        }
        Ok(specs)
    }

    pub fn init(
        cfg: TimeMixerConfig,
        spec: &InitSpec,
        seed: u64,
    ) -> Result<Self, GraphLfWorldError> {
        Self::init_with_prefix(cfg, spec, seed, "", TIMEMIXER_ID)
    }

    /// 按可选前缀（如 `"backbone"`、`"inner"`）进行确定性初始化，便于包装模型复用。
    pub fn init_with_prefix(
        cfg: TimeMixerConfig,
        spec: &InitSpec,
        seed: u64,
        prefix: &str,
        origin: &str,
    ) -> Result<Self, GraphLfWorldError> {
        cfg.validate(origin)?;
        spec.validate(origin).map_err(GraphLfWorldError::from)?;
        let specs = Self::param_specs(&cfg)?;
        let mut params = NamedTensors::new();
        for (key, shape) in specs {
            let full_key = qualify(prefix, &key);
            let t = spec
                .gen_tensor(seed, &full_key, &shape, origin)
                .map_err(GraphLfWorldError::from)?;
            params.insert(key, t);
        }
        Self::from_maps(cfg, &params, None, "", origin)
    }

    /// 从无前缀具名参数与可选 `f32` 缓冲区构造，执行严格缺键/多键/形状校验。
    pub fn from_named(
        cfg: TimeMixerConfig,
        params: &NamedTensors,
        f32_buffers: Option<&NamedTensors>,
    ) -> Result<Self, GraphLfWorldError> {
        cfg.validate(TIMEMIXER_ID)?;
        let expected_params: BTreeSet<String> = Self::param_specs(&cfg)?
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        check_exact_keys(params, &expected_params, TIMEMIXER_ID, "参数")?;
        if let Some(buf) = f32_buffers {
            let expected_bufs: BTreeSet<String> = Self::buffer_specs(&cfg)?
                .into_iter()
                .map(|(k, _)| k)
                .collect();
            check_exact_keys(buf, &expected_bufs, TIMEMIXER_ID, "缓冲")?;
        }
        Self::from_maps(cfg, params, f32_buffers, "", TIMEMIXER_ID)
    }

    /// 从宿主模型的共享带前缀字典中提取子模块参数与缓冲，不因兄弟模块键报错。
    pub fn from_prefixed(
        cfg: TimeMixerConfig,
        params: &NamedTensors,
        f32_buffers: Option<&NamedTensors>,
        prefix: &str,
        origin: &str,
    ) -> Result<Self, GraphLfWorldError> {
        cfg.validate(origin)?;
        Self::from_maps(cfg, params, f32_buffers, prefix, origin)
    }

    fn from_maps(
        cfg: TimeMixerConfig,
        params: &NamedTensors,
        f32_buffers: Option<&NamedTensors>,
        prefix: &str,
        origin: &str,
    ) -> Result<Self, GraphLfWorldError> {
        let scale_lens = cfg.scale_lengths(origin)?;
        let num_scales = cfg.down_sampling_layers + 1;
        let ci = cfg.is_channel_independent();
        let c_in = if ci { 1 } else { cfg.enc_in };

        let pe_key = qualify(prefix, "enc_embedding.position_embedding.pe");
        let pe = match f32_buffers {
            Some(buf) => {
                let t = require_f32(
                    buf,
                    &pe_key,
                    &[1, TIMEMIXER_PE_MAX_LEN, cfg.d_model],
                    origin,
                )?;
                check_finite_f32(&t, origin, &pe_key)?;
                t
            }
            None => sinusoidal_pe(TIMEMIXER_PE_MAX_LEN, cfg.d_model)
                .map_err(|e| tensor_err(origin, &pe_key, e))?,
        };
        let token_w = require_f32(
            params,
            &qualify(prefix, "enc_embedding.value_embedding.tokenConv.weight"),
            &[cfg.d_model, c_in, 3],
            origin,
        )?;
        let temporal_embedding = match cfg.embed.as_str() {
            "timeF" => {
                let d_inp = cfg.time_mark_width(origin)?;
                let w = require_f32(
                    params,
                    &qualify(prefix, "enc_embedding.temporal_embedding.embed.weight"),
                    &[cfg.d_model, d_inp],
                    origin,
                )?;
                TemporalEmbeddingKind::TimeFeature(TimeFeatureEmbedding { weight: w })
            }
            "fixed" => {
                let te = match f32_buffers {
                    Some(buf) => {
                        let min_w = if cfg.freq == "t" {
                            Some(require_f32(
                                buf,
                                &qualify(
                                    prefix,
                                    "enc_embedding.temporal_embedding.minute_embed.emb.weight",
                                ),
                                &[TEMPORAL_MINUTE_SIZE, cfg.d_model],
                                origin,
                            )?)
                        } else {
                            None
                        };
                        let hr_w = require_f32(
                            buf,
                            &qualify(
                                prefix,
                                "enc_embedding.temporal_embedding.hour_embed.emb.weight",
                            ),
                            &[TEMPORAL_HOUR_SIZE, cfg.d_model],
                            origin,
                        )?;
                        let wd_w = require_f32(
                            buf,
                            &qualify(
                                prefix,
                                "enc_embedding.temporal_embedding.weekday_embed.emb.weight",
                            ),
                            &[TEMPORAL_WEEKDAY_SIZE, cfg.d_model],
                            origin,
                        )?;
                        let day_w = require_f32(
                            buf,
                            &qualify(
                                prefix,
                                "enc_embedding.temporal_embedding.day_embed.emb.weight",
                            ),
                            &[TEMPORAL_DAY_SIZE, cfg.d_model],
                            origin,
                        )?;
                        let mon_w = require_f32(
                            buf,
                            &qualify(
                                prefix,
                                "enc_embedding.temporal_embedding.month_embed.emb.weight",
                            ),
                            &[TEMPORAL_MONTH_SIZE, cfg.d_model],
                            origin,
                        )?;
                        TemporalEmbedding::from_fixed_weights(
                            cfg.d_model,
                            &cfg.freq,
                            min_w,
                            hr_w,
                            wd_w,
                            day_w,
                            mon_w,
                        )
                        .map_err(|e| tensor_err(origin, "enc_embedding.temporal_embedding", e))?
                    }
                    None => TemporalEmbedding::new_fixed(cfg.d_model, &cfg.freq)
                        .map_err(|e| tensor_err(origin, "enc_embedding.temporal_embedding", e))?,
                };
                TemporalEmbeddingKind::Temporal(te)
            }
            "learned" => {
                let min_w = if cfg.freq == "t" {
                    Some(require_f32(
                        params,
                        &qualify(
                            prefix,
                            "enc_embedding.temporal_embedding.minute_embed.weight",
                        ),
                        &[TEMPORAL_MINUTE_SIZE, cfg.d_model],
                        origin,
                    )?)
                } else {
                    None
                };
                let hr_w = require_f32(
                    params,
                    &qualify(prefix, "enc_embedding.temporal_embedding.hour_embed.weight"),
                    &[TEMPORAL_HOUR_SIZE, cfg.d_model],
                    origin,
                )?;
                let wd_w = require_f32(
                    params,
                    &qualify(
                        prefix,
                        "enc_embedding.temporal_embedding.weekday_embed.weight",
                    ),
                    &[TEMPORAL_WEEKDAY_SIZE, cfg.d_model],
                    origin,
                )?;
                let day_w = require_f32(
                    params,
                    &qualify(prefix, "enc_embedding.temporal_embedding.day_embed.weight"),
                    &[TEMPORAL_DAY_SIZE, cfg.d_model],
                    origin,
                )?;
                let mon_w = require_f32(
                    params,
                    &qualify(
                        prefix,
                        "enc_embedding.temporal_embedding.month_embed.weight",
                    ),
                    &[TEMPORAL_MONTH_SIZE, cfg.d_model],
                    origin,
                )?;
                let te = TemporalEmbedding::from_learned_weights(
                    cfg.d_model,
                    &cfg.freq,
                    min_w,
                    hr_w,
                    wd_w,
                    day_w,
                    mon_w,
                )
                .map_err(|e| tensor_err(origin, "enc_embedding.temporal_embedding", e))?;
                TemporalEmbeddingKind::Temporal(te)
            }
            _ => {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidConfig,
                    "embed",
                    origin,
                    "不支持的时间嵌入类型",
                ));
            }
        };

        let enc_embedding = DataEmbeddingWoPos {
            name: "enc_embedding".to_owned(),
            value_embedding: TokenEmbedding { weight: token_w },
            temporal_embedding,
            pe,
            dropout: cfg.dropout as f32,
        };

        let mut normalize_layers = Vec::with_capacity(num_scales);
        for i in 0..num_scales {
            let aw = require_f32(
                params,
                &qualify(prefix, &format!("normalize_layers.{i}.affine_weight")),
                &[cfg.enc_in],
                origin,
            )?;
            let ab = require_f32(
                params,
                &qualify(prefix, &format!("normalize_layers.{i}.affine_bias")),
                &[cfg.enc_in],
                origin,
            )?;
            normalize_layers.push(ScaleNormalize {
                revin: RevIN {
                    num_features: cfg.enc_in,
                    eps: 1e-5,
                    subtract_last: false,
                    affine_weight: Some(aw),
                    affine_bias: Some(ab),
                },
                non_norm: cfg.use_norm == 0,
            });
        }

        let mut pdm_blocks = Vec::with_capacity(cfg.e_layers);
        for l in 0..cfg.e_layers {
            let layer_norm = LayerNorm {
                weight: require_f32(
                    params,
                    &qualify(prefix, &format!("pdm_blocks.{l}.layer_norm.weight")),
                    &[cfg.d_model],
                    origin,
                )?,
                bias: require_f32(
                    params,
                    &qualify(prefix, &format!("pdm_blocks.{l}.layer_norm.bias")),
                    &[cfg.d_model],
                    origin,
                )?,
                eps: 1e-5,
            };
            let cross_layer = if ci {
                None
            } else {
                Some(load_mlp2(
                    params,
                    prefix,
                    &format!("pdm_blocks.{l}.cross_layer"),
                    cfg.d_model,
                    cfg.d_ff,
                    cfg.d_model,
                    origin,
                )?)
            };
            let mut season_down_layers = Vec::with_capacity(cfg.down_sampling_layers);
            for i in 0..cfg.down_sampling_layers {
                let l_high = scale_lens[i];
                let l_low = scale_lens[i + 1];
                season_down_layers.push(load_mlp2(
                    params,
                    prefix,
                    &format!("pdm_blocks.{l}.mixing_multi_scale_season.down_sampling_layers.{i}"),
                    l_high,
                    l_low,
                    l_low,
                    origin,
                )?);
            }
            let mut trend_up_layers = Vec::with_capacity(cfg.down_sampling_layers);
            for j in 0..cfg.down_sampling_layers {
                let i = cfg.down_sampling_layers - 1 - j;
                let l_low = scale_lens[i + 1];
                let l_high = scale_lens[i];
                trend_up_layers.push(load_mlp2(
                    params,
                    prefix,
                    &format!("pdm_blocks.{l}.mixing_multi_scale_trend.up_sampling_layers.{j}"),
                    l_low,
                    l_high,
                    l_high,
                    origin,
                )?);
            }
            let out_cross_layer = load_mlp2(
                params,
                prefix,
                &format!("pdm_blocks.{l}.out_cross_layer"),
                cfg.d_model,
                cfg.d_ff,
                cfg.d_model,
                origin,
            )?;
            pdm_blocks.push(PastDecomposableMixing {
                moving_avg: cfg.moving_avg,
                channel_independence: ci,
                layer_norm,
                cross_layer,
                season_down_layers,
                trend_up_layers,
                out_cross_layer,
            });
        }

        let head = match cfg.task_name.as_str() {
            "long_term_forecast" | "short_term_forecast" => {
                let mut predict_layers = Vec::with_capacity(num_scales);
                for (i, &l_i) in scale_lens.iter().enumerate() {
                    predict_layers.push(load_linear(
                        params,
                        prefix,
                        &format!("predict_layers.{i}"),
                        cfg.pred_len,
                        l_i,
                        origin,
                    )?);
                }
                let proj_out = if ci { 1 } else { cfg.c_out };
                let projection_layer = load_linear(
                    params,
                    prefix,
                    "projection_layer",
                    proj_out,
                    cfg.d_model,
                    origin,
                )?;
                let (out_res_layers, regression_layers) = if ci {
                    (None, None)
                } else {
                    let mut res_ls = Vec::with_capacity(num_scales);
                    let mut reg_ls = Vec::with_capacity(num_scales);
                    for (i, &l_i) in scale_lens.iter().enumerate() {
                        res_ls.push(load_linear(
                            params,
                            prefix,
                            &format!("out_res_layers.{i}"),
                            l_i,
                            l_i,
                            origin,
                        )?);
                        reg_ls.push(load_linear(
                            params,
                            prefix,
                            &format!("regression_layers.{i}"),
                            cfg.pred_len,
                            l_i,
                            origin,
                        )?);
                    }
                    (Some(res_ls), Some(reg_ls))
                };
                TimeMixerHead::Forecast {
                    predict_layers,
                    projection_layer,
                    out_res_layers,
                    regression_layers,
                }
            }
            "imputation" | "anomaly_detection" => {
                let proj_out = if ci { 1 } else { cfg.c_out };
                let projection_layer = load_linear(
                    params,
                    prefix,
                    "projection_layer",
                    proj_out,
                    cfg.d_model,
                    origin,
                )?;
                TimeMixerHead::Recon { projection_layer }
            }
            "classification" => {
                let flat_in = cfg.d_model.checked_mul(cfg.seq_len).ok_or_else(|| {
                    GraphLfWorldError::new(
                        GraphLfWorldErrorKind::InvalidConfig,
                        "d_model",
                        origin,
                        "分类头输入维度溢出",
                    )
                })?;
                let projection =
                    load_linear(params, prefix, "projection", cfg.num_class, flat_in, origin)?;
                TimeMixerHead::Classification { projection }
            }
            _ => {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::UnsupportedTask,
                    "task_name",
                    origin,
                    "不支持的 TimeMixer 任务类型",
                ));
            }
        };

        Ok(Self {
            config: cfg,
            enc_embedding,
            normalize_layers,
            pdm_blocks,
            head,
        })
    }

    /// 保留当前冻结缓冲区（`pe` 与 `FixedEmbedding` 表），将全部可训练参数重绑定到新变量表。
    pub fn rebind_vars(&self, vars: &NamedTensors) -> Result<Self, GraphLfWorldError> {
        let bufs = self.f32_buffers()?;
        Self::from_named(self.config.clone(), vars, Some(&bufs))
    }

    /// 保留当前冻结缓冲区，从宿主带前缀变量表重绑定全部可训练参数。
    pub fn rebind_prefixed_vars(
        &self,
        vars: &NamedTensors,
        prefix: &str,
        origin: &str,
    ) -> Result<Self, GraphLfWorldError> {
        let mut prefixed_bufs = NamedTensors::new();
        self.insert_f32_buffers_with_prefix(prefix, &mut prefixed_bufs)?;
        Self::from_prefixed(
            self.config.clone(),
            vars,
            Some(&prefixed_bufs),
            prefix,
            origin,
        )
    }

    pub fn insert_named_parameters_with_prefix(&self, prefix: &str, out: &mut NamedTensors) {
        out.insert(
            qualify(prefix, "enc_embedding.value_embedding.tokenConv.weight"),
            self.enc_embedding.value_embedding.weight.clone(),
        );
        match &self.enc_embedding.temporal_embedding {
            TemporalEmbeddingKind::TimeFeature(tf) => {
                out.insert(
                    qualify(prefix, "enc_embedding.temporal_embedding.embed.weight"),
                    tf.weight.clone(),
                );
            }
            TemporalEmbeddingKind::Temporal(te) => {
                if !te.is_fixed() {
                    if let Some(m) = &te.minute_embed {
                        out.insert(
                            qualify(
                                prefix,
                                "enc_embedding.temporal_embedding.minute_embed.weight",
                            ),
                            m.weight().clone(),
                        );
                    }
                    out.insert(
                        qualify(prefix, "enc_embedding.temporal_embedding.hour_embed.weight"),
                        te.hour_embed.weight().clone(),
                    );
                    out.insert(
                        qualify(
                            prefix,
                            "enc_embedding.temporal_embedding.weekday_embed.weight",
                        ),
                        te.weekday_embed.weight().clone(),
                    );
                    out.insert(
                        qualify(prefix, "enc_embedding.temporal_embedding.day_embed.weight"),
                        te.day_embed.weight().clone(),
                    );
                    out.insert(
                        qualify(
                            prefix,
                            "enc_embedding.temporal_embedding.month_embed.weight",
                        ),
                        te.month_embed.weight().clone(),
                    );
                }
            }
        }
        for (i, norm) in self.normalize_layers.iter().enumerate() {
            if let Some(w) = &norm.revin.affine_weight {
                out.insert(
                    qualify(prefix, &format!("normalize_layers.{i}.affine_weight")),
                    w.clone(),
                );
            }
            if let Some(b) = &norm.revin.affine_bias {
                out.insert(
                    qualify(prefix, &format!("normalize_layers.{i}.affine_bias")),
                    b.clone(),
                );
            }
        }
        for (l, pdm) in self.pdm_blocks.iter().enumerate() {
            out.insert(
                qualify(prefix, &format!("pdm_blocks.{l}.layer_norm.weight")),
                pdm.layer_norm.weight.clone(),
            );
            out.insert(
                qualify(prefix, &format!("pdm_blocks.{l}.layer_norm.bias")),
                pdm.layer_norm.bias.clone(),
            );
            if let Some(cl) = &pdm.cross_layer {
                insert_mlp2(prefix, &format!("pdm_blocks.{l}.cross_layer"), cl, out);
            }
            for (i, layer) in pdm.season_down_layers.iter().enumerate() {
                insert_mlp2(
                    prefix,
                    &format!("pdm_blocks.{l}.mixing_multi_scale_season.down_sampling_layers.{i}"),
                    layer,
                    out,
                );
            }
            for (j, layer) in pdm.trend_up_layers.iter().enumerate() {
                insert_mlp2(
                    prefix,
                    &format!("pdm_blocks.{l}.mixing_multi_scale_trend.up_sampling_layers.{j}"),
                    layer,
                    out,
                );
            }
            insert_mlp2(
                prefix,
                &format!("pdm_blocks.{l}.out_cross_layer"),
                &pdm.out_cross_layer,
                out,
            );
        }
        match &self.head {
            TimeMixerHead::Forecast {
                predict_layers,
                projection_layer,
                out_res_layers,
                regression_layers,
            } => {
                for (i, layer) in predict_layers.iter().enumerate() {
                    insert_linear(prefix, &format!("predict_layers.{i}"), layer, out);
                }
                insert_linear(prefix, "projection_layer", projection_layer, out);
                if let Some(res_ls) = out_res_layers {
                    for (i, layer) in res_ls.iter().enumerate() {
                        insert_linear(prefix, &format!("out_res_layers.{i}"), layer, out);
                    }
                }
                if let Some(reg_ls) = regression_layers {
                    for (i, layer) in reg_ls.iter().enumerate() {
                        insert_linear(prefix, &format!("regression_layers.{i}"), layer, out);
                    }
                }
            }
            TimeMixerHead::Recon { projection_layer } => {
                insert_linear(prefix, "projection_layer", projection_layer, out);
            }
            TimeMixerHead::Classification { projection } => {
                insert_linear(prefix, "projection", projection, out);
            }
        }
    }

    pub fn insert_f32_buffers_with_prefix(
        &self,
        prefix: &str,
        out: &mut NamedTensors,
    ) -> Result<(), GraphLfWorldError> {
        out.insert(
            qualify(prefix, "enc_embedding.position_embedding.pe"),
            self.enc_embedding.pe.detach().clone(),
        );
        if let TemporalEmbeddingKind::Temporal(te) = &self.enc_embedding.temporal_embedding
            && te.is_fixed()
        {
            if let Some(m) = &te.minute_embed {
                out.insert(
                    qualify(
                        prefix,
                        "enc_embedding.temporal_embedding.minute_embed.emb.weight",
                    ),
                    m.weight().detach().clone(),
                );
            }
            out.insert(
                qualify(
                    prefix,
                    "enc_embedding.temporal_embedding.hour_embed.emb.weight",
                ),
                te.hour_embed.weight().detach().clone(),
            );
            out.insert(
                qualify(
                    prefix,
                    "enc_embedding.temporal_embedding.weekday_embed.emb.weight",
                ),
                te.weekday_embed.weight().detach().clone(),
            );
            out.insert(
                qualify(
                    prefix,
                    "enc_embedding.temporal_embedding.day_embed.emb.weight",
                ),
                te.day_embed.weight().detach().clone(),
            );
            out.insert(
                qualify(
                    prefix,
                    "enc_embedding.temporal_embedding.month_embed.emb.weight",
                ),
                te.month_embed.weight().detach().clone(),
            );
        }
        Ok(())
    }

    pub fn to_safetensors_bytes(&self) -> Result<Vec<u8>, GraphLfWorldError> {
        let params = self.named_parameters();
        let bufs = self.f32_buffers()?;
        let mut entries = BTreeMap::<String, RawSafeTensor>::new();
        for (name, tensor) in params.iter().chain(bufs.iter()) {
            let flat = tensor
                .detach()
                .contiguous()
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| tensor_err(TIMEMIXER_ID, name, e))?;
            let mut bytes = Vec::with_capacity(flat.len() * 4);
            for v in flat {
                if !v.is_finite() {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::Tensor,
                        name,
                        TIMEMIXER_ID,
                        "权重或缓冲区含非有限值",
                    ));
                }
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            entries.insert(
                name.clone(),
                RawSafeTensor {
                    dtype: SafeDtype::F32,
                    shape: tensor.dims().to_vec(),
                    data: bytes,
                },
            );
        }
        safetensors::tensor::serialize(entries.iter().map(|(k, v)| (k.as_str(), v)), None).map_err(
            |_| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    "weights",
                    TIMEMIXER_ID,
                    "safetensors 序列化失败",
                )
            },
        )
    }

    pub fn from_safetensors_bytes(
        cfg: TimeMixerConfig,
        bytes: &[u8],
    ) -> Result<Self, GraphLfWorldError> {
        cfg.validate(TIMEMIXER_ID)?;
        let param_keys: BTreeSet<String> = Self::param_specs(&cfg)?
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        let buf_keys: BTreeSet<String> = Self::buffer_specs(&cfg)?
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        let st = SafeTensors::deserialize(bytes).map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::IncompatibleCheckpoint,
                "weights",
                TIMEMIXER_ID,
                "safetensors 解析失败",
            )
        })?;
        let mut params = NamedTensors::new();
        let mut bufs = NamedTensors::new();
        for name in st.names() {
            let view = st.tensor(name).map_err(|_| {
                GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    name,
                    TIMEMIXER_ID,
                    "读取张量视图失败",
                )
            })?;
            if view.dtype() != SafeDtype::F32 {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    name,
                    TIMEMIXER_ID,
                    "张量类型须为 F32",
                ));
            }
            let raw = view.data();
            if !raw.len().is_multiple_of(4) {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    name,
                    TIMEMIXER_ID,
                    "F32 张量字节长度非法",
                ));
            }
            let mut vals = Vec::with_capacity(raw.len() / 4);
            for chunk in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !v.is_finite() {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::IncompatibleCheckpoint,
                        name,
                        TIMEMIXER_ID,
                        "检查点张量含非有限值",
                    ));
                }
                vals.push(v);
            }
            let tensor = Tensor::from_vec(vals, view.shape(), &Device::Cpu)
                .map_err(|e| tensor_err(TIMEMIXER_ID, name, e))?;
            if param_keys.contains(name) {
                params.insert(name.to_owned(), tensor);
            } else if buf_keys.contains(name) {
                bufs.insert(name.to_owned(), tensor);
            } else {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::IncompatibleCheckpoint,
                    name,
                    TIMEMIXER_ID,
                    "存在未登记的检查点键",
                ));
            }
        }
        Self::from_named(cfg, &params, Some(&bufs))
    }

    fn multi_scale_process_inputs(
        &self,
        x_enc: &Tensor,
        x_mark_enc: Option<&Tensor>,
    ) -> Result<(Vec<Tensor>, Option<Vec<Tensor>>), GraphLfWorldError> {
        let mut x_cur = x_enc
            .permute((0, 2, 1))
            .map_err(|e| tensor_err(TIMEMIXER_ID, "x_enc.permute", e))?;
        let mut x_list = Vec::with_capacity(self.config.down_sampling_layers + 1);
        x_list.push(x_enc.clone());
        let mut mark_cur = x_mark_enc.cloned();
        let mut mark_list = x_mark_enc.map(|m| {
            let mut v = Vec::with_capacity(self.config.down_sampling_layers + 1);
            v.push(m.clone());
            v
        });

        let w = self.config.down_sampling_window;
        for _ in 0..self.config.down_sampling_layers {
            let sampled = match self.config.down_sampling_method.as_str() {
                "avg" => avg_pool1d_stride(&x_cur, w, TIMEMIXER_ID)?,
                "max" => max_pool1d_stride(&x_cur, w, TIMEMIXER_ID)?,
                _ => {
                    return Err(GraphLfWorldError::new(
                        GraphLfWorldErrorKind::InvalidConfig,
                        "down_sampling_method",
                        TIMEMIXER_ID,
                        "不支持的下采样方式",
                    ));
                }
            };
            x_list.push(
                sampled
                    .permute((0, 2, 1))
                    .and_then(|t| t.contiguous())
                    .map_err(|e| tensor_err(TIMEMIXER_ID, "down_sample.permute", e))?,
            );
            x_cur = sampled;
            if let (Some(m_ref), Some(m_vec)) = (&mut mark_cur, &mut mark_list) {
                let next_m = stride_slice_time(m_ref, w, TIMEMIXER_ID)?;
                m_vec.push(next_m.clone());
                *m_ref = next_m;
            }
        }
        Ok((x_list, mark_list))
    }

    fn pre_enc(
        &self,
        x_list: Vec<Tensor>,
    ) -> Result<(Vec<Tensor>, Option<Vec<Tensor>>), GraphLfWorldError> {
        if self.config.is_channel_independent() {
            return Ok((x_list, None));
        }
        let mut out1 = Vec::with_capacity(x_list.len());
        let mut out2 = Vec::with_capacity(x_list.len());
        for x in x_list {
            let comp = moving_average(&x, self.config.moving_avg)
                .map_err(|e| tensor_err(TIMEMIXER_ID, "preprocess", e))?;
            out1.push(comp.residual);
            out2.push(comp.trend);
        }
        Ok((out1, Some(out2)))
    }

    fn run_pdm_blocks(
        &self,
        mut enc_out_list: Vec<Tensor>,
        capture: bool,
    ) -> Result<(Vec<Tensor>, Option<PdmCapture>), GraphLfWorldError> {
        let mut cap = None;
        for (l, block) in self.pdm_blocks.iter().enumerate() {
            let (next, c) = block.forward(&enc_out_list, TIMEMIXER_ID, capture && l == 0)?;
            enc_out_list = next;
            if l == 0 {
                cap = c;
            }
        }
        Ok((enc_out_list, cap))
    }

    fn forecast_impl(
        &self,
        x_enc: &Tensor,
        x_mark_enc: Option<&Tensor>,
        capture: bool,
    ) -> Result<(Tensor, Option<PdmCapture>), GraphLfWorldError> {
        let (b, seq_t, channels) = x_enc
            .dims3()
            .map_err(|e| tensor_err(TIMEMIXER_ID, "x_enc", e))?;
        if b == 0 || seq_t != self.config.seq_len || channels != self.config.enc_in {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_enc",
                TIMEMIXER_ID,
                "输入窗口形状与配置不符",
            ));
        }
        if let Some(m) = x_mark_enc {
            check_finite_f32(m, TIMEMIXER_ID, "x_mark_enc")?;
            let (mb, mt, _) = m
                .dims3()
                .map_err(|e| tensor_err(TIMEMIXER_ID, "x_mark_enc", e))?;
            if mb != b || mt != seq_t {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::InvalidInput,
                    "x_mark_enc",
                    TIMEMIXER_ID,
                    "时间标记批次或序列长度与输入不符",
                ));
            }
        }

        let (x_scales, mark_scales) = self.multi_scale_process_inputs(x_enc, x_mark_enc)?;
        let ci = self.config.is_channel_independent();
        let mut x_list = Vec::with_capacity(x_scales.len());
        let mut mark_list = mark_scales.as_ref().map(|v| Vec::with_capacity(v.len()));
        let mut stats0 = None;

        for (i, x_scale) in x_scales.iter().enumerate() {
            let (sb, st, sn) = x_scale
                .dims3()
                .map_err(|e| tensor_err(TIMEMIXER_ID, "scale_x", e))?;
            let (x_norm, st_i) = self.normalize_layers[i].norm(x_scale, TIMEMIXER_ID)?;
            if i == 0 {
                stats0 = st_i;
            }
            if ci {
                let x_ci = x_norm
                    .permute((0, 2, 1))
                    .and_then(|t| t.contiguous())
                    .and_then(|t| t.reshape((sb * sn, st, 1)))
                    .map_err(|e| tensor_err(TIMEMIXER_ID, "ci_reshape", e))?;
                x_list.push(x_ci);
                if let (Some(ms), Some(ml)) = (&mark_scales, &mut mark_list) {
                    // 严格对齐上游 TimeMixer.py:750 `x_mark.repeat(N, 1, 1)`。
                    let m_rep = ms[i]
                        .repeat((sn, 1, 1))
                        .map_err(|e| tensor_err(TIMEMIXER_ID, "ci_mark_repeat", e))?;
                    ml.push(m_rep);
                }
            } else {
                x_list.push(x_norm);
                if let (Some(ms), Some(ml)) = (&mark_scales, &mut mark_list) {
                    ml.push(ms[i].clone());
                }
            }
        }

        let (x_season_list, x_trend_opt) = self.pre_enc(x_list)?;
        let mut enc_out_list = Vec::with_capacity(x_season_list.len());
        let mut opts = ForwardOptions::eval();
        for (i, x_s) in x_season_list.iter().enumerate() {
            let m_opt = mark_list.as_ref().map(|ml| &ml[i]);
            let emb = self
                .enc_embedding
                .forward(x_s, m_opt, &mut opts)
                .map_err(|e| tensor_err(TIMEMIXER_ID, "enc_embedding", e))?;
            enc_out_list.push(emb);
        }

        let (enc_out_list, pdm_cap) = self.run_pdm_blocks(enc_out_list, capture)?;

        let TimeMixerHead::Forecast {
            predict_layers,
            projection_layer,
            out_res_layers,
            regression_layers,
        } = &self.head
        else {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::UnsupportedTask,
                "head",
                TIMEMIXER_ID,
                "模型头与预测任务不匹配",
            ));
        };

        let mut dec_sum: Option<Tensor> = None;
        for (i, enc_out) in enc_out_list.iter().enumerate() {
            let dec_t = enc_out
                .permute((0, 2, 1))
                .map_err(|e| tensor_err(TIMEMIXER_ID, "predict.permute", e))?;
            let dec_pred = predict_layers[i]
                .forward(&dec_t)
                .and_then(|t| t.permute((0, 2, 1)))
                .map_err(|e| tensor_err(TIMEMIXER_ID, "predict_layers", e))?;
            let dec_i = if ci {
                let p = projection_layer
                    .forward(&dec_pred)
                    .map_err(|e| tensor_err(TIMEMIXER_ID, "projection_layer", e))?;
                p.contiguous()
                    .and_then(|t| t.reshape((b, self.config.c_out, self.config.pred_len)))
                    .and_then(|t| t.permute((0, 2, 1)))
                    .and_then(|t| t.contiguous())
                    .map_err(|e| tensor_err(TIMEMIXER_ID, "ci_out_reshape", e))?
            } else {
                let proj = projection_layer
                    .forward(&dec_pred)
                    .map_err(|e| tensor_err(TIMEMIXER_ID, "projection_layer", e))?;
                let trend_list = x_trend_opt.as_ref().ok_or_else(|| {
                    GraphLfWorldError::new(
                        GraphLfWorldErrorKind::Tensor,
                        "out_res",
                        TIMEMIXER_ID,
                        "通道非独立预测缺少趋势残差",
                    )
                })?;
                let res_layers = out_res_layers.as_ref().ok_or_else(|| {
                    GraphLfWorldError::new(
                        GraphLfWorldErrorKind::InvalidConfig,
                        "out_res_layers",
                        TIMEMIXER_ID,
                        "缺少 out_res_layers",
                    )
                })?;
                let reg_layers = regression_layers.as_ref().ok_or_else(|| {
                    GraphLfWorldError::new(
                        GraphLfWorldErrorKind::InvalidConfig,
                        "regression_layers",
                        TIMEMIXER_ID,
                        "缺少 regression_layers",
                    )
                })?;
                let res_t = trend_list[i]
                    .permute((0, 2, 1))
                    .map_err(|e| tensor_err(TIMEMIXER_ID, "out_res.permute", e))?;
                let res_h = res_layers[i]
                    .forward(&res_t)
                    .map_err(|e| tensor_err(TIMEMIXER_ID, "out_res_layers", e))?;
                let res_out = reg_layers[i]
                    .forward(&res_h)
                    .and_then(|t| t.permute((0, 2, 1)))
                    .map_err(|e| tensor_err(TIMEMIXER_ID, "regression_layers", e))?;
                proj.add(&res_out)
                    .map_err(|e| tensor_err(TIMEMIXER_ID, "out_projection", e))?
            };
            dec_sum = Some(match dec_sum {
                None => dec_i,
                Some(acc) => acc
                    .add(&dec_i)
                    .map_err(|e| tensor_err(TIMEMIXER_ID, "multi_scale_sum", e))?,
            });
        }
        let dec_out = dec_sum.ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::Tensor,
                "dec_out",
                TIMEMIXER_ID,
                "多尺度预测输出为空",
            )
        })?;
        let out = self.normalize_layers[0].denorm(&dec_out, stats0.as_ref(), TIMEMIXER_ID)?;
        Ok((out, pdm_cap))
    }

    fn imputation_impl(
        &self,
        x_enc: &Tensor,
        x_mark_enc: Option<&Tensor>,
        mask: Option<&Tensor>,
        capture: bool,
    ) -> Result<(Tensor, Option<PdmCapture>), GraphLfWorldError> {
        let (b, seq_t, channels) = x_enc
            .dims3()
            .map_err(|e| tensor_err(TIMEMIXER_ID, "x_enc", e))?;
        if b == 0 || seq_t != self.config.seq_len || channels != self.config.enc_in {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_enc",
                TIMEMIXER_ID,
                "插补输入窗口形状与配置不符",
            ));
        }
        let mask_t = mask.ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "mask",
                TIMEMIXER_ID,
                "插补任务必须提供掩码张量",
            )
        })?;
        check_finite_f32(mask_t, TIMEMIXER_ID, "mask")?;
        if mask_t.dims() != [b, seq_t, channels] {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "mask",
                TIMEMIXER_ID,
                "插补掩码形状与输入不符",
            ));
        }

        let mask_vals = mask_t
            .detach()
            .contiguous()
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| tensor_err(TIMEMIXER_ID, "mask", e))?;
        let mut eq1 = Vec::with_capacity(mask_vals.len());
        let mut eq0 = Vec::with_capacity(mask_vals.len());
        for v in mask_vals {
            eq1.push(if v == 1.0 { 1.0_f32 } else { 0.0_f32 });
            eq0.push(if v == 0.0 { 1u8 } else { 0u8 });
        }
        let mask_eq1 = Tensor::from_vec(eq1, (b, seq_t, channels), x_enc.device())
            .map_err(|e| tensor_err(TIMEMIXER_ID, "mask_eq1", e))?;
        let mask_eq0 = Tensor::from_vec(eq0, (b, seq_t, channels), x_enc.device())
            .map_err(|e| tensor_err(TIMEMIXER_ID, "mask_eq0", e))?;
        let count = mask_eq1
            .sum_keepdim(1)
            .map_err(|e| tensor_err(TIMEMIXER_ID, "mask_count", e))?;
        let count_vals = count
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| tensor_err(TIMEMIXER_ID, "mask_count", e))?;
        if count_vals.iter().any(|&v| v <= 0.0) {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "mask",
                TIMEMIXER_ID,
                "插补掩码存在全缺失通道",
            ));
        }

        let means = x_enc
            .sum_keepdim(1)
            .and_then(|s| s.div(&count))
            .map_err(|e| tensor_err(TIMEMIXER_ID, "imputation.means", e))?
            .detach();
        let centered = x_enc
            .broadcast_sub(&means)
            .map_err(|e| tensor_err(TIMEMIXER_ID, "imputation.center", e))?;
        let zeros = centered
            .zeros_like()
            .map_err(|e| tensor_err(TIMEMIXER_ID, "imputation.zeros", e))?;
        let masked = mask_eq0
            .where_cond(&zeros, &centered)
            .map_err(|e| tensor_err(TIMEMIXER_ID, "imputation.masked_fill", e))?;
        let stdev = masked
            .sqr()
            .and_then(|t| t.sum_keepdim(1))
            .and_then(|s| s.div(&count))
            .and_then(|v| v.affine(1.0, 1e-5))
            .and_then(|v| v.sqrt())
            .map_err(|e| tensor_err(TIMEMIXER_ID, "imputation.stdev", e))?
            .detach();
        let x_norm = masked
            .broadcast_div(&stdev)
            .map_err(|e| tensor_err(TIMEMIXER_ID, "imputation.norm", e))?;

        let (x_scales, _) = self.multi_scale_process_inputs(&x_norm, x_mark_enc)?;
        let ci = self.config.is_channel_independent();
        let mut x_list = Vec::with_capacity(x_scales.len());
        for x_scale in x_scales {
            let (sb, st, sn) = x_scale
                .dims3()
                .map_err(|e| tensor_err(TIMEMIXER_ID, "imputation.scale", e))?;
            if ci {
                let x_ci = x_scale
                    .permute((0, 2, 1))
                    .and_then(|t| t.contiguous())
                    .and_then(|t| t.reshape((sb * sn, st, 1)))
                    .map_err(|e| tensor_err(TIMEMIXER_ID, "imputation.ci_reshape", e))?;
                x_list.push(x_ci);
            } else {
                x_list.push(x_scale);
            }
        }
        let mut enc_out_list = Vec::with_capacity(x_list.len());
        let mut opts = ForwardOptions::eval();
        for x_s in &x_list {
            enc_out_list.push(
                self.enc_embedding
                    .forward(x_s, None, &mut opts)
                    .map_err(|e| tensor_err(TIMEMIXER_ID, "imputation.enc_embedding", e))?,
            );
        }
        let (enc_out_list, pdm_cap) = self.run_pdm_blocks(enc_out_list, capture)?;
        let TimeMixerHead::Recon { projection_layer } = &self.head else {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::UnsupportedTask,
                "head",
                TIMEMIXER_ID,
                "模型头与插补任务不匹配",
            ));
        };
        let dec = projection_layer
            .forward(&enc_out_list[0])
            .map_err(|e| tensor_err(TIMEMIXER_ID, "imputation.projection", e))?;
        // 严格对齐上游 TimeMixer.py:892 的无条件 reshape(B, c_out, -1).permute(0, 2, 1)。
        let dec = dec
            .contiguous()
            .and_then(|t| t.reshape((b, self.config.c_out, self.config.seq_len)))
            .and_then(|t| t.permute((0, 2, 1)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(TIMEMIXER_ID, "imputation.reshape", e))?;
        let out = dec
            .broadcast_mul(&stdev)
            .and_then(|t| t.broadcast_add(&means))
            .map_err(|e| tensor_err(TIMEMIXER_ID, "imputation.denorm", e))?;
        Ok((out, pdm_cap))
    }

    fn anomaly_detection_impl(
        &self,
        x_enc: &Tensor,
        capture: bool,
    ) -> Result<(Tensor, Option<PdmCapture>), GraphLfWorldError> {
        let (b, seq_t, channels) = x_enc
            .dims3()
            .map_err(|e| tensor_err(TIMEMIXER_ID, "x_enc", e))?;
        if b == 0 || seq_t != self.config.seq_len || channels != self.config.enc_in {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_enc",
                TIMEMIXER_ID,
                "异常检测输入窗口形状与配置不符",
            ));
        }
        let (x_scales, _) = self.multi_scale_process_inputs(x_enc, None)?;
        let ci = self.config.is_channel_independent();
        let mut x_list = Vec::with_capacity(x_scales.len());
        let mut stats0 = None;
        for (i, x_scale) in x_scales.iter().enumerate() {
            let (sb, st, sn) = x_scale
                .dims3()
                .map_err(|e| tensor_err(TIMEMIXER_ID, "anomaly.scale", e))?;
            let (x_norm, st_i) = self.normalize_layers[i].norm(x_scale, TIMEMIXER_ID)?;
            if i == 0 {
                stats0 = st_i;
            }
            if ci {
                let x_ci = x_norm
                    .permute((0, 2, 1))
                    .and_then(|t| t.contiguous())
                    .and_then(|t| t.reshape((sb * sn, st, 1)))
                    .map_err(|e| tensor_err(TIMEMIXER_ID, "anomaly.ci_reshape", e))?;
                x_list.push(x_ci);
            } else {
                x_list.push(x_norm);
            }
        }
        let mut enc_out_list = Vec::with_capacity(x_list.len());
        let mut opts = ForwardOptions::eval();
        for x_s in &x_list {
            enc_out_list.push(
                self.enc_embedding
                    .forward(x_s, None, &mut opts)
                    .map_err(|e| tensor_err(TIMEMIXER_ID, "anomaly.enc_embedding", e))?,
            );
        }
        let (enc_out_list, pdm_cap) = self.run_pdm_blocks(enc_out_list, capture)?;
        let TimeMixerHead::Recon { projection_layer } = &self.head else {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::UnsupportedTask,
                "head",
                TIMEMIXER_ID,
                "模型头与异常检测任务不匹配",
            ));
        };
        let dec = projection_layer
            .forward(&enc_out_list[0])
            .map_err(|e| tensor_err(TIMEMIXER_ID, "anomaly.projection", e))?;
        // 严格对齐上游 TimeMixer.py:848 的无条件 reshape(B, c_out, -1).permute(0, 2, 1)。
        let dec = dec
            .contiguous()
            .and_then(|t| t.reshape((b, self.config.c_out, self.config.seq_len)))
            .and_then(|t| t.permute((0, 2, 1)))
            .and_then(|t| t.contiguous())
            .map_err(|e| tensor_err(TIMEMIXER_ID, "anomaly.reshape", e))?;
        let out = self.normalize_layers[0].denorm(&dec, stats0.as_ref(), TIMEMIXER_ID)?;
        Ok((out, pdm_cap))
    }

    fn classification_impl(
        &self,
        x_enc: &Tensor,
        x_mark_enc: Option<&Tensor>,
        capture: bool,
    ) -> Result<(Tensor, Option<PdmCapture>), GraphLfWorldError> {
        let (b, seq_t, channels) = x_enc
            .dims3()
            .map_err(|e| tensor_err(TIMEMIXER_ID, "x_enc", e))?;
        if b == 0 || seq_t != self.config.seq_len || channels != self.config.enc_in {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_enc",
                TIMEMIXER_ID,
                "分类输入窗口形状与配置不符",
            ));
        }
        let cls_mask = x_mark_enc.ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_mark_enc",
                TIMEMIXER_ID,
                "分类任务必须提供二维填充掩码 x_mark_enc",
            )
        })?;
        check_finite_f32(cls_mask, TIMEMIXER_ID, "x_mark_enc")?;
        let (mb, mt) = cls_mask
            .dims2()
            .map_err(|e| tensor_err(TIMEMIXER_ID, "x_mark_enc", e))?;
        if mb != b || mt != seq_t {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidInput,
                "x_mark_enc",
                TIMEMIXER_ID,
                "分类掩码形状与输入不符",
            ));
        }

        let (x_list, _) = self.multi_scale_process_inputs(x_enc, None)?;
        let mut enc_out_list = Vec::with_capacity(x_list.len());
        let mut opts = ForwardOptions::eval();
        for x_s in &x_list {
            enc_out_list.push(
                self.enc_embedding
                    .forward(x_s, None, &mut opts)
                    .map_err(|e| tensor_err(TIMEMIXER_ID, "classification.enc_embedding", e))?,
            );
        }
        let (enc_out_list, pdm_cap) = self.run_pdm_blocks(enc_out_list, capture)?;
        let TimeMixerHead::Classification { projection } = &self.head else {
            return Err(GraphLfWorldError::new(
                GraphLfWorldErrorKind::UnsupportedTask,
                "head",
                TIMEMIXER_ID,
                "模型头与分类任务不匹配",
            ));
        };
        let activated = enc_out_list[0]
            .gelu_erf()
            .map_err(|e| tensor_err(TIMEMIXER_ID, "classification.act", e))?;
        let masked = activated
            .broadcast_mul(
                &cls_mask
                    .unsqueeze(2)
                    .map_err(|e| tensor_err(TIMEMIXER_ID, "classification.mask_unsq", e))?,
            )
            .map_err(|e| tensor_err(TIMEMIXER_ID, "classification.mask", e))?;
        let flat = masked
            .contiguous()
            .and_then(|t| t.reshape((b, self.config.seq_len * self.config.d_model)))
            .map_err(|e| tensor_err(TIMEMIXER_ID, "classification.reshape", e))?;
        let out = projection
            .forward(&flat)
            .map_err(|e| tensor_err(TIMEMIXER_ID, "classification.projection", e))?;
        Ok((out, pdm_cap))
    }

    pub fn forward(
        &self,
        x_enc: &Tensor,
        x_mark_enc: Option<&Tensor>,
        _x_dec: Option<&Tensor>,
        _x_mark_dec: Option<&Tensor>,
        mask: Option<&Tensor>,
    ) -> Result<Tensor, GraphLfWorldError> {
        check_finite_f32(x_enc, TIMEMIXER_ID, "x_enc")?;
        let (out, _) = match self.config.task_name.as_str() {
            "long_term_forecast" | "short_term_forecast" => {
                self.forecast_impl(x_enc, x_mark_enc, false)?
            }
            "imputation" => self.imputation_impl(x_enc, x_mark_enc, mask, false)?,
            "anomaly_detection" => self.anomaly_detection_impl(x_enc, false)?,
            "classification" => self.classification_impl(x_enc, x_mark_enc, false)?,
            _ => {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::UnsupportedTask,
                    "task_name",
                    TIMEMIXER_ID,
                    "不支持的 TimeMixer 任务类型",
                ));
            }
        };
        Ok(out)
    }

    pub fn forward_with_pdm_capture(
        &self,
        x_enc: &Tensor,
        x_mark_enc: Option<&Tensor>,
        _x_dec: Option<&Tensor>,
        _x_mark_dec: Option<&Tensor>,
        mask: Option<&Tensor>,
    ) -> Result<(Tensor, PdmCapture), GraphLfWorldError> {
        check_finite_f32(x_enc, TIMEMIXER_ID, "x_enc")?;
        let (out, cap) = match self.config.task_name.as_str() {
            "long_term_forecast" | "short_term_forecast" => {
                self.forecast_impl(x_enc, x_mark_enc, true)?
            }
            "imputation" => self.imputation_impl(x_enc, x_mark_enc, mask, true)?,
            "anomaly_detection" => self.anomaly_detection_impl(x_enc, true)?,
            "classification" => self.classification_impl(x_enc, x_mark_enc, true)?,
            _ => {
                return Err(GraphLfWorldError::new(
                    GraphLfWorldErrorKind::UnsupportedTask,
                    "task_name",
                    TIMEMIXER_ID,
                    "不支持的 TimeMixer 任务类型",
                ));
            }
        };
        let capture = cap.ok_or_else(|| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::Tensor,
                "pdm_capture",
                TIMEMIXER_ID,
                "未能捕获首层 PDM 分解输出",
            )
        })?;
        Ok((out, capture))
    }
}

impl GraphLfWorldModel for TimeMixer {
    fn id(&self) -> &'static str {
        TIMEMIXER_ID
    }

    fn task(&self) -> &str {
        &self.config.task_name
    }

    fn input_channels(&self) -> usize {
        self.config.enc_in
    }

    fn named_parameters(&self) -> NamedTensors {
        let mut out = NamedTensors::new();
        self.insert_named_parameters_with_prefix("", &mut out);
        out
    }

    fn f32_buffers(&self) -> Result<NamedTensors, GraphLfWorldError> {
        let mut out = NamedTensors::new();
        self.insert_f32_buffers_with_prefix("", &mut out)?;
        Ok(out)
    }

    fn config_json(&self) -> Result<Value, GraphLfWorldError> {
        serde_json::to_value(&self.config).map_err(|_| {
            GraphLfWorldError::new(
                GraphLfWorldErrorKind::InvalidConfig,
                "config",
                TIMEMIXER_ID,
                "TimeMixer 配置序列化失败",
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Tensor};

    use super::{GraphLfWorldErrorKind, InitSpec, TimeMixer, TimeMixerConfig};

    #[test]
    fn pdm_forward_rejects_mismatched_scale_count_without_panic() {
        let cfg = TimeMixerConfig {
            task_name: "long_term_forecast".to_owned(),
            seq_len: 12,
            label_len: 4,
            pred_len: 4,
            enc_in: 3,
            c_out: 3,
            d_model: 8,
            d_ff: 16,
            e_layers: 1,
            down_sampling_layers: 1,
            down_sampling_window: 2,
            down_sampling_method: "avg".to_owned(),
            moving_avg: 3,
            channel_independence: 1,
            decomp_method: "moving_avg".to_owned(),
            top_k: 2,
            use_norm: 1,
            embed: "timeF".to_owned(),
            freq: "h".to_owned(),
            dropout: 0.0,
            num_class: 1,
        };
        let model = TimeMixer::init(cfg, &InitSpec::default(), 7).expect("init");
        let pdm = &model.pdm_blocks[0];
        let x0 = Tensor::zeros((1, 12, 8), DType::F32, &Device::Cpu).expect("x0");
        let x1 = Tensor::zeros((1, 6, 8), DType::F32, &Device::Cpu).expect("x1");
        let x2 = Tensor::zeros((1, 3, 8), DType::F32, &Device::Cpu).expect("x2");

        // pdm 仅有 1 个下采样/上采样过渡层（期望 2 个尺度），传入 3 个尺度应返回 InvalidInput 而非 panic。
        let err = pdm.forward(&[x0, x1, x2], "test", false).unwrap_err();
        assert_eq!(err.kind, GraphLfWorldErrorKind::InvalidInput);
    }
}
