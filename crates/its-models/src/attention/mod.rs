//! Transformer、iTransformer 与 PatchTST 注意力骨干的 CPU float32 模型实现。

use std::collections::BTreeMap;

use candle_core::{DType, Device, Result, Tensor, Var};
pub use its_nn::attention::{
    Capture, DropoutMask, DropoutReplay, ForwardOptions, LinearParams, triangular_causal_mask,
};
use serde::{Deserialize, Serialize};

pub mod checkpoint;
pub mod itransformer;
pub mod patchtst;
pub mod transformer;

pub use itransformer::ITransformer;
pub use patchtst::{PatchKwargs, PatchTST};
pub use transformer::Transformer;

pub const TRANSFORMER_ID: &str = "time_series:forecasting:Transformer";
pub const ITRANSFORMER_ID: &str = "time_series:forecasting:iTransformer";
pub const PATCHTST_ID: &str = "time_series:forecasting:PatchTST";

pub type Named = BTreeMap<String, Tensor>;

#[derive(Debug, Clone)]
pub struct PositionSpec {
    pub shape: Vec<usize>,
    pub prefix: Vec<Vec<Vec<f32>>>,
}

#[derive(Clone, Copy)]
pub struct ForwardInputs<'a> {
    pub x_enc: &'a Tensor,
    pub x_mark_enc: Option<&'a Tensor>,
    pub x_dec: Option<&'a Tensor>,
    pub x_mark_dec: Option<&'a Tensor>,
    pub mask: Option<&'a Tensor>,
}

impl<'a> ForwardInputs<'a> {
    pub fn enc_only(x_enc: &'a Tensor) -> Self {
        Self {
            x_enc,
            x_mark_enc: None,
            x_dec: None,
            x_mark_dec: None,
            mask: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    LongTermForecast,
    ShortTermForecast,
    Classification,
    Imputation,
    AnomalyDetection,
}

impl Task {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "long_term_forecast" => Ok(Self::LongTermForecast),
            "short_term_forecast" => Ok(Self::ShortTermForecast),
            "classification" => Ok(Self::Classification),
            "imputation" => Ok(Self::Imputation),
            "anomaly_detection" => Ok(Self::AnomalyDetection),
            _ => candle_core::bail!("Unsupported task: {name}"),
        }
    }

    pub fn is_forecast(self) -> bool {
        matches!(self, Self::LongTermForecast | Self::ShortTermForecast)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub task_name: String,
    pub seq_len: usize,
    pub pred_len: usize,
    pub label_len: usize,
    pub enc_in: usize,
    pub dec_in: usize,
    pub in_channels: usize,
    pub c_out: usize,
    pub features: String,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub e_layers: usize,
    pub d_layers: usize,
    pub num_class: usize,
    pub dropout: f64,
    pub embed: String,
    pub freq: String,
    pub factor: usize,
    pub activation: String,
}

impl Config {
    pub fn validate_common(&self) -> Result<Task> {
        let task = Task::parse(&self.task_name)?;
        if self.d_model == 0 || self.n_heads == 0 || !self.d_model.is_multiple_of(self.n_heads) {
            candle_core::bail!("d_model 必须能被 n_heads 整除且均为正整数")
        }
        if self.seq_len == 0 || self.enc_in == 0 || self.d_ff == 0 || self.e_layers == 0 {
            candle_core::bail!("seq_len、enc_in、d_ff、e_layers 必须为正整数")
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            candle_core::bail!("dropout 必须位于 [0, 1)")
        }
        if self.activation != "gelu" && self.activation != "relu" {
            candle_core::bail!("不支持的激活函数：{}", self.activation)
        }
        if self.embed != "timeF" && self.embed != "fixed" {
            candle_core::bail!("当前仅实现 timeF/fixed 时间嵌入：{}", self.embed)
        }
        Ok(task)
    }

    pub fn freq_dim(&self) -> Result<usize> {
        its_nn::attention::TimeFeatureEmbedding::input_dim(&self.freq)
    }
}

#[derive(Debug, Clone, Default)]
pub struct Buffers {
    pub floats: BTreeMap<String, Tensor>,
    pub ints: BTreeMap<String, i64>,
}

#[derive(Debug, Clone)]
pub enum AttentionModel {
    Transformer(Transformer),
    ITransformer(ITransformer),
    PatchTst(PatchTST),
}

impl AttentionModel {
    pub fn from_named(
        model_name: &str,
        config: Config,
        kwargs: PatchKwargs,
        parameters: Named,
        buffers: &Buffers,
        positions: &BTreeMap<String, PositionSpec>,
    ) -> Result<Self> {
        let model = match model_name {
            "Transformer" => {
                if !buffers.floats.is_empty() || !buffers.ints.is_empty() {
                    candle_core::bail!("Transformer 不接受额外持久缓冲")
                }
                Self::Transformer(Transformer::from_named(
                    config.clone(),
                    parameters,
                    BTreeMap::new(),
                )?)
            }
            "iTransformer" => {
                if !buffers.floats.is_empty() || !buffers.ints.is_empty() || !positions.is_empty() {
                    candle_core::bail!("iTransformer 不接受持久缓冲或位置表")
                }
                Self::ITransformer(ITransformer::from_named(config.clone(), parameters)?)
            }
            "PatchTST" => Self::PatchTst(PatchTST::from_named(
                config.clone(),
                kwargs,
                parameters,
                buffers.clone(),
                BTreeMap::new(),
            )?),
            _ => candle_core::bail!("未知注意力模型：{model_name}"),
        };
        if !positions.is_empty() {
            verify_position_specs(&model.position_tensors(), positions, config.seq_len)?;
        }
        Ok(model)
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Transformer(_) => "Transformer",
            Self::ITransformer(_) => "iTransformer",
            Self::PatchTst(_) => "PatchTST",
        }
    }

    pub fn config(&self) -> &Config {
        match self {
            Self::Transformer(m) => &m.config,
            Self::ITransformer(m) => &m.config,
            Self::PatchTst(m) => &m.config,
        }
    }

    pub fn param_order(&self) -> &[String] {
        match self {
            Self::Transformer(m) => &m.param_order,
            Self::ITransformer(m) => &m.param_order,
            Self::PatchTst(m) => &m.param_order,
        }
    }

    pub fn parameters(&self) -> &Named {
        match self {
            Self::Transformer(m) => &m.parameters,
            Self::ITransformer(m) => &m.parameters,
            Self::PatchTst(m) => &m.parameters,
        }
    }

    pub fn buffers(&self) -> Buffers {
        match self {
            Self::Transformer(_) | Self::ITransformer(_) => Buffers::default(),
            Self::PatchTst(m) => m.buffers(),
        }
    }

    pub fn position_tensors(&self) -> BTreeMap<String, Tensor> {
        match self {
            Self::Transformer(m) => m.positions(),
            Self::ITransformer(_) => BTreeMap::new(),
            Self::PatchTst(m) => m.positions(),
        }
    }

    pub fn has_inplace_input_backward_error(&self) -> bool {
        match self {
            Self::PatchTst(m) => m.task != Task::Imputation,
            Self::ITransformer(m) => m.task == Task::AnomalyDetection,
            Self::Transformer(_) => false,
        }
    }

    pub fn with_parameters(&self, parameters: Named, buffers: &Buffers) -> Result<Self> {
        let kwargs = match self {
            Self::PatchTst(m) => m.kwargs,
            _ => PatchKwargs::default(),
        };
        Self::from_named(
            self.name(),
            self.config().clone(),
            kwargs,
            parameters,
            buffers,
            &BTreeMap::new(),
        )
    }

    pub fn forward(
        &mut self,
        inputs: ForwardInputs<'_>,
        opts: &mut ForwardOptions<'_>,
    ) -> Result<Tensor> {
        match self {
            Self::Transformer(m) => m.forward(
                inputs.x_enc,
                inputs.x_mark_enc,
                inputs.x_dec,
                inputs.x_mark_dec,
                opts,
            ),
            Self::ITransformer(m) => m.forward(inputs.x_enc, inputs.x_mark_enc, opts),
            Self::PatchTst(m) => m.forward(inputs.x_enc, inputs.mask, opts),
        }
    }

    pub fn forward_eval(
        &self,
        inputs: ForwardInputs<'_>,
        opts: &mut ForwardOptions<'_>,
    ) -> Result<Tensor> {
        match self {
            Self::Transformer(m) => m.forward_eval(
                inputs.x_enc,
                inputs.x_mark_enc,
                inputs.x_dec,
                inputs.x_mark_dec,
                opts,
            ),
            Self::ITransformer(m) => m.forward_eval(inputs.x_enc, inputs.x_mark_enc, opts),
            Self::PatchTst(m) => m.forward_eval(inputs, opts),
        }
    }

    pub fn encode_safetensors(&self) -> Result<Vec<u8>> {
        checkpoint::encode(self)
    }

    pub fn decode_safetensors(
        model_name: &str,
        config: Config,
        kwargs: PatchKwargs,
        bytes: &[u8],
    ) -> Result<Self> {
        checkpoint::decode(model_name, config, kwargs, bytes)
    }
}

fn verify_position_specs(
    tables: &BTreeMap<String, Tensor>,
    specs: &BTreeMap<String, PositionSpec>,
    seq_len: usize,
) -> Result<()> {
    if tables.len() != specs.len() {
        candle_core::bail!(
            "位置表数量不符：模型 {}，请求 {}",
            tables.len(),
            specs.len()
        )
    }
    for (k, spec) in specs {
        let pe = tables
            .get(k)
            .ok_or_else(|| candle_core::Error::Msg(format!("缺少位置表 {k}")))?;
        if pe.dims() != spec.shape.as_slice() {
            candle_core::bail!("位置表 {k} 形状不符：{:?} vs {:?}", pe.dims(), spec.shape)
        }
        let prefix = pe.narrow(1, 0, seq_len)?.to_vec3::<f32>()?;
        if prefix.len() != spec.prefix.len() {
            candle_core::bail!("位置表 {k} 前缀批次不符")
        }
        for (row_a, row_b) in prefix[0].iter().zip(&spec.prefix[0]) {
            for (&a, &b) in row_a.iter().zip(row_b) {
                if (a - b).abs() > 1e-5 {
                    candle_core::bail!("位置表 {k} 数值不匹配：{a} vs {b}")
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn take_var(params: &Named, name: &str, expected_shape: &[usize]) -> Result<Tensor> {
    let Some(t) = params.get(name) else {
        candle_core::bail!("缺少参数 {name}")
    };
    if t.dtype() != DType::F32 || !t.device().is_cpu() {
        candle_core::bail!("参数 {name} 必须是 CPU float32")
    }
    if t.dims() != expected_shape {
        candle_core::bail!(
            "参数 {name} 形状不符：期望 {expected_shape:?}，实际 {:?}",
            t.dims()
        )
    }
    its_nn::attention::check_finite(t, name)?;
    Ok(t.clone())
}

pub(crate) fn wrap_vars(raw: Named) -> Result<Named> {
    let mut out = Named::new();
    for (k, v) in raw {
        if v.dtype() != DType::F32 || !v.device().is_cpu() {
            candle_core::bail!("参数 {k} 必须是 CPU float32")
        }
        its_nn::attention::check_finite(&v, &k)?;
        let var = Var::from_tensor(&v.detach())?.into_inner();
        out.insert(k, var);
    }
    Ok(out)
}

pub(crate) fn position_or_default(
    positions: &BTreeMap<String, Tensor>,
    key: &str,
    d_model: usize,
) -> Result<Tensor> {
    match positions.get(key) {
        Some(pe) => {
            let dims = pe.dims();
            if dims.len() != 3 || dims[0] != 1 || dims[2] != d_model {
                candle_core::bail!("位置表 {key} 形状不符：{dims:?}")
            }
            its_nn::attention::check_finite(pe, key)?;
            pe.detach().contiguous()
        }
        None => its_nn::attention::sinusoidal_pe(5000, d_model),
    }
}

pub(crate) fn reg_param(
    params: &Named,
    order: &mut Vec<String>,
    name: &str,
    shape: &[usize],
) -> Result<Tensor> {
    let t = take_var(params, name, shape)?;
    order.push(name.to_owned());
    Ok(t)
}

pub(crate) fn reg_linear(
    params: &Named,
    order: &mut Vec<String>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    has_bias: bool,
) -> Result<LinearParams> {
    let weight = reg_param(
        params,
        order,
        &format!("{prefix}.weight"),
        &[out_dim, in_dim],
    )?;
    let bias = if has_bias {
        Some(reg_param(
            params,
            order,
            &format!("{prefix}.bias"),
            &[out_dim],
        )?)
    } else {
        None
    };
    Ok(LinearParams { weight, bias })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_encoder_layer(
    params: &Named,
    order: &mut Vec<String>,
    prefix: &str,
    d_model: usize,
    n_heads: usize,
    d_ff: usize,
    dropout: f32,
    activation: &str,
) -> Result<its_nn::attention::EncoderLayer> {
    let attention = build_attention_layer(
        params,
        order,
        &format!("{prefix}.attention"),
        false,
        d_model,
        n_heads,
        dropout,
    )?;
    let conv1_weight = reg_param(
        params,
        order,
        &format!("{prefix}.conv1.weight"),
        &[d_ff, d_model, 1],
    )?;
    let conv1_bias = reg_param(params, order, &format!("{prefix}.conv1.bias"), &[d_ff])?;
    let conv2_weight = reg_param(
        params,
        order,
        &format!("{prefix}.conv2.weight"),
        &[d_model, d_ff, 1],
    )?;
    let conv2_bias = reg_param(params, order, &format!("{prefix}.conv2.bias"), &[d_model])?;
    let norm1 = its_nn::attention::LayerNorm {
        weight: reg_param(params, order, &format!("{prefix}.norm1.weight"), &[d_model])?,
        bias: reg_param(params, order, &format!("{prefix}.norm1.bias"), &[d_model])?,
        eps: 1e-5,
    };
    let norm2 = its_nn::attention::LayerNorm {
        weight: reg_param(params, order, &format!("{prefix}.norm2.weight"), &[d_model])?,
        bias: reg_param(params, order, &format!("{prefix}.norm2.bias"), &[d_model])?,
        eps: 1e-5,
    };
    Ok(its_nn::attention::EncoderLayer {
        name: prefix.to_owned(),
        attention,
        conv1_weight,
        conv1_bias,
        conv2_weight,
        conv2_bias,
        norm1,
        norm2,
        dropout,
        activation: activation.to_owned(),
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_decoder_layer(
    params: &Named,
    order: &mut Vec<String>,
    prefix: &str,
    d_model: usize,
    n_heads: usize,
    d_ff: usize,
    dropout: f32,
    activation: &str,
) -> Result<its_nn::attention::DecoderLayer> {
    let self_attention = build_attention_layer(
        params,
        order,
        &format!("{prefix}.self_attention"),
        true,
        d_model,
        n_heads,
        dropout,
    )?;
    let cross_attention = build_attention_layer(
        params,
        order,
        &format!("{prefix}.cross_attention"),
        false,
        d_model,
        n_heads,
        dropout,
    )?;
    let conv1_weight = reg_param(
        params,
        order,
        &format!("{prefix}.conv1.weight"),
        &[d_ff, d_model, 1],
    )?;
    let conv1_bias = reg_param(params, order, &format!("{prefix}.conv1.bias"), &[d_ff])?;
    let conv2_weight = reg_param(
        params,
        order,
        &format!("{prefix}.conv2.weight"),
        &[d_model, d_ff, 1],
    )?;
    let conv2_bias = reg_param(params, order, &format!("{prefix}.conv2.bias"), &[d_model])?;
    let norm1 = its_nn::attention::LayerNorm {
        weight: reg_param(params, order, &format!("{prefix}.norm1.weight"), &[d_model])?,
        bias: reg_param(params, order, &format!("{prefix}.norm1.bias"), &[d_model])?,
        eps: 1e-5,
    };
    let norm2 = its_nn::attention::LayerNorm {
        weight: reg_param(params, order, &format!("{prefix}.norm2.weight"), &[d_model])?,
        bias: reg_param(params, order, &format!("{prefix}.norm2.bias"), &[d_model])?,
        eps: 1e-5,
    };
    let norm3 = its_nn::attention::LayerNorm {
        weight: reg_param(params, order, &format!("{prefix}.norm3.weight"), &[d_model])?,
        bias: reg_param(params, order, &format!("{prefix}.norm3.bias"), &[d_model])?,
        eps: 1e-5,
    };
    Ok(its_nn::attention::DecoderLayer {
        name: prefix.to_owned(),
        self_attention,
        cross_attention,
        conv1_weight,
        conv1_bias,
        conv2_weight,
        conv2_bias,
        norm1,
        norm2,
        norm3,
        dropout,
        activation: activation.to_owned(),
    })
}

fn build_attention_layer(
    params: &Named,
    order: &mut Vec<String>,
    prefix: &str,
    mask_flag: bool,
    d_model: usize,
    n_heads: usize,
    dropout: f32,
) -> Result<its_nn::attention::AttentionLayer> {
    let head_dim = d_model / n_heads;
    let d_proj = head_dim * n_heads;
    let query_projection = reg_linear(
        params,
        order,
        &format!("{prefix}.query_projection"),
        d_proj,
        d_model,
        true,
    )?;
    let key_projection = reg_linear(
        params,
        order,
        &format!("{prefix}.key_projection"),
        d_proj,
        d_model,
        true,
    )?;
    let value_projection = reg_linear(
        params,
        order,
        &format!("{prefix}.value_projection"),
        d_proj,
        d_model,
        true,
    )?;
    let out_projection = reg_linear(
        params,
        order,
        &format!("{prefix}.out_projection"),
        d_model,
        d_proj,
        true,
    )?;
    Ok(its_nn::attention::AttentionLayer {
        inner_attention: its_nn::attention::FullAttention {
            layer_name: prefix.to_owned(),
            mask_flag,
            dropout,
        },
        query_projection,
        key_projection,
        value_projection,
        out_projection,
        n_heads,
    })
}

pub(crate) fn check_exact_param_count(params: &Named, order: &[String]) -> Result<()> {
    if params.len() != order.len() {
        let extras: Vec<_> = params
            .keys()
            .filter(|k| !order.iter().any(|o| o == *k))
            .cloned()
            .collect();
        candle_core::bail!(
            "参数数量不符：期望 {}，实际 {}，多余参数：{extras:?}",
            order.len(),
            params.len()
        )
    }
    Ok(())
}

pub(crate) fn device_cpu() -> &'static Device {
    &Device::Cpu
}
