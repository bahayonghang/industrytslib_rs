//! 在同一份原单位验证窗口上比较候选。选中后同时借用模型和业务契约。

use std::alloc::Layout;
use std::fmt;
use std::num::Saturating as Count;
use std::path::Path;

use its_core::{Error, MemoryPermit, Object, RunContext};
use its_models::PackagePin;
#[cfg(feature = "dlinear")]
use its_models::dlinear::{Config, DLinear, FlatPrediction, InferencePackage, workspace};
#[cfg(feature = "ridge")]
use its_models::ridge::{RidgeModel, Structure, Values};
use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};

use super::Hash;

fn invalid(field: &str, reason: &str) -> Error {
    Error::new("invalid_publication", field, "publication", reason)
}

fn named<'de, D: Deserializer<'de>, T: Deserialize<'de>>(input: D) -> Result<T, D::Error> {
    Object::deserialize(input).map(|Object(value)| value)
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Contract {
    pub role: String,
    pub units: Vec<String>,
    pub period_ms: u64,
    pub network: Network,
}

impl<'de> Deserialize<'de> for Contract {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        // serde 的结构体默认同时接受位置数组。业务角色和轴定义不能按位置推断。
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            role: String,
            units: Vec<String>,
            period_ms: u64,
            network: Object<Network>,
        }

        let Object(fields) = Object::<Fields>::deserialize(input)?;
        Ok(Self {
            role: fields.role,
            units: fields.units,
            period_ms: fields.period_ms,
            network: fields.network.0,
        })
    }
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model", deny_unknown_fields)]
pub enum Network {
    #[cfg(feature = "dlinear")]
    DLinear {
        #[serde(deserialize_with = "named")]
        config: Config,
    },
    #[cfg(feature = "ridge")]
    Ridge {
        columns: Vec<String>,
        #[serde(deserialize_with = "named")]
        structure: Structure,
    },
}

#[derive(Clone, Copy)]
pub enum Predictor<'a> {
    #[cfg(feature = "dlinear")]
    DLinear(&'a DLinear),
    #[cfg(feature = "ridge")]
    Ridge(&'a RidgeModel),
}

/// 原始单位的连续窗口，顺序为批、时间、通道。目标只含预测区间。
pub struct Validation<'a> {
    pub input: &'a [f64],
    pub target: &'a [f64],
}

pub struct Best<'a> {
    contract: &'a Contract,
    model: Predictor<'a>,
    run_id: &'a str,
    mse: f64,
}

impl fmt::Debug for Best<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Best")
            .field("run_id", &self.run_id)
            .field("mse", &self.mse)
            .finish_non_exhaustive()
    }
}

impl Best<'_> {
    pub fn run_id(&self) -> &str {
        self.run_id
    }

    pub fn mse(&self) -> f64 {
        self.mse
    }

    pub(super) fn contract(&self) -> &Contract {
        self.contract
    }

    pub(super) fn export(
        &self,
        directory: &Path,
        version: &str,
        ctx: &RunContext,
    ) -> Result<(), Error> {
        ctx.check()?;
        if directory.file_name().and_then(|s| s.to_str()) != Some(version) {
            return Err(invalid("version", "导出目录与指定版本不符"));
        }
        let _permit = ctx.reserve(self.encoding_bytes()?)?;
        match self.model {
            #[cfg(feature = "ridge")]
            Predictor::Ridge(model) => model.save(directory, version)?,
            #[cfg(feature = "dlinear")]
            Predictor::DLinear(model) => model.save_inference(directory)?,
        }
        ctx.check()
    }

    // 原生保存器在内存中编码权重。先计入最大的数值缓冲区与同时存在的清单元数据，
    // 不能等到重载时才发现本次执行无力容纳待发布的包。
    fn encoding_bytes(&self) -> Result<usize, Error> {
        let columns = self.contract.columns();
        let metadata = columns.iter().fold(Count(8192), |bytes, name| {
            // 名称的 JSON 转义、编码扩容、清单字符串及列索引。
            bytes + Count(name.len()) * Count(16) + Count(4 * size_of::<String>())
        });
        let payload = match self.model {
            #[cfg(feature = "ridge")]
            Predictor::Ridge(model) => {
                // 有限 f64 十进制表示连同分隔符和行括号不超过 32 字节，扩容最多翻倍。
                let rows = model.coefficients();
                let weights = Count(rows.len()) * (Count(rows[0].len()) + Count(1));
                let transform = Count(columns.len()) * Count(2);
                weights.max(transform) * Count(64)
            }
            #[cfg(feature = "dlinear")]
            Predictor::DLinear(model) => {
                // safetensors 输出、权重读取副本及具名参数头。
                let data = Count(workspace::bytes(workspace::parameters(model.config()))?);
                data * Count(2) + Count(model.parameters().iter().len()) * Count(1024)
            }
        };
        let size = (payload + metadata).0;
        if size > isize::MAX as usize {
            return Err(invalid("memory_bytes", "导出包超过可寻址范围"));
        }
        Ok(size)
    }

    pub(super) fn probe(&self, input: &[f64], ctx: &RunContext) -> Result<Hash, Error> {
        self.contract
            .probe(input, ctx, || self.model.predict(self.contract, input, ctx))
    }
}

struct Axes {
    history: usize,
    future: usize,
}

fn width(steps: usize, channels: usize) -> Result<usize, Error> {
    steps
        .checked_mul(channels)
        .filter(|&n| n != 0 && Layout::array::<f64>(n).is_ok())
        .ok_or_else(|| invalid("shape", "窗口不能为空或超过连续数组上限"))
}

fn names<'a>(columns: &'a [String], field: &str) -> Result<Vec<&'a String>, Error> {
    let mut sorted: Vec<_> = columns.iter().collect();
    sorted.sort_unstable();
    if sorted.iter().any(|name| name.trim().is_empty()) || sorted.windows(2).any(|w| w[0] == w[1]) {
        return Err(invalid(field, "通道名不能为空或重复"));
    }
    Ok(sorted)
}

// 非负平方项用 Neumaier 补偿求和。归一化为高低两部分，避免先舍入再比较造成伪平局。
fn squared_error(
    prediction: &[f64],
    target: &[f64],
    ctx: &RunContext,
) -> Result<(f64, f64), Error> {
    if prediction.len() != target.len() {
        return Err(invalid("prediction", "验证预测与目标形状不匹配"));
    }
    let mut sum = 0.;
    let mut correction = 0.;
    for (i, (&y, &expected)) in prediction.iter().zip(target).enumerate() {
        if i.is_multiple_of(4096) {
            ctx.check()?;
        }
        if !expected.is_finite() {
            return Err(invalid("target", "验证目标必须为有限数"));
        }
        let diff = y - expected;
        let square = diff * diff;
        let next = sum + square;
        if !next.is_finite() {
            return Err(invalid("mse", "验证平方误差超出有限数范围"));
        }
        correction += if sum >= square {
            (sum - next) + square
        } else {
            (square - next) + sum
        };
        sum = next;
    }
    let high = sum + correction;
    if !high.is_finite() {
        return Err(invalid("mse", "验证平方误差超出有限数范围"));
    }
    Ok((high, (sum - high) + correction))
}

impl Contract {
    pub fn columns(&self) -> &[String] {
        match &self.network {
            #[cfg(feature = "dlinear")]
            Network::DLinear { config } => &config.channels,
            #[cfg(feature = "ridge")]
            Network::Ridge { columns, .. } => columns,
        }
    }

    pub fn check(&self) -> Result<(), Error> {
        self.validate(None).map(|_| ())
    }

    pub(super) fn reserve(&self, ctx: &RunContext) -> Result<MemoryPermit, Error> {
        ctx.check()?;
        // 表中尚未使用的槽位也占内存；字符串内容则只计已初始化元素的底层分配。
        let strings = |items: &Vec<String>| {
            let table = Count(items.capacity()) * Count(size_of::<String>());
            items
                .iter()
                .fold(table, |bytes, item| bytes + Count(item.capacity()))
        };
        let network = match &self.network {
            #[cfg(feature = "dlinear")]
            Network::DLinear { config } => strings(&config.channels),
            #[cfg(feature = "ridge")]
            Network::Ridge { columns, structure } => {
                strings(columns) + strings(&structure.target_columns)
            }
        };
        let bytes = Count(self.role.capacity()) + strings(&self.units) + network;
        let permit = ctx.reserve(bytes.0)?;
        self.validate(Some(ctx))?;
        ctx.check()?;
        Ok(permit)
    }

    fn validate(&self, ctx: Option<&RunContext>) -> Result<Axes, Error> {
        if self.role.trim().is_empty() {
            return Err(invalid("role", "业务角色不能为空"));
        }
        if self.period_ms == 0 {
            return Err(invalid("period_ms", "采样周期必须为正"));
        }
        let columns = self.columns();
        if self.units.len() != columns.len() || self.units.iter().any(|u| u.trim().is_empty()) {
            return Err(invalid("units", "每个通道均须指定单位"));
        }
        let axes = self.axes()?;
        let scratch = |count: usize| {
            ctx.map(|ctx| ctx.reserve(count * size_of::<&String>()))
                .transpose()
        };
        let _columns = scratch(columns.len())?;
        match &self.network {
            #[cfg(feature = "dlinear")]
            Network::DLinear { config } => {
                names(columns, "columns")?;
                if config.moving_avg.is_multiple_of(2) {
                    return Err(invalid("moving_avg", "滑动平均窗口必须为正奇数"));
                }
                let shape = workspace::Shapes::new(config, 1);
                workspace::bytes(shape.parameters + shape.validation())?;
            }
            #[cfg(feature = "ridge")]
            Network::Ridge { structure, .. } => {
                if !structure.alpha.is_finite() || structure.alpha < 0. {
                    return Err(invalid("alpha", "正则系数必须是非负有限数"));
                }
                let sorted = names(columns, "columns")?;
                let targets = &structure.target_columns;
                let _targets = scratch(targets.len())?;
                names(targets, "target_columns")?;
                if targets
                    .iter()
                    .any(|name| sorted.binary_search(&name).is_err())
                {
                    return Err(invalid("target_columns", "目标缺少对应的输入通道"));
                }
            }
        }
        Ok(axes)
    }

    fn axes(&self) -> Result<Axes, Error> {
        let channels = self.columns().len();
        let (history, future, targets) = match &self.network {
            #[cfg(feature = "dlinear")]
            Network::DLinear { config } => (config.seq_len, config.pred_len, channels),
            #[cfg(feature = "ridge")]
            Network::Ridge { structure, .. } => (
                structure.seq_len,
                structure.pred_len,
                structure.target_columns.len(),
            ),
        };
        Ok(Axes {
            history: width(history, channels)?,
            future: width(future, targets)?,
        })
    }

    // 固定样本只允许一个窗口。按预测步和目标通道的逻辑顺序散列小端 f64 位模式。
    fn probe(
        &self,
        input: &[f64],
        ctx: &RunContext,
        predict: impl FnOnce() -> Result<Forecast, Error>,
    ) -> Result<Hash, Error> {
        ctx.check()?;
        let axes = self.axes()?;
        if input.len() != axes.history {
            return Err(invalid("input", "预热样本必须是一个完整历史窗口"));
        }
        let forecast = predict()?;
        if forecast.values().len() != axes.future {
            return Err(invalid("prediction", "预热输出与预测窗口不符"));
        }
        let mut hash = Sha256::new();
        for block in forecast.values().chunks(4096) {
            ctx.check()?;
            for value in block {
                hash.update(value.to_le_bytes());
            }
        }
        ctx.check()?;
        Ok(hash.finalize().into())
    }

    /// 按迭代顺序计算整批均方误差。同分保留最早的候选，任一候选无效则整次选择失败。
    pub fn select<'a>(
        &'a self,
        candidates: impl IntoIterator<Item = (&'a str, Predictor<'a>)>,
        validation: Validation<'_>,
        ctx: &RunContext,
    ) -> Result<Best<'a>, Error> {
        ctx.check()?;
        let axes = self.validate(Some(ctx))?;
        let Validation { input, target } = validation;
        if input.is_empty() || !input.len().is_multiple_of(axes.history) {
            return Err(invalid("input", "验证输入必须包含完整历史窗口"));
        }
        if (input.len() / axes.history).checked_mul(axes.future) != Some(target.len()) {
            return Err(invalid("target", "验证目标与批次、预测步或通道不匹配"));
        }
        let mut best = None;
        let mut minimum = (f64::INFINITY, 0.);
        for (run_id, model) in candidates {
            ctx.check()?;
            if run_id.trim().is_empty() {
                return Err(invalid("run_id", "来源运行标识不能为空"));
            }
            let forecast = model.predict(self, input, ctx)?;
            // 全部候选共用同一分母，先比较平方和，仅对优胜者计算均方误差。
            let error = squared_error(forecast.values(), target, ctx)?;
            if error < minimum {
                minimum = error;
                best = Some((run_id, model));
            }
        }
        ctx.check()?;
        let (run_id, model) = best.ok_or_else(|| invalid("candidates", "缺少候选模型"))?;
        let (sum, residual) = minimum;
        let count = target.len() as f64;
        let mean = sum / count;
        let mse = mean + ((-mean).mul_add(count, sum) + residual) / count;
        Ok(Best {
            contract: self,
            model,
            run_id,
            mse,
        })
    }
}

#[derive(Debug)]
enum Output {
    #[cfg(feature = "dlinear")]
    DLinear(FlatPrediction),
    #[cfg(feature = "ridge")]
    Ridge(Values),
}

/// 结果与底层数组的内存许可一起释放。
#[derive(Debug)]
pub struct Forecast(Output);

impl Forecast {
    pub fn values(&self) -> &[f64] {
        match &self.0 {
            #[cfg(feature = "dlinear")]
            Output::DLinear(output) => output.values(),
            #[cfg(feature = "ridge")]
            Output::Ridge(values) => values,
        }
    }
}

impl Predictor<'_> {
    fn predict(
        self,
        contract: &Contract,
        input: &[f64],
        ctx: &RunContext,
    ) -> Result<Forecast, Error> {
        ctx.check()?;
        let output = match (self, &contract.network) {
            #[cfg(feature = "dlinear")]
            (Self::DLinear(model), Network::DLinear { config }) if model.config() == config => {
                Output::DLinear(model.predict_flat(input, ctx)?)
            }
            #[cfg(feature = "ridge")]
            (Self::Ridge(model), Network::Ridge { columns, structure })
                if model.plan().structure() == structure =>
            {
                Output::Ridge(model.predict_flat(columns, input, ctx)?)
            }
            _ => return Err(invalid("network", "候选模型的后端或结构与业务配置不匹配")),
        };
        ctx.check()?;
        Ok(Forecast(output))
    }
}

/// 只有指定版本和清单摘要同时匹配时才构造；模型常驻许可由包本身持有。
pub(super) enum Loaded {
    #[cfg(feature = "ridge")]
    Ridge(RidgeModel),
    #[cfg(feature = "dlinear")]
    DLinear(InferencePackage),
}

impl Loaded {
    pub(super) fn load(
        directory: &Path,
        version: &str,
        manifest: Hash,
        contract: &Contract,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        let pin = PackagePin { version, manifest };
        let package = match &contract.network {
            #[cfg(feature = "ridge")]
            Network::Ridge { columns, structure } => Self::Ridge(RidgeModel::load_pinned(
                directory, columns, structure, pin, ctx,
            )?),
            #[cfg(feature = "dlinear")]
            Network::DLinear { config } => {
                Self::DLinear(DLinear::load_pinned(directory, config, pin, ctx)?)
            }
        };
        ctx.check()?;
        Ok(package)
    }

    pub(super) fn predict(
        &self,
        contract: &Contract,
        input: &[f64],
        ctx: &RunContext,
    ) -> Result<Forecast, Error> {
        ctx.check()?;
        let output = match (self, &contract.network) {
            #[cfg(feature = "ridge")]
            (Self::Ridge(model), Network::Ridge { columns, .. }) => {
                Output::Ridge(model.predict_flat(columns, input, ctx)?)
            }
            #[cfg(feature = "dlinear")]
            (Self::DLinear(model), Network::DLinear { .. }) => {
                Output::DLinear(model.predict_flat(input, ctx)?)
            }
            #[cfg(all(feature = "ridge", feature = "dlinear"))]
            _ => return Err(invalid("network", "业务配置与已加载后端不符")),
        };
        ctx.check()?;
        Ok(Forecast(output))
    }

    pub(super) fn probe(
        &self,
        contract: &Contract,
        input: &[f64],
        ctx: &RunContext,
    ) -> Result<Hash, Error> {
        contract.probe(input, ctx, || self.predict(contract, input, ctx))
    }
}
