//! 离线扩展注册（四类扩展 trait）、能力门控与闭式 OLS JSON 重载评估。

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::Path;

use super::{compensated_sum, invalid, mae_rmse, mean};
use crate::Error;
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

const ORIGIN: &str = "monitoring.consumer";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtensionRole {
    Source,
    Model,
    Strategy,
    Metric,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RegistrationStatus {
    Accepted,
    DuplicateId,
    MissingCapability,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtensionDescriptor {
    pub role: ExtensionRole,
    pub id: String,
    pub capabilities: Vec<String>,
}

pub type RegistrationItem = ExtensionDescriptor;

#[derive(Clone, Debug, Eq, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsumerConfig {
    pub source: String,
    pub model: String,
    pub strategy: String,
    pub metric: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequiredCapabilities {
    pub source: Vec<String>,
    pub model: Vec<String>,
    pub strategy: Vec<String>,
    pub metric: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsumerParameters {
    pub slope: f64,
    pub bias: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AffinePackage {
    pub version: u32,
    pub model: String,
    pub parameters: ConsumerParameters,
}

impl AffinePackage {
    fn validate(&self) -> Result<(), Error> {
        if self.model.trim().is_empty() {
            return Err(invalid("model", ORIGIN, "模型包标识不能为空"));
        }
        if !self.parameters.slope.is_finite() || !self.parameters.bias.is_finite() {
            return Err(invalid("parameters", ORIGIN, "模型参数必须为有限数"));
        }
        Ok(())
    }

    pub fn save_to_path(&self, path: &Path) -> Result<(), Error> {
        self.validate()?;
        let bytes = serde_json::to_vec(self)
            .map_err(|e| Error::new("encode", "package", ORIGIN, e.to_string()))?;
        let parent = match path.parent() {
            Some(dir) if !dir.as_os_str().is_empty() => dir,
            _ => Path::new("."),
        };
        let mut temp = NamedTempFile::new_in(parent)
            .map_err(|e| Error::new("io", "package", ORIGIN, e.to_string()))?;
        temp.write_all(&bytes)
            .and_then(|()| temp.flush())
            .and_then(|()| temp.as_file().sync_all())
            .map_err(|e| Error::new("io", "package", ORIGIN, e.to_string()))?;
        temp.persist(path)
            .map_err(|e| Error::new("io", "package", ORIGIN, e.error.to_string()))?;
        Ok(())
    }

    pub fn reload_from_path(path: &Path, expected_version: u32) -> Result<Self, Error> {
        let bytes =
            fs::read(path).map_err(|e| Error::new("io", "package", ORIGIN, e.to_string()))?;
        let pkg: Self = serde_json::from_slice(&bytes)
            .map_err(|e| Error::new("decode", "package", ORIGIN, e.to_string()))?;
        if pkg.version != expected_version {
            return Err(Error::new(
                "invalid_package",
                "version",
                ORIGIN,
                "模型包版本与预期不匹配",
            ));
        }
        pkg.validate()?;
        Ok(pkg)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MetricReport {
    pub error: Vec<f64>,
    pub mean_signed_error: f64,
    pub test_mae: f64,
    pub test_rmse: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConsumerExecution {
    pub parameters: ConsumerParameters,
    pub prediction: Vec<f64>,
    pub reloaded_prediction: Vec<f64>,
    pub error: Vec<f64>,
    pub mean_signed_error: f64,
    pub test_mae: f64,
    pub test_rmse: f64,
}

pub trait Source {
    fn descriptor(&self) -> ExtensionDescriptor;
    fn scan(&self) -> Result<Vec<[f64; 2]>, Error>;
}

pub trait Model {
    fn descriptor(&self) -> ExtensionDescriptor;
    fn predict(&self, params: &ConsumerParameters, rows: &[[f64; 2]]) -> Result<Vec<f64>, Error>;
    fn save_package(&self, version: u32, params: &ConsumerParameters) -> Result<String, Error>;
    fn reload_package(
        &self,
        expected_version: u32,
        package_json: &str,
    ) -> Result<ConsumerParameters, Error>;
}

pub trait TrainingStrategy {
    fn descriptor(&self) -> ExtensionDescriptor;
    fn fit(&self, train_rows: &[[f64; 2]]) -> Result<ConsumerParameters, Error>;
}

pub trait Metric {
    fn descriptor(&self) -> ExtensionDescriptor;
    fn evaluate(&self, predictions: &[f64], test_rows: &[[f64; 2]]) -> Result<MetricReport, Error>;
}

struct Registered<T: ?Sized> {
    descriptor: ExtensionDescriptor,
    inner: Box<T>,
}

fn validate_descriptor(
    expected_role: ExtensionRole,
    descriptor: &ExtensionDescriptor,
) -> Result<(), Error> {
    if descriptor.role != expected_role {
        return Err(invalid("role", ORIGIN, "扩展声明角色与注册槽位不一致"));
    }
    if descriptor.id.trim().is_empty() {
        return Err(invalid("id", ORIGIN, "扩展 ID 不能为空"));
    }
    if descriptor.capabilities.iter().any(|c| c.trim().is_empty()) {
        return Err(invalid("capabilities", ORIGIN, "能力名不能为空"));
    }
    Ok(())
}

fn insert_extension<T: ?Sized>(
    map: &mut BTreeMap<String, Registered<T>>,
    expected_role: ExtensionRole,
    descriptor: ExtensionDescriptor,
    inner: Box<T>,
) -> Result<(), Error> {
    validate_descriptor(expected_role, &descriptor)?;
    if map.contains_key(&descriptor.id) {
        return Err(Error::new(
            "duplicate_id",
            "id",
            descriptor.id,
            "同角色下扩展 ID 重复",
        ));
    }
    let id = descriptor.id.clone();
    map.insert(id, Registered { descriptor, inner });
    Ok(())
}

fn check_capabilities<'a, T: ?Sized>(
    map: &'a BTreeMap<String, Registered<T>>,
    role_field: &str,
    id: &str,
    required: &[String],
) -> Result<&'a T, Error> {
    let entry = map.get(id).ok_or_else(|| {
        Error::new(
            "missing_extension",
            role_field.to_owned(),
            ORIGIN,
            "未注册配置的扩展 ID",
        )
    })?;
    let declared: BTreeSet<&str> = entry
        .descriptor
        .capabilities
        .iter()
        .map(String::as_str)
        .collect();
    for cap in required {
        if !declared.contains(cap.as_str()) {
            return Err(Error::new(
                "missing_capability",
                role_field.to_owned(),
                entry.descriptor.id.clone(),
                format!("缺少必需能力：{cap}"),
            ));
        }
    }
    Ok(entry.inner.as_ref())
}

fn validate_split(train: [usize; 2], test: [usize; 2]) -> Result<(), Error> {
    if train[0] >= train[1] {
        return Err(invalid("train", ORIGIN, "训练区间必须非空且有序"));
    }
    if test[0] >= test[1] {
        return Err(invalid("test", ORIGIN, "测试区间必须非空且有序"));
    }
    if train[1] > test[0] {
        return Err(invalid("test", ORIGIN, "训练区间与测试区间存在重叠"));
    }
    Ok(())
}

#[derive(Default)]
pub struct ExtensionRegistry {
    sources: BTreeMap<String, Registered<dyn Source>>,
    models: BTreeMap<String, Registered<dyn Model>>,
    strategies: BTreeMap<String, Registered<dyn TrainingStrategy>>,
    metrics: BTreeMap<String, Registered<dyn Metric>>,
}

impl ExtensionRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_source(&mut self, source: impl Source + 'static) -> Result<(), Error> {
        let descriptor = source.descriptor();
        insert_extension(
            &mut self.sources,
            ExtensionRole::Source,
            descriptor,
            Box::new(source),
        )
    }

    pub fn register_model(&mut self, model: impl Model + 'static) -> Result<(), Error> {
        let descriptor = model.descriptor();
        insert_extension(
            &mut self.models,
            ExtensionRole::Model,
            descriptor,
            Box::new(model),
        )
    }

    pub fn register_strategy(
        &mut self,
        strategy: impl TrainingStrategy + 'static,
    ) -> Result<(), Error> {
        let descriptor = strategy.descriptor();
        insert_extension(
            &mut self.strategies,
            ExtensionRole::Strategy,
            descriptor,
            Box::new(strategy),
        )
    }

    pub fn register_metric(&mut self, metric: impl Metric + 'static) -> Result<(), Error> {
        let descriptor = metric.descriptor();
        insert_extension(
            &mut self.metrics,
            ExtensionRole::Metric,
            descriptor,
            Box::new(metric),
        )
    }

    pub fn resolve_and_run(
        &self,
        config: &ConsumerConfig,
        required: &RequiredCapabilities,
        package_version: u32,
        train: [usize; 2],
        test: [usize; 2],
    ) -> Result<ConsumerExecution, Error> {
        // 先完成全部存在性与能力门控，再调用数据源扫描。
        let source = check_capabilities(&self.sources, "source", &config.source, &required.source)?;
        let model = check_capabilities(&self.models, "model", &config.model, &required.model)?;
        let strategy = check_capabilities(
            &self.strategies,
            "strategy",
            &config.strategy,
            &required.strategy,
        )?;
        let metric = check_capabilities(&self.metrics, "metric", &config.metric, &required.metric)?;
        validate_split(train, test)?;

        let rows = source.scan()?;
        if test[1] > rows.len() {
            return Err(invalid("test", ORIGIN, "测试区间超出数据源行数"));
        }
        if rows
            .iter()
            .any(|row| !row[0].is_finite() || !row[1].is_finite())
        {
            return Err(invalid("rows", ORIGIN, "数据源包含非有限值"));
        }

        let train_rows = &rows[train[0]..train[1]];
        let test_rows = &rows[test[0]..test[1]];
        let parameters = strategy.fit(train_rows)?;
        if !parameters.slope.is_finite() || !parameters.bias.is_finite() {
            return Err(invalid("parameters", ORIGIN, "拟合参数包含非有限值"));
        }
        let prediction = model.predict(&parameters, test_rows)?;
        if prediction.len() != test_rows.len() || prediction.iter().any(|v| !v.is_finite()) {
            return Err(invalid("prediction", ORIGIN, "预测长度不匹配或含非有限值"));
        }
        let package_json = model.save_package(package_version, &parameters)?;
        let reloaded_params = model.reload_package(package_version, &package_json)?;
        if !reloaded_params.slope.is_finite() || !reloaded_params.bias.is_finite() {
            return Err(invalid("parameters", ORIGIN, "重载参数包含非有限值"));
        }
        let reloaded_prediction = model.predict(&reloaded_params, test_rows)?;
        if reloaded_prediction.len() != test_rows.len()
            || reloaded_prediction.iter().any(|v| !v.is_finite())
        {
            return Err(invalid(
                "reloaded_prediction",
                ORIGIN,
                "重载预测长度不匹配或含非有限值",
            ));
        }
        let report = metric.evaluate(&reloaded_prediction, test_rows)?;
        if report.error.len() != test_rows.len()
            || report.error.iter().any(|v| !v.is_finite())
            || !report.mean_signed_error.is_finite()
            || !report.test_mae.is_finite()
            || !report.test_rmse.is_finite()
        {
            return Err(invalid("metric", ORIGIN, "评估输出长度不匹配或含非有限值"));
        }

        Ok(ConsumerExecution {
            parameters,
            prediction,
            reloaded_prediction,
            error: report.error,
            mean_signed_error: report.mean_signed_error,
            test_mae: report.test_mae,
            test_rmse: report.test_rmse,
        })
    }
}

pub fn validate_registration_set(
    items: &[RegistrationItem],
    config: &ConsumerConfig,
    required: &RequiredCapabilities,
) -> Result<RegistrationStatus, Error> {
    let mut declared: BTreeMap<(ExtensionRole, &str), BTreeSet<&str>> = BTreeMap::new();
    for item in items {
        if item.id.trim().is_empty() {
            return Err(invalid("registrations", ORIGIN, "扩展 ID 不能为空"));
        }
        if item.capabilities.iter().any(|c| c.trim().is_empty()) {
            return Err(invalid("registrations", ORIGIN, "扩展能力名不能为空"));
        }
        let key = (item.role, item.id.as_str());
        if declared.contains_key(&key) {
            return Ok(RegistrationStatus::DuplicateId);
        }
        let caps = item.capabilities.iter().map(String::as_str).collect();
        declared.insert(key, caps);
    }

    let checks = [
        (
            ExtensionRole::Source,
            config.source.as_str(),
            required.source.as_slice(),
        ),
        (
            ExtensionRole::Model,
            config.model.as_str(),
            required.model.as_slice(),
        ),
        (
            ExtensionRole::Strategy,
            config.strategy.as_str(),
            required.strategy.as_slice(),
        ),
        (
            ExtensionRole::Metric,
            config.metric.as_str(),
            required.metric.as_slice(),
        ),
    ];
    for (role, id, req) in checks {
        let Some(caps) = declared.get(&(role, id)) else {
            return Err(Error::new(
                "missing_extension",
                "registrations",
                id.to_owned(),
                "注册集中缺少配置引用的扩展",
            ));
        };
        if req.iter().any(|cap| !caps.contains(cap.as_str())) {
            return Ok(RegistrationStatus::MissingCapability);
        }
    }
    Ok(RegistrationStatus::Accepted)
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsumerInput {
    pub config: ConsumerConfig,
    pub required: RequiredCapabilities,
    pub registrations: Vec<Vec<RegistrationItem>>,
    pub package_version: u32,
    pub columns: Vec<String>,
    pub error_sign: String,
    pub rows: Vec<[f64; 2]>,
    pub train: [usize; 2],
    pub test: [usize; 2],
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ConsumerOutput {
    pub registration_results: Vec<RegistrationStatus>,
    pub parameters: ConsumerParameters,
    pub prediction: Vec<f64>,
    pub reloaded_prediction: Vec<f64>,
    pub error: Vec<f64>,
    pub mean_signed_error: f64,
    pub test_mae: f64,
    pub test_rmse: f64,
}

struct LocalRowsSource {
    descriptor: ExtensionDescriptor,
    rows: Vec<[f64; 2]>,
}

impl Source for LocalRowsSource {
    fn descriptor(&self) -> ExtensionDescriptor {
        self.descriptor.clone()
    }

    fn scan(&self) -> Result<Vec<[f64; 2]>, Error> {
        Ok(self.rows.clone())
    }
}

struct AffineModel {
    descriptor: ExtensionDescriptor,
}

impl Model for AffineModel {
    fn descriptor(&self) -> ExtensionDescriptor {
        self.descriptor.clone()
    }

    fn predict(&self, params: &ConsumerParameters, rows: &[[f64; 2]]) -> Result<Vec<f64>, Error> {
        let mut out = Vec::with_capacity(rows.len());
        for &[x, _] in rows {
            let y = params.slope * x + params.bias;
            if !y.is_finite() {
                return Err(invalid("prediction", &self.descriptor.id, "预测值非有限"));
            }
            out.push(y);
        }
        Ok(out)
    }

    fn save_package(&self, version: u32, params: &ConsumerParameters) -> Result<String, Error> {
        let pkg = AffinePackage {
            version,
            model: self.descriptor.id.clone(),
            parameters: params.clone(),
        };
        pkg.validate()?;
        serde_json::to_string(&pkg)
            .map_err(|e| Error::new("encode", "package", &self.descriptor.id, e.to_string()))
    }

    fn reload_package(
        &self,
        expected_version: u32,
        package_json: &str,
    ) -> Result<ConsumerParameters, Error> {
        let pkg: AffinePackage = serde_json::from_str(package_json)
            .map_err(|e| Error::new("decode", "package", &self.descriptor.id, e.to_string()))?;
        if pkg.version != expected_version || pkg.model != self.descriptor.id {
            return Err(Error::new(
                "invalid_package",
                "version",
                &self.descriptor.id,
                "模型包身份或版本不匹配",
            ));
        }
        pkg.validate()?;
        Ok(pkg.parameters)
    }
}

struct OlsStrategy {
    descriptor: ExtensionDescriptor,
}

impl TrainingStrategy for OlsStrategy {
    fn descriptor(&self) -> ExtensionDescriptor {
        self.descriptor.clone()
    }

    fn fit(&self, train_rows: &[[f64; 2]]) -> Result<ConsumerParameters, Error> {
        if train_rows.len() < 2 {
            return Err(invalid(
                "train",
                &self.descriptor.id,
                "闭式 OLS 至少需要两条样本",
            ));
        }
        let xs: Vec<f64> = train_rows.iter().map(|r| r[0]).collect();
        let ys: Vec<f64> = train_rows.iter().map(|r| r[1]).collect();
        let x_mean = mean(&xs);
        let y_mean = mean(&ys);
        let num = compensated_sum(
            xs.iter()
                .zip(&ys)
                .map(|(&x, &y)| (x - x_mean) * (y - y_mean)),
        );
        let den = compensated_sum(xs.iter().map(|&x| {
            let d = x - x_mean;
            d * d
        }));
        if den == 0.0 || !den.is_finite() {
            return Err(invalid(
                "train",
                &self.descriptor.id,
                "特征方差为零或非有限",
            ));
        }
        let slope = num / den;
        let bias = y_mean - slope * x_mean;
        if !slope.is_finite() || !bias.is_finite() {
            return Err(invalid(
                "parameters",
                &self.descriptor.id,
                "拟合参数超出有限范围",
            ));
        }
        Ok(ConsumerParameters { slope, bias })
    }
}

struct SignedBiasMetric {
    descriptor: ExtensionDescriptor,
}

impl Metric for SignedBiasMetric {
    fn descriptor(&self) -> ExtensionDescriptor {
        self.descriptor.clone()
    }

    fn evaluate(&self, predictions: &[f64], test_rows: &[[f64; 2]]) -> Result<MetricReport, Error> {
        if predictions.len() != test_rows.len() || predictions.is_empty() {
            return Err(invalid(
                "metric",
                &self.descriptor.id,
                "预测与测试标签长度不匹配",
            ));
        }
        let error: Vec<f64> = predictions
            .iter()
            .zip(test_rows)
            .map(|(&p, &[_, y])| p - y)
            .collect();
        let mean_signed_error = mean(&error);
        let (test_mae, test_rmse) = mae_rmse(error.iter().copied(), error.len());
        Ok(MetricReport {
            error,
            mean_signed_error,
            test_mae,
            test_rmse,
        })
    }
}

fn find_descriptor(
    items: &[RegistrationItem],
    role: ExtensionRole,
    id: &str,
) -> Result<ExtensionDescriptor, Error> {
    items
        .iter()
        .find(|item| item.role == role && item.id == id)
        .cloned()
        .ok_or_else(|| {
            Error::new(
                "missing_extension",
                "registrations",
                id.to_owned(),
                "已通过注册集中缺少配置扩展",
            )
        })
}

pub fn run_consumer(input: &ConsumerInput) -> Result<ConsumerOutput, Error> {
    if input.columns.len() != 2
        || input.columns[0].trim().is_empty()
        || input.columns[1].trim().is_empty()
        || input.columns[0] == input.columns[1]
    {
        return Err(invalid(
            "columns",
            ORIGIN,
            "离线消费端需要两个非空且不同的列名",
        ));
    }
    if input.error_sign != "prediction_minus_target" {
        return Err(invalid(
            "error_sign",
            ORIGIN,
            "error_sign 必须为 prediction_minus_target",
        ));
    }
    if input.registrations.is_empty() {
        return Err(invalid("registrations", ORIGIN, "注册测试矩阵不能为空"));
    }

    let mut registration_results = Vec::with_capacity(input.registrations.len());
    let mut accepted_set: Option<&[RegistrationItem]> = None;
    for items in &input.registrations {
        let status = validate_registration_set(items, &input.config, &input.required)?;
        if status == RegistrationStatus::Accepted && accepted_set.is_none() {
            accepted_set = Some(items.as_slice());
        }
        registration_results.push(status);
    }

    let accepted = accepted_set
        .ok_or_else(|| invalid("registrations", ORIGIN, "注册矩阵中没有通过门控的扩展组合"))?;
    let mut registry = ExtensionRegistry::new();
    registry.register_source(LocalRowsSource {
        descriptor: find_descriptor(accepted, ExtensionRole::Source, &input.config.source)?,
        rows: input.rows.clone(),
    })?;
    registry.register_model(AffineModel {
        descriptor: find_descriptor(accepted, ExtensionRole::Model, &input.config.model)?,
    })?;
    registry.register_strategy(OlsStrategy {
        descriptor: find_descriptor(accepted, ExtensionRole::Strategy, &input.config.strategy)?,
    })?;
    registry.register_metric(SignedBiasMetric {
        descriptor: find_descriptor(accepted, ExtensionRole::Metric, &input.config.metric)?,
    })?;

    let exec = registry.resolve_and_run(
        &input.config,
        &input.required,
        input.package_version,
        input.train,
        input.test,
    )?;

    Ok(ConsumerOutput {
        registration_results,
        parameters: exec.parameters,
        prediction: exec.prediction,
        reloaded_prediction: exec.reloaded_prediction,
        error: exec.error,
        mean_signed_error: exec.mean_signed_error,
        test_mae: exec.test_mae,
        test_rmse: exec.test_rmse,
    })
}
