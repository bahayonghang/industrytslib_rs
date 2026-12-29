use std::fmt::Write as _;
use std::fs;
use std::io::{BufReader, Write};
use std::path::Path;

use its_core::{Error, Object, RunContext};
use its_ml::ridge::Ridge;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{ID, RidgeModel, RidgePlan, Standardize, Structure};
use crate::{Expected, MANIFEST, PackageKind, checked_manifest, invalid, open_file, parse_error};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Weights<C, I> {
    coefficients: C,
    intercept: I,
}

fn read<T: DeserializeOwned>(dir: &Path, path: &str) -> Result<T, Error> {
    let file = open_file(&dir.join(path), path)?;
    let mut input = serde_json::Deserializer::from_reader(BufReader::new(file));
    let Object(value) = serde_path_to_error::deserialize(&mut input).map_err(|e| {
        let mut error = parse_error(e);
        error.origin = path.to_owned();
        error
    })?;
    input
        .end()
        .map_err(|_| Error::new("invalid_package", path, path, "文件末尾存在多余内容"))?;
    Ok(value)
}

fn write(dir: &Path, path: &str, value: &impl Serialize) -> Result<Value, Error> {
    let data = serde_json::to_vec(value).map_err(|_| invalid(path, "无法编码 Ridge 文件"))?;
    fs::File::create_new(dir.join(path))
        .and_then(|mut file| file.write_all(&data))
        .map_err(|e| invalid(path, e.to_string()))?;
    let mut sha256 = String::with_capacity(64);
    for byte in Sha256::digest(&data) {
        write!(sha256, "{byte:02x}").expect("写入字符串不会失败");
    }
    Ok(json!({"path": path, "length": data.len(), "sha256": sha256}))
}

impl RidgeModel {
    /// 在新目录导出推理状态。清单最后写入，绝不覆盖已存在的包。
    pub fn save(&self, directory: &Path, package_id: &str) -> Result<(), Error> {
        if package_id.trim().is_empty() {
            return Err(invalid("package_id", "包 ID 不能为空"));
        }
        fs::create_dir(directory).map_err(|e| invalid("directory", e.to_string()))?;
        let structure = write(directory, "structure.json", &self.plan.structure)?;
        let transform = write(directory, "transform.json", &self.plan.transform.params)?;
        let weights = write(
            directory,
            "weights.json",
            &Weights {
                coefficients: self.regression.coefficients(),
                intercept: self.regression.intercept(),
            },
        )?;
        let manifest = json!({
            "schema_version": 1, "package_id": package_id, "kind": "inference",
            "id": ID, "task": "regressor", "implementation_version": "1",
            "structure_version": 1, "columns": self.plan.columns,
            "structure": structure,
            "transforms": [{"name": "standardize", "file": transform}],
            "partitions": [{"name": "main", "file": weights}],
        });
        let file = fs::File::create_new(directory.join(MANIFEST))
            .map_err(|e| invalid(MANIFEST, e.to_string()))?;
        serde_json::to_writer(file, &manifest).map_err(|e| invalid(MANIFEST, e.to_string()))
    }

    /// 仅加载通过预验的不可变推理包。结构和输入顺序来自本次任务的配置。
    pub fn load(
        directory: &Path,
        columns: Vec<String>,
        expected: &Structure,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        let manifest = checked_manifest(
            directory,
            &Expected {
                id: ID,
                task: "regressor",
                implementation_version: "1",
                kind: PackageKind::Inference,
                columns: &columns,
                transforms: &["standardize".into()],
                partitions: &["main".into()],
            },
        )?;
        let structure_path = &manifest.structure.0.path;
        let transform_path = &manifest.transforms[0].0.file.0.path;
        let weights_path = &manifest.partitions[0].0.file.0.path;
        let structure: Structure = read(directory, structure_path)?;
        if &structure != expected {
            return Err(Error::new(
                "invalid_package",
                "structure",
                structure_path,
                "输入窗口、输出顺序或模型参数与配置不一致",
            ));
        }
        ctx.check()?;
        let transform: Standardize = read(directory, transform_path)?;
        let package_error = |e: Error| {
            if e.code != "invalid_ridge" {
                return e;
            }
            let path = match e.field.as_str() {
                "fit_range" | "mean" | "scale" => transform_path,
                _ => structure_path,
            };
            Error::new("invalid_package", e.field, path, e.reason)
        };
        let transform = transform.into_fitted(ctx).map_err(package_error)?;
        let plan = RidgePlan::new(columns, structure, transform, ctx).map_err(package_error)?;
        let weights: Weights<Vec<Vec<f64>>, Vec<f64>> = read(directory, weights_path)?;
        let bad_weights =
            |field: &str, reason: &str| Error::new("invalid_package", field, weights_path, reason);
        let regression =
            Ridge::from_parts(weights.coefficients, weights.intercept, ctx).map_err(|e| {
                if e.code == "invalid_ridge" {
                    bad_weights(&e.field, &e.reason)
                } else {
                    e
                }
            })?;
        if regression.coefficients().len() != plan.output_size()
            || regression.coefficients()[0].len() != plan.input_size()
        {
            return Err(bad_weights(
                "coefficients",
                "系数维度与输入窗口或预测步不匹配",
            ));
        }
        if !plan.structure.fit_intercept && regression.intercept().iter().any(|&v| v != 0.) {
            return Err(bad_weights("intercept", "禁用截距时偏置必须为零"));
        }
        ctx.check()?;
        Ok(Self { plan, regression })
    }
}
