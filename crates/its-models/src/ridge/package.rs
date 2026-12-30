use std::fs;
use std::path::Path;

use its_core::{Error, MemoryPermit, RunContext};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

use super::{ID, RidgeModel, RidgePlan, Standardize, Structure};
use crate::{
    Expected, FileSpec, MANIFEST, PackageKind, PackagePin, checked_manifest, invalid,
    payload::{encode, read_object, write},
};

mod weights;

#[cfg(test)]
mod tests;

#[derive(Serialize)]
struct Weights<C, I> {
    coefficients: C,
    intercept: I,
}

// 载荷、JSON 字符串/浮点解析暂存和解码后的数组必须同时容纳，先取得整份许可。
fn reserve(
    file: &FileSpec,
    per_byte: usize,
    extra: usize,
    ctx: &RunContext,
) -> Result<MemoryPermit, Error> {
    let bytes = usize::try_from(file.length)
        .ok()
        .and_then(|n| n.checked_mul(per_byte))
        .and_then(|n| n.checked_add(extra))
        .ok_or_else(|| Error::new("invalid_package", "length", &file.path, "解码大小溢出"))?;
    ctx.reserve(bytes)
}

fn read<T: DeserializeOwned>(
    dir: &Path,
    file: &FileSpec,
    ctx: &RunContext,
) -> Result<(T, MemoryPermit), Error> {
    // 元数据只含字符串列表和数值向量。按每个源字节两个 String 计，覆盖最短元素、扩容和解析暂存。
    let permit = reserve(file, 2 * size_of::<String>(), 0, ctx)?;
    Ok((read_object(dir, file, &file.path, ctx)?, permit))
}

impl RidgeModel {
    // 依次编码各份 JSON；浮点按最长十进制表示，名字按转义上界，计入 Vec 增长和清单临时对象。
    fn encoding_bytes(&self, package_id: &str) -> usize {
        use std::num::Saturating as Count;

        let names = self
            .plan
            .columns
            .iter()
            .chain(&self.plan.structure.target_columns);
        let metadata = names.fold(Count(package_id.len()) * Count(16), |sum, name| {
            sum + Count(64) + Count(name.len()) * Count(16)
        });
        let weights = Count(self.plan.output_size()) * (Count(self.plan.input_size()) + Count(1));
        let values = weights + Count(self.plan.columns.len()) * Count(2);
        (Count(8192) + metadata + values * Count(64)).0
    }

    /// 在请求配额内编码推理包；模型和包 ID 由调用方持有。
    pub fn save_with_context(
        &self,
        directory: &Path,
        package_id: &str,
        ctx: &RunContext,
    ) -> Result<(), Error> {
        ctx.check()?;
        let _encoding = ctx.reserve(self.encoding_bytes(package_id))?;
        self.save_bundle(directory, package_id, || ctx.check())
    }

    /// 在新目录导出推理状态。清单最后写入，绝不覆盖已存在的包。
    pub fn save(&self, directory: &Path, package_id: &str) -> Result<(), Error> {
        self.save_bundle(directory, package_id, || Ok(()))
    }

    fn save_bundle(
        &self,
        directory: &Path,
        package_id: &str,
        check: impl Fn() -> Result<(), Error>,
    ) -> Result<(), Error> {
        if package_id.trim().is_empty() {
            return Err(invalid("package_id", "包 ID 不能为空"));
        }
        check()?;
        fs::create_dir(directory).map_err(|e| invalid("directory", e.to_string()))?;
        // 只登记独占写入成功的三份载荷和清单。目录内可能出现别人的文件，不能递归删除。
        let mut created = [""; 4];
        let mut count = 0;
        let result = self.encode_bundle(package_id, |name, bytes| {
            // 编码和落盘都可能耗时；写清单前和开始下一份编码前都要检查。
            check()?;
            let file = write(directory, name, bytes)?;
            created[count] = name;
            count += 1;
            check()?;
            Ok(file)
        });
        result.map_err(|mut error| {
            for name in created[..count].iter().rev() {
                if let Err(e) = fs::remove_file(directory.join(name)) {
                    error.reason.push_str(&format!("；清理 {name} 失败：{e}"));
                }
            }
            if let Err(e) = fs::remove_dir(directory) {
                error.reason.push_str(&format!("；清理包目录失败：{e}"));
            }
            error
        })
    }

    fn encode_bundle(
        &self,
        package_id: &str,
        mut store: impl FnMut(&'static str, &[u8]) -> Result<Value, Error>,
    ) -> Result<(), Error> {
        let structure = store(
            "structure.json",
            &encode("structure.json", &self.plan.structure)?,
        )?;
        let transform = store(
            "transform.json",
            &encode("transform.json", &self.plan.transform.params)?,
        )?;
        let weights = store(
            "weights.json",
            &encode(
                "weights.json",
                &Weights {
                    coefficients: self.regression.coefficients(),
                    intercept: self.regression.intercept(),
                },
            )?,
        )?;
        let manifest = json!({
            "schema_version": 1, "package_id": package_id, "kind": "inference",
            "id": ID, "task": "regressor", "implementation_version": "1",
            "structure_version": 1, "columns": self.plan.columns,
            "structure": structure,
            "transforms": [{"name": "standardize", "file": transform}],
            "partitions": [{"name": "main", "file": weights}],
        });
        store(MANIFEST, &encode(MANIFEST, &manifest)?)?;
        Ok(())
    }

    /// 仅加载通过预验的不可变推理包。结构和输入顺序来自本次任务的配置。
    pub fn load(
        directory: &Path,
        columns: Vec<String>,
        expected: &Structure,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        Self::load_expected(directory, &columns, expected, None, ctx)
    }

    /// 从发布记录指定的清单加载，不接受同目录下其他合法版本的清单。
    pub fn load_pinned(
        directory: &Path,
        columns: &[String],
        expected: &Structure,
        pin: PackagePin<'_>,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        Self::load_expected(directory, columns, expected, Some(pin), ctx)
    }

    fn load_expected(
        directory: &Path,
        columns: &[String],
        expected: &Structure,
        pin: Option<PackagePin<'_>>,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        let index = expected.target_index(columns, ctx)?;
        let (manifest, manifest_permit) = checked_manifest(
            directory,
            &Expected {
                id: ID,
                task: "regressor",
                implementation_version: "1",
                kind: PackageKind::Inference,
                columns,
                transforms: &["standardize".into()],
                partitions: &["main".into()],
            },
            Some(ctx),
            pin,
        )?;
        let columns = manifest.columns;
        #[cfg(test)]
        tests::replace_after_check(directory);
        let structure_path = &manifest.structure.0.path;
        let transform_path = &manifest.transforms[0].0.file.0.path;
        let weights_path = &manifest.partitions[0].0.file.0.path;
        let mut manifest_budget = manifest_permit.expect("指定上下文的清单必有解码许可");
        let (structure, mut plan_budget) =
            read::<Structure>(directory, &manifest.structure.0, ctx)?;
        if &structure != expected {
            return Err(Error::new(
                "invalid_package",
                "structure",
                structure_path,
                "输入窗口、输出顺序或模型参数与配置不一致",
            ));
        }
        ctx.check()?;
        let (transform, mut transform_budget) =
            read::<Standardize>(directory, &manifest.transforms[0].0.file.0, ctx)?;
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
        let transform = transform
            .fitted(ctx, |n| transform_budget.split_off(n))
            .map_err(package_error)?;
        drop(transform_budget);
        // 列序和结构均与预检配置一致，复用其目标索引；两组列名各自承接解码许可。
        let plan = RidgePlan::build(
            columns,
            structure,
            transform,
            index,
            ctx,
            |names, targets| {
                Ok((
                    manifest_budget.split_off(names)?,
                    plan_budget.split_off(targets)?,
                ))
            },
        )
        .map_err(package_error)?;
        drop(plan_budget);
        let regression = weights::load(
            directory,
            &manifest.partitions[0].0.file.0,
            plan.input_size(),
            plan.output_size(),
            ctx,
        )?;
        if !plan.structure.fit_intercept {
            for block in regression.intercept().chunks(4096) {
                ctx.check()?;
                if block.iter().any(|&v| v != 0.) {
                    return Err(Error::new(
                        "invalid_package",
                        "intercept",
                        weights_path,
                        "禁用截距时偏置必须为零",
                    ));
                }
            }
        }
        ctx.check()?;
        Ok(Self { plan, regression })
    }
}
