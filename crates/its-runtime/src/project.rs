//! CPU 项目的三端共享入口。模型和求解器仅按已装配的规范 ID 分派，项目不能执行脚本。

mod models;
mod number;
mod output;
mod preprocess;
mod search;
mod solver;

use std::collections::{BTreeMap, btree_map};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

pub use its_core::RunContext;
use its_core::{Error, MemoryPermit, Object};
use output::Output;
pub use output::RunResult;
pub use search::Search;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::publication::hex;
use its_models::{dlinear::ID as DLINEAR, ridge::ID as RIDGE};

pub const DEFAULT_BYTES: usize = 256 << 20;
const NSGA: &str = "optimization:solver:NSGA2";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Operation {
    Transform,
    Train,
    Load,
    FixedPopulation,
    Zdt1,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Project {
    schema_version: u32,
    run_id: String,
    id: String,
    operation: Operation,
    device: Option<String>,
    input: PathBuf,
    package: Option<PathBuf>,
    search: Option<Object<Search>>,
    response: Option<Object<search::Calibration>>,
}

fn invalid(code: &'static str, field: &str, reason: &str) -> Error {
    Error::new(code, field, "project", reason)
}

impl Project {
    fn check(&self, ctx: &RunContext) -> Result<(), Error> {
        if self.schema_version != 1 {
            return Err(invalid(
                "unsupported_version",
                "schema_version",
                "仅支持项目格式 1",
            ));
        }
        if self.run_id.trim().is_empty() || self.run_id.chars().any(char::is_control) {
            return Err(invalid(
                "invalid_config",
                "run_id",
                "运行标识为空或含控制字符",
            ));
        }
        if self.device.as_deref().is_some_and(|s| s != "cpu") {
            return Err(invalid("unsupported_device", "device", "项目只装配了 CPU"));
        }
        let valid = match self.id.as_str() {
            RIDGE | DLINEAR => matches!(self.operation, Operation::Train | Operation::Load),
            NSGA => matches!(self.operation, Operation::FixedPopulation | Operation::Zdt1),
            id if preprocess::supports(id) => self.operation == Operation::Transform,
            _ => return Err(invalid("unknown_algorithm", "id", "未装配这个规范 ID")),
        };
        if !valid {
            return Err(invalid(
                "unsupported_capability",
                "operation",
                "算法不支持此任务",
            ));
        }
        match (&self.search, &self.response) {
            (None, None) => {}
            (Some(search), Some(response))
                if self.id == RIDGE && self.operation == Operation::Train =>
            {
                response.0.check(&search.0, ctx)?;
            }
            _ => {
                return Err(invalid(
                    "unsupported_capability",
                    if self.search.is_some() {
                        "search"
                    } else {
                        "response"
                    },
                    "只有 Ridge 训练项目可同时指定独立响应标定和候选搜索",
                ));
            }
        }
        if self.package.is_some() != (self.operation == Operation::Load) {
            return Err(invalid(
                "conflict",
                "package",
                "仅加载任务需要且必须给出推理包",
            ));
        }
        for (field, path) in [
            ("input", Some(&self.input)),
            ("package", self.package.as_ref()),
        ] {
            if let Some(path) = path {
                let raw = path.as_os_str().as_encoded_bytes();
                if raw.is_empty()
                    || (!path.is_absolute() && (path.has_root() || raw.get(1) == Some(&b':')))
                {
                    return Err(invalid(
                        "invalid_config",
                        field,
                        "需要绝对路径或相对项目文件的路径",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// 原文与解码树同时存活。先按文件长度准入，包括逐个短元素的容器节点和解析暂存。
struct Snapshot {
    bytes: Vec<u8>,
    _permit: MemoryPermit,
}

impl Snapshot {
    fn read(path: &Path, field: &'static str, ctx: &RunContext) -> Result<Self, Error> {
        ctx.check()?;
        let error = || {
            let code = if field == "project" {
                "read_project"
            } else {
                "read_input"
            };
            invalid(code, field, "不能读取普通文件或读取期间长度改变")
        };
        // 管道在 open 就可能阻塞；打开前排除特殊文件，随后仍以句柄的元数据为准。
        if !path.is_file() {
            return Err(error());
        }
        let mut file = File::open(path).map_err(|_| error())?;
        let meta = file.metadata().map_err(|_| error())?;
        if !meta.is_file() {
            return Err(error());
        }
        let n = usize::try_from(meta.len()).map_err(|_| error())?;
        let bytes = n
            .checked_mul(256)
            .and_then(|n| n.checked_add(8192))
            .ok_or_else(|| invalid("resource_exhausted", field, "文件解码空间溢出"))?;
        let permit = ctx.reserve(bytes)?;
        let mut data = vec![0; n];
        for part in data.chunks_mut(64 << 10) {
            ctx.check()?;
            file.read_exact(part).map_err(|_| error())?;
        }
        if file.read(&mut [0]).map_err(|_| error())? != 0 {
            return Err(error());
        }
        ctx.check()?;
        Ok(Self {
            bytes: data,
            _permit: permit,
        })
    }
}

// 和 Serde 派生结构体一样，在读取第二个值之前拒绝重复键。动态键不能用 duplicate_field 的静态参数。
fn vacant_field<T, E: serde::de::Error>(
    fields: &mut BTreeMap<String, T>,
    key: String,
) -> Result<btree_map::VacantEntry<'_, String, T>, E> {
    match fields.entry(key) {
        btree_map::Entry::Vacant(entry) => Ok(entry),
        btree_map::Entry::Occupied(entry) => {
            Err(E::custom(format_args!("duplicate field `{}`", entry.key())))
        }
    }
}

fn decode<'a, T: Deserialize<'a>>(input: &'a [u8]) -> Result<T, Error> {
    let mut de = serde_json::Deserializer::from_slice(input);
    let Object(value) = serde_path_to_error::deserialize(&mut de).map_err(|err| {
        let message = err.inner().to_string();
        let field = crate::config::field_path(err.path().to_string(), &message);
        let reason = if message.starts_with("missing field `") {
            "项目输入缺少必需字段"
        } else if message.starts_with("unknown field `") || message.starts_with("unknown map key `")
        {
            "项目输入含不支持的字段"
        } else if message.starts_with("duplicate field `") {
            "项目输入字段重复"
        } else {
            "项目输入字段、类型或数值不符"
        };
        invalid("invalid_data", &field, reason)
    })?;
    de.end()
        .map_err(|_| invalid("invalid_data", "input", "项目输入末尾存在多余内容"))?;
    Ok(value)
}

/// 在调用者的请求中重放。相对路径始终相对项目文件，训练包只在本次运行内保存与重载。
pub fn run(path: &Path, ctx: &RunContext) -> Result<RunResult, Error> {
    let reading = |mut error: Error| {
        error.stage = Some("project");
        error
    };
    let mut project = Snapshot::read(path, "project", ctx).map_err(reading)?;
    let text = std::str::from_utf8(&project.bytes)
        .map_err(|_| reading(invalid("invalid_toml", "project", "配置必须是 UTF-8")))?;
    let config: Project = crate::config::parse(text, Path::new("project")).map_err(reading)?;
    let root = path.parent().unwrap_or(Path::new(""));
    let mut stage = "configuration";
    let result = (|| {
        config.check(ctx)?;
        stage = "input";
        let input = Snapshot::read(&root.join(&config.input), "input", ctx)?;
        let mut out = Output::new(ctx)?;
        let id = config.id.as_str();
        let op = config.operation;
        let data = &input.bytes;
        match op {
            Operation::Transform => {
                stage = "transform";
                preprocess::run(id, data, ctx, &mut out)?;
            }
            Operation::FixedPopulation | Operation::Zdt1 => {
                stage = "solve";
                solver::run(op, data, ctx, &mut out)?;
            }
            Operation::Train => {
                stage = "train";
                let temporary = tempfile::tempdir()
                    .map_err(|_| invalid("invalid_package", "directory", "无法建立私有包目录"))?;
                models::run(id, op, data, &temporary.path().join("model"), ctx, &mut out)?;
                if let (Some(search), Some(response)) = (&config.search, &config.response) {
                    stage = "search";
                    response.0.solve(
                        &search.0,
                        &temporary.path().join("response"),
                        ctx,
                        &mut out,
                    )?;
                }
                stage = "cleanup";
                temporary.close().map_err(|_| {
                    invalid("invalid_package", "directory", "无法移除本次运行的临时包")
                })?;
            }
            Operation::Load => {
                stage = "load";
                let package = root.join(config.package.as_ref().expect("已预验包路径"));
                models::run(id, op, data, &package, ctx, &mut out)?;
            }
        }
        stage = "output";
        ctx.check()?;
        out.finish(
            &config,
            hex(Sha256::digest(&project.bytes).into()),
            hex(Sha256::digest(data).into()),
            project._permit.split_off(config.run_id.capacity())?,
        )
    })();
    match result {
        Ok(mut output) => {
            output.run_id = config.run_id;
            Ok(output)
        }
        Err(mut error) => {
            error.stage = Some(stage);
            if !config.run_id.trim().is_empty() && !config.run_id.chars().any(char::is_control) {
                error.run_id = Some(config.run_id.into_boxed_str());
            }
            Err(error)
        }
    }
}
