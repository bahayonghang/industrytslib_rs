use crate::registry::{Entry, PREDICT};
use crate::{Capability, Error, Runtime};
use its_core::Object;
use its_models::{Expected, PackageKind, Predictor, check_package};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Project {
    schema_version: u32,
    model: Object<Model>,
    #[serde(default)]
    runtime: Object<Resources>,
    package: Option<Object<Package>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    task: String,
    id: Option<String>,
    name: Option<String>,
    implementation_version: String,
    capability: String,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Resources {
    device: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Package {
    path: PathBuf,
    kind: PackageKind,
    columns: Vec<String>,
    transforms: Vec<String>,
    partitions: Vec<String>,
}

impl Package {
    fn validate(&self, origin: &Path) -> Result<(), Error> {
        let bad = |field, reason| {
            Error::new(
                "invalid_package_config",
                field,
                origin.display().to_string(),
                reason,
            )
        };
        let raw = self.path.as_os_str().as_encoded_bytes();
        if raw.is_empty()
            || (!self.path.is_absolute() && (self.path.has_root() || raw.get(1) == Some(&b':')))
        {
            return Err(bad("package.path", "需要绝对路径或相对项目文件的路径"));
        }
        for (field, names, required) in [
            ("package.columns", &self.columns, true),
            ("package.transforms", &self.transforms, false),
            ("package.partitions", &self.partitions, true),
        ] {
            let mut seen = std::collections::HashSet::new();
            if (required && names.is_empty())
                || names
                    .iter()
                    .any(|name| name.trim().is_empty() || !seen.insert(name))
            {
                return Err(bad(field, "名称缺失、为空或重复"));
            }
        }
        Ok(())
    }
}

// 重复键在 TOML 语法树中会被丢弃。仅为定位诊断，临时改名并按原偏移找回所属表。
fn duplicate_key(text: &str, span: std::ops::Range<usize>) -> Option<String> {
    let raw = text.get(span.clone())?;
    let key = toml::from_str::<toml::Table>(&format!("{raw}=0"))
        .ok()?
        .into_iter()
        .next()?
        .0;
    // TOML 单键不能跨行，解码也不会增加字节数。比最长行多一个字节就不会撞到任何已有键。
    let width = text.lines().map(str::len).max()? + 1;
    let mut diagnostic = String::with_capacity(text.len() - span.len() + width);
    diagnostic.push_str(&text[..span.start]);
    diagnostic.extend(std::iter::repeat_n('_', width));
    diagnostic.push_str(&text[span.end..]);
    let (root, _) = toml::de::DeTable::parse_recoverable(&diagnostic);
    for (name, value) in root.get_ref() {
        if name.span().start == span.start {
            return Some(key);
        }
        if let toml::de::DeValue::Table(table) = value.get_ref()
            && table.keys().any(|k| k.span().start == span.start)
        {
            return Some(format!("{}.{key}", name.get_ref()));
        }
    }
    None
}

fn syntax_field(text: &str, error: &toml::de::Error) -> String {
    if error.message().starts_with("duplicate key")
        && let Some(field) = error.span().and_then(|span| duplicate_key(text, span))
    {
        return field;
    }
    let offset = error.span().map_or(0, |span| span.start);
    let start = text[..offset].rfind('\n').map_or(0, |i| i + 1);
    format!(
        "line {} column {}",
        text[..start].lines().count() + 1,
        text[start..offset].chars().count() + 1
    )
}

/// 缺键和重复键的错误路径停在父对象。只提取键名，不转发包含输入值的原文。
pub(crate) fn field_path(mut field: String, message: &str) -> String {
    let duplicate = message.strip_prefix("duplicate field `");
    let key = if let Some(rest) = duplicate {
        // 动态列名中也可以有反引号。
        rest.rsplit_once('`').map(|(key, _)| key)
    } else if message.starts_with("missing field `") || message.starts_with("unknown field `") {
        message.split('`').nth(1)
    } else {
        None
    };
    if let Some(key) = key {
        if field == "." || field == "?" {
            return key.to_owned();
        }
        if duplicate.is_some()
            || message.starts_with("missing field")
            || field.rsplit('.').next() != Some(key)
        {
            field.truncate(field.trim_end_matches(".?").len());
            field.push('.');
            field.push_str(key);
        }
    }
    field
}

pub(crate) fn parse<T: serde::de::DeserializeOwned>(text: &str, origin: &Path) -> Result<T, Error> {
    let de = toml::de::Deserializer::parse(text).map_err(|error| {
        Error::new(
            "invalid_toml",
            syntax_field(text, &error),
            origin.display().to_string(),
            "TOML 语法错误或重复键",
        )
    })?;
    serde_path_to_error::deserialize(de).map_err(|error| {
        let message = error.inner().message();
        let field = field_path(error.path().to_string(), message);
        let (code, reason) = if message.starts_with("unknown field") {
            ("unknown_field", "不支持此字段")
        } else if message.starts_with("missing field") {
            ("missing_field", "缺少必需字段")
        } else {
            ("invalid_type", "字段类型或取值不符")
        };
        Error::new(code, field, origin.display().to_string(), reason)
    })
}

impl<'a> Runtime<'a> {
    /// 检查文件并查询可用性；检查成功不表示目标模型已实现。
    pub fn check(&self, path: impl AsRef<Path>) -> Result<Capability, Error> {
        let path = path.as_ref();
        self.check_str(&read_project(path)?, path)
    }

    /// origin 指向声明项目的文件，包路径相对此文件解析。
    pub fn check_str(&self, text: &str, origin: &Path) -> Result<Capability, Error> {
        let (entry, _) = self.resolve(text, origin)?;
        Ok(entry.describe())
    }

    /// 只构造无包的第三方预测器，包清单预验不能代替加载器。
    pub fn build(&self, path: impl AsRef<Path>) -> Result<Box<dyn Predictor>, Error> {
        let path = path.as_ref();
        let (entry, key) = self.resolve(&read_project(path)?, path)?;
        let factory = entry.factory.as_ref().ok_or_else(|| {
            Error::new(
                "not_implemented",
                key,
                path.display().to_string(),
                "只有目录说明，没有预测工厂",
            )
        })?;
        Ok(factory())
    }

    fn resolve(&self, text: &str, origin: &Path) -> Result<(&Entry<'a>, &'static str), Error> {
        let project: Project = parse(text, origin)?;
        let err =
            |code, field, reason| Error::new(code, field, origin.display().to_string(), reason);
        if project.schema_version != 1 {
            return Err(err(
                "unsupported_version",
                "schema_version",
                "仅支持项目格式 1",
            ));
        }
        let Object(model) = project.model;
        let (id, key) = match (model.id.as_deref(), model.name.as_deref()) {
            (Some(id), None) => (id, "model.id"),
            (None, Some(name)) => (name, "model.name"),
            (None, None) => return Err(err("missing_field", "model.id", "需要规范 ID 或名称")),
            (Some(_), Some(_)) => {
                return Err(err("conflict", "model.name", "不能同时指定 id 和 name"));
            }
        };
        let mut candidates = self
            .entries
            .iter()
            .filter(|entry| entry.matches(id))
            .peekable();
        if candidates.peek().is_none() {
            return Err(err("unknown_algorithm", key, "未注册的算法或别名"));
        }
        let mut task = candidates
            .filter(|entry| entry.task == model.task)
            .peekable();
        if task.peek().is_none() {
            return Err(err("task_mismatch", "model.task", "任务与算法不匹配"));
        }
        let entry = task
            .find(|entry| entry.descriptor.implementation_version == model.implementation_version)
            .ok_or_else(|| {
                err(
                    "incompatible_version",
                    "model.implementation_version",
                    "未注册该实现版本",
                )
            })?;
        if model.capability != PREDICT {
            return Err(err(
                "unsupported_capability",
                "model.capability",
                "该目录项没有所请求的能力",
            ));
        }
        match project.runtime.0.device.as_deref() {
            None | Some("cpu") => (),
            Some("cuda") => {
                return Err(err(
                    "missing_feature",
                    "runtime.device",
                    "当前构建不含 CUDA",
                ));
            }
            _ => return Err(err("invalid_device", "runtime.device", "未知设备")),
        }
        if let Some(Object(package)) = project.package {
            package.validate(origin)?;
            let directory = origin.parent().unwrap_or(Path::new("")).join(&package.path);
            check_package(
                &directory,
                &Expected {
                    id: entry.descriptor.id,
                    task: entry.task,
                    implementation_version: entry.descriptor.implementation_version,
                    kind: package.kind,
                    columns: &package.columns,
                    transforms: &package.transforms,
                    partitions: &package.partitions,
                },
            )?;
            if entry.factory.is_some() {
                return Err(err(
                    "unsupported_package",
                    "package.path",
                    "该工厂不支持加载模型包",
                ));
            }
        }
        Ok((entry, key))
    }
}

fn read_project(path: &Path) -> Result<String, Error> {
    std::fs::read_to_string(path).map_err(|e| {
        Error::new(
            "read_project",
            "project",
            path.display().to_string(),
            e.to_string(),
        )
    })
}
