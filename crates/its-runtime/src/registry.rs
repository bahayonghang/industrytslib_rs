use crate::Error;
use serde::Serialize;

/// 规范 ID 的三个分段分别为领域、任务和名称。版本不参与名称解析。
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Descriptor {
    pub id: &'static str,
    pub implementation_version: &'static str,
    pub aliases: &'static [&'static str],
}

/// 单行数值预测扩展。声明目录项本身不会获得此能力。
pub trait Predictor {
    fn predict(&self, input: &[f64]) -> Result<f64, Error>;
}

#[derive(Debug, Serialize)]
pub struct Capability {
    pub schema_version: u32,
    pub id: &'static str,
    pub task: &'static str,
    pub implementation_version: &'static str,
    pub aliases: &'static [&'static str],
    pub capabilities: &'static [&'static str],
    pub callable: bool,
    pub unavailable: Option<&'static str>,
}

type Factory<'a> = Box<dyn Fn() -> Result<Box<dyn Predictor>, Error> + 'a>;

pub(crate) struct Entry<'a> {
    pub descriptor: Descriptor,
    pub task: &'static str,
    pub name: &'static str,
    pub factory: Option<Factory<'a>>,
}

impl Entry<'_> {
    pub fn describe(&self) -> Capability {
        Capability {
            schema_version: 1,
            id: self.descriptor.id,
            task: self.task,
            implementation_version: self.descriptor.implementation_version,
            aliases: self.descriptor.aliases,
            capabilities: &["predict"],
            callable: self.factory.is_some(),
            unavailable: self.factory.is_none().then_some("not_implemented"),
        }
    }

    pub fn matches(&self, id: &str) -> bool {
        self.descriptor.id == id || self.name == id || self.descriptor.aliases.contains(&id)
    }
}

pub struct Registry<'a> {
    entries: Vec<Entry<'a>>,
}

pub struct Runtime<'a> {
    pub(crate) entries: Vec<Entry<'a>>,
}

impl<'a> Registry<'a> {
    /// 只列出已定义配置契约的条目，不把 Python 清单转换成 Rust 工厂。
    pub fn builtin() -> Self {
        let mut registry = Self {
            entries: Vec::new(),
        };
        for (id, aliases) in [
            ("MLTrainer:regressor:Ridge", &[][..]),
            ("time_series:forecasting:DLinear", &[][..]),
            ("time_series:forecasting:Forecasting_LSTM", &[][..]),
            ("time_series:soft_sensor:VanillaLSTM", &["LSTM"][..]),
        ] {
            registry
                .insert(
                    Descriptor {
                        id,
                        implementation_version: "1",
                        aliases,
                    },
                    None,
                )
                .expect("内置目录定义冲突");
        }
        registry
    }

    /// 只能为第三方命名空间添加带实际构造器的能力，不能注入可用性标记。
    pub fn register_predictor<P: Predictor + 'static>(
        &mut self,
        descriptor: Descriptor,
        factory: impl Fn() -> Result<P, Error> + 'a,
    ) -> Result<(), Error> {
        self.insert(descriptor, Some(Box::new(move || Ok(Box::new(factory()?)))))
    }

    fn insert(
        &mut self,
        descriptor: Descriptor,
        factory: Option<Factory<'a>>,
    ) -> Result<(), Error> {
        let invalid = |field, reason| Error::new("invalid_descriptor", field, "registry", reason);
        let (domain, tail) = descriptor
            .id
            .split_once(':')
            .ok_or_else(|| invalid("id", "缺少领域"))?;
        let (task, name) = tail
            .split_once(':')
            .ok_or_else(|| invalid("id", "缺少任务或名称"))?;
        let valid = |key: &str| {
            !key.is_empty()
                && !key.contains(':')
                && !key.chars().any(|c| c.is_whitespace() || c.is_control())
        };
        if !valid(task)
            || !valid(name)
            || (factory.is_some() && !domain.strip_prefix("vendor.").is_some_and(valid))
        {
            return Err(invalid("id", "扩展须使用 vendor.<组织>:<任务>:<名称>"));
        }
        if !valid(descriptor.implementation_version) {
            return Err(invalid("implementation_version", "需要明确的实现版本"));
        }
        for (i, &alias) in descriptor.aliases.iter().enumerate() {
            if !valid(alias) || alias == name || descriptor.aliases[..i].contains(&alias) {
                return Err(invalid("aliases", "别名无效或重复"));
            }
        }
        for other in &self.entries {
            if other.descriptor.id == descriptor.id {
                if other.descriptor.implementation_version == descriptor.implementation_version {
                    return Err(Error::new(
                        "duplicate_registration",
                        "id",
                        "registry",
                        "同一规范 ID 与实现版本已注册",
                    ));
                }
                continue;
            }
            if other.task == task {
                if other.matches(name) {
                    return Err(invalid("id", "同任务内的名称已占用"));
                }
                if descriptor.aliases.iter().any(|alias| other.matches(alias)) {
                    return Err(invalid("aliases", "同任务内的别名已占用"));
                }
            }
        }
        self.entries.push(Entry {
            descriptor,
            task,
            name,
            factory,
        });
        Ok(())
    }

    pub fn freeze(mut self) -> Runtime<'a> {
        self.entries
            .sort_unstable_by_key(|e| (e.descriptor.id, e.descriptor.implementation_version));
        Runtime {
            entries: self.entries,
        }
    }
}

impl Runtime<'_> {
    pub fn list(&self) -> Vec<Capability> {
        self.entries.iter().map(Entry::describe).collect()
    }
}
