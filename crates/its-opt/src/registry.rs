use crate::{
    Crossover, Duplicate, Mutation, Operator, Parents, Problem, ProblemSpec, Repair, Result,
    Sampling, Solver, Survival, error,
};
use std::any::Any;

/// 注册时使用静态规范 ID；查找时可直接借用配置中的 ID 和实现版本。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Registration<'a> {
    pub id: &'a str,
    pub version: &'a str,
}

impl<'a> Registration<'a> {
    pub const fn new(id: &'a str, version: &'a str) -> Self {
        Self { id, version }
    }

    fn validate(self, task: &str) -> Result<&'a str> {
        let invalid = || {
            error(
                "invalid_descriptor",
                "id",
                "扩展须使用 vendor.<组织>:<任务>:<名称>",
            )
        };
        let (domain, tail) = self.id.split_once(':').ok_or_else(invalid)?;
        let (role, name) = tail.split_once(':').ok_or_else(invalid)?;
        let valid = |part: &str| {
            !part.is_empty()
                && !part.contains(':')
                && !part.chars().any(|c| c.is_whitespace() || c.is_control())
        };
        if !domain.strip_prefix("vendor.").is_some_and(valid) || !valid(role) || !valid(name) {
            return Err(invalid());
        }
        if !valid(self.version) {
            return Err(error(
                "invalid_descriptor",
                "version",
                "必须提供明确的实现版本",
            ));
        }
        if role != task {
            return Err(error("wrong_role", task, "规范 ID 的任务与工厂角色不一致"));
        }
        Ok(name)
    }
}

mod sealed {
    pub trait Slot: Copy + Send + Sync + 'static {
        const TASK: &'static str;
    }
}

/// 仅允许 SDK 定义的七种可执行函数签名，第三方实现具体算法而非声明空能力。
pub trait OperatorSlot: sealed::Slot {}
impl<F: sealed::Slot> OperatorSlot for F {}

macro_rules! slots {
    ($($slot:ty => $name:literal),+ $(,)?) => {
        $(
            impl sealed::Slot for $slot {
                const TASK: &'static str = $name;
            }
        )+
    };
}
slots!(
    Sampling => "sampling",
    Parents => "parents",
    Crossover => "crossover",
    Mutation => "mutation",
    Repair => "repair",
    Duplicate => "duplicate",
    Survival => "survival",
);

struct Entry {
    key: Registration<'static>,
    task: &'static str,
    name: &'static str,
    factory: Box<dyn Any + Send + Sync>,
}

/// 仅在装配前写入。工厂用函数指针，不持有可被调用方替换的闭包环境。
#[derive(Default)]
pub struct Registry {
    entries: Vec<Entry>,
}

/// 只读目录。仅在装配时恢复工厂类型，求解循环直接使用具体问题、求解器和算子。
pub struct FrozenRegistry {
    entries: Vec<Entry>,
}

impl Registry {
    pub fn register_problem<P: Problem + 'static, A: 'static>(
        &mut self,
        key: Registration<'static>,
        factory: fn(A) -> P,
    ) -> Result<()> {
        self.insert(key, "problem", factory)
    }

    pub fn register_solver<S: Solver + 'static, A: 'static>(
        &mut self,
        key: Registration<'static>,
        factory: fn(A) -> S,
    ) -> Result<()> {
        self.insert(key, "solver", factory)
    }

    /// 算子只有静态身份、域谓词和函数指针。工厂只调用一次，锁定实际执行函数。
    pub fn register_operator<F: OperatorSlot>(
        &mut self,
        factory: fn() -> Operator<F>,
    ) -> Result<()> {
        let op = factory();
        self.insert(Registration::new(op.id, op.version), F::TASK, op)
    }

    fn insert(
        &mut self,
        key: Registration<'static>,
        task: &'static str,
        factory: impl Any + Send + Sync,
    ) -> Result<()> {
        let name = key.validate(task)?;
        if self.entries.iter().any(|entry| {
            entry.key == key || (entry.task == task && entry.name == name && entry.key.id != key.id)
        }) {
            return Err(error(
                "duplicate_registration",
                "id",
                "同一身份或同任务名称已注册",
            ));
        }
        self.entries.push(Entry {
            key,
            task,
            name,
            factory: Box::new(factory),
        });
        Ok(())
    }

    pub fn freeze(self) -> FrozenRegistry {
        FrozenRegistry {
            entries: self.entries,
        }
    }
}

impl FrozenRegistry {
    fn lookup<T: Any>(&self, key: Registration<'_>, task: &'static str) -> Result<&T> {
        let entry = self
            .entries
            .iter()
            .find(|entry| entry.key == key)
            .ok_or_else(|| error("missing_capability", task, "没有匹配规范 ID 和版本的工厂"))?;
        if entry.task != task {
            return Err(error("wrong_role", task, "注册项不能用于该角色"));
        }
        entry
            .factory
            .downcast_ref()
            .ok_or_else(|| error("factory_type", task, "请求的参数或产物类型与工厂不符"))
    }

    pub fn problem<P: Problem + 'static, A: 'static>(
        &self,
        key: Registration<'_>,
        args: A,
    ) -> Result<P> {
        let make = self.lookup::<fn(A) -> P>(key, "problem")?;
        let problem = make(args);
        let spec = problem.spec();
        if spec.id != key.id || spec.version != key.version {
            return Err(error(
                "factory_identity",
                "problem",
                "问题规格与注册身份不符",
            ));
        }
        spec.validate()?;
        Ok(problem)
    }

    pub fn solver<S: Solver + 'static, A: 'static>(
        &self,
        key: Registration<'_>,
        args: A,
    ) -> Result<S> {
        let make = self.lookup::<fn(A) -> S>(key, "solver")?;
        Ok(make(args))
    }

    pub fn operator<F: OperatorSlot>(
        &self,
        key: Registration<'_>,
        spec: &ProblemSpec,
    ) -> Result<Operator<F>> {
        let op = self.lookup::<Operator<F>>(key, F::TASK)?;
        op.validate(spec)?;
        Ok(*op)
    }
}
