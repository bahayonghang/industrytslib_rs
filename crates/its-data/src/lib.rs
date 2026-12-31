//! 数据源的能力声明不随读请求、文件后缀或凭据自动升级。
use its_core::{Error, RunContext};
pub mod live;
mod snapshot;
pub use snapshot::{Observation, Reading, Scan, Signal, Snapshot, SnapshotBuilder};

pub trait HistorySource: Source {
    fn scan(&self, request: &Scan<'_>, context: &RunContext) -> Result<Snapshot, Error>;
}

#[cfg(feature = "files")]
pub mod files;

#[cfg(feature = "influx")]
pub mod influx;

#[cfg(any(feature = "sqlite", feature = "postgres"))]
pub mod sql;

#[cfg(feature = "mssql")]
pub mod mssql;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Capability {
    Read,
    Subscribe,
    Write,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Access {
    pub read: bool,
    pub subscribe: bool,
    pub write: bool,
}

impl Access {
    pub const READ_ONLY: Self = Self {
        read: true,
        subscribe: false,
        write: false,
    };
}

pub trait Source {
    /// 公开的注册名，不是文件路径或连接串。
    fn id(&self) -> &str;
    fn access(&self) -> Access;

    fn require(&self, op: Capability, context: &RunContext) -> Result<(), Error> {
        context.check()?;
        let access = self.access();
        let (field, allowed) = match op {
            Capability::Read => ("read", access.read),
            Capability::Subscribe => ("subscribe", access.subscribe),
            Capability::Write => ("write", access.write),
        };
        if !allowed {
            return Err(Error::new(
                "unsupported_capability",
                field,
                self.id(),
                "数据源未授权该操作",
            ));
        }
        Ok(())
    }
}
