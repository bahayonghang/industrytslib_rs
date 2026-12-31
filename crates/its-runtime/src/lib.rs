//! 目录只读查询与延迟构造。只有通过配置预验后才能调用工厂。

mod config;
#[cfg(feature = "monitoring")]
pub mod monitoring;
#[cfg(feature = "project")]
pub mod project;
#[cfg(any(feature = "ridge", feature = "dlinear"))]
pub mod publication;
mod registry;

pub use its_core::Error;
pub use registry::{Capability, Registry, Runtime};
