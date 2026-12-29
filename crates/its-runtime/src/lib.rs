//! 目录只读查询与延迟构造。只有通过配置预验后才能调用工厂。

mod config;
mod registry;

pub use its_core::Error;
pub use registry::{Capability, Descriptor, Predictor, Registry, Runtime};
