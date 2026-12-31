//! 工业决策与参考轨迹层。通用求解器不依赖本包，真实模型按特性注入。

pub mod decision;
pub mod dispatch;
pub mod parameterization;
#[cfg(feature = "pg-moead")]
pub mod pg_moead;
#[cfg(feature = "ridge")]
pub mod reference;
pub mod tracking;
