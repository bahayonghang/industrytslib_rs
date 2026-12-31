//! 只接收数值矩阵，不持有数据源或绑定时序模型。

#[cfg(feature = "ensemble")]
pub mod ensemble;
#[cfg(feature = "regression")]
pub mod regression;
#[cfg(feature = "ridge")]
pub mod ridge;
