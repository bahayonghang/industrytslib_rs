//! 原生训练步骤与整轮检查点。

#[cfg(feature = "dlinear")]
pub mod dlinear;
#[cfg(feature = "attention")]
pub mod attention;
#[cfg(feature = "recurrent")]
pub mod recurrent;
