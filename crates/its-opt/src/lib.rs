//! 仅依赖核心运行上下文的批量优化接口。所有评价都保留问题声明的单位与方向。

mod nsga2;
mod operators;
mod problem;
pub use nsga2::*;
pub use operators::*;
mod archive;
mod protocol;
mod registry;
mod session;
mod solver;
mod zdt1;
pub use protocol::*;
pub use registry::*;
pub use session::{AskTell, Checkpoint};
pub use solver::*;
pub use zdt1::Zdt1;
mod ranking;
pub use its_core::{Error, RunContext};
pub use problem::*;
pub use ranking::*;
pub type Result<T, E = Error> = std::result::Result<T, E>;

fn error(code: &'static str, field: &str, reason: impl Into<String>) -> Error {
    Error::new(code, field, "its-opt", reason)
}
