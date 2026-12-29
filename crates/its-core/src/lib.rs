//! SDK 与命令行共享的结构化诊断。原因不包含输入值或配置原文。

use serde::Serialize;
use std::fmt;

#[derive(Debug, Serialize)]
pub struct Error {
    pub code: &'static str,
    pub field: String,
    pub origin: String,
    pub reason: String,
}

impl Error {
    pub fn new(
        code: &'static str,
        field: impl Into<String>,
        origin: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            code,
            field: field.into(),
            origin: origin.into(),
            reason: reason.into(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: {}: {} ({})",
            self.origin, self.field, self.reason, self.code
        )
    }
}

impl std::error::Error for Error {}
