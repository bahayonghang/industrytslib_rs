use std::path::Path;

use its_core::{Error, RunContext};
use serde::{Serialize, Serializer};

use super::{Operation, Output, decode, search::Search};

mod dlinear;
mod ridge;

pub(super) fn run(
    id: &str,
    operation: Operation,
    input: &[u8],
    package: &Path,
    search: Option<&Search>,
    ctx: &RunContext,
    out: &mut Output,
) -> Result<(), Error> {
    ctx.check()?;
    match (id, operation) {
        (its_models::ridge::ID, Operation::Train | Operation::Load) => {
            ridge::run(operation, input, package, search, ctx, out)
        }
        (its_models::dlinear::ID, Operation::Train) => dlinear::train(input, package, ctx, out),
        (its_models::dlinear::ID, Operation::Load) => dlinear::load(input, package, ctx, out),
        _ => Err(Error::new(
            "invalid_config",
            "operation",
            "project",
            "模型不支持该操作",
        )),
    }
}

// 输入是 SDK 已核对各轴的连续结果。按逻辑轴写出，不分配行表或 JSON 数值树。
// float32 提升后再编码，与重载接口返回的 float64 表示相同。
struct Array<'a, T>(&'a [T], &'a [usize]);

impl<T: Copy + Into<f64>> Serialize for Array<'_, T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.1.len() == 1 {
            return serializer.collect_seq(self.0.iter().copied().map(Into::<f64>::into));
        }
        let width = self.0.len() / self.1[0];
        serializer.collect_seq(
            self.0
                .chunks_exact(width)
                .map(|row| Array(row, &self.1[1..])),
        )
    }
}
