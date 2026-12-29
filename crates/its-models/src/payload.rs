use std::fmt::Write as _;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use its_core::{Error, RunContext};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{FileSpec, invalid, metadata, open_file};

// 预验只冻结清单。重新打开时再次检查路径，且只将本次核验的字节交给解码器。
pub(super) fn payload(
    directory: &Path,
    spec: &FileSpec,
    ctx: &RunContext,
) -> Result<Vec<u8>, Error> {
    let error =
        |field: &str, reason: &str| Error::new("invalid_package", field, &spec.path, reason);
    let mut path = directory.to_owned();
    let mut parts = spec.path.split('/').peekable();
    while let Some(part) = parts.next() {
        path.push(part);
        if parts.peek().is_some() && !metadata(&path, &spec.path)?.is_dir() {
            return Err(error("path", "路径中存在链接或非目录项"));
        }
    }
    let file = open_file(&path, &spec.path)?;
    let len =
        usize::try_from(spec.length).map_err(|_| error("length", "文件长度超出可读取范围"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| error("length", "无法分配文件缓冲区"))?;
    spec.verify(file, None, Some(ctx), Some(&mut bytes))?;
    ctx.check()?;
    Ok(bytes)
}

pub(super) fn encode(field: &str, value: &impl serde::Serialize) -> Result<Vec<u8>, Error> {
    serde_json::to_vec(value).map_err(|_| invalid(field, "无法编码 JSON"))
}

pub(super) fn write(dir: &Path, name: &str, bytes: &[u8]) -> Result<Value, Error> {
    let io = |e: std::io::Error| invalid(name, e.to_string());
    let mut file = File::create_new(dir.join(name)).map_err(io)?;
    file.write_all(bytes).map_err(io)?;
    file.sync_all().map_err(io)?;
    let mut digest = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(digest, "{byte:02x}").expect("写入字符串不会失败");
    }
    Ok(json!({"path":name, "length":bytes.len(), "sha256":digest}))
}
