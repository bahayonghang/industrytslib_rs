//! HEAD 保存带校验的发布记录摘要。记录按前驱串联，回滚后也不会复用旧的比较令牌。

use std::fs::{self, File, TryLockError};
use std::io::{Read, Write};
use std::path::Path;
use std::time::Duration;

use its_core::{Error, Object, RunContext};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

use super::{Candidate, Hash, LocalStore, conflict, hex, invalid, io};

const EMPTY: Hash = [0; 32];
const MAX_RECORD: usize = 1024;

/// 传给 publish 或 rollback 的前置条件，包含同一包历次发布的不同身份。
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Revision {
    pub(super) id: Hash,
    entry: Entry,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    schema_version: u32,
    version: String,
    acceptance: Hash,
    previous: Hash,
    rollback: bool,
}

impl Revision {
    pub fn version(&self) -> &str {
        &self.entry.version
    }

    pub fn is_rollback(&self) -> bool {
        self.entry.rollback
    }

    pub(super) fn candidate(&self) -> Candidate {
        Candidate {
            version: self.entry.version.clone(),
            acceptance: self.entry.acceptance,
        }
    }
}

pub(super) fn version_name(name: &str) -> Result<(), Error> {
    // 跨平台只允许一个路径分量；禁止 Windows 设备别名、大小写别名和尾随点。
    let stem = name.split('.').next().unwrap_or_default();
    let device = matches!(stem, "aux" | "prn" | "nul" | "con")
        || ["com", "lpt"].iter().any(|prefix| {
            stem.strip_prefix(prefix)
                .is_some_and(|n| matches!(n.as_bytes(), [b'1'..=b'9']))
        });
    if name.is_empty()
        || name.len() > 80
        || device
        || name.starts_with('.')
        || name.ends_with('.')
        || name == "acceptance.json"
        || !name.bytes().all(|c| {
            c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, b'.' | b'_' | b'-')
        })
    {
        return Err(invalid("version"));
    }
    Ok(())
}

pub(super) fn local(path: &Path, directory: bool) -> Result<fs::Metadata, Error> {
    let meta = fs::symlink_metadata(path).map_err(io)?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return Err(invalid("reparse_point"));
        }
    }
    if !(if directory {
        meta.is_dir()
    } else {
        meta.is_file()
    }) {
        return Err(invalid("path"));
    }
    Ok(meta)
}

fn atomic(path: &Path, bytes: &[u8], ctx: &RunContext) -> Result<(), Error> {
    let mut temp = NamedTempFile::new_in(path.parent().unwrap()).map_err(io)?;
    temp.write_all(bytes).map_err(io)?;
    temp.as_file().sync_all().map_err(io)?;
    ctx.check()?;
    temp.persist(path).map_err(|e| io(e.error))?;
    Ok(())
}

// 首次发布也必须有完整的指针。卷上等长清零不能让既有仓库接受 None。
fn pointer(id: Hash) -> [u8; 64] {
    let mut bytes = [0; 64];
    bytes[..32].copy_from_slice(&id);
    bytes[32..].copy_from_slice(&Sha256::digest(id));
    bytes
}

impl LocalStore {
    pub(super) fn initialize(&self, ctx: &RunContext) -> Result<(), Error> {
        if self.root.try_exists().map_err(io)? {
            return Err(io(std::io::ErrorKind::AlreadyExists.into()));
        }
        // 两个创建者竞争时，先就位的非空仓库不能被目录改名覆盖。
        let parent = self.root.parent().ok_or_else(|| invalid("directory"))?;
        let stage = tempfile::tempdir_in(parent).map_err(io)?;
        let dir = stage.path();
        fs::create_dir(dir.join("history")).map_err(io)?;
        fs::create_dir(dir.join("versions")).map_err(io)?;
        File::create_new(dir.join("writer.lock")).map_err(io)?;
        atomic(&dir.join("contract.sha256"), &self.fingerprint()?, ctx)?;
        atomic(&dir.join("HEAD"), &pointer(EMPTY), ctx)?;
        ctx.check()?;
        fs::rename(dir, &self.root).map_err(io)
    }

    // 写锁与被原子替换的 HEAD 必须位于不同文件，否则旧句柄无法串行化新写者。
    pub(super) fn lock(&self, ctx: &RunContext) -> Result<File, Error> {
        let path = self.root.join("writer.lock");
        local(&path, false)?;
        let file = File::options()
            .read(true)
            .write(true)
            .open(path)
            .map_err(io)?;
        loop {
            ctx.check()?;
            match file.try_lock() {
                Ok(()) => return Ok(file),
                Err(TryLockError::Error(e)) => return Err(io(e)),
                Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(2)),
            }
        }
    }

    pub(super) fn head(&self) -> Result<Hash, Error> {
        let path = self.root.join("HEAD");
        local(&path, false)?;
        let mut file = File::open(path).map_err(io)?;
        let mut bytes = [0; 64];
        if file.metadata().map_err(io)?.len() != bytes.len() as u64 {
            return Err(invalid("HEAD"));
        }
        file.read_exact(&mut bytes).map_err(io)?;
        let id = bytes[..32].try_into().unwrap();
        if bytes != pointer(id) {
            return Err(invalid("HEAD"));
        }
        Ok(id)
    }

    pub(super) fn revision(&self, id: Hash) -> Result<Option<Revision>, Error> {
        if id == EMPTY {
            return Ok(None);
        }
        let history = self.root.join("history");
        local(&history, true)?;
        let path = history.join(hex(id));
        local(&path, false)?;
        let mut bytes = [0; MAX_RECORD];
        let mut file = File::open(path).map_err(io)?;
        let n = file.metadata().map_err(io)?.len();
        if n > MAX_RECORD as u64 {
            return Err(invalid("history"));
        }
        let bytes = &mut bytes[..n as usize];
        file.read_exact(bytes).map_err(io)?;
        if Hash::from(Sha256::digest(&*bytes)) != id {
            return Err(invalid("history"));
        }
        let Object(entry): Object<Entry> =
            serde_json::from_slice(bytes).map_err(|_| invalid("history"))?;
        version_name(&entry.version)?;
        if entry.schema_version != 1 {
            return Err(invalid("schema_version"));
        }
        Ok(Some(Revision { id, entry }))
    }

    /// 只沿已提交的链查找；暂存失败、丢掉竞争的版本和孤立记录都不是可回滚版本。
    pub(super) fn find(&self, version: &str, ctx: &RunContext) -> Result<Revision, Error> {
        version_name(version)?;
        let mut id = self.head()?;
        while let Some(revision) = self.revision(id)? {
            ctx.check()?;
            if revision.version() == version {
                return Ok(revision);
            }
            id = revision.entry.previous;
        }
        Err(Error::new(
            "unpublished_version",
            "version",
            "publication",
            "版本没有正式发布记录",
        ))
    }

    pub(super) fn expect(&self, old: Option<&Revision>) -> Result<(), Error> {
        if self.head()? != old.map_or(EMPTY, |r| r.id) {
            return Err(conflict());
        }
        Ok(())
    }

    /// 调用方在持有写锁时执行最后一次条件比较和提交。HEAD 是唯一的提交点。
    pub(super) fn commit(
        &self,
        candidate: &Candidate,
        old: Option<&Revision>,
        rollback: bool,
        ctx: &RunContext,
    ) -> Result<Revision, Error> {
        self.expect(old)?;
        let entry = Entry {
            schema_version: 1,
            version: candidate.version.clone(),
            acceptance: candidate.acceptance,
            previous: old.map_or(EMPTY, |r| r.id),
            rollback,
        };
        let bytes = serde_json::to_vec(&entry).map_err(|_| invalid("history"))?;
        let id: Hash = Sha256::digest(&bytes).into();
        let history = self.root.join("history");
        local(&history, true)?;
        let record = history.join(hex(id));
        if record.try_exists().map_err(io)? {
            // 上次可能在写完记录、移动 HEAD 之前取消。只接受同一份不可变内容。
            self.revision(id)?;
        } else {
            atomic(&record, &bytes, ctx)?;
        }
        atomic(&self.root.join("HEAD"), &pointer(id), ctx)?;
        Ok(Revision { id, entry })
    }
}
