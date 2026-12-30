//! 支持排他文件锁与同目录原子替换的本地文件系统。存储根目录由发布者独占管理，
//! 网络挂载及外部进程直接修改包目录不在写入协议内。读者用发布记录绑定整个模型。

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use its_core::{Error, MemoryPermit, RunContext};
use sha2::{Digest, Sha256};

mod acceptance;
mod journal;
mod model;

pub use acceptance::{VERIFIER_RESOURCE_EXHAUSTED, verify};
pub use journal::Revision;
use model::Loaded;
pub use model::{Best, Contract, Forecast, Network, Predictor, Validation};

use acceptance::{Warm, reload};
use journal::{local, version_name};

type Hash = [u8; 32];

pub(crate) fn hex(bytes: Hash) -> String {
    use std::fmt::Write;
    let mut text = String::with_capacity(64);
    for byte in bytes {
        write!(text, "{byte:02x}").unwrap();
    }
    text
}

fn invalid(field: &str) -> Error {
    Error::new(
        "invalid_publication",
        field,
        "publication",
        "版本、内容或业务契约不符",
    )
}

fn conflict() -> Error {
    Error::new(
        "version_conflict",
        "version",
        "publication",
        "版本已占用或前置发布记录已改变",
    )
}

fn io(e: std::io::Error) -> Error {
    Error::new(
        "publication_io",
        "storage",
        "publication",
        e.kind().to_string(),
    )
}

/// 已完整导出并预验的候选，不代表已发布。不能从未经验证的目录构造。
pub struct Candidate {
    version: String,
    acceptance: Hash,
}

struct SharedContract {
    value: Contract,
    _permit: MemoryPermit,
}

struct Published {
    revision: Revision,
    contract: Arc<SharedContract>,
    warm: Warm,
}

/// 请求开始时冻结工况。后续预测不读取文件或正式指针，也不引用调用者的可变缓冲区。
pub struct Request {
    package: Arc<Published>,
    input: Box<[f64]>,
    _permit: MemoryPermit,
}

impl Request {
    pub fn revision(&self) -> &Revision {
        &self.package.revision
    }

    pub fn snapshot(&self) -> &[f64] {
        &self.input
    }

    pub fn contract(&self) -> &Contract {
        &self.package.contract.value
    }

    pub fn run_id(&self) -> &str {
        &self.package.warm.run_id
    }

    pub fn validation_mse(&self) -> f64 {
        self.package.warm.validation_mse
    }

    pub fn predict(&self, ctx: &RunContext) -> Result<Forecast, Error> {
        self.package
            .warm
            .model
            .predict(self.contract(), self.snapshot(), ctx)
    }
}

/// 一个业务契约一个仓库。校验程序由部署者提供受信的绝对路径，子进程单独计费。
pub struct LocalStore {
    root: PathBuf,
    contract: Arc<SharedContract>,
    verifier: PathBuf,
    worker_limit: usize,
    current: RwLock<Option<Arc<Published>>>,
}

/// 冷启动恢复只暴露当前记录和条件回滚，不提供绕过整包验收的读取或发布入口。
pub struct Recovery {
    store: LocalStore,
    expected: Revision,
}

impl Recovery {
    pub fn revision(&self) -> &Revision {
        &self.expected
    }

    pub fn rollback(self, version: &str, ctx: &RunContext) -> Result<Revision, Error> {
        self.store.rollback(version, &self.expected, ctx)
    }
}

impl LocalStore {
    fn configured(
        root: &Path,
        contract: Contract,
        verifier: &Path,
        worker_limit: usize,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        ctx.check()?;
        let permit = contract.reserve(ctx)?;
        if !verifier.is_absolute() || !verifier.is_file() || worker_limit == 0 {
            return Err(invalid("verifier"));
        }
        Ok(Self {
            root: std::path::absolute(root).map_err(io)?,
            contract: Arc::new(SharedContract {
                value: contract,
                _permit: permit,
            }),
            verifier: verifier.to_path_buf(),
            worker_limit,
            current: RwLock::new(None),
        })
    }

    fn fingerprint(&self) -> Result<Hash, Error> {
        struct HashWriter(Sha256);
        impl std::io::Write for HashWriter {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.update(bytes);
                Ok(bytes.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut writer = HashWriter(Sha256::new());
        serde_json::to_writer(&mut writer, self.contract()).map_err(|_| invalid("contract"))?;
        Ok(writer.0.finalize().into())
    }

    /// 只创建全新目录。不得把损坏或丢失 HEAD 的旧目录当作空仓库重建。
    pub fn create(
        root: &Path,
        contract: Contract,
        verifier: impl AsRef<Path>,
        worker_limit: usize,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        let store = Self::configured(root, contract, verifier.as_ref(), worker_limit, ctx)?;
        store.initialize(ctx)?;
        Ok(store)
    }

    fn existing(
        root: &Path,
        contract: Contract,
        verifier: impl AsRef<Path>,
        worker_limit: usize,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        let store = Self::configured(root, contract, verifier.as_ref(), worker_limit, ctx)?;
        local(&store.root, true)?;
        let path = store.root.join("contract.sha256");
        if local(&path, false)?.len() != 32 || fs::read(path).map_err(io)? != store.fingerprint()? {
            return Err(invalid("contract"));
        }
        Ok(store)
    }

    /// 冷启动时必须重验正式版本；无权从历史目录猜测替代版本。
    pub fn open(
        root: &Path,
        contract: Contract,
        verifier: impl AsRef<Path>,
        worker_limit: usize,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        let store = Self::existing(root, contract, verifier, worker_limit, ctx)?;
        store.current(ctx)?;
        Ok(store)
    }

    /// 正式包损坏时，仍须核对业务契约、正式指针和历史记录，禁止从目录猜测版本。
    pub fn recovery(
        root: &Path,
        contract: Contract,
        verifier: impl AsRef<Path>,
        worker_limit: usize,
        ctx: &RunContext,
    ) -> Result<Recovery, Error> {
        let store = Self::existing(root, contract, verifier, worker_limit, ctx)?;
        let expected = store
            .revision(store.head()?)?
            .ok_or_else(|| invalid("HEAD"))?;
        ctx.check()?;
        Ok(Recovery { store, expected })
    }

    pub fn contract(&self) -> &Contract {
        &self.contract.value
    }

    fn versions(&self) -> Result<PathBuf, Error> {
        let dir = self.root.join("versions");
        local(&dir, true)?;
        Ok(dir)
    }

    /// 验收样本为原单位的单个历史窗口，输入顺序由业务契约确定。
    pub fn prepare(
        &self,
        version: &str,
        best: &Best<'_>,
        sample: &[f64],
        ctx: &RunContext,
    ) -> Result<Candidate, Error> {
        ctx.check()?;
        version_name(version)?;
        if best.contract() != self.contract() {
            return Err(invalid("contract"));
        }
        let versions = self.versions()?;
        let stage = tempfile::tempdir_in(&versions).map_err(io)?;
        let candidate = Candidate::write(stage.path(), version, best, sample, ctx)?;
        reload(
            stage.path(),
            candidate.acceptance,
            Some((version, self.contract())),
            ctx,
        )?;
        let destination = versions.join(version);
        let _lock = self.lock(ctx)?;
        if destination.try_exists().map_err(io)? {
            return Err(conflict());
        }
        ctx.check()?;
        fs::rename(stage.path(), destination).map_err(io)?;
        Ok(candidate)
    }

    fn load(&self, candidate: &Candidate, ctx: &RunContext) -> Result<Warm, Error> {
        let directory = self.versions()?.join(&candidate.version);
        reload(
            &directory,
            candidate.acceptance,
            Some((&candidate.version, self.contract())),
            ctx,
        )
    }

    fn loaded(&self, revision: Revision, ctx: &RunContext) -> Result<Arc<Published>, Error> {
        let warm = self.load(&revision.candidate(), ctx)?;
        Ok(Arc::new(Published {
            revision,
            warm,
            contract: Arc::clone(&self.contract),
        }))
    }

    fn current(&self, ctx: &RunContext) -> Result<Option<Arc<Published>>, Error> {
        ctx.check()?;
        let id = self.head()?;
        if let Some(cached) = self.current.read().map_err(|_| invalid("cache"))?.as_ref()
            && cached.revision.id == id
        {
            ctx.check()?;
            return Ok(Some(Arc::clone(cached)));
        }
        let Some(revision) = self.revision(id)? else {
            return Ok(None);
        };
        let package = self.loaded(revision, ctx)?;
        let mut slot = self.current.write().map_err(|_| invalid("cache"))?;
        // 外部发布者可能在解码期间再次切换。已绑定的请求保留原包，不倒退缓存。
        let active_id = self.head()?;
        ctx.check()?;
        if active_id == id {
            if let Some(active) = slot.as_ref()
                && active.revision.id == id
            {
                return Ok(Some(Arc::clone(active)));
            }
            *slot = Some(Arc::clone(&package));
        }
        Ok(Some(package))
    }

    fn switch(
        &self,
        candidate: &Candidate,
        old: Option<&Revision>,
        rollback: bool,
        ctx: &RunContext,
    ) -> Result<Revision, Error> {
        ctx.check()?;
        self.expect(old)?;
        let warm = self.load(candidate, ctx)?;
        self.verify_process(
            &self.versions()?.join(&candidate.version),
            candidate.acceptance,
            warm.output,
            ctx,
        )?;
        let _lock = self.lock(ctx)?;
        let mut slot = self.current.write().map_err(|_| invalid("cache"))?;
        let revision = self.commit(candidate, old, rollback, ctx)?;
        *slot = Some(Arc::new(Published {
            revision: revision.clone(),
            contract: Arc::clone(&self.contract),
            warm,
        }));
        Ok(revision)
    }

    /// 初次发布的前置条件为 None。重复使用已发布的候选不能代替显式回滚。
    pub fn publish(
        &self,
        candidate: &Candidate,
        old: Option<&Revision>,
        ctx: &RunContext,
    ) -> Result<Revision, Error> {
        ctx.check()?;
        match self.find(&candidate.version, ctx) {
            Ok(_) => return Err(conflict()),
            Err(e) if e.code == "unpublished_version" => (),
            Err(e) => return Err(e),
        }
        self.switch(candidate, old, false, ctx)
    }

    pub fn rollback(
        &self,
        version: &str,
        old: &Revision,
        ctx: &RunContext,
    ) -> Result<Revision, Error> {
        ctx.check()?;
        if old.version() == version {
            return Err(conflict());
        }
        let archived = self.find(version, ctx)?;
        self.switch(&archived.candidate(), Some(old), true, ctx)
    }

    fn request(
        &self,
        version: Option<&str>,
        columns: &[String],
        input: &[f64],
        ctx: &RunContext,
    ) -> Result<Request, Error> {
        ctx.check()?;
        if columns != self.contract().columns() {
            return Err(invalid("columns"));
        }
        // 外部写者可能已经切换。先完成会失败的请求检查和快照预留，再更新共享缓存。
        let permit = ctx.reserve(size_of_val(input))?;
        let input = input.into();
        ctx.check()?;
        let package = match version {
            Some(name) => self.loaded(self.find(name, ctx)?, ctx)?,
            None => self.current(ctx)?.ok_or_else(|| invalid("HEAD"))?,
        };
        Ok(Request {
            package,
            input,
            _permit: permit,
        })
    }

    pub fn bind(
        &self,
        columns: &[String],
        input: &[f64],
        ctx: &RunContext,
    ) -> Result<Request, Error> {
        self.request(None, columns, input, ctx)
    }

    /// 显式版本总是重新核验磁盘内容，包括当前版本；失败不回退，也不影响已绑定的请求。
    pub fn bind_version(
        &self,
        version: &str,
        columns: &[String],
        input: &[f64],
        ctx: &RunContext,
    ) -> Result<Request, Error> {
        self.request(Some(version), columns, input, ctx)
    }
}
