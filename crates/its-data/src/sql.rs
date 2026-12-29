//! SQL 每次读取一个实体、工况段和测点，时间列为 UTC 毫秒。
//! SQLx 连接池由调用方按身份装配；仅注册名进入快照和诊断。
use super::{Access, Capability, Observation, Scan, Snapshot, SnapshotBuilder, Source};
use its_core::{Error, MemoryPermit, RunContext};
use sha2::{Digest, Sha256};

enum Pool {
    #[cfg(feature = "sqlite")]
    Sqlite(sqlx::SqlitePool),
    #[cfg(feature = "postgres")]
    Postgres(sqlx::PgPool),
}

enum Tx {
    #[cfg(feature = "sqlite")]
    Sqlite(sqlx::SqliteTransaction<'static>),
    #[cfg(feature = "postgres")]
    Postgres(sqlx::PgTransaction<'static>),
}

// 两种驱动共享参数位置和列类型，只分派 SQLx 具体事务类型。
macro_rules! on_tx {
    ($tx:expr, |$inner:ident| $op:expr) => {
        match $tx {
            #[cfg(feature = "sqlite")]
            Tx::Sqlite($inner) => $op,
            #[cfg(feature = "postgres")]
            Tx::Postgres($inner) => $op,
        }
    };
}

mod write;
pub use write::{Receipt, Submission};

#[cfg(feature = "sqlite")]
pub const SQLITE_SCHEMA: &str = concat!(
    include_str!("sql/history.sql"),
    include_str!("sql/sqlite.sql")
);

#[cfg(feature = "postgres")]
pub const POSTGRES_SCHEMA: &str = concat!(
    include_str!("sql/history.sql"),
    include_str!("sql/postgres.sql")
);

pub struct SqlSource {
    id: String,
    access: Access,
    page_rows: usize,
    pool: Pool,
    blocking: tokio::sync::Semaphore,
}

impl Source for SqlSource {
    fn id(&self) -> &str {
        &self.id
    }

    fn access(&self) -> Access {
        self.access
    }
}

// 连接归还也由创建它的运行时调度；阻塞入口不能借用已经停驻的执行器。
// 同步读取须能按相同选项重连（文件库、共享内存库或服务端库）。
fn local_pool<DB: sqlx::Database>(pool: &sqlx::Pool<DB>) -> sqlx::Pool<DB> {
    pool.options()
        .clone()
        .min_connections(0)
        .max_connections(1)
        .connect_lazy_with((*pool.connect_options()).clone())
}

// 排队期间轮询同一个申请，既保留排队位置，又能在取消或到期时撤销。
async fn wait<T>(ctx: &RunContext, pending: impl Future<Output = T>) -> Result<T, Error> {
    let mut pending = std::pin::pin!(pending);
    loop {
        ctx.check()?;
        if let Ok(value) =
            tokio::time::timeout(std::time::Duration::from_millis(10), &mut pending).await
        {
            ctx.check()?;
            return Ok(value);
        }
    }
}

impl super::HistorySource for SqlSource {
    fn scan(&self, req: &Scan<'_>, ctx: &RunContext) -> Result<Snapshot, Error> {
        self.require(Capability::Read, ctx)?;
        if tokio::runtime::Handle::try_current().is_ok() {
            return Err(Error::new(
                "nested_runtime",
                "scan",
                self.id(),
                "已处于 Tokio 运行时，请调用 scan_async",
            ));
        }
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|_| Error::new("runtime_failed", "scan", self.id(), "无法启动 SQL 运行时"))?;
        rt.block_on(async {
            // 同源阻塞调用共享独立于异步池的上限，关闭本次连接后才归还许可。
            let _permit = wait(ctx, self.blocking.acquire())
                .await?
                .map_err(|_| self.error("begin", sqlx::Error::PoolClosed))?;
            let pool = match &self.pool {
                #[cfg(feature = "sqlite")]
                Pool::Sqlite(pool) if !pool.is_closed() => Pool::Sqlite(local_pool(pool)),
                #[cfg(feature = "postgres")]
                Pool::Postgres(pool) if !pool.is_closed() => Pool::Postgres(local_pool(pool)),
                _ => return Err(self.error("begin", sqlx::Error::PoolClosed)),
            };
            let local = Self::new(self.id(), pool, self.access, self.page_rows)?;
            let result = local.scan_async(req, ctx).await;
            match &local.pool {
                #[cfg(feature = "sqlite")]
                Pool::Sqlite(pool) => pool.close().await,
                #[cfg(feature = "postgres")]
                Pool::Postgres(pool) => pool.close().await,
            }
            ctx.check()?;
            result
        })
    }
}

const PAGE: &str =
    "SELECT sample_at,sample_id,revision_id,source_row,available_at,revised_at,quality,value
    FROM its_history WHERE entity=$1 AND segment=$2 AND signal=$3 AND unit=$4
    AND sample_at >= $5 AND sample_at < $6 AND available_at <= $7
    AND (revised_at IS NULL OR revised_at <= $7)
    AND (sample_at,sample_id,revision_id,source_row) > ($8,$9,$10,$11)
    ORDER BY sample_at,sample_id,revision_id,source_row LIMIT $12";

type Record = (i64, i64, i64, i64, i64, Option<i64>, bool, Option<f64>);

/// 采样时刻、样本 ID、修订 ID、源行 ID。
pub type PageKey = (i64, i64, i64, i64);

/// 续读时连同已验收的前缀一起移动，不能替换来源、分区或查询条件。
pub struct Checkpoint<'a> {
    source: &'a SqlSource,
    req: &'a Scan<'a>,
    ctx: &'a RunContext,
    builder: SnapshotBuilder<'a>,
    version: [u8; 32],
    key: PageKey,
    rows: usize,
}

pub struct SqlRead<'a> {
    checkpoint: Checkpoint<'a>,
    tx: Option<(Tx, MemoryPermit)>,
}

impl SqlSource {
    #[cfg(feature = "sqlite")]
    pub fn sqlite(
        id: &str,
        pool: sqlx::SqlitePool,
        access: Access,
        page_rows: usize,
    ) -> Result<Self, Error> {
        Self::new(id, Pool::Sqlite(pool), access, page_rows)
    }

    #[cfg(feature = "postgres")]
    pub fn postgres(
        id: &str,
        pool: sqlx::PgPool,
        access: Access,
        page_rows: usize,
    ) -> Result<Self, Error> {
        Self::new(id, Pool::Postgres(pool), access, page_rows)
    }

    fn new(id: &str, pool: Pool, access: Access, page_rows: usize) -> Result<Self, Error> {
        if id.is_empty() || !id.chars().all(|c| c.is_alphanumeric() || "_.-".contains(c)) {
            return Err(Error::new(
                "invalid_source",
                "source_id",
                "sql",
                "数据源须使用公开注册名",
            ));
        }
        if access.subscribe || page_rows == 0 {
            return Err(Error::new(
                "invalid_source",
                "sql",
                id,
                "不支持订阅或页行数为零",
            ));
        }
        let limit = match &pool {
            #[cfg(feature = "sqlite")]
            Pool::Sqlite(pool) => pool.options().get_max_connections(),
            #[cfg(feature = "postgres")]
            Pool::Postgres(pool) => pool.options().get_max_connections(),
        };
        Ok(Self {
            id: id.into(),
            access,
            page_rows,
            pool,
            blocking: tokio::sync::Semaphore::new(limit as usize),
        })
    }

    /// 只导出白名单字段，不序列化连接池和连接配置。
    pub fn manifest(&self) -> impl serde::Serialize + '_ {
        #[derive(serde::Serialize)]
        struct Manifest<'a> {
            source_id: &'a str,
            backend: &'static str,
            read: bool,
            write: bool,
            page_rows: usize,
        }
        Manifest {
            source_id: self.id(),
            backend: match self.pool {
                #[cfg(feature = "sqlite")]
                Pool::Sqlite(_) => "sqlite",
                #[cfg(feature = "postgres")]
                Pool::Postgres(_) => "postgres",
            },
            read: self.access.read,
            write: self.access.write,
            page_rows: self.page_rows,
        }
    }

    fn error(&self, op: &str, err: sqlx::Error) -> Error {
        // 驱动原文可能包含地址、凭据或绑定值，只保留服务端状态码。
        let code = err.as_database_error().and_then(|e| e.code());
        let kind = match code.as_deref() {
            Some("8" | "42501" | "25006") => "permission_denied",
            Some("5" | "6" | "55P03") => "lock_timeout",
            _ => "sql_failed",
        };
        Error::new(
            kind,
            op,
            self.id(),
            format!("数据库操作失败，状态码={code:?}"),
        )
    }

    // 参数编码与驱动发送/绑定的副本可同时存在，按两份预留；不计调用方借出的原值。
    fn bindings(&self, ctx: &RunContext, sizes: &[usize]) -> Result<MemoryPermit, Error> {
        let bytes = sizes
            .iter()
            .try_fold(0usize, |sum, &n| sum.checked_add(n))
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| {
                Error::new(
                    "resource_exhausted",
                    "memory_bytes",
                    self.id(),
                    "SQL 参数长度溢出",
                )
            })?;
        ctx.reserve(bytes)
    }

    async fn begin(&self, ctx: &RunContext, _read: bool) -> Result<Tx, Error> {
        let tx = wait(ctx, async {
            match &self.pool {
                #[cfg(feature = "sqlite")]
                Pool::Sqlite(pool) => pool.begin().await.map(Tx::Sqlite),
                #[cfg(feature = "postgres")]
                Pool::Postgres(pool) if _read => pool
                    .begin_with("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
                    .await
                    .map(Tx::Postgres),
                #[cfg(feature = "postgres")]
                Pool::Postgres(pool) => pool.begin().await.map(Tx::Postgres),
            }
        })
        .await?
        .map_err(|e| self.error("begin", e))?;
        #[cfg(feature = "postgres")]
        let tx = match tx {
            Tx::Postgres(mut t) => {
                if _read {
                    // 第一次 SELECT 会冻结事务视图。先防止 TRUNCATE，再读取超时配置。
                    let lock = sqlx::query("LOCK TABLE its_history IN ACCESS SHARE MODE NOWAIT")
                        .execute(&mut *t)
                        .await;
                    self.completed("history_lock", lock, ctx)?;
                }
                // pg_settings 对这两项按毫秒返回。0 表示未设上限，较短的用户限制不能被放宽。
                // 只在本事务内生效，避免取消后占住连接，或污染池中下一个使用者。
                let limits = sqlx::query(
                    "SELECT pg_catalog.set_config(name, LEAST(NULLIF(setting::bigint, 0),
                        CASE name WHEN 'lock_timeout' THEN 300 ELSE 5000 END)::text, true)
                     FROM pg_catalog.pg_settings WHERE name IN ('lock_timeout', 'statement_timeout')"
                ).execute(&mut *t).await;
                self.completed("timeouts", limits, ctx)?;
                Tx::Postgres(t)
            }
            #[cfg(feature = "sqlite")]
            tx => tx,
        };
        Ok(tx)
    }

    // 已发到数据库的命令按连接的锁/语句上限等待结束。取消期间不归还连接或许可。
    fn completed<T>(
        &self,
        op: &str,
        result: Result<T, sqlx::Error>,
        ctx: &RunContext,
    ) -> Result<T, Error> {
        ctx.check()?;
        result.map_err(|e| self.error(op, e))
    }

    async fn begin_read(
        &self,
        req: &Scan<'_>,
        ctx: &RunContext,
    ) -> Result<(Tx, MemoryPermit, [u8; 32]), Error> {
        // 页查询的四个文本参数和八个整数先于连接申请；暂停时随事务释放。
        let signal = &req.projection[0];
        let bindings = self.bindings(
            ctx,
            &[
                req.entity.len(),
                req.segment.len(),
                signal.name.len(),
                signal.unit.len(),
                size_of::<[i64; 8]>(),
            ],
        )?;
        let mut tx = self.begin(ctx, true).await?;
        // 两个后端都生成 16 字节令牌，异常大字段必须在数据库侧拒绝。
        let result = on_tx!(&mut tx, |t| sqlx::query_scalar(
            "SELECT token FROM its_version WHERE id=1 AND octet_length(token)=16"
        )
        .fetch_optional(&mut **t)
        .await);
        let token: Vec<u8> = self.completed("version", result, ctx)?.ok_or_else(|| {
            Error::new(
                "invalid_version",
                "version",
                self.id(),
                "缺少有效的历史版本令牌",
            )
        })?;
        Ok((tx, bindings, Sha256::digest(token).into()))
    }

    /// 打开时在同一事务视图中读取版本号与数据页，后续提交的插入只对新建的扫描可见。
    pub async fn open<'a>(
        &'a self,
        req: &'a Scan<'a>,
        ctx: &'a RunContext,
    ) -> Result<SqlRead<'a>, Error> {
        self.require(Capability::Read, ctx)?;
        if req.projection.len() != 1 {
            return Err(Error::new(
                "invalid_scan",
                "projection",
                self.id(),
                "每个 SQL 流须指定一个测点",
            ));
        }
        let rows = self.page_rows.min(req.page_bytes / size_of::<Record>());
        if rows == 0 {
            return Err(Error::new(
                "invalid_page",
                "page_bytes",
                self.id(),
                "页预算不足一行",
            ));
        }
        let (tx, bindings, version) = self.begin_read(req, ctx).await?;
        let builder = SnapshotBuilder::new(self.id(), req, version, ctx)?;
        let checkpoint = Checkpoint {
            source: self,
            req,
            ctx,
            builder,
            version,
            key: (req.samples.start, -1, -1, -1),
            rows,
        };
        Ok(SqlRead {
            checkpoint,
            tx: Some((tx, bindings)),
        })
    }

    pub async fn scan_async(&self, req: &Scan<'_>, ctx: &RunContext) -> Result<Snapshot, Error> {
        self.open(req, ctx).await?.finish().await
    }
}

impl<'a> Checkpoint<'a> {
    fn push(&mut self, record: Record) -> Result<(), Error> {
        let (sample_at, sample, revision, row, available_at, revised_at, quality, value) = record;
        let next = (sample_at, sample, revision, row);
        if next <= self.key || sample < 0 || revision < 0 || row < 0 {
            return Err(Error::new(
                "invalid_cursor",
                "page",
                self.source.id(),
                "无效的全序键",
            ));
        }
        self.builder.push_with(|| Observation {
            sample_at,
            sample_id: sample as u64,
            revision_id: revision as u64,
            source_row: row as u64,
            available_at,
            revised_at,
            quality,
            values: Box::new([value]),
        })?;
        self.key = next;
        Ok(())
    }

    pub async fn resume(self) -> Result<SqlRead<'a>, Error> {
        self.ctx.check()?;
        let (tx, bindings, version) = self.source.begin_read(self.req, self.ctx).await?;
        if self.version != version {
            return Err(Error::new(
                "version_changed",
                "resume",
                self.source.id(),
                "事务快照已变更，拒绝拼接新旧页",
            ));
        }
        Ok(SqlRead {
            checkpoint: self,
            tx: Some((tx, bindings)),
        })
    }
}

impl<'a> SqlRead<'a> {
    fn take_tx(&mut self) -> Result<(Tx, MemoryPermit), Error> {
        self.tx.take().ok_or_else(|| {
            Error::new(
                "invalid_cursor",
                "transaction",
                self.checkpoint.source.id(),
                "读取已中断，事务失效",
            )
        })
    }

    /// 一整页通过后才交出最后确认键；只有空页表示结束。
    pub async fn next_page(&mut self) -> Result<Option<PageKey>, Error> {
        // 中断时让事务随 future 丢弃，禁止从部分写入的前缀继续。
        let (mut tx, bindings) = self.take_tx()?;
        let cp = &mut self.checkpoint;
        let _page = cp.ctx.reserve(cp.rows * size_of::<Record>())?;
        let req = cp.req;
        let signal = &req.projection[0];
        let key = cp.key;
        let mut page = on_tx!(&mut tx, |t| sqlx::query_as::<_, Record>(PAGE)
            .bind(req.entity)
            .bind(req.segment)
            .bind(&signal.name)
            .bind(&signal.unit)
            .bind(req.samples.start)
            .bind(req.samples.end)
            .bind(req.visible_at)
            .bind(key.0)
            .bind(key.1)
            .bind(key.2)
            .bind(key.3)
            .bind(cp.rows as i64)
            .fetch(&mut **t));
        // 逐行处理，避免整页 Vec 扩容越过页预算。拒绝后只排空本页，不提前释放连接。
        let mut accepted = Ok(());
        while let Some(record) = std::future::poll_fn(|cx| page.as_mut().poll_next(cx)).await {
            if accepted.is_ok() {
                accepted = cp
                    .source
                    .completed("page", record, cp.ctx)
                    .and_then(|r| cp.push(r));
            }
        }
        drop(page);
        accepted?;
        cp.ctx.check()?;
        self.tx = Some((tx, bindings));
        Ok((cp.key != key).then_some(cp.key))
    }

    /// 释放数据库连接，保留已确认的前缀及其内存许可。
    pub async fn pause(mut self) -> Result<Checkpoint<'a>, Error> {
        let (tx, _bindings) = self.take_tx()?;
        self.checkpoint.source.completed(
            "pause",
            on_tx!(tx, |t| t.rollback().await),
            self.checkpoint.ctx,
        )?;
        Ok(self.checkpoint)
    }

    pub async fn finish(mut self) -> Result<Snapshot, Error> {
        while self.next_page().await?.is_some() {}
        let (tx, _bindings) = self.take_tx()?;
        self.checkpoint.source.completed(
            "commit",
            on_tx!(tx, |t| t.commit().await),
            self.checkpoint.ctx,
        )?;
        self.checkpoint.builder.finish()
    }
}
