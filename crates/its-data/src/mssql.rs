//! SQL Server 历史读写适配器（基于微软 `mssql-rs`/`mssql-tds`，显式禁用 `arrow` 与集成认证）。
//! 每次读取一个实体、工况段和测点；时间列使用 `DATETIME2(3)` 与 UTC 毫秒无损映射。
//! 仅公开注册名与脱敏数字错误码进入快照、清单和诊断。
use super::{Access, Capability, Observation, Scan, Snapshot, SnapshotBuilder, Source};
use its_core::{Error, MemoryPermit, RunContext};
use mssql_tds::connection::tds_client::{ExecuteOptions, ResultSet, StatementResult, TdsClient};
use mssql_tds::core::{CancelHandle, EncryptionSetting, Version};
use mssql_tds::datatypes::column_values::{
    SqlDate, SqlDateTime, SqlDateTime2, SqlDateTimeOffset, SqlMoney, SqlSmallDateTime,
    SqlSmallMoney, SqlTime, SqlXml,
};
use mssql_tds::datatypes::decoder::DecimalParts;
use mssql_tds::datatypes::row_writer::RowWriter;
use mssql_tds::datatypes::sql_json::SqlJson;
use mssql_tds::datatypes::sql_string::{EncodingType, SqlString};
use mssql_tds::datatypes::sql_vector::SqlVector;
use mssql_tds::datatypes::sqltypes::SqlType;
use mssql_tds::error::Error as TdsError;
use mssql_tds::message::parameters::rpc_parameters::{RpcParameter, StatusFlags};
use mssql_tds::message::transaction_management::TransactionIsolationLevel;
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::future::Future;
use std::time::Duration;

mod write;
pub use write::{Receipt, Submission};

/// 启用快照隔离须在目标数据库上于事务外单独执行。
pub const MSSQL_ENABLE_SNAPSHOT: &str = "ALTER DATABASE CURRENT SET ALLOW_SNAPSHOT_ISOLATION ON";

/// 以独立 `GO` 批次分隔的建表、索引、版本表与触发器 DDL。
pub const MSSQL_SCHEMA: &str = include_str!("mssql/mssql.sql");

/// 将 `MSSQL_SCHEMA` 拆分为可通过 TDS 直接顺序执行的独立 T-SQL 批次。
pub fn schema_batches() -> Vec<&'static str> {
    let mut batches = Vec::new();
    let mut start = 0usize;
    let mut offset = 0usize;
    for line in MSSQL_SCHEMA.split_inclusive('\n') {
        let trimmed = line.trim();
        if trimmed.eq_ignore_ascii_case("GO") {
            let chunk = MSSQL_SCHEMA[start..offset].trim();
            if !chunk.is_empty() {
                batches.push(chunk);
            }
            start = offset + line.len();
        }
        offset += line.len();
    }
    let tail = MSSQL_SCHEMA[start..].trim();
    if !tail.is_empty() {
        batches.push(tail);
    }
    batches
}

const UNIX_EPOCH_DAYS: i64 = 719_162; // 1970-01-01 相对 0001-01-01 的天数
const MAX_SQL_DAYS: i64 = 3_652_058; // 9999-12-31 相对 0001-01-01 的天数
const MS_PER_DAY: i64 = 86_400_000;
const TICKS_PER_MS: u64 = 10_000; // SqlTime.time_nanoseconds 实为 100ns 计数
const LOCK_TIMEOUT_MS: &str = "SET LOCK_TIMEOUT 300";
const READ_SESSION_SETUP: &str = "SET TRANSACTION ISOLATION LEVEL SNAPSHOT; SET LOCK_TIMEOUT 300;";
const WRITE_SESSION_SETUP: &str = "SET XACT_ABORT ON; SET LOCK_TIMEOUT 300;";
const STATEMENT_TIMEOUT_SECS: u32 = 5;
const CANCEL_TIMEOUT_SECS: u32 = 2;

const VERSION_SQL: &str = "SELECT token FROM its_version WHERE id=1 AND DATALENGTH(token)=16";
const PAGE_SQL: &str = "SELECT TOP (@P12)
        sample_at,sample_id,revision_id,source_row,available_at,revised_at,quality,value
    FROM its_history
    WHERE entity=@P1 AND DATALENGTH(entity)=DATALENGTH(@P1)
      AND segment=@P2 AND DATALENGTH(segment)=DATALENGTH(@P2)
      AND signal=@P3 AND DATALENGTH(signal)=DATALENGTH(@P3)
      AND unit=@P4 AND DATALENGTH(unit)=DATALENGTH(@P4)
      AND sample_at>=@P5 AND sample_at<@P6
      AND available_at<=@P7
      AND (revised_at IS NULL OR revised_at<=@P7)
      AND (
          sample_at>@P8
          OR (sample_at=@P8 AND sample_id>@P9)
          OR (sample_at=@P8 AND sample_id=@P9 AND revision_id>@P10)
          OR (sample_at=@P8 AND sample_id=@P9 AND revision_id=@P10 AND source_row>@P11)
      )
    ORDER BY sample_at,sample_id,revision_id,source_row";

/// 无损转换 UTC 毫秒到 `DATETIME2(3)`；越界时返回 `invalid_timestamp`。
pub fn utc_ms_to_datetime2(ms: i64) -> Result<SqlDateTime2, Error> {
    let days = ms.div_euclid(MS_PER_DAY) + UNIX_EPOCH_DAYS;
    let ms_of_day = ms.rem_euclid(MS_PER_DAY) as u64;
    if !(0..=MAX_SQL_DAYS).contains(&days) {
        return Err(Error::new(
            "invalid_timestamp",
            "timestamp",
            "mssql",
            "UTC 毫秒超出 SQL Server DATETIME2(3) 表示范围",
        ));
    }
    Ok(SqlDateTime2 {
        days: days as u32,
        time: SqlTime {
            time_nanoseconds: ms_of_day * TICKS_PER_MS,
            scale: 3,
        },
    })
}

/// 无损转换 `DATETIME2` 到 UTC 毫秒；亚毫秒精度非零或越界时拒绝。
pub fn datetime2_to_utc_ms(dt: &SqlDateTime2) -> Result<i64, Error> {
    if i64::from(dt.days) > MAX_SQL_DAYS {
        return Err(Error::new(
            "invalid_timestamp",
            "timestamp",
            "mssql",
            "DATETIME2 日期超出范围",
        ));
    }
    if dt.time.time_nanoseconds % TICKS_PER_MS != 0 {
        return Err(Error::new(
            "invalid_timestamp",
            "timestamp",
            "mssql",
            "DATETIME2 含非整毫秒小数，拒绝静默截断",
        ));
    }
    let ms_of_day = dt.time.time_nanoseconds / TICKS_PER_MS;
    if ms_of_day >= MS_PER_DAY as u64 {
        return Err(Error::new(
            "invalid_timestamp",
            "timestamp",
            "mssql",
            "DATETIME2 日内时间超出范围",
        ));
    }
    let rel_days = i64::from(dt.days) - UNIX_EPOCH_DAYS;
    rel_days
        .checked_mul(MS_PER_DAY)
        .and_then(|d| d.checked_add(ms_of_day as i64))
        .ok_or_else(|| {
            Error::new(
                "invalid_timestamp",
                "timestamp",
                "mssql",
                "DATETIME2 换算 UTC 毫秒溢出",
            )
        })
}

/// 仅提取四段数字版本号，不输出服务端主机名或登录横幅。
pub fn sanitize_server_version(version: Option<Version>) -> Option<String> {
    version.map(|v| format!("{}.{}.{}.{}", v.major, v.minor, v.build, v.revision))
}

/// 采样时刻、样本 ID、修订 ID、源行 ID。
pub type PageKey = (i64, i64, i64, i64);

type Record = (i64, i64, i64, i64, i64, Option<i64>, bool, Option<f64>);

pub struct MssqlSource {
    id: String,
    access: Access,
    page_rows: usize,
    config: mssql_rs::Config,
    pool: mssql_rs::Pool,
    blocking: tokio::sync::Semaphore,
}

impl Source for MssqlSource {
    fn id(&self) -> &str {
        &self.id
    }

    fn access(&self) -> Access {
        self.access
    }
}

/// 续读时连同已验收的前缀一起移动，不能替换来源、分区或查询条件。
pub struct Checkpoint<'a> {
    source: &'a MssqlSource,
    req: &'a Scan<'a>,
    ctx: &'a RunContext,
    builder: SnapshotBuilder<'a>,
    version: [u8; 32],
    key: PageKey,
    rows: usize,
}

pub struct MssqlRead<'a> {
    checkpoint: Checkpoint<'a>,
    conn: Option<(mssql_rs::PooledConnection, MemoryPermit)>,
}

// 仅在 future 被提前丢弃时标记连接失效；正常完成或协作取消后由调用方决定回滚/归还。
struct OpGuard<'a> {
    client: &'a mut TdsClient,
    armed: bool,
}

impl<'a> OpGuard<'a> {
    fn new(client: &'a mut TdsClient) -> Self {
        Self {
            client,
            armed: true,
        }
    }

    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for OpGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.client.mark_connection_dead();
        }
    }
}

async fn wait<T>(ctx: &RunContext, pending: impl Future<Output = T>) -> Result<T, Error> {
    let mut pending = std::pin::pin!(pending);
    loop {
        ctx.check()?;
        if let Ok(value) = tokio::time::timeout(Duration::from_millis(10), &mut pending).await {
            ctx.check()?;
            return Ok(value);
        }
    }
}

// 协作取消：收到取消/超时后发信号并持续轮询至 mssql-tds 完成 ATTENTION 清理，绝不丢弃在途 future。
// 类型擦除阻断 mssql-tds 深层异步状态机在 Rust 1.95.0 下的布局递归溢出。
async fn run_cancellable<T>(
    ctx: &RunContext,
    cancel: &CancelHandle,
    mut pending: std::pin::Pin<Box<dyn Future<Output = Result<T, TdsError>> + Send + '_>>,
) -> Result<T, TdsError> {
    let mut signalled = false;
    loop {
        if !signalled && ctx.check().is_err() {
            cancel.cancel();
            signalled = true;
        }
        if let Ok(res) = tokio::time::timeout(Duration::from_millis(10), &mut pending).await {
            return res;
        }
    }
}

fn new_cancel_handle() -> CancelHandle {
    let mut cancel = CancelHandle::new();
    cancel.set_cancel_timeout_secs(CANCEL_TIMEOUT_SECS);
    cancel
}

fn exec_options(cancel: &CancelHandle) -> ExecuteOptions<'_> {
    ExecuteOptions::new()
        .timeout_secs(STATEMENT_TIMEOUT_SECS)
        .cancel(cancel)
}

pub(super) fn str_binding_bytes(s: &str) -> usize {
    s.len().max(s.encode_utf16().count().saturating_mul(2))
}

pub(super) fn nvarchar_param(s: &str) -> SqlType {
    if s.encode_utf16().count() > 4000 {
        SqlType::NVarcharMax(Some(SqlString::from_utf8_string(s.to_string())))
    } else {
        SqlType::NVarchar(Some(SqlString::from_utf8_string(s.to_string())), 4000)
    }
}

pub(super) fn param(name: &str, value: SqlType) -> RpcParameter {
    RpcParameter::new(Some(name.to_string()), StatusFlags::NONE, value)
}

pub(super) async fn exec_batch_no_rows(
    source: &MssqlSource,
    conn: &mut mssql_rs::PooledConnection,
    op: &str,
    sql: &str,
    ctx: &RunContext,
) -> Result<(), Error> {
    ctx.check()?;
    let cancel = new_cancel_handle();
    let client = conn.inner_mut();
    if client.is_connection_dead() {
        return Err(Error::new("sql_failed", op, source.id(), "连接已失效"));
    }
    let guard = OpGuard::new(client);
    let outcome = run_cancellable(
        ctx,
        &cancel,
        Box::pin(async {
            guard.client.close_query().await?;
            guard
                .client
                .execute(sql.to_string(), exec_options(&cancel))
                .await?;
            while guard.client.advance_to_rows().await? {}
            Ok(())
        }),
    )
    .await;
    guard.disarm();
    source.completed(op, outcome, ctx)
}

pub(super) async fn exec_sp_no_rows(
    source: &MssqlSource,
    conn: &mut mssql_rs::PooledConnection,
    op: &str,
    sql: &str,
    params: Vec<RpcParameter>,
    ctx: &RunContext,
) -> Result<u64, Error> {
    ctx.check()?;
    let cancel = new_cancel_handle();
    let client = conn.inner_mut();
    if client.is_connection_dead() {
        return Err(Error::new("sql_failed", op, source.id(), "连接已失效"));
    }
    let guard = OpGuard::new(client);
    let outcome = run_cancellable(
        ctx,
        &cancel,
        Box::pin(async {
            guard.client.close_query().await?;
            let mut status = guard
                .client
                .execute_sp_executesql(sql.to_string(), params, exec_options(&cancel))
                .await?;
            let mut affected = 0u64;
            loop {
                match status {
                    StatementResult::Rows => while guard.client.next_row().await?.is_some() {},
                    StatementResult::NoRows { rows_affected } => {
                        if let Some(n) = rows_affected {
                            affected = affected.saturating_add(n);
                        }
                    }
                    StatementResult::End => break,
                }
                status = guard.client.advance().await?;
            }
            Ok(affected)
        }),
    )
    .await;
    guard.disarm();
    source.completed(op, outcome, ctx)
}

pub(super) async fn run_query_single_row<W: RowWriter + Send>(
    source: &MssqlSource,
    conn: &mut mssql_rs::PooledConnection,
    op: &str,
    sql: &str,
    params: Vec<RpcParameter>,
    writer: &mut W,
    ctx: &RunContext,
) -> Result<bool, Error> {
    ctx.check()?;
    let cancel = new_cancel_handle();
    let client = conn.inner_mut();
    if client.is_connection_dead() {
        return Err(Error::new("sql_failed", op, source.id(), "连接已失效"));
    }
    let guard = OpGuard::new(client);
    let outcome = run_cancellable(
        ctx,
        &cancel,
        Box::pin(async {
            guard.client.close_query().await?;
            if params.is_empty() {
                guard
                    .client
                    .execute(sql.to_string(), exec_options(&cancel))
                    .await?;
            } else {
                guard
                    .client
                    .execute_sp_executesql(sql.to_string(), params, exec_options(&cancel))
                    .await?;
            }
            let mut found = false;
            while guard.client.on_rows() || guard.client.advance_to_rows().await? {
                if !found && guard.client.next_row_into(writer).await? {
                    found = true;
                }
                while guard.client.next_row().await?.is_some() {}
                if !guard.client.advance_to_rows().await? {
                    break;
                }
            }
            Ok(found)
        }),
    )
    .await;
    guard.disarm();
    source.completed(op, outcome, ctx)
}

pub(super) async fn begin_write_tx(
    source: &MssqlSource,
    conn: &mut mssql_rs::PooledConnection,
    ctx: &RunContext,
) -> Result<(), Error> {
    exec_batch_no_rows(source, conn, "timeouts", WRITE_SESSION_SETUP, ctx).await?;
    let cancel = new_cancel_handle();
    let client = conn.inner_mut();
    let guard = OpGuard::new(client);
    let outcome = run_cancellable(
        ctx,
        &cancel,
        Box::pin(async {
            guard
                .client
                .begin_transaction_with_options(
                    TransactionIsolationLevel::ReadCommitted,
                    None,
                    exec_options(&cancel),
                )
                .await
        }),
    )
    .await;
    guard.disarm();
    source.completed("begin", outcome, ctx)
}

pub(super) async fn commit_tx(
    source: &MssqlSource,
    conn: &mut mssql_rs::PooledConnection,
    ctx: &RunContext,
) -> Result<(), Error> {
    let cancel = new_cancel_handle();
    let client = conn.inner_mut();
    let guard = OpGuard::new(client);
    let outcome = run_cancellable(
        ctx,
        &cancel,
        Box::pin(async {
            guard
                .client
                .commit_transaction_with_options(None, None, exec_options(&cancel))
                .await
        }),
    )
    .await;
    guard.disarm();
    source.completed("commit", outcome, ctx)
}

pub(super) async fn rollback_tx(
    source: &MssqlSource,
    conn: &mut mssql_rs::PooledConnection,
    _ctx: &RunContext,
) {
    let client = conn.inner_mut();
    if client.is_connection_dead() {
        return;
    }
    if !client.has_active_transaction() {
        return;
    }
    let cancel = new_cancel_handle();
    let guard = OpGuard::new(client);
    let res = guard
        .client
        .rollback_transaction_with_options(None, None, exec_options(&cancel))
        .await;
    guard.disarm();
    if res.is_err() {
        client.mark_connection_dead();
    }
    let _ = source;
}

impl super::HistorySource for MssqlSource {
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
            .map_err(|_| {
                Error::new("runtime_failed", "scan", self.id(), "无法启动 MSSQL 运行时")
            })?;
        rt.block_on(async {
            let _permit = wait(ctx, self.blocking.acquire())
                .await?
                .map_err(|_| Error::new("sql_failed", "begin", self.id(), "连接并发限额已关闭"))?;
            let local = Self::new(
                self.id(),
                self.config.clone(),
                1,
                self.access,
                self.page_rows,
            )?;
            let result = local.scan_async(req, ctx).await;
            drop(local);
            ctx.check()?;
            result
        })
    }
}

impl MssqlSource {
    /// 装配独立连接池。禁止 `Off`/`NotSupported` 明文或 `LoginOnly` 降级，也不隐式跳过证书校验。
    pub fn new(
        id: &str,
        config: mssql_rs::Config,
        max_connections: usize,
        access: Access,
        page_rows: usize,
    ) -> Result<Self, Error> {
        if id.is_empty() || !id.chars().all(|c| c.is_alphanumeric() || "_.-".contains(c)) {
            return Err(Error::new(
                "invalid_source",
                "source_id",
                "mssql",
                "数据源须使用公开注册名",
            ));
        }
        if access.subscribe || page_rows == 0 || max_connections == 0 {
            return Err(Error::new(
                "invalid_source",
                "mssql",
                id,
                "不支持订阅，且页行数与连接上限须大于零",
            ));
        }
        let enc = config.to_client_context().encryption_options;
        if matches!(enc.mode, EncryptionSetting::PreferOff) || enc.trust_server_certificate {
            return Err(Error::new(
                "invalid_source",
                "encryption",
                id,
                "SQL Server 适配器要求启用 TLS 加密且禁止跳过证书校验",
            ));
        }
        let pool = mssql_rs::TdsManager::create_pool(config.clone(), max_connections)
            .map_err(|_| Error::new("invalid_source", "pool", id, "无法创建 SQL Server 连接池"))?;
        Ok(Self {
            id: id.into(),
            access,
            page_rows,
            config,
            pool,
            blocking: tokio::sync::Semaphore::new(max_connections),
        })
    }

    /// 只导出白名单字段，不序列化连接配置、主机、账户或证书路径。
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
            backend: "mssql",
            read: self.access.read,
            write: self.access.write,
            page_rows: self.page_rows,
        }
    }

    /// 映射驱动错误，只保留脱敏类别与服务端数字错误号，绝不透传消息原文、地址、路径或凭据。
    pub fn map_tds_error(&self, op: &str, err: &TdsError) -> Error {
        match err {
            TdsError::SqlServerError { diagnostics } => {
                let codes: Vec<u32> = diagnostics.errors.iter().map(|e| e.number).collect();
                let kind = if codes
                    .iter()
                    .any(|c| matches!(c, 229 | 230 | 262 | 297 | 300))
                {
                    "permission_denied"
                } else if codes.contains(&1222) {
                    "lock_timeout"
                } else if codes.contains(&3960) {
                    "version_changed"
                } else {
                    "sql_failed"
                };
                Error::new(
                    kind,
                    op,
                    self.id(),
                    format!("数据库操作失败，错误号={codes:?}"),
                )
            }
            TdsError::TlsError(_)
            | TdsError::TlsHandshakeError { .. }
            | TdsError::CertificateExpired
            | TdsError::CertificateMismatch
            | TdsError::CertificateNotFound { .. }
            | TdsError::InvalidCertificateFormat { .. }
            | TdsError::CertificateFileIoError { .. }
            | TdsError::NoServerCertificate => {
                let detail = match err {
                    TdsError::CertificateExpired => "expired",
                    TdsError::CertificateMismatch => "mismatch",
                    TdsError::CertificateNotFound { .. } => "not_found",
                    TdsError::InvalidCertificateFormat { .. } => "invalid_format",
                    TdsError::CertificateFileIoError { .. } => "file_io",
                    TdsError::NoServerCertificate => "missing_cert",
                    _ => "handshake",
                };
                Error::new(
                    "tls_failed",
                    op,
                    self.id(),
                    format!("TLS 校验或握手失败（{detail}）"),
                )
            }
            TdsError::TimeoutError(_) => {
                Error::new("lock_timeout", op, self.id(), "数据库操作超时")
            }
            TdsError::OperationCancelledError(_) => {
                Error::new("cancelled", op, self.id(), "数据库操作已取消")
            }
            TdsError::ConnectionClosed(_) | TdsError::ConnectionError(_) | TdsError::Io(_) => {
                Error::new("connection_failed", op, self.id(), "数据库连接或传输失败")
            }
            TdsError::TypeConversionError(_) => {
                Error::new("invalid_observation", op, self.id(), "数据库类型转换失败")
            }
            _ => Error::new("sql_failed", op, self.id(), "数据库操作失败"),
        }
    }

    fn completed<T>(
        &self,
        op: &str,
        result: Result<T, TdsError>,
        ctx: &RunContext,
    ) -> Result<T, Error> {
        ctx.check()?;
        result.map_err(|e| self.map_tds_error(op, &e))
    }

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

    async fn acquire(&self, ctx: &RunContext) -> Result<mssql_rs::PooledConnection, Error> {
        let pending: std::pin::Pin<Box<dyn Future<Output = _> + Send + '_>> =
            Box::pin(self.pool.get());
        let res = wait(ctx, pending).await?;
        res.map_err(|err| {
            // 若底层是 mssql_rs::Error::Tds，保留脱敏错误码。
            if let Some(tds) = extract_tds_from_pool_err(&err) {
                self.map_tds_error("begin", tds)
            } else {
                Error::new(
                    "connection_failed",
                    "begin",
                    self.id(),
                    "无法获取数据库连接",
                )
            }
        })
    }

    async fn begin_read(
        &self,
        req: &Scan<'_>,
        ctx: &RunContext,
    ) -> Result<(mssql_rs::PooledConnection, MemoryPermit, [u8; 32]), Error> {
        let signal = &req.projection[0];
        let bindings = self.bindings(
            ctx,
            &[
                str_binding_bytes(req.entity),
                str_binding_bytes(req.segment),
                str_binding_bytes(&signal.name),
                str_binding_bytes(&signal.unit),
                size_of::<[i64; 8]>(),
            ],
        )?;
        let mut conn = self.acquire(ctx).await?;
        exec_batch_no_rows(self, &mut conn, "timeouts", READ_SESSION_SETUP, ctx).await?;
        let cancel = new_cancel_handle();
        let client = conn.inner_mut();
        let guard = OpGuard::new(client);
        let begun = run_cancellable(
            ctx,
            &cancel,
            Box::pin(async {
                guard
                    .client
                    .begin_transaction_with_options(
                        TransactionIsolationLevel::Snapshot,
                        None,
                        exec_options(&cancel),
                    )
                    .await
            }),
        )
        .await;
        guard.disarm();
        self.completed("begin", begun, ctx)?;
        // 确保 LOCK_TIMEOUT 在快照事务内生效；失败时先回滚再淘汰连接，避免归还活跃事务。
        if let Err(err) =
            exec_batch_no_rows(self, &mut conn, "timeouts", LOCK_TIMEOUT_MS, ctx).await
        {
            rollback_tx(self, &mut conn, ctx).await;
            conn.inner_mut().mark_connection_dead();
            return Err(err);
        }

        let mut writer = VersionRowWriter::default();
        let found = run_query_single_row(
            self,
            &mut conn,
            "version",
            VERSION_SQL,
            Vec::new(),
            &mut writer,
            ctx,
        )
        .await;
        let found = match found {
            Ok(f) => f,
            Err(err) => {
                rollback_tx(self, &mut conn, ctx).await;
                return Err(err);
            }
        };
        let token = if found {
            writer.take(self.id()).ok()
        } else {
            None
        }
        .ok_or_else(|| {
            Error::new(
                "invalid_version",
                "version",
                self.id(),
                "缺少有效的历史版本令牌",
            )
        });
        let token = match token {
            Ok(t) => t,
            Err(err) => {
                rollback_tx(self, &mut conn, ctx).await;
                return Err(err);
            }
        };
        Ok((conn, bindings, Sha256::digest(token).into()))
    }

    pub async fn open<'a>(
        &'a self,
        req: &'a Scan<'a>,
        ctx: &'a RunContext,
    ) -> Result<MssqlRead<'a>, Error> {
        self.require(Capability::Read, ctx)?;
        if req.projection.len() != 1 {
            return Err(Error::new(
                "invalid_scan",
                "projection",
                self.id(),
                "每个 SQL Server 流须指定一个测点",
            ));
        }
        // 在获取连接前预校验起止时间戳可无损映射到 DATETIME2(3)。
        utc_ms_to_datetime2(req.samples.start)?;
        utc_ms_to_datetime2(req.samples.end)?;
        utc_ms_to_datetime2(req.visible_at)?;
        let rows = self.page_rows.min(req.page_bytes / size_of::<Record>());
        if rows == 0 {
            return Err(Error::new(
                "invalid_page",
                "page_bytes",
                self.id(),
                "页预算不足一行",
            ));
        }
        let (conn, bindings, version) = self.begin_read(req, ctx).await?;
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
        Ok(MssqlRead {
            checkpoint,
            conn: Some((conn, bindings)),
        })
    }

    pub async fn scan_async(&self, req: &Scan<'_>, ctx: &RunContext) -> Result<Snapshot, Error> {
        self.open(req, ctx).await?.finish().await
    }
}

// 避免直接依赖 deadpool crate：通过 std::error::Error::source 提取 mssql_rs::Error。
fn extract_tds_from_pool_err<'a>(
    err: &'a (dyn std::error::Error + 'static),
) -> Option<&'a TdsError> {
    let mut current: Option<&'a (dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = current {
        if let Some(merr) = e.downcast_ref::<mssql_rs::Error>() {
            if let mssql_rs::Error::Tds(tds) = merr {
                return Some(tds);
            }
        }
        if let Some(tds) = e.downcast_ref::<TdsError>() {
            return Some(tds);
        }
        current = e.source();
    }
    None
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

    pub async fn resume(self) -> Result<MssqlRead<'a>, Error> {
        self.ctx.check()?;
        let (mut conn, bindings, version) = self.source.begin_read(self.req, self.ctx).await?;
        if self.version != version {
            rollback_tx(self.source, &mut conn, self.ctx).await;
            return Err(Error::new(
                "version_changed",
                "resume",
                self.source.id(),
                "事务快照已变更，拒绝拼接新旧页",
            ));
        }
        Ok(MssqlRead {
            checkpoint: self,
            conn: Some((conn, bindings)),
        })
    }
}

impl<'a> MssqlRead<'a> {
    fn take_conn(&mut self) -> Result<(mssql_rs::PooledConnection, MemoryPermit), Error> {
        self.conn.take().ok_or_else(|| {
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
        let (mut conn, bindings) = self.take_conn()?;
        let cp = &mut self.checkpoint;
        let _page = cp.ctx.reserve(cp.rows * size_of::<Record>())?;
        let req = cp.req;
        let signal = &req.projection[0];
        let key = cp.key;
        let params = vec![
            param("@P1", nvarchar_param(req.entity)),
            param("@P2", nvarchar_param(req.segment)),
            param("@P3", nvarchar_param(&signal.name)),
            param("@P4", nvarchar_param(&signal.unit)),
            param(
                "@P5",
                SqlType::DateTime2(Some(utc_ms_to_datetime2(req.samples.start)?)),
            ),
            param(
                "@P6",
                SqlType::DateTime2(Some(utc_ms_to_datetime2(req.samples.end)?)),
            ),
            param(
                "@P7",
                SqlType::DateTime2(Some(utc_ms_to_datetime2(req.visible_at)?)),
            ),
            param("@P8", SqlType::DateTime2(Some(utc_ms_to_datetime2(key.0)?))),
            param("@P9", SqlType::BigInt(Some(key.1))),
            param("@P10", SqlType::BigInt(Some(key.2))),
            param("@P11", SqlType::BigInt(Some(key.3))),
            param("@P12", SqlType::BigInt(Some(cp.rows as i64))),
        ];
        let cancel = new_cancel_handle();
        let client = conn.inner_mut();
        if client.is_connection_dead() {
            return Err(Error::new(
                "connection_failed",
                "page",
                cp.source.id(),
                "连接已失效",
            ));
        }
        let mut accepted: Result<(), Error> = Ok(());
        let mut writer = HistoryRowWriter::default();
        let guard = OpGuard::new(client);
        let outcome = run_cancellable(
            cp.ctx,
            &cancel,
            Box::pin(async {
                guard.client.close_query().await?;
                guard
                    .client
                    .execute_sp_executesql(PAGE_SQL.to_string(), params, exec_options(&cancel))
                    .await?;
                while guard.client.on_rows() || guard.client.advance_to_rows().await? {
                    while guard.client.next_row_into(&mut writer).await? {
                        if accepted.is_ok() {
                            accepted = cp
                                .ctx
                                .check()
                                .and_then(|()| writer.take(cp.source.id()))
                                .and_then(|r| cp.push(r));
                        } else {
                            writer.reset();
                        }
                    }
                    if !guard.client.advance_to_rows().await? {
                        break;
                    }
                }
                Ok(())
            }),
        )
        .await;
        guard.disarm();
        if let Err(err) = cp.source.completed("page", outcome, cp.ctx) {
            rollback_tx(cp.source, &mut conn, cp.ctx).await;
            conn.inner_mut().mark_connection_dead();
            return Err(err);
        }
        if let Err(err) = accepted {
            rollback_tx(cp.source, &mut conn, cp.ctx).await;
            return Err(err);
        }
        if let Err(err) = cp.ctx.check() {
            rollback_tx(cp.source, &mut conn, cp.ctx).await;
            return Err(err);
        }
        self.conn = Some((conn, bindings));
        Ok((cp.key != key).then_some(cp.key))
    }

    /// 释放数据库连接，保留已确认的前缀及其内存许可。
    pub async fn pause(mut self) -> Result<Checkpoint<'a>, Error> {
        let (mut conn, _bindings) = self.take_conn()?;
        rollback_tx(self.checkpoint.source, &mut conn, self.checkpoint.ctx).await;
        self.checkpoint.ctx.check()?;
        Ok(self.checkpoint)
    }

    pub async fn finish(mut self) -> Result<Snapshot, Error> {
        while self.next_page().await?.is_some() {}
        let (mut conn, _bindings) = self.take_conn()?;
        if let Err(err) = commit_tx(self.checkpoint.source, &mut conn, self.checkpoint.ctx).await {
            conn.inner_mut().mark_connection_dead();
            return Err(err);
        }
        self.checkpoint.builder.finish()
    }
}

#[derive(Default)]
struct HistoryRowWriter {
    sample_at: Option<i64>,
    sample_id: Option<i64>,
    revision_id: Option<i64>,
    source_row: Option<i64>,
    available_at: Option<i64>,
    revised_at: Option<Option<i64>>,
    quality: Option<bool>,
    value: Option<Option<f64>>,
    error: Option<&'static str>,
}

impl HistoryRowWriter {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn take(&mut self, source_id: &str) -> Result<Record, Error> {
        let cur = std::mem::take(self);
        if let Some(msg) = cur.error {
            return Err(Error::new("invalid_observation", "page", source_id, msg));
        }
        match (
            cur.sample_at,
            cur.sample_id,
            cur.revision_id,
            cur.source_row,
            cur.available_at,
            cur.revised_at,
            cur.quality,
            cur.value,
        ) {
            (
                Some(sample_at),
                Some(sample_id),
                Some(revision_id),
                Some(source_row),
                Some(available_at),
                Some(revised_at),
                Some(quality),
                Some(value),
            ) => Ok((
                sample_at,
                sample_id,
                revision_id,
                source_row,
                available_at,
                revised_at,
                quality,
                value,
            )),
            _ => Err(Error::new(
                "invalid_observation",
                "page",
                source_id,
                "历史行缺少必需列",
            )),
        }
    }

    fn unexpected(&mut self, _col: usize) {
        if self.error.is_none() {
            self.error = Some("历史行列类型与预期模式不符");
        }
    }
}

impl RowWriter for HistoryRowWriter {
    fn write_null(&mut self, col: usize) {
        match col {
            5 => self.revised_at = Some(None),
            7 => self.value = Some(None),
            _ => self.unexpected(col),
        }
    }

    fn write_bool(&mut self, col: usize, val: bool) {
        if col == 6 {
            self.quality = Some(val);
        } else {
            self.unexpected(col);
        }
    }

    fn write_i64(&mut self, col: usize, val: i64) {
        match col {
            1 => self.sample_id = Some(val),
            2 => self.revision_id = Some(val),
            3 => self.source_row = Some(val),
            _ => self.unexpected(col),
        }
    }

    fn write_f64(&mut self, col: usize, val: f64) {
        if col == 7 {
            self.value = Some(Some(val));
        } else {
            self.unexpected(col);
        }
    }

    fn write_datetime2(&mut self, col: usize, val: SqlDateTime2) {
        match datetime2_to_utc_ms(&val) {
            Ok(ms) => match col {
                0 => self.sample_at = Some(ms),
                4 => self.available_at = Some(ms),
                5 => self.revised_at = Some(Some(ms)),
                _ => self.unexpected(col),
            },
            Err(_) => {
                if self.error.is_none() {
                    self.error = Some("DATETIME2 无法无损换算为 UTC 毫秒");
                }
            }
        }
    }

    fn write_u8(&mut self, col: usize, _: u8) {
        self.unexpected(col);
    }
    fn write_i16(&mut self, col: usize, _: i16) {
        self.unexpected(col);
    }
    fn write_i32(&mut self, col: usize, _: i32) {
        self.unexpected(col);
    }
    fn write_f32(&mut self, col: usize, _: f32) {
        self.unexpected(col);
    }
    fn write_string(&mut self, col: usize, _: Cow<'_, [u8]>, _: EncodingType) {
        self.unexpected(col);
    }
    fn write_bytes(&mut self, col: usize, _: Cow<'_, [u8]>) {
        self.unexpected(col);
    }
    fn write_decimal(&mut self, col: usize, _: DecimalParts) {
        self.unexpected(col);
    }
    fn write_numeric(&mut self, col: usize, _: DecimalParts) {
        self.unexpected(col);
    }
    fn write_date(&mut self, col: usize, _: SqlDate) {
        self.unexpected(col);
    }
    fn write_time(&mut self, col: usize, _: SqlTime) {
        self.unexpected(col);
    }
    fn write_datetime(&mut self, col: usize, _: SqlDateTime) {
        self.unexpected(col);
    }
    fn write_smalldatetime(&mut self, col: usize, _: SqlSmallDateTime) {
        self.unexpected(col);
    }
    fn write_datetimeoffset(&mut self, col: usize, _: SqlDateTimeOffset) {
        self.unexpected(col);
    }
    fn write_money(&mut self, col: usize, _: SqlMoney) {
        self.unexpected(col);
    }
    fn write_smallmoney(&mut self, col: usize, _: SqlSmallMoney) {
        self.unexpected(col);
    }
    fn write_uuid(&mut self, col: usize, _: uuid::Uuid) {
        self.unexpected(col);
    }
    fn write_xml(&mut self, col: usize, _: SqlXml) {
        self.unexpected(col);
    }
    fn write_json(&mut self, col: usize, _: SqlJson) {
        self.unexpected(col);
    }
    fn write_vector(&mut self, col: usize, _: SqlVector) {
        self.unexpected(col);
    }
    fn end_row(&mut self) {}
}

#[derive(Default)]
struct VersionRowWriter {
    token: Option<Vec<u8>>,
    bad: bool,
}

impl VersionRowWriter {
    fn take(&mut self, source_id: &str) -> Result<Vec<u8>, Error> {
        let cur = std::mem::take(self);
        if cur.bad {
            return Err(Error::new(
                "invalid_version",
                "version",
                source_id,
                "版本令牌类型无效",
            ));
        }
        cur.token
            .filter(|t| t.len() == 16)
            .ok_or_else(|| Error::new("invalid_version", "version", source_id, "版本令牌长度无效"))
    }
}

impl RowWriter for VersionRowWriter {
    fn write_bytes(&mut self, col: usize, bytes: Cow<'_, [u8]>) {
        if col == 0 {
            self.token = Some(bytes.into_owned());
        } else {
            self.bad = true;
        }
    }
    fn write_null(&mut self, _: usize) {
        self.bad = true;
    }
    fn write_bool(&mut self, _: usize, _: bool) {
        self.bad = true;
    }
    fn write_u8(&mut self, _: usize, _: u8) {
        self.bad = true;
    }
    fn write_i16(&mut self, _: usize, _: i16) {
        self.bad = true;
    }
    fn write_i32(&mut self, _: usize, _: i32) {
        self.bad = true;
    }
    fn write_i64(&mut self, _: usize, _: i64) {
        self.bad = true;
    }
    fn write_f32(&mut self, _: usize, _: f32) {
        self.bad = true;
    }
    fn write_f64(&mut self, _: usize, _: f64) {
        self.bad = true;
    }
    fn write_string(&mut self, _: usize, _: Cow<'_, [u8]>, _: EncodingType) {
        self.bad = true;
    }
    fn write_decimal(&mut self, _: usize, _: DecimalParts) {
        self.bad = true;
    }
    fn write_numeric(&mut self, _: usize, _: DecimalParts) {
        self.bad = true;
    }
    fn write_date(&mut self, _: usize, _: SqlDate) {
        self.bad = true;
    }
    fn write_time(&mut self, _: usize, _: SqlTime) {
        self.bad = true;
    }
    fn write_datetime(&mut self, _: usize, _: SqlDateTime) {
        self.bad = true;
    }
    fn write_smalldatetime(&mut self, _: usize, _: SqlSmallDateTime) {
        self.bad = true;
    }
    fn write_datetime2(&mut self, _: usize, _: SqlDateTime2) {
        self.bad = true;
    }
    fn write_datetimeoffset(&mut self, _: usize, _: SqlDateTimeOffset) {
        self.bad = true;
    }
    fn write_money(&mut self, _: usize, _: SqlMoney) {
        self.bad = true;
    }
    fn write_smallmoney(&mut self, _: usize, _: SqlSmallMoney) {
        self.bad = true;
    }
    fn write_uuid(&mut self, _: usize, _: uuid::Uuid) {
        self.bad = true;
    }
    fn write_xml(&mut self, _: usize, _: SqlXml) {
        self.bad = true;
    }
    fn write_json(&mut self, _: usize, _: SqlJson) {
        self.bad = true;
    }
    fn write_vector(&mut self, _: usize, _: SqlVector) {
        self.bad = true;
    }
    fn end_row(&mut self) {}
}

#[derive(Default)]
struct BoolRowWriter {
    value: Option<bool>,
    bad: bool,
}

impl BoolRowWriter {
    fn take(&mut self) -> Result<bool, Error> {
        let cur = std::mem::take(self);
        if cur.bad {
            return Err(Error::new(
                "invalid_observation",
                "receipt",
                "mssql",
                "回执校验列类型无效",
            ));
        }
        cur.value.ok_or_else(|| {
            Error::new(
                "invalid_observation",
                "receipt",
                "mssql",
                "回执校验缺少结果列",
            )
        })
    }
}

impl RowWriter for BoolRowWriter {
    fn write_bool(&mut self, col: usize, val: bool) {
        if col == 0 {
            self.value = Some(val);
        } else {
            self.bad = true;
        }
    }
    fn write_null(&mut self, _: usize) {
        self.bad = true;
    }
    fn write_u8(&mut self, _: usize, _: u8) {
        self.bad = true;
    }
    fn write_i16(&mut self, _: usize, _: i16) {
        self.bad = true;
    }
    fn write_i32(&mut self, _: usize, _: i32) {
        self.bad = true;
    }
    fn write_i64(&mut self, _: usize, _: i64) {
        self.bad = true;
    }
    fn write_f32(&mut self, _: usize, _: f32) {
        self.bad = true;
    }
    fn write_f64(&mut self, _: usize, _: f64) {
        self.bad = true;
    }
    fn write_string(&mut self, _: usize, _: Cow<'_, [u8]>, _: EncodingType) {
        self.bad = true;
    }
    fn write_bytes(&mut self, _: usize, _: Cow<'_, [u8]>) {
        self.bad = true;
    }
    fn write_decimal(&mut self, _: usize, _: DecimalParts) {
        self.bad = true;
    }
    fn write_numeric(&mut self, _: usize, _: DecimalParts) {
        self.bad = true;
    }
    fn write_date(&mut self, _: usize, _: SqlDate) {
        self.bad = true;
    }
    fn write_time(&mut self, _: usize, _: SqlTime) {
        self.bad = true;
    }
    fn write_datetime(&mut self, _: usize, _: SqlDateTime) {
        self.bad = true;
    }
    fn write_smalldatetime(&mut self, _: usize, _: SqlSmallDateTime) {
        self.bad = true;
    }
    fn write_datetime2(&mut self, _: usize, _: SqlDateTime2) {
        self.bad = true;
    }
    fn write_datetimeoffset(&mut self, _: usize, _: SqlDateTimeOffset) {
        self.bad = true;
    }
    fn write_money(&mut self, _: usize, _: SqlMoney) {
        self.bad = true;
    }
    fn write_smallmoney(&mut self, _: usize, _: SqlSmallMoney) {
        self.bad = true;
    }
    fn write_uuid(&mut self, _: usize, _: uuid::Uuid) {
        self.bad = true;
    }
    fn write_xml(&mut self, _: usize, _: SqlXml) {
        self.bad = true;
    }
    fn write_json(&mut self, _: usize, _: SqlJson) {
        self.bad = true;
    }
    fn write_vector(&mut self, _: usize, _: SqlVector) {
        self.bad = true;
    }
    fn end_row(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use mssql_rs::{AuthMethod, Config, EncryptionLevel};
    use mssql_tds::error::SqlErrorInfo;
    use std::path::PathBuf;

    fn sample_config() -> Config {
        let mut cfg = Config::new();
        cfg.host("127.0.0.1")
            .port(1433)
            .database("its_test")
            .authentication(AuthMethod::sql_server("its_reader", "secret-pw"))
            .encryption(EncryptionLevel::Required);
        cfg
    }

    #[test]
    fn datetime2_ms_roundtrip_and_boundaries() {
        let cases = [
            -62_135_596_800_000i64, // 0001-01-01T00:00:00.000Z
            -86_400_001,            // 1969-12-30T23:59:59.999Z
            -1,                     // 1969-12-31T23:59:59.999Z
            0,                      // 1970-01-01T00:00:00.000Z
            1_709_251_199_999,      // 2024-02-29T23:59:59.999Z
            1_735_689_600_000,      // 2025-01-01T00:00:00.000Z
            253_402_300_799_999,    // 9999-12-31T23:59:59.999Z
        ];
        for ms in cases {
            let dt = utc_ms_to_datetime2(ms).unwrap();
            assert_eq!(dt.time.scale, 3);
            assert_eq!(datetime2_to_utc_ms(&dt).unwrap(), ms);
        }
        assert_eq!(
            utc_ms_to_datetime2(-62_135_596_800_001).unwrap_err().code,
            "invalid_timestamp"
        );
        assert_eq!(
            utc_ms_to_datetime2(253_402_300_800_000).unwrap_err().code,
            "invalid_timestamp"
        );
        let sub_ms = SqlDateTime2 {
            days: UNIX_EPOCH_DAYS as u32,
            time: SqlTime {
                time_nanoseconds: 10_001,
                scale: 7,
            },
        };
        assert_eq!(
            datetime2_to_utc_ms(&sub_ms).unwrap_err().code,
            "invalid_timestamp"
        );
    }

    #[test]
    fn history_row_writer_decodes_and_rejects_bad_types() {
        let mut writer = HistoryRowWriter::default();
        writer.write_datetime2(0, utc_ms_to_datetime2(1_735_689_600_123).unwrap());
        writer.write_i64(1, 2);
        writer.write_i64(2, 1);
        writer.write_i64(3, 5);
        writer.write_datetime2(4, utc_ms_to_datetime2(1_735_689_660_456).unwrap());
        writer.write_null(5);
        writer.write_bool(6, true);
        writer.write_f64(7, 11.5);
        writer.end_row();
        assert_eq!(
            writer.take("test").unwrap(),
            (
                1_735_689_600_123,
                2,
                1,
                5,
                1_735_689_660_456,
                None,
                true,
                Some(11.5)
            )
        );
        writer.write_i32(1, 2);
        assert_eq!(writer.take("test").unwrap_err().code, "invalid_observation");
    }

    #[test]
    fn source_validation_and_credential_free_manifest_and_errors() {
        let bad = MssqlSource::new(
            "mssql://private-host",
            sample_config(),
            1,
            Access::READ_ONLY,
            2,
        )
        .err()
        .unwrap();
        assert!(!format!("{bad:?}").contains("private-host"));
        assert_eq!(
            MssqlSource::new(
                "ok",
                sample_config(),
                1,
                Access {
                    read: true,
                    subscribe: true,
                    write: false
                },
                2
            )
            .err()
            .unwrap()
            .code,
            "invalid_source"
        );
        let mut plain = sample_config();
        plain.encryption(EncryptionLevel::Off);
        assert_eq!(
            MssqlSource::new("ok", plain, 1, Access::READ_ONLY, 2)
                .err()
                .unwrap()
                .code,
            "invalid_source"
        );
        let mut insecure = sample_config();
        insecure.trust_cert();
        assert_eq!(
            MssqlSource::new("ok", insecure, 1, Access::READ_ONLY, 2)
                .err()
                .unwrap()
                .code,
            "invalid_source"
        );
        let src = MssqlSource::new("mssql-lab", sample_config(), 1, Access::READ_ONLY, 2).unwrap();
        let perm = TdsError::from_sql_error(SqlErrorInfo {
            number: 229,
            message: "secret-pw private-server".into(),
            server_name: Some("private-server".into()),
            ..Default::default()
        });
        let lock = TdsError::from_sql_error(SqlErrorInfo {
            number: 1222,
            ..Default::default()
        });
        let snap = TdsError::from_sql_error(SqlErrorInfo {
            number: 3960,
            ..Default::default()
        });
        let tls = TdsError::CertificateNotFound {
            path: PathBuf::from("C:/private/server.pem"),
        };
        assert_eq!(src.map_tds_error("write", &perm).code, "permission_denied");
        assert_eq!(src.map_tds_error("write", &lock).code, "lock_timeout");
        assert_eq!(src.map_tds_error("page", &snap).code, "version_changed");
        let tls_err = src.map_tds_error("begin", &tls);
        assert_eq!(tls_err.code, "tls_failed");
        let json =
            serde_json::to_string(&(src.manifest(), src.map_tds_error("write", &perm), tls_err))
                .unwrap();
        assert!(json.contains("mssql-lab"));
        assert!(!json.contains("secret-pw"));
        assert!(!json.contains("its_reader"));
        assert!(!json.contains("private-server"));
        assert!(!json.contains("server.pem"));
        assert_eq!(
            sanitize_server_version(Some(Version::new(16, 0, 4165, 4))),
            Some("16.0.4165.4".into())
        );
    }

    #[test]
    fn schema_batches_split_cleanly_without_go() {
        let batches = schema_batches();
        assert_eq!(batches.len(), 2);
        assert!(batches[0].contains("CREATE TABLE its_history"));
        assert!(batches[0].contains("DATETIME2(3)"));
        assert!(batches[1].contains("CREATE TRIGGER its_change"));
        assert!(
            !batches
                .iter()
                .any(|b| b.lines().any(|l| l.trim().eq_ignore_ascii_case("GO")))
        );
    }

    #[test]
    fn datetime2_rpc_param_declares_scale_3_and_unicode_nvarchar() {
        let dt = utc_ms_to_datetime2(1_735_689_600_123).unwrap();
        let sql_dt = SqlType::DateTime2(Some(dt));
        let sql_str = nvarchar_param("窑炉-kiln'🔥");
        assert!(matches!(sql_dt, SqlType::DateTime2(Some(ref v)) if v.time.scale == 3));
        assert!(matches!(sql_str, SqlType::NVarchar(Some(_), 4000)));
        let _ = param("@P1", sql_dt);
        let _ = param("@P2", sql_str);
    }
}
