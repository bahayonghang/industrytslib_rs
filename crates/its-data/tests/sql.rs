#![cfg(all(feature = "files", any(feature = "sqlite", feature = "postgres")))]

use its_core::RunContext;
use its_data::files::{FileSource, Format};
use its_data::sql::{SqlSource, Submission};
use its_data::{Access, HistorySource, Scan, Signal, Snapshot};

const START: i64 = 1_735_689_600_000;

fn scan(signals: &[Signal]) -> Scan<'_> {
    Scan {
        entity: "kiln",
        segment: "run",
        projection: signals,
        utc_offset_minutes: 0,
        samples: START..START + 300_000,
        visible_at: START + 300_000,
        version: None,
        page_bytes: 4096,
    }
}

fn frozen(req: &Scan<'_>) -> Snapshot {
    FileSource::new("frozen", "tests/fixtures/revisions.csv", Format::Csv)
        .unwrap()
        .scan(req, &RunContext::new(1 << 20, None))
        .unwrap()
}

fn matches_file(actual: &Snapshot, file: &Snapshot) {
    assert_eq!(actual.signals(), file.signals());
    assert_eq!(actual.rows().len(), file.rows().len());
    for (a, b) in actual.rows().iter().zip(file.rows()) {
        assert_eq!(a.sample_id, b.sample_id);
        assert_eq!(a.revision_id, b.revision_id);
        assert_eq!(a.source_row, b.source_row);
        assert_eq!(a.sample_at, b.sample_at);
        assert_eq!(a.available_at, b.available_at);
        assert_eq!(a.revised_at, b.revised_at);
        assert_eq!(a.quality, b.quality);
        assert_eq!(a.values, b.values);
    }
}

macro_rules! load_file {
    ($pool:expr, $file:expr) => {
        for row in $file.rows() {
            sqlx::query(
                "INSERT INTO its_history (entity,segment,signal,unit,sample_at,sample_id,
                 revision_id,source_row,available_at,revised_at,quality,value)
                 VALUES ('kiln','run','value','kg',$1,$2,$3,$4,$5,$6,$7,$8)",
            )
            .bind(row.sample_at)
            .bind(row.sample_id as i64)
            .bind(row.revision_id as i64)
            .bind(row.source_row as i64)
            .bind(row.available_at)
            .bind(row.revised_at)
            .bind(row.quality)
            .bind(row.values[0])
            .execute($pool)
            .await
            .unwrap();
        }
    };
}

async fn check_bound_history(source: &SqlSource) {
    let signals = [Signal::new("value", "kg")];
    let mut req = scan(&signals);
    let ctx = RunContext::new(1 << 20, None);
    matches_file(&source.scan_async(&req, &ctx).await.unwrap(), &frozen(&req));
    req.visible_at = START + 180_000;
    req.samples = START + 60_000..START + 180_000;
    matches_file(&source.scan_async(&req, &ctx).await.unwrap(), &frozen(&req));
    let long = "x".repeat(3000);
    let limited = RunContext::new(4096, None);
    req.entity = &long;
    assert_eq!(
        source.scan_async(&req, &limited).await.unwrap_err().code,
        "resource_exhausted"
    );
    assert_eq!(limited.used_bytes(), 0);
    req.entity = "kiln' OR TRUE --";
    assert!(
        source
            .scan_async(&req, &ctx)
            .await
            .unwrap()
            .rows()
            .is_empty()
    );
}

const LATE_INSERT: &str = "INSERT INTO its_history
    (entity,segment,signal,unit,sample_at,sample_id,revision_id,source_row,available_at,quality,value)
    VALUES ('kiln','run','value','kg',1735689760000,7,0,9,1735689760000,TRUE,42)";

macro_rules! check_boundaries {
    ($source:expr, $pool:expr) => {{
        let signals = [Signal::new("value", "kg")];
        let req = scan(&signals);
        let file = frozen(&req);
        load_file!($pool, file);
        let ctx = RunContext::new(1 << 20, None);
        let mut reading = $source.open(&req, &ctx).await.unwrap();
        assert_eq!(reading.next_page().await.unwrap(), Some((START + 60_000, 2, 0, 2)));
        let saved = reading.pause().await.unwrap();
        let mut reading = saved.resume().await.unwrap();
        assert_eq!(reading.next_page().await.unwrap(), Some((START + 90_000, 3, 0, 3)));
        matches_file(&reading.finish().await.unwrap(), &file);

        let mut reading = $source.open(&req, &ctx).await.unwrap();
        reading.next_page().await.unwrap();
        let saved = reading.pause().await.unwrap();
        // 暂停后释放了唯一的读连接。新事务读第一页后，另一连接提交一条中间行。
        let mut reading = $source.open(&req, &ctx).await.unwrap();
        assert_eq!(reading.next_page().await.unwrap(), Some((START + 60_000, 2, 0, 2)));
        sqlx::query(LATE_INSERT).execute($pool).await.unwrap();
        let old = reading.finish().await.unwrap();
        matches_file(&old, &file);
        assert_eq!(saved.resume().await.err().unwrap().code, "version_changed");
        let fresh = $source.scan_async(&req, &ctx).await.unwrap();
        assert_ne!(fresh.version(), old.version());
        assert_eq!(
            fresh.rows().iter().map(|r| r.source_row).collect::<Vec<_>>(),
            [1, 2, 5, 3, 4, 8, 9, 6, 7]
        );
    }};
}

const WRITE: Access = Access {
    read: false,
    write: true,
    subscribe: false,
};

fn result() -> Submission<'static> {
    Submission {
        key: "run'42",
        run_id: "shadow",
        snapshot: [9; 32],
        payload: b"11.5",
    }
}

async fn check_writes(reader: &SqlSource, denied: &SqlSource, writer: &SqlSource) {
    let ctx = RunContext::new(1 << 20, None);
    let mut batch = result();
    assert_eq!(
        reader.write(&batch, &ctx).await.unwrap_err().code,
        "unsupported_capability"
    );
    assert_eq!(
        denied.write(&batch, &ctx).await.unwrap_err().code,
        "permission_denied"
    );
    let long = "x".repeat(1 << 20);
    for (key, run_id) in [(batch.key, long.as_str()), (long.as_str(), batch.run_id)] {
        let oversized = Submission {
            key,
            run_id,
            ..batch
        };
        let limited = RunContext::new(4096, None);
        assert_eq!(
            writer.write(&oversized, &limited).await.unwrap_err().code,
            "resource_exhausted"
        );
        assert_eq!(
            writer.receipt(&oversized, &limited).await.unwrap_err().code,
            "resource_exhausted"
        );
        assert_eq!(limited.used_bytes(), 0);
    }
    assert_eq!(writer.receipt(&batch, &ctx).await.unwrap(), None);
    let first = writer.write(&batch, &ctx).await.unwrap();
    assert!(first.inserted);
    assert_eq!(ctx.used_bytes(), 0);
    let tiny = RunContext::new(batch.payload.len(), None);
    assert_eq!(
        writer.receipt(&batch, &tiny).await.unwrap_err().code,
        "resource_exhausted"
    );
    let again = writer.write(&batch, &ctx).await.unwrap();
    assert!(!again.inserted);
    assert_eq!(again.digest, first.digest);
    batch.payload = b"12";
    assert_eq!(
        writer.write(&batch, &ctx).await.unwrap_err().code,
        "idempotency_conflict"
    );
    batch.payload = b"11.5";
    batch.snapshot = [10; 32];
    assert_eq!(
        writer.write(&batch, &ctx).await.unwrap_err().code,
        "idempotency_conflict"
    );
    assert_eq!(
        writer.receipt(&result(), &ctx).await.unwrap(),
        Some(first.digest)
    );
}

async fn check_locked(source: &SqlSource, release: impl Future<Output = Result<(), sqlx::Error>>) {
    use std::time::Duration;
    use tokio::time::timeout;

    let ctx = RunContext::new(1 << 20, None);
    let batch = result();
    let err = timeout(Duration::from_secs(3), source.write(&batch, &ctx))
        .await
        .expect("未执行数据库锁等待上限")
        .unwrap_err();
    assert_eq!(err.code, "lock_timeout");

    let mut blocked = std::pin::pin!(source.write(&batch, &ctx));
    assert!(
        timeout(Duration::from_millis(30), &mut blocked)
            .await
            .is_err()
    );
    assert!(ctx.used_bytes() >= batch.key.len() + batch.run_id.len() + batch.payload.len() + 64);
    ctx.cancel();
    // 本次主动解锁，验证即使数据库随后执行成功，取消的事务也不会提交。
    release.await.unwrap();
    let err = timeout(Duration::from_secs(2), blocked)
        .await
        .unwrap()
        .unwrap_err();
    assert_eq!(err.code, "cancelled");
    assert_eq!(ctx.used_bytes(), 0);
}

async fn check_reusable(source: &SqlSource) {
    let ctx = RunContext::new(1 << 20, None);
    assert_eq!(source.receipt(&result(), &ctx).await.unwrap(), None);
    assert!(source.write(&result(), &ctx).await.unwrap().inserted);
}

#[cfg(feature = "sqlite")]
mod sqlite {
    use super::*;
    use its_data::sql::SQLITE_SCHEMA;
    use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions};

    struct Database(std::path::PathBuf);

    impl Database {
        fn new(name: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("its-{}-{name}.sqlite", std::process::id()));
            std::fs::File::create_new(&path).unwrap();
            Self(path)
        }

        async fn pool(&self, read_only: bool) -> sqlx::SqlitePool {
            let options = SqliteConnectOptions::new()
                .filename(&self.0)
                .journal_mode(SqliteJournalMode::Wal)
                .read_only(read_only)
                .busy_timeout(std::time::Duration::from_millis(300));
            SqlitePoolOptions::new()
                .max_connections(1)
                .connect_with(options)
                .await
                .unwrap()
        }
    }

    impl Drop for Database {
        fn drop(&mut self) {
            if let Err(error) = std::fs::remove_file(&self.0) {
                // Windows 在连接池尚未关闭时拒绝删除，不能让二次 panic 覆盖原始诊断。
                assert!(std::thread::panicking(), "删除测试数据库失败：{error}");
                eprintln!("测试数据库尚未释放：{error}");
            }
        }
    }

    #[tokio::test]
    async fn concurrent_insert_and_explicit_resume() {
        let db = Database::new("boundaries");
        let writer = db.pool(false).await;
        sqlx::raw_sql(SQLITE_SCHEMA).execute(&writer).await.unwrap();
        let reader = db.pool(true).await;
        let source = SqlSource::sqlite("test", reader.clone(), Access::READ_ONLY, 2).unwrap();
        check_boundaries!(source, &writer);
        sqlx::query("UPDATE its_version SET token = zeroblob(1048576)")
            .execute(&writer)
            .await
            .unwrap();
        let signals = [Signal::new("value", "kg")];
        let limited = RunContext::new(4096, None);
        let err = source.open(&scan(&signals), &limited).await.err().unwrap();
        assert_eq!(err.code, "invalid_version");
        assert_eq!(limited.used_bytes(), 0);
        reader.close().await;
        writer.close().await;
    }

    #[tokio::test]
    async fn readonly_and_idempotent_results() {
        let db = Database::new("write");
        let writer = db.pool(false).await;
        sqlx::raw_sql(SQLITE_SCHEMA).execute(&writer).await.unwrap();
        let reader = db.pool(true).await;
        let sink = SqlSource::sqlite("writer", writer.clone(), WRITE, 2).unwrap();
        let held = writer.acquire().await.unwrap();
        let limited = RunContext::new(
            1,
            Some(std::time::Instant::now() + std::time::Duration::from_secs(1)),
        );
        for err in [
            sink.write(&result(), &limited).await.unwrap_err(),
            sink.receipt(&result(), &limited).await.unwrap_err(),
        ] {
            assert_eq!(err.code, "resource_exhausted");
        }
        drop(held);
        check_writes(
            &SqlSource::sqlite("test", reader.clone(), Access::READ_ONLY, 2).unwrap(),
            &SqlSource::sqlite("denied", reader.clone(), WRITE, 2).unwrap(),
            &sink,
        )
        .await;
        reader.close().await;
        writer.close().await;
    }

    #[tokio::test]
    async fn lock_timeout_cancellation_and_single_connection_reuse() {
        let db = Database::new("locks");
        let blocker = db.pool(false).await;
        sqlx::raw_sql(SQLITE_SCHEMA)
            .execute(&blocker)
            .await
            .unwrap();
        let writer = db.pool(false).await;
        sqlx::query("CREATE TEMP TABLE marker AS SELECT 42 AS id")
            .execute(&writer)
            .await
            .unwrap();
        let source = SqlSource::sqlite("writer", writer.clone(), WRITE, 2).unwrap();
        let lock = blocker.begin_with("BEGIN IMMEDIATE").await.unwrap();
        check_locked(&source, lock.rollback()).await;
        check_reusable(&source).await;
        let marker: i64 = sqlx::query_scalar("SELECT id FROM marker")
            .fetch_one(&writer)
            .await
            .unwrap();
        assert_eq!(marker, 42);
        blocker.close().await;
        writer.close().await;
    }

    #[tokio::test]
    async fn cancelled_page_and_pool_deadline_release_capacity() {
        use std::time::{Duration, Instant};
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .unwrap();
        sqlx::raw_sql(SQLITE_SCHEMA).execute(&pool).await.unwrap();
        let signals = [Signal::new("value", "kg")];
        let req = scan(&signals);
        let file = frozen(&req);
        load_file!(&pool, file);
        let source = SqlSource::sqlite("test", pool.clone(), Access::READ_ONLY, 2).unwrap();
        let ctx = RunContext::new(1 << 20, None);
        let mut reading = source.open(&req, &ctx).await.unwrap();
        reading.next_page().await.unwrap();
        let large = [Signal::new("value", &"x".repeat(8192))];
        let limited = RunContext::new(4096, Some(Instant::now() + Duration::from_millis(100)));
        let err = source.open(&scan(&large), &limited).await.err().unwrap();
        assert_eq!(err.code, "resource_exhausted");
        let waiting = RunContext::new(1 << 20, Some(Instant::now() + Duration::from_millis(30)));
        let err = tokio::time::timeout(Duration::from_secs(2), source.scan_async(&req, &waiting))
            .await
            .unwrap()
            .unwrap_err();
        assert_eq!(err.code, "deadline_exceeded");
        ctx.cancel();
        assert_eq!(reading.next_page().await.unwrap_err().code, "cancelled");
        drop(reading);
        assert_eq!(ctx.used_bytes(), 0);
        let fresh = RunContext::new(1 << 20, None);
        matches_file(&source.scan_async(&req, &fresh).await.unwrap(), &file);
        pool.close().await;
    }

    #[tokio::test]
    async fn credential_free_diagnostics_and_export() {
        let db = Database::new("private-path");
        let pool = db.pool(false).await;
        sqlx::raw_sql(SQLITE_SCHEMA).execute(&pool).await.unwrap();
        sqlx::raw_sql(
            "CREATE TRIGGER deny BEFORE INSERT ON its_results BEGIN
             SELECT RAISE(ABORT, 'private-diagnostic'); END;",
        )
        .execute(&pool)
        .await
        .unwrap();
        let bad = SqlSource::sqlite("sqlite://private-path", pool.clone(), WRITE, 2)
            .err()
            .unwrap();
        assert!(!format!("{bad:?}").contains("private-path"));
        let source = SqlSource::sqlite("writer", pool.clone(), WRITE, 2).unwrap();
        let ctx = RunContext::new(1 << 20, None);
        let err = source.write(&result(), &ctx).await.unwrap_err();
        let public = serde_json::to_string(&(source.manifest(), err)).unwrap();
        assert!(public.contains("writer"));
        assert!(!public.contains("private-"));
        assert!(!public.contains("run'42"));
        pool.close().await;
    }

    fn check_sync_capacity(
        rt: &tokio::runtime::Runtime,
        pool: &sqlx::SqlitePool,
        req: &Scan<'_>,
        file: &Snapshot,
    ) {
        use std::sync::{Mutex, mpsc};
        use std::time::{Duration, Instant};

        // 只拦住首次真实重连；绕过并发上限的后续连接会直接读完整个文件。
        let (connected, ready) = mpsc::channel();
        let (release, wait) = tokio::sync::oneshot::channel();
        let first = Mutex::new(Some(wait));
        let guard = rt.enter();
        let limited = pool
            .options()
            .clone()
            .after_connect(move |_, _| {
                let wait = first.lock().unwrap().take();
                let connected = connected.clone();
                Box::pin(async move {
                    if let Some(wait) = wait {
                        connected.send(()).unwrap();
                        tokio::time::timeout(Duration::from_secs(3), wait)
                            .await
                            .unwrap()
                            .unwrap();
                    }
                    Ok(())
                })
            })
            .connect_lazy_with((*pool.connect_options()).clone());
        drop(guard);
        let source = SqlSource::sqlite("limited", limited, Access::READ_ONLY, 2).unwrap();
        let ctx = RunContext::new(1 << 20, Some(Instant::now() + Duration::from_secs(5)));
        let cancelled = RunContext::new(1 << 20, None);
        std::thread::scope(|scope| {
            let running = scope.spawn(|| source.scan(req, &ctx));
            ready.recv_timeout(Duration::from_secs(3)).unwrap();
            let waiting = scope.spawn(|| source.scan(req, &cancelled));
            let due = RunContext::new(1 << 20, Some(Instant::now() + Duration::from_millis(60)));
            let expired = source.scan(req, &due);
            cancelled.cancel();
            let stopped = waiting.join().unwrap();
            release.send(()).unwrap();
            matches_file(&running.join().unwrap().unwrap(), file);
            assert_eq!(expired.unwrap_err().code, "deadline_exceeded");
            assert_eq!(stopped.unwrap_err().code, "cancelled");
            assert_eq!(due.peak_bytes(), 0);
            assert_eq!(cancelled.peak_bytes(), 0);
        });
        let small = RunContext::new(1, None);
        assert_eq!(
            source.scan(req, &small).unwrap_err().code,
            "resource_exhausted"
        );
        matches_file(&source.scan(req, &ctx).unwrap(), file);
    }

    #[test]
    fn sync_history_preserves_file_results_and_rejects_nested_runtime() {
        let db = Database::new("sync");
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let signals = [Signal::new("value", "kg")];
        let req = scan(&signals);
        let file = frozen(&req);
        let pool = rt.block_on(async {
            let pool = db.pool(false).await;
            sqlx::raw_sql(SQLITE_SCHEMA).execute(&pool).await.unwrap();
            load_file!(&pool, file);
            pool
        });
        let source = SqlSource::sqlite("test", pool.clone(), Access::READ_ONLY, 2).unwrap();
        let ctx = RunContext::new(1 << 20, None);
        matches_file(&source.scan(&req, &ctx).unwrap(), &file);
        let long = "x".repeat(3000);
        let oversized = Scan {
            segment: &long,
            ..scan(&signals)
        };
        let limited = RunContext::new(4096, None);
        assert_eq!(
            source.scan(&oversized, &limited).unwrap_err().code,
            "resource_exhausted"
        );
        let err = rt.block_on(async { source.scan(&req, &ctx) }).unwrap_err();
        assert_eq!(err.code, "nested_runtime");
        assert!(err.reason.contains("scan_async"));
        check_sync_capacity(&rt, &pool, &req, &file);
        rt.block_on(pool.close());
    }

    #[tokio::test]
    async fn bound_history_matches_frozen_revisions() {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .unwrap();
        sqlx::raw_sql(SQLITE_SCHEMA).execute(&pool).await.unwrap();
        let signals = [Signal::new("value", "kg")];
        let file = frozen(&scan(&signals));
        load_file!(&pool, file);
        let (version, option): (String, String) = sqlx::query_as(
            "SELECT sqlite_version(), compile_options FROM pragma_compile_options
             WHERE compile_options LIKE 'COMPILER=%'",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        let compiler = option.strip_prefix("COMPILER=").unwrap();
        let source = SqlSource::sqlite("test", pool, Access::READ_ONLY, 2).unwrap();
        check_bound_history(&source).await;
        println!("\nITS_SQLITE_VERSION={version} ITS_SQLITE_CC={compiler}");
    }
}

#[cfg(feature = "postgres")]
#[path = "sql/postgres.rs"]
mod postgres;
