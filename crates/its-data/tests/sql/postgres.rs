use super::*;
use its_data::sql::POSTGRES_SCHEMA;
use sqlx::PgPool;
use sqlx::postgres::{PgConnectOptions, PgPoolOptions};

async fn pool(var: &str, schema: &str) -> PgPool {
    let url =
        std::env::var(var).unwrap_or_else(|_| panic!("缺少 {var}，请运行 bash ci/postgres.sh"));
    let options = url
        .parse::<PgConnectOptions>()
        .unwrap_or_else(|_| panic!("{var} 格式无效"))
        .options([("search_path", schema)]);
    PgPoolOptions::new()
        .max_connections(1)
        .connect_with(options)
        .await
        .unwrap_or_else(|_| panic!("{var} 连接失败"))
}

// 独立模式允许并行跑各项检查。名称仅取自测试字面量，不接受外部 SQL 片段。
macro_rules! fixture {
    ($schema:literal) => {{
        let admin = pool("ITS_PG_ADMIN_URL", $schema).await;
        sqlx::query(concat!("CREATE SCHEMA ", $schema))
            .execute(&admin)
            .await
            .unwrap();
        sqlx::raw_sql(POSTGRES_SCHEMA)
            .execute(&admin)
            .await
            .unwrap();
        sqlx::raw_sql(concat!(
            "GRANT USAGE ON SCHEMA ",
            $schema,
            " TO its_reader,its_writer;",
            "GRANT SELECT ON its_history,its_version TO its_reader;",
            "GRANT SELECT,INSERT ON its_results TO its_writer;"
        ))
        .execute(&admin)
        .await
        .unwrap();
        admin
    }};
}

#[tokio::test]
#[ignore = "运行 bash ci/postgres.sh 创建临时数据库和角色"]
async fn bound_history_matches_frozen_revisions() {
    let admin = fixture!("bound_history");
    let file = frozen(&scan(&[Signal::new("value", "kg")]));
    load_file!(&admin, file);
    let reader = pool("ITS_PG_READER_URL", "bound_history").await;
    let source = SqlSource::postgres("test", reader, Access::READ_ONLY, 2).unwrap();
    check_bound_history(&source).await;
}

#[tokio::test]
#[ignore = "运行 bash ci/postgres.sh 创建临时数据库和角色"]
async fn concurrent_insert_and_explicit_resume() {
    let admin = fixture!("boundaries");
    let reader = pool("ITS_PG_READER_URL", "boundaries").await;
    let source = SqlSource::postgres("test", reader, Access::READ_ONLY, 2).unwrap();
    check_boundaries!(source, &admin);

    let signals = [Signal::new("value", "kg")];
    let mut req = scan(&signals);
    req.visible_at = START + 150_000;
    let ctx = RunContext::new(1 << 20, None);
    let reading = source.open(&req, &ctx).await.unwrap();

    // 已冻结版本、尚未读取第一页时，另一连接也不能截断历史表。
    let mut ddl = admin.begin().await.unwrap();
    sqlx::query("SET LOCAL lock_timeout = '100ms'")
        .execute(&mut *ddl)
        .await
        .unwrap();
    let blocked = sqlx::query("TRUNCATE its_history")
        .execute(&mut *ddl)
        .await
        .unwrap_err();
    assert_eq!(
        blocked.as_database_error().unwrap().code().as_deref(),
        Some("55P03")
    );
    ddl.rollback().await.unwrap();
    let old = reading.finish().await.unwrap();
    matches_file(&old, &frozen(&req));

    // 原事务完成后截断应成功；持有排他锁时，新读取必须有界失败且释放连接。
    let mut ddl = admin.begin().await.unwrap();
    sqlx::query("TRUNCATE its_history")
        .execute(&mut *ddl)
        .await
        .unwrap();
    let err = tokio::time::timeout(std::time::Duration::from_secs(2), source.open(&req, &ctx))
        .await
        .expect("历史表锁等待超时")
        .err()
        .unwrap();
    assert_eq!(err.code, "lock_timeout");
    ddl.commit().await.unwrap();
    let fresh = source.scan_async(&req, &ctx).await.unwrap();
    assert!(fresh.rows().is_empty());
    assert_ne!(fresh.version(), old.version());
}

#[tokio::test]
#[ignore = "运行 bash ci/postgres.sh 创建临时数据库和角色"]
async fn readonly_and_idempotent_results() {
    let _admin = fixture!("results");
    let reader = pool("ITS_PG_READER_URL", "results").await;
    let writer = pool("ITS_PG_WRITER_URL", "results").await;
    check_writes(
        &SqlSource::postgres("test", reader.clone(), Access::READ_ONLY, 2).unwrap(),
        &SqlSource::postgres("denied", reader, WRITE, 2).unwrap(),
        &SqlSource::postgres("writer", writer, WRITE, 2).unwrap(),
    )
    .await;
}

#[tokio::test]
#[ignore = "运行 bash ci/postgres.sh 创建临时数据库和角色"]
async fn credential_free_diagnostics_and_export() {
    let _admin = fixture!("privacy");
    let url = std::env::var("ITS_PG_READER_URL").unwrap();
    let options = url
        .parse::<PgConnectOptions>()
        .unwrap_or_else(|_| panic!("连接配置无效"));
    let denied = PgPoolOptions::new()
        .max_connections(1)
        .connect_lazy_with(options.password("invalid-auth"));
    let source = SqlSource::postgres("private", denied, Access::READ_ONLY, 2).unwrap();
    let ctx = RunContext::new(1 << 20, None);
    let signals = [Signal::new("value", "kg")];
    let err = source.scan_async(&scan(&signals), &ctx).await.unwrap_err();
    assert_eq!(err.field, "begin");
    let public = serde_json::to_string(&(source.manifest(), err)).unwrap();
    assert!(!public.contains("invalid-auth"));
    assert!(!public.contains("its_reader"));
    assert!(!public.contains("postgres://"));
}

#[tokio::test]
#[ignore = "运行 bash ci/postgres.sh 创建临时数据库和角色"]
async fn lock_timeout_cancellation_and_single_connection_reuse() {
    let admin = fixture!("locks");
    let writer = pool("ITS_PG_WRITER_URL", "locks").await;
    let source = SqlSource::postgres("writer", writer.clone(), WRITE, 2).unwrap();
    let pid = sqlx::query_scalar::<_, i32>("SELECT pg_backend_pid()");
    let before = pid.fetch_one(&writer).await.unwrap();
    // 普通 PostgreSQL 连接默认不限时。不能靠测试角色的超时设置释放适配器。
    sqlx::raw_sql("SET statement_timeout = 0; SET lock_timeout = 0")
        .execute(&writer)
        .await
        .unwrap();
    let mut lock = admin.begin().await.unwrap();
    sqlx::query("LOCK TABLE its_results IN ACCESS EXCLUSIVE MODE")
        .execute(&mut *lock)
        .await
        .unwrap();
    // 回执查询已经发出，数据库的锁超时不能覆盖先到达的任务取消。
    let run = RunContext::new(4096, None);
    let submission = result();
    let mut receipt = std::pin::pin!(source.receipt(&submission, &run));
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(30), &mut receipt)
            .await
            .is_err()
    );
    run.cancel();
    let stopped = tokio::time::timeout(std::time::Duration::from_secs(2), receipt)
        .await
        .expect("无服务端默认时限时，已取消的查询仍在等待锁");
    assert_eq!(stopped.unwrap_err().code, "cancelled");
    assert_eq!(run.used_bytes(), 0);
    check_locked(&source, lock.rollback()).await;
    check_reusable(&source).await;
    let after: i32 = sqlx::query_scalar("SELECT pg_backend_pid()")
        .fetch_one(&writer)
        .await
        .unwrap();
    assert_eq!(before, after);
    let limits: (String, String) = sqlx::query_as(
        "SELECT current_setting('statement_timeout'), current_setting('lock_timeout')",
    )
    .fetch_one(&writer)
    .await
    .unwrap();
    assert_eq!(limits, ("0".into(), "0".into()));
    sqlx::raw_sql("SET lock_timeout = '50ms'; SET statement_timeout = '1s'")
        .execute(&writer)
        .await
        .unwrap();
    sqlx::query(
        "ALTER TABLE its_results ADD CHECK (
        current_setting('lock_timeout') = '50ms' AND current_setting('statement_timeout') = '1s'
    ) NOT VALID",
    )
    .execute(&admin)
    .await
    .unwrap();
    let another = Submission {
        key: "stricter",
        ..result()
    };
    assert!(
        source
            .write(&another, &RunContext::new(4096, None))
            .await
            .unwrap()
            .inserted
    );
}
