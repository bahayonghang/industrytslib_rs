#![cfg(feature = "mssql")]

use its_core::RunContext;
use its_data::mssql::{
    MSSQL_ENABLE_SNAPSHOT, MssqlSource, Submission, datetime2_to_utc_ms, sanitize_server_version,
    schema_batches, utc_ms_to_datetime2,
};
use its_data::{Access, HistorySource, Scan, Signal, Snapshot};
use mssql_rs::{AuthMethod, Client, Config, EncryptionLevel};
use mssql_tds::datatypes::sql_string::SqlString;
use mssql_tds::datatypes::sqltypes::SqlType;
use mssql_tds::message::parameters::rpc_parameters::{RpcParameter, StatusFlags};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const START: i64 = 1_735_689_600_000;
const WRITE: Access = Access {
    read: false,
    write: true,
    subscribe: false,
};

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

fn result() -> Submission<'static> {
    Submission {
        key: "run'42",
        run_id: "shadow",
        snapshot: [9; 32],
        payload: b"11.5",
    }
}

fn offline_config() -> Config {
    let mut cfg = Config::new();
    cfg.host("127.0.0.1")
        .port(1)
        .database("its_test")
        .authentication(AuthMethod::sql_server("its_reader", "offline-secret"))
        .encryption(EncryptionLevel::Required);
    cfg
}

#[test]
fn offline_capabilities_and_binding_limits_fail_before_connect() {
    let reader = MssqlSource::new("reader", offline_config(), 1, Access::READ_ONLY, 2).unwrap();
    let writer = MssqlSource::new("writer", offline_config(), 1, WRITE, 2).unwrap();
    let signals = [Signal::new("value", "kg")];
    let ctx = RunContext::new(1 << 20, None);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        assert_eq!(
            reader.write(&result(), &ctx).await.unwrap_err().code,
            "unsupported_capability"
        );
        assert_eq!(
            writer
                .scan_async(&scan(&signals), &ctx)
                .await
                .unwrap_err()
                .code,
            "unsupported_capability"
        );
        assert_eq!(
            writer
                .write(
                    &Submission {
                        key: "",
                        ..result()
                    },
                    &ctx
                )
                .await
                .unwrap_err()
                .code,
            "invalid_submission"
        );
        assert_eq!(
            reader
                .open(
                    &scan(&[Signal::new("a", "kg"), Signal::new("b", "kg")]),
                    &ctx
                )
                .await
                .err()
                .unwrap()
                .code,
            "invalid_scan"
        );
        let tiny = RunContext::new(4096, None);
        let long = "x".repeat(3000);
        let oversized = Scan {
            entity: &long,
            ..scan(&signals)
        };
        assert_eq!(
            reader.scan_async(&oversized, &tiny).await.unwrap_err().code,
            "resource_exhausted"
        );
        assert_eq!(tiny.used_bytes(), 0);
        let tiny_write = RunContext::new(64, None);
        assert_eq!(
            writer.write(&result(), &tiny_write).await.unwrap_err().code,
            "resource_exhausted"
        );
        assert_eq!(
            writer
                .receipt(&result(), &tiny_write)
                .await
                .unwrap_err()
                .code,
            "resource_exhausted"
        );
        assert_eq!(tiny_write.used_bytes(), 0);
        let nested = reader.scan(&scan(&signals), &ctx).unwrap_err();
        assert_eq!(nested.code, "nested_runtime");
    });
    assert_eq!(
        datetime2_to_utc_ms(&utc_ms_to_datetime2(START + 789).unwrap()).unwrap(),
        START + 789
    );
}

#[cfg(feature = "files")]
fn frozen(req: &Scan<'_>) -> Snapshot {
    use its_data::files::{FileSource, Format};
    FileSource::new("frozen", "tests/fixtures/revisions.csv", Format::Csv)
        .unwrap()
        .scan(req, &RunContext::new(1 << 20, None))
        .unwrap()
}

#[cfg(feature = "files")]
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

fn env_var(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("缺少 {name}，请运行 bash ci/mssql.sh"))
}

fn config_for(user_var: &str, pass_var: &str, db: &str, cert_var: Option<&str>) -> Config {
    let port: u16 = env_var("ITS_MSSQL_PORT")
        .parse()
        .expect("ITS_MSSQL_PORT 无效");
    let mut cfg = Config::new();
    cfg.host("127.0.0.1")
        .port(port)
        .database(db)
        .authentication(AuthMethod::sql_server(env_var(user_var), env_var(pass_var)))
        .encryption(EncryptionLevel::Required);
    if let Some(var) = cert_var {
        cfg.trust_cert_ca(PathBuf::from(env_var(var)));
    }
    cfg
}

fn reader_cfg(db: &str) -> Config {
    config_for(
        "ITS_MSSQL_READER_USER",
        "ITS_MSSQL_READER_PASSWORD",
        db,
        Some("ITS_MSSQL_CERT_PATH"),
    )
}

fn writer_cfg(db: &str) -> Config {
    config_for(
        "ITS_MSSQL_WRITER_USER",
        "ITS_MSSQL_WRITER_PASSWORD",
        db,
        Some("ITS_MSSQL_CERT_PATH"),
    )
}

fn admin_cfg(db: &str) -> Config {
    config_for(
        "ITS_MSSQL_ADMIN_USER",
        "ITS_MSSQL_ADMIN_PASSWORD",
        db,
        Some("ITS_MSSQL_CERT_PATH"),
    )
}

async fn setup_db(name: &str) -> Client {
    let mut master = Client::connect(&admin_cfg("master")).await.unwrap();
    master
        .simple_query(format!(
            "IF DB_ID(N'{name}') IS NOT NULL BEGIN ALTER DATABASE [{name}] SET SINGLE_USER WITH ROLLBACK IMMEDIATE; DROP DATABASE [{name}]; END; CREATE DATABASE [{name}];"
        ))
        .await
        .unwrap();
    drop(master);

    let mut admin = Client::connect(&admin_cfg(name)).await.unwrap();
    admin.simple_query(MSSQL_ENABLE_SNAPSHOT).await.unwrap();
    for batch in schema_batches() {
        admin.simple_query(batch).await.unwrap();
    }
    let reader = env_var("ITS_MSSQL_READER_USER");
    let writer = env_var("ITS_MSSQL_WRITER_USER");
    admin
        .simple_query(format!(
            "CREATE USER [{reader}] FOR LOGIN [{reader}];
             CREATE USER [{writer}] FOR LOGIN [{writer}];
             GRANT SELECT ON its_history TO [{reader}];
             GRANT SELECT ON its_version TO [{reader}];
             GRANT SELECT, INSERT ON its_results TO [{writer}];"
        ))
        .await
        .unwrap();
    admin
}

async fn insert_row(
    admin: &mut Client,
    entity: &str,
    segment: &str,
    signal: &str,
    unit: &str,
    sample_at: i64,
    sample_id: i64,
    revision_id: i64,
    source_row: i64,
    available_at: i64,
    revised_at: Option<i64>,
    quality: bool,
    value: Option<f64>,
) {
    let params = vec![
        RpcParameter::new(
            Some("@P1".into()),
            StatusFlags::NONE,
            SqlType::NVarchar(Some(SqlString::from_utf8_string(entity.into())), 128),
        ),
        RpcParameter::new(
            Some("@P2".into()),
            StatusFlags::NONE,
            SqlType::NVarchar(Some(SqlString::from_utf8_string(segment.into())), 128),
        ),
        RpcParameter::new(
            Some("@P3".into()),
            StatusFlags::NONE,
            SqlType::NVarchar(Some(SqlString::from_utf8_string(signal.into())), 128),
        ),
        RpcParameter::new(
            Some("@P4".into()),
            StatusFlags::NONE,
            SqlType::NVarchar(Some(SqlString::from_utf8_string(unit.into())), 64),
        ),
        RpcParameter::new(
            Some("@P5".into()),
            StatusFlags::NONE,
            SqlType::DateTime2(Some(utc_ms_to_datetime2(sample_at).unwrap())),
        ),
        RpcParameter::new(
            Some("@P6".into()),
            StatusFlags::NONE,
            SqlType::BigInt(Some(sample_id)),
        ),
        RpcParameter::new(
            Some("@P7".into()),
            StatusFlags::NONE,
            SqlType::BigInt(Some(revision_id)),
        ),
        RpcParameter::new(
            Some("@P8".into()),
            StatusFlags::NONE,
            SqlType::BigInt(Some(source_row)),
        ),
        RpcParameter::new(
            Some("@P9".into()),
            StatusFlags::NONE,
            SqlType::DateTime2(Some(utc_ms_to_datetime2(available_at).unwrap())),
        ),
        RpcParameter::new(
            Some("@P10".into()),
            StatusFlags::NONE,
            SqlType::DateTime2(revised_at.map(|ms| utc_ms_to_datetime2(ms).unwrap())),
        ),
        RpcParameter::new(
            Some("@P11".into()),
            StatusFlags::NONE,
            SqlType::Bit(Some(quality)),
        ),
        RpcParameter::new(
            Some("@P12".into()),
            StatusFlags::NONE,
            SqlType::Float(value),
        ),
    ];
    admin
        .inner_mut()
        .execute_sp_executesql(
            "INSERT INTO its_history (entity,segment,signal,unit,sample_at,sample_id,revision_id,source_row,available_at,revised_at,quality,value)
             VALUES (@P1,@P2,@P3,@P4,@P5,@P6,@P7,@P8,@P9,@P10,@P11,@P12)".into(),
            params,
            (),
        )
        .await
        .unwrap();
    admin.inner_mut().close_query().await.unwrap();
}

#[cfg(feature = "files")]
async fn load_file(admin: &mut Client, file: &Snapshot) {
    for row in file.rows() {
        insert_row(
            admin,
            "kiln",
            "run",
            "value",
            "kg",
            row.sample_at,
            row.sample_id as i64,
            row.revision_id as i64,
            row.source_row as i64,
            row.available_at,
            row.revised_at,
            row.quality,
            row.values[0],
        )
        .await;
    }
}

#[tokio::test]
#[ignore = "运行 bash ci/mssql.sh 创建临时 SQL Server 容器和账户"]
async fn tls_encryption_and_cert_rejection() {
    let mut client = Client::connect(&reader_cfg("master")).await.unwrap();
    assert!(
        client.inner_mut().is_encrypted(),
        "必须建立强制 TLS 加密连接"
    );
    let version = sanitize_server_version(client.inner_mut().server_version())
        .expect("缺少 SQL Server 版本号");
    println!("\nITS_MSSQL_VERSION={version}");
    drop(client);

    // 未信任自签证书且未 pin 时，必须拒绝握手。
    let untrusted = config_for(
        "ITS_MSSQL_READER_USER",
        "ITS_MSSQL_READER_PASSWORD",
        "master",
        None,
    );
    let src_untrusted = MssqlSource::new("untrusted", untrusted, 1, Access::READ_ONLY, 2).unwrap();
    let signals = [Signal::new("value", "kg")];
    let ctx = RunContext::new(1 << 20, None);
    assert_eq!(
        src_untrusted
            .scan_async(&scan(&signals), &ctx)
            .await
            .unwrap_err()
            .code,
        "tls_failed"
    );

    // pin 到错误证书时，必须拒绝握手。
    let wrong = config_for(
        "ITS_MSSQL_READER_USER",
        "ITS_MSSQL_READER_PASSWORD",
        "master",
        Some("ITS_MSSQL_WRONG_CERT_PATH"),
    );
    let src_wrong = MssqlSource::new("wrong-cert", wrong, 1, Access::READ_ONLY, 2).unwrap();
    assert_eq!(
        src_wrong
            .scan_async(&scan(&signals), &ctx)
            .await
            .unwrap_err()
            .code,
        "tls_failed"
    );
}

#[cfg(feature = "files")]
#[tokio::test]
#[ignore = "运行 bash ci/mssql.sh 创建临时 SQL Server 容器和账户"]
async fn bound_history_matches_frozen_revisions() {
    let mut admin = setup_db("its_bound_history").await;
    let signals = [Signal::new("value", "kg")];
    let mut req = scan(&signals);
    let file = frozen(&req);
    load_file(&mut admin, &file).await;

    let source = MssqlSource::new(
        "test",
        reader_cfg("its_bound_history"),
        1,
        Access::READ_ONLY,
        2,
    )
    .unwrap();
    let ctx = RunContext::new(1 << 20, None);
    matches_file(&source.scan_async(&req, &ctx).await.unwrap(), &file);
    req.visible_at = START + 180_000;
    req.samples = START + 60_000..START + 180_000;
    matches_file(&source.scan_async(&req, &ctx).await.unwrap(), &frozen(&req));

    req.entity = "kiln' OR 1=1 --";
    assert!(
        source
            .scan_async(&req, &ctx)
            .await
            .unwrap()
            .rows()
            .is_empty()
    );
}

#[tokio::test]
#[ignore = "运行 bash ci/mssql.sh 创建临时 SQL Server 容器和账户"]
async fn unicode_special_chars_trailing_space_and_ms_precision() {
    let mut admin = setup_db("its_unicode").await;
    let entity = "窑炉'一;--🔥";
    let t0 = START + 123;
    let t1 = START + 999;
    let t_pre = -86_400_001; // 1969-12-30T23:59:59.999Z
    insert_row(
        &mut admin,
        entity,
        "段A",
        "温度",
        "℃",
        t0,
        1,
        0,
        1,
        t0,
        None,
        true,
        Some(12.5),
    )
    .await;
    insert_row(
        &mut admin,
        entity,
        "段A",
        "温度",
        "℃",
        t1,
        2,
        0,
        2,
        t1,
        Some(t1 + 50),
        false,
        None,
    )
    .await;
    insert_row(
        &mut admin,
        "kiln",
        "run",
        "value",
        "kg",
        t_pre,
        3,
        0,
        3,
        t_pre,
        None,
        true,
        Some(-3.25),
    )
    .await;
    insert_row(
        &mut admin,
        "kiln ",
        "run",
        "value",
        "kg",
        START,
        4,
        0,
        4,
        START,
        None,
        true,
        Some(99.0),
    )
    .await;
    insert_row(
        &mut admin,
        "KILN",
        "run",
        "value",
        "kg",
        START,
        5,
        0,
        5,
        START,
        None,
        true,
        Some(88.0),
    )
    .await;

    let source = MssqlSource::new(
        "unicode",
        reader_cfg("its_unicode"),
        1,
        Access::READ_ONLY,
        2,
    )
    .unwrap();
    let ctx = RunContext::new(1 << 20, None);
    let sig_u = [Signal::new("温度", "℃")];
    let req_u = Scan {
        entity,
        segment: "段A",
        projection: &sig_u,
        utc_offset_minutes: 0,
        samples: START..START + 2_000,
        visible_at: START + 2_000,
        version: None,
        page_bytes: 4096,
    };
    let snap = source.scan_async(&req_u, &ctx).await.unwrap();
    assert_eq!(snap.rows().len(), 2);
    assert_eq!(snap.rows()[0].sample_at, t0);
    assert_eq!(snap.rows()[0].values[0], Some(12.5));
    assert_eq!(snap.rows()[1].sample_at, t1);
    assert_eq!(snap.rows()[1].revised_at, Some(t1 + 50));
    assert!(!snap.rows()[1].quality);
    assert_eq!(snap.rows()[1].values[0], None);

    let sig = [Signal::new("value", "kg")];
    let exact = Scan {
        entity: "kiln",
        segment: "run",
        projection: &sig,
        utc_offset_minutes: 0,
        samples: t_pre - 1000..START + 1000,
        visible_at: START + 1000,
        version: None,
        page_bytes: 4096,
    };
    let snap_exact = source.scan_async(&exact, &ctx).await.unwrap();
    assert_eq!(snap_exact.rows().len(), 1);
    assert_eq!(snap_exact.rows()[0].sample_at, t_pre);
}

#[cfg(feature = "files")]
#[tokio::test]
#[ignore = "运行 bash ci/mssql.sh 创建临时 SQL Server 容器和账户"]
async fn concurrent_insert_and_explicit_resume() {
    let mut admin = setup_db("its_boundaries").await;
    let signals = [Signal::new("value", "kg")];
    let req = scan(&signals);
    let file = frozen(&req);
    load_file(&mut admin, &file).await;

    let source = MssqlSource::new(
        "test",
        reader_cfg("its_boundaries"),
        1,
        Access::READ_ONLY,
        2,
    )
    .unwrap();
    let ctx = RunContext::new(1 << 20, None);
    let mut reading = source.open(&req, &ctx).await.unwrap();
    assert_eq!(
        reading.next_page().await.unwrap(),
        Some((START + 60_000, 2, 0, 2))
    );
    let saved = reading.pause().await.unwrap();
    let mut reading = saved.resume().await.unwrap();
    assert_eq!(
        reading.next_page().await.unwrap(),
        Some((START + 90_000, 3, 0, 3))
    );
    matches_file(&reading.finish().await.unwrap(), &file);

    let mut reading = source.open(&req, &ctx).await.unwrap();
    reading.next_page().await.unwrap();
    let saved = reading.pause().await.unwrap();
    let mut reading = source.open(&req, &ctx).await.unwrap();
    assert_eq!(
        reading.next_page().await.unwrap(),
        Some((START + 60_000, 2, 0, 2))
    );
    insert_row(
        &mut admin,
        "kiln",
        "run",
        "value",
        "kg",
        1_735_689_760_000,
        7,
        0,
        9,
        1_735_689_760_000,
        None,
        true,
        Some(42.0),
    )
    .await;
    let old = reading.finish().await.unwrap();
    matches_file(&old, &file);
    assert_eq!(saved.resume().await.err().unwrap().code, "version_changed");
    let fresh = source.scan_async(&req, &ctx).await.unwrap();
    assert_ne!(fresh.version(), old.version());
    assert_eq!(
        fresh
            .rows()
            .iter()
            .map(|r| r.source_row)
            .collect::<Vec<_>>(),
        [1, 2, 5, 3, 4, 8, 9, 6, 7]
    );

    admin
        .simple_query("ALTER TABLE its_version ALTER COLUMN token VARBINARY(MAX) NOT NULL;")
        .await
        .unwrap();
    admin
        .simple_query(
            "UPDATE its_version SET token = CONVERT(VARBINARY(MAX), REPLICATE(CAST('A' AS VARCHAR(MAX)), 64));",
        )
        .await
        .unwrap();
    let limited = RunContext::new(4096, None);
    assert_eq!(
        source.open(&req, &limited).await.err().unwrap().code,
        "invalid_version"
    );
    assert_eq!(limited.used_bytes(), 0);
}

#[tokio::test]
#[ignore = "运行 bash ci/mssql.sh 创建临时 SQL Server 容器和账户"]
async fn readonly_and_idempotent_results() {
    let mut admin = setup_db("its_results").await;
    let reader =
        MssqlSource::new("reader", reader_cfg("its_results"), 1, Access::READ_ONLY, 2).unwrap();
    let denied = MssqlSource::new("denied", reader_cfg("its_results"), 1, WRITE, 2).unwrap();
    let writer = MssqlSource::new("writer", writer_cfg("its_results"), 1, WRITE, 2).unwrap();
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

    // 验证 its_writer 无测点表写入/清空权限。
    let mut writer_conn = Client::connect(&writer_cfg("its_results")).await.unwrap();
    let err = writer_conn
        .simple_query("INSERT INTO its_history (entity,segment,signal,unit,sample_at,sample_id,revision_id,source_row,available_at,quality,value) VALUES (N'x',N'y',N'z',N'u',SYSUTCDATETIME(),1,0,99,SYSUTCDATETIME(),1,1.0)")
        .await
        .err()
        .expect("its_writer 不应具备测点写入权限");
    let mapped = writer.map_tds_error(
        "write",
        match &err {
            mssql_rs::Error::Tds(t) => t,
            _ => panic!("unexpected"),
        },
    );
    assert_eq!(mapped.code, "permission_denied");

    assert_eq!(writer.receipt(&batch, &ctx).await.unwrap(), None);
    let first = writer.write(&batch, &ctx).await.unwrap();
    assert!(first.inserted);
    assert_eq!(ctx.used_bytes(), 0);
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

    // 事务中途失败不留部分可见批次。
    assert!(
        admin
            .simple_query("SET XACT_ABORT ON; BEGIN TRAN; INSERT INTO its_results VALUES (N'atomic-1',N'r',0x01,0x02,0x03); INSERT INTO its_results VALUES (N'run''42',N'r',0x01,0x02,0x03); COMMIT;")
            .await
            .is_err()
    );
    let rows = admin
        .simple_query("SELECT COUNT(*) AS n FROM its_results WHERE idempotency_key = N'atomic-1'")
        .await
        .unwrap()
        .into_first_result();
    assert_eq!(rows[0].get::<i32, _>("n"), Some(0));
}

#[tokio::test]
#[ignore = "运行 bash ci/mssql.sh 创建临时 SQL Server 容器和账户"]
async fn lock_timeout_cancellation_and_connection_reuse() {
    let mut blocker = setup_db("its_locks").await;
    let source = MssqlSource::new("writer", writer_cfg("its_locks"), 1, WRITE, 2).unwrap();
    blocker
        .simple_query(
            "BEGIN TRAN; SELECT TOP 1 idempotency_key FROM its_results WITH (TABLOCKX, HOLDLOCK);",
        )
        .await
        .unwrap();

    let ctx = RunContext::new(1 << 20, None);
    let err = tokio::time::timeout(Duration::from_secs(3), source.write(&result(), &ctx))
        .await
        .expect("未执行锁等待上限")
        .unwrap_err();
    assert_eq!(err.code, "lock_timeout");

    let batch = result();
    let mut blocked = std::pin::pin!(source.write(&batch, &ctx));
    assert!(
        tokio::time::timeout(Duration::from_millis(50), &mut blocked)
            .await
            .is_err()
    );
    assert!(ctx.used_bytes() > 0);
    ctx.cancel();
    blocker.simple_query("ROLLBACK TRAN;").await.unwrap();
    let err = tokio::time::timeout(Duration::from_secs(3), blocked)
        .await
        .unwrap()
        .unwrap_err();
    assert_eq!(err.code, "cancelled");
    assert_eq!(ctx.used_bytes(), 0);

    let fresh = RunContext::new(1 << 20, Some(Instant::now() + Duration::from_secs(5)));
    assert_eq!(source.receipt(&result(), &fresh).await.unwrap(), None);
    assert!(source.write(&result(), &fresh).await.unwrap().inserted);
}

#[cfg(feature = "files")]
#[tokio::test]
#[ignore = "运行 bash ci/mssql.sh 创建临时 SQL Server 容器和账户"]
async fn disconnect_reconnect_and_credential_free_diagnostics() {
    let mut admin = setup_db("its_privacy").await;
    let signals = [Signal::new("value", "kg")];
    let req = scan(&signals);
    let file = frozen(&req);
    load_file(&mut admin, &file).await;

    let mut bad = reader_cfg("its_privacy");
    bad.authentication(AuthMethod::sql_server(
        env_var("ITS_MSSQL_READER_USER"),
        "invalid-auth-token",
    ));
    let src_bad = MssqlSource::new("private", bad, 1, Access::READ_ONLY, 2).unwrap();
    let ctx = RunContext::new(1 << 20, None);
    let err = src_bad.scan_async(&req, &ctx).await.unwrap_err();
    let public = serde_json::to_string(&(src_bad.manifest(), err)).unwrap();
    assert!(!public.contains("invalid-auth-token"));
    assert!(!public.contains(&env_var("ITS_MSSQL_READER_USER")));
    assert!(!public.contains(&env_var("ITS_MSSQL_CERT_PATH")));

    // 模拟断线重连后重新读取窗口与 frozen CSV 一致。
    let src = MssqlSource::new("test", reader_cfg("its_privacy"), 1, Access::READ_ONLY, 2).unwrap();
    let mut reading = src.open(&req, &ctx).await.unwrap();
    reading.next_page().await.unwrap();
    let reader_user = env_var("ITS_MSSQL_READER_USER");
    let rows = admin
        .simple_query(format!(
            "SELECT CAST(session_id AS INT) AS spid FROM sys.dm_exec_sessions WHERE login_name = N'{reader_user}'"
        ))
        .await
        .unwrap()
        .into_first_result();
    let spids: Vec<i32> = rows.into_iter().map(|r| r.get("spid").unwrap()).collect();
    assert!(!spids.is_empty(), "未找到待断开的只读会话");
    for &spid in &spids {
        admin.simple_query(format!("KILL {spid}")).await.unwrap();
    }
    let spid_list = spids
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let remaining = admin
            .simple_query(format!(
                "SELECT COUNT(*) AS n FROM sys.dm_exec_sessions WHERE session_id IN ({spid_list})"
            ))
            .await
            .unwrap()
            .into_first_result()[0]
            .get::<i32, _>("n")
            .unwrap();
        if remaining == 0 {
            break;
        }
        assert!(Instant::now() < deadline, "等待服务端 KILL 会话超时");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(reading.next_page().await.is_err());
    matches_file(&src.scan_async(&req, &ctx).await.unwrap(), &file);
}

#[cfg(feature = "files")]
#[test]
#[ignore = "运行 bash ci/mssql.sh 创建临时 SQL Server 容器和账户"]
fn sync_history_preserves_file_results_and_rejects_nested_runtime() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let signals = [Signal::new("value", "kg")];
    let req = scan(&signals);
    let file = frozen(&req);
    rt.block_on(async {
        let mut admin = setup_db("its_sync").await;
        load_file(&mut admin, &file).await;
    });
    let src = MssqlSource::new("test", reader_cfg("its_sync"), 1, Access::READ_ONLY, 2).unwrap();
    let ctx = RunContext::new(1 << 20, None);
    matches_file(&src.scan(&req, &ctx).unwrap(), &file);
    let err = rt.block_on(async { src.scan(&req, &ctx) }).unwrap_err();
    assert_eq!(err.code, "nested_runtime");
}
