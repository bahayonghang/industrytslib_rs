#![cfg(feature = "influx")]

use its_core::RunContext;
use its_data::influx::{Deployment, Influx, Protocol};
use its_data::{HistorySource, Observation, Reading, Scan, Signal};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

const START: i64 = 1_735_689_600_000;

#[test]
fn endpoint_rejects_embedded_secrets_and_cross_generation_protocols() {
    let v2 = Deployment::V2 {
        org: "its",
        bucket: "history",
    };
    let v3 = Deployment::V3 {
        database: "history",
    };
    for (service, other) in [(v2, Protocol::Sql), (v3, Protocol::Flux)] {
        let url = "https://secret@localhost/";
        let err = Influx::new("plant", url, service, "test").err().unwrap();
        assert_eq!(err.code, "invalid_source");
        assert!(!err.to_string().contains("secret"));
        let db = Influx::new("plant", "http://127.0.0.1", service, "test").unwrap();
        assert_eq!(
            db.history(other, 2).err().unwrap().code,
            "unsupported_capability"
        );
    }
}

#[test]
fn partial_writes_report_only_vendor_evidence_not_line_contents() {
    let v2 = br#"{"code":"unprocessable entity","message":"partial write: field type conflict: private dropped=1"}"#;
    let v3 = br#"{"error":"partial write of line protocol occurred","data":[{"line_number":2,"original_line":"private","error_message":"failed"}]}"#;
    for (protocol, status, body, evidence) in [
        (Protocol::Flux, 422, &v2[..], "dropped=1"),
        (Protocol::Sql, 400, &v3[..], "line_number=2"),
    ] {
        let ctx = RunContext::new(4096, None);
        let err = protocol.write_error("plant", status, body, &ctx);
        assert_eq!(ctx.used_bytes(), 0);
        assert_eq!(err.code, "partial_write");
        assert!(err.reason.contains(evidence));
        assert!(!format!("{err:?}").contains("private"));
        assert_eq!(
            protocol.write_error("plant", 401, body, &ctx).code,
            "authentication"
        );
        assert_eq!(
            protocol.write_error("plant", 503, body, &ctx).code,
            "write_unknown"
        );
    }
}

fn request(projection: &[Signal]) -> Scan<'_> {
    Scan {
        entity: "kiln",
        segment: "run",
        projection,
        utc_offset_minutes: 480,
        samples: START..START + 300_000,
        visible_at: i64::MAX,
        version: None,
        page_bytes: 8192,
    }
}

fn observation(value: Option<f64>) -> Observation {
    Observation {
        sample_id: 1,
        revision_id: 0,
        sample_at: START,
        available_at: START,
        revised_at: None,
        quality: true,
        values: Box::new([value]),
        source_row: 1,
    }
}

#[test]
fn writes_check_conflicts_and_page_size_before_transport() {
    let signals = [Signal::new("value", "kg")];
    let mut req = request(&signals);
    let deployment = Deployment::V2 {
        org: "its",
        bucket: "history",
    };
    // 同步客户端不能在异步任务内发请求。入参错误必须先于传输层返回。
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let _guard = runtime.enter();
    let db = Influx::new("plant", "http://127.0.0.1", deployment, "test").unwrap();
    let ctx = RunContext::new(1 << 20, None);
    let rows = [observation(Some(10.)), observation(None)];
    let mut delayed = rows[0].clone();
    delayed.available_at += 1;
    req.visible_at = START;
    assert_eq!(
        db.write(&req, &[rows[0].clone(), delayed], &ctx)
            .unwrap_err()
            .code,
        "revision_conflict"
    );
    assert_eq!(
        db.write(&req, &rows, &ctx).unwrap_err().code,
        "revision_conflict"
    );
    req.page_bytes = 64;
    assert_eq!(
        db.write(&req, &rows[..1], &ctx).unwrap_err().field,
        "page_bytes"
    );
    let large = "x".repeat(10_000);
    req.entity = &large;
    let limited = RunContext::new(512, None);
    for batch in [&rows[..1], &rows[..]] {
        assert_eq!(
            db.write(&req, batch, &limited).unwrap_err().field,
            "page_bytes"
        );
    }
    assert_eq!(ctx.used_bytes(), 0);
    ctx.cancel();
    assert_eq!(db.write(&req, &rows, &ctx).unwrap_err().code, "cancelled");
}

#[test]
fn raw_write_accounts_for_the_whole_allocation() {
    let mut lp = String::with_capacity(4096);
    lp.push_str("its_history value=1 1");
    let ctx = RunContext::new(2048, None);
    let deployment = Deployment::V3 {
        database: "history",
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let _guard = runtime.enter();
    let db = Influx::new("plant", "http://127.0.0.1", deployment, "test").unwrap();
    assert_eq!(
        db.write_lp(lp, &ctx).unwrap_err().code,
        "resource_exhausted"
    );
    let lp = String::from("its_history value=1 1");
    assert_eq!(
        db.write_lp(lp, &ctx).unwrap_err().code,
        "unsupported_capability"
    );
    assert_eq!(ctx.used_bytes(), 0);
}

// 只捕获回环地址上的实际请求体，不模拟数据库的合并或冲突行为。
fn receive(listener: &TcpListener) -> (TcpStream, String) {
    let listener = listener.try_clone().unwrap();
    listener.set_nonblocking(true).unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let socket = runtime.block_on(async {
        let listener = tokio::net::TcpListener::from_std(listener).unwrap();
        let (socket, _) = tokio::time::timeout(Duration::from_secs(5), listener.accept())
            .await
            .unwrap()
            .unwrap();
        socket.into_std().unwrap()
    });
    socket.set_nonblocking(false).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut reader = BufReader::new(socket);
    let mut length = None;
    for header in reader.by_ref().lines() {
        let header = header.unwrap();
        if header.is_empty() {
            break;
        }
        if let Some((name, value)) = header.split_once(':')
            && name.eq_ignore_ascii_case("content-length")
        {
            length = Some(value.trim().parse::<usize>().unwrap());
        }
    }
    let mut body = vec![0; length.unwrap()];
    reader.read_exact(&mut body).unwrap();
    (reader.into_inner(), String::from_utf8(body).unwrap())
}

const SERVICES: [(Deployment<'static>, Protocol); 2] = [
    (
        Deployment::V2 {
            org: "its",
            bucket: "history",
        },
        Protocol::Flux,
    ),
    (
        Deployment::V3 {
            database: "history",
        },
        Protocol::Sql,
    ),
];

#[test]
fn query_rejects_oversized_labels_before_sending_either_protocol() {
    let entity = "x".repeat(10_000);
    let signals = [Signal::new("value", "kg")];
    let mut req = request(&signals);
    req.entity = &entity;
    req.page_bytes = 64;
    for (service, protocol) in SERVICES {
        let db = Influx::new("plant", "http://127.0.0.1:0", service, "test").unwrap();
        let history = db.history(protocol, 0).unwrap();
        let ctx = RunContext::new(512, None);
        let error = history.scan(&req, &ctx).unwrap_err();
        assert_eq!(error.code, "resource_exhausted", "{error}");
        assert_eq!(error.field, "memory_bytes");
        assert_eq!(ctx.used_bytes(), 0);
    }
}

#[test]
fn reads_budget_the_encoded_organization_and_authorization_header() {
    let org = "窑".repeat(400);
    let token = "x".repeat(10_000);
    let signals = [Signal::new("value", "kg")];
    let mut req = request(&signals);
    req.page_bytes = 64;
    let ctx = RunContext::new(2048, None);
    for (service, protocol, credential) in [
        (
            Deployment::V2 {
                org: &org,
                bucket: "history",
            },
            Protocol::Flux,
            "test",
        ),
        (SERVICES[0].0, Protocol::Flux, token.as_str()),
        (SERVICES[1].0, Protocol::Sql, token.as_str()),
    ] {
        let db = Influx::new("plant", "http://127.0.0.1:0", service, credential).unwrap();
        let error = db
            .history(protocol, 0)
            .unwrap()
            .scan(&req, &ctx)
            .unwrap_err();
        assert_eq!(error.code, "resource_exhausted", "{error}");
        assert_eq!(error.field, "memory_bytes");
        assert_eq!(ctx.used_bytes(), 0);
    }
}

#[test]
fn both_write_paths_reject_oversized_targets_and_credentials() {
    let label = "窑".repeat(400);
    let token = "x".repeat(10_000);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let _guard = runtime.enter();
    let ctx = RunContext::new(2048, None);
    let signals = [Signal::new("value", "kg")];
    let req = request(&signals);
    for (service, credential) in [
        (
            Deployment::V2 {
                org: &label,
                bucket: "history",
            },
            "test",
        ),
        (
            Deployment::V2 {
                org: "its",
                bucket: &label,
            },
            "test",
        ),
        (Deployment::V3 { database: &label }, "test"),
        (SERVICES[0].0, token.as_str()),
        (SERVICES[1].0, token.as_str()),
    ] {
        let db = Influx::new("plant", "http://127.0.0.1", service, credential).unwrap();
        for error in [
            db.write_lp("its_history value=1 1".into(), &ctx)
                .unwrap_err(),
            db.write(&req, &[observation(Some(10.))], &ctx).unwrap_err(),
        ] {
            assert_eq!(error.code, "resource_exhausted", "{error}");
            assert_eq!(error.field, "memory_bytes");
        }
        assert_eq!(ctx.used_bytes(), 0);
    }
}

#[test]
fn query_keeps_the_encoded_body_charged_during_retry_and_honors_cancellation() {
    let entity = "窑".repeat(3500);
    let signals = [Signal::new("value", "kg")];
    let mut req = request(&signals);
    req.entity = &entity;
    req.page_bytes = 64;
    let org = "z".repeat(512);
    let token = "x".repeat(1024);
    for (service, protocol) in [
        (
            Deployment::V2 {
                org: &org,
                bucket: "history",
            },
            Protocol::Flux,
        ),
        SERVICES[1],
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let db = Influx::new("plant", &url, service, &token).unwrap();
        let history = db.history(protocol, 0).unwrap();
        let ctx = RunContext::new(16 * 1024, None);
        std::thread::scope(|scope| {
            let client = scope.spawn(|| history.scan(&req, &ctx));
            let (mut first, body) = receive(&listener);
            let pending = ctx.used_bytes();
            first.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
            let (mut retry, replay) = receive(&listener);
            let retry_pending = ctx.used_bytes();
            retry
                .write_all(
                    b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .unwrap();
            assert_eq!(client.join().unwrap().unwrap_err().code, "authentication");
            assert_eq!(body, replay);
            let json: serde_json::Value = serde_json::from_str(&body).unwrap();
            match protocol {
                Protocol::Flux => assert!(json["query"].as_str().unwrap().contains(&entity)),
                Protocol::Sql => assert_eq!(json["params"]["entity"], entity),
            }
            let targets = if protocol == Protocol::Flux {
                2 * org.len()
            } else {
                0
            };
            let minimum = body.len() + req.page_bytes + token.len() + targets;
            assert!(pending >= minimum, "{protocol:?}: {pending}");
            assert!(retry_pending >= minimum);
        });
        assert_eq!(ctx.used_bytes(), 0);
        std::thread::scope(|scope| {
            let client = scope.spawn(|| history.scan(&req, &ctx));
            let (mut first, _) = receive(&listener);
            ctx.cancel();
            drop(listener);
            first.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
            assert_eq!(client.join().unwrap().unwrap_err().code, "cancelled");
        });
        assert_eq!(ctx.used_bytes(), 0);
    }
}

#[test]
fn cancelled_query_discards_late_authentication_failure() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let db = Influx::new("plant", &url, SERVICES[0].0, "test").unwrap();
    let history = db.history(Protocol::Flux, 0).unwrap();
    let ctx = RunContext::new(16384, None);
    let signals = [Signal::new("value", "kg")];
    std::thread::scope(|scope| {
        let client = scope.spawn(|| history.scan(&request(&signals), &ctx));
        let (mut socket, _) = receive(&listener);
        ctx.cancel();
        socket
            .write_all(
                b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
        assert_eq!(client.join().unwrap().unwrap_err().code, "cancelled");
    });
    assert_eq!(ctx.used_bytes(), 0);
}

#[test]
fn cancelled_retry_discards_late_transport_failure() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let db = Influx::new("plant", &url, SERVICES[1].0, "test").unwrap();
    let history = db.history(Protocol::Sql, 0).unwrap();
    let ctx = RunContext::new(16384, None);
    let signals = [Signal::new("value", "kg")];
    std::thread::scope(|scope| {
        let client = scope.spawn(|| history.scan(&request(&signals), &ctx));
        let (mut first, _) = receive(&listener);
        first.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
        let (retry, _) = receive(&listener);
        ctx.cancel();
        drop(retry);
        assert_eq!(client.join().unwrap().unwrap_err().code, "cancelled");
    });
    assert_eq!(ctx.used_bytes(), 0);
}

#[test]
fn incomplete_body_reports_truncation_unless_the_read_was_cancelled() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let db = Influx::new("plant", &url, SERVICES[1].0, "test").unwrap();
    let history = db.history(Protocol::Sql, 1).unwrap();
    let signals = [Signal::new("value", "kg")];
    for (cancel, expected) in [(false, "truncated"), (true, "cancelled")] {
        let ctx = RunContext::new(16384, None);
        std::thread::scope(|scope| {
            let client = scope.spawn(|| history.scan(&request(&signals), &ctx));
            let (mut socket, _) = receive(&listener);
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\nConnection: close\r\n\r\n{")
                .unwrap();
            if cancel {
                ctx.cancel();
            }
            drop(socket);
            assert_eq!(client.join().unwrap().unwrap_err().code, expected);
        });
        assert_eq!(ctx.used_bytes(), 0);
    }
}

#[test]
fn partial_write_diagnostics_share_the_response_budget() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let db = Influx::new("plant", &url, SERVICES[1].0, "test").unwrap();
    // 响应页可以接收完整 JSON，但剩余额度不够构造所有行号和诊断。
    let body = format!(
        r#"{{"data":[{}{{"line_number":2}}]}}"#,
        r#"{"line_number":1},"#.repeat(1024)
    );
    let ctx = RunContext::new(66 * 1024, None);
    std::thread::scope(|scope| {
        let client = scope.spawn(|| db.write_lp("its_history value=1 1".into(), &ctx));
        let (mut socket, _) = receive(&listener);
        write!(
            socket,
            "HTTP/1.1 400 Bad Request\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        drop(listener);
        assert_eq!(client.join().unwrap().unwrap_err().code, "write_unknown");
    });
    assert_eq!(ctx.used_bytes(), 0);
}

#[test]
fn cancelling_a_sent_write_does_not_hide_an_unknown_outcome() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let db = Influx::new("plant", &url, SERVICES[1].0, "test").unwrap();
    let ctx = RunContext::new(2048, None);
    std::thread::scope(|scope| {
        let client = scope.spawn(|| db.write_lp("its_history value=1 1".into(), &ctx));
        let (socket, _) = receive(&listener);
        ctx.cancel();
        drop(listener);
        drop(socket);
        let error = client.join().unwrap().unwrap_err();
        assert_eq!(error.code, "write_unknown");
        assert!(error.reason.contains("attempts=1"));
    });
    assert_eq!(ctx.used_bytes(), 0);
}

fn capture(rows: &[Observation], ctx: &RunContext) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let deployment = Deployment::V3 {
        database: "history",
    };
    let db = Influx::new("plant", &url, deployment, "test").unwrap();
    let signals = [Signal::new("value", "kg")];
    let req = request(&signals);
    std::thread::scope(|scope| {
        let sender = scope.spawn(|| db.write(&req, rows, ctx));
        let (mut socket, body) = receive(&listener);
        socket
            .write_all(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n")
            .unwrap();
        sender.join().unwrap().unwrap();
        body
    })
}

#[test]
fn replays_send_one_point() {
    let ctx = RunContext::new(8192, None);
    let first = observation(Some(10.));
    let replay = capture(&[first.clone(), first.clone()], &ctx);
    assert_eq!(replay.lines().count(), 1);
    let original = capture(&[first], &ctx);
    assert_eq!(replay, original);
    assert_eq!(ctx.used_bytes(), 0);
}

#[test]
fn conflicting_payloads_cannot_overwrite_the_same_point() {
    let ctx = RunContext::new(8192, None);
    let original = capture(&[observation(Some(10.))], &ctx);
    for value in [Some(11.), None] {
        let other = capture(&[observation(value)], &ctx);
        assert_ne!(other.split(' ').next(), original.split(' ').next());
    }
    assert_eq!(ctx.used_bytes(), 0);
}

fn assert_sql_conflict(a: f64, b: f64) {
    let signals = [Signal::new("value", "kg")];
    let req = request(&signals);
    let ctx = RunContext::new(8192, None);
    let first = capture(&[observation(Some(a))], &ctx);
    let second = capture(&[observation(Some(b))], &ctx);
    assert_ne!(first.split(' ').next(), second.split(' ').next());

    // 独立清单只有一个修订。两次写入的十进制值相差一个 f64 间距，不能合并为重投。
    let row = |v: f64| {
        format!(
            r#"{{"entity":"kiln","segment":"run","signal":"value","unit":"kg","sample_id":"1","revision_id":"0","time":"2025-01-01T00:00:00Z","available_at":1735689600000,"quality":true,"value":{v},"source_row":1}}"#
        )
    };
    assert!(first.contains(&format!(",value={a} ")));
    assert!(second.contains(&format!(",value={b} ")));
    let page = format!("{}\n{}\n", row(a), row(b));
    let error = Protocol::Sql
        .decode("plant", &req, 1, page.as_bytes(), &ctx)
        .unwrap_err();
    assert_eq!(error.code, "revision_conflict");
    assert_eq!(ctx.used_bytes(), 0);
}

#[test]
fn adjacent_floats_from_separate_writes_conflict_below_one() {
    assert_sql_conflict(0.1, 0.09999999999999999);
}

#[test]
fn adjacent_floats_from_separate_writes_conflict_above_one() {
    assert_sql_conflict(1.0000000000000007, 1.0000000000000009);
}

#[test]
fn sql_compares_decoded_labels_and_parses_escaped_keys_and_time() {
    let signals = [Signal::new("value", "kg")];
    let req = request(&signals);
    let ctx = RunContext::new(2048, None);
    let row = r#"{"entity":"\u006biln","segment":"r\u0075n","signal":"\u0076alue","unit":"k\u0067","sample_id":"\u0031","revision_id":"\u0030","time":"2025-01-01T00:00:00\u005a","available_at":1735689600000,"quality":true,"value":10,"source_row":1}"#;
    let decode = |text: &str| Protocol::Sql.decode("plant", &req, 1, text.as_bytes(), &ctx);
    let snap = decode(row).unwrap();
    let point = &snap.rows()[0];
    assert_eq!(
        (point.sample_id, point.revision_id, point.sample_at),
        (1, 0, START)
    );
    assert_eq!(point.reading(0), Reading::Valid(10.));
    drop(snap);
    for mismatch in [r"\u006ailn", r"\u00zziln"] {
        assert_eq!(
            decode(&row.replace(r"\u006biln", mismatch))
                .unwrap_err()
                .code,
            "invalid_response"
        );
    }
    assert_eq!(ctx.used_bytes(), 0);
}

#[test]
fn sql_jsonl_requires_every_record_even_if_cut_after_a_line() {
    let ctx = RunContext::new(1 << 20, None);
    let signals = [Signal::new("value", "kg")];
    let req = request(&signals);
    let page = concat!(
        "{\"entity\":\"kiln\",\"segment\":\"run\",\"signal\":\"value\",\"unit\":\"kg\",\"sample_id\":\"1\",\"revision_id\":\"0\",\"time\":\"2025-01-01T00:00:00Z\",\"available_at\":1735689600000,\"quality\":true,\"value\":10.5,\"source_row\":1}\n",
        "{\"entity\":\"kiln\",\"segment\":\"run\",\"signal\":\"value\",\"unit\":\"kg\",\"sample_id\":\"2\",\"revision_id\":\"0\",\"time\":\"2025-01-01T00:01:00Z\",\"available_at\":1735689660000,\"quality\":true,\"value\":null,\"source_row\":2}\n",
    );
    let decode = |bytes: &[u8]| Protocol::Sql.decode("plant", &req, 2, bytes, &ctx);
    let result = decode(page.as_bytes()).unwrap();
    assert_eq!(result.rows()[0].reading(0), Reading::Valid(10.5));
    assert_eq!(result.rows()[1].reading(0), Reading::Missing);
    assert_eq!(result.utc_offset_minutes(), 480);
    for cut in [0, page.find('\n').unwrap() + 1, page.len() - 4] {
        assert_eq!(
            decode(&page.as_bytes()[..cut]).unwrap_err().code,
            "truncated"
        );
    }
    let (first, last) = page.split_once('\n').unwrap();
    assert_eq!(
        decode(format!("{first}\n{first}\n").as_bytes())
            .unwrap_err()
            .code,
        "truncated"
    );
    let mut early = request(&signals);
    early.visible_at = START;
    let freeze = |text: &str| Protocol::Sql.decode("plant", &early, 2, text.as_bytes(), &ctx);
    let replay = format!("{page}{last}");
    let frozen = freeze(&replay).unwrap();
    assert_eq!(frozen.rows().len(), 1);
    assert_eq!(frozen.rows()[0].reading(0), Reading::Valid(10.5));
    assert_eq!(
        freeze(&replay.replacen("null", "9", 1)).unwrap_err().code,
        "revision_conflict"
    );
    assert_eq!(
        Protocol::Sql
            .decode("plant", &early, 1, page.as_bytes(), &ctx)
            .unwrap_err()
            .code,
        "version_changed"
    );
}

const FLUX_HEADER: &str = concat!(
    "#group,false,false,false,true,true,true,true,true,true,false,false,false,false,false\r\n",
    "#datatype,string,long,dateTime:RFC3339,string,string,string,string,string,string,long,long,boolean,double,long\r\n",
    "#default,_result,,,,,,,,,,,,,\r\n",
    ",result,table,_time,entity,segment,signal,unit,sample_id,revision_id,available_at,revised_at,quality,value,source_row\r\n",
);

const FLUX_ROW: &str =
    ",,0,2025-01-01T08:00:00+08:00,kiln,run,value,kg,1,0,1735689600000,,true,10,1\r\n";

fn assert_decode_over_budget(protocol: Protocol, page: &str, limit: usize, page_bytes: usize) {
    let signals = [Signal::new("value", "kg")];
    let mut req = request(&signals);
    req.page_bytes = page_bytes;
    let ctx = RunContext::new(limit, None);
    let error = protocol
        .decode("plant", &req, 1, page.as_bytes(), &ctx)
        .unwrap_err();
    assert_eq!(error.code, "resource_exhausted", "{error}");
    assert_eq!(error.field, "memory_bytes");
    assert_eq!(ctx.used_bytes(), 0);
}

const EMPTY_DEFAULTS: &str = "#default,_result,,,,,,,,,,,,,\r\n";

#[test]
fn flux_default_revision_is_not_visible_before_publication() {
    let header = FLUX_HEADER.replace(
        EMPTY_DEFAULTS,
        "#default,_result,,,,,,,,,,1735689720000,,,\r\n",
    );
    let page = format!("{header}{FLUX_ROW}");
    let signals = [Signal::new("value", "kg")];
    let mut req = request(&signals);
    let ctx = RunContext::new(4096, None);
    let freeze = |req: &Scan<'_>| {
        Protocol::Flux
            .decode("plant", req, 1, page.as_bytes(), &ctx)
            .unwrap()
    };
    req.visible_at = START;
    assert!(freeze(&req).rows().is_empty());
    req.visible_at = START + 120_000;
    let published = freeze(&req);
    assert_eq!(published.rows()[0].revised_at, Some(START + 120_000));
    assert_eq!(published.rows()[0].reading(0), Reading::Valid(10.));
}

#[test]
fn flux_resolves_defaults_per_column_and_resets_them_at_the_next_header() {
    let header = FLUX_HEADER.replace(
        EMPTY_DEFAULTS,
        "#default,_result,,2025-01-01T08:01:00+08:00,kiln,run,value,kg,7,1,1735689660000,1735689720000,false,12.5,9\r\n",
    );
    let inherited = ",,0,,,,,,,,,,,,\r\n";
    let explicit = FLUX_ROW.replace(",,true", ",1735689600000,true");
    let missing = ",,2,2025-01-01T00:02:00Z,kiln,run,value,kg,8,0,1735689720000,,true,,10\r\n";
    let signals = [Signal::new("value", "kg")];
    let req = request(&signals);
    let ctx = RunContext::new(4096, None);
    for next in [
        FLUX_HEADER.to_owned(),
        FLUX_HEADER.replace(EMPTY_DEFAULTS, ""),
    ] {
        let page = format!("{header}{inherited}{explicit}\r\n{next}{missing}");
        let snapshot = Protocol::Flux
            .decode("plant", &req, 3, page.as_bytes(), &ctx)
            .unwrap();
        let [first, second, third] = snapshot.rows() else {
            panic!("应有三条不同的修订")
        };
        assert_eq!(
            (first.sample_at, first.available_at, first.revised_at),
            (START, START, Some(START))
        );
        assert_eq!(
            (first.sample_id, first.revision_id, first.source_row),
            (1, 0, 1)
        );
        assert_eq!(first.reading(0), Reading::Valid(10.));
        assert_eq!(
            (second.sample_at, second.available_at),
            (START + 60_000, START + 60_000)
        );
        assert_eq!(second.revised_at, Some(START + 120_000));
        assert_eq!(
            (second.sample_id, second.revision_id, second.source_row),
            (7, 1, 9)
        );
        assert_eq!(second.reading(0), Reading::BadQuality);
        assert_eq!(second.values[0], Some(12.5));
        assert_eq!(third.revised_at, None);
        assert_eq!(third.reading(0), Reading::Missing);
    }
}

#[test]
fn flux_defaults_follow_pivoted_columns_even_when_optional_fields_are_absent() {
    let page = concat!(
        "#group,false,false,true,true,true,true,true,true,true,false,false,false,false\r\n",
        "#datatype,string,long,string,string,string,string,string,string,string,dateTime:RFC3339,long,long,boolean\r\n",
        "#default,_result,,its_history,kg,value,run,kiln,0,1,2025-01-01T00:00:00Z,1,1735689600000,true\r\n",
        ",result,table,_measurement,unit,signal,segment,entity,revision_id,sample_id,_time,source_row,available_at,quality\r\n",
        ",,0,,,,,,,,,,,\r\n",
    );
    let signals = [Signal::new("value", "kg")];
    let ctx = RunContext::new(4096, None);
    let snapshot = Protocol::Flux
        .decode("plant", &request(&signals), 1, page.as_bytes(), &ctx)
        .unwrap();
    let row = &snapshot.rows()[0];
    assert_eq!((row.sample_id, row.revision_id, row.source_row), (1, 0, 1));
    assert_eq!(row.sample_at, START);
    assert_eq!(row.revised_at, None);
    assert_eq!(row.reading(0), Reading::Missing);
}

#[test]
fn flux_rejects_invalid_defaults_and_never_replaces_nonempty_errors() {
    let defaults = "#default,_result,,2025-01-01T00:00:00Z,kiln,run,value,kg,1,0,1735689600000,1735689720000,true,10,1\r\n";
    let signals = [Signal::new("value", "kg")];
    let req = request(&signals);
    let ctx = RunContext::new(4096, None);
    let reject = |header: &str, row: &str| {
        let page = format!("{header}{row}");
        let err = Protocol::Flux
            .decode("plant", &req, 1, page.as_bytes(), &ctx)
            .unwrap_err();
        assert_eq!(err.code, "invalid_response");
        assert_eq!(ctx.used_bytes(), 0);
    };
    for (valid, invalid) in [
        ("00:00:00Z", "00:00:00"),
        ("kiln", "other"),
        ("kg,1", "kg,bad"),
        ("1735689600000", "bad"),
        ("1735689720000", "bad"),
        ("true", "bad"),
        (",10,", ",NaN,"),
        (",1\r\n", ",-1\r\n"),
    ] {
        let header = FLUX_HEADER.replace(EMPTY_DEFAULTS, &defaults.replace(valid, invalid));
        reject(&header, ",,0,,,,,,,,,,,,\r\n");
    }
    let header = FLUX_HEADER.replace(EMPTY_DEFAULTS, defaults);
    reject(&header, &FLUX_ROW.replace("true", "bad"));
    reject(&header, &FLUX_ROW.replace("kiln", "other"));
    reject(&header.replace(",10,1\r\n", ",10\r\n"), FLUX_ROW);
    reject(&header.replace(defaults, &defaults.repeat(2)), FLUX_ROW);
}

#[test]
fn flux_distinguishes_empty_results_from_unfinished_annotations() {
    let signals = [Signal::new("value", "kg")];
    let req = request(&signals);
    let ctx = RunContext::new(4096, None);
    let decode = |page: &[u8]| Protocol::Flux.decode("plant", &req, 0, page, &ctx);
    assert!(decode(b"\r\n").unwrap().rows().is_empty());
    assert_eq!(
        decode(EMPTY_DEFAULTS.as_bytes()).unwrap_err().code,
        "truncated"
    );
}

#[test]
fn flux_default_field_cannot_exceed_a_small_request_budget() {
    let header = FLUX_HEADER.replace("_result", &"x".repeat(32 * 1024));
    assert_decode_over_budget(
        Protocol::Flux,
        &format!("{header}{FLUX_ROW}"),
        4096,
        64 * 1024,
    );
}

#[test]
fn flux_default_field_cannot_exceed_the_decode_budget() {
    let header = FLUX_HEADER.replace("_result", &"x".repeat(64 * 1024));
    assert_decode_over_budget(
        Protocol::Flux,
        &format!("{header}{FLUX_ROW}"),
        32 * 1024,
        128 * 1024,
    );
}

#[test]
fn flux_charges_indexes_even_for_empty_annotation_fields() {
    let header = FLUX_HEADER.replace("_result", &",".repeat(4096));
    assert_decode_over_budget(
        Protocol::Flux,
        &format!("{header}{FLUX_ROW}"),
        32 * 1024,
        64 * 1024,
    );
}

#[test]
fn flux_charges_unknown_multiline_columns_and_retained_annotations() {
    let header = FLUX_HEADER
        .replace("false\r\n", "false,false\r\n")
        .replace(",\r\n", ",,\r\n")
        .replace("double,long\r\n", "double,long,string\r\n")
        .replace("source_row\r\n", "source_row,unknown\r\n");
    let page = format!(
        "{}{},\"{}\"\r\n",
        header,
        FLUX_ROW.trim_end(),
        "a,\"\"b\r\n".repeat(1024)
    );
    assert_decode_over_budget(Protocol::Flux, &page, 10 * 1024, 64 * 1024);
}

#[test]
fn sql_charges_scratch_for_escaped_column_names() {
    let key = r"a\n".repeat(4096);
    let page = format!(
        r#"{{"entity":"kiln","segment":"run","signal":"value","unit":"kg","sample_id":"1","revision_id":"0","time":"2025-01-01T00:00:00Z","available_at":1735689600000,"quality":true,"value":10,"source_row":1,"{key}":0}}"#
    );
    assert_decode_over_budget(Protocol::Sql, &page, 16 * 1024, 64 * 1024);

    let signals = [Signal::new("value", "kg")];
    let mut req = request(&signals);
    req.page_bytes = 64 * 1024;
    let ctx = RunContext::new(2048, None);
    let small = page.replace(&key, r"a\n");
    let snapshot = Protocol::Sql
        .decode("plant", &req, 1, small.as_bytes(), &ctx)
        .unwrap();
    assert_eq!(snapshot.rows()[0].reading(0), Reading::Valid(10.));
    assert!(ctx.peak_bytes() > ctx.used_bytes() + small.len());
    drop(snapshot);
    assert_eq!(ctx.used_bytes(), 0);
}

#[test]
fn sql_bounds_temporary_diagnostics_for_escaped_invalid_values() {
    // 类型错误会先把不可见字符转成可打印的转义，再由适配器丢弃原文。
    let page = format!(r#"{{"quality":"\n{}"}}"#, "\u{200b}".repeat(700));
    assert_decode_over_budget(Protocol::Sql, &page, 8192, 64 * 1024);
}

#[test]
fn flux_releases_page_and_decoder_before_returning_the_snapshot() {
    let signals = [Signal::new("value", "kg")];
    let mut req = request(&signals);
    req.page_bytes = 64 * 1024;
    let ctx = RunContext::new(4096, None);
    let page = format!("{FLUX_HEADER}{FLUX_ROW}");
    let snapshot = Protocol::Flux
        .decode("plant", &req, 1, page.as_bytes(), &ctx)
        .unwrap();
    assert_eq!(snapshot.rows()[0].reading(0), Reading::Valid(10.));
    assert!(ctx.used_bytes() > 0);
    assert!(ctx.peak_bytes() > ctx.used_bytes() + page.len());
    drop(snapshot);
    assert_eq!(ctx.used_bytes(), 0);
}

#[test]
fn flux_transport_charges_one_page_and_reuses_record_space() {
    let signals = [Signal::new("value", "kg")];
    let req = request(&signals);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let db = Influx::new("plant", &url, SERVICES[0].0, "test").unwrap();
    let history = db.history(Protocol::Flux, 1).unwrap();
    let ctx = RunContext::new(req.page_bytes + 4096, None);
    let scan = |page: &str| {
        std::thread::scope(|scope| {
            let client = scope.spawn(|| history.scan(&req, &ctx));
            let (mut socket, _) = receive(&listener);
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{page}",
                page.len()
            )
            .unwrap();
            client.join().unwrap()
        })
    };
    let page = format!("{}{FLUX_HEADER}{FLUX_ROW}", "#group,false\r\n".repeat(500));
    let snapshot = scan(&page).unwrap();
    assert_eq!(snapshot.rows()[0].reading(0), Reading::Valid(10.));
    assert!(ctx.used_bytes() < req.page_bytes);
    drop(snapshot);
    assert_eq!(ctx.used_bytes(), 0);

    // 原始页尚未释放时，一条大注释仍须单独有解码空间。
    let header = FLUX_HEADER.replace("_result", &"x".repeat(6144));
    let error = scan(&format!("{header}{FLUX_ROW}")).unwrap_err();
    assert_eq!(error.code, "resource_exhausted");
    assert_eq!(error.field, "memory_bytes");
    assert_eq!(ctx.used_bytes(), 0);
}

#[test]
fn flux_tables_keep_distinct_revisions_and_reject_partial_or_mistyped_data() {
    let ctx = RunContext::new(1 << 20, None);
    let signals = [Signal::new("value", "kg")];
    let req = request(&signals);
    let header = FLUX_HEADER;
    let first = FLUX_ROW;
    let last =
        ",,1,2025-01-01T00:00:00Z,kiln,run,value,kg,1,1,1735689720000,1735689720000,false,11,2\r\n";
    let page = format!("{header}{first}{first}\r\n{header}{last}");
    let decode = |text: &str| Protocol::Flux.decode("plant", &req, 2, text.as_bytes(), &ctx);
    let result = decode(&page).unwrap();
    assert_eq!(result.rows().len(), 2);
    assert_eq!(
        result.visible(START, START).unwrap().reading(0),
        Reading::Valid(10.)
    );
    assert_eq!(
        result.visible(START, START + 120_000).unwrap().reading(0),
        Reading::BadQuality
    );
    assert_eq!(
        decode(page.trim_end_matches(last)).unwrap_err().code,
        "truncated"
    );
    assert_eq!(
        decode(&page.replace("00:00:00Z", "00:00:00"))
            .unwrap_err()
            .code,
        "invalid_response"
    );
    assert_eq!(
        decode(&page.replace("double", "string")).unwrap_err().code,
        "invalid_response"
    );
    assert_eq!(
        decode(&page.replacen(",10,1", ",12,1", 1))
            .unwrap_err()
            .code,
        "revision_conflict"
    );
}
