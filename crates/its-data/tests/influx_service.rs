#![cfg(feature = "influx")]

use chrono::DateTime;
use its_core::RunContext;
use its_data::influx::{Deployment, Influx, Protocol};
use its_data::{
    Capability, HistorySource, Observation, Reading, Scan, Signal, Snapshot, SnapshotBuilder,
    Source,
};
use std::env;

const START: i64 = 1_735_689_600_000;
const END: i64 = START + 300_000;
const V2: Deployment<'static> = Deployment::V2 {
    org: "its",
    bucket: "history",
};
const V3: Deployment<'static> = Deployment::V3 {
    database: "history",
};

fn request(signals: &[Signal]) -> Scan<'_> {
    Scan {
        entity: "kiln",
        segment: "run",
        projection: signals,
        utc_offset_minutes: 480,
        samples: START..END,
        visible_at: END,
        version: None,
        page_bytes: 64 * 1024,
    }
}

fn fixture(req: &Scan<'_>, ctx: &RunContext) -> Snapshot {
    let mut csv = csv::Reader::from_reader(&include_bytes!("fixtures/revisions.csv")[..]);
    let mut data = SnapshotBuilder::new("fixture", req, [0; 32], ctx).unwrap();
    let ms = |s: &str| DateTime::parse_from_rfc3339(s).unwrap().timestamp_millis();
    for (index, row) in csv.records().enumerate() {
        let r = row.unwrap();
        data.push(Observation {
            sample_id: r[0].parse().unwrap(),
            revision_id: r[1].parse().unwrap(),
            sample_at: ms(&r[2]),
            available_at: ms(&r[3]),
            revised_at: (!r[4].is_empty()).then(|| ms(&r[4])),
            quality: r[5].parse().unwrap(),
            values: Box::new([(!r[6].is_empty()).then(|| r[6].parse().unwrap())]),
            source_row: index as u64 + 1,
        })
        .unwrap();
    }
    data.finish().unwrap()
}

fn client(service: Deployment<'static>, authorized: bool) -> Influx<'static> {
    let prefix = match service {
        Deployment::V2 { .. } => "ITS_INFLUX2",
        Deployment::V3 { .. } => "ITS_INFLUX3",
    };
    let url = env::var(format!("{prefix}_URL")).unwrap();
    let mut token = env::var(format!("{prefix}_TOKEN")).unwrap();
    if !authorized {
        // 保持厂商令牌的前缀、编码和长度，只改变内容。
        let replacement = if token.as_bytes()[12] == b'a' {
            "b"
        } else {
            "a"
        };
        token.replace_range(12..13, replacement);
    }
    Influx::new("plant", &url, service, &token).unwrap()
}

fn check_service(service: Deployment<'static>, protocol: Protocol, other: Protocol) {
    let ctx = RunContext::new(1 << 20, None);
    let signals = [Signal::new("value", "kg")];
    let req = request(&signals);
    let expected = fixture(&req, &ctx);
    let db = client(service, true);
    let rows = expected.rows();
    let history = db.history(protocol, rows.len()).unwrap();
    assert_eq!(
        db.history(other, rows.len()).err().unwrap().code,
        "unsupported_capability"
    );
    assert_eq!(
        history
            .require(Capability::Subscribe, &ctx)
            .unwrap_err()
            .code,
        "unsupported_capability"
    );
    for page in rows.chunks(2) {
        db.write(&req, page, &ctx).unwrap();
    }
    // 完全相同的 LP 重放一次。工况、单位和右端点各放一个干扰点。
    db.write(&req, &rows[..2], &ctx).unwrap();
    let mut other_segment = request(&signals);
    other_segment.segment = "other";
    let first = rows[0].clone();
    let mut conflict = first.clone();
    conflict.values[0] = None;
    assert_eq!(
        db.write(&other_segment, &[first.clone(), conflict.clone()], &ctx)
            .unwrap_err()
            .code,
        "revision_conflict"
    );
    db.write(&other_segment, &[first.clone(), first], &ctx)
        .unwrap();
    let single = db.history(protocol, 1).unwrap();
    let previous = single.scan(&other_segment, &ctx).unwrap();
    assert_eq!(previous.rows()[0].reading(0), Reading::Valid(10.));
    // 第二批省略 value：同点覆盖会保留上批的旧值，必须能读出冲突。
    db.write(&other_segment, &[conflict], &ctx).unwrap();
    assert_eq!(
        single.scan(&other_segment, &ctx).unwrap_err().code,
        "revision_conflict"
    );
    // 写入和读取都必须保持相邻 f64 不同。分批发送，不能只验证客户端批内检查。
    for (segment, left, right) in [
        ("adjacent_a", 0.1, 0.09999999999999999),
        ("adjacent_b", 1.0000000000000007, 1.0000000000000009),
    ] {
        let mut nearby = request(&signals);
        nearby.segment = segment;
        let mut point = rows[0].clone();
        point.values[0] = Some(left);
        db.write(&nearby, std::slice::from_ref(&point), &ctx)
            .unwrap();
        assert_eq!(
            single.scan(&nearby, &ctx).unwrap().rows()[0].values[0],
            Some(left)
        );
        point.values[0] = Some(right);
        db.write(&nearby, &[point], &ctx).unwrap();
        assert_eq!(
            single.scan(&nearby, &ctx).unwrap_err().code,
            "revision_conflict"
        );
    }
    db.write(&request(&[Signal::new("value", "g")]), &rows[..1], &ctx)
        .unwrap();
    let outside =
        "its_history,entity=kiln,segment=run,signal=value,unit=kg,sample_id=7,revision_id=0";
    let valid = format!("{outside} available_at={END}i,source_row=9i,quality=true,value=15 {END}");
    let bad = format!("{outside} value=\"wrong-type\" {}", END + 1000);
    let failure = db.write_lp(format!("{valid}\n{bad}"), &ctx).unwrap_err();
    assert_eq!(failure.code, "partial_write", "{failure}");
    assert!(!failure.reason.contains("wrong-type"));
    let mut end = request(&signals);
    end.samples = END..END + 2000;
    let confirmed = db.history(protocol, 1).unwrap().scan(&end, &ctx).unwrap();
    assert_eq!(confirmed.rows()[0].reading(0), Reading::Valid(15.));

    let actual = history.scan(&req, &ctx).unwrap();
    assert_eq!(actual.utc_offset_minutes(), 480);
    assert_eq!(actual.rows().len(), rows.len());
    assert_eq!(actual.signals(), &signals);
    for (got, want) in actual.rows().iter().zip(rows) {
        assert_eq!(got.sample_at, want.sample_at);
        assert_eq!(got.sample_id, want.sample_id);
        assert_eq!(got.revision_id, want.revision_id);
        assert_eq!(got.available_at, want.available_at);
        assert_eq!(got.revised_at, want.revised_at);
        assert_eq!(got.quality, want.quality);
        assert_eq!(got.source_row, want.source_row);
        assert_eq!(got.values, want.values);
    }
    let mut earlier = request(&signals);
    earlier.visible_at = START + 120_000;
    earlier.samples.start = START + 60_000;
    let earlier = db
        .history(protocol, 7)
        .unwrap()
        .scan(&earlier, &ctx)
        .unwrap();
    assert_eq!(earlier.rows().len(), 3);
    assert_eq!(earlier.rows()[0].reading(0), Reading::Valid(11.));
    assert_eq!(earlier.rows()[1].reading(0), Reading::Missing);
    assert_eq!(earlier.rows()[2].reading(0), Reading::Valid(12.));
    let cut = db.history(protocol, rows.len() + 1).unwrap();
    assert_eq!(cut.scan(&req, &ctx).unwrap_err().code, "truncated");

    let denied = client(service, false);
    let err = denied
        .history(protocol, 8)
        .unwrap()
        .scan(&req, &ctx)
        .unwrap_err();
    assert_eq!(err.code, "authentication");
    assert!(err.reason.contains("attempts=1"));
    assert_eq!(
        denied.write_lp(valid, &ctx).unwrap_err().code,
        "authentication"
    );
}

#[test]
#[ignore = "由 ci/influx.sh 创建隔离的 InfluxDB 2.7.12"]
fn influx2_flux_history() {
    check_service(V2, Protocol::Flux, Protocol::Sql);
}

#[test]
#[ignore = "由 ci/influx.sh 创建隔离的 InfluxDB 3.5.0 Core"]
fn influx3_sql_history() {
    check_service(V3, Protocol::Sql, Protocol::Flux);
}

#[test]
#[ignore = "由 ci/influx.sh 停止两台已实测的服务后执行"]
fn disconnected_read_retries_once_but_never_replays_write() {
    let ctx = RunContext::new(1 << 20, None);
    let signals = [Signal::new("value", "kg")];
    let req = request(&signals);
    for (service, protocol) in [(V2, Protocol::Flux), (V3, Protocol::Sql)] {
        let db = client(service, true);
        let err = db
            .history(protocol, 8)
            .unwrap()
            .scan(&req, &ctx)
            .unwrap_err();
        assert_eq!(err.code, "transport");
        assert!(err.reason.contains("attempts=2"));
        let err = db
            .write_lp("its_history value=1 1".into(), &ctx)
            .unwrap_err();
        assert_eq!(err.code, "write_unknown");
        assert!(err.reason.contains("attempts=1"));
    }
}
