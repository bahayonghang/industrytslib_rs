#![cfg(feature = "influx")]

use its_core::RunContext;
use its_data::influx::{Deployment, Influx, Protocol};
use its_data::{Reading, Scan, Signal};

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
        let err = protocol.write_error("plant", status, body);
        assert_eq!(err.code, "partial_write");
        assert!(err.reason.contains(evidence));
        assert!(!format!("{err:?}").contains("private"));
        assert_eq!(
            protocol.write_error("plant", 401, body).code,
            "authentication"
        );
        assert_eq!(
            protocol.write_error("plant", 503, body).code,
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
}

#[test]
fn flux_tables_keep_distinct_revisions_and_reject_partial_or_mistyped_data() {
    let ctx = RunContext::new(1 << 20, None);
    let signals = [Signal::new("value", "kg")];
    let req = request(&signals);
    let header = concat!(
        "#group,false,false,false,true,true,true,true,true,true,false,false,false,false,false\r\n",
        "#datatype,string,long,dateTime:RFC3339,string,string,string,string,string,string,long,long,boolean,double,long\r\n",
        "#default,_result,,,,,,,,,,,,,\r\n",
        ",result,table,_time,entity,segment,signal,unit,sample_id,revision_id,available_at,revised_at,quality,value,source_row\r\n",
    );
    let first = ",,0,2025-01-01T08:00:00+08:00,kiln,run,value,kg,1,0,1735689600000,,true,10,1\r\n";
    let last =
        ",,1,2025-01-01T00:00:00Z,kiln,run,value,kg,1,1,1735689720000,1735689720000,false,11,2\r\n";
    let page = format!("{header}{first}{first}\r\n{header}{last}");
    let decode = |text: &str| Protocol::Flux.decode("plant", &req, 3, text.as_bytes(), &ctx);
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
