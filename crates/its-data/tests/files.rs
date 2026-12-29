#![cfg(feature = "files")]

use its_core::RunContext;
use its_data::files::{FileSource, Format};
use its_data::{Access, Capability, HistorySource, Reading, Scan, Signal, Source};

#[test]
fn read_only_rejects_subscription_and_write_before_opening() {
    let source = FileSource::new("plant", "private-password.csv", Format::Csv).unwrap();
    let context = RunContext::new(1024, None);
    assert_eq!(source.access(), Access::READ_ONLY);
    source.require(Capability::Read, &context).unwrap();
    for (op, name) in [
        (Capability::Subscribe, "subscribe"),
        (Capability::Write, "write"),
    ] {
        let error = source.require(op, &context).unwrap_err();
        assert_eq!(error.code, "unsupported_capability");
        assert_eq!(error.field, name);
        assert_eq!(error.origin, "plant");
        assert!(!format!("{error:?}").contains("private"));
    }
}

#[test]
fn csv_version_and_revision_are_independent_boundaries() {
    let path = std::env::temp_dir().join(format!("its-read-{}.csv", std::process::id()));
    let header = "sample_id,revision_id,sample_at,available_at,revised_at,quality,unused,a,b\n";
    let csv = format!(
        "{header}1,1,2024123124,2025-01-01T08:01:00+08:00,2025-01-01T08:02:00+08:00,false,X,1,1\n\
        1,0,2024123124,2025-01-01T00:00:00+08:00,,true,\"text\nline\",0,\n\
        1,0,2024123124,2025-01-01T00:00:00+08:00,,true,X,0,\n\
        2,0,2025010101,2025010101,,true,X,NaN,9\n"
    );
    std::fs::write(&path, &csv).unwrap();
    let src = FileSource::new("feed", &path, Format::Csv).unwrap();
    let ctx = RunContext::new(1 << 20, None);
    let t = 1_735_660_800_000;
    let projection = [Signal::new("b", "kg"), Signal::new("a", "m")];
    let mut req = Scan {
        entity: "kiln",
        segment: "run",
        projection: &projection,
        utc_offset_minutes: 480,
        samples: t..t + 7_200_000,
        visible_at: i64::MAX,
        version: None,
        page_bytes: 512,
    };
    let snapshot = src.scan(&req, &ctx).unwrap();
    assert_eq!(snapshot.rows().len(), 3);
    assert_eq!(snapshot.visible(t, t).unwrap().reading(0), Reading::Missing);
    assert_eq!(
        snapshot.visible(t, t).unwrap().reading(1),
        Reading::Valid(0.)
    );
    assert_eq!(snapshot.visible(t, t + 28_900_000).unwrap().revision_id, 0);
    assert_eq!(
        snapshot.visible(t, t + 28_920_000).unwrap().reading(0),
        Reading::BadQuality
    );
    assert_eq!(
        snapshot
            .visible(t + 3_600_000, i64::MAX)
            .unwrap()
            .reading(1),
        Reading::NonFinite
    );
    req.version = Some(snapshot.version());
    drop(snapshot);
    req.visible_at = t + 28_900_000;
    let earlier = src.scan(&req, &ctx).unwrap();
    assert_eq!(earlier.visible(t, i64::MAX).unwrap().revision_id, 0);
    drop(earlier);
    req.visible_at = i64::MAX;
    assert_eq!(ctx.used_bytes(), 0);
    std::fs::write(&path, csv.replace("X,0,", "X,9,")).unwrap();
    assert_eq!(src.scan(&req, &ctx).unwrap_err().code, "version_changed");
    req.version = None;
    assert_eq!(src.scan(&req, &ctx).unwrap_err().code, "revision_conflict");
    std::fs::write(&path, csv.replace("2024123124", "2024023024")).unwrap();
    assert_eq!(src.scan(&req, &ctx).unwrap_err().code, "invalid_time");
    assert_eq!(ctx.used_bytes(), 0);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn quoted_text_in_unprojected_column_cannot_bypass_page_budget() {
    let path = std::env::temp_dir().join(format!("its-page-{}.csv", std::process::id()));
    let source = FileSource::new("sensor", &path, Format::Csv).unwrap();
    let ctx = RunContext::new(1024 * 1024, None);
    let request = Scan {
        entity: "kiln",
        segment: "run",
        projection: &[Signal::new("a", "m")],
        utc_offset_minutes: 0,
        samples: 0..1000,
        visible_at: 1000,
        version: None,
        page_bytes: 256,
    };
    let csv = |text: &str| {
        format!(
            "sample_id,revision_id,sample_at,available_at,revised_at,quality,a,note\n0,0,1970-01-01T00:00:00Z,1970-01-01T00:00:00Z,,true,1,\"{text}\"\n"
        )
    };
    std::fs::write(&path, csv(&"text\n\"\"".repeat(2000))).unwrap();
    assert_eq!(
        source.scan(&request, &ctx).unwrap_err().code,
        "page_too_large"
    );
    assert_eq!(ctx.used_bytes(), 0);
    std::fs::write(&path, csv("first\nsecond")).unwrap();
    assert_eq!(source.scan(&request, &ctx).unwrap().rows().len(), 1);
    ctx.cancel();
    assert_eq!(source.scan(&request, &ctx).unwrap_err().code, "cancelled");
    std::fs::remove_file(path).unwrap();
}
