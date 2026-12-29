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

fn one_signal(projection: &[Signal], page_bytes: usize) -> Scan<'_> {
    Scan {
        entity: "kiln",
        segment: "run",
        projection,
        utc_offset_minutes: 0,
        samples: 0..1000,
        visible_at: 1000,
        version: None,
        page_bytes,
    }
}

#[test]
fn csv_wide_header_needs_workspace_even_for_one_projected_signal() {
    let path = std::env::temp_dir().join(format!("its-wide-{}.csv", std::process::id()));
    let source = FileSource::new("sensor", &path, Format::Csv).unwrap();
    let projection = [Signal::new("a", "m")];
    let request = one_signal(&projection, 8192);
    let mut header =
        String::from("sample_id,revision_id,sample_at,available_at,revised_at,quality,a");
    for i in 0..1000 {
        header.push_str(&format!(",c{i}"));
    }
    let row = "0,0,1970-01-01T00:00:00Z,1970-01-01T00:00:00Z,,true,12";
    std::fs::write(&path, format!("{header}\n{row}{}\n", ",".repeat(1000))).unwrap();
    let small = RunContext::new(10 * 1024, None);
    assert_eq!(
        source.scan(&request, &small).unwrap_err().code,
        "resource_exhausted"
    );
    assert_eq!(small.used_bytes(), 0);
    // 能容纳读缓存和普通窄表，也不能把未投影字段的结构开销算作零。
    let medium = RunContext::new(64 * 1024, None);
    assert_eq!(
        source.scan(&request, &medium).unwrap_err().code,
        "resource_exhausted"
    );
    let ctx = RunContext::new(2 << 20, None);
    let data = source.scan(&request, &ctx).unwrap();
    assert_eq!(data.rows()[0].reading(0), Reading::Valid(12.));
    drop(data);
    assert_eq!(ctx.used_bytes(), 0);
    let narrow = "sample_id,revision_id,sample_at,available_at,revised_at,quality,a";
    std::fs::write(&path, format!("{narrow}\n{row}\n")).unwrap();
    assert_eq!(
        source.scan(&request, &medium).unwrap().rows()[0].reading(0),
        Reading::Valid(12.)
    );
    std::fs::remove_file(path).unwrap();
}

#[test]
fn csv_decode_reports_batch_resume_position_without_raw_values() {
    let path = std::env::temp_dir().join(format!("private-its-read-{}.csv", std::process::id()));
    let source = FileSource::new("sensor", &path, Format::Csv).unwrap();
    let projection = [Signal::new("a", "m")];
    let request = one_signal(&projection, 256);
    let header = "sample_id,revision_id,sample_at,available_at,revised_at,quality,a,note";
    let row = "0,0,1970-01-01T00:00:00Z,1970-01-01T00:00:00Z,,true";
    std::fs::write(
        &path,
        format!("{header}\n{row},1,\"a\nb\"\n{row},private-value,x\n"),
    )
    .unwrap();
    let ctx = RunContext::new(1 << 20, None);
    let err = source.scan(&request, &ctx).unwrap_err();
    assert_eq!(err.code, "decode_failed");
    assert_eq!(err.origin, "sensor");
    assert!(err.reason.contains("ParseError"), "{err}");
    assert!(err.reason.contains("batch=2"), "{err}");
    assert!(err.reason.contains("source_row=2"), "{err}");
    assert!(!format!("{err:?}").contains("private"));
    assert_eq!(ctx.used_bytes(), 0);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn revision_order_requires_a_later_publication_even_in_reverse_file_order() {
    let path = std::env::temp_dir().join(format!("its-revision-{}.csv", std::process::id()));
    let source = FileSource::new("sensor", &path, Format::Csv).unwrap();
    let projection = [Signal::new("a", "m")];
    let request = one_signal(&projection, 256);
    let ctx = RunContext::new(1 << 20, None);
    let header = "sample_id,revision_id,sample_at,available_at,revised_at,quality,a";
    let sample = "1970-01-01T00:00:00Z";
    let first = "1970-01-01T00:00:00.100Z";
    let later = "1970-01-01T00:00:00.200Z";
    let scan = |available: &str, revised: &str| {
        std::fs::write(
            &path,
            format!(
                "{header}\n0,3,{sample},{available},{revised},true,2\n0,1,{sample},{first},,true,1\n"
            ),
        )
        .unwrap();
        source.scan(&request, &ctx)
    };
    for (available, revised) in [(first, ""), (first, first), (sample, "")] {
        assert_eq!(
            scan(available, revised).unwrap_err().code,
            "revision_conflict"
        );
        assert_eq!(ctx.used_bytes(), 0);
    }
    for (available, revised) in [(first, later), (later, "")] {
        let snapshot = scan(available, revised).unwrap();
        assert_eq!(snapshot.visible(0, 199).unwrap().revision_id, 1);
        assert_eq!(snapshot.visible(0, 200).unwrap().revision_id, 3);
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn parquet_reserves_footer_before_decoding_metadata() {
    let path = std::env::temp_dir().join(format!("its-footer-{}.parquet", std::process::id()));
    let source = FileSource::new("sensor", &path, Format::Parquet).unwrap();
    let projection = [Signal::new("a", "m")];
    let request = one_signal(&projection, 256);
    let mut bytes = b"PAR1".to_vec();
    bytes.extend([0; 32768]);
    bytes.extend(32768_u32.to_le_bytes());
    bytes.extend(b"PAR1");
    std::fs::write(&path, bytes).unwrap();
    let ctx = RunContext::new(16384, None);
    assert_eq!(
        source.scan(&request, &ctx).unwrap_err().code,
        "resource_exhausted"
    );
    assert_eq!(ctx.used_bytes(), 0);
    let enough = RunContext::new(16 << 20, None);
    let error = source.scan(&request, &enough).unwrap_err();
    assert_eq!(error.code, "invalid_schema");
    assert!(error.reason.contains("ParquetError::"), "{error}");
    assert!(error.reason.contains("batch=0, source_row=1"), "{error}");
    assert_eq!(enough.used_bytes(), 0);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn parquet_only_charges_projected_column_pages_before_reading_a_single_row() {
    use arrow_array::{
        ArrayRef, BooleanArray, Float64Array, RecordBatch, TimestampMillisecondArray, UInt64Array,
    };
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;
    let path = std::env::temp_dir().join(format!("its-pages-{}.parquet", std::process::id()));
    let source = FileSource::new("sensor", &path, Format::Parquet).unwrap();
    let n = 131072;
    let id = Arc::new(UInt64Array::from(vec![0; n]));
    let time = Arc::new(TimestampMillisecondArray::from(vec![0; n]).with_timezone("UTC"));
    let columns: Vec<(&str, ArrayRef)> = vec![
        ("sample_id", id.clone()),
        ("revision_id", id),
        ("sample_at", time.clone()),
        ("available_at", time.clone()),
        ("revised_at", time),
        ("quality", Arc::new(BooleanArray::from(vec![true; n]))),
        ("a", Arc::new(Float64Array::from(vec![1.; n]))),
        (
            "wide",
            Arc::new(Float64Array::from_iter_values((0..n).map(|i| i as f64))),
        ),
    ];
    let batch = RecordBatch::try_from_iter(columns).unwrap();
    let mut writer =
        ArrowWriter::try_new(std::fs::File::create(&path).unwrap(), batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let ctx = RunContext::new(512 * 1024, None);
    let scan = |name: &str| {
        let projection = [Signal::new(name, "m")];
        let mut request = one_signal(&projection, 8192);
        request.samples = 1..2;
        source.scan(&request, &ctx)
    };
    assert_eq!(scan("wide").unwrap_err().code, "resource_exhausted");
    assert_eq!(ctx.used_bytes(), 0);
    assert!(scan("a").unwrap().rows().is_empty());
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
