#![cfg(feature = "files")]

use its_core::RunContext;
use its_data::files::{FileSource, Format};
use its_data::live::{LiveSource, Subscribe};
use its_data::{HistorySource, Reading, Scan, Signal, Snapshot};
use std::path::PathBuf;

const START: i64 = 1_735_689_600_000;
const MIN: i64 = 60_000;

fn fixture(ctx: &RunContext) -> Snapshot {
    FileSource::new("feed", "tests/fixtures/revisions.csv", Format::Csv)
        .unwrap()
        .scan(
            &Scan {
                entity: "kiln",
                segment: "run",
                projection: &[Signal::new("value", "kg")],
                utc_offset_minutes: 0,
                samples: START..START + 5 * MIN,
                visible_at: START + 5 * MIN,
                version: None,
                page_bytes: 352,
            },
            ctx,
        )
        .unwrap()
}

fn request(data: &Snapshot) -> Subscribe<'_> {
    Subscribe {
        partition: "lab",
        entity: data.entity(),
        segment: data.segment(),
        projection: data.signals(),
        start_ms: START,
        retention_ms: 3 * MIN,
        lateness_ms: MIN,
        max_requests: 2,
        max_bytes: 1024,
    }
}

struct Store(PathBuf);

impl Store {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("its-live-{}-{name}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn restart_replays_only_unconfirmed_changes_including_old_sample_revisions() {
    let store = Store::new("restart");
    let path = store.0.join("lab");
    let ctx = RunContext::new(1 << 20, None);
    let data = fixture(&ctx);
    let feed = LiveSource::new("feed", data.version());
    for reserved in ["lab.lock", "lab.LOCK"] {
        let collision = store.0.join(reserved);
        assert!(matches!(
            feed.subscribe(request(&data), &collision, &ctx),
            Err(e) if e.code == "invalid_checkpoint"
        ));
        assert!(!collision.with_added_extension("lock").exists());
    }
    let first = &data.rows()[..2];
    let revision = &data.rows()[2..3];
    // 另一个分区可以在同一目录使用带后缀的位点名。
    let sibling = path.with_added_extension("pending");
    std::fs::write(&sibling, b"neighbor").unwrap();
    let mut stream = feed.subscribe(request(&data), &path, &ctx).unwrap();
    stream.stage(1, START + MIN, first).unwrap();
    let ack = stream.commit().unwrap();
    assert_eq!((ack.offset, ack.watermark), (1, START + MIN));
    assert_eq!(std::fs::read(&sibling).unwrap(), b"neighbor");
    stream.stage(2, START + 3 * MIN, revision).unwrap();
    // Windows 进程可能暂时持有不共享删除权的文件句柄。替换失败不能推进位点。
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        let _reader = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(3)
            .open(&path)
            .unwrap();
        assert_eq!(stream.commit().unwrap_err().code, "checkpoint_io");
        assert_eq!(stream.committed(), Some(ack));
    }
    drop(stream);

    let reopened = LiveSource::new("feed", data.version());
    let mut stream = reopened.subscribe(request(&data), &path, &ctx).unwrap();
    assert_eq!(stream.committed(), Some(ack));
    let value = |snap: &Snapshot, cutoff| snap.visible(START + MIN, cutoff).unwrap().reading(0);
    assert_eq!(
        value(stream.snapshot(ack.watermark).unwrap(), ack.watermark),
        Reading::Valid(11.)
    );
    stream.stage(2, START + 3 * MIN, revision).unwrap();
    let next = stream.commit().unwrap();
    assert_eq!(next.offset, 2);
    let snap = stream.snapshot(next.watermark).unwrap();
    assert_eq!(value(snap, ack.watermark), Reading::Valid(11.));
    assert_eq!(value(snap, next.watermark), Reading::Valid(11.5));
    drop(stream);
    let other = LiveSource::new("feed", [9; 32]);
    assert!(
        matches!(other.subscribe(request(&data), &path, &ctx), Err(e) if e.code == "version_changed")
    );
    std::fs::write(&path, b"truncated").unwrap();
    assert!(
        matches!(feed.subscribe(request(&data), &path, &ctx), Err(e) if e.code == "invalid_checkpoint")
    );
}

#[test]
fn quota_rejections_preserve_lab_delivery_and_cancel_releases_the_cursor() {
    let store = Store::new("bounds");
    let path = store.0.join("lab");
    let ctx = RunContext::new(1 << 20, None);
    let data = fixture(&ctx);
    let feed = LiveSource::new("feed", data.version());
    let rows = &data.rows()[..2];
    let row_bytes = size_of_val(&rows[0]) + size_of_val(rows[0].values.as_ref());
    let limits = Subscribe {
        max_bytes: row_bytes,
        ..request(&data)
    };
    let run = RunContext::new(1 << 16, None);
    let mut stream = feed.subscribe(limits, &path, &run).unwrap();
    assert_eq!(
        stream.stage(1, START + MIN, rows).unwrap_err().code,
        "resource_exhausted"
    );
    stream.stage(1, START, &rows[..1]).unwrap();
    let used = run.used_bytes();
    assert_eq!(
        stream.stage(2, START + MIN, &rows[1..]).unwrap_err().code,
        "backpressure"
    );
    assert_eq!(run.used_bytes(), used);
    stream.commit().unwrap();
    stream.stage(2, START + MIN, &rows[1..]).unwrap();
    stream.stage(3, START + 2 * MIN, &[]).unwrap();
    assert_eq!(
        stream.stage(4, START + 3 * MIN, &[]).unwrap_err().code,
        "backpressure"
    );
    let confirmed = stream.commit().unwrap();
    assert_eq!(confirmed.offset, 2);
    assert_eq!(
        stream.snapshot(confirmed.watermark).unwrap().rows()[1].reading(0),
        Reading::Valid(11.)
    );
    assert!(matches!(feed.subscribe(limits, &path, &ctx), Err(e) if e.code == "cursor_busy"));
    run.cancel();
    assert_eq!(stream.commit().unwrap_err().code, "cancelled");
    assert_eq!(run.used_bytes(), 0);
    let mut restart = feed.subscribe(limits, &path, &ctx).unwrap();
    assert_eq!(restart.committed(), Some(confirmed));
    assert_eq!(
        restart.snapshot(START + 2 * MIN).unwrap_err().code,
        "not_ready"
    );
    drop(restart);
    let read = RunContext::new(1 << 16, None);
    let mut cursor = feed.subscribe(limits, &path, &read).unwrap();
    cursor.stage(3, START + 2 * MIN, &[]).unwrap();
    read.cancel();
    assert_eq!(
        cursor.snapshot(confirmed.watermark).unwrap_err().code,
        "cancelled"
    );
    assert_eq!(read.used_bytes(), 0);
    assert_eq!(
        feed.subscribe(limits, &path, &ctx).unwrap().committed(),
        Some(confirmed)
    );
}

#[test]
fn gap_conflict_or_expired_correction_cannot_publish_or_advance() {
    let store = Store::new("gap");
    let path = store.0.join("lab");
    let ctx = RunContext::new(1 << 20, None);
    let data = fixture(&ctx);
    let feed = LiveSource::new("feed", data.version());
    let open = || feed.subscribe(request(&data), &path, &ctx).unwrap();
    let mut stream = open();
    let first = &data.rows()[..1];
    stream.stage(1, START, first).unwrap();
    stream.commit().unwrap();
    stream.stage(2, START, first).unwrap();
    let ack = stream.commit().unwrap();
    assert_eq!(stream.snapshot(START).unwrap().rows().len(), 1);
    assert_eq!(stream.stage(4, START, &[]).unwrap_err().code, "stream_gap");
    assert_eq!(stream.snapshot(START).unwrap_err().code, "disconnected");

    let mut stream = open();
    let mut conflict = first[0].clone();
    conflict.values[0] = Some(77.);
    stream.stage(3, START, &[conflict]).unwrap();
    assert_eq!(stream.commit().unwrap_err().code, "revision_conflict");
    assert_eq!(stream.committed(), Some(ack));

    let mut stream = open();
    stream.stage(3, START + 4 * MIN, &[]).unwrap();
    stream.commit().unwrap();
    assert_eq!(
        stream.snapshot(START).unwrap().rows()[0].reading(0),
        Reading::Valid(10.)
    );
    stream.stage(4, START + 5 * MIN, &[]).unwrap();
    let last = stream.commit().unwrap();
    assert_eq!(stream.snapshot(START).unwrap_err().code, "history_expired");
    let mut correction = first[0].clone();
    correction.available_at = START + 6 * MIN;
    correction.revision_id = 1;
    assert_eq!(
        stream
            .stage(5, correction.available_at, &[correction])
            .unwrap_err()
            .code,
        "history_expired"
    );
    assert_eq!(
        stream.snapshot(last.watermark).unwrap_err().code,
        "disconnected"
    );
    assert_eq!(open().committed(), Some(last));
}

#[test]
fn late_delivery_must_not_backdate_an_unseen_assay_before_a_confirmed_watermark() {
    let store = Store::new("late");
    let path = store.0.join("lab");
    let ctx = RunContext::new(1 << 20, None);
    let data = fixture(&ctx);
    let feed = LiveSource::new("feed", data.version());
    let mut stream = feed.subscribe(request(&data), &path, &ctx).unwrap();
    let cutoff = START + 2 * MIN;
    stream.stage(1, cutoff, &data.rows()[..1]).unwrap();
    let confirmed = stream.commit().unwrap();
    let mut late = data.rows()[1].clone();
    stream
        .stage(2, cutoff + MIN, std::slice::from_ref(&late))
        .unwrap();
    assert_eq!(stream.commit().unwrap_err().code, "watermark_conflict");
    assert_eq!(stream.committed(), Some(confirmed));

    let mut stream = feed.subscribe(request(&data), &path, &ctx).unwrap();
    late.available_at = cutoff + MIN;
    stream.stage(2, cutoff + MIN, &[late]).unwrap();
    stream.commit().unwrap();
    let snap = stream.snapshot(cutoff + MIN).unwrap();
    assert!(snap.visible(START + MIN, cutoff).is_none());
    assert_eq!(
        snap.visible(START + MIN, cutoff + MIN).unwrap().reading(0),
        Reading::Valid(11.)
    );
}
