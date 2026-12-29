#![cfg(feature = "files")]

use its_core::RunContext;
use its_data::files::{FileSource, Format};
use its_data::live::{LiveSource, Subscribe};
use its_data::{HistorySource, Reading, Scan, Signal, SnapshotBuilder};
use its_dataset::{Cell, Column, DecisionPlan, Feature, InvalidReason};
use its_preprocess::Transform;

const START: i64 = 1_735_689_600_000;
const MIN: i64 = 60_000;

#[test]
fn two_partition_replay_matches_each_confirmed_decision_across_disconnect() {
    let run = RunContext::new(1 << 20, None);
    let scan = Scan {
        entity: "kiln",
        segment: "run",
        projection: &[Signal::new("value", "kg")],
        utc_offset_minutes: 0,
        samples: START..START + 5 * MIN,
        visible_at: START + 5 * MIN,
        version: None,
        page_bytes: 352,
    };
    let csv = FileSource::new(
        "feed",
        "../its-data/tests/fixtures/revisions.csv",
        Format::Csv,
    )
    .unwrap()
    .scan(&scan, &run)
    .unwrap();
    let row = |id| {
        csv.rows()
            .iter()
            .find(|r| r.source_row == id)
            .unwrap()
            .clone()
    };
    let offline = |name: &str, ids: &[u64]| {
        let mut builder = SnapshotBuilder::new(name, &scan, csv.version(), &run).unwrap();
        for &id in ids {
            builder.push(row(id)).unwrap();
        }
        builder.finish().unwrap()
    };
    let process = offline("process", &[1, 6, 7]);
    let lab = offline("lab", &[2, 3, 4, 5, 8]);
    // 把 1 分 30 秒的化验推迟至第 3 分钟发布，此前不能影响第 2 分钟的整分钟网格。
    let at_minute = DecisionPlan {
        start_ms: START,
        step_ms: MIN,
        history: 3,
        features: &[Feature {
            column: Column::new("lab", "value"),
            transforms: vec![],
        }],
        stats: None,
    };
    let before = offline("lab", &[2, 4]);
    let mut later = SnapshotBuilder::new("lab", &scan, csv.version(), &run).unwrap();
    let mut delayed = row(3);
    delayed.available_at += MIN;
    for observation in [row(2), delayed, row(4)] {
        later.push(observation).unwrap();
    }
    let later = later.finish().unwrap();
    let anchor = START + 2 * MIN;
    let expected = at_minute.replay(&[&before], anchor, &run).unwrap();
    assert_eq!(
        at_minute.replay(&[&later], anchor, &run).unwrap().history(),
        expected.history()
    );
    assert_eq!(
        at_minute
            .replay(&[&later], anchor + MIN, &run)
            .unwrap_err()
            .field,
        "step_ms"
    );
    let make = |name, transforms| Feature {
        column: Column::new(name, "value"),
        transforms,
    };
    let features = [
        make("process", vec![]),
        make("lab", vec![]),
        make(
            "lab",
            vec![
                Transform::ForwardFill { limit: Some(1) },
                Transform::Simple { window: 2 },
            ],
        ),
    ];
    let plan = DecisionPlan {
        start_ms: START,
        step_ms: MIN / 2,
        history: 5,
        features: &features,
        stats: None,
    };
    let feed = LiveSource::new("feed", csv.version());
    let dir = std::env::temp_dir().join(format!("its-decisions-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let process_path = dir.join("process");
    let lab_path = dir.join("lab");
    let config = |partition| Subscribe {
        partition,
        entity: scan.entity,
        segment: scan.segment,
        projection: scan.projection,
        start_ms: START,
        retention_ms: 2 * MIN,
        lateness_ms: MIN,
        max_requests: 2,
        max_bytes: 512,
    };
    // 同一锚点需要第 2、3 分钟。早于窗口的偏网格观测淘汰前后均不应影响它；
    // 但两格均值的预热区会覆盖这条记录，不能静默忽略。
    let short = DecisionPlan {
        history: 2,
        ..at_minute
    };
    let with_warmup = DecisionPlan {
        features: &[make("lab", vec![Transform::Simple { window: 2 }])],
        ..short
    };
    let rolling_path = dir.join("rolling");
    let mut rolling = feed
        .subscribe(
            Subscribe {
                lateness_ms: 0,
                ..config("lab")
            },
            &rolling_path,
            &run,
        )
        .unwrap();
    rolling
        .stage(1, START + 2 * MIN, &[row(3), row(4)])
        .unwrap();
    rolling.commit().unwrap();
    let now = START + 3 * MIN;
    rolling.stage(2, now, &[row(6)]).unwrap();
    rolling.commit().unwrap();
    let full = offline("lab", &[3, 4, 6]);
    let expected = short.replay(&[&full], now, &run).unwrap();
    assert_eq!(
        with_warmup
            .freeze(&mut [&mut rolling], now, &run)
            .unwrap_err()
            .field,
        "step_ms"
    );
    let retained = short.freeze(&mut [&mut rolling], now, &run).unwrap();
    assert_eq!(retained.history(), expected.history());
    rolling.stage(3, now + MIN, &[]).unwrap();
    rolling.commit().unwrap();
    let evicted = short.freeze(&mut [&mut rolling], now, &run).unwrap();
    assert_eq!(evicted.history(), retained.history());
    assert_eq!(
        with_warmup
            .freeze(&mut [&mut rolling], now, &run)
            .unwrap_err()
            .code,
        "history_expired"
    );
    drop(rolling);

    let mut p = feed
        .subscribe(config("process"), &process_path, &run)
        .unwrap();
    let open_lab = || feed.subscribe(config("lab"), &lab_path, &run).unwrap();
    let mut q = open_lab();
    p.stage(1, START + MIN, &[row(1)]).unwrap();
    q.stage(1, START + MIN, &[row(2)]).unwrap();
    p.commit().unwrap();
    q.commit().unwrap();
    let mut frozen = Vec::new();
    for (minute, measurements, assays) in [
        (2, vec![], vec![row(4), row(3)]),
        (3, vec![row(6)], vec![row(5), row(5)]),
        (4, vec![row(7)], vec![row(8)]),
    ] {
        let anchor = START + minute * MIN;
        let offset = minute as u64;
        p.stage(offset, anchor, &measurements).unwrap();
        let p_ack = p.commit().unwrap();
        q.stage(offset, anchor, &assays).unwrap();
        assert!(
            matches!(plan.freeze(&mut [&mut p, &mut q], anchor, &run), Err(e) if e.code == "not_ready" && e.origin == "lab")
        );
        if minute == 3 {
            q.disconnect();
            assert!(
                matches!(plan.freeze(&mut [&mut p, &mut q], anchor, &run), Err(e) if e.code == "disconnected")
            );
            q = open_lab();
            assert_eq!(q.committed().unwrap().offset, 2);
            q.stage(offset, anchor, &assays).unwrap();
        }
        let q_ack = q.commit().unwrap();
        let expected = plan.replay(&[&process, &lab], anchor, &run).unwrap();
        let actual = plan.freeze(&mut [&mut p, &mut q], anchor, &run).unwrap();
        assert_eq!(actual.anchor(), anchor);
        assert_eq!(actual.boundaries()[0].position, Some(p_ack));
        assert_eq!(actual.boundaries()[1].position, Some(q_ack));
        assert_eq!(actual.history(), expected.history());
        let masks = |c: &Cell| (c.observed(), c.filled, c.valid(), c.invalid_reason());
        assert!(
            actual
                .history()
                .iter()
                .map(masks)
                .eq(expected.history().iter().map(masks))
        );
        frozen.push(actual);
    }
    let cell = |decision: usize, grid: usize, col| frozen[decision].history()[grid * 3 + col];
    assert_eq!(cell(0, 2, 1).value, Some(11.));
    assert_eq!(cell(0, 3, 1).invalid_reason(), Some(InvalidReason::Missing));
    assert_eq!(cell(0, 3, 2).value, Some(11.));
    assert!(cell(0, 3, 2).filled);
    assert_eq!(cell(1, 0, 1).value, Some(11.5));
    assert_eq!(cell(1, 2, 2).value, Some(11.75));
    assert_eq!(cell(2, 0, 1).raw, Some(Reading::BadQuality));
    assert_eq!(
        cell(2, 0, 1).invalid_reason(),
        Some(InvalidReason::BadQuality)
    );
    assert_eq!(
        cell(2, 1, 1).invalid_reason(),
        Some(InvalidReason::NotObserved)
    );
    assert!(!cell(2, 0, 2).valid());
    assert_eq!(cell(2, 4, 0).value, Some(14.));

    // 保留区还能容纳五格历史，但不足以从前一格填补后再平滑。
    let later = START + 5 * MIN;
    p.stage(5, later, &[]).unwrap();
    p.commit().unwrap();
    q.stage(5, later, &[]).unwrap();
    q.commit().unwrap();
    let anchor = START + 4 * MIN;
    assert_eq!(
        plan.freeze(&mut [&mut p, &mut q], anchor, &run)
            .unwrap_err()
            .code,
        "history_expired"
    );
    let truncated = DecisionPlan {
        start_ms: START + 2 * MIN,
        ..plan
    };
    assert_eq!(
        truncated
            .freeze(&mut [&mut p, &mut q], anchor, &run)
            .unwrap_err()
            .field,
        "start_ms"
    );
    let rebuilt = plan.replay(&[&process, &lab], anchor, &run).unwrap();
    assert_eq!(rebuilt.history(), frozen[2].history());
    let cancelled = RunContext::new(1 << 20, None);
    cancelled.cancel();
    assert_eq!(
        plan.freeze(&mut [&mut p, &mut q], later, &cancelled)
            .unwrap_err()
            .code,
        "cancelled"
    );
    assert_eq!(p.snapshot(later).unwrap_err().code, "disconnected");
    assert_eq!(q.snapshot(later).unwrap_err().code, "disconnected");
    drop((p, q));
    std::fs::remove_dir_all(dir).unwrap();
}
