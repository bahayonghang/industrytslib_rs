use its_core::RunContext;
use its_data::{Observation, Scan, Signal, Snapshot, SnapshotBuilder};
use its_dataset::{Column, Dataset, Feature, Partition, Plan};
use its_preprocess::Transform;

fn source(ctx: &RunContext, id: &str, segment: &str) -> Snapshot {
    let request = Scan {
        entity: "kiln",
        segment,
        projection: &[Signal::new("v", "kg")],
        utc_offset_minutes: 0,
        samples: 0..24,
        visible_at: 24,
        version: None,
        page_bytes: 1024,
    };
    let mut builder = SnapshotBuilder::new(id, &request, [0; 32], ctx).unwrap();
    for t in 0..24 {
        // 各列组可用时间不同；训练末尾的化验跨分界才发布。
        let delay = if id == "lab" { 2 } else { 0 };
        builder
            .push(Observation {
                sample_at: t,
                sample_id: t as u64,
                revision_id: 0,
                source_row: t as u64 + 1,
                revised_at: None,
                available_at: t + delay,
                quality: true,
                values: Box::new([Some(t as f64)]),
            })
            .unwrap();
    }
    builder.finish().unwrap()
}

#[test]
fn separate_lab_publication_controls_each_anchor_and_label_cutoff() {
    let ctx = RunContext::new(65536, None);
    let process = source(&ctx, "process", "day");
    let lab = source(&ctx, "lab", "day");
    let sources = [&process, &lab];
    let plan = Plan {
        step_ms: 1,
        history: 3,
        horizon: 2,
        train_end: 8,
        validation_end: 16,
        strict: false,
        standardize: true,
        features: vec![
            Feature {
                column: Column::new("lab", "v"),
                transforms: vec![],
            },
            Feature {
                column: Column::new("process", "v"),
                transforms: vec![Transform::Simple { window: 2 }],
            },
        ],
        targets: vec![Column::new("lab", "v")],
    };
    let data = Dataset::plan(&sources, plan.clone(), &ctx).unwrap();
    assert_eq!(data.excluded().no_labels, 3);
    assert_eq!(data.fit().targets[0].count, 3);
    // 锚点 5 的监督未及时发布，历史仍纳入整折；锚点 4 仍只用自己的前缀。
    assert_eq!(data.fit().features[0].count, 4);
    assert_eq!(data.fit().features[1].count, 6);
    let samples = data.batch(&[2, 0]).unwrap();
    assert_eq!(samples.anchors(), [4, 2]);
    assert_eq!(samples.history()[0].value, Some(1. / (2f64 / 3.).sqrt()));
    assert!(samples.history()[1].valid());
    assert!(!samples.history()[2].valid());
    assert!(!samples.labels()[1].valid());
    assert_eq!(samples.labels()[0].value, Some(1. / (2f64 / 3.).sqrt()));
    let saved = data.save().unwrap();
    let replay = Dataset::restore(&sources, &saved, &ctx).unwrap();
    let restored = replay.batch(&[2, 0]).unwrap();
    assert_eq!(restored.labels(), samples.labels());
    assert_eq!(restored.history(), samples.history());
    let mut changed: serde_json::Value = serde_json::from_slice(&saved).unwrap();
    changed["fit"]["targets"][0]["mean"] = serde_json::json!(99.);
    assert!(Dataset::restore(&sources, &serde_json::to_vec(&changed).unwrap(), &ctx).is_err());
    let other = source(&ctx, "lab", "night");
    assert!(Dataset::plan(&[&process, &other], plan.clone(), &ctx).is_err());
    let isolated = Dataset::plan(
        &sources,
        Plan {
            strict: true,
            ..plan
        },
        &ctx,
    )
    .unwrap();
    assert_eq!(
        isolated
            .windows()
            .iter()
            .find(|w| w.partition == Partition::Validation)
            .unwrap()
            .anchor,
        11
    );
    assert_eq!(isolated.excluded().isolation, 8);
}

#[test]
fn reject_oversize_index_before_allocating() {
    let ctx = RunContext::new(usize::MAX, None);
    let request = Scan {
        entity: "kiln",
        segment: "run",
        projection: &[Signal::new("v", "kg")],
        utc_offset_minutes: 0,
        samples: 0..i64::MAX,
        visible_at: i64::MAX,
        version: None,
        page_bytes: 256,
    };
    let snap = SnapshotBuilder::new("sensor", &request, [1; 32], &ctx)
        .unwrap()
        .finish()
        .unwrap();
    let plan = Plan {
        step_ms: 1,
        history: 1,
        horizon: 1,
        train_end: 10,
        validation_end: 20,
        strict: false,
        standardize: false,
        features: vec![Feature {
            column: Column::new("sensor", "v"),
            transforms: vec![],
        }],
        targets: vec![Column::new("sensor", "v")],
    };
    assert!(matches!(Dataset::plan(&[&snap],plan,&ctx),Err(e) if e.field=="samples"));
}
