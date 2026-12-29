use its_core::RunContext;
use its_data::{Observation, Reading, Scan, Signal, Snapshot, SnapshotBuilder};
use its_dataset::{Column, Dataset, Feature, Plan};
use its_preprocess::Transform;

fn series(
    ctx: &RunContext,
    end: i64,
    delay: i64,
    revisions: &[(i64, i64, Option<f64>)],
) -> Snapshot {
    let request = Scan {
        entity: "kiln",
        segment: "run",
        projection: &[Signal::new("x", "kg"), Signal::new("y", "kg")],
        utc_offset_minutes: 0,
        samples: 0..end,
        visible_at: end,
        version: None,
        page_bytes: 256,
    };
    let mut builder = SnapshotBuilder::new("sensor", &request, [1; 32], ctx).unwrap();
    let mut push = |t, revision_id, revised_at, x| {
        builder
            .push(Observation {
                sample_at: t,
                sample_id: t as u64,
                revision_id,
                source_row: t as u64 + 1 + revision_id * end as u64,
                revised_at,
                available_at: t + delay,
                quality: true,
                values: Box::new([x, Some(t as f64)]),
            })
            .unwrap();
    };
    for t in 0..end {
        push(t, 0, None, Some(t as f64));
    }
    for (i, &(t, at, x)) in revisions.iter().enumerate() {
        push(t, i as u64 + 1, Some(at), x);
    }
    builder.finish().unwrap()
}

fn labels(ctx: &RunContext, end: i64, revoked: Option<i64>, missing: Option<i64>) -> Snapshot {
    let request = Scan {
        entity: "kiln",
        segment: "run",
        projection: &[Signal::new("y", "kg")],
        utc_offset_minutes: 0,
        samples: 0..end,
        visible_at: end,
        version: None,
        page_bytes: 256,
    };
    let mut builder = SnapshotBuilder::new("lab", &request, [2; 32], ctx).unwrap();
    for t in 0..end {
        let row = Observation {
            sample_at: t,
            sample_id: t as u64,
            revision_id: 0,
            source_row: t as u64 + 1,
            revised_at: None,
            available_at: t,
            quality: true,
            values: Box::new([(missing != Some(t)).then_some(t as f64)]),
        };
        if revoked == Some(t) {
            builder
                .push(Observation {
                    revision_id: 1,
                    source_row: end as u64 + 1,
                    revised_at: Some(t + 2),
                    values: Box::new([None]),
                    ..row
                })
                .unwrap();
        }
        builder.push(row).unwrap();
    }
    builder.finish().unwrap()
}

fn plan() -> Plan {
    Plan {
        step_ms: 1,
        history: 2,
        horizon: 1,
        train_end: 5,
        validation_end: 7,
        strict: false,
        standardize: true,
        features: vec![Feature {
            column: Column::new("sensor", "x"),
            transforms: vec![],
        }],
        targets: vec![Column::new("sensor", "y")],
    }
}

#[test]
fn future_label_revocation_cannot_rewrite_an_earlier_feature_prefix() {
    let ctx = RunContext::new(65536, None);
    let x = series(&ctx, 9, 0, &[]);
    let y = labels(&ctx, 9, None, None);
    let revoked = labels(&ctx, 9, Some(1), None);
    let before = [&x, &y];
    let after = [&x, &revoked];
    let cfg = Plan {
        history: 1,
        targets: vec![Column::new("lab", "y")],
        ..plan()
    };
    let baseline = Dataset::plan(&before, cfg.clone(), &ctx).unwrap();
    let data = Dataset::plan(&after, cfg, &ctx).unwrap();
    assert_eq!(data.excluded().no_labels, 1);
    assert_eq!(data.fit().targets[0].count, 3);
    assert_eq!(data.fit().targets[0].mean, 3.);
    let batch = data.batch(&[0]).unwrap();
    assert_eq!(batch.anchors(), [1]);
    assert_eq!(batch.history()[0].value, Some(1.));
    assert_eq!(batch.history(), baseline.batch(&[1]).unwrap().history());
    assert_eq!(data.fit().features, baseline.fit().features);
}

#[test]
fn skipped_training_anchors_still_advance_history_but_not_supervision() {
    let ctx = RunContext::new(65536, None);
    let x = series(&ctx, 10, 0, &[(1, 2, Some(5.)), (1, 3, Some(100.))]);
    let y = labels(&ctx, 10, Some(3), Some(5));
    let sources = [&x, &y];
    let cfg = Plan {
        train_end: 6,
        validation_end: 8,
        targets: vec![Column::new("lab", "y")],
        ..plan()
    };
    let data = Dataset::plan(&sources, cfg, &ctx).unwrap();
    assert_eq!(data.excluded().no_labels, 2);
    assert_eq!(data.fit().targets[0].count, 2);
    assert_eq!(data.fit().targets[0].mean, 3.);
    let batch = data.batch(&[0, 1, 2]).unwrap();
    assert_eq!(batch.anchors(), [1, 3, 5]);
    // 锚点 2 无监督，但恰是 x(1) 修订为 5 时最后一个覆盖该格的锚点。
    // 锚点 3 只能用 [0,5,2,3]。锚点 4 无监督，整折仍须计入 x(4)。
    assert_eq!(batch.history()[3].value, Some(0.5 / 3.25f64.sqrt()));
    assert_eq!(data.fit().features[0].count, 5);
    assert_eq!(data.fit().features[0].mean, 2.8);
    assert!((batch.history()[4].value.unwrap() - 1.2 / 2.96f64.sqrt()).abs() < 1e-14);
    let saved = data.save().unwrap();
    let restored = Dataset::restore(&sources, &saved, &ctx).unwrap();
    assert_eq!(
        restored.batch(&[0, 1, 2]).unwrap().history(),
        batch.history()
    );
}

#[test]
fn training_scales_only_see_revisions_published_by_the_anchor() {
    let ctx = RunContext::new(65536, None);
    let original = series(&ctx, 9, 0, &[]);
    let revised = series(&ctx, 9, 0, &[(1, 2, Some(5.))]);
    let before = [&original];
    let after = [&revised];
    let baseline = Dataset::plan(&before, plan(), &ctx).unwrap();
    let data = Dataset::plan(&after, plan(), &ctx).unwrap();
    let order = [0, 1, 2, 3, 5, 0];
    let batch = data.batch(&order).unwrap();
    let h = batch.history();
    assert_eq!(&h[..2], baseline.batch(&[0]).unwrap().history());
    assert_eq!([h[0].value, h[1].value], [Some(-1.), Some(1.)]);
    // 锚点 2 已能看到 [0, 5, 2]，同一网格不重复计数。
    assert!((h[2].value.unwrap() - 8. / 38f64.sqrt()).abs() < 1e-14);
    assert_eq!(h[2].revision_id, Some(1));
    // 锚点 3 和验证、测试均使用最终的 [0, 5, 2, 3]，标签始终使用 [2, 3, 4]。
    assert_eq!(data.fit().features[0].count, 4);
    assert_eq!(data.fit().features[0].mean, 2.5);
    assert_eq!(h[4].value, Some(-0.5 / 3.25f64.sqrt()));
    assert_eq!(h[7].value, Some(1.5 / 3.25f64.sqrt()));
    assert_eq!(h[9].value, Some(3.5 / 3.25f64.sqrt()));
    assert_eq!(batch.labels()[0].value, Some(-1. / (2f64 / 3.).sqrt()));
    let saved = data.save().unwrap();
    let replay = Dataset::restore(&after, &saved, &ctx).unwrap();
    assert_eq!(replay.batch(&order).unwrap().history(), h);
}

#[test]
fn invalid_revisions_replace_values_but_expired_history_does_not_change() {
    let ctx = RunContext::new(65536, None);
    let snap = series(
        &ctx,
        12,
        0,
        &[
            (1, 2, None),
            (1, 3, Some(900.)),
            (0, 3, Some(999.)),
            (2, 3, Some(f64::NAN)),
        ],
    );
    let sources = [&snap];
    let cfg = Plan {
        train_end: 6,
        validation_end: 9,
        ..plan()
    };
    let data = Dataset::plan(&sources, cfg, &ctx).unwrap();
    let batch = data.batch(&[0, 1, 2]).unwrap();
    let h = batch.history();
    assert_eq!(h[1].value, Some(1.));
    assert_eq!(h[2].raw, Some(Reading::Missing));
    assert_eq!(h[3].value, Some(1.));
    assert_eq!(h[4].raw, Some(Reading::NonFinite));
    assert!(!h[2].valid() && !h[4].valid());
    // 锚点 3 仍只计 [0, 3]，最终再加 4；过期网格的迟发版本不参与。
    assert_eq!(h[5].value, Some(1.));
    assert_eq!(data.fit().features[0].count, 3);
    assert_eq!(data.fit().features[0].mean, 7. / 3.);
}

#[test]
fn delayed_warmup_is_observed_once_and_can_fill_the_history() {
    let ctx = RunContext::new(65536, None);
    let snap = series(&ctx, 12, 1, &[]);
    let sources = [&snap];
    let mut cfg = plan();
    cfg.history = 1;
    cfg.train_end = 6;
    cfg.validation_end = 9;
    cfg.features[0].transforms = vec![Transform::ForwardFill { limit: Some(1) }];
    let data = Dataset::plan(&sources, cfg, &ctx).unwrap();
    // 训练锚点 0..=4 看不到当前格；最后一个锚点无监督，但其预热仍贡献 3。
    assert_eq!(data.fit().features[0].count, 4);
    assert_eq!(data.fit().features[0].mean, 1.5);
    let batch = data.batch(&[0, 1, 2, 3]).unwrap();
    let h = batch.history();
    assert_eq!(h[0].raw, None);
    assert!(!h[0].valid() && !h[0].filled);
    assert!(h[1..].iter().all(|c| c.raw.is_none() && c.filled));
    assert_eq!(h[1].value, Some(0.));
    assert_eq!(h[2].value, Some(1.));
    assert_eq!(h[3].value, Some(1. / (2f64 / 3.).sqrt()));
}

#[test]
fn strict_exponential_restarts_at_each_partition_boundary() {
    let ctx = RunContext::new(65536, None);
    let snap = series(&ctx, 12, 0, &[]);
    let sources = [&snap];
    for alpha in [0.5, 1.] {
        let mut cfg = plan();
        cfg.strict = true;
        cfg.standardize = false;
        cfg.train_end = 4;
        cfg.validation_end = 8;
        cfg.features[0].transforms = vec![Transform::Exponential {
            alpha,
            adjust: false,
        }];
        let data = Dataset::plan(&sources, cfg, &ctx).unwrap();
        assert_eq!(data.excluded().isolation, 4);
        let batch = data.batch(&[2, 3, 4, 5]).unwrap();
        assert_eq!(batch.anchors(), [5, 6, 9, 10]);
        let h = batch.history();
        assert_eq!(h[0].value, Some(4.));
        assert_eq!(h[1].value, Some(4. + alpha));
        assert_eq!(h[2].value, h[1].value);
        assert_eq!(h[4].value, Some(8.));
        assert_eq!(h[5].value, Some(8. + alpha));
        assert_eq!(h[6].value, h[5].value);
    }
}

#[test]
fn unit_alpha_does_not_fit_observations_outside_the_history() {
    let ctx = RunContext::new(65536, None);
    let snap = series(&ctx, 12, 1, &[]);
    let sources = [&snap];
    let mut cfg = Plan {
        history: 1,
        train_end: 6,
        validation_end: 9,
        ..plan()
    };
    cfg.features[0].transforms = vec![Transform::Exponential {
        alpha: 1.,
        adjust: true,
    }];
    // 所有当前格都未发布，不能把没有依赖的前一格当成有效训练观测。
    assert!(matches!(
        Dataset::plan(&sources, cfg, &ctx),
        Err(e) if e.field == "fit"
    ));
}

#[test]
fn index_charges_reserved_weight_capacity_before_validation() {
    let ctx = RunContext::new(65536, None);
    let snap = series(&ctx, 9, 0, &[]);
    let mut cfg = plan();
    let mut weights = Vec::with_capacity(1_000_000);
    weights.push(1.);
    cfg.features[0].transforms = vec![Transform::Weighted { weights }];
    let used = ctx.used_bytes();
    assert!(matches!(
        Dataset::plan(&[&snap], cfg, &ctx),
        Err(e) if e.code == "resource_exhausted"
    ));
    assert_eq!(ctx.used_bytes(), used);
}

#[test]
fn restore_rejects_expanded_weights_before_decoding_the_tail() {
    let ctx = RunContext::new(2 << 20, None);
    let snap = series(&ctx, 9, 0, &[]);
    let sources = [&snap];
    let mut cfg = plan();
    cfg.features[0].transforms = vec![Transform::Weighted {
        weights: vec![1.; 65_536],
    }];
    let data = Dataset::plan(&sources, cfg, &ctx).unwrap();
    let saved = data.save().unwrap();
    let small = RunContext::new(320 << 10, None);
    assert!(saved.len() < 320 << 10);
    // 即使尾部损坏，读取权重时也必须先因内存不足停止，不能整列展开后才报格式错误。
    for bytes in [&saved[..], &saved[..saved.len() - 1]] {
        assert!(matches!(
            Dataset::restore(&sources, bytes, &small),
            Err(e) if e.code == "resource_exhausted"
        ));
        assert_eq!(small.used_bytes(), 0);
    }
    let enough = RunContext::new(900 << 10, None);
    let restored = Dataset::restore(&sources, &saved, &enough).unwrap();
    assert!(enough.used_bytes() >= 65_536 * size_of::<f64>());
    assert_eq!(restored.fit(), data.fit());
}

#[test]
fn saved_bytes_hold_their_permit_until_dropped() {
    let ctx = RunContext::new(65536, None);
    let snap = series(&ctx, 9, 0, &[]);
    let sources = [&snap];
    let data = Dataset::plan(&sources, plan(), &ctx).unwrap();
    let used = ctx.used_bytes();
    let saved = data.save().unwrap();
    let len = saved.len();
    assert!(ctx.used_bytes() >= used + len);
    drop(saved);
    assert_eq!(ctx.used_bytes(), used);
    let _occupied = ctx.reserve(65536 - used - len + 1).unwrap();
    assert!(matches!(
        data.save(),
        Err(e) if e.code == "resource_exhausted"
    ));
}
