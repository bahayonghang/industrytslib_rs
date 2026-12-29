#![cfg(feature = "files")]

use arrow_array::{
    ArrayRef, BooleanArray, Float64Array, RecordBatch, StringArray, TimestampMillisecondArray,
    UInt64Array,
};
use its_core::RunContext;
use its_data::files::{FileSource, Format};
use its_data::{Capability, HistorySource, Reading, Scan, Signal, Source};
use its_dataset::{Column, Dataset, Feature, Partition, Plan};
use its_preprocess::Transform;
use parquet::arrow::ArrowWriter;
use std::{fs::File, sync::Arc, time::Instant};

const STEP: i64 = 60_000;

fn plan() -> Plan {
    Plan {
        step_ms: STEP,
        history: 3,
        horizon: 2,
        train_end: 7 * STEP,
        validation_end: 10 * STEP,
        strict: false,
        standardize: false,
        features: vec![
            Feature {
                column: Column::new("process", "b"),
                transforms: vec![Transform::ForwardFill { limit: Some(1) }],
            },
            Feature {
                column: Column::new("process", "a"),
                transforms: vec![Transform::Difference {
                    order: 1,
                    seasonal_periods: None,
                }],
            },
            Feature {
                column: Column::new("process", "a"),
                transforms: vec![Transform::Simple { window: 2 }],
            },
        ],
        targets: vec![Column::new("process", "y")],
    }
}

// 01 分的记录迟到，02 分的记录先发布、后追溯；05 分无标签。文件中故意夹杂重复、越界行和无关文本。
fn fixture(format: Format, extreme: f64, labels: bool) -> (FileSource, std::path::PathBuf) {
    let path = std::env::temp_dir().join(format!(
        "its-window-{}-{format:?}-{extreme}-{labels}",
        std::process::id()
    ));
    let minutes = [2u64, 0, 4, 1, 3, 5, 2, 6, 7, 10, 8, 9, 11, 12, 13, 4];
    let mut text = String::from(
        "sample_id,revision_id,sample_at,available_at,revised_at,quality,a,b,y,other\n",
    );
    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut y = Vec::new();
    let mut revisions = Vec::new();
    let mut times = Vec::new();
    let mut known = Vec::new();
    let mut revised = Vec::new();
    let mut good = Vec::new();
    for (pos, m) in minutes.into_iter().enumerate() {
        let rev = pos == 6;
        let published = if rev {
            4
        } else if m == 1 {
            3
        } else {
            m
        };
        let quality = m != 9;
        let x = if m >= 7 {
            extreme
        } else if rev {
            20.
        } else {
            m as f64
        };
        let z = (m != 3 && m != 4).then_some(10. + x);
        let target = (labels && m != 5).then_some(100. + x);
        let stamp = |n| format!("1970-01-01T08:{n:02}:00+08:00");
        let optional = |v: Option<f64>| v.map(|v| v.to_string()).unwrap_or_default();
        text += &format!(
            "{m},{},{},{},{},{quality},{x},{},{},ignored\n",
            u64::from(rev),
            stamp(m),
            stamp(published),
            if rev { stamp(5) } else { String::new() },
            optional(z),
            optional(target)
        );
        a.push(x);
        b.push(z);
        y.push(target);
        revisions.push(u64::from(rev));
        times.push(m as i64 * STEP);
        known.push(published as i64 * STEP);
        revised.push(rev.then_some(5 * STEP));
        good.push(quality);
    }
    match format {
        Format::Csv => std::fs::write(&path, text).unwrap(),
        Format::Parquet => {
            let columns: Vec<(&str, ArrayRef)> = vec![
                ("sample_id", Arc::new(UInt64Array::from(minutes.to_vec()))),
                ("revision_id", Arc::new(UInt64Array::from(revisions))),
                (
                    "sample_at",
                    Arc::new(TimestampMillisecondArray::from(times).with_timezone("+08:00")),
                ),
                (
                    "available_at",
                    Arc::new(TimestampMillisecondArray::from(known).with_timezone("+08:00")),
                ),
                (
                    "revised_at",
                    Arc::new(TimestampMillisecondArray::from(revised).with_timezone("+08:00")),
                ),
                ("quality", Arc::new(BooleanArray::from(good))),
                ("a", Arc::new(Float64Array::from(a))),
                ("b", Arc::new(Float64Array::from(b))),
                ("y", Arc::new(Float64Array::from(y))),
                (
                    "other",
                    Arc::new(StringArray::from(vec!["ignored"; minutes.len()])),
                ),
            ];
            let batch = RecordBatch::try_from_iter(columns).unwrap();
            let mut writer =
                ArrowWriter::try_new(File::create(&path).unwrap(), batch.schema(), None).unwrap();
            writer.write(&batch.slice(0, 5)).unwrap();
            writer.flush().unwrap();
            writer.write(&batch.slice(5, minutes.len() - 5)).unwrap();
            writer.close().unwrap();
        }
    }
    (FileSource::new("process", &path, format).unwrap(), path)
}

#[test]
fn files_produce_identical_causal_windows_and_fitted_replay() {
    let mut baseline = None;
    let mut fitted = None;
    for (format, page_bytes, extreme, labels) in [
        (Format::Csv, 256, 30., true),
        (Format::Parquet, 1024, 30., true),
        (Format::Csv, 2048, 1e8, true),
        (Format::Parquet, 512, 30., false),
    ] {
        let (source, path) = fixture(format, extreme, labels);
        let ctx = RunContext::new(1 << 20, None);
        let projection = [
            Signal::new("y", "%"),
            Signal::new("b", "kg"),
            Signal::new("a", "m"),
        ];
        let request = Scan {
            entity: "kiln",
            segment: "run",
            projection: &projection,
            utc_offset_minutes: 480,
            samples: 0..13 * STEP,
            visible_at: 13 * STEP,
            version: None,
            page_bytes,
        };
        assert_eq!(
            source
                .scan(&request, &RunContext::new(1, None))
                .unwrap_err()
                .code,
            "resource_exhausted"
        );
        assert_eq!(
            source
                .scan(&request, &RunContext::new(usize::MAX, Some(Instant::now())))
                .unwrap_err()
                .code,
            "deadline_exceeded"
        );
        assert_eq!(
            source.require(Capability::Write, &ctx).unwrap_err().code,
            "unsupported_capability"
        );
        assert_eq!(
            source
                .require(Capability::Subscribe, &ctx)
                .unwrap_err()
                .code,
            "unsupported_capability"
        );
        let snap = source.scan(&request, &ctx).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(snap.rows().len(), 14);
        assert_eq!(snap.signals(), projection);
        let sources = [&snap];
        let result = Dataset::plan(&sources, plan(), &ctx);
        if !labels {
            assert!(matches!(result,Err(e) if e.code == "empty_partition"));
            continue;
        }
        let data = result.unwrap();
        assert_eq!(
            data.windows()
                .iter()
                .map(|w| w.anchor / STEP)
                .collect::<Vec<_>>(),
            [2, 3, 4, 6, 7, 9, 10]
        );
        assert_eq!(data.windows()[3].partition, Partition::Validation);
        assert_eq!(data.excluded().crossing, 2);
        assert_eq!(data.fit().features[1].count, 5);
        assert_eq!(data.fit().features[1].mean, 2.);
        assert_eq!(data.fit().targets[0].count, 3);
        assert_eq!(data.fit(), fitted.get_or_insert_with(|| data.fit().clone()));
        let batch = data.batch(&[0, 1, 2, 3, 5]).unwrap();
        let h = batch.history();
        assert_eq!(h[3].raw, None);
        assert!(h[3].filled && !h[3].observed());
        assert_eq!(h[3].value, Some(10.));
        assert_eq!(h[4].value, None);
        assert_eq!(h[6].value, Some(12.));
        assert_eq!(h[9].value, Some(11.));
        assert_eq!(h[13].value, Some(1.));
        assert_eq!(h[14].value, Some(1.5));
        assert!(h[15].filled);
        assert_eq!(h[15].value, Some(12.));
        assert_eq!(h[18].value, Some(12.));
        assert_eq!(h[24].value, None);
        assert_eq!(h[27].value, None);
        assert_eq!(h[28].value, Some(1.));
        assert_eq!(h[42].raw, Some(Reading::BadQuality));
        assert_eq!(batch.labels()[3].value, None);
        assert_eq!(batch.labels()[6].value, Some(100. + extreme));
        let saved = data.save().unwrap();
        let replay = Dataset::restore(&sources, &saved, &ctx).unwrap();
        let batches = replay
            .batches(3)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(
            batches
                .iter()
                .map(|b| b.anchors().len())
                .collect::<Vec<_>>(),
            [3, 3, 1]
        );
        let all = data.batch(&[0, 1, 2, 3, 4, 5, 6]).unwrap();
        let merged = batches
            .iter()
            .flat_map(|b| b.history().iter().copied())
            .collect::<Vec<_>>();
        assert_eq!(merged, all.history());
        if extreme == 30. {
            let values = (merged, all.labels().to_vec(), all.anchors().to_vec());
            assert_eq!(baseline.get_or_insert_with(|| values.clone()), &values);
        }
        let _occupied = ctx.reserve((1 << 20) - ctx.used_bytes()).unwrap();
        assert!(matches!(data.batch(&[0]),Err(e) if e.code=="resource_exhausted"));
        ctx.cancel();
        assert!(matches!(data.batch(&[1]),Err(e) if e.code=="cancelled"));
    }
}
