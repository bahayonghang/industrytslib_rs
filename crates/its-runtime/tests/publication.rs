#![cfg(any(feature = "ridge", feature = "dlinear"))]

use its_core::RunContext;
use its_runtime::publication::{Contract, LocalStore, Network, Predictor, Validation};

const VERIFY: &str = env!("CARGO_BIN_EXE_its-verify");
const LIMIT: usize = 16 << 20;

fn run() -> RunContext {
    RunContext::new(LIMIT, None)
}

#[cfg(feature = "ridge")]
mod ridge {
    use super::*;
    use its_models::ridge::{RidgeModel, RidgePlan, Solver, Standardize, Structure};
    use its_runtime::publication::{Candidate, Revision};
    use std::path::Path;

    fn structure() -> Structure {
        Structure {
            seq_len: 1,
            pred_len: 1,
            target_columns: vec!["t".into()],
            alpha: 0.,
            fit_intercept: true,
            solver: Solver::Svd,
        }
    }

    fn contract() -> Contract {
        Contract {
            role: "入口温度".into(),
            units: vec!["摄氏度".into()],
            period_ms: 60000,
            network: Network::Ridge {
                columns: vec!["t".into()],
                structure: structure(),
            },
        }
    }

    fn create(root: &Path) -> LocalStore {
        LocalStore::create(root, contract(), VERIFY, LIMIT, &run()).unwrap()
    }

    // 两组训练数据的标准化中心不同。常量标签使原单位输出可直接手算。
    fn fitted(mean: f64, label: f64) -> RidgeModel {
        let ctx = run();
        let transform =
            Standardize::fit(&[vec![mean - 1.], vec![mean + 1.]], [0, 2], &ctx).unwrap();
        RidgePlan::new(vec!["t".into()], structure(), transform, &ctx)
            .unwrap()
            .fit(&[-1., 1.], &[label, label], &ctx)
            .unwrap()
    }

    fn prepare(store: &LocalStore, version: &str, mean: f64, label: f64) -> Candidate {
        let model = fitted(mean, label);
        let ctx = run();
        let selected = store
            .contract()
            .select(
                [(version, Predictor::Ridge(&model))],
                Validation {
                    input: &[3.],
                    target: &[mean + label],
                },
                &ctx,
            )
            .unwrap();
        store.prepare(version, &selected, &[2.], &ctx).unwrap()
    }

    fn initial(store: &LocalStore) -> Revision {
        store
            .publish(&prepare(store, "first", 10., 1.), None, &run())
            .unwrap()
    }

    #[test]
    fn conditional_publish_pins_readers_and_replays_rollback() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("models");
        let owner = run();
        let store = LocalStore::create(&root, contract(), VERIFY, LIMIT, &owner).unwrap();
        let ctx = run();
        assert!(LocalStore::create(&root, contract(), VERIFY, LIMIT, &ctx).is_err());
        assert!(LocalStore::recovery(&root, contract(), VERIFY, LIMIT, &ctx).is_err());
        let first = initial(&store);
        let mut input = [2.];
        let held = store.bind(&["t".into()], &input, &ctx).unwrap();
        input[0] = 20.;
        assert_eq!(held.snapshot(), &[2.]);
        assert_eq!(held.predict(&ctx).unwrap().values(), &[11.]);
        let next = prepare(&store, "second", 20., 3.);
        let writer = LocalStore::open(&root, contract(), VERIFY, LIMIT, &ctx).unwrap();
        let second = writer.publish(&next, Some(&first), &ctx).unwrap();
        drop(writer);
        let rejected = run();
        assert!(store.bind(&["other".into()], &input, &rejected).is_err());
        assert_eq!(rejected.used_bytes(), 0);
        let new = store.bind(&["t".into()], &input, &ctx).unwrap();
        assert_eq!(new.revision(), &second);
        assert_eq!(new.predict(&ctx).unwrap().values(), &[23.]);
        assert_eq!(held.revision(), &first);
        assert_eq!(held.predict(&ctx).unwrap().values(), &[11.]);
        let restored = store.rollback("first", &second, &ctx).unwrap();
        assert_eq!(restored.version(), "first");
        assert_ne!(restored, first);
        assert_eq!(new.predict(&ctx).unwrap().values(), &[23.]);
        let cold = LocalStore::open(&root, contract(), VERIFY, LIMIT, &ctx).unwrap();
        let bound = cold.bind(&["t".into()], &input, &ctx).unwrap();
        assert_eq!(bound.revision(), &restored);
        assert_eq!(bound.predict(&ctx).unwrap().values(), &[11.]);
        drop((bound, new, store, cold));
        assert!(owner.used_bytes() > 0);
        assert_eq!(held.predict(&ctx).unwrap().values(), &[11.]);
        drop(held);
        assert_eq!(owner.used_bytes(), 0);
        assert_eq!(ctx.used_bytes(), 0);
    }

    #[test]
    fn rejected_switch_never_substitutes_or_changes_current() {
        use std::fs;

        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("models");
        let store = create(&root);
        let ctx = run();
        let first = initial(&store);
        let next = prepare(&store, "second", 20., 3.);
        let columns = ["t".into()];
        let held = store.bind(&columns, &[2.], &ctx).unwrap();
        assert!(store.bind_version("second", &columns, &[2.], &ctx).is_err());
        assert!(store.rollback("second", &first, &ctx).is_err());

        // 权重已齐、变换尚缺；普通请求和同一优化请求的后续预测都必须保持旧包。
        let package = root.join("versions/second/second");
        let transform = package.join("transform.json");
        let original = fs::read(&transform).unwrap();
        fs::remove_file(&transform).unwrap();
        assert!(store.publish(&next, Some(&first), &ctx).is_err());
        assert_eq!(
            store.bind(&columns, &[2.], &ctx).unwrap().revision(),
            &first
        );
        assert_eq!(held.predict(&ctx).unwrap().values(), &[11.]);
        fs::write(&transform, &original).unwrap();

        // 即使替换成结构相同且内部摘要全部正确的另一包，也不能改变选定候选。
        let replacement = tmp.path().join("other");
        fitted(30., 5.).save(&replacement, "second").unwrap();
        let backup = tmp.path().join("backup");
        fs::rename(&package, &backup).unwrap();
        fs::rename(&replacement, &package).unwrap();
        assert!(store.publish(&next, Some(&first), &ctx).is_err());
        fs::rename(&package, &replacement).unwrap();
        fs::rename(&backup, &package).unwrap();

        let second = store.publish(&next, Some(&first), &ctx).unwrap();
        let head = root.join("HEAD");
        let bytes = fs::read(&head).unwrap();
        fs::write(&head, vec![0u8; bytes.len()]).unwrap();
        assert!(LocalStore::open(&root, contract(), VERIFY, LIMIT, &ctx).is_err());
        assert!(store.publish(&next, None, &ctx).is_err());
        assert!(LocalStore::recovery(&root, contract(), VERIFY, LIMIT, &ctx).is_err());
        fs::write(head, bytes).unwrap();
        assert!(store.bind(&["other".into()], &[2.], &ctx).is_err());
        for name in ["latest", "../first", "SECOND", "first.", "con"] {
            assert!(store.bind_version(name, &columns, &[2.], &ctx).is_err());
        }
        for file in ["manifest.json", "transform.json", "weights.json"] {
            let path = root.join("versions/first/first").join(file);
            let bytes = fs::read(&path).unwrap();
            if file == "manifest.json" {
                let mut manifest: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                manifest["package_id"] = "second".into();
                fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
            } else {
                fs::write(&path, b"{}").unwrap();
            }
            assert!(store.bind_version("first", &columns, &[2.], &ctx).is_err());
            assert!(store.rollback("first", &second, &ctx).is_err());
            assert_eq!(
                store.bind(&columns, &[2.], &ctx).unwrap().revision(),
                &second
            );
            assert_eq!(held.predict(&ctx).unwrap().values(), &[11.]);
            fs::write(path, bytes).unwrap();
        }
        let archived = store.bind_version("first", &columns, &[2.], &ctx).unwrap();
        assert_eq!(archived.predict(&ctx).unwrap().values(), &[11.]);
        let mut wrong_role = contract();
        wrong_role.role = "出口温度".into();
        assert!(LocalStore::open(&root, wrong_role, VERIFY, LIMIT, &ctx).is_err());
        fs::remove_file(transform).unwrap();
        assert!(LocalStore::open(&root, contract(), VERIFY, LIMIT, &ctx).is_err());
        assert!(store.bind_version("second", &columns, &[2.], &ctx).is_err());
        drop((archived, held, store));
        let recovery = || LocalStore::recovery(&root, contract(), VERIFY, LIMIT, &ctx).unwrap();
        let pending = recovery();
        let stale = recovery();
        assert_eq!(pending.revision(), &second);
        assert!(recovery().rollback("latest", &ctx).is_err());
        let restored = pending.rollback("first", &ctx).unwrap();
        assert!(restored.is_rollback());
        assert_eq!(
            stale.rollback("first", &ctx).unwrap_err().code,
            "version_conflict"
        );
        let store = LocalStore::open(&root, contract(), VERIFY, LIMIT, &ctx).unwrap();
        assert_eq!(
            store
                .bind(&columns, &[2.], &ctx)
                .unwrap()
                .predict(&ctx)
                .unwrap()
                .values(),
            &[11.]
        );
    }

    #[test]
    fn one_cross_process_writer_wins_and_stale_revision_cannot_return() {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::process::{Command, Stdio};

        let ctx = run();
        let columns = ["t".into()];
        if let Some(root) = std::env::var_os("ITS_TEST_RACE_DIRECTORY") {
            let name = std::env::var("ITS_TEST_WRITER").unwrap();
            let store =
                LocalStore::open(Path::new(&root), contract(), VERIFY, LIMIT, &ctx).unwrap();
            let current = store.bind(&columns, &[2.], &ctx).unwrap();
            assert_eq!(current.revision().version(), "first");
            let mean = if name == "left" { 20. } else { 30. };
            let candidate = prepare(&store, &name, mean, 2.);
            println!("ready");
            std::io::stdout().flush().unwrap();
            std::io::stdin().read_exact(&mut [0]).unwrap();
            match store.publish(&candidate, Some(current.revision()), &ctx) {
                Ok(revision) => {
                    assert_eq!(revision.version(), name);
                    println!("won");
                }
                Err(error) => {
                    assert_eq!(error.code, "version_conflict");
                    println!("lost");
                }
            }
            assert_eq!(current.predict(&ctx).unwrap().values(), &[11.]);
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("models");
        let store = create(&root);
        let first = initial(&store);
        let old = store.bind(&columns, &[2.], &ctx).unwrap();
        let mut children = ["left", "right"].map(|name| {
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "ridge::one_cross_process_writer_wins_and_stale_revision_cannot_return",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env("ITS_TEST_RACE_DIRECTORY", &root)
                .env("ITS_TEST_WRITER", name)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
            assert!(lines.by_ref().any(|line| line.unwrap().ends_with("ready")));
            (child, lines, name)
        });
        // 两个进程读到同一个前置版本并各自生成整包之后才同时放行。
        for (child, _, _) in &mut children {
            child.stdin.take().unwrap().write_all(b"1").unwrap();
        }
        let mut winners = vec![];
        for (mut child, lines, name) in children {
            let states: Vec<_> = lines
                .map(Result::unwrap)
                .filter(|s| s == "won" || s == "lost")
                .collect();
            assert!(child.wait().unwrap().success());
            assert_eq!(states.len(), 1);
            if states[0] == "won" {
                winners.push(name);
            } else {
                assert!(store.bind_version(name, &columns, &[2.], &ctx).is_err());
            }
        }
        assert_eq!(winners.len(), 1);
        let current = store.bind(&columns, &[2.], &ctx).unwrap();
        assert_eq!(current.run_id(), winners[0]);
        assert_eq!(current.revision().version(), winners[0]);
        let answer = if winners[0] == "left" { 22. } else { 32. };
        assert_eq!(current.predict(&ctx).unwrap().values(), &[answer]);
        assert_eq!(old.predict(&ctx).unwrap().values(), &[11.]);
        let restored = store.rollback("first", current.revision(), &ctx).unwrap();
        let stale = prepare(&store, "stale", 40., 4.);
        assert_eq!(
            store.publish(&stale, Some(&first), &ctx).unwrap_err().code,
            "version_conflict"
        );
        assert_eq!(
            store.bind(&columns, &[2.], &ctx).unwrap().revision(),
            &restored
        );
    }

    #[test]
    fn validation_selects_before_test_and_cancellation_preserves_current() {
        use std::time::Instant;

        for test_target in [-100., 900.] {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join("models");
            let small = RunContext::new(1024, None);
            let mut large = contract();
            large.role.reserve(8192);
            assert_eq!(
                LocalStore::create(&root, large, VERIFY, LIMIT, &small)
                    .err()
                    .unwrap()
                    .code,
                "resource_exhausted"
            );
            assert_eq!(small.used_bytes(), 0);
            assert!(!root.exists());
            let store = create(&root);
            let first = initial(&store);
            let ctx = run();
            let a = fitted(10., 1.);
            let b = fitted(20., 3.);
            let best = store
                .contract()
                .select(
                    [("a", Predictor::Ridge(&a)), ("b", Predictor::Ridge(&b))],
                    Validation {
                        input: &[0., 1.],
                        target: &[22., 24.],
                    },
                    &ctx,
                )
                .unwrap();
            assert_eq!(best.run_id(), "b");
            assert_eq!(best.mse(), 1.);
            let selected = store.prepare(best.run_id(), &best, &[3.], &ctx).unwrap();
            assert!(store.prepare("b", &best, &[3.], &ctx).is_err());
            let cancelled = run();
            cancelled.cancel();
            for (limited, code) in [
                (cancelled, "cancelled"),
                (
                    RunContext::new(LIMIT, Some(Instant::now())),
                    "deadline_exceeded",
                ),
                (RunContext::new(1, None), "resource_exhausted"),
            ] {
                assert_eq!(
                    store
                        .publish(&selected, Some(&first), &limited)
                        .unwrap_err()
                        .code,
                    code
                );
                assert_eq!(limited.used_bytes(), 0);
            }
            let worker_limited = LocalStore::open(&root, contract(), VERIFY, 1, &ctx).unwrap();
            let failure = worker_limited
                .publish(&selected, Some(&first), &ctx)
                .unwrap_err();
            assert_eq!(failure.code, "verification_failed");
            assert_eq!(failure.field, "worker");
            assert!(failure.reason.contains("resource_exhausted"), "{failure}");
            assert_eq!(
                store.bind(&["t".into()], &[2.], &ctx).unwrap().revision(),
                &first
            );
            let published = store.publish(&selected, Some(&first), &ctx).unwrap();
            assert_eq!(published.version(), "b");
            let test = store.bind(&["t".into()], &[9.], &ctx).unwrap();
            assert_eq!(test.validation_mse(), 1.);
            assert_eq!(test.run_id(), "b");
            let residual = test.predict(&ctx).unwrap().values()[0] - test_target;
            assert_eq!(residual, if test_target < 0. { 123. } else { -877. });
        }
    }
}

#[cfg(feature = "dlinear")]
mod dlinear {
    use super::*;
    use candle_core::{Device, Tensor};
    use its_models::dlinear::{Config, DLinear, Named};

    fn config() -> Config {
        Config {
            seq_len: 2,
            pred_len: 1,
            moving_avg: 3,
            individual: false,
            channels: vec!["a".into(), "b".into()],
        }
    }

    fn contract() -> Contract {
        Contract {
            role: "工况预测".into(),
            units: vec!["Pa".into(), "A".into()],
            period_ms: 60000,
            network: Network::DLinear { config: config() },
        }
    }

    fn network(weights: [f32; 2]) -> DLinear {
        let mut parameters = Named::new();
        for kind in ["Linear_Trend", "Linear_Seasonal"] {
            parameters.insert(
                format!("{kind}.weight"),
                Tensor::new(&[weights], &Device::Cpu).unwrap(),
            );
            parameters.insert(
                format!("{kind}.bias"),
                Tensor::new(&[0f32], &Device::Cpu).unwrap(),
            );
        }
        DLinear::from_named(config(), parameters).unwrap()
    }

    #[test]
    fn selected_cpu_package_reloads_in_a_fresh_process() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("models");
        let ctx = run();
        let average = network([0.5, 0.5]);
        let last = network([0., 1.]);
        let columns = config().channels;
        let input = [1., 4., 7., 10.];
        let store = LocalStore::create(&root, contract(), VERIFY, LIMIT, &ctx).unwrap();
        // 两路使用相同的均值投影，趋势和残差相加正好是原始两步的均值。
        let best = store
            .contract()
            .select(
                [
                    ("last", Predictor::DLinear(&last)),
                    ("avg", Predictor::DLinear(&average)),
                ],
                Validation {
                    input: &input,
                    target: &[4., 7.],
                },
                &ctx,
            )
            .unwrap();
        assert_eq!(best.run_id(), "avg");
        let candidate = store.prepare("forecast", &best, &input, &ctx).unwrap();
        let revision = store.publish(&candidate, None, &ctx).unwrap();
        let request = store.bind(&columns, &input, &ctx).unwrap();
        drop(store);
        assert!(ctx.used_bytes() > size_of_val(&input));
        assert_eq!(request.predict(&ctx).unwrap().values(), &[4., 7.]);
        drop(request);
        assert_eq!(ctx.used_bytes(), 0);
        let cold = LocalStore::open(&root, contract(), VERIFY, LIMIT, &ctx).unwrap();
        let bound = cold
            .bind_version("forecast", &columns, &input, &ctx)
            .unwrap();
        assert_eq!(bound.revision(), &revision);
        assert_eq!(bound.predict(&ctx).unwrap().values(), &[4., 7.]);
        drop((bound, cold));
        assert_eq!(ctx.used_bytes(), 0);
    }
}
