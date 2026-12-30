use std::cell::Cell;
use std::fs;
use std::path::Path;

use its_core::RunContext;
use sha2::{Digest, Sha256};

use crate::PackagePin;
use crate::ridge::{RidgeModel, RidgePlan, Solver, Standardize, Structure};

thread_local! {
    static REPLACE: Cell<Option<&'static str>> = const { Cell::new(None) };
}

// 仅在本次预验之后改写首个数字，保证载荷仍为等长、合法的 JSON。
pub(super) fn replace_after_check(directory: &Path) {
    if let Some(file) = REPLACE.take() {
        let path = directory.join(file);
        let mut bytes = fs::read(&path).unwrap();
        let digit = bytes.iter_mut().find(|b| b.is_ascii_digit()).unwrap();
        *digit = if *digit == b'1' { b'2' } else { b'1' };
        fs::write(path, bytes).unwrap();
    }
}

fn fitted(ctx: &RunContext) -> RidgeModel {
    let structure = Structure {
        seq_len: 1,
        pred_len: 1,
        target_columns: vec!["x".into()],
        alpha: 1.,
        fit_intercept: true,
        solver: Solver::Svd,
    };
    let transform = Standardize::fit(&[vec![0.], vec![2.]], [0, 2], ctx).unwrap();
    RidgePlan::new(vec!["x".into()], structure, transform, ctx)
        .unwrap()
        .fit(&[0., 1.], &[2., 2.], ctx)
        .unwrap()
}

#[test]
fn context_save_preserves_existing_packages_and_releases_encoding_budget() {
    let dir = std::env::temp_dir().join(format!("its-ridge-export-{}", std::process::id()));
    let ctx = RunContext::new(1 << 20, None);
    let model = fitted(&ctx);
    let resident = ctx.used_bytes();
    let small = RunContext::new(1, None);
    let error = model.save_with_context(&dir, "test", &small).unwrap_err();
    assert_eq!(error.code, "resource_exhausted");
    assert_eq!(small.used_bytes(), 0);
    assert!(!dir.exists());

    model.save_with_context(&dir, "test", &ctx).unwrap();
    assert_eq!(ctx.used_bytes(), resident);
    let manifest = fs::read(dir.join("manifest.json")).unwrap();
    let error = model.save_with_context(&dir, "other", &ctx).unwrap_err();
    assert_eq!(error.field, "directory");
    assert_eq!(ctx.used_bytes(), resident);
    assert_eq!(fs::read(dir.join("manifest.json")).unwrap(), manifest);
    let plan = model.plan();
    let loaded = RidgeModel::load(&dir, plan.columns().to_vec(), plan.structure(), &ctx).unwrap();
    fs::remove_dir_all(&dir).unwrap();
    assert_eq!(
        &*loaded.predict_flat(plan.columns(), &[1.], &ctx).unwrap(),
        &[3.]
    );
}

#[test]
fn cancellation_between_payloads_never_commits_the_manifest() {
    let dir = std::env::temp_dir().join(format!("its-ridge-stop-{}", std::process::id()));
    let model = fitted(&RunContext::new(1 << 20, None));
    for (written, next) in [
        ("structure.json", "transform.json"),
        ("transform.json", "weights.json"),
        ("weights.json", "manifest.json"),
    ] {
        let ctx = RunContext::new(1 << 20, None);
        // 在实际文件落盘后的首个检查点取消，不依赖线程调度或磁盘速度。
        let error = model
            .save_bundle(&dir, "stop", || {
                if dir.join(written).exists() {
                    assert!(!dir.join(next).exists());
                    ctx.cancel();
                }
                ctx.check()
            })
            .unwrap_err();
        assert_eq!(error.code, "cancelled");
        assert!(!dir.exists());
    }
}

#[test]
fn rollback_keeps_files_created_by_other_writers() {
    let dir = std::env::temp_dir().join(format!("its-ridge-conflict-{}", std::process::id()));
    let model = fitted(&RunContext::new(1 << 20, None));
    let other = dir.join("transform.json");
    let error = model
        .save_bundle(&dir, "conflict", || {
            if dir.join("structure.json").exists() && !other.exists() {
                fs::write(&other, b"other").unwrap();
            }
            Ok(())
        })
        .unwrap_err();
    assert_eq!(error.field, "transform.json");
    assert!(error.reason.contains("清理包目录失败"));
    assert!(!dir.join("structure.json").exists());
    assert_eq!(fs::read(&other).unwrap(), b"other");
    fs::remove_file(other).unwrap();
    fs::remove_dir(dir).unwrap();
}

#[test]
fn pin_checks_exact_manifest_bytes_and_not_just_directory_name() {
    let version = format!("its-ridge-pinned-{}", std::process::id());
    let dir = std::env::temp_dir().join(&version);
    let ctx = RunContext::new(1 << 20, None);
    let columns = vec!["x".into()];
    let config = || Structure {
        seq_len: 1,
        pred_len: 1,
        target_columns: columns.clone(),
        alpha: 1.,
        fit_intercept: true,
        solver: Solver::Svd,
    };
    fitted(&ctx).save(&dir, &version).unwrap();
    let path = dir.join("manifest.json");
    let mut bytes = fs::read(&path).unwrap();
    let load = |source: &[u8]| {
        let pin = PackagePin {
            version: &version,
            manifest: Sha256::digest(source).into(),
        };
        RidgeModel::load_pinned(&dir, &columns, &config(), pin, &ctx)
    };
    let model = load(&bytes).unwrap();
    assert_eq!(&*model.predict_flat(&columns, &[1.], &ctx).unwrap(), &[3.]);
    drop(model);

    // 清单已经预留列名及其数组，加载两份元数据时只需额外保留目标索引。
    let metadata = ["manifest.json", "structure.json", "transform.json"]
        .map(|file| fs::metadata(dir.join(file)).unwrap().len() as usize)
        .into_iter()
        .sum::<usize>();
    let limited = RunContext::new(
        8192 + 2 * size_of::<String>() * metadata + size_of::<usize>(),
        None,
    );
    let pin = PackagePin {
        version: &version,
        manifest: Sha256::digest(&bytes).into(),
    };
    let pinned = RidgeModel::load_pinned(&dir, &columns, &config(), pin, &limited).unwrap();
    assert_eq!(
        &*pinned.predict_flat(&columns, &[1.], &limited).unwrap(),
        &[3.]
    );
    assert!(limited.used_bytes() >= size_of::<String>() + columns[0].len());
    drop(pinned);
    assert_eq!(limited.used_bytes(), 0);
    let mut changed = bytes.clone();
    changed.push(b'\n');
    fs::write(&path, changed).unwrap();
    assert_eq!(load(&bytes).unwrap_err().field, "manifest.sha256");
    let mut manifest: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    manifest["package_id"] = "other".into();
    bytes = serde_json::to_vec(&manifest).unwrap();
    fs::write(&path, &bytes).unwrap();
    let error = load(&bytes).unwrap_err();
    fs::remove_dir_all(&dir).unwrap();
    assert_eq!(error.field, "package_id");
    assert_eq!(ctx.used_bytes(), 0);
}

#[test]
fn load_rejects_every_equal_length_replacement_after_preflight() {
    for file in ["weights.json", "transform.json", "structure.json"] {
        let dir =
            std::env::temp_dir().join(format!("its-ridge-change-{}-{file}", std::process::id()));
        let ctx = RunContext::new(1 << 20, None);
        let columns = || vec!["x".into()];
        let config = || Structure {
            seq_len: 1,
            pred_len: 1,
            target_columns: columns(),
            alpha: 1.,
            fit_intercept: true,
            solver: Solver::Svd,
        };
        let transform = Standardize::fit(&[vec![0.], vec![2.]], [0, 2], &ctx).unwrap();
        RidgePlan::new(columns(), config(), transform, &ctx)
            .unwrap()
            .fit(&[0., 1.], &[1., 2.], &ctx)
            .unwrap()
            .save(&dir, "immutable")
            .unwrap();
        REPLACE.set(Some(file));
        let result = RidgeModel::load(&dir, columns(), &config(), &ctx);
        fs::remove_dir_all(&dir).unwrap();
        let error = result.unwrap_err();
        assert_eq!(
            (error.code, error.origin.as_str(), error.field.as_str()),
            ("invalid_package", file, "sha256")
        );
        assert_eq!(ctx.used_bytes(), 0);
    }
}
