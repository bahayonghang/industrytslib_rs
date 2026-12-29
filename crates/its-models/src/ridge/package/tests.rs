use std::cell::Cell;
use std::fs;
use std::path::Path;

use its_core::RunContext;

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
