use its_core::RunContext;
use its_nn::{Weights, forward};

// A = -1，步长为 ln(2)，不注入输入；每个通道仅从状态第一列读出。
fn halving() -> Weights {
    let mut weights = Weights::default();
    weights.x_proj[4][0] = 1.0;
    weights
}

const INITIAL: [[f32; 3]; 2] = [[4., 0., 0.], [8., 0., 0.]];
const X: [[f32; 2]; 3] = [[1., 2.]; 3];

#[test]
fn carries_nonzero_state_across_uneven_blocks() {
    let ctx = RunContext::new(4096, None);
    let weights = halving();
    let scan = forward(&ctx, &weights, &X, INITIAL, &[1, 2]).unwrap();
    assert_eq!(scan.steps()[0].prediction, [2., 4.]);
    assert_eq!(scan.steps()[1].prediction, [1., 2.]);
    assert_eq!(scan.final_state(), [[0.5, 0., 0.], [1., 0., 0.]]);
    assert_eq!(
        scan.steps(),
        forward(&ctx, &weights, &X, INITIAL, &[3]).unwrap().steps()
    );
}

#[test]
fn last_residual_reaches_earlier_blocks_and_updates_shared_weights_once() {
    let ctx = RunContext::new(4096, None);
    let weights = halving();
    let target = [[2., 4.], [1., 2.], [-2.5, 1.]];
    let scan = forward(&ctx, &weights, &X, INITIAL, &[1, 2]).unwrap();
    let train = scan.mse_sgd(&target, 0.25).unwrap();
    // 仅末步首通道残差为 3，均方损失对该输出的导数为 1。
    assert_eq!(train.loss, 1.5);
    assert_eq!(train.steps()[0].state[0][0], 0.25);
    assert_eq!(train.initial[0][0], 0.125);
    assert_eq!(train.steps()[2].u, [0.5, 0.]);
    assert_eq!(train.steps()[0].delta, [-0.5, 0.]);
    assert_eq!(train.steps()[1].b[0], 0.5 * std::f32::consts::LN_2);
    assert_eq!(train.steps()[2].c[0], 0.5);
    assert_eq!(train.a[0][0], 1.5 * std::f32::consts::LN_2);
    assert_eq!(train.gradients.a_log[0][0], -train.a[0][0]);
    assert_eq!(train.gradients.dt_bias, [-0.75, 0.]);
    assert_eq!(train.updated_weights.d, [-0.25, 0.]);
    assert_eq!(train.updated_weights.x_proj[4], [0.875, -0.25]);
    let whole = forward(&ctx, &weights, &X, INITIAL, &[3])
        .unwrap()
        .mse_sgd(&target, 0.25)
        .unwrap();
    assert_eq!(train.steps(), whole.steps());
    assert_eq!(train.gradients, whole.gradients);
    assert_eq!(train.updated_weights, whole.updated_weights);
}

#[test]
fn rejects_bad_blocks_invalid_training_data_and_cancellation_without_leaking_memory() {
    let ctx = RunContext::new(4096, None);
    let weights = halving();
    for blocks in [[0, 3], [1, 1], [2, 2], [usize::MAX, 1]] {
        assert_eq!(
            forward(&ctx, &weights, &X, INITIAL, &blocks)
                .unwrap_err()
                .field,
            "chunk_lengths"
        );
    }
    let scan = forward(&ctx, &weights, &X, INITIAL, &[3]).unwrap();
    let held = ctx.used_bytes();
    assert_eq!(scan.mse_sgd(&X[..1], 0.25).unwrap_err().field, "target");
    assert_eq!(scan.mse_sgd(&X, f32::NAN).unwrap_err().field, "lr");
    let mut target = X;
    target[1][0] = f32::INFINITY;
    assert_eq!(scan.mse_sgd(&target, 0.25).unwrap_err().code, "non_finite");
    assert_eq!(ctx.used_bytes(), held);
    ctx.cancel();
    assert_eq!(scan.mse_sgd(&X, 0.25).unwrap_err().code, "cancelled");
    drop(scan);
    assert_eq!(ctx.used_bytes(), 0);
    let small = RunContext::new(held, None);
    let scan = forward(&small, &weights, &X, INITIAL, &[3]).unwrap();
    assert_eq!(
        scan.mse_sgd(&X, 0.25).unwrap_err().code,
        "resource_exhausted"
    );
    drop(scan);
    assert_eq!(small.used_bytes(), 0);
}
