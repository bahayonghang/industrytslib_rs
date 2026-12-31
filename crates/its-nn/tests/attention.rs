#![cfg(feature = "attention")]

use candle_core::{Device, Tensor, Var};
use its_nn::attention::{
    BatchNorm1d, BatchNormState, DropoutMask, DropoutReplay, circular_conv1d,
    replication_pad_right, sinusoidal_pe, softmax_dim, triangular_causal_mask, unfold_last_dim,
};

#[test]
fn circular_conv1d_wraps_edges_and_differentiates() {
    let x = Var::new(&[[[1.0f32, 2.0, 3.0]]], &Device::Cpu).unwrap();
    // kernel [1, 1, 3]: weight = [1, 10, 100]
    let w = Var::new(&[[[1.0f32, 10.0, 100.0]]], &Device::Cpu).unwrap();
    let y = circular_conv1d(x.as_tensor(), w.as_tensor()).unwrap();
    // pos 0: 3*1 + 1*10 + 2*100 = 213
    // pos 1: 1*1 + 2*10 + 3*100 = 321
    // pos 2: 2*1 + 3*10 + 1*100 = 132
    let got = y.to_vec3::<f32>().unwrap();
    assert_eq!(got, vec![vec![vec![213.0, 321.0, 132.0]]]);
    let grads = y.sum_all().unwrap().backward().unwrap();
    assert_eq!(
        grads.get(x.as_tensor()).unwrap().to_vec3::<f32>().unwrap(),
        vec![vec![vec![111.0, 111.0, 111.0]]]
    );
    assert_eq!(
        grads.get(w.as_tensor()).unwrap().to_vec3::<f32>().unwrap(),
        vec![vec![vec![6.0, 6.0, 6.0]]]
    );

    // 非对称多样本多通道加权梯度：确保 3 抽头权重梯度不发生偏移或转置。
    let x2 = Var::new(
        &[
            [[1.0f32, 0.0, 2.0, -1.0], [3.0, -2.0, 1.0, 4.0]],
            [[-1.0, 5.0, 0.0, 2.0], [2.0, 1.0, -3.0, 0.0]],
        ],
        &Device::Cpu,
    )
    .unwrap();
    let w2 = Var::new(&[[[0.5f32, -0.25, 0.75], [0.2, 0.4, -0.1]]], &Device::Cpu).unwrap();
    let coeff = Tensor::new(
        &[[[1.0f32, 2.0, 3.0, 4.0]], [[5.0, 6.0, 7.0, 8.0]]],
        &Device::Cpu,
    )
    .unwrap();
    let y2 = circular_conv1d(x2.as_tensor(), w2.as_tensor()).unwrap();
    let loss2 = y2.mul(&coeff).unwrap().sum_all().unwrap();
    let grads2 = loss2.backward().unwrap();
    let gw = grads2
        .get(w2.as_tensor())
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();
    let x2v = x2.as_tensor().to_vec3::<f32>().unwrap();
    let cv = coeff.to_vec3::<f32>().unwrap();
    for c_in in 0..2 {
        for (k, &actual) in gw[0][c_in].iter().enumerate() {
            let mut expected = 0.0f32;
            for b in 0..2 {
                for (t, &c_val) in cv[b][0].iter().enumerate() {
                    let src = (t + 4 + k - 1) % 4;
                    expected += c_val * x2v[b][c_in][src];
                }
            }
            assert!(
                (actual - expected).abs() < 1e-4,
                "gw[0][{c_in}][{k}]={actual} != {expected}"
            );
        }
    }
}

#[test]
fn sinusoidal_pe_matches_pytorch_formula() {
    let pe = sinusoidal_pe(4, 4).unwrap().to_vec3::<f32>().unwrap();
    assert_eq!(pe.len(), 1);
    assert_eq!(pe[0].len(), 4);
    assert_eq!(pe[0][0], vec![0.0, 1.0, 0.0, 1.0]);
    let div0 = 1.0f32;
    let div1 = (2.0f32 * -(10000.0f32.ln() / 4.0)).exp();
    assert!((pe[0][1][0] - (1.0f32 * div0).sin()).abs() < 1e-6);
    assert!((pe[0][1][1] - (1.0f32 * div0).cos()).abs() < 1e-6);
    assert!((pe[0][1][2] - (1.0f32 * div1).sin()).abs() < 1e-6);
    assert!((pe[0][1][3] - (1.0f32 * div1).cos()).abs() < 1e-6);
}

#[test]
fn causal_mask_and_softmax_grad_have_no_nan() {
    let mask = triangular_causal_mask(1, 3).unwrap();
    assert_eq!(
        mask,
        vec![vec![vec![
            vec![false, true, true],
            vec![false, false, true],
            vec![false, false, false],
        ]]]
    );
    let x = Var::new(&[[0.2f32, -0.5, 0.7]], &Device::Cpu).unwrap();
    let neg_inf = Tensor::new(
        &[[0.0f32, f32::NEG_INFINITY, f32::NEG_INFINITY]],
        &Device::Cpu,
    )
    .unwrap();
    let masked = x.as_tensor().add(&neg_inf).unwrap();
    let probs = softmax_dim(&masked, 1).unwrap();
    let p = probs.to_vec2::<f32>().unwrap();
    assert!((p[0][0] - 1.0).abs() < 1e-6);
    assert_eq!(p[0][1], 0.0);
    assert_eq!(p[0][2], 0.0);
    let grads = probs
        .narrow(1, 0, 1)
        .unwrap()
        .sum_all()
        .unwrap()
        .backward()
        .unwrap();
    let g = grads.get(x.as_tensor()).unwrap().to_vec2::<f32>().unwrap();
    assert!(g[0].iter().all(|v| v.is_finite()));
}

#[test]
fn batch_norm_updates_in_train_and_freezes_in_eval() {
    let mut bn = BatchNorm1d {
        weight: Tensor::ones(2, candle_core::DType::F32, &Device::Cpu).unwrap(),
        bias: Tensor::zeros(2, candle_core::DType::F32, &Device::Cpu).unwrap(),
        state: BatchNormState {
            running_mean: Tensor::zeros(2, candle_core::DType::F32, &Device::Cpu).unwrap(),
            running_var: Tensor::ones(2, candle_core::DType::F32, &Device::Cpu).unwrap(),
            num_batches_tracked: 0,
        },
        eps: 1e-5,
        momentum: 0.1,
    };
    let x = Tensor::new(&[[[1.0f32, 3.0], [2.0, 6.0]]], &Device::Cpu).unwrap();
    let _y_train = bn.forward(&x, true).unwrap();
    assert_eq!(bn.state.num_batches_tracked, 1);
    let rm = bn.state.running_mean.to_vec1::<f32>().unwrap();
    let rv = bn.state.running_var.to_vec1::<f32>().unwrap();
    // mean = [2, 4], unbiased var = [2, 8]
    assert!((rm[0] - 0.2).abs() < 1e-6);
    assert!((rm[1] - 0.4).abs() < 1e-6);
    assert!((rv[0] - (0.9 * 1.0 + 0.1 * 2.0)).abs() < 1e-6);
    assert!((rv[1] - (0.9 * 1.0 + 0.1 * 8.0)).abs() < 1e-6);
    let _y_eval = bn.forward(&x, false).unwrap();
    assert_eq!(bn.state.num_batches_tracked, 1);
    assert_eq!(bn.state.running_mean.to_vec1::<f32>().unwrap(), rm);
    assert_eq!(bn.state.running_var.to_vec1::<f32>().unwrap(), rv);
}

#[test]
fn patch_replication_and_unfold_match_patchtst() {
    let x = Tensor::new(
        &[[[10.0f32, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]]],
        &Device::Cpu,
    )
    .unwrap();
    let padded = replication_pad_right(&x, 3).unwrap();
    let patches = unfold_last_dim(&padded, 4, 3).unwrap();
    assert_eq!(patches.dims(), &[1, 1, 3, 4]);
    let patches = patches.squeeze(0).unwrap().to_vec3::<f32>().unwrap();
    assert_eq!(
        patches,
        vec![vec![
            vec![10.0, 11.0, 12.0, 13.0],
            vec![13.0, 14.0, 15.0, 16.0],
            vec![16.0, 17.0, 17.0, 17.0],
        ]]
    );
}

#[test]
fn dropout_replay_validates_module_and_shape() {
    let mut replay = DropoutReplay::new(vec![DropoutMask {
        module: "m".into(),
        shape: vec![1, 2],
        bits: "10".into(),
    }]);
    assert!(replay.next_mask("wrong", &[1, 2]).is_err());
    assert!(replay.next_mask("m", &[2, 1]).is_err());
    assert_eq!(replay.next_mask("m", &[1, 2]).unwrap().bits, "10");
    assert!(replay.is_exhausted());
}
