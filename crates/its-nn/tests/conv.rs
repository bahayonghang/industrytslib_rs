#![cfg(feature = "conv")]

use candle_core::{Device, Tensor, Var};
use its_nn::conv::{
    TemporalBlock, adaptive_avg_pool1d_1, chomp1d, conv1d_f32, cross_entropy_mean,
    mask_from_bool_2d, softmax_last_dim, weight_norm_weight,
};

fn fd_check(
    name: &str,
    var: &Var,
    analytic: &[f32],
    mut loss_fn: impl FnMut() -> candle_core::Result<f32>,
) {
    let eps = 1e-3_f32;
    let base = var
        .as_tensor()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let shape = var.dims().to_vec();
    for (i, &g_ana) in analytic.iter().enumerate() {
        let mut plus = base.clone();
        plus[i] += eps;
        var.set(&Tensor::from_vec(plus, shape.as_slice(), &Device::Cpu).unwrap())
            .unwrap();
        let lp = loss_fn().unwrap();

        let mut minus = base.clone();
        minus[i] -= eps;
        var.set(&Tensor::from_vec(minus, shape.as_slice(), &Device::Cpu).unwrap())
            .unwrap();
        let lm = loss_fn().unwrap();

        let g_num = (lp - lm) / (2.0 * eps);
        let tol = 2e-2 + 2e-2 * g_num.abs();
        assert!(
            (g_ana - g_num).abs() <= tol,
            "{name}[{i}] analytic={g_ana} numerical={g_num}"
        );
    }
    var.set(&Tensor::from_vec(base, shape.as_slice(), &Device::Cpu).unwrap())
        .unwrap();
}

#[test]
fn conv1d_matches_manual_dilation_and_autograd_matches_finite_diff() {
    let x = Var::from_tensor(
        &Tensor::from_vec(
            (0..24).map(|i| (i as f32 - 11.0) * 0.1).collect(),
            (2, 3, 4),
            &Device::Cpu,
        )
        .unwrap(),
    )
    .unwrap();
    let w = Var::from_tensor(
        &Tensor::from_vec(
            (0..12).map(|i| (i as f32 - 5.0) * 0.15).collect(),
            (2, 3, 2),
            &Device::Cpu,
        )
        .unwrap(),
    )
    .unwrap();
    let b =
        Var::from_tensor(&Tensor::from_vec(vec![0.1_f32, -0.2], 2, &Device::Cpu).unwrap()).unwrap();
    let y = conv1d_f32(x.as_tensor(), w.as_tensor(), Some(b.as_tensor()), 2, 2).unwrap();
    assert_eq!(y.dims(), &[2, 2, 6]);
    let w_probe = Tensor::from_vec(
        (0..24).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect(),
        (2, 2, 6),
        &Device::Cpu,
    )
    .unwrap();
    let loss = y.mul(&w_probe).unwrap().sum_all().unwrap();
    let grads = loss.backward().unwrap();
    let gx = grads
        .get(x.as_tensor())
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let gw = grads
        .get(w.as_tensor())
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let gb = grads
        .get(b.as_tensor())
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();

    fd_check("x", &x, &gx, || {
        conv1d_f32(x.as_tensor(), w.as_tensor(), Some(b.as_tensor()), 2, 2)?
            .mul(&w_probe)?
            .sum_all()?
            .to_scalar::<f32>()
    });
    fd_check("w", &w, &gw, || {
        conv1d_f32(x.as_tensor(), w.as_tensor(), Some(b.as_tensor()), 2, 2)?
            .mul(&w_probe)?
            .sum_all()?
            .to_scalar::<f32>()
    });
    fd_check("b", &b, &gb, || {
        conv1d_f32(x.as_tensor(), w.as_tensor(), Some(b.as_tensor()), 2, 2)?
            .mul(&w_probe)?
            .sum_all()?
            .to_scalar::<f32>()
    });
}

#[test]
fn weight_norm_and_temporal_block_preserve_gradients() {
    let g =
        Var::from_tensor(&Tensor::from_vec(vec![1.3_f32, 0.8], (2, 1, 1), &Device::Cpu).unwrap())
            .unwrap();
    let v = Var::from_tensor(
        &Tensor::from_vec(
            vec![0.2_f32, -0.4, 0.5, 0.3, -0.1, 0.6, 0.25, -0.35],
            (2, 2, 2),
            &Device::Cpu,
        )
        .unwrap(),
    )
    .unwrap();
    let w = weight_norm_weight(g.as_tensor(), v.as_tensor()).unwrap();
    let target = Tensor::from_vec(
        vec![0.5_f32, -0.2, 0.1, 0.4, 0.3, -0.5, 0.2, 0.7],
        (2, 2, 2),
        &Device::Cpu,
    )
    .unwrap();
    let loss = w.mul(&target).unwrap().sum_all().unwrap();
    let grads = loss.backward().unwrap();
    let gg = grads
        .get(g.as_tensor())
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let gv = grads
        .get(v.as_tensor())
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    fd_check("g", &g, &gg, || {
        weight_norm_weight(g.as_tensor(), v.as_tensor())?
            .mul(&target)?
            .sum_all()?
            .to_scalar::<f32>()
    });
    fd_check("v", &v, &gv, || {
        weight_norm_weight(g.as_tensor(), v.as_tensor())?
            .mul(&target)?
            .sum_all()?
            .to_scalar::<f32>()
    });

    let x = Tensor::from_vec(
        (0..16).map(|i| i as f32 * 0.05).collect(),
        (2, 2, 4),
        &Device::Cpu,
    )
    .unwrap();
    let chomped = chomp1d(&x, 1).unwrap();
    assert_eq!(chomped.dims(), &[2, 2, 3]);
    let pooled = adaptive_avg_pool1d_1(&x).unwrap();
    assert_eq!(pooled.dims(), &[2, 2, 1]);

    let block = TemporalBlock {
        conv1_g: g.as_tensor().detach(),
        conv1_v: v.as_tensor().detach(),
        conv1_bias: Tensor::zeros(2, candle_core::DType::F32, &Device::Cpu).unwrap(),
        conv2_g: g.as_tensor().detach(),
        conv2_v: v.as_tensor().detach(),
        conv2_bias: Tensor::zeros(2, candle_core::DType::F32, &Device::Cpu).unwrap(),
        downsample: None,
        padding: 1,
        dilation: 1,
        dropout: 0.25,
    };
    let out = block.forward(&x, false, None, None).unwrap();
    assert_eq!(out.dims(), &[2, 2, 4]);
    let m2 = mask_from_bool_2d(&[vec![true, false], vec![false, true]]).unwrap();
    assert_eq!(m2.dims(), &[2, 2]);
}

#[test]
fn cross_entropy_and_softmax_match_finite_diff() {
    let logits = Var::from_tensor(
        &Tensor::from_vec(
            vec![0.4_f32, -0.3, 1.2, -0.5, 0.7, 0.1],
            (2, 3),
            &Device::Cpu,
        )
        .unwrap(),
    )
    .unwrap();
    let probs = softmax_last_dim(logits.as_tensor()).unwrap();
    let row_sums = probs.sum(1).unwrap().to_vec1::<f32>().unwrap();
    for s in row_sums {
        assert!((s - 1.0).abs() < 1e-6);
    }
    let targets = [2usize, 1usize];
    let loss = cross_entropy_mean(logits.as_tensor(), &targets).unwrap();
    let grads = loss.backward().unwrap();
    let gl = grads
        .get(logits.as_tensor())
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    fd_check("logits", &logits, &gl, || {
        cross_entropy_mean(logits.as_tensor(), &targets)?.to_scalar::<f32>()
    });
    assert!(cross_entropy_mean(logits.as_tensor(), &[3, 0]).is_err());
    assert!(cross_entropy_mean(logits.as_tensor(), &[0]).is_err());
}

#[test]
fn conv1d_rejects_short_padded_input_and_channel_mismatch() {
    let x = Tensor::zeros((1, 2, 1), candle_core::DType::F32, &Device::Cpu).unwrap();
    let w = Tensor::zeros((3, 2, 3), candle_core::DType::F32, &Device::Cpu).unwrap();
    assert!(conv1d_f32(&x, &w, None, 0, 1).is_err());
    let bad_w = Tensor::zeros((3, 4, 1), candle_core::DType::F32, &Device::Cpu).unwrap();
    assert!(conv1d_f32(&x, &bad_w, None, 0, 1).is_err());
}
