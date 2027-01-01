#![cfg(feature = "fusion")]

use candle_core::{Device, Tensor, Var};
use its_nn::fusion::{
    Dwt1d, Dwt1dMode, FiLM, GroupNorm, LayerNorm, MultiheadSelfAttention, adaptive_avg_pool1d_1,
    adaptive_max_pool1d_1, conv1d_f32, gcd, l2_normalize_last_dim, sigmoid_f32, softplus_f32,
    wafinet_v2_groups,
};

fn max_abs_diff_slice(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn conv1d_dilated_and_depthwise_gradients_match_finite_diff() {
    let dev = Device::Cpu;
    let x_data = (0..16).map(|i| (i as f32) * 0.15 - 1.0).collect::<Vec<_>>();
    let w_data = (0..12).map(|i| (i as f32) * 0.1 - 0.5).collect::<Vec<_>>();
    let b_data = vec![0.1_f32, -0.2];
    let x_var =
        Var::from_tensor(&Tensor::from_vec(x_data.clone(), (1, 2, 8), &dev).unwrap()).unwrap();
    let w_var =
        Var::from_tensor(&Tensor::from_vec(w_data.clone(), (2, 2, 3), &dev).unwrap()).unwrap();
    let b_var = Var::from_tensor(&Tensor::from_vec(b_data.clone(), 2, &dev).unwrap()).unwrap();

    let y = conv1d_f32(
        x_var.as_tensor(),
        w_var.as_tensor(),
        Some(b_var.as_tensor()),
        2,
        2,
        1,
    )
    .unwrap();
    assert_eq!(y.dims(), &[1, 2, 8]);
    let loss = y.sqr().unwrap().sum_all().unwrap();
    let grads = loss.backward().unwrap();
    let gx = grads
        .get(x_var.as_tensor())
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let gw = grads
        .get(w_var.as_tensor())
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();

    let eps = 1e-3_f32;
    let mut x_pert = x_data.clone();
    x_pert[5] += eps;
    let lp = conv1d_f32(
        &Tensor::from_vec(x_pert, (1, 2, 8), &dev).unwrap(),
        w_var.as_tensor(),
        Some(b_var.as_tensor()),
        2,
        2,
        1,
    )
    .unwrap()
    .sqr()
    .unwrap()
    .sum_all()
    .unwrap()
    .to_scalar::<f32>()
    .unwrap();
    let mut x_neg = x_data;
    x_neg[5] -= eps;
    let lm = conv1d_f32(
        &Tensor::from_vec(x_neg, (1, 2, 8), &dev).unwrap(),
        w_var.as_tensor(),
        Some(b_var.as_tensor()),
        2,
        2,
        1,
    )
    .unwrap()
    .sqr()
    .unwrap()
    .sum_all()
    .unwrap()
    .to_scalar::<f32>()
    .unwrap();
    assert!((gx[5] - (lp - lm) / (2.0 * eps)).abs() < 5e-3);
    assert!(gw.iter().all(|v| v.is_finite()) && gw.iter().any(|&v| v.abs() > 1e-4));

    // depthwise conv1d
    let dw = Var::from_tensor(
        &Tensor::from_vec(
            (0..6).map(|i| 0.2 * (i as f32) - 0.5).collect::<Vec<_>>(),
            (2, 1, 3),
            &dev,
        )
        .unwrap(),
    )
    .unwrap();
    let yd = conv1d_f32(x_var.as_tensor(), dw.as_tensor(), None, 1, 1, 2).unwrap();
    assert_eq!(yd.dims(), &[1, 2, 8]);
    let gd = yd.sum_all().unwrap().backward().unwrap();
    let gdw = gd
        .get(dw.as_tensor())
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert!(gdw.iter().all(|v| v.is_finite()) && gdw.iter().any(|&v| v.abs() > 1e-4));
}

#[test]
fn group_norm_layer_norm_and_wafinet_groups() {
    assert_eq!(gcd(8, 10), 2);
    assert_eq!(wafinet_v2_groups("group", 10).unwrap(), 2);
    assert_eq!(wafinet_v2_groups("group", 16).unwrap(), 8);
    assert_eq!(wafinet_v2_groups("group", 5).unwrap(), 5);
    assert_eq!(wafinet_v2_groups("group", 9).unwrap(), 1);
    assert_eq!(wafinet_v2_groups("layer", 10).unwrap(), 1);
    assert!(wafinet_v2_groups("bad", 10).is_err());

    let dev = Device::Cpu;
    let x = Tensor::from_vec(
        (0..20).map(|i| (i as f32) * 0.25).collect::<Vec<_>>(),
        (1, 10, 2),
        &dev,
    )
    .unwrap();
    let gn = GroupNorm {
        num_groups: 2,
        num_channels: 10,
        weight: Tensor::ones(10, candle_core::DType::F32, &dev).unwrap(),
        bias: Tensor::zeros(10, candle_core::DType::F32, &dev).unwrap(),
        eps: 1e-5,
    };
    let y = gn.forward(&x).unwrap().reshape((2, 10)).unwrap();
    let mean = y.mean(1).unwrap().to_vec1::<f32>().unwrap();
    assert!(mean.iter().all(|&m| m.abs() < 1e-5));
}

#[test]
fn dwt1d_even_odd_modes_and_gradient_check() {
    let dev = Device::Cpu;
    let x_even = Var::from_tensor(
        &Tensor::from_vec(
            (0..32)
                .map(|i| ((i as f32) * 0.37).sin())
                .collect::<Vec<_>>(),
            (1, 2, 16),
            &dev,
        )
        .unwrap(),
    )
    .unwrap();
    let dwt_sym = Dwt1d::from_wavelet("db4", Dwt1dMode::Symmetric).unwrap();
    let (lo, hi) = dwt_sym.forward(x_even.as_tensor()).unwrap();
    assert_eq!(lo.dims(), &[1, 2, 8]);
    assert_eq!(hi.dims(), &[1, 2, 8]);

    let loss = lo.add(&hi).unwrap().sqr().unwrap().sum_all().unwrap();
    let grads = loss.backward().unwrap();
    let gx = grads
        .get(x_even.as_tensor())
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();

    let base = x_even
        .as_tensor()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let eps = 1e-3_f32;
    let eval = |vals: Vec<f32>| {
        let t = Tensor::from_vec(vals, (1, 2, 16), &dev).unwrap();
        let (l, h) = dwt_sym.forward(&t).unwrap();
        l.add(&h)
            .unwrap()
            .sqr()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    };
    let mut vp = base.clone();
    vp[3] += eps;
    let mut vm = base;
    vm[3] -= eps;
    assert!((gx[3] - (eval(vp) - eval(vm)) / (2.0 * eps)).abs() < 5e-3);

    let x_odd = Tensor::zeros((1, 2, 15), candle_core::DType::F32, &dev).unwrap();
    let (lo_o, hi_o) = dwt_sym.forward(&x_odd).unwrap();
    assert_eq!(lo_o.dims(), &[1, 2, 8]);
    assert_eq!(hi_o.dims(), &[1, 2, 8]);

    let dwt_zero = Dwt1d::from_wavelet("db2", Dwt1dMode::Zero).unwrap();
    let (lz, hz) = dwt_zero.forward(x_even.as_tensor()).unwrap();
    assert_eq!(lz.dims(), &[1, 2, 8]);
    assert_eq!(hz.dims(), &[1, 2, 8]);

    // db4 pad_len = 7, seq_len <= 7 must be rejected in Symmetric (reflect) mode.
    let too_short = Tensor::zeros((1, 1, 7), candle_core::DType::F32, &dev).unwrap();
    assert!(dwt_sym.forward(&too_short).is_err());
}

#[test]
fn attention_film_pooling_softplus_sigmoid_and_l2_norm() {
    let dev = Device::Cpu;
    let x = Tensor::from_vec(vec![0.0_f32, 30.0, -30.0], 3, &dev).unwrap();
    let sp = softplus_f32(&x).unwrap().to_vec1::<f32>().unwrap();
    assert!(max_abs_diff_slice(&sp, &[2.0_f32.ln(), 30.0, 0.0]) < 1e-5);
    let sg = sigmoid_f32(&x).unwrap().to_vec1::<f32>().unwrap();
    assert!(max_abs_diff_slice(&sg, &[0.5, 1.0, 0.0]) < 1e-5);

    let v = Tensor::from_vec(vec![3.0_f32, 4.0, 0.0, 0.0], (2, 2), &dev).unwrap();
    let nv = l2_normalize_last_dim(&v, 1e-12)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    assert!((nv[0][0] - 0.6).abs() < 1e-6 && (nv[0][1] - 0.8).abs() < 1e-6);
    assert_eq!(nv[1], vec![0.0, 0.0]);

    let p_var = Var::from_tensor(
        &Tensor::from_vec(vec![1.0_f32, 5.0, 2.0, -3.0, 4.0, 0.0], (1, 2, 3), &dev).unwrap(),
    )
    .unwrap();
    let ap = adaptive_avg_pool1d_1(p_var.as_tensor()).unwrap();
    let mp = adaptive_max_pool1d_1(p_var.as_tensor()).unwrap();
    assert_eq!(
        mp.to_vec3::<f32>().unwrap(),
        vec![vec![vec![5.0], vec![4.0]]]
    );
    assert!(
        max_abs_diff_slice(
            &ap.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            &[8.0 / 3.0, 1.0 / 3.0]
        ) < 1e-5
    );
    let mp_grads = mp.sum_all().unwrap().backward().unwrap();
    assert_eq!(
        mp_grads
            .get(p_var.as_tensor())
            .unwrap()
            .to_vec3::<f32>()
            .unwrap(),
        vec![vec![vec![0.0, 1.0, 0.0], vec![0.0, 1.0, 0.0]]]
    );

    let mha = MultiheadSelfAttention {
        in_proj_weight: Tensor::from_vec(
            (0..48)
                .map(|i| ((i as f32) * 0.1).sin() * 0.2)
                .collect::<Vec<_>>(),
            (12, 4),
            &dev,
        )
        .unwrap(),
        in_proj_bias: Tensor::zeros(12, candle_core::DType::F32, &dev).unwrap(),
        out_proj_weight: Tensor::from_vec(
            (0..16)
                .map(|i| ((i as f32) * 0.2).cos() * 0.2)
                .collect::<Vec<_>>(),
            (4, 4),
            &dev,
        )
        .unwrap(),
        out_proj_bias: Tensor::zeros(4, candle_core::DType::F32, &dev).unwrap(),
        n_heads: 2,
    };
    let xs = Var::from_tensor(
        &Tensor::from_vec(
            (0..24).map(|i| (i as f32) * 0.05).collect::<Vec<_>>(),
            (2, 3, 4),
            &dev,
        )
        .unwrap(),
    )
    .unwrap();
    let ys = mha.forward(xs.as_tensor()).unwrap();
    assert_eq!(ys.dims(), &[2, 3, 4]);
    let gs = ys.sum_all().unwrap().backward().unwrap();
    assert!(
        gs.get(xs.as_tensor())
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );

    let film = FiLM {
        cond_w0: Tensor::zeros((4, 4), candle_core::DType::F32, &dev).unwrap(),
        cond_b0: Tensor::zeros(4, candle_core::DType::F32, &dev).unwrap(),
        cond_w3: Tensor::zeros((4, 4), candle_core::DType::F32, &dev).unwrap(),
        cond_b3: Tensor::zeros(4, candle_core::DType::F32, &dev).unwrap(),
        gamma_w: Tensor::zeros((4, 4), candle_core::DType::F32, &dev).unwrap(),
        gamma_b: Tensor::ones(4, candle_core::DType::F32, &dev).unwrap(),
        beta_w: Tensor::zeros((4, 4), candle_core::DType::F32, &dev).unwrap(),
        beta_b: Tensor::zeros(4, candle_core::DType::F32, &dev).unwrap(),
        layer_norm: LayerNorm {
            weight: Tensor::ones(4, candle_core::DType::F32, &dev).unwrap(),
            bias: Tensor::zeros(4, candle_core::DType::F32, &dev).unwrap(),
            eps: 1e-5,
        },
        use_residual: true,
    };
    let fx = Tensor::from_vec(
        (0..24).map(|i| (i as f32) * 0.1).collect::<Vec<_>>(),
        (2, 3, 4),
        &dev,
    )
    .unwrap();
    let fc = Tensor::zeros((2, 4), candle_core::DType::F32, &dev).unwrap();
    let fy = film.forward(&fx, &fc).unwrap();
    assert_eq!(fy.dims(), &[2, 3, 4]);
    let (gamma, beta) = film.modulation_params(&fc).unwrap();
    assert_eq!(gamma.dims(), &[2, 4]);
    assert_eq!(beta.dims(), &[2, 4]);
}
