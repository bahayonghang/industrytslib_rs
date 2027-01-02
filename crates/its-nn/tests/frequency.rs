#![cfg(feature = "frequency")]

use candle_core::{Device, Tensor, Var};
use its_nn::batch_norm::{BatchNorm2d, BatchNormState};
use its_nn::frequency::fft::{ComplexLinear, complex_abs, complex_relu, irfft_1d, rfft_1d};
use its_nn::frequency::graph::{GpModule, GpModuleConfig, GraphConstructor, MixProp};
use its_nn::frequency::moe::{Expert, Moe, RmsNorm, SparseMoEBlock, TopNGating};
use its_nn::frequency::revin::RevIN;
use its_nn::frequency::wavelet::{Dwt1dForward, Dwt1dInverse, WaveletMode, dwt_coeff_len};
use its_nn::frequency::{conv2d_1xk_f32, var_along_dim};

fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(a.dims(), b.dims(), "shape mismatch");
    a.detach()
        .sub(&b.detach())
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .into_iter()
        .fold(0.0_f32, f32::max)
}

#[test]
fn rfft_irfft_roundtrip_even_odd_and_complex_abs_zero_grad() {
    for &n in &[8usize, 9, 12, 15] {
        let data: Vec<f32> = (0..(2 * n * 3))
            .map(|i| ((i as f32) * 0.37).sin() + 0.1 * ((i as f32) * 0.13).cos())
            .collect();
        let x = Tensor::from_vec(data, (2, n, 3), &Device::Cpu).unwrap();
        let (re, im) = rfft_1d(&x, 1).unwrap();
        assert_eq!(re.dims(), &[2, n / 2 + 1, 3]);
        assert_eq!(im.dims(), &[2, n / 2 + 1, 3]);
        let rec = irfft_1d(&re, &im, 1, Some(n)).unwrap();
        assert!(
            max_diff(&x, &rec) < 1e-5,
            "n={n} diff={}",
            max_diff(&x, &rec)
        );
    }

    let z_re =
        Var::from_tensor(&Tensor::zeros((2, 3), candle_core::DType::F32, &Device::Cpu).unwrap())
            .unwrap();
    let z_im =
        Var::from_tensor(&Tensor::zeros((2, 3), candle_core::DType::F32, &Device::Cpu).unwrap())
            .unwrap();
    let mag = complex_abs(z_re.as_tensor(), z_im.as_tensor()).unwrap();
    let grads = mag.sum_all().unwrap().backward().unwrap();
    let gre = grads
        .get(z_re.as_tensor())
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    let gim = grads
        .get(z_im.as_tensor())
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    assert!(gre.into_iter().flatten().all(|v| v == 0.0));
    assert!(gim.into_iter().flatten().all(|v| v == 0.0));

    let lin = ComplexLinear::new(
        Tensor::from_vec(vec![1.0_f32, 0.0, 0.0, 1.0], (2, 2), &Device::Cpu).unwrap(),
        Tensor::from_vec(vec![0.0_f32, 1.0, -1.0, 0.0], (2, 2), &Device::Cpu).unwrap(),
        Tensor::zeros(2, candle_core::DType::F32, &Device::Cpu).unwrap(),
        Tensor::zeros(2, candle_core::DType::F32, &Device::Cpu).unwrap(),
    );
    let inp_re = Tensor::from_vec(vec![1.0_f32, 2.0], (1, 2), &Device::Cpu).unwrap();
    let inp_im = Tensor::from_vec(vec![3.0_f32, -1.0], (1, 2), &Device::Cpu).unwrap();
    let out = lin.forward(&inp_re, &inp_im).unwrap();
    // x @ W^T: [1+3j, 2-j] @ [[1, -j], [j, 1]] = [2+5j, 5-2j]
    let out_re = out.real.to_vec2::<f32>().unwrap();
    let out_im = out.imag.to_vec2::<f32>().unwrap();
    assert!((out_re[0][0] - 2.0).abs() < 1e-6);
    assert!((out_im[0][0] - 5.0).abs() < 1e-6);
    assert!((out_re[0][1] - 5.0).abs() < 1e-6);
    assert!((out_im[0][1] - (-2.0)).abs() < 1e-6);
    let act = complex_relu(&out.real, &out.imag).unwrap();
    assert_eq!(act.real.dims(), &[1, 2]);
    let act_re = act.real.to_vec2::<f32>().unwrap();
    let act_im = act.imag.to_vec2::<f32>().unwrap();
    assert!((act_re[0][0] - 2.0).abs() < 1e-6);
    assert!((act_im[0][0] - 5.0).abs() < 1e-6);
    assert!((act_re[0][1] - 5.0).abs() < 1e-6);
    assert_eq!(act_im[0][1], 0.0);
}

#[test]
fn dwt_idwt_db2_custom_backward_matches_pytorch_wavelets_quirk() {
    assert_eq!(dwt_coeff_len(15, 4, WaveletMode::Symmetric), 9);
    assert_eq!(dwt_coeff_len(15, 4, WaveletMode::Zero), 9);
    assert_eq!(dwt_coeff_len(15, 4, WaveletMode::Periodization), 8);

    let data: Vec<f32> = (0..(2 * 3 * 15)).map(|i| (i as f32 * 0.29).sin()).collect();
    let x_zero =
        Var::from_tensor(&Tensor::from_vec(data.clone(), (2, 3, 15), &Device::Cpu).unwrap())
            .unwrap();
    let x_sym =
        Var::from_tensor(&Tensor::from_vec(data, (2, 3, 15), &Device::Cpu).unwrap()).unwrap();

    let dwt_zero = Dwt1dForward::from_name("db2", 2, WaveletMode::Zero).unwrap();
    let dwt_sym = Dwt1dForward::from_name("db2", 2, WaveletMode::Symmetric).unwrap();
    let idwt = Dwt1dInverse::from_name("db2", WaveletMode::Zero).unwrap();

    let (yl_z, yh_z) = dwt_zero.forward(x_zero.as_tensor()).unwrap();
    let (yl_s, yh_s) = dwt_sym.forward(x_sym.as_tensor()).unwrap();
    let g_z = yl_z
        .sum_all()
        .unwrap()
        .add(&yh_z[0].sum_all().unwrap())
        .unwrap()
        .add(&yh_z[1].sum_all().unwrap())
        .unwrap()
        .backward()
        .unwrap();
    let g_s = yl_s
        .sum_all()
        .unwrap()
        .add(&yh_s[0].sum_all().unwrap())
        .unwrap()
        .add(&yh_s[1].sum_all().unwrap())
        .unwrap()
        .backward()
        .unwrap();
    let gx_z = g_z.get(x_zero.as_tensor()).unwrap();
    let gx_s = g_s.get(x_sym.as_tensor()).unwrap();
    assert!(
        max_diff(gx_z, gx_s) < 1e-6,
        "db2 zero/sym grad diff={}",
        max_diff(gx_z, gx_s)
    );

    let rec = idwt.forward(&yl_s, &yh_s).unwrap();
    assert!(rec.dim(2).unwrap() >= 15);
    assert!(max_diff(&rec.narrow(2, 0, 15).unwrap(), x_sym.as_tensor()) < 1e-5);
}

#[test]
fn batch_norm2d_and_revin_and_var_unbiased_flag() {
    let v = Tensor::from_vec(vec![1.0_f32, 2.0, 3.0, 4.0], (1, 4), &Device::Cpu).unwrap();
    let vu = var_along_dim(&v, 1, true)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap()[0][0];
    let vb = var_along_dim(&v, 1, false)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap()[0][0];
    assert!((vu - 5.0 / 3.0).abs() < 1e-6);
    assert!((vb - 1.25).abs() < 1e-6);

    let mut bn = BatchNorm2d {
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
    let x = Tensor::from_vec(
        (0..24).map(|i| i as f32 * 0.25).collect(),
        (2, 2, 2, 3),
        &Device::Cpu,
    )
    .unwrap();
    let y = bn.forward(&x, true).unwrap();
    assert_eq!(bn.state.num_batches_tracked, 1);
    assert_eq!(y.dims(), x.dims());
    let y_vals = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert!(y_vals.iter().all(|v| v.is_finite()));
    // 训练模式按通道归一化后每通道均值为 0、总体方差接近 1
    let mut c0 = Vec::with_capacity(12);
    for b in 0..2 {
        c0.extend_from_slice(&y_vals[b * 12..b * 12 + 6]);
    }
    let mean0: f32 = c0.iter().sum::<f32>() / c0.len() as f32;
    let var0: f32 = c0.iter().map(|v| (v - mean0) * (v - mean0)).sum::<f32>() / c0.len() as f32;
    assert!(mean0.abs() < 1e-5, "mean0={mean0}");
    assert!((var0 - 1.0).abs() < 1e-3, "var0={var0}");
    let rm_after = bn.state.running_mean.clone();
    let ye = bn.forward(&x, false).unwrap();
    assert_eq!(bn.state.num_batches_tracked, 1);
    assert_eq!(max_diff(&rm_after, &bn.state.running_mean), 0.0);
    assert_eq!(ye.dims(), x.dims());
    let ye_vals = ye.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert!(ye_vals.iter().all(|v| v.is_finite()));
    assert!(max_diff(&y, &ye) > 1e-3);

    let revin = RevIN {
        num_features: 3,
        eps: 1e-5,
        subtract_last: false,
        affine_weight: Some(Tensor::from_vec(vec![1.1_f32, 0.9, 1.05], 3, &Device::Cpu).unwrap()),
        affine_bias: Some(Tensor::from_vec(vec![0.1_f32, -0.2, 0.05], 3, &Device::Cpu).unwrap()),
    };
    let rx = Tensor::from_vec(
        (0..24).map(|i| (i as f32 * 0.4).sin() + 2.0).collect(),
        (2, 4, 3),
        &Device::Cpu,
    )
    .unwrap();
    let (normed, stats) = revin.norm(&rx).unwrap();
    let denormed = revin.denorm(&normed, &stats).unwrap();
    assert!(max_diff(&rx, &denormed) < 1e-5);
}

#[test]
fn mixprop_direction_and_gp_zero_growth_and_conv2d_grad() {
    let x = Var::from_tensor(
        &Tensor::from_vec(
            vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0],
            (1, 1, 2, 3),
            &Device::Cpu,
        )
        .unwrap(),
    )
    .unwrap();
    let w = Var::from_tensor(
        &Tensor::from_vec(vec![0.5_f32, -0.25], (1, 1, 1, 2), &Device::Cpu).unwrap(),
    )
    .unwrap();
    let b = Var::from_tensor(&Tensor::from_vec(vec![0.1_f32], 1, &Device::Cpu).unwrap()).unwrap();
    let y = conv2d_1xk_f32(x.as_tensor(), w.as_tensor(), Some(b.as_tensor()), 1).unwrap();
    let grads = y.sum_all().unwrap().backward().unwrap();
    assert!(grads.get(w.as_tensor()).is_some());
    assert!(grads.get(x.as_tensor()).is_some());

    let adj = Tensor::from_vec(vec![0.0_f32, 2.0, 0.0, 0.0], (2, 2), &Device::Cpu).unwrap();
    let mx = Tensor::from_vec(vec![1.0_f32, 3.0], (1, 1, 2, 1), &Device::Cpu).unwrap();
    let mp = MixProp {
        gdep: 1,
        alpha: 0.0,
        weight: Tensor::from_vec(vec![0.0_f32, 1.0], (1, 2, 1, 1), &Device::Cpu).unwrap(),
        bias: Tensor::zeros(1, candle_core::DType::F32, &Device::Cpu).unwrap(),
    };
    let out_f = mp
        .forward(&mx, &adj)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    // (A+I)/D = [[1/3, 2/3], [0, 1]] => row 0 = 1/3*1 + 2/3*3 = 7/3, row 1 = 3.0
    assert!((out_f[0] - 7.0 / 3.0).abs() < 1e-5);
    assert!((out_f[1] - 3.0).abs() < 1e-5);

    let gc = GraphConstructor {
        embedding1: Tensor::from_vec(
            vec![0.1_f32, 0.2, 0.3, 0.4, -0.2, 0.5, 0.1, -0.3],
            (2, 4),
            &Device::Cpu,
        )
        .unwrap(),
        embedding2: Tensor::from_vec(
            vec![-0.1_f32, 0.3, 0.2, -0.4, 0.4, -0.2, 0.3, 0.1],
            (2, 4),
            &Device::Cpu,
        )
        .unwrap(),
        linear1_w: Tensor::eye(4, candle_core::DType::F32, &Device::Cpu).unwrap(),
        linear1_b: Tensor::zeros(4, candle_core::DType::F32, &Device::Cpu).unwrap(),
        linear2_w: Tensor::eye(4, candle_core::DType::F32, &Device::Cpu).unwrap(),
        linear2_b: Tensor::zeros(4, candle_core::DType::F32, &Device::Cpu).unwrap(),
        k: 1,
        alpha: 3.0,
    };
    let a = gc.forward(&[0, 1]).unwrap();
    assert_eq!(a.dims(), &[2, 2]);

    let zero_gp = GpModule::new_zeros(GpModuleConfig {
        num_nodes: 2,
        seq_length: 4,
        out_dim: 0,
        layers: 1,
        kernel_set: vec![2, 3, 6, 7],
        kernel_size: 7,
        dilation_exponential: 2,
        conv_channels: 32,
        residual_channels: 32,
        skip_channels: 64,
        end_channels: 128,
        in_dim: 1,
        gcn_depth: 2,
        propalpha: 0.05,
        build_adj: false,
    })
    .unwrap();
    let zg_out = zero_gp
        .forward(
            &Tensor::zeros((2, 4, 2, 1), candle_core::DType::F32, &Device::Cpu).unwrap(),
            None,
            None,
            &gc,
        )
        .unwrap();
    assert_eq!(zg_out.dims(), &[2, 0, 2, 1]);
}

#[test]
fn top_n_gating_overflow_and_tie_break() {
    let gate = TopNGating {
        dim: 4,
        num_gates: 4,
        top_n: 2,
        eps: 1e-9,
        to_gates_weight: Tensor::from_vec(
            vec![
                8.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            (4, 4),
            &Device::Cpu,
        )
        .unwrap(),
        threshold_train: vec![1e-9, 0.2],
        threshold_eval: vec![1e-9, 0.2],
        capacity_factor_train: 1.25,
        capacity_factor_eval: 2.0,
    };
    let x = Tensor::ones((1, 12, 4), candle_core::DType::F32, &Device::Cpu).unwrap();
    let probs = Tensor::full(0.01_f32, (2, 1, 12), &Device::Cpu).unwrap();
    let out = gate.forward(&x, true, Some(&probs)).unwrap();
    assert_eq!(out.dispatch.dims(), &[1, 12, 4, 4]);
    let total_e0: f32 = out
        .dispatch
        .narrow(2, 0, 1)
        .unwrap()
        .sum_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    assert!(
        (total_e0 - 4.0).abs() < 1e-5,
        "expert 0 capacity=4, got {total_e0}"
    );
    assert!(out.balance_loss.to_scalar::<f32>().unwrap() > 0.0);
    assert!(out.router_z_loss.to_scalar::<f32>().unwrap() > 0.0);

    let ev = gate.forward(&x, false, Some(&probs)).unwrap();
    assert_eq!(ev.balance_loss.to_scalar::<f32>().unwrap(), 0.0);
    assert_eq!(ev.router_z_loss.to_scalar::<f32>().unwrap(), 0.0);

    let moe = SparseMoEBlock {
        moe: Moe {
            dim: 4,
            num_experts: 4,
            gate,
            experts: (0..4)
                .map(|_| Expert::new_identity_like(4).unwrap())
                .collect(),
            balance_loss_coef: 1e-2,
            router_z_loss_coef: 1e-3,
        },
        moe_prenorm: RmsNorm::ones(4).unwrap(),
        ff_before: Some(Expert::new_identity_like(4).unwrap()),
        ff_after: Some(Expert::new_identity_like(4).unwrap()),
    };
    let r = moe.forward(&x, false, Some(&probs)).unwrap();
    assert_eq!(r.outputs.dims(), &[1, 12, 4]);
}

#[test]
fn revin_norm_matches_pytorch_f32_sum_div_mean_on_constant_window() {
    let v = 0.9_f32;
    let expected_mean = ((12.0_f64 * (v as f64)) as f32) / 12.0_f32;
    assert_ne!(expected_mean.to_bits(), v.to_bits());
    let expected_stdev = (1e-5_f64).sqrt() as f32;

    let revin = RevIN {
        num_features: 3,
        eps: 1e-5,
        subtract_last: false,
        affine_weight: None,
        affine_bias: None,
    };
    let rx = Tensor::full(v, (1, 12, 3), &Device::Cpu).unwrap();
    let (_normed, stats) = revin.norm(&rx).unwrap();
    let anchors = stats
        .anchor
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let stdevs = stats.stdev.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert!(
        anchors
            .iter()
            .all(|a| a.to_bits() == expected_mean.to_bits())
    );
    assert!(
        stdevs
            .iter()
            .all(|s| s.to_bits() == expected_stdev.to_bits())
    );
}
