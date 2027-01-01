#![cfg(feature = "mamba")]

use candle_core::{DType, Device, Tensor, Var};
use its_nn::mamba::{
    DataEmbedding, LayerNorm, MambaBlock, MambaBlockConfig, SeriesDecomp, SimpleRmsNorm,
    selective_scan_f32, sinusoidal_pe_1ld, softplus_f32,
};
use its_nn::revin::RevIN;

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    a.sub(b)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap()
}

fn det_tensor(shape: &[usize], seed: u64, scale: f32) -> Tensor {
    let total: usize = shape.iter().product();
    let mut s = seed;
    let mut vals = Vec::with_capacity(total);
    for _ in 0..total {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) * (1.0 / 8_388_608.0) - 1.0;
        vals.push(u * scale);
    }
    Tensor::from_vec(vals, shape, &Device::Cpu).unwrap()
}

#[test]
fn softplus_and_selective_scan_finite_difference_grads() {
    let xs = [-25.0_f32, -1.0, 0.0, 1.0, 25.0];
    let x_var = Var::from_slice(&xs, 5, &Device::Cpu).unwrap();
    let y = softplus_f32(x_var.as_tensor()).unwrap();
    let grads = y.sum_all().unwrap().backward().unwrap();
    let g = grads
        .get(x_var.as_tensor())
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    for (idx, &xv) in xs.iter().enumerate() {
        let want = 1.0 / (1.0 + (-xv).exp());
        assert!(g[idx].is_finite());
        assert!(
            (g[idx] - want).abs() < 1e-4,
            "x={xv}: got={} want={want}",
            g[idx]
        );
    }

    let u_var = Var::from_tensor(&det_tensor(&[2, 3, 5], 1, 0.6)).unwrap();
    let dt = det_tensor(&[2, 3, 5], 2, 0.4);
    let a = det_tensor(&[3, 4], 3, 0.3).abs().unwrap().neg().unwrap();
    let b = det_tensor(&[2, 4, 5], 4, 0.5);
    let c = det_tensor(&[2, 4, 5], 5, 0.5);
    let d_skip = det_tensor(&[3], 6, 0.2).affine(1.0, 1.0).unwrap();
    let z = det_tensor(&[2, 3, 5], 7, 0.5);
    let db = det_tensor(&[3], 8, 0.2).affine(1.0, -0.5).unwrap();

    let scan = selective_scan_f32(
        u_var.as_tensor(),
        &dt,
        &a,
        &b,
        &c,
        Some(&d_skip),
        Some(&z),
        Some(&db),
        true,
        None,
        true,
    )
    .unwrap();
    assert_eq!(scan.step_states.as_ref().unwrap().dims(), &[2, 3, 5, 4]);
    let grad = scan.out.sum_all().unwrap().backward().unwrap();
    let gu = grad
        .get(u_var.as_tensor())
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();

    let eps = 1e-3_f32;
    let base_u = u_var.as_tensor().to_vec3::<f32>().unwrap();
    for i in 0..5 {
        let mut up = base_u.clone();
        let mut um = base_u.clone();
        up[0][1][i] += eps;
        um[0][1][i] -= eps;
        let tp = Tensor::new(up, &Device::Cpu).unwrap();
        let tm = Tensor::new(um, &Device::Cpu).unwrap();
        let sp = selective_scan_f32(
            &tp,
            &dt,
            &a,
            &b,
            &c,
            Some(&d_skip),
            Some(&z),
            Some(&db),
            true,
            None,
            false,
        )
        .unwrap()
        .out
        .sum_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
        let sm = selective_scan_f32(
            &tm,
            &dt,
            &a,
            &b,
            &c,
            Some(&d_skip),
            Some(&z),
            Some(&db),
            true,
            None,
            false,
        )
        .unwrap()
        .out
        .sum_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
        let fd = (sp - sm) / (2.0 * eps);
        assert!(
            (gu[0][1][i] - fd).abs() < 2e-3,
            "step={i}: analytic={} fd={fd}",
            gu[0][1][i]
        );
    }
}

#[test]
fn mamba_block_chunk_parity_step_and_reset() {
    let cfg = MambaBlockConfig {
        d_model: 4,
        d_state: 3,
        d_conv: 4,
        expand: 2,
        dt_rank: 2,
        conv_bias: true,
        bias: false,
    };
    let di = cfg.d_inner().unwrap();
    let block = MambaBlock {
        in_proj_weight: det_tensor(&[di * 2, 4], 11, 0.25),
        in_proj_bias: None,
        conv1d_weight: det_tensor(&[di, 1, 4], 12, 0.25),
        conv1d_bias: Some(det_tensor(&[di], 13, 0.05)),
        x_proj_weight: det_tensor(&[2 + 6, di], 14, 0.2),
        dt_proj_weight: det_tensor(&[di, 2], 15, 0.2),
        dt_proj_bias: det_tensor(&[di], 16, 0.2).affine(1.0, -0.8).unwrap(),
        a_log: det_tensor(&[di, 3], 17, 0.3),
        d_skip: det_tensor(&[di], 18, 0.1).affine(1.0, 1.0).unwrap(),
        out_proj_weight: det_tensor(&[4, di], 19, 0.25),
        out_proj_bias: None,
        cfg,
    };

    let x_raw = det_tensor(&[2, 7, 4], 20, 0.8);
    let x_w = Var::from_tensor(&x_raw).unwrap();
    let w = block
        .forward_with_state(x_w.as_tensor(), None, None, false)
        .unwrap();
    let w_loss = w
        .out
        .sum_all()
        .unwrap()
        .add(&w.ssm_state.sum_all().unwrap())
        .unwrap();
    let w_ig = w_loss
        .backward()
        .unwrap()
        .get(x_w.as_tensor())
        .unwrap()
        .clone();

    let x_c = Var::from_tensor(&x_raw).unwrap();
    let c1 = block
        .forward_with_state(&x_c.as_tensor().narrow(1, 0, 3).unwrap(), None, None, false)
        .unwrap();
    let c2 = block
        .forward_with_state(
            &x_c.as_tensor().narrow(1, 3, 4).unwrap(),
            Some(&c1.conv_state),
            Some(&c1.ssm_state),
            false,
        )
        .unwrap();
    let c_out = Tensor::cat(&[&c1.out, &c2.out], 1).unwrap();
    let c_loss = c_out
        .sum_all()
        .unwrap()
        .add(&c2.ssm_state.sum_all().unwrap())
        .unwrap();
    let c_ig = c_loss
        .backward()
        .unwrap()
        .get(x_c.as_tensor())
        .unwrap()
        .clone();

    assert!(max_abs_diff(&w.out, &c_out) < 1e-5);
    assert!(max_abs_diff(&w.conv_state, &c2.conv_state) < 1e-5);
    assert!(max_abs_diff(&w.ssm_state, &c2.ssm_state) < 1e-5);
    assert!(max_abs_diff(&w_ig, &c_ig) < 1e-5);

    let mut cs = Tensor::zeros((2, di, 4), DType::F32, &Device::Cpu).unwrap();
    let mut ss = Tensor::zeros((2, di, 3), DType::F32, &Device::Cpu).unwrap();
    let mut step_outs = Vec::new();
    for t in 0..7 {
        let xt = x_raw.narrow(1, t, 1).unwrap();
        let (so, ncs, nss) = block.step(&xt, &cs, &ss).unwrap();
        cs = ncs;
        ss = nss;
        step_outs.push(so);
    }
    let refs: Vec<&Tensor> = step_outs.iter().collect();
    let step_all = Tensor::cat(&refs, 1).unwrap();
    assert!(max_abs_diff(&step_all, &w.out) < 1e-5);
    assert!(max_abs_diff(&cs, &w.conv_state) < 1e-5);
    assert!(max_abs_diff(&ss, &w.ssm_state) < 1e-5);

    let xa = x_raw.affine(2.0, 2.0).unwrap();
    let dirty = block.forward_with_state(&xa, None, None, false).unwrap();
    let dirty_b = block
        .forward_with_state(
            &x_raw,
            Some(&dirty.conv_state),
            Some(&dirty.ssm_state),
            false,
        )
        .unwrap();
    let zero_c = Tensor::zeros((2, di, 4), DType::F32, &Device::Cpu).unwrap();
    let zero_s = Tensor::zeros((2, di, 3), DType::F32, &Device::Cpu).unwrap();
    let reset_b = block
        .forward_with_state(&x_raw, Some(&zero_c), Some(&zero_s), false)
        .unwrap();
    assert_eq!(max_abs_diff(&reset_b.out, &w.out), 0.0);
    assert!(max_abs_diff(&dirty_b.out, &w.out) > 1e-4);
}

#[test]
fn layers_revin_subtract_last_and_decomp() {
    let x = det_tensor(&[2, 8, 3], 30, 1.0);
    let revin = RevIN {
        num_features: 3,
        eps: 1e-5,
        subtract_last: true,
        affine_weight: Some(Tensor::ones(3, DType::F32, &Device::Cpu).unwrap()),
        affine_bias: Some(Tensor::zeros(3, DType::F32, &Device::Cpu).unwrap()),
    };
    let (normed, stats) = revin.norm(&x).unwrap();
    let last_normed = normed.narrow(1, 7, 1).unwrap();
    assert!(
        last_normed
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
            < 1e-6
    );
    let back = revin.denorm(&normed, &stats).unwrap();
    assert!(max_abs_diff(&x, &back) < 1e-5);

    let (seas, trend) = SeriesDecomp { kernel_size: 3 }.forward(&x).unwrap();
    assert!(max_abs_diff(&seas.add(&trend).unwrap(), &x) < 1e-6);

    let emb = DataEmbedding {
        token_conv_weight: det_tensor(&[6, 3, 3], 31, 0.2),
        pe: sinusoidal_pe_1ld(16, 6, &Device::Cpu).unwrap(),
        temporal_weight: det_tensor(&[6, 4], 32, 0.2),
    };
    let mark = det_tensor(&[2, 8, 4], 33, 0.5);
    let e_out = emb.forward(&x, Some(&mark)).unwrap();
    assert_eq!(e_out.dims(), &[2, 8, 6]);

    let ln = LayerNorm {
        weight: Tensor::ones(6, DType::F32, &Device::Cpu).unwrap(),
        bias: Tensor::zeros(6, DType::F32, &Device::Cpu).unwrap(),
        eps: 1e-5,
    };
    assert_eq!(ln.forward(&e_out).unwrap().dims(), &[2, 8, 6]);
    let rms = SimpleRmsNorm {
        weight: Tensor::ones(6, DType::F32, &Device::Cpu).unwrap(),
        eps: 1e-5,
    };
    assert_eq!(rms.forward(&e_out).unwrap().dims(), &[2, 8, 6]);
}
