#![cfg(feature = "dlinear")]

use candle_core::{Device, Var};
use its_nn::decomposition::moving_average;

#[test]
fn nonfinite_trend_or_residual_is_not_a_decomposition() -> candle_core::Result<()> {
    let high = f32::MAX;
    for values in [&[high][..], &[0., -0.75 * high, high, -0.75 * high, 0.]] {
        let x = Var::from_slice(values, (1, values.len(), 1), &Device::Cpu)?;
        assert!(moving_average(&x, 3).is_err());
    }
    Ok(())
}

#[test]
fn replicated_edges_accumulate_gradients() -> candle_core::Result<()> {
    let input = Var::from_slice(&[0f32, 9., 3., 6.], (1, 4, 1), &Device::Cpu)?;
    let parts = moving_average(&input, 3)?;
    let flat = |t: &candle_core::Tensor| t.flatten_all()?.to_vec1::<f32>();
    assert_eq!(flat(&parts.padded)?, [0., 0., 9., 3., 6., 6.]);
    assert_eq!(flat(&parts.trend)?, [3., 4., 6., 5.]);
    assert_eq!(flat(&parts.residual)?, [-3., 5., -3., 1.]);
    let first = parts.trend.narrow(1, 0, 1)?.sum_all()?;
    let grads = first.backward()?;
    assert_eq!(
        flat(grads.get(&input).unwrap())?,
        [2. / 3., 1. / 3., 0., 0.]
    );
    assert!(moving_average(&input, 2).is_err());
    assert!(moving_average(&input, usize::MAX).is_err());
    Ok(())
}
