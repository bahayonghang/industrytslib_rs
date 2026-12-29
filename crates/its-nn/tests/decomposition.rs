#![cfg(feature = "dlinear")]

use candle_core::{Device, Var};
use its_nn::decomposition::moving_average;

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
    Ok(())
}
