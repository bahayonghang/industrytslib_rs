//! NumPy `RandomState`（MT19937）与 scikit-learn `xorshift32` 的精确实现。

use its_core::Error;

use super::invalid;

const MT_N: usize = 624;
const MT_M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;

/// 与 `numpy.random.RandomState(seed)` 单整型初始化完全一致的 MT19937。
#[derive(Clone, Debug)]
pub struct Mt19937 {
    mt: [u32; MT_N],
    mti: usize,
}

impl Mt19937 {
    pub fn new(seed: u32) -> Self {
        let mut mt = [0u32; MT_N];
        mt[0] = seed;
        for i in 1..MT_N {
            let prev = mt[i - 1];
            mt[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self { mt, mti: MT_N }
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.mti >= MT_N {
            for kk in 0..MT_N {
                let y = (self.mt[kk] & UPPER_MASK) | (self.mt[(kk + 1) % MT_N] & LOWER_MASK);
                self.mt[kk] = self.mt[(kk + MT_M) % MT_N] ^ (y >> 1) ^ if y & 1 != 0 {
                    MATRIX_A
                } else {
                    0
                };
            }
            self.mti = 0;
        }
        let mut y = self.mt[self.mti];
        self.mti += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// 对应 `rk_interval` / `RandomState.randint(0, high)`（`high` 为开区间上界）。
    pub fn randint_u32(&mut self, high: u32) -> Result<u32, Error> {
        if high == 0 {
            return Err(invalid("random_state", "randint 上界必须大于 0"));
        }
        let range = high - 1;
        if range == 0 {
            return Ok(0);
        }
        let mask = u32::MAX >> range.leading_zeros();
        loop {
            let value = self.next_u32() & mask;
            if value <= range {
                return Ok(value);
            }
        }
    }

    /// 对应 `RandomState.randint(0, high)` 且 `high <= 2^31 - 1`。
    pub fn randint_i32(&mut self, high: i32) -> Result<i32, Error> {
        if high <= 0 {
            return Err(invalid("random_state", "randint 上界必须为正整数"));
        }
        Ok(self.randint_u32(high as u32)? as i32)
    }

    /// 对应 `RandomState.randint(0, high, dtype=np.uint64)`（覆盖 `u32::MAX` 以内）。
    pub fn randint_u64(&mut self, high: u64) -> Result<u64, Error> {
        if high == 0 {
            return Err(invalid("random_state", "randint 上界必须大于 0"));
        }
        let range = high - 1;
        if range == 0 {
            return Ok(0);
        }
        if range <= u64::from(u32::MAX) {
            let mask = u32::MAX >> (range as u32).leading_zeros();
            loop {
                let value = self.next_u32() & mask;
                if u64::from(value) <= range {
                    return Ok(u64::from(value));
                }
            }
        }
        let mask = u64::MAX >> range.leading_zeros();
        loop {
            let hi = u64::from(self.next_u32());
            let lo = u64::from(self.next_u32());
            let value = ((hi << 32) | lo) & mask;
            if value <= range {
                return Ok(value);
            }
        }
    }

    /// 对应 `RandomState.random_sample()`（53 位 `[0, 1)` 均匀浮点）。
    pub fn random_sample(&mut self) -> f64 {
        let a = f64::from(self.next_u32() >> 5);
        let b = f64::from(self.next_u32() >> 6);
        (a * 67_108_864.0 + b) / 9_007_199_254_740_992.0
    }

    /// 对应 `RandomState.choice(len(weights), size, replace=True, p=weights/sum)`。
    pub fn choice_weighted(&mut self, weights: &[f64], size: usize) -> Result<Vec<usize>, Error> {
        if weights.is_empty() {
            return Err(invalid("sample_weight", "权重数组不能为空"));
        }
        let mut total = 0.0;
        for &w in weights {
            if !w.is_finite() || w < 0.0 {
                return Err(invalid("sample_weight", "样本权重必须为非负有限数"));
            }
            total += w;
        }
        if !total.is_finite() || total <= 0.0 {
            return Err(invalid("sample_weight", "样本权重总和必须为正有限数"));
        }
        let mut cdf = Vec::with_capacity(weights.len());
        let mut acc = 0.0;
        for &w in weights {
            acc += w / total;
            cdf.push(acc);
        }
        let norm = *cdf.last().expect("weights non-empty");
        for value in &mut cdf {
            *value /= norm;
        }
        let max_idx = weights.len() - 1;
        let mut out = Vec::with_capacity(size);
        for _ in 0..size {
            let u = self.random_sample();
            let idx = cdf.partition_point(|&c| c <= u).min(max_idx);
            out.push(idx);
        }
        Ok(out)
    }
}

/// 对应 scikit-learn `sklearn.utils._random.our_rand_r`：`xorshift32(13, 17, 5) & 0x7fffffff`。
#[derive(Clone, Copy, Debug)]
pub struct Xorshift32 {
    state: u32,
}

impl Xorshift32 {
    pub fn new(seed: u32) -> Self {
        Self {
            state: if seed == 0 { 1 } else { seed },
        }
    }

    pub fn next_draw(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x & 0x7fff_ffff
    }
}
