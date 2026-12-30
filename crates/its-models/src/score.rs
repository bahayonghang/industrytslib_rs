//! 相同验证集按平方和比较，只有报告的均值舍入到 f64。
//! 先算浮点残差或平方都会丢失小项，仅补偿求和不能防止候选顺序逆转。

use its_core::{Error, RunContext};

fn invalid(field: &str, reason: &str) -> Error {
    Error::new("invalid_score", field, "squared_error", reason)
}

// 每个有限 f64 都是 2^-1074 的整数倍，整数部分最多 2098 位。
// 差的平方最多 4198 位，再为样本数留一个机器字。
const WORDS: usize = (4198 + usize::BITS as usize).div_ceil(64);

/// 预测值与目标值的精确平方误差和。只有目标数相同，平方和的次序才等于均方误差的次序。
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SquaredErrorSum([u64; WORDS]);

// 返回带符号的有效位和相对 2^-1074 的左移量。非正规数没有隐含的最高位。
fn parts(value: f64) -> (i128, usize) {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as usize;
    let fraction = bits & ((1 << 52) - 1);
    let magnitude = i128::from(fraction | (u64::from(exponent != 0) << 52));
    let sign = if value.is_sign_negative() { -1 } else { 1 };
    (sign * magnitude, exponent.saturating_sub(1))
}

// 两个有效位的乘积（含二倍交叉项）至多 107 位，未对齐时最多跨三个字。
// 每个切片最多有 isize::MAX / 8 项，每个字每项最多加三个 u64，i128 足以延迟进位。
fn add(words: &mut [i128; WORDS], product: i128, shift: usize) {
    let first = shift / 64;
    let offset = shift % 64;
    let value = product.unsigned_abs();
    let sign = product.signum();
    words[first] += sign * i128::from((value << offset) as u64);
    let rest = value >> (64 - offset);
    words[first + 1] += sign * i128::from(rest as u64);
    words[first + 2] += sign * (rest >> 64) as i128;
}

impl SquaredErrorSum {
    /// 同时返回可排序的平方和与按实际目标数计算的均方误差。
    pub fn measure(
        prediction: &[f64],
        target: &[f64],
        ctx: &RunContext,
    ) -> Result<(Self, f64), Error> {
        ctx.check()?;
        if target.is_empty() || prediction.len() != target.len() {
            return Err(invalid("prediction", "验证预测与目标形状不匹配"));
        }
        let mut words = [0i128; WORDS];
        for (i, (&y, &t)) in prediction.iter().zip(target).enumerate() {
            if i.is_multiple_of(4096) {
                ctx.check()?;
            }
            if !t.is_finite() {
                return Err(invalid("target", "验证目标必须为有限数"));
            }
            if !y.is_finite() {
                return Err(invalid("mse", "验证预测必须为有限数"));
            }
            let (a, x) = parts(y);
            let (b, z) = parts(t);
            add(&mut words, a * a, x * 2);
            add(&mut words, b * b, z * 2);
            add(&mut words, -2 * a * b, x + z);
        }
        let mut score = [0; WORDS];
        let mut carry = 0;
        for (limb, value) in score.iter_mut().rev().zip(words) {
            let sum = carry + value;
            *limb = sum as u64;
            carry = sum >> 64;
        }
        debug_assert_eq!(carry, 0);
        ctx.check()?;
        let sum = Self(score);
        let mean = sum.mean(target.len())?;
        Ok((sum, mean))
    }

    fn mean(&self, count: usize) -> Result<f64, Error> {
        // 以 2^-2148 为单位做长除法。比较用高位在前的字序，取位时改为低位在前。
        let mut quotient = [0; WORDS];
        let mut remainder = 0u128;
        for (&word, slot) in self.0.iter().zip(quotient.iter_mut().rev()) {
            let value = (remainder << 64) | u128::from(word);
            *slot = (value / count as u128) as u64;
            remainder = value % count as u128;
        }
        let Some(top) = quotient.iter().rposition(|&v| v != 0) else {
            return Ok(0.);
        };
        let bits = top * 64 + 64 - quotient[top].leading_zeros() as usize;
        // 正规数保留 53 位；非正规数的最低位固定在 2^-1074。
        let shift = bits.saturating_sub(53).max(1074);
        let guard = shift - 1;
        let index = guard / 64;
        let pair = u128::from(quotient[index]) | (u128::from(quotient[index + 1]) << 64);
        let kept = (pair >> (guard % 64)) as u64;
        let sticky = remainder != 0
            || quotient[..index].iter().any(|&v| v != 0)
            || quotient[index] & ((1u64 << (guard % 64)) - 1) != 0;
        let round = kept & 1 != 0 && (sticky || kept & 2 != 0);
        let encoded = (((shift - 1074) as u64) << 52) + (kept >> 1) + u64::from(round);
        if encoded >= f64::INFINITY.to_bits() {
            return Err(invalid("mse", "验证均方误差超出有限数范围"));
        }
        Ok(f64::from_bits(encoded))
    }
}
