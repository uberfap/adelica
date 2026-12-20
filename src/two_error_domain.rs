//! An outward-rounded applicability check, independent of the reported estimate.

use crate::FrobeniusResidual;
use std::cmp::Ordering;

#[derive(Clone, Copy)]
struct Interval {
    lo: f64,
    hi: f64,
}

// These intervals are nonnegative. On that half of the IEEE binary64
// grid, consecutive positive bit patterns are consecutive values.
// Keep the edition-2024 Rust 1.85 floor without next_up/next_down.
fn down(x: f64) -> f64 {
    debug_assert!(x >= 0.);
    if x == 0. {
        0.
    } else {
        f64::from_bits(x.to_bits() - 1)
    }
}

fn up(x: f64) -> f64 {
    debug_assert!(x >= 0.);
    if x == 0. {
        f64::from_bits(1)
    } else if x == f64::INFINITY {
        x
    } else {
        f64::from_bits(x.to_bits() + 1)
    }
}

impl Interval {
    fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }

    fn rounded(x: f64) -> Self {
        Self {
            lo: down(x),
            hi: up(x),
        }
    }

    fn add(self, b: Self) -> Self {
        Self {
            lo: down(self.lo + b.lo),
            hi: up(self.hi + b.hi),
        }
    }

    fn mul(self, b: Self) -> Self {
        Self {
            lo: down(self.lo * b.lo),
            hi: up(self.hi * b.hi),
        }
    }

    // Only positive denominator intervals are used.
    fn div(self, b: Self) -> Self {
        Self {
            lo: down(self.lo / b.hi),
            hi: up(self.hi / b.lo),
        }
    }
}

fn times_ln2(x: Interval) -> Interval {
    // The adjacent binary64 values bracket ln(2); for example, the
    // convergent positive series 2 sum_k 3^(-2k-1)/(2k+1) certifies this.
    x.mul(Interval::rounded(std::f64::consts::LN_2))
}

// All callers supply 0 <= x <= 0.7. After term 24, the remaining tail
// is smaller than twice the first omitted term (successive ratios < 1/2).
fn exp_minus_one(x: Interval) -> Interval {
    let mut term = x;
    let mut sum = x;
    for k in 2..=24 {
        term = term.mul(x).div(Interval::point(f64::from(k)));
        sum = sum.add(term);
    }
    let tail = term
        .mul(x)
        .div(Interval::point(25.))
        .mul(Interval::point(2.));
    Interval {
        lo: sum.lo,
        hi: up(sum.hi + tail.hi),
    }
}

fn power_of_two(exponent: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&exponent));
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

// Split a positive finite binary64 into m * 2^e with 1 <= m < 2.
// Rescaling a subnormal first preserves its significand exactly.
fn split(x: f64) -> (f64, i32) {
    if x < f64::MIN_POSITIVE {
        let (m, e) = split(x * power_of_two(52));
        return (m, e - 52);
    }
    let e = ((x.to_bits() >> 52) & 2047) as i32 - 1023;
    (x / power_of_two(e), e)
}

struct Scaled {
    interval: Interval,
    exponent: i128,
}

impl Scaled {
    fn mul(&mut self, b: Interval) {
        self.interval = self.interval.mul(b);
        let (_, e) = split(self.interval.hi);
        // Here the interval upper endpoint is normal. Both endpoints
        // stay near the upper scale during accumulation.
        let scale = power_of_two(e);
        self.interval.lo = down(self.interval.lo / scale);
        self.interval.hi /= scale;
        self.exponent += i128::from(e);
    }
}

fn scaled_less(a: f64, ae: i128, b: f64, be: i128) -> bool {
    if b == 0. {
        return false;
    }
    let (a, ea) = split(a);
    let (b, eb) = split(b);
    match (ae + i128::from(ea)).cmp(&(be + i128::from(eb))) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => a < b,
    }
}

/// Certify only the numerical strict-budget predicate from exact input
/// encodings, not a decomposition or a rounded output value.
/// Rearrange the predicate to 9 * residual² < support * (2^w - 1)²,
/// where w=q/(b+q). All comparison scales are kept separate.
pub(crate) fn strict_budget(
    factors: impl Iterator<Item = u32>,
    residual: FrobeniusResidual,
    b: u64,
    q: u64,
) -> bool {
    let (r, re) = match residual {
        FrobeniusResidual::Absolute(r) => {
            if r == 0. {
                return true;
            }
            let (m, e) = split(r);
            (Interval::point(m), i128::from(e))
        }
        FrobeniusResidual::Log2(x) => {
            // Support has at most usize::MAX factors of < 2^32,
            // and q/(b+q) is at least 2^-65. These cutoffs are loose.
            const LIMIT: f64 = f64::from_bits((1023 + 80) << 52);
            if x < -LIMIT {
                return true;
            }
            if x > LIMIT {
                return false;
            }
            let e = x.floor();
            let f = Interval::rounded(x - e);
            let f = Interval {
                lo: f.lo,
                hi: f.hi.min(1.),
            };
            (
                exp_minus_one(times_ln2(f)).add(Interval::point(1.)),
                e as i128,
            )
        }
    };
    let left = r.mul(r).mul(Interval::point(9.));
    let threshold = if b == 0 {
        Interval::point(1.)
    } else {
        let total = u128::from(b) + u128::from(q);
        let w = Interval::rounded(q as f64).div(Interval::rounded(total as f64));
        exp_minus_one(times_ln2(Interval {
            lo: w.lo,
            hi: w.hi.min(1.),
        }))
    };
    let mut right = Scaled {
        interval: Interval::point(1.),
        exponent: 0,
    };
    for d in factors.filter(|&d| d > 1) {
        right.mul(Interval::point(f64::from(d)));
    }
    right.mul(threshold.mul(threshold));
    scaled_less(left.hi, 2 * re, right.interval.lo, right.exponent)
}

#[cfg(test)]
mod tests {
    use super::{down, up};

    #[test]
    fn outward_rounding_steps_across_the_nonnegative_binary64_grid() {
        for (input, below, above) in [
            (
                0x0000_0000_0000_0000,
                0x0000_0000_0000_0000,
                0x0000_0000_0000_0001,
            ), // +0
            (
                0x8000_0000_0000_0000,
                0x0000_0000_0000_0000,
                0x0000_0000_0000_0001,
            ), // -0
            (
                0x0000_0000_0000_0001,
                0x0000_0000_0000_0000,
                0x0000_0000_0000_0002,
            ),
            (
                0x000f_ffff_ffff_ffff,
                0x000f_ffff_ffff_fffe,
                0x0010_0000_0000_0000,
            ), // largest subnormal
            (
                0x0010_0000_0000_0000,
                0x000f_ffff_ffff_ffff,
                0x0010_0000_0000_0001,
            ), // smallest normal
            (
                0x3ff0_0000_0000_0000,
                0x3fef_ffff_ffff_ffff,
                0x3ff0_0000_0000_0001,
            ), // 1
            (
                0x7fef_ffff_ffff_ffff,
                0x7fef_ffff_ffff_fffe,
                0x7ff0_0000_0000_0000,
            ), // largest finite
            (
                0x7ff0_0000_0000_0000,
                0x7fef_ffff_ffff_ffff,
                0x7ff0_0000_0000_0000,
            ), // infinity
        ] {
            let value = f64::from_bits(input);
            assert_eq!(down(value).to_bits(), below);
            assert_eq!(up(value).to_bits(), above);
        }
    }
}
