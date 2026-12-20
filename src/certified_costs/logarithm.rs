use super::Enclosure;
use super::wide::{self, Wide};
use std::sync::OnceLock;

// Fixed-point scale. All products of two mantissa-scale values fit
// comfortably in u128. A log's integer part is added after division.
pub(crate) const MANTISSA_BITS: usize = 60;
const Q: u128 = 1 << MANTISSA_BITS;
const TERMS: u128 = 20;
pub(crate) const EXP_GRID_BITS: usize = 16;
static LN_2: OnceLock<Fixed> = OnceLock::new();

#[derive(Clone, Copy)]
struct Fixed {
    lo: u128,
    hi: u128,
}

impl Fixed {
    fn mul(self, other: Self) -> Self {
        Self {
            lo: self.lo * other.lo / Q,
            hi: (self.hi * other.hi).div_ceil(Q),
        }
    }
}

fn ln(s: Fixed) -> Fixed {
    // At a fixed endpoint compute (s-1)/(s+1), increasing in s.
    let r = Fixed {
        lo: ((s.lo - Q) * Q) / (s.lo + Q),
        hi: ((s.hi - Q) * Q).div_ceil(s.hi + Q),
    };
    let r_squared = r.mul(r);
    let mut power = r;
    let (mut lo, mut hi) = (0, 0);
    for j in 0..TERMS {
        let denominator = 2 * j + 1;
        lo += power.lo / denominator;
        hi += power.hi.div_ceil(denominator);
        power = power.mul(r_squared);
    }
    // Actual r <= 1/3, so the positive tail after 20 terms in the
    // doubled series is smaller than 3^-40 < 2^-60.
    Fixed {
        lo: 2 * lo,
        hi: 2 * hi + 1,
    }
}

pub(crate) fn integer_log2(value: &Wide) -> Enclosure {
    scaled_log2(value, 0)
}

// The integer numerator is at least 2^shift. Subtract the exact
// integer shift before rounding the log interval to binary64.
pub(crate) fn scaled_log2(value: &Wide, shift: usize) -> Enclosure {
    let exponent = value.bit_len() - 1; // positive by construction below
    let normalized = if exponent > 60 {
        let (top, lost) = value.top_after_shift(exponent - 60);
        let lo = u128::from(top);
        Fixed {
            lo,
            hi: lo + u128::from(lost),
        }
    } else {
        let (m, _) = value.top_after_shift(0);
        let bound = u128::from(m) << (60 - exponent);
        Fixed {
            lo: bound,
            hi: bound,
        }
    };
    if normalized.lo == Q && normalized.hi == Q {
        // Bit lengths of counts fit exactly in a binary64 integer.
        return Enclosure::thin((exponent - shift) as f64);
    }
    let mantissa_ln = ln(normalized);
    let ln_two = LN_2.get_or_init(|| {
        ln(Fixed {
            lo: 2 * Q,
            hi: 2 * Q,
        })
    });
    let integer_part = ((exponent - shift) as u128) * Q;
    let lo = integer_part + mantissa_ln.lo * Q / ln_two.hi;
    let hi = integer_part + (mantissa_ln.hi * Q).div_ceil(ln_two.lo);
    // Translate Q60 units to 2^-1074 units before binary search.
    let lower = wide::round(&Wide::shifted(lo, 1014), 0).unwrap().0;
    let upper = wide::round(&Wide::shifted(hi, 1014), 0).unwrap().1;
    Enclosure { lower, upper }
}

/// Enclose 2^(-fraction / 2^EXP_GRID_BITS) in Q60. The fraction is
/// strictly less than a grid unit's whole denominator.
pub(crate) fn negative_exp2_fraction(fraction: usize) -> (u64, u64) {
    if fraction == 0 {
        return (Q as u64, Q as u64);
    }
    let numerator = (fraction as u128) << (MANTISSA_BITS - EXP_GRID_BITS);
    let fraction = Fixed {
        lo: numerator,
        hi: numerator,
    };
    let ln_two = LN_2.get_or_init(|| {
        ln(Fixed {
            lo: 2 * Q,
            hi: 2 * Q,
        })
    });
    let argument = fraction.mul(*ln_two);
    let mut term = Fixed { lo: Q, hi: Q };
    let (mut lower, mut upper) = (Q as i128, Q as i128);
    for j in 1..=21 {
        term = term.mul(argument);
        term.lo /= j;
        term.hi = term.hi.div_ceil(j);
        if j & 1 == 0 {
            lower += term.lo as i128;
            upper += term.hi as i128;
        } else {
            lower -= term.hi as i128;
            if j != 21 {
                upper -= term.lo as i128;
            }
        }
    }
    // The lower endpoint encloses the 21st (odd) partial sum below,
    // the upper encloses the 20th (even) partial sum above.
    (
        lower.max((Q / 2) as i128) as u64,
        upper.min(Q as i128) as u64,
    )
}
