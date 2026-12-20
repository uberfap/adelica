use super::Enclosure;
use super::wide::{self, Wide};
use std::sync::OnceLock;

// Fixed-point scale. All products of two mantissa-scale values fit
// comfortably in u128. A log's integer part is added after division.
const Q: u128 = 1 << 60;
const TERMS: u128 = 20;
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
