//! Exact-dyadic accumulators for lengths of unrounded difference-hull edges.
use super::{Enclosure, EnclosureError, Wide, wide};

pub(crate) struct CutLengthSum {
    lower: Wide,
    upper: Wide,
}

impl CutLengthSum {
    pub(crate) fn new() -> Self {
        Self {
            lower: Wide::zero(),
            upper: Wide::zero(),
        }
    }

    /// The two coordinates are each represented by four signed binary64 terms.
    pub(crate) fn add(&mut self, x: [f64; 4], y: [f64; 4]) {
        let squared = squared_norm(x, y);
        let (floor, shift, exact) = sqrt_bracket(&squared);
        self.lower.add_shifted(u128::from(floor), shift);
        self.upper
            .add_shifted(u128::from(floor) + u128::from(!exact), shift);
    }

    /// Clamped difference, then optionally halve, rounded just once into
    /// binary64. Each length sum may exceed binary64's exponent range.
    pub(crate) fn finish(&self, removed: &Self, shift: usize) -> Result<Enclosure, EnclosureError> {
        fn clamp_difference(a: &Wide, b: &Wide) -> Wide {
            if a.cmp(b).is_le() {
                Wide::zero()
            } else {
                let mut value = a.clone();
                value.sub_assign(b);
                value
            }
        }

        let lower = clamp_difference(&self.lower, &removed.upper);
        let upper = clamp_difference(&self.upper, &removed.lower);
        Ok(Enclosure {
            lower: wide::round(&lower, shift)
                .ok_or(EnclosureError::Unrepresentable)?
                .0,
            upper: wide::round(&upper, shift)
                .ok_or(EnclosureError::UnresolvedUpperBound)?
                .1,
        })
    }
}

fn squared_norm(x: [f64; 4], y: [f64; 4]) -> Wide {
    // Measured in units of 2^-2148, each term of each coordinate's
    // 4-by-4 expansion is below 2^4196 in absolute value. Each signed
    // subtotal of the two squares is therefore below 2^4201.
    let mut positive = Wide::zero();
    let mut negative = Wide::zero();
    for axis in [x, y] {
        let terms = axis.map(|value| {
            let (m, s) = wide::parts(value);
            (m, s, value.is_sign_negative())
        });
        for (i, &(a, s, sign)) in terms.iter().enumerate() {
            for (j, &(b, t, other_sign)) in terms.iter().enumerate().skip(i) {
                let target = if sign == other_sign {
                    &mut positive
                } else {
                    &mut negative
                };
                target.add_shifted(a * b, s + t + usize::from(i != j));
            }
        }
    }
    positive.sub_assign(&negative);
    positive
}

/// Return `(m, s, exact)`, where `m * 2^s <= sqrt(n)`; when inexact,
/// `(m + 1) * 2^s` is a strict upper bound. Mantissas have at most 64 bits.
fn sqrt_bracket(n: &Wide) -> (u64, usize, bool) {
    if n.bit_len() == 0 {
        return (0, 0, true);
    }
    let top = (n.bit_len() - 1) / 2;
    let shift = top.saturating_sub(62);
    let cmp = |m| {
        let m = u128::from(m);
        n.cmp(&Wide::shifted(m * m, 2 * shift))
    };
    let (mut lo, mut hi) = (0, (1_u64 << (top.min(62) + 1)) - 1);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if cmp(mid).is_lt() {
            hi = mid - 1;
        } else {
            lo = mid;
        }
    }
    (lo, shift, cmp(lo).is_eq())
}
