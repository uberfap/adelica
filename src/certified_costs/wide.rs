use std::cmp::Ordering;

// Largest required integer is (dx² + dy²) in units of 2^-2148, below
// 2^4199. Coordinate terms and sums of binary64 edges are smaller.
const LIMBS: usize = 66;
const MAX_BITS: u64 = 0x7fef_ffff_ffff_ffff;

#[derive(Clone, Eq, PartialEq)]
pub(crate) struct Wide([u64; LIMBS]);

impl Wide {
    pub(crate) fn zero() -> Self {
        Self([0; LIMBS])
    }

    pub(crate) fn shifted(value: u128, shift: usize) -> Self {
        let mut result = Self::zero();
        result.add_shifted(value, shift);
        result
    }

    pub(crate) fn add_shifted(&mut self, value: u128, shift: usize) {
        let index = shift / 64;
        let offset = shift % 64;
        let [lo, hi] = [value as u64, (value >> 64) as u64];
        self.add_word(index, lo << offset);
        self.add_word(index + 1, hi << offset);
        if offset != 0 {
            self.add_word(index + 1, lo >> (64 - offset));
            self.add_word(index + 2, hi >> (64 - offset));
        }
    }

    pub(crate) fn add_scaled_count(&mut self, count: u128, mantissa: u64, shift: usize) {
        let factor = u128::from(mantissa);
        self.add_shifted(u128::from(count as u64) * factor, shift);
        self.add_shifted((count >> 64) * factor, shift + 64);
    }

    fn add_word(&mut self, mut index: usize, mut value: u64) {
        while value != 0 {
            let (total, carry) = self.0[index].overflowing_add(value);
            self.0[index] = total;
            value = u64::from(carry);
            index += 1;
        }
    }

    pub(crate) fn sub_assign(&mut self, rhs: &Self) {
        let mut borrow = false;
        for (lhs, rhs) in self.0.iter_mut().zip(rhs.0) {
            let (a, borrow_a) = lhs.overflowing_sub(rhs);
            let (b, borrow_b) = a.overflowing_sub(u64::from(borrow));
            *lhs = b;
            borrow = borrow_a || borrow_b;
        }
        assert!(!borrow, "nonnegative wide difference");
    }

    pub(crate) fn cmp(&self, rhs: &Self) -> Ordering {
        self.0.iter().rev().cmp(rhs.0.iter().rev())
    }

    pub(crate) fn bit_len(&self) -> usize {
        self.0
            .iter()
            .rposition(|&x| x != 0)
            .map_or(0, |i| i * 64 + (64 - self.0[i].leading_zeros() as usize))
    }

    // Only called when the kept suffix is at most 61 bits. Return the
    // top bits after the shift and whether any lower bit was discarded.
    pub(crate) fn top_after_shift(&self, shift: usize) -> (u64, bool) {
        let index = shift / 64;
        let offset = shift % 64;
        let lo = self.0[index] >> offset;
        let mut lost = self.0[..index].iter().any(|&limb| limb != 0);
        if offset == 0 {
            (lo, lost)
        } else {
            lost |= (self.0[index] << (64 - offset)) != 0;
            (lo | (self.0[index + 1] << (64 - offset)), lost)
        }
    }
}

// Decode |x| = mantissa * 2^(shift - 1074). Callers validate finite
// data (Point already does); negative zero has mantissa zero.
pub(crate) fn parts(x: f64) -> (u128, usize) {
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as usize;
    let fraction = bits & ((1 << 52) - 1);
    let implicit = u64::from(exponent != 0) << 52;
    (u128::from(implicit | fraction), exponent.max(1) - 1)
}

pub(crate) fn add_float(sum: &mut Wide, x: f64) {
    let (m, s) = parts(x);
    sum.add_shifted(m, s);
}

// Order against the exact nonnegative target, whether or not its
// representation is dyadic (the distance comparator squares candidates).
pub(crate) fn bracket(cmp: impl Fn(f64) -> Ordering) -> Option<(f64, f64)> {
    match cmp(f64::MAX) {
        Ordering::Greater => return None,
        Ordering::Equal => return Some((f64::MAX, f64::MAX)),
        Ordering::Less => {}
    }
    let (mut lo, mut hi) = (0, MAX_BITS - 1);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let x = f64::from_bits(mid);
        match cmp(x) {
            Ordering::Less => hi = mid - 1,
            Ordering::Equal => return Some((x, x)),
            Ordering::Greater => lo = mid,
        }
    }
    let x = f64::from_bits(lo);
    Some((
        x,
        if cmp(x).is_eq() {
            x
        } else {
            f64::from_bits(lo + 1)
        },
    ))
}

// With input in units of 2^(-1074 - extra_shift), compare each
// candidate by shifting its ordinary exact integer representation.
pub(crate) fn round(value: &Wide, extra_shift: usize) -> Option<(f64, f64)> {
    bracket(|candidate| {
        let (m, s) = parts(candidate);
        value.cmp(&Wide::shifted(m, s + extra_shift))
    })
}

pub(crate) fn add(x: f64, y: f64) -> Option<(f64, f64)> {
    let mut total = Wide::zero();
    add_float(&mut total, x);
    add_float(&mut total, y);
    round(&total, 0)
}

pub(crate) fn mul(x: f64, y: f64) -> Option<(f64, f64)> {
    let (m, s) = parts(x);
    let (n, t) = parts(y);
    round(&Wide::shifted(m * n, s + t), 1074)
}

pub(crate) fn times_integer(x: f64, n: u128) -> Option<(f64, f64)> {
    let (m, s) = parts(x);
    let mut total = Wide::shifted(m * u128::from(n as u64), s);
    total.add_shifted(m * (n >> 64), s + 64);
    round(&total, 0)
}

// Compare start + scale*k/2^grid_bits to limit exactly. k has at
// most 25 bits at the caller, so its product with a 53-bit mantissa fits.
pub(crate) fn scaled_add_cmp(
    start: f64,
    scale: f64,
    k: usize,
    grid_bits: usize,
    limit: f64,
) -> Ordering {
    let (m, s) = parts(scale);
    let mut total = Wide::shifted(m * (k as u128), s);
    let (a, q) = parts(start);
    total.add_shifted(a, q + grid_bits);
    let (n, t) = parts(limit);
    total.cmp(&Wide::shifted(n, t + grid_bits))
}

pub(crate) fn div(numerator: f64, denominator: f64) -> Option<(f64, f64)> {
    let (a, s) = parts(numerator);
    let (b, t) = parts(denominator);
    let target = Wide::shifted(a, s + 1074);
    bracket(|candidate| {
        let (m, q) = parts(candidate);
        target.cmp(&Wide::shifted(m * b, q + t))
    })
}

// Compare exact nonnegative endpoint differences in minimum-subnormal units.
pub(crate) fn positive_difference(x: f64, y: f64) -> (f64, f64) {
    if x <= y {
        return (0., 0.);
    }
    let (a, s) = parts(x);
    let (b, t) = parts(y);
    let mut value = Wide::shifted(a, s);
    value.sub_assign(&Wide::shifted(b, t));
    round(&value, 0).expect("a clamped difference is bounded by the first endpoint")
}
