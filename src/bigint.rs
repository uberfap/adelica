//! Opt-in signed integer arithmetic with explicit, cumulative resource limits.
//!
//! Values are normalized sign-magnitude integers with little-endian 32-bit
//! limbs. The empty magnitude is the only representation of zero. Arithmetic
//! and decimal conversion are checked methods, not unbounded operators.
//! Inspection and Rust ordering traits do not consume a budget; use
//! [`BigInt::checked_cmp`] if comparisons must count against shared limits.
//!
//! # Example
//!
//! ```
//! use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntLimits};
//!
//! let budget = &mut BigIntBudget::new(BigIntLimits::default());
//! let n = BigInt::parse_decimal("-18446744073709551617", budget)?;
//! let d = BigInt::from_u64(10, budget)?;
//! let (q, r) = n.checked_div_rem(&d, budget)?;
//! assert_eq!(q.try_to_i128(), Some(-1844674407370955161));
//! assert_eq!(r.try_to_i128(), Some(-7));
//! assert_eq!(n.mod_u64(10, budget)?, 3);
//! # Ok::<(), tensor_geometry::bigint::BigIntError>(())
//! ```

use std::{cmp::Ordering, error::Error, fmt, mem::size_of};

const LIMB_BITS: usize = u32::BITS as usize;
const DECIMAL_RADIX: u32 = 1_000_000_000;
const DECIMAL_WIDTH: usize = 9;

/// Limits for a sequence of checked operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BigIntLimits {
    /// Maximum normalized limb count of any operand or result.
    pub max_limbs: usize,
    /// Maximum aggregate logical loop units, including conservative precharges.
    pub max_work: u64,
    /// Maximum aggregate requested allocation bytes, including scratch and text.
    ///
    /// Reallocation counts the entire new requested capacity. This is neither
    /// a live memory counter nor a bound on allocator metadata or process RSS.
    pub max_bytes: usize,
}

impl Default for BigIntLimits {
    fn default() -> Self {
        Self {
            max_limbs: 256,
            max_work: 10_000_000,
            max_bytes: 8 * 1024 * 1024,
        }
    }
}

/// A mutable work and requested-allocation budget shared between operations.
///
/// Successful charges are never refunded, including on an arithmetic error or
/// a later failed charge. A charge that itself exceeds its limit does not
/// modify its counter. A failed operation does not return a partial integer.
#[derive(Debug)]
pub struct BigIntBudget {
    limits: BigIntLimits,
    work: u64,
    bytes: usize,
}

impl BigIntBudget {
    /// Start a fresh budget.
    pub const fn new(limits: BigIntLimits) -> Self {
        Self {
            limits,
            work: 0,
            bytes: 0,
        }
    }

    /// The fixed limits for this budget.
    pub const fn limits(&self) -> BigIntLimits {
        self.limits
    }

    /// The amount of logical work charged so far.
    pub const fn work_used(&self) -> u64 {
        self.work
    }

    /// The bytes of allocation capacity requested so far.
    pub const fn bytes_used(&self) -> usize {
        self.bytes
    }

    /// Charge logical work for a caller's enclosing algorithm.
    pub fn charge_work(&mut self, units: u64) -> Result<(), BigIntError> {
        self.work = self
            .work
            .checked_add(units)
            .filter(|&next| next <= self.limits.max_work)
            .ok_or(BigIntError::WorkLimit)?;
        Ok(())
    }

    /// Charge requested allocation bytes for the caller's enclosing algorithm.
    pub fn charge_bytes(&mut self, bytes: usize) -> Result<(), BigIntError> {
        self.bytes = self
            .bytes
            .checked_add(bytes)
            .filter(|&next| next <= self.limits.max_bytes)
            .ok_or(BigIntError::ByteLimit)?;
        Ok(())
    }

    fn work(&mut self, units: usize) -> Result<(), BigIntError> {
        self.charge_work(u64::try_from(units).map_err(|_| BigIntError::WorkLimit)?)
    }

    fn work_product(&mut self, left: usize, right: usize) -> Result<(), BigIntError> {
        self.work(left.checked_mul(right).ok_or(BigIntError::WorkLimit)?)
    }

    fn check_limbs(&self, len: usize) -> Result<(), BigIntError> {
        if len <= self.limits.max_limbs {
            Ok(())
        } else {
            Err(BigIntError::LimbLimit)
        }
    }

    fn reserve<T>(&mut self, vec: &mut Vec<T>, capacity: usize) -> Result<(), BigIntError> {
        if capacity <= vec.capacity() {
            return Ok(());
        }
        let bytes = capacity
            .checked_mul(size_of::<T>())
            .ok_or(BigIntError::ByteLimit)?;
        self.charge_bytes(bytes)?;
        // A reallocation may move the old elements, so count that traffic
        // separately from the arithmetic that caused the growth.
        self.work(vec.len())?;
        vec.try_reserve_exact(capacity - vec.len())
            .map_err(|_| BigIntError::AllocationFailed)
    }

    fn zeros(&mut self, len: usize) -> Result<Vec<u32>, BigIntError> {
        self.work(len)?;
        let mut limbs = Vec::new();
        self.reserve(&mut limbs, len)?;
        limbs.resize(len, 0);
        Ok(limbs)
    }
}

/// A checked operation's failure. No error carries a partial integer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BigIntError {
    /// An input or normalized result exceeded the limb cap.
    LimbLimit,
    /// The shared logical work allowance was exhausted.
    WorkLimit,
    /// The shared requested allocation byte allowance was exhausted.
    ByteLimit,
    /// The allocator could not reserve bounded capacity.
    AllocationFailed,
    /// Division or residue with zero divisor.
    DivisionByZero,
    /// Not canonical ASCII decimal (including leading zeros, plus or whitespace).
    InvalidDecimal,
}

impl fmt::Display for BigIntError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::LimbLimit => "integer limb limit exceeded",
            Self::WorkLimit => "integer work limit exceeded",
            Self::ByteLimit => "integer allocation byte limit exceeded",
            Self::AllocationFailed => "integer allocation failed",
            Self::DivisionByZero => "integer division by zero",
            Self::InvalidDecimal => "invalid canonical integer decimal",
        })
    }
}

impl Error for BigIntError {}

/// Canonical signed exact integer. There is deliberately no allocating
/// `Clone` implementation or implicit decimal formatting.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct BigInt {
    negative: bool,
    limbs: Vec<u32>,
}

fn trim(limbs: &mut Vec<u32>) {
    while limbs.last() == Some(&0) {
        limbs.pop();
    }
}

fn compare_magnitudes(left: &[u32], right: &[u32]) -> Ordering {
    left.len()
        .cmp(&right.len())
        .then_with(|| left.iter().rev().cmp(right.iter().rev()))
}

fn subtract_magnitudes_in_place(left: &mut [u32], right: &[u32]) {
    // Requires left >= right as unsigned integers (high zero limbs allowed).
    let mut borrow = false;
    for (i, limb) in left.iter_mut().enumerate() {
        let (diff, first) = limb.overflowing_sub(right.get(i).copied().unwrap_or(0));
        let (value, second) = diff.overflowing_sub(u32::from(borrow));
        *limb = value;
        borrow = first || second;
    }
    debug_assert!(!borrow);
}

fn divide_limb_in_place(limbs: &mut [u32], divisor: u32) -> u32 {
    let divisor = u64::from(divisor);
    let mut remainder = 0u64;
    for limb in limbs.iter_mut().rev() {
        let word = (remainder << LIMB_BITS) | u64::from(*limb);
        *limb = (word / divisor) as u32;
        remainder = word % divisor;
    }
    remainder as u32
}

impl BigInt {
    /// Zero, without allocating or using budget.
    pub const fn zero() -> Self {
        Self {
            negative: false,
            limbs: Vec::new(),
        }
    }

    fn from_magnitude(
        mut magnitude: u128,
        negative: bool,
        budget: &mut BigIntBudget,
    ) -> Result<Self, BigIntError> {
        let len = (u128::BITS - magnitude.leading_zeros()).div_ceil(u32::BITS) as usize;
        budget.check_limbs(len)?;
        budget.work(len)?;
        let mut limbs = Vec::new();
        budget.reserve(&mut limbs, len)?;
        for _ in 0..len {
            limbs.push(magnitude as u32);
            magnitude >>= LIMB_BITS;
        }
        Ok(Self {
            negative: negative && len != 0,
            limbs,
        })
    }

    /// Construct from an unsigned 64-bit integer.
    pub fn from_u64(value: u64, budget: &mut BigIntBudget) -> Result<Self, BigIntError> {
        Self::from_magnitude(u128::from(value), false, budget)
    }

    /// Construct from a signed 128-bit integer, including `i128::MIN`.
    pub fn from_i128(value: i128, budget: &mut BigIntBudget) -> Result<Self, BigIntError> {
        Self::from_magnitude(value.unsigned_abs(), value < 0, budget)
    }

    /// The number of canonical magnitude limbs.
    pub fn limb_len(&self) -> usize {
        self.limbs.len()
    }

    /// Whether this value is zero.
    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    /// Whether this value is strictly negative.
    pub const fn is_negative(&self) -> bool {
        self.negative
    }

    /// Negate the integer in place by consuming it, without allocation.
    pub fn into_negated(mut self) -> Self {
        self.negative = !self.is_zero() && !self.negative;
        self
    }

    /// Remove the sign by consuming the integer, without allocation.
    pub const fn into_abs(mut self) -> Self {
        self.negative = false;
        self
    }

    fn magnitude_u128(&self) -> Option<u128> {
        if self.limb_len() > (u128::BITS / u32::BITS) as usize {
            return None;
        }
        Some(
            self.limbs
                .iter()
                .rev()
                .fold(0, |acc, &limb| (acc << LIMB_BITS) | u128::from(limb)),
        )
    }

    /// Convert exactly if the signed value fits `i128`, inspecting at most four limbs.
    pub fn try_to_i128(&self) -> Option<i128> {
        let magnitude = self.magnitude_u128()?;
        if self.negative && magnitude == i128::MIN.unsigned_abs() {
            return Some(i128::MIN);
        }
        let value = i128::try_from(magnitude).ok()?;
        Some(if self.negative { -value } else { value })
    }

    /// Convert exactly if the value is nonnegative and fits `u64`.
    pub fn try_to_u64(&self) -> Option<u64> {
        if self.negative || self.limb_len() > (u64::BITS / u32::BITS) as usize {
            return None;
        }
        u64::try_from(self.magnitude_u128()?).ok()
    }

    /// Copy the integer, charging its stored limbs to the shared budget.
    pub fn checked_clone(&self, budget: &mut BigIntBudget) -> Result<Self, BigIntError> {
        budget.check_limbs(self.limb_len())?;
        budget.work(self.limb_len())?;
        let mut limbs = Vec::new();
        budget.reserve(&mut limbs, self.limb_len())?;
        limbs.extend_from_slice(&self.limbs);
        Ok(Self {
            negative: self.negative,
            limbs,
        })
    }

    fn check_both(&self, rhs: &Self, budget: &BigIntBudget) -> Result<(), BigIntError> {
        budget.check_limbs(self.limb_len().max(rhs.limb_len()))
    }

    fn compare_magnitude_checked(
        &self,
        rhs: &Self,
        budget: &mut BigIntBudget,
    ) -> Result<Ordering, BigIntError> {
        if self.limb_len() == rhs.limb_len() {
            budget.work(self.limb_len())?;
        }
        Ok(compare_magnitudes(&self.limbs, &rhs.limbs))
    }

    /// Budgeted comparison, including the worst-case scan of equal-length magnitudes.
    pub fn checked_cmp(
        &self,
        rhs: &Self,
        budget: &mut BigIntBudget,
    ) -> Result<Ordering, BigIntError> {
        self.check_both(rhs, budget)?;
        if self.negative != rhs.negative {
            return Ok(rhs.negative.cmp(&self.negative));
        }
        let ordering = self.compare_magnitude_checked(rhs, budget)?;
        Ok(if self.negative {
            ordering.reverse()
        } else {
            ordering
        })
    }

    fn finish(
        mut limbs: Vec<u32>,
        negative: bool,
        budget: &mut BigIntBudget,
    ) -> Result<Self, BigIntError> {
        budget.work(limbs.len())?;
        trim(&mut limbs);
        budget.check_limbs(limbs.len())?;
        if limbs.is_empty() {
            Ok(Self::zero())
        } else {
            Ok(Self { negative, limbs })
        }
    }

    fn add_with_sign(
        &self,
        rhs: &Self,
        rhs_negative: bool,
        budget: &mut BigIntBudget,
    ) -> Result<Self, BigIntError> {
        self.check_both(rhs, budget)?;
        if self.is_zero() {
            let mut answer = rhs.checked_clone(budget)?;
            answer.negative = !answer.is_zero() && rhs_negative;
            return Ok(answer);
        }
        if rhs.is_zero() {
            return self.checked_clone(budget);
        }
        if self.negative == rhs_negative {
            let len = self.limb_len().max(rhs.limb_len());
            let capacity = len.checked_add(1).ok_or(BigIntError::LimbLimit)?;
            budget.work(len)?;
            let mut limbs = budget.zeros(capacity)?;
            let mut carry = 0u64;
            for (i, limb) in limbs[..len].iter_mut().enumerate() {
                let sum = u64::from(self.limbs.get(i).copied().unwrap_or(0))
                    + u64::from(rhs.limbs.get(i).copied().unwrap_or(0))
                    + carry;
                *limb = sum as u32;
                carry = sum >> LIMB_BITS;
            }
            limbs[len] = carry as u32;
            Self::finish(limbs, self.negative, budget)
        } else {
            let (large, small, negative) = match self.compare_magnitude_checked(rhs, budget)? {
                Ordering::Less => (rhs, self, rhs_negative),
                Ordering::Equal => return Ok(Self::zero()),
                Ordering::Greater => (self, rhs, self.negative),
            };
            let mut result = large.checked_clone(budget)?.limbs;
            budget.work(result.len())?;
            subtract_magnitudes_in_place(&mut result, &small.limbs);
            Self::finish(result, negative, budget)
        }
    }

    /// Exact signed addition.
    pub fn checked_add(&self, rhs: &Self, budget: &mut BigIntBudget) -> Result<Self, BigIntError> {
        self.add_with_sign(rhs, rhs.negative, budget)
    }

    /// Exact signed subtraction.
    pub fn checked_sub(&self, rhs: &Self, budget: &mut BigIntBudget) -> Result<Self, BigIntError> {
        self.add_with_sign(rhs, !rhs.negative && !rhs.is_zero(), budget)
    }

    /// Exact signed schoolbook multiplication.
    pub fn checked_mul(&self, rhs: &Self, budget: &mut BigIntBudget) -> Result<Self, BigIntError> {
        self.check_both(rhs, budget)?;
        if self.is_zero() || rhs.is_zero() {
            return Ok(Self::zero());
        }
        let len = self
            .limb_len()
            .checked_add(rhs.limb_len())
            .ok_or(BigIntError::LimbLimit)?;
        // Nonzero n- and m-limb operands have at least n+m-1 product limbs.
        budget.check_limbs(len - 1)?;
        budget.work_product(self.limb_len(), rhs.limb_len())?;
        budget.work(self.limb_len())?;
        let mut limbs = budget.zeros(len)?;
        for (i, &left) in self.limbs.iter().enumerate() {
            let mut carry = 0u64;
            for (j, &right) in rhs.limbs.iter().enumerate() {
                let k = i + j;
                // (2^32-1)^2 + (2^32-1) + (2^32-1) <= u64::MAX.
                let sum = u64::from(left) * u64::from(right) + u64::from(limbs[k]) + carry;
                limbs[k] = sum as u32;
                carry = sum >> LIMB_BITS;
            }
            limbs[i + rhs.limb_len()] = carry as u32;
        }
        Self::finish(limbs, self.negative != rhs.negative, budget)
    }

    /// Exact signed multiplication by a machine word without storing the factor.
    pub fn checked_mul_u64(
        &self,
        rhs: u64,
        budget: &mut BigIntBudget,
    ) -> Result<Self, BigIntError> {
        let n = self.limb_len();
        budget.check_limbs(n)?;
        if self.is_zero() || rhs == 0 {
            return Ok(Self::zero());
        }
        let words = if rhs <= u64::from(u32::MAX) { 1 } else { 2 };
        let len = n.checked_add(words).ok_or(BigIntError::LimbLimit)?;
        budget.check_limbs(len - 1)?;
        budget.work(n)?;
        let mut limbs = budget.zeros(len)?;
        let mut carry = 0u128;
        for (i, &limb) in self.limbs.iter().enumerate() {
            let sum = u128::from(limb) * u128::from(rhs) + carry;
            limbs[i] = sum as u32;
            carry = sum >> LIMB_BITS;
        }
        limbs[n] = carry as u32;
        if words == 2 {
            limbs[n + 1] = (carry >> LIMB_BITS) as u32;
        }
        Self::finish(limbs, self.negative, budget)
    }

    /// Canonical nonnegative residue in `0..modulus`, including for negative inputs.
    pub fn mod_u64(&self, modulus: u64, budget: &mut BigIntBudget) -> Result<u64, BigIntError> {
        if modulus == 0 {
            return Err(BigIntError::DivisionByZero);
        }
        budget.check_limbs(self.limb_len())?;
        budget.work(self.limb_len())?;
        let mut residue = 0u128;
        for &limb in self.limbs.iter().rev() {
            residue = ((residue << LIMB_BITS) | u128::from(limb)) % u128::from(modulus);
        }
        let residue = residue as u64;
        Ok(if self.negative && residue != 0 {
            modulus - residue
        } else {
            residue
        })
    }

    /// Divide exactly with quotient truncated toward zero.
    ///
    /// The remainder is zero or has the dividend's sign and smaller magnitude
    /// than the divisor. A small-divisor path divides one limb at a time; the
    /// general path uses binary long division with bounded scratch.
    pub fn checked_div_rem(
        &self,
        rhs: &Self,
        budget: &mut BigIntBudget,
    ) -> Result<(Self, Self), BigIntError> {
        if rhs.is_zero() {
            return Err(BigIntError::DivisionByZero);
        }
        self.check_both(rhs, budget)?;
        let negative_quotient = self.negative != rhs.negative;
        match self.compare_magnitude_checked(rhs, budget)? {
            Ordering::Less => return Ok((Self::zero(), self.checked_clone(budget)?)),
            Ordering::Equal => {
                let quotient = Self::from_magnitude(1, negative_quotient, budget)?;
                return Ok((quotient, Self::zero()));
            }
            Ordering::Greater => {}
        }
        if rhs.limb_len() == 1 {
            let mut quotient = self.checked_clone(budget)?.limbs;
            budget.work(quotient.len())?;
            let residual = divide_limb_in_place(&mut quotient, rhs.limbs[0]);
            return Ok((
                Self::finish(quotient, negative_quotient, budget)?,
                Self::from_magnitude(u128::from(residual), self.negative, budget)?,
            ));
        }

        // After each processed bit, the remainder is below the divisor.
        // Shift-and-append needs at most one guard limb, and one subtraction
        // restores that invariant before visiting the next bit.
        let bit_len = |limbs: &[u32]| {
            let top = limbs[limbs.len() - 1];
            (limbs.len() - 1)
                .checked_mul(LIMB_BITS)
                .and_then(|n| n.checked_add((u32::BITS - top.leading_zeros()) as usize))
                .ok_or(BigIntError::WorkLimit)
        };
        let prefix_bits = bit_len(&rhs.limbs)? - 1;
        let quotient_bits = bit_len(&self.limbs)? - prefix_bits;
        let scratch = rhs
            .limb_len()
            .checked_add(1)
            .ok_or(BigIntError::LimbLimit)?;
        let units_per_bit = scratch
            .checked_mul(4)
            .and_then(|v| v.checked_add(2))
            .ok_or(BigIntError::WorkLimit)?;
        budget.work_product(quotient_bits, units_per_bit)?;
        let prefix_words = prefix_bits.div_ceil(LIMB_BITS);
        budget.work(prefix_words)?;
        let mut quotient = budget.zeros(quotient_bits.div_ceil(LIMB_BITS))?;
        let mut remainder = Vec::new();
        budget.reserve(&mut remainder, scratch)?;
        // The leading m-1 bits are strictly below an m-bit divisor. They form
        // the initial remainder, and all their quotient digits are zero.
        let skip_words = quotient_bits / LIMB_BITS;
        let skip_bits = quotient_bits % LIMB_BITS;
        for i in 0..prefix_words {
            let lower = self.limbs[skip_words + i] >> skip_bits;
            let upper = if skip_bits == 0 {
                0
            } else {
                self.limbs.get(skip_words + i + 1).copied().unwrap_or(0) << (LIMB_BITS - skip_bits)
            };
            remainder.push(lower | upper);
        }
        for bit in (0..quotient_bits).rev() {
            let mut carry = (self.limbs[bit / LIMB_BITS] >> (bit % LIMB_BITS)) & 1;
            for limb in &mut remainder {
                let next = *limb >> (u32::BITS - 1);
                *limb = (*limb << 1) | carry;
                carry = next;
            }
            if carry != 0 {
                remainder.push(carry);
            }
            if compare_magnitudes(&remainder, &rhs.limbs) != Ordering::Less {
                subtract_magnitudes_in_place(&mut remainder, &rhs.limbs);
                trim(&mut remainder);
                quotient[bit / LIMB_BITS] |= 1 << (bit % LIMB_BITS);
            }
        }
        Ok((
            Self::finish(quotient, negative_quotient, budget)?,
            Self::finish(remainder, self.negative, budget)?,
        ))
    }

    /// Nonnegative greatest common divisor; `gcd(0, 0) = 0`.
    pub fn checked_gcd(&self, rhs: &Self, budget: &mut BigIntBudget) -> Result<Self, BigIntError> {
        self.check_both(rhs, budget)?;
        if self.is_zero() {
            return Ok(rhs.checked_clone(budget)?.into_abs());
        }
        if rhs.is_zero() {
            return Ok(self.checked_clone(budget)?.into_abs());
        }
        let mut a = self.checked_clone(budget)?.into_abs();
        let mut b = rhs.checked_clone(budget)?.into_abs();
        while !b.is_zero() {
            let (_, remainder) = a.checked_div_rem(&b, budget)?;
            a = b;
            b = remainder;
        }
        Ok(a)
    }

    /// Parse canonical ASCII decimal, without surrounding whitespace or a plus sign.
    ///
    /// Zero is `"0"`. Leading zeros, negative zero and underscored input are
    /// rejected. Logical work is charged for all input bytes, including invalid
    /// input; a sufficiently tight budget can fail before syntax is inspected.
    pub fn parse_decimal(text: &str, budget: &mut BigIntBudget) -> Result<Self, BigIntError> {
        budget.work(text.len())?;
        let bytes = text.as_bytes();
        let (negative, digits) = match bytes.strip_prefix(b"-") {
            Some(digits) => (true, digits),
            None => (false, bytes),
        };
        match digits.first() {
            None => return Err(BigIntError::InvalidDecimal),
            Some(b'0') if !negative && digits.len() == 1 => return Ok(Self::zero()),
            Some(b'0') => return Err(BigIntError::InvalidDecimal),
            Some(_) => {}
        }
        if !digits.iter().all(u8::is_ascii_digit) {
            return Err(BigIntError::InvalidDecimal);
        }

        // 10 > 2^3, so any nonzero d-digit integer has at least
        // 3*(d-1)+1 bits. Reject impossible caps before making a buffer.
        let minimum_bits = (digits.len() - 1)
            .checked_mul(3)
            .and_then(|value| value.checked_add(1))
            .ok_or(BigIntError::LimbLimit)?;
        budget.check_limbs(minimum_bits.div_ceil(LIMB_BITS))?;
        let mut limbs = Vec::<u32>::new();
        let first = (digits.len() - 1) % DECIMAL_WIDTH + 1;
        let (prefix, mut rest) = digits.split_at(first);
        budget.work(digits.len())?;
        let read = |chunk: &[u8]| {
            chunk
                .iter()
                .fold(0u32, |acc, &digit| acc * 10 + u32::from(digit - b'0'))
        };
        budget.reserve(&mut limbs, 1)?;
        limbs.push(read(prefix));
        while let Some((chunk, remaining)) = rest.split_first_chunk::<DECIMAL_WIDTH>() {
            rest = remaining;
            budget.work(limbs.len().checked_add(1).ok_or(BigIntError::WorkLimit)?)?;
            let mut carry = u64::from(read(chunk));
            for limb in &mut limbs {
                let value = u64::from(*limb) * u64::from(DECIMAL_RADIX) + carry;
                *limb = value as u32;
                carry = value >> LIMB_BITS;
            }
            if carry != 0 {
                let len = limbs.len().checked_add(1).ok_or(BigIntError::LimbLimit)?;
                budget.check_limbs(len)?;
                if len > limbs.capacity() {
                    let capacity = limbs
                        .capacity()
                        .saturating_mul(2)
                        .min(budget.limits.max_limbs);
                    budget.reserve(&mut limbs, capacity.max(len))?;
                }
                limbs.push(carry as u32);
            }
        }
        debug_assert!(rest.is_empty());
        Ok(Self { negative, limbs })
    }

    /// Format canonical ASCII decimal, charging scratch and output capacity.
    pub fn to_decimal(&self, budget: &mut BigIntBudget) -> Result<String, BigIntError> {
        let n = self.limb_len();
        budget.check_limbs(n)?;
        let mut text = Vec::<u8>::new();
        if self.is_zero() {
            budget.work(1)?;
            budget.reserve(&mut text, 1)?;
            text.push(b'0');
        } else {
            // Each base-2^32 limb adds fewer than 10 decimal digits.
            let capacity = n
                .checked_mul(10)
                .and_then(|v| v.checked_add(usize::from(self.negative)))
                .ok_or(BigIntError::ByteLimit)?;
            let mut limbs = self.checked_clone(budget)?.limbs;
            budget.reserve(&mut text, capacity)?;
            while !limbs.is_empty() {
                budget.work_product(limbs.len(), 2)?;
                budget.work(DECIMAL_WIDTH)?;
                let mut digit_block = divide_limb_in_place(&mut limbs, DECIMAL_RADIX);
                trim(&mut limbs);
                for i in 0..DECIMAL_WIDTH {
                    if i != 0 && limbs.is_empty() && digit_block == 0 {
                        break;
                    }
                    text.push(b'0' + (digit_block % 10) as u8);
                    digit_block /= 10;
                }
            }
            if self.negative {
                text.push(b'-');
            }
            budget.work(text.len())?;
            text.reverse();
        }
        budget.work(text.len())?;
        Ok(String::from_utf8(text).expect("only ASCII digits and minus were generated"))
    }
}

impl Ord for BigInt {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.negative, other.negative) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (true, true) => compare_magnitudes(&other.limbs, &self.limbs),
            (false, false) => compare_magnitudes(&self.limbs, &other.limbs),
        }
    }
}

impl PartialOrd for BigInt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
