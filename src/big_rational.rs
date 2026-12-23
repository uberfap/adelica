//! Bounded exact rational arithmetic built on the existing checked integers.
//!
//! Every value has a reduced signed numerator and a positive denominator;
//! zero has the unique representation 0/1. Neither arithmetic operators nor
//! allocating Clone/Display are implemented. The caller shares a
//! [BigIntBudget] across construction, operations and decimal conversion.
//! Work and requested allocation charges are cumulative and never refunded.
//! Intermediate integer limb limits can reject a computation whose final
//! reduced fraction would otherwise fit; there is no approximation fallback.

use std::cmp::Ordering;

use crate::bigint::{BigInt, BigIntBudget, BigIntError};

/// Canonical exact rational number (arbitrary precision within caller limits).
///
/// Equality and borrowed inspection do not charge a budget. For bounded
/// numeric ordering use [Self::checked_cmp].
#[derive(Debug, Eq, PartialEq, Hash)]
pub struct BigRational {
    numerator: BigInt,
    denominator: BigInt,
}

fn admit(values: &[&BigInt], budget: &mut BigIntBudget) -> Result<(), BigIntError> {
    // At most four references per call. Charge the scalar operation even if
    // every integer is zero or an early identity avoids limb arithmetic.
    budget.charge_work(1)?;
    if values
        .iter()
        .any(|value| value.limb_len() > budget.limits().max_limbs)
    {
        return Err(BigIntError::LimbLimit);
    }
    Ok(())
}

// Every caller uses a nonzero divisor known to divide value exactly (a GCD
// or a divisor of a previously computed GCD).
fn exact_quotient(
    value: &BigInt,
    divisor: &BigInt,
    budget: &mut BigIntBudget,
) -> Result<BigInt, BigIntError> {
    let (quotient, remainder) = value.checked_div_rem(divisor, budget)?;
    debug_assert!(remainder.is_zero());
    Ok(quotient)
}

impl BigRational {
    // Only call with coprime components and nonzero denominator.
    fn reduced(mut numerator: BigInt, mut denominator: BigInt) -> Self {
        debug_assert!(!denominator.is_zero());
        if denominator.is_negative() {
            numerator = numerator.into_negated();
            denominator = denominator.into_abs();
        }
        Self {
            numerator,
            denominator,
        }
    }

    /// Construct the unique zero, charging its denominator allocation.
    pub fn zero(budget: &mut BigIntBudget) -> Result<Self, BigIntError> {
        budget.charge_work(1)?;
        Ok(Self {
            numerator: BigInt::zero(),
            denominator: BigInt::from_u64(1, budget)?,
        })
    }

    /// Reduce a signed numerator and a nonzero signed denominator.
    ///
    /// Negative denominators are accepted and their sign is transferred to
    /// the numerator. The borrowed input integers are never modified.
    pub fn from_ratio(
        numerator: &BigInt,
        denominator: &BigInt,
        budget: &mut BigIntBudget,
    ) -> Result<Self, BigIntError> {
        admit(&[numerator, denominator], budget)?;
        if denominator.is_zero() {
            return Err(BigIntError::DivisionByZero);
        }
        if numerator.is_zero() {
            return Self::zero(budget);
        }
        let shared = numerator.checked_gcd(denominator, budget)?;
        Ok(Self::reduced(
            exact_quotient(numerator, &shared, budget)?,
            exact_quotient(denominator, &shared, budget)?,
        ))
    }

    /// Embed an arbitrary-precision integer exactly.
    pub fn from_integer(value: &BigInt, budget: &mut BigIntBudget) -> Result<Self, BigIntError> {
        admit(&[value], budget)?;
        Ok(Self {
            numerator: value.checked_clone(budget)?,
            denominator: BigInt::from_u64(1, budget)?,
        })
    }

    /// Construct a ratio from signed 128-bit components, including MIN.
    ///
    /// A zero denominator is invalid. The reduced components need not fit
    /// signed i128 after moving a negative denominator's sign.
    pub fn from_i128(
        numerator: i128,
        denominator: i128,
        budget: &mut BigIntBudget,
    ) -> Result<Self, BigIntError> {
        let n = BigInt::from_i128(numerator, budget)?;
        let d = BigInt::from_i128(denominator, budget)?;
        Self::from_ratio(&n, &d, budget)
    }

    /// Parse each component in the checked canonical signed-decimal integer
    /// grammar, then reduce the ratio and normalize the denominator sign.
    pub fn parse_decimal_parts(
        numerator: &str,
        denominator: &str,
        budget: &mut BigIntBudget,
    ) -> Result<Self, BigIntError> {
        let n = BigInt::parse_decimal(numerator, budget)?;
        let d = BigInt::parse_decimal(denominator, budget)?;
        Self::from_ratio(&n, &d, budget)
    }

    /// Return canonical decimal numerator and denominator strings.
    /// Both formatting operations share the supplied budget.
    pub fn to_decimal_parts(
        &self,
        budget: &mut BigIntBudget,
    ) -> Result<(String, String), BigIntError> {
        self.admit_one(budget)?;
        Ok((
            self.numerator.to_decimal(budget)?,
            self.denominator.to_decimal(budget)?,
        ))
    }

    /// The canonical signed numerator.
    pub fn numerator(&self) -> &BigInt {
        &self.numerator
    }

    /// The canonical strictly positive denominator.
    pub fn denominator(&self) -> &BigInt {
        &self.denominator
    }

    /// Whether this fraction is zero.
    pub fn is_zero(&self) -> bool {
        self.numerator.is_zero()
    }

    /// Whether this fraction is negative.
    pub fn is_negative(&self) -> bool {
        self.numerator.is_negative()
    }

    /// Negate a consumed fraction without allocating (as for BigInt).
    pub fn into_negated(mut self) -> Self {
        self.numerator = self.numerator.into_negated();
        self
    }

    fn admit_one(&self, budget: &mut BigIntBudget) -> Result<(), BigIntError> {
        admit(&[&self.numerator, &self.denominator], budget)
    }

    fn admit_both(&self, rhs: &Self, budget: &mut BigIntBudget) -> Result<(), BigIntError> {
        admit(
            &[
                &self.numerator,
                &self.denominator,
                &rhs.numerator,
                &rhs.denominator,
            ],
            budget,
        )
    }

    /// Copy the two reduced integer components using checked allocations.
    pub fn checked_clone(&self, budget: &mut BigIntBudget) -> Result<Self, BigIntError> {
        self.admit_one(budget)?;
        Ok(Self {
            numerator: self.numerator.checked_clone(budget)?,
            denominator: self.denominator.checked_clone(budget)?,
        })
    }

    /// Exact addition, reducing common denominator factors before products.
    pub fn checked_add(&self, rhs: &Self, budget: &mut BigIntBudget) -> Result<Self, BigIntError> {
        self.combine(rhs, false, budget)
    }

    /// Exact subtraction, reducing common denominator factors before products.
    pub fn checked_sub(&self, rhs: &Self, budget: &mut BigIntBudget) -> Result<Self, BigIntError> {
        self.combine(rhs, true, budget)
    }

    fn combine(
        &self,
        rhs: &Self,
        subtract: bool,
        budget: &mut BigIntBudget,
    ) -> Result<Self, BigIntError> {
        self.admit_both(rhs, budget)?;
        if rhs.is_zero() {
            return self.checked_clone(budget);
        }
        if self.is_zero() {
            let value = rhs.checked_clone(budget)?;
            return Ok(if subtract {
                value.into_negated()
            } else {
                value
            });
        }

        // If d1=g*a and d2=g*b, gcd(a,b)=1. The numerator n1*b ± n2*a
        // is coprime to a and b because the inputs were reduced. Hence only
        // factors in g can still divide it.
        let g = self.denominator.checked_gcd(&rhs.denominator, budget)?;
        let a = exact_quotient(&self.denominator, &g, budget)?;
        let b = exact_quotient(&rhs.denominator, &g, budget)?;
        let left = self.numerator.checked_mul(&b, budget)?;
        let right = rhs.numerator.checked_mul(&a, budget)?;
        let n = if subtract {
            left.checked_sub(&right, budget)?
        } else {
            left.checked_add(&right, budget)?
        };
        if n.is_zero() {
            return Self::zero(budget);
        }

        let cancel = n.checked_gcd(&g, budget)?;
        Ok(Self::reduced(
            exact_quotient(&n, &cancel, budget)?,
            a.checked_mul(&exact_quotient(&rhs.denominator, &cancel, budget)?, budget)?,
        ))
    }

    /// Exact multiplication with numerator/denominator cross-cancellation.
    pub fn checked_mul(&self, rhs: &Self, budget: &mut BigIntBudget) -> Result<Self, BigIntError> {
        self.admit_both(rhs, budget)?;
        if self.is_zero() || rhs.is_zero() {
            return Self::zero(budget);
        }
        let g = self.numerator.checked_gcd(&rhs.denominator, budget)?;
        let h = rhs.numerator.checked_gcd(&self.denominator, budget)?;
        let left_n = exact_quotient(&self.numerator, &g, budget)?;
        let right_n = exact_quotient(&rhs.numerator, &h, budget)?;
        let left_d = exact_quotient(&self.denominator, &h, budget)?;
        let right_d = exact_quotient(&rhs.denominator, &g, budget)?;
        Ok(Self::reduced(
            left_n.checked_mul(&right_n, budget)?,
            left_d.checked_mul(&right_d, budget)?,
        ))
    }

    /// Exact division with cross-cancellation, rejecting a zero divisor.
    pub fn checked_div(&self, rhs: &Self, budget: &mut BigIntBudget) -> Result<Self, BigIntError> {
        self.admit_both(rhs, budget)?;
        if rhs.is_zero() {
            return Err(BigIntError::DivisionByZero);
        }
        if self.is_zero() {
            return Self::zero(budget);
        }
        let g = self.numerator.checked_gcd(&rhs.numerator, budget)?;
        let h = self.denominator.checked_gcd(&rhs.denominator, budget)?;
        let left_n = exact_quotient(&self.numerator, &g, budget)?;
        let right_n = exact_quotient(&rhs.numerator, &g, budget)?;
        let left_d = exact_quotient(&self.denominator, &h, budget)?;
        let right_d = exact_quotient(&rhs.denominator, &h, budget)?;
        Ok(Self::reduced(
            left_n.checked_mul(&right_d, budget)?,
            left_d.checked_mul(&right_n, budget)?,
        ))
    }

    /// The exact multiplicative inverse of a nonzero fraction.
    pub fn checked_reciprocal(&self, budget: &mut BigIntBudget) -> Result<Self, BigIntError> {
        self.admit_one(budget)?;
        if self.is_zero() {
            return Err(BigIntError::DivisionByZero);
        }
        Ok(Self::reduced(
            self.denominator.checked_clone(budget)?,
            self.numerator.checked_clone(budget)?,
        ))
    }

    /// Exact numeric ordering without growing intermediate cross products.
    ///
    /// Compare successive integer quotients of the two absolute fractions,
    /// reversing order after each reciprocal step. The Euclidean remainder
    /// decreases, so all integer values remain within the admitted input
    /// limb cap; execution can still exhaust cumulative work or bytes.
    pub fn checked_cmp(
        &self,
        rhs: &Self,
        budget: &mut BigIntBudget,
    ) -> Result<Ordering, BigIntError> {
        self.admit_both(rhs, budget)?;
        if self.is_negative() != rhs.is_negative() {
            return Ok(rhs.is_negative().cmp(&self.is_negative()));
        }
        if self.is_zero() || rhs.is_zero() {
            // At this point neither operand can be negative unless both are.
            return Ok(rhs.is_zero().cmp(&self.is_zero()));
        }

        let mut a = self.numerator.checked_clone(budget)?.into_abs();
        let mut b = self.denominator.checked_clone(budget)?;
        let mut c = rhs.numerator.checked_clone(budget)?.into_abs();
        let mut d = rhs.denominator.checked_clone(budget)?;
        let mut reverse = self.is_negative();
        loop {
            budget.charge_work(1)?;
            let (q, r) = a.checked_div_rem(&b, budget)?;
            let (s, t) = c.checked_div_rem(&d, budget)?;
            let order = q.checked_cmp(&s, budget)?;
            let terminal = if order != Ordering::Equal {
                Some(order)
            } else if r.is_zero() || t.is_zero() {
                Some(t.is_zero().cmp(&r.is_zero()))
            } else {
                None
            };
            if let Some(order) = terminal {
                return Ok(if reverse { order.reverse() } else { order });
            }
            (a, b) = (b, r);
            (c, d) = (d, t);
            reverse = !reverse;
        }
    }
}
