//! Exact scalar queries on already verified Smith factors.

use std::{cmp::Ordering, mem::size_of};

use crate::bigint::{BigInt, BigIntBudget, BigIntError};

use super::CongruentRankError;

pub(super) fn admit_modulus(
    modulus: &BigInt,
    budget: &BigIntBudget,
) -> Result<(), CongruentRankError> {
    if modulus.is_negative() || modulus.try_to_u64().is_some_and(|value| value < 2) {
        return Err(CongruentRankError::InvalidModulus);
    }
    admit_limbs(modulus, budget)
}

fn admit_limbs(value: &BigInt, budget: &BigIntBudget) -> Result<(), CongruentRankError> {
    if value.limb_len() > budget.limits().max_limbs {
        return Err(BigIntError::LimbLimit.into());
    }
    Ok(())
}

fn count_work(n: usize, budget: &mut BigIntBudget) -> Result<(), BigIntError> {
    budget.charge_work(u64::try_from(n).map_err(|_| BigIntError::WorkLimit)?)
}

fn admit_factors(factors: &[BigInt], budget: &mut BigIntBudget) -> Result<(), CongruentRankError> {
    count_work(factors.len(), budget)?;
    for (index, factor) in factors.iter().enumerate() {
        // Public callers reach here only with a computed or replay-verified
        // Smith form. The positivity check also keeps zero out of valuation.
        if factor.is_zero() || factor.is_negative() {
            return Err(CongruentRankError::InvalidFactor(index));
        }
        admit_limbs(factor, budget)?;
    }
    Ok(())
}

pub(super) fn minimum_rank(
    factors: &[BigInt],
    modulus: &BigInt,
    budget: &mut BigIntBudget,
) -> Result<usize, CongruentRankError> {
    admit_modulus(modulus, budget)?;
    admit_factors(factors, budget)?;
    let word = modulus.try_to_u64();
    for (index, factor) in factors.iter().enumerate() {
        budget.charge_work(1)?;
        let divisible = if let Some(word) = word {
            factor.mod_u64(word, budget)? == 0
        } else {
            match factor.checked_cmp(modulus, budget)? {
                Ordering::Less => false,
                Ordering::Equal => true,
                Ordering::Greater => factor.checked_div_rem(modulus, budget)?.1.is_zero(),
            }
        };
        // A verified Smith chain has d_i dividing d_{i+1}; after the
        // first q-divisible factor, every subsequent factor is q-divisible.
        if divisible {
            return Ok(index);
        }
    }
    Ok(factors.len())
}

pub(super) fn valuations(
    factors: &[BigInt],
    modulus: u64,
    budget: &mut BigIntBudget,
) -> Result<Vec<usize>, CongruentRankError> {
    admit_factors(factors, budget)?;
    let bytes = factors
        .len()
        .checked_mul(size_of::<usize>())
        .ok_or(BigIntError::ByteLimit)?;
    budget.charge_bytes(bytes)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(factors.len())
        .map_err(|_| BigIntError::AllocationFailed)?;
    let mut divisor = None;
    for factor in factors {
        values.push(valuation(factor, modulus, &mut divisor, budget)?);
    }
    Ok(values)
}

fn increment(exponent: &mut usize) -> Result<(), CongruentRankError> {
    *exponent = exponent
        .checked_add(1)
        .ok_or(CongruentRankError::PrecisionOverflow)?;
    Ok(())
}

fn valuation(
    factor: &BigInt,
    modulus: u64,
    divisor: &mut Option<BigInt>,
    budget: &mut BigIntBudget,
) -> Result<usize, CongruentRankError> {
    // All callers supply a validated prime modulus and positive factors.
    debug_assert!(modulus >= 2 && !factor.is_zero() && !factor.is_negative());
    let mut exponent = 0usize;
    let mut quotient = None;
    loop {
        budget.charge_work(1)?;
        let value = quotient.as_ref().unwrap_or(factor);
        if let Some(mut word) = value.try_to_u64() {
            while word.checked_rem(modulus) == Some(0) {
                budget.charge_work(1)?;
                word /= modulus;
                increment(&mut exponent)?;
            }
            return Ok(exponent);
        }
        if value.mod_u64(modulus, budget)? != 0 {
            return Ok(exponent);
        }
        // Keep the prime as a word on the nondivisible branch. A factor
        // divisible by it is at least as wide as the allocation below.
        if divisor.is_none() {
            *divisor = Some(BigInt::from_u64(modulus, budget)?);
        }
        let p = divisor
            .as_ref()
            .expect("the positive divisor was just initialized");
        let (next, remainder) = value.checked_div_rem(p, budget)?;
        debug_assert!(remainder.is_zero() && !next.is_zero());
        quotient = Some(next);
        increment(&mut exponent)?;
    }
}
