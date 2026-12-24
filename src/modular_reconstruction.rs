//! Bounded exact reconstruction from residues in validated prime fields.

use std::{cmp::Ordering, error, fmt, mem::size_of};

use crate::bigint::{BigInt, BigIntBudget, BigIntError};
use crate::explicit::{PrimeField, PrimeFieldError};

mod determinant;
pub use determinant::{
    DeterminantReconstruction, DeterminantReconstructionError, DeterminantReconstructionLimits,
    LaplacianMinorDeterminantError,
};

/// An exact modular reconstruction could not complete.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReconstructionError {
    /// An explicitly supplied modulus was not prime.
    Field(PrimeFieldError),
    /// The caller supplied a residue outside the canonical interval.
    NoncanonicalResidue {
        /// Prime modulus.
        modulus: u64,
        /// Supplied residue; it must be smaller than the modulus.
        residue: u64,
    },
    /// A prime can occur at most once.
    DuplicatePrime(u64),
    /// The retained congruence limit was exhausted.
    CongruenceLimit(usize),
    /// A magnitude bound was negative, or a denominator bound/value was zero.
    InvalidBound,
    /// The product is not strictly above the required uniqueness threshold.
    InsufficientModulus,
    /// No integer or reduced rational in the specified bounds matches the data.
    NoBoundedCandidate,
    /// Independent replay did not match a computed candidate.
    ReplayMismatch,
    /// An exact integer operation exhausted its arithmetic or allocation budget.
    Arithmetic(BigIntError),
}

impl fmt::Display for ReconstructionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Field(err) => err.fmt(f),
            Self::NoncanonicalResidue { modulus, residue } => {
                write!(f, "residue {residue} is not canonical modulo {modulus}")
            }
            Self::DuplicatePrime(p) => write!(f, "prime {p} already appears in the reconstruction"),
            Self::CongruenceLimit(n) => {
                write!(f, "the reconstruction admits at most {n} congruences")
            }
            Self::InvalidBound => write!(f, "invalid signed magnitude or denominator bound"),
            Self::InsufficientModulus => {
                write!(f, "the modulus product does not establish uniqueness")
            }
            Self::NoBoundedCandidate => write!(
                f,
                "no candidate in the supplied bounds matches the residues"
            ),
            Self::ReplayMismatch => write!(f, "computed candidate failed exact congruence replay"),
            Self::Arithmetic(err) => err.fmt(f),
        }
    }
}

impl error::Error for ReconstructionError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Field(err) => Some(err),
            Self::Arithmetic(err) => Some(err),
            _ => None,
        }
    }
}

impl From<BigIntError> for ReconstructionError {
    fn from(err: BigIntError) -> Self {
        Self::Arithmetic(err)
    }
}

/// One checked prime-field observation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrimeCongruence {
    field: PrimeField,
    residue: u64,
}

impl PrimeCongruence {
    /// The validated prime field of this observation.
    pub fn field(&self) -> PrimeField {
        self.field
    }
    /// The canonical residue in the field.
    pub fn residue(&self) -> u64 {
        self.residue
    }
}

/// A reduced fraction with positive denominator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReconstructedRational {
    numerator: i128,
    denominator: u64,
}

impl ReconstructedRational {
    /// The signed numerator. Its magnitude is at most the supplied u64 cap.
    pub fn numerator(&self) -> i128 {
        self.numerator
    }
    /// The positive denominator.
    pub fn denominator(&self) -> u64 {
        self.denominator
    }
}

/// Incremental Chinese remainder accumulation for distinct validated primes.
///
/// The representative lies in `[0, modulus_product)` and matches every
/// retained observation. An unsuccessful insertion never changes these
/// data, although it can consume part of the caller's arithmetic budget.
#[derive(Debug, Eq, PartialEq)]
pub struct ModularReconstruction {
    max_congruences: usize,
    representative: BigInt,
    modulus_product: BigInt,
    congruences: Vec<PrimeCongruence>,
}

impl ModularReconstruction {
    /// Begin with the empty residue system (representative zero, product one).
    pub fn new(
        max_congruences: usize,
        budget: &mut BigIntBudget,
    ) -> Result<Self, ReconstructionError> {
        Ok(Self {
            max_congruences,
            representative: BigInt::zero(),
            modulus_product: BigInt::from_u64(1, budget)?,
            congruences: Vec::new(),
        })
    }

    /// The unique canonical representative of the combined congruence.
    pub fn representative(&self) -> &BigInt {
        &self.representative
    }
    /// The product of all retained distinct prime moduli.
    pub fn modulus_product(&self) -> &BigInt {
        &self.modulus_product
    }
    /// Checked input observations in insertion order, available for replay.
    pub fn congruences(&self) -> &[PrimeCongruence] {
        &self.congruences
    }

    /// Validate a modulus and atomically add its canonical residue.
    ///
    /// For callers reusing a checked field, [Self::add_prime] avoids
    /// repeating validation and its fixed worst-case work charge.
    pub fn add_congruence(
        &mut self,
        modulus: u64,
        residue: u64,
        budget: &mut BigIntBudget,
    ) -> Result<(), ReconstructionError> {
        self.check_room()?;
        // At most twelve 64-bit exponentiations, at most 63 additional
        // modular squarings per base, and the small-prime screen.
        budget.charge_work(2_400)?;
        let field = PrimeField::new(modulus).map_err(ReconstructionError::Field)?;
        self.add_prime(field, residue, budget)
    }

    /// Atomically add one observation in a previously validated prime field.
    pub fn add_prime(
        &mut self,
        field: PrimeField,
        residue: u64,
        budget: &mut BigIntBudget,
    ) -> Result<(), ReconstructionError> {
        self.check_room()?;
        let p = field.modulus();
        if residue >= p {
            return Err(ReconstructionError::NoncanonicalResidue {
                modulus: p,
                residue,
            });
        }
        let product = self.modulus_product.mod_u64(p, budget)?;
        if product == 0 {
            // The product contains only accepted primes, so p divides it
            // exactly when the same prime has previously been used.
            return Err(ReconstructionError::DuplicatePrime(p));
        }
        let old_residue = self.representative.mod_u64(p, budget)?;
        budget.charge_work(2)?;
        let difference = field.subtract(residue, old_residue);
        let adjustment = if product == 1 || difference == 0 {
            difference
        } else {
            // Binary inversion in the prime field has at most 127 modular
            // products/squares, then one product for the correction.
            budget.charge_work(128)?;
            field
                .divide(difference, product)
                .map_err(ReconstructionError::Field)?
        };
        let term = self.modulus_product.checked_mul_u64(adjustment, budget)?;
        let combined = self.representative.checked_add(&term, budget)?;
        let modulus_product = self.modulus_product.checked_mul_u64(p, budget)?;

        if self.congruences.len() == self.congruences.capacity() {
            let capacity = self
                .congruences
                .len()
                .saturating_mul(2)
                .max(4)
                .min(self.max_congruences);
            let bytes = capacity
                .checked_mul(size_of::<PrimeCongruence>())
                .ok_or(BigIntError::ByteLimit)?;
            budget.charge_bytes(bytes)?;
            self.congruences
                .try_reserve_exact(capacity - self.congruences.len())
                .map_err(|_| BigIntError::AllocationFailed)?;
        }
        self.representative = combined;
        self.modulus_product = modulus_product;
        self.congruences.push(PrimeCongruence { field, residue });
        Ok(())
    }

    fn check_room(&self) -> Result<(), ReconstructionError> {
        if self.congruences.len() >= self.max_congruences {
            Err(ReconstructionError::CongruenceLimit(self.max_congruences))
        } else {
            Ok(())
        }
    }

    /// Replay an integer directly against every retained prime congruence.
    ///
    /// This does not certify a magnitude bound or uniqueness by itself.
    pub fn matches_integer(
        &self,
        value: &BigInt,
        budget: &mut BigIntBudget,
    ) -> Result<bool, ReconstructionError> {
        for observation in &self.congruences {
            budget.charge_work(1)?;
            if value.mod_u64(observation.field.modulus(), budget)? != observation.residue {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Replay a rational value directly under every retained prime.
    ///
    /// If a prime divides the denominator then this rational is not
    /// admissible and the result is false. A zero denominator is an error.
    /// No reconstruction or comparison to the combined representative is used.
    pub fn matches_rational(
        &self,
        numerator: i128,
        denominator: u64,
        budget: &mut BigIntBudget,
    ) -> Result<bool, ReconstructionError> {
        if denominator == 0 {
            return Err(ReconstructionError::InvalidBound);
        }
        for observation in &self.congruences {
            budget.charge_work(3)?;
            let field = observation.field;
            let p = field.modulus();
            let den = field.reduce(denominator);
            let num = numerator.rem_euclid(i128::from(p)) as u64;
            if den == 0 || field.multiply(observation.residue, den) != num {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Recover and independently replay the unique integer `|x| <= bound`.
    ///
    /// Requires strictly more than twice the nonnegative bound in combined
    /// modulus. Even a small-looking representative is never returned if
    /// that uniqueness threshold has not been met.
    pub fn reconstruct_signed(
        &self,
        bound: &BigInt,
        budget: &mut BigIntBudget,
    ) -> Result<BigInt, ReconstructionError> {
        if bound.is_negative() {
            return Err(ReconstructionError::InvalidBound);
        }
        let threshold = bound.checked_mul_u64(2, budget)?;
        if self.modulus_product.checked_cmp(&threshold, budget)? != Ordering::Greater {
            return Err(ReconstructionError::InsufficientModulus);
        }
        let candidate = if self.representative.checked_cmp(bound, budget)? != Ordering::Greater {
            self.representative.checked_clone(budget)?
        } else {
            let negative_magnitude = self
                .modulus_product
                .checked_sub(&self.representative, budget)?;
            if negative_magnitude.checked_cmp(bound, budget)? == Ordering::Greater {
                return Err(ReconstructionError::NoBoundedCandidate);
            }
            negative_magnitude.into_negated()
        };
        if !self.matches_integer(&candidate, budget)? {
            return Err(ReconstructionError::ReplayMismatch);
        }
        Ok(candidate)
    }

    /// Recover the unique reduced fraction within unsigned magnitude caps.
    ///
    /// The denominator cap must be positive, and the accumulated modulus
    /// must be strictly greater than twice the product of the caps.
    /// A budget error is inconclusive, unlike a missing bounded candidate.
    pub fn reconstruct_rational(
        &self,
        numerator_bound: u64,
        denominator_bound: u64,
        budget: &mut BigIntBudget,
    ) -> Result<ReconstructedRational, ReconstructionError> {
        if denominator_bound == 0 {
            return Err(ReconstructionError::InvalidBound);
        }
        let bound = BigInt::from_u64(numerator_bound, budget)?;
        let threshold = bound
            .checked_mul_u64(denominator_bound, budget)?
            .checked_mul_u64(2, budget)?;
        if self.modulus_product.checked_cmp(&threshold, budget)? != Ordering::Greater {
            return Err(ReconstructionError::InsufficientModulus);
        }
        if numerator_bound == 0 && !self.representative.is_zero() {
            return Err(ReconstructionError::NoBoundedCandidate);
        }

        // If a normalized solution exists, bounded rational reconstruction
        // finds it at the first Euclidean remainder <= numerator_bound.
        // Track the magnitude and alternating sign of its Bezout coefficient
        // of the representative without materializing oversized coefficients.
        let mut previous = self.modulus_product.checked_clone(budget)?;
        let mut remainder = self.representative.checked_clone(budget)?;
        let mut previous_denominator = 0;
        let mut denominator = 1;
        let mut negative = false;
        while remainder.checked_cmp(&bound, budget)? == Ordering::Greater {
            budget.charge_work(4)?;
            let (quotient, next) = previous.checked_div_rem(&remainder, budget)?;
            let cap = (denominator_bound - previous_denominator) / denominator;
            let q = quotient
                .try_to_u64()
                .filter(|&q| q <= cap)
                .ok_or(ReconstructionError::NoBoundedCandidate)?;
            // The cap proves this recurrence fits and is <= denominator_bound.
            let new_denominator = q * denominator + previous_denominator;
            previous_denominator = denominator;
            denominator = new_denominator;
            negative = !negative;
            previous = remainder;
            remainder = next;
        }
        let magnitude = remainder
            .try_to_u64()
            .ok_or(ReconstructionError::ReplayMismatch)?;
        if gcd(magnitude, denominator, budget)? != 1 {
            return Err(ReconstructionError::NoBoundedCandidate);
        }
        let numerator = if negative {
            -i128::from(magnitude)
        } else {
            i128::from(magnitude)
        };
        if !self.matches_rational(numerator, denominator, budget)? {
            return Err(ReconstructionError::ReplayMismatch);
        }
        Ok(ReconstructedRational {
            numerator,
            denominator,
        })
    }
}

fn gcd(mut a: u64, mut b: u64, budget: &mut BigIntBudget) -> Result<u64, BigIntError> {
    while b != 0 {
        budget.charge_work(1)?;
        (a, b) = (b, a % b);
    }
    Ok(a)
}
