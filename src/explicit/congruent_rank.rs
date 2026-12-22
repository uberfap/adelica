//! Finite-place approximation of checked integral matrices through Smith form.
//!
//! Minimum congruent-lift ranks are ranks over the rationals, even for
//! composite moduli. A prime profile records exact valuations, not a
//! rounded p-adic number. Neither path factors the modulus.

mod arithmetic;

use std::{error::Error, fmt, mem::size_of};

use crate::bigint::{BigInt, BigIntBudget, BigIntError};

use super::smith_normal_form::{admitted_entries, apply_smith_operation};
use super::{
    DenseMatrix, PrimeField, SmithNormalForm, SmithNormalFormError, SmithNormalFormLimits,
    SmithOperation, SparseMatrix,
};

/// An integral input supplied by the receiver of a Smith witness.
#[derive(Clone, Copy, Debug)]
pub enum CongruentRankMatrix<'a> {
    /// Checked row-major dense coefficients.
    Dense(&'a DenseMatrix),
    /// Checked sparse coefficients, with omitted entries equal to zero.
    Sparse(&'a SparseMatrix),
}

impl<'a> From<&'a DenseMatrix> for CongruentRankMatrix<'a> {
    fn from(matrix: &'a DenseMatrix) -> Self {
        Self::Dense(matrix)
    }
}

impl<'a> From<&'a SparseMatrix> for CongruentRankMatrix<'a> {
    fn from(matrix: &'a SparseMatrix) -> Self {
        Self::Sparse(matrix)
    }
}

impl CongruentRankMatrix<'_> {
    fn shape(self) -> (usize, usize) {
        match self {
            Self::Dense(matrix) => matrix.dimensions(),
            Self::Sparse(matrix) => matrix.dimensions(),
        }
    }

    fn verify(
        self,
        witness: CongruentRankWitness<'_>,
        limits: SmithNormalFormLimits,
        budget: &mut BigIntBudget,
    ) -> Result<(), SmithNormalFormError> {
        match self {
            Self::Dense(matrix) => matrix.verify_smith_normal_form(
                witness.invariant_factors,
                witness.operations,
                limits,
                budget,
            ),
            Self::Sparse(matrix) => matrix.verify_smith_normal_form(
                witness.invariant_factors,
                witness.operations,
                limits,
                budget,
            ),
        }
    }
}

/// Candidate positive Smith factors and a sequence of elementary integer operations.
///
/// These data alone are not verified. The external-witness functions replay
/// the tape against the caller's original integral matrix before using them.
#[derive(Clone, Copy, Debug)]
pub struct CongruentRankWitness<'a> {
    /// The positive diagonal entries, in divisibility order.
    pub invariant_factors: &'a [BigInt],
    /// Checked row and column transformations from the input to the diagonal.
    pub operations: &'a [SmithOperation],
}

/// Failure returned instead of a partial bound or representative.
#[derive(Debug)]
#[non_exhaustive]
pub enum CongruentRankError {
    /// The supplied modulus was negative, zero, or one.
    InvalidModulus,
    /// An invariant factor violated the positivity requirement.
    InvalidFactor(usize),
    /// A finite valuation could not be represented.
    PrecisionOverflow,
    /// A checked allocation, limit, or integer operation did not succeed.
    Arithmetic(BigIntError),
    /// The Smith replay or an inverse elementary operation did not succeed.
    Smith(SmithNormalFormError),
    /// An internal dense shape or output length was inconsistent.
    InvalidShape,
    /// Final direct residue replay found a differing entry.
    ResidueMismatch {
        /// Zero-based row-major entry offset.
        offset: usize,
    },
}

impl From<BigIntError> for CongruentRankError {
    fn from(error: BigIntError) -> Self {
        Self::Arithmetic(error)
    }
}

impl From<SmithNormalFormError> for CongruentRankError {
    fn from(error: SmithNormalFormError) -> Self {
        Self::Smith(error)
    }
}

impl fmt::Display for CongruentRankError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidModulus => {
                out.write_str("integer congruence modulus must be at least two")
            }
            Self::InvalidFactor(index) => write!(out, "Smith factor {index} is not positive"),
            Self::PrecisionOverflow => out.write_str("the finite valuation does not fit usize"),
            Self::Arithmetic(error) => error.fmt(out),
            Self::Smith(error) => write!(out, "Smith proof: {error}"),
            Self::InvalidShape => out.write_str("invalid congruent-lift matrix shape"),
            Self::ResidueMismatch { offset } => {
                write!(out, "congruence check failed at matrix offset {offset}")
            }
        }
    }
}

impl Error for CongruentRankError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Arithmetic(error) => Some(error),
            Self::Smith(error) => Some(error),
            _ => None,
        }
    }
}

/// Minimum finite-place operator-norm error for a given rational rank cap.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PadicOperatorError {
    /// The original matrix already meets the rank cap.
    Zero,
    /// The exact nonzero error is the reciprocal of this prime to this power.
    PrimePower {
        /// Validated prime defining the finite place.
        prime: PrimeField,
        /// Nonnegative exponent in the exact value p^(-exponent).
        exponent: usize,
    },
}

/// Exact finite-place data for the positive Smith factors of a trusted matrix.
#[derive(Debug, Eq, PartialEq)]
pub struct PadicRankProfile {
    shape: (usize, usize),
    prime: PrimeField,
    valuations: Vec<usize>,
}

impl PadicRankProfile {
    /// Row and column counts of the original matrix.
    pub const fn shape(&self) -> (usize, usize) {
        self.shape
    }

    /// The prime defining this finite place.
    pub const fn prime(&self) -> PrimeField {
        self.prime
    }

    /// Finite valuations in nondecreasing order; zero diagonal factors are omitted.
    pub fn valuations(&self) -> &[usize] {
        &self.valuations
    }

    /// The rational rank, equal to the number of positive Smith factors.
    pub fn rational_rank(&self) -> usize {
        self.valuations.len()
    }

    /// Number of zero entries on the shorter diagonal, with infinite valuation.
    pub fn zero_tail(&self) -> usize {
        self.shape.0.min(self.shape.1) - self.rational_rank()
    }

    /// The rank of the reduction over the prime field.
    pub fn reduction_rank(&self) -> usize {
        self.minimum_rank_at_precision(1)
    }

    /// Minimum rational rank of an integral lift congruent modulo p^precision.
    ///
    /// The precision-zero query corresponds to modulus one and returns zero.
    /// No power of p is constructed. This is a query on already verified
    /// data; the lookup only compares logarithmically many stored valuations.
    pub fn minimum_rank_at_precision(&self, precision: usize) -> usize {
        self.valuations.partition_point(|&value| value < precision)
    }

    /// Exact minimum p-adic operator-norm error at a given rational rank cap.
    ///
    /// The norm on matrices is the maximum p-adic absolute value of an entry.
    /// For an integral input, a best rational approximant can be chosen
    /// integral. This method reports its optimal error, not its entries.
    pub fn minimum_operator_error(&self, rank_at_most: usize) -> PadicOperatorError {
        match self.valuations.get(rank_at_most) {
            Some(&exponent) => PadicOperatorError::PrimePower {
                prime: self.prime,
                exponent,
            },
            None => PadicOperatorError::Zero,
        }
    }
}

/// One verified integral representative in the congruence class of the trusted input.
///
/// Entries use bounded exact integers rather than narrowing to i64. This is
/// dense row-major output, even for sparse input. No result is reported if
/// constructing or checking the representative exhausts a limit.
#[derive(Debug, Eq, PartialEq)]
pub struct MinimumCongruentLift {
    shape: (usize, usize),
    rank: usize,
    entries: Vec<BigInt>,
}

impl MinimumCongruentLift {
    /// The original matrix shape.
    pub const fn shape(&self) -> (usize, usize) {
        self.shape
    }

    /// The rational rank of this representative and the least possible rank.
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Checked exact coefficients in row-major order.
    pub fn entries(&self) -> &[BigInt] {
        &self.entries
    }
}

impl SmithNormalForm {
    /// Borrow the checked factors and tape for independent external-style replay.
    pub fn congruent_rank_witness(&self) -> CongruentRankWitness<'_> {
        CongruentRankWitness {
            invariant_factors: self.invariant_factors(),
            operations: self.operations(),
        }
    }

    /// Exact minimum rank over integral matrices congruent to the original input.
    ///
    /// Uses the computed Smith factors, never factors the supplied modulus.
    pub fn minimum_congruent_rank(
        &self,
        modulus: &BigInt,
        budget: &mut BigIntBudget,
    ) -> Result<usize, CongruentRankError> {
        arithmetic::minimum_rank(self.invariant_factors(), modulus, budget)
    }

    /// Compute finite-place valuations from this already checked form.
    pub fn padic_rank_profile(
        &self,
        prime: PrimeField,
        budget: &mut BigIntBudget,
    ) -> Result<PadicRankProfile, CongruentRankError> {
        profile(self.shape(), self.invariant_factors(), prime, budget)
    }
}

fn profile(
    shape: (usize, usize),
    factors: &[BigInt],
    prime: PrimeField,
    budget: &mut BigIntBudget,
) -> Result<PadicRankProfile, CongruentRankError> {
    Ok(PadicRankProfile {
        shape,
        prime,
        valuations: arithmetic::valuations(factors, prime.modulus(), budget)?,
    })
}

/// Verify an external Smith tape and report the exact minimum integral lift rank.
pub fn verify_minimum_congruent_rank(
    original: CongruentRankMatrix<'_>,
    witness: CongruentRankWitness<'_>,
    modulus: &BigInt,
    limits: SmithNormalFormLimits,
    budget: &mut BigIntBudget,
) -> Result<usize, CongruentRankError> {
    arithmetic::admit_modulus(modulus, budget)?;
    original.verify(witness, limits, budget)?;
    arithmetic::minimum_rank(witness.invariant_factors, modulus, budget)
}

/// Verify an external Smith tape and compute the finite-place rank profile.
pub fn verify_padic_rank_profile(
    original: CongruentRankMatrix<'_>,
    witness: CongruentRankWitness<'_>,
    prime: PrimeField,
    limits: SmithNormalFormLimits,
    budget: &mut BigIntBudget,
) -> Result<PadicRankProfile, CongruentRankError> {
    original.verify(witness, limits, budget)?;
    profile(original.shape(), witness.invariant_factors, prime, budget)
}

fn replay_residues(
    entries: &[BigInt],
    mut original: impl Iterator<Item = i64>,
    modulus: &BigInt,
    budget: &mut BigIntBudget,
) -> Result<(), CongruentRankError> {
    budget.charge_work(u64::try_from(entries.len()).map_err(|_| BigIntError::WorkLimit)?)?;
    let word = modulus.try_to_u64();
    for (offset, candidate) in entries.iter().enumerate() {
        let trusted = original.next().ok_or(CongruentRankError::InvalidShape)?;
        let matches = if let Some(word) = word {
            let residue = i128::from(trusted).rem_euclid(i128::from(word)) as u64;
            candidate.mod_u64(word, budget)? == residue
        } else {
            let trusted = BigInt::from_i128(i128::from(trusted), budget)?;
            let difference = candidate.checked_sub(&trusted, budget)?;
            difference.checked_div_rem(modulus, budget)?.1.is_zero()
        };
        if !matches {
            return Err(CongruentRankError::ResidueMismatch { offset });
        }
    }
    if original.next().is_some() {
        return Err(CongruentRankError::InvalidShape);
    }
    Ok(())
}

/// Verify and construct a minimum-rank integral lift modulo the given integer.
///
/// First bind the Smith factor/tape witness to the trusted input. Set every
/// modulus-divisible Smith diagonal entry to zero, then undo the unimodular
/// operations in reverse on private scratch. Finally check every residue.
/// The rational rank of the modified diagonal controls the recovered rank.
/// Rank-only queries may succeed even when a construction cannot fit.
pub fn reconstruct_minimum_congruent_lift(
    original: CongruentRankMatrix<'_>,
    witness: CongruentRankWitness<'_>,
    modulus: &BigInt,
    limits: SmithNormalFormLimits,
    budget: &mut BigIntBudget,
) -> Result<MinimumCongruentLift, CongruentRankError> {
    let rank = verify_minimum_congruent_rank(original, witness, modulus, limits, budget)?;
    let shape = original.shape();
    let cells = admitted_entries(shape, limits)?;
    budget.charge_work(u64::try_from(cells).map_err(|_| BigIntError::WorkLimit)?)?;
    let bytes = cells
        .checked_mul(size_of::<BigInt>())
        .ok_or(BigIntError::ByteLimit)?;
    budget.charge_bytes(bytes)?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(cells)
        .map_err(|_| BigIntError::AllocationFailed)?;
    entries.resize_with(cells, BigInt::zero);
    for (i, factor) in witness.invariant_factors[..rank].iter().enumerate() {
        entries[i * shape.1 + i] = factor.checked_clone(budget)?;
    }
    for (index, operation) in witness.operations.iter().enumerate().rev() {
        apply_smith_operation(&mut entries, shape, operation, index, true, budget)?;
    }
    match original {
        CongruentRankMatrix::Dense(matrix) => {
            replay_residues(&entries, matrix.entries().iter().copied(), modulus, budget)?;
        }
        CongruentRankMatrix::Sparse(matrix) => {
            let mut stored = matrix.entries().iter().peekable();
            let original_values = (0..cells).map(|offset| match stored.peek() {
                Some(&&(index, value)) if index == offset => {
                    stored.next();
                    value
                }
                _ => 0,
            });
            replay_residues(&entries, original_values, modulus, budget)?;
        }
    }
    Ok(MinimumCongruentLift {
        shape,
        rank,
        entries,
    })
}
