//! Certified determinants from exact prime-field evaluations and a magnitude bound.

use std::{cmp::Ordering, error, fmt};

use crate::bigint::{BigInt, BigIntBudget, BigIntError};
use crate::explicit::{DenseMatrix, Limits, MatrixInvariantError, PrimeField, SparseMatrix};

use super::{ModularReconstruction, ReconstructionError};

/// Per-prime admission and an independent bound on the number of eliminations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeterminantReconstructionLimits {
    /// Maximum number of prime-field eliminations allowed.
    pub max_primes: usize,
    /// Separate existing matrix limit for each prime-field elimination.
    pub per_prime: Limits,
}

impl Default for DeterminantReconstructionLimits {
    fn default() -> Self {
        Self {
            max_primes: 32,
            per_prime: Limits::default(),
        }
    }
}

/// A determinant reconstruction could not complete.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeterminantReconstructionError {
    /// Input must be square.
    NotSquare {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        columns: usize,
    },
    /// A fixed-width row sum could not be represented.
    RowSumOverflow,
    /// Modular elimination did not complete.
    Matrix {
        /// Prime used in that evaluation.
        prime: u64,
        /// The exact matrix error.
        error: MatrixInvariantError,
    },
    /// Congruence, replay, or bounded integer arithmetic error.
    Reconstruction(ReconstructionError),
}

impl fmt::Display for DeterminantReconstructionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotSquare { rows, columns } => {
                write!(f, "a square matrix is required, got {rows} × {columns}")
            }
            Self::RowSumOverflow => write!(f, "an exact matrix row magnitude sum overflowed"),
            Self::Matrix { prime, error } => write!(f, "determinant modulo {prime}: {error}"),
            Self::Reconstruction(err) => err.fmt(f),
        }
    }
}

impl error::Error for DeterminantReconstructionError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Matrix { error, .. } => Some(error),
            Self::Reconstruction(err) => Some(err),
            _ => None,
        }
    }
}

impl From<ReconstructionError> for DeterminantReconstructionError {
    fn from(err: ReconstructionError) -> Self {
        Self::Reconstruction(err)
    }
}

impl From<BigIntError> for DeterminantReconstructionError {
    fn from(err: BigIntError) -> Self {
        Self::Reconstruction(err.into())
    }
}

/// A complete integer determinant and its exact modular reconstruction record.
#[derive(Debug, Eq, PartialEq)]
pub struct DeterminantReconstruction {
    determinant: BigInt,
    magnitude_bound: BigInt,
    modular: ModularReconstruction,
}

impl DeterminantReconstruction {
    /// The exact signed integer determinant.
    pub fn determinant(&self) -> &BigInt {
        &self.determinant
    }
    /// Proven upper bound on the absolute determinant.
    pub fn magnitude_bound(&self) -> &BigInt {
        &self.magnitude_bound
    }
    /// Retained prime determinants, combined modulus, and replay methods.
    pub fn modular(&self) -> &ModularReconstruction {
        &self.modular
    }
}

enum Input<'a> {
    Dense(&'a DenseMatrix),
    Sparse(&'a SparseMatrix),
}

impl Input<'_> {
    fn dimensions(&self) -> (usize, usize) {
        match self {
            Self::Dense(m) => m.dimensions(),
            Self::Sparse(m) => m.dimensions(),
        }
    }

    fn evaluate(
        &self,
        field: PrimeField,
        limits: Limits,
    ) -> Result<u64, DeterminantReconstructionError> {
        match self {
            Self::Dense(m) => m.determinant_prime(field, limits),
            Self::Sparse(m) => m.determinant_prime(field, limits),
        }
        .map_err(|error| DeterminantReconstructionError::Matrix {
            prime: field.modulus(),
            error,
        })
    }

    fn row_magnitude_bound(
        &self,
        n: usize,
        budget: &mut BigIntBudget,
    ) -> Result<BigInt, DeterminantReconstructionError> {
        let mut bound = BigInt::from_u64(1, budget)?;
        if n == 0 {
            return Ok(bound);
        }
        match self {
            Self::Dense(matrix) => {
                let entries = matrix.entries();
                budget.charge_work(work_size(entries.len())?)?;
                for row in entries.chunks_exact(n) {
                    let sum = row
                        .iter()
                        .try_fold(0, |sum, &item| add_magnitude(sum, item))?;
                    if sum == 0 {
                        return Ok(BigInt::zero());
                    }
                    bound = multiply_row(bound, sum, budget)?;
                }
            }
            Self::Sparse(matrix) => {
                let entries = matrix.entries();
                if entries.len() < n {
                    return Ok(BigInt::zero());
                }
                budget.charge_work(work_size(entries.len())?)?;
                // Offsets are already in row-major order. Missing rows
                // prove zero; never allocate a temporary ambient row table.
                let mut row = 0;
                let mut sum = 0;
                for &(flat, value) in entries {
                    let next_row = flat / n;
                    if next_row != row {
                        if sum == 0 || next_row != row + 1 {
                            return Ok(BigInt::zero());
                        }
                        bound = multiply_row(bound, sum, budget)?;
                        row = next_row;
                        sum = 0;
                    }
                    sum = add_magnitude(sum, value)?;
                }
                if sum == 0 || row + 1 != n {
                    return Ok(BigInt::zero());
                }
                bound = multiply_row(bound, sum, budget)?;
            }
        }
        Ok(bound)
    }
}

fn work_size(n: usize) -> Result<u64, BigIntError> {
    u64::try_from(n).map_err(|_| BigIntError::WorkLimit)
}

fn add_magnitude(sum: i128, value: i64) -> Result<i128, DeterminantReconstructionError> {
    sum.checked_add(i128::from(value.unsigned_abs()))
        .ok_or(DeterminantReconstructionError::RowSumOverflow)
}

fn multiply_row(
    bound: BigInt,
    row_sum: i128,
    budget: &mut BigIntBudget,
) -> Result<BigInt, BigIntError> {
    // Hadamard gives a product of l2 norms. Each l2 norm is at most the
    // integer l1 norm used here, so no square roots or rounding are needed.
    let row = BigInt::from_i128(row_sum, budget)?;
    bound.checked_mul(&row, budget)
}

fn reconstruct(
    input: Input<'_>,
    primes: &[PrimeField],
    limits: DeterminantReconstructionLimits,
    budget: &mut BigIntBudget,
) -> Result<DeterminantReconstruction, DeterminantReconstructionError> {
    let (rows, columns) = input.dimensions();
    if rows != columns {
        return Err(DeterminantReconstructionError::NotSquare { rows, columns });
    }
    let bound = input.row_magnitude_bound(rows, budget)?;
    let threshold = bound.checked_mul_u64(2, budget)?;
    let mut modular = ModularReconstruction::new(limits.max_primes, budget)?;
    for &prime in primes.iter().take(limits.max_primes) {
        if modular.modulus_product().checked_cmp(&threshold, budget)? == Ordering::Greater {
            break;
        }
        // Reject even checked repeated primes before repeating matrix work.
        if modular.modulus_product().mod_u64(prime.modulus(), budget)? == 0 {
            return Err(ReconstructionError::DuplicatePrime(prime.modulus()).into());
        }
        let residue = input.evaluate(prime, limits.per_prime)?;
        modular.add_prime(prime, residue, budget)?;
    }
    if modular.modulus_product().checked_cmp(&threshold, budget)? != Ordering::Greater
        && primes.len() > limits.max_primes
    {
        return Err(ReconstructionError::CongruenceLimit(limits.max_primes).into());
    }
    let determinant = modular.reconstruct_signed(&bound, budget)?;
    Ok(DeterminantReconstruction {
        determinant,
        magnitude_bound: bound,
        modular,
    })
}

impl DenseMatrix {
    /// Certify the integer determinant from exact prime-field evaluations.
    ///
    /// An exact product of row 1-norms bounds the absolute determinant.
    /// Uses the supplied validated primes in order until the product exceeds
    /// twice that bound, then independently replays the reconstructed value.
    /// Unused primes are not inspected. A separate per-prime matrix limit and
    /// prime count limit apply in addition to the cumulative integer budget.
    pub fn determinant_reconstructed(
        &self,
        primes: &[PrimeField],
        limits: DeterminantReconstructionLimits,
        budget: &mut BigIntBudget,
    ) -> Result<DeterminantReconstruction, DeterminantReconstructionError> {
        reconstruct(Input::Dense(self), primes, limits, budget)
    }
}

impl SparseMatrix {
    /// Certify the integer determinant from prime-field evaluations.
    ///
    /// The integer magnitude bound uses only stored entries. A missing row
    /// certifies zero without a modular elimination. Otherwise the underlying
    /// [Self::determinant_prime] may require bounded dense matrix scratch.
    /// See [DenseMatrix::determinant_reconstructed] for the shared bounds.
    pub fn determinant_reconstructed(
        &self,
        primes: &[PrimeField],
        limits: DeterminantReconstructionLimits,
        budget: &mut BigIntBudget,
    ) -> Result<DeterminantReconstruction, DeterminantReconstructionError> {
        reconstruct(Input::Sparse(self), primes, limits, budget)
    }
}
