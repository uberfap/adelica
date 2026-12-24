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

/// Failure to certify a determinant using the special Laplacian-minor bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum LaplacianMinorDeterminantError {
    /// An ordinary determinant, congruence, or budget error.
    Reconstruction(DeterminantReconstructionError),
    /// Diagonal entries must be nonnegative.
    NegativeDiagonal { row: usize },
    /// Off-diagonal entries must be nonpositive.
    PositiveOffDiagonal { row: usize, column: usize },
    /// Both entries of each symmetric pair must agree exactly.
    Asymmetric { row: usize, column: usize },
    /// The diagonal is smaller than the sum of absolute off-diagonal entries.
    NegativeRowSum { row: usize },
}

impl From<DeterminantReconstructionError> for LaplacianMinorDeterminantError {
    fn from(error: DeterminantReconstructionError) -> Self {
        Self::Reconstruction(error)
    }
}

impl From<BigIntError> for LaplacianMinorDeterminantError {
    fn from(error: BigIntError) -> Self {
        Self::Reconstruction(error.into())
    }
}

impl fmt::Display for LaplacianMinorDeterminantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Reconstruction(error) => error.fmt(f),
            Self::NegativeDiagonal { row } => write!(f, "negative Laplacian diagonal at row {row}"),
            Self::PositiveOffDiagonal { row, column } => {
                write!(f, "positive Laplacian off-diagonal at ({row}, {column})")
            }
            Self::Asymmetric { row, column } => {
                write!(f, "asymmetric Laplacian entries at ({row}, {column})")
            }
            Self::NegativeRowSum { row } => {
                write!(f, "Laplacian row {row} violates diagonal dominance")
            }
        }
    }
}

impl error::Error for LaplacianMinorDeterminantError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Reconstruction(error) => Some(error),
            _ => None,
        }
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

// Validate the full symmetric diagonally dominant Z-matrix before trusting
// the diagonal product. Such a matrix is the sum of outer products of
// the vectors sqrt(-Aij) * (ei-ej) and sqrt(row_sum_i) * ei. Hence it is positive
// semidefinite and Gram-Hadamard gives 0 <= det(A) <= product(Aii).
// In graph terminology the row sums are edge weights to the removed root.
fn laplacian_dense_bound(
    matrix: &DenseMatrix,
    n: usize,
    budget: &mut BigIntBudget,
) -> Result<BigInt, LaplacianMinorDeterminantError> {
    let entries = matrix.entries();
    budget.charge_work(work_size(entries.len())?)?;
    budget.charge_work(work_size(entries.len())?)?;
    let mut zero = false;
    for i in 0..n {
        let diagonal = entries[i * n + i];
        if diagonal < 0 {
            return Err(LaplacianMinorDeterminantError::NegativeDiagonal { row: i });
        }
        let mut off = 0i128;
        for j in 0..n {
            if i == j {
                continue;
            }
            let value = entries[i * n + j];
            if value > 0 {
                return Err(LaplacianMinorDeterminantError::PositiveOffDiagonal {
                    row: i,
                    column: j,
                });
            }
            if value != entries[j * n + i] {
                return Err(LaplacianMinorDeterminantError::Asymmetric { row: i, column: j });
            }
            off = add_magnitude(off, value)?;
        }
        if i128::from(diagonal) < off {
            return Err(LaplacianMinorDeterminantError::NegativeRowSum { row: i });
        }
        zero |= diagonal == 0;
    }
    // A zero diagonal certifies zero only after every row was validated.
    if zero {
        return Ok(BigInt::zero());
    }
    budget.charge_work(work_size(n)?)?;
    let mut bound = BigInt::from_u64(1, budget)?;
    for i in 0..n {
        bound = bound.checked_mul_u64(entries[i * n + i] as u64, budget)?;
    }
    Ok(bound)
}

fn laplacian_sparse_bound(
    matrix: &SparseMatrix,
    n: usize,
    budget: &mut BigIntBudget,
) -> Result<BigInt, LaplacianMinorDeterminantError> {
    let entries = matrix.entries();
    if n == 0 {
        return Ok(BigInt::from_u64(1, budget)?);
    }
    // Each stored off-diagonal entry is checked against its transposed offset
    // using the canonical row-major sparse table, not a dense row array.
    let lookup = u64::from(usize::BITS - entries.len().leading_zeros()) + 1;
    let per_entry = lookup + 3;
    budget.charge_work(
        work_size(entries.len())?
            .checked_mul(per_entry)
            .ok_or(BigIntError::WorkLimit)?,
    )?;
    let mut seen_rows = 0usize;
    for row_entries in entries.chunk_by(|a, b| a.0 / n == b.0 / n) {
        seen_rows += 1;
        let i = row_entries[0].0 / n;
        let mut diagonal = 0i64;
        let mut off = 0i128;
        for &(offset, value) in row_entries {
            let j = offset % n;
            if i == j {
                if value < 0 {
                    return Err(LaplacianMinorDeterminantError::NegativeDiagonal { row: i });
                }
                diagonal = value;
            } else {
                if value > 0 {
                    return Err(LaplacianMinorDeterminantError::PositiveOffDiagonal {
                        row: i,
                        column: j,
                    });
                }
                // The square checked matrix volume fits usize, so the
                // transposed row-major offset fits as well.
                let counterpart = entries
                    .binary_search_by_key(&(j * n + i), |entry| entry.0)
                    .ok()
                    .map_or(0, |index| entries[index].1);
                if counterpart != value {
                    return Err(LaplacianMinorDeterminantError::Asymmetric { row: i, column: j });
                }
                off = add_magnitude(off, value)?;
            }
        }
        if i128::from(diagonal) < off {
            return Err(LaplacianMinorDeterminantError::NegativeRowSum { row: i });
        }
        // Every stored row contains a nonzero entry. After successful
        // validation it must have a positive diagonal, since a row with
        // zero diagonal and any off-diagonal would violate row dominance.
        debug_assert!(diagonal > 0);
    }
    // No early zero shortcut: untrusted stored entries of later rows
    // must also meet the structural contract.
    if seen_rows < n {
        return Ok(BigInt::zero());
    }
    budget.charge_work(work_size(entries.len())?)?;
    let mut bound = BigInt::from_u64(1, budget)?;
    for &(offset, value) in entries {
        if offset / n == offset % n {
            bound = bound.checked_mul_u64(value as u64, budget)?;
        }
    }
    Ok(bound)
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
    reconstruct_with_bound(input, bound, primes, limits, budget)
}

// Private helper: the caller must have proved a valid determinant bound
// from the actual input. Never accept a purported bound via the public API.
fn reconstruct_with_bound(
    input: Input<'_>,
    bound: BigInt,
    primes: &[PrimeField],
    limits: DeterminantReconstructionLimits,
    budget: &mut BigIntBudget,
) -> Result<DeterminantReconstruction, DeterminantReconstructionError> {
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

impl DenseMatrix {
    /// Certify the integer determinant using the product of diagonal entries
    /// after validating a symmetric, weakly diagonally dominant integer
    /// matrix with nonpositive off-diagonal and nonnegative diagonal entries.
    /// These are exactly reduced weighted graph Laplacians with optional
    /// disconnected components and nonnegative integer edge multiplicities.
    ///
    /// The matrix is positive semidefinite: it is a sum of nonnegative
    /// multiples of (e_i-e_j)(e_i-e_j)^T and e_i e_i^T, the latter with
    /// coefficients its row sums. The Gram form of Hadamard's inequality
    /// bounds its determinant by the diagonal product. No caller-supplied
    /// magnitude bound is accepted. A zero diagonal proves zero only after
    /// the entire structural check. Unused primes are not inspected.
    ///
    /// This opt-in route uses the usual checked prime eliminations and
    /// strict CRT replay threshold. Validation and arithmetic consume the
    /// caller's integer budget; per-prime limits remain independent.
    ///
    /// # Errors
    /// Invalid structure, exhausted resources or insufficient modulus return
    /// a typed error without a determinant or a substitute general plan.
    pub fn determinant_reconstructed_laplacian_minor(
        &self,
        primes: &[PrimeField],
        limits: DeterminantReconstructionLimits,
        budget: &mut BigIntBudget,
    ) -> Result<DeterminantReconstruction, LaplacianMinorDeterminantError> {
        let (rows, columns) = self.dimensions();
        if rows != columns {
            return Err(DeterminantReconstructionError::NotSquare { rows, columns }.into());
        }
        let bound = laplacian_dense_bound(self, rows, budget)?;
        Ok(reconstruct_with_bound(
            Input::Dense(self),
            bound,
            primes,
            limits,
            budget,
        )?)
    }
}

impl SparseMatrix {
    /// The sparse equivalent of
    /// [DenseMatrix::determinant_reconstructed_laplacian_minor].
    /// Structural validation and the diagonal bound use only stored entries;
    /// implicit zeros are included in the symmetry and dominance checks.
    /// A missing row certifies zero only after full structural validation.
    /// Nonzero-bound modular elimination may still require bounded dense
    /// matrix scratch.
    pub fn determinant_reconstructed_laplacian_minor(
        &self,
        primes: &[PrimeField],
        limits: DeterminantReconstructionLimits,
        budget: &mut BigIntBudget,
    ) -> Result<DeterminantReconstruction, LaplacianMinorDeterminantError> {
        let (rows, columns) = self.dimensions();
        if rows != columns {
            return Err(DeterminantReconstructionError::NotSquare { rows, columns }.into());
        }
        let bound = laplacian_sparse_bound(self, rows, budget)?;
        Ok(reconstruct_with_bound(
            Input::Sparse(self),
            bound,
            primes,
            limits,
            budget,
        )?)
    }
}
