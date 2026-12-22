//! Independent, bounded exact verification of linear algebra witnesses.

mod interchange;
pub use interchange::{
    LinearAlgebraCertificateInterchangeLimits, decode_linear_algebra_certificate,
    encode_linear_algebra_certificate, replay_linear_algebra_certificate,
};

use super::storage::Budget;
use super::{
    DenseMatrix, Error as StorageError, Limits, LinearValue, PrimeField, Resource, SparseMatrix,
};
use std::fmt;

/// A borrowed, checked integral matrix for independent verification.
#[derive(Clone, Copy, Debug)]
pub enum LinearAlgebraCertificateMatrix<'a> {
    /// Dense row-major storage.
    Dense(&'a DenseMatrix),
    /// Canonical sparse row-major offsets.
    Sparse(&'a SparseMatrix),
}

impl<'a> From<&'a DenseMatrix> for LinearAlgebraCertificateMatrix<'a> {
    fn from(matrix: &'a DenseMatrix) -> Self {
        Self::Dense(matrix)
    }
}

impl<'a> From<&'a SparseMatrix> for LinearAlgebraCertificateMatrix<'a> {
    fn from(matrix: &'a SparseMatrix) -> Self {
        Self::Sparse(matrix)
    }
}

impl LinearAlgebraCertificateMatrix<'_> {
    fn dimensions(self) -> (usize, usize) {
        match self {
            Self::Dense(a) => a.dimensions(),
            Self::Sparse(a) => a.dimensions(),
        }
    }

    fn scan_length(self) -> usize {
        match self {
            Self::Dense(a) => a.entries().len(),
            Self::Sparse(a) => a.entries().len(),
        }
    }

    fn nonzero_count(self, budget: &mut Budget) -> Checked<usize> {
        match self {
            Self::Dense(a) => {
                budget.work(a.entries().len())?;
                Ok(a.entries().iter().filter(|&&value| value != 0).count())
            }
            Self::Sparse(a) => Ok(a.entries().len()),
        }
    }

    fn for_nonzero(self, mut visit: impl FnMut(usize, i64) -> Checked<()>) -> Checked<()> {
        match self {
            Self::Dense(a) => {
                for (offset, &value) in a.entries().iter().enumerate() {
                    if value != 0 {
                        visit(offset, value)?;
                    }
                }
            }
            Self::Sparse(a) => {
                for &(offset, value) in a.entries() {
                    visit(offset, value)?;
                }
            }
        }
        Ok(())
    }
}

/// The field specified by the caller, never inferred from witness data.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LinearAlgebraCertificateField {
    /// Exact fixed-width rational arithmetic.
    Rational,
    /// Exact arithmetic over an already validated prime field, including 2 or 3.
    Prime(PrimeField),
}

/// The immutable problem to which a witness must be bound.
#[derive(Clone, Copy, Debug)]
pub struct LinearAlgebraCertificateProblem<'a> {
    /// Signed integral coefficients, preserved exactly in the text binding.
    pub matrix: LinearAlgebraCertificateMatrix<'a>,
    /// Required for a solution or contradiction, and absent for an inverse.
    pub right_hand_side: Option<&'a [i64]>,
    /// Arithmetic field for verification.
    pub field: LinearAlgebraCertificateField,
}

/// The identity a witness claims, but does not yet prove.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LinearAlgebraCertificateClaim {
    /// Existence of a solution with the supplied coordinates; not uniqueness.
    Solution,
    /// The supplied square matrix is an inverse.
    Inverse,
    /// The supplied row functional proves the system has no solution.
    Inconsistency,
}

/// Exact witness data in the selected field.
#[derive(Clone, Copy, Debug)]
pub enum LinearAlgebraCertificateCoefficients<'a> {
    /// Reduced rational coefficients.
    Rational(&'a [LinearValue]),
    /// Canonical residues, each strictly less than the prime modulus.
    Prime(&'a [u64]),
}

/// Borrowed candidate data. Vectors are in original coordinate order.
#[derive(Clone, Copy, Debug)]
pub struct LinearAlgebraCertificateWitness<'a> {
    /// Identity to verify.
    pub claim: LinearAlgebraCertificateClaim,
    /// Vector coefficients, or row-major coefficients for an inverse.
    pub coefficients: LinearAlgebraCertificateCoefficients<'a>,
}

/// A parsed certificate, not a verified claim.
#[derive(Debug)]
pub struct DecodedLinearAlgebraCertificate {
    claim: LinearAlgebraCertificateClaim,
    values: OwnedCoefficients,
}

#[derive(Debug)]
enum OwnedCoefficients {
    Rational(Vec<LinearValue>),
    Prime(Vec<u64>),
}

impl DecodedLinearAlgebraCertificate {
    /// Borrow the parsed witness for independent verification.
    pub fn witness(&self) -> LinearAlgebraCertificateWitness<'_> {
        LinearAlgebraCertificateWitness {
            claim: self.claim,
            coefficients: match &self.values {
                OwnedCoefficients::Rational(values) => {
                    LinearAlgebraCertificateCoefficients::Rational(values)
                }
                OwnedCoefficients::Prime(values) => {
                    LinearAlgebraCertificateCoefficients::Prime(values)
                }
            },
        }
    }
}

/// Successfully checked identity. This does not report rank or solution uniqueness.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VerifiedLinearAlgebraCertificate {
    claim: LinearAlgebraCertificateClaim,
}

impl VerifiedLinearAlgebraCertificate {
    /// The claim proved by the exact multiplication checks.
    pub const fn claim(self) -> LinearAlgebraCertificateClaim {
        self.claim
    }
}

/// Text-specific admission limits, separate from explicit tensor limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LinearAlgebraCertificateTextResource {
    /// Total serialized bytes, including whitespace.
    Bytes,
    /// Total nonempty text tokens.
    Tokens,
    /// Bytes in a single token.
    TokenBytes,
}

/// Failed binding, exact arithmetic or witness verification.
#[derive(Debug)]
#[non_exhaustive]
pub enum LinearAlgebraCertificateError {
    /// Bad or missing text token, noncanonical argument, or trailing data.
    Malformed { token: usize },
    /// A recognized container with an unknown version.
    UnsupportedVersion(u128),
    /// The trusted problem dimensions or RHS do not allow the stated claim.
    ProblemShape,
    /// The text does not describe the exact trusted matrix, RHS and field.
    ProblemMismatch,
    /// The witness length or coefficient type does not match the claim.
    WitnessShape,
    /// The prime-field value at this zero-based position is not a canonical residue.
    NoncanonicalResidue { offset: usize },
    /// One or more directly checked exact identities were false.
    InvalidWitness,
    /// A text-specific resource limit was exceeded.
    TextLimitExceeded(LinearAlgebraCertificateTextResource),
    /// An exact arithmetic overflow, work/entry limit, or allocation failure.
    Explicit(StorageError),
}

impl From<StorageError> for LinearAlgebraCertificateError {
    fn from(error: StorageError) -> Self {
        Self::Explicit(error)
    }
}

impl fmt::Display for LinearAlgebraCertificateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed { token } => {
                write!(f, "malformed linear algebra certificate token {token}")
            }
            Self::UnsupportedVersion(version) => write!(
                f,
                "unsupported linear algebra certificate version {version}"
            ),
            Self::ProblemShape => {
                f.write_str("problem dimensions or right hand side do not allow this claim")
            }
            Self::ProblemMismatch => {
                f.write_str("certificate is for a different linear algebra problem")
            }
            Self::WitnessShape => {
                f.write_str("certificate type or coefficient count does not match the claim")
            }
            Self::NoncanonicalResidue { offset } => {
                write!(f, "noncanonical prime-field value at offset {offset}")
            }
            Self::InvalidWitness => f.write_str("linear algebra certificate identity is false"),
            Self::TextLimitExceeded(resource) => write!(
                f,
                "linear algebra certificate text {resource:?} limit exceeded"
            ),
            Self::Explicit(error) => write!(f, "linear algebra certificate: {error}"),
        }
    }
}

impl std::error::Error for LinearAlgebraCertificateError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Explicit(error) => Some(error),
            _ => None,
        }
    }
}

use LinearAlgebraCertificateClaim as Claim;
use LinearAlgebraCertificateCoefficients as Coefficients;
use LinearAlgebraCertificateError as Error;
use LinearAlgebraCertificateField as Field;
type Checked<T> = Result<T, Error>;

fn expected_count(problem: LinearAlgebraCertificateProblem<'_>, claim: Claim) -> Checked<usize> {
    let (rows, cols) = problem.matrix.dimensions();
    match claim {
        Claim::Solution | Claim::Inconsistency
            if problem.right_hand_side.is_some_and(|b| b.len() == rows) =>
        {
            Ok(if claim == Claim::Solution { cols } else { rows })
        }
        Claim::Inverse if rows == cols && problem.right_hand_side.is_none() => rows
            .checked_mul(cols)
            .ok_or(StorageError::LimitExceeded(Resource::Entries).into()),
        _ => Err(Error::ProblemShape),
    }
}

fn admit_witness(
    problem: LinearAlgebraCertificateProblem<'_>,
    witness: LinearAlgebraCertificateWitness<'_>,
    budget: &mut Budget,
) -> Checked<()> {
    budget.order(2)?;
    let count = expected_count(problem, witness.claim)?;
    budget.entries(count)?;
    match (problem.field, witness.coefficients) {
        (Field::Rational, Coefficients::Rational(values)) if values.len() == count => Ok(()),
        (Field::Prime(field), Coefficients::Prime(values)) if values.len() == count => {
            budget.work(count)?;
            if let Some(offset) = values.iter().position(|&x| x >= field.modulus()) {
                return Err(Error::NoncanonicalResidue { offset });
            }
            Ok(())
        }
        _ => Err(Error::WitnessShape),
    }
}

/// Verify a candidate with exact products, not by calling the solver.
///
/// A solution checks `A x = b` but makes no uniqueness claim. An inverse
/// checks `A X = I` for square matrices, which proves a two-sided inverse in
/// the selected field. Inconsistency requires `y^T A = 0` and `y^T b != 0`.
/// Bounded rational arithmetic may return overflow rather than a verdict.
pub fn verify_linear_algebra_certificate(
    problem: LinearAlgebraCertificateProblem<'_>,
    witness: LinearAlgebraCertificateWitness<'_>,
    limits: Limits,
) -> Checked<VerifiedLinearAlgebraCertificate> {
    let mut budget = Budget::new(limits);
    admit_witness(problem, witness, &mut budget)?;
    match (problem.field, witness.coefficients) {
        (Field::Rational, Coefficients::Rational(values)) => verify(
            problem,
            witness.claim,
            values,
            RationalArithmetic,
            &mut budget,
        )?,
        (Field::Prime(field), Coefficients::Prime(values)) => {
            verify(problem, witness.claim, values, field, &mut budget)?
        }
        _ => return Err(Error::WitnessShape),
    }
    Ok(VerifiedLinearAlgebraCertificate {
        claim: witness.claim,
    })
}

trait Arithmetic<T> {
    fn integer(self, value: i64) -> T;
    fn add_product(self, old: T, integral: i64, x: T) -> Checked<T>;
}

#[derive(Clone, Copy)]
struct RationalArithmetic;

impl Arithmetic<LinearValue> for RationalArithmetic {
    fn integer(self, value: i64) -> LinearValue {
        LinearValue::from_integer(value, None)
    }

    fn add_product(self, old: LinearValue, integral: i64, x: LinearValue) -> Checked<LinearValue> {
        Ok(old.add(self.integer(integral).multiply(x)?)?)
    }
}

impl Arithmetic<u64> for PrimeField {
    fn integer(self, value: i64) -> u64 {
        self.reduce_i64(value)
    }

    fn add_product(self, old: u64, integral: i64, x: u64) -> Checked<u64> {
        Ok(self.add(old, self.multiply(self.integer(integral), x)))
    }
}

fn verify<T: Copy + Default + Eq>(
    problem: LinearAlgebraCertificateProblem<'_>,
    claim: Claim,
    values: &[T],
    arithmetic: impl Arithmetic<T> + Copy,
    budget: &mut Budget,
) -> Checked<()> {
    let a = problem.matrix;
    let (rows, cols) = a.dimensions();
    let zero = arithmetic.integer(0);
    match claim {
        Claim::Solution => {
            let b = problem.right_hand_side.ok_or(Error::ProblemShape)?;
            budget.work(a.scan_length())?;
            budget.loop_work(rows, 2)?;
            budget.entries(rows)?;
            let mut out = budget.zeros(rows)?;
            a.for_nonzero(|offset, v| {
                let row = offset / cols;
                out[row] = arithmetic.add_product(out[row], v, values[offset % cols])?;
                Ok(())
            })?;
            if out
                .iter()
                .zip(b)
                .any(|(&sum, &target)| sum != arithmetic.integer(target))
            {
                return Err(Error::InvalidWitness);
            }
        }
        Claim::Inverse => {
            budget.loop_work(cols, a.scan_length())?;
            budget.loop_work(cols, rows.saturating_mul(2))?;
            budget.entries(rows)?;
            let mut out = budget.zeros(rows)?;
            for column in 0..cols {
                out.fill(zero);
                a.for_nonzero(|offset, v| {
                    let row = offset / cols;
                    let inverse = values[(offset % cols) * cols + column];
                    out[row] = arithmetic.add_product(out[row], v, inverse)?;
                    Ok(())
                })?;
                let one = arithmetic.integer(1);
                if out
                    .iter()
                    .enumerate()
                    .any(|(row, &sum)| sum != if row == column { one } else { zero })
                {
                    return Err(Error::InvalidWitness);
                }
            }
        }
        Claim::Inconsistency => {
            let b = problem.right_hand_side.ok_or(Error::ProblemShape)?;
            budget.work(a.scan_length())?;
            budget.loop_work(cols, 2)?;
            budget.work(rows)?;
            budget.entries(cols)?;
            let mut out = budget.zeros(cols)?;
            a.for_nonzero(|offset, v| {
                let col = offset % cols;
                out[col] = arithmetic.add_product(out[col], v, values[offset / cols])?;
                Ok(())
            })?;
            if out.iter().any(|&v| v != zero) {
                return Err(Error::InvalidWitness);
            }
            let mut contradiction = zero;
            for (&v, &y) in b.iter().zip(values) {
                contradiction = arithmetic.add_product(contradiction, v, y)?;
            }
            if contradiction == zero {
                return Err(Error::InvalidWitness);
            }
        }
    }
    Ok(())
}
