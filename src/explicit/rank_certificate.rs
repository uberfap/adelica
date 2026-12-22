//! Independently verify lower and upper ranks against a trusted integral matrix.
//!
//! An invertible minor proves a lower bound. If a checked selection of
//! columns spans every column, its width proves an upper bound. Rechecking
//! both against the caller's matrix does not require trusting a producer's
//! claimed determinant, rank, factorization, or elimination trace.

use std::{error::Error as StandardError, fmt};

use super::linear_solve::reduce_pivot;
use super::storage::Budget;
use super::{DenseMatrix, Error, Limits, LinearValue, PrimeField, Resource, SparseMatrix};

/// The field in which to certify the integral matrix's rank.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RankCertificateField {
    /// The rational field.
    Rational,
    /// The field of the chosen validated prime.
    Prime(PrimeField),
}

impl RankCertificateField {
    fn is_zero(self, value: i64) -> bool {
        match self {
            Self::Rational => value == 0,
            Self::Prime(field) => field.reduce_i64(value) == 0,
        }
    }
}

/// A trusted matrix, independent of the supplied witness data.
#[derive(Clone, Copy, Debug)]
pub enum RankCertificateMatrix<'a> {
    /// A checked dense matrix.
    Dense(&'a DenseMatrix),
    /// A checked sparse matrix whose omitted entries are zero.
    Sparse(&'a SparseMatrix),
    /// A matrix with at least one zero dimension. The explicit tensor
    /// constructors require positive extents, so empty matrices enter here.
    Empty {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        columns: usize,
    },
}

impl<'a> From<&'a DenseMatrix> for RankCertificateMatrix<'a> {
    fn from(value: &'a DenseMatrix) -> Self {
        Self::Dense(value)
    }
}

impl<'a> From<&'a SparseMatrix> for RankCertificateMatrix<'a> {
    fn from(value: &'a SparseMatrix) -> Self {
        Self::Sparse(value)
    }
}

/// Zero-based row/column selections for one square minor.
///
/// Both lists must be strictly increasing and have equal length. An empty
/// list pair is the rank-zero lower witness.
#[derive(Clone, Copy, Debug)]
pub struct RankMinor<'a> {
    /// Selected rows.
    pub rows: &'a [usize],
    /// Selected columns.
    pub columns: &'a [usize],
}

/// A proposed lower bound, stated without a claimed determinant.
#[derive(Clone, Copy, Debug)]
pub enum LowerRankWitness<'a> {
    /// Check that the selected minor is invertible in the requested field.
    Minor(RankMinor<'a>),
    /// For a rational claim only: a minor nonzero modulo this prime is also
    /// nonzero over the rationals. A vanishing modular minor proves nothing
    /// about the rational rank.
    RationalModularMinor {
        /// Selected square minor.
        minor: RankMinor<'a>,
        /// Validated prime used only for the lower bound.
        field: PrimeField,
    },
}

/// A proposed upper bound based on actual columns of the trusted matrix.
#[derive(Clone, Copy, Debug)]
pub enum UpperRankWitness<'a> {
    /// Check that every entry is zero in the requested field.
    Zero,
    /// For a rational claim, prove the column dependencies after clearing
    /// denominators. For each column `j`, check
    /// `denominators[j] * A[:,j] = A[:,basis_columns] * numerators[:,j]`.
    RationalColumnSpan {
        /// Strictly increasing zero-based basis-column selection.
        basis_columns: &'a [usize],
        /// Row-major signed numerators, with shape (basis width, columns of A).
        numerators: &'a [i128],
        /// One strictly positive common denominator per column of A.
        denominators: &'a [i128],
    },
    /// For a prime-field claim, prove the column dependencies in that field.
    PrimeColumnSpan {
        /// Strictly increasing zero-based basis-column selection.
        basis_columns: &'a [usize],
        /// Row-major canonical residues, with shape (basis width, columns of A).
        coefficients: &'a [u64],
    },
}

/// Optional, independently checked bounds. The absent lower and upper
/// witnesses leave the usual zero and smaller-dimension bounds in place.
#[derive(Clone, Copy, Debug, Default)]
pub struct RankCertificate<'a> {
    /// Optional minor certifying a lower bound.
    pub lower: Option<LowerRankWitness<'a>>,
    /// Optional column-span or zero certificate for an upper bound.
    pub upper: Option<UpperRankWitness<'a>>,
}

/// The proven interval for this matrix in the selected field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VerifiedRankBounds {
    field: RankCertificateField,
    lower: usize,
    upper: usize,
    requested_bytes: usize,
    work_units: usize,
}

impl VerifiedRankBounds {
    /// The field of the verified bounds.
    pub const fn field(self) -> RankCertificateField {
        self.field
    }

    /// Verified inclusive lower bound.
    pub const fn lower(self) -> usize {
        self.lower
    }

    /// Verified inclusive upper bound.
    pub const fn upper(self) -> usize {
        self.upper
    }

    /// An exact rank only when the two proven bounds are equal.
    pub const fn exact_rank(self) -> Option<usize> {
        if self.lower == self.upper {
            Some(self.lower)
        } else {
            None
        }
    }

    /// Total requested scratch bytes, not a measure of resident memory.
    pub const fn requested_bytes(self) -> usize {
        self.requested_bytes
    }

    /// Logical work charged to the single verification budget.
    pub const fn work_units(self) -> usize {
        self.work_units
    }
}

/// A coordinate axis identified in a malformed witness.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RankCertificateAxis {
    /// Rows of the input matrix.
    Row,
    /// Columns of the input matrix.
    Column,
}

/// The witness component with an invalid length.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RankCertificateComponent {
    /// Columns of the minor (must match the number of rows).
    MinorColumns,
    /// Numerator coefficient matrix of a rational column span.
    Numerators,
    /// Common denominators for rational column dependencies.
    Denominators,
    /// Coefficient matrix of a prime-field column span.
    PrimeCoefficients,
}

/// Verification failed. An error never carries a partial rank result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RankCertificateError {
    /// An explicitly empty matrix was given two positive dimensions.
    InvalidEmptyShape,
    /// The specified witness belongs to a different target field.
    WitnessFieldMismatch,
    /// A witness used too many selected rows/columns.
    WitnessWidth {
        /// Supplied witness width.
        width: usize,
        /// Smaller dimension of the matrix.
        maximum: usize,
    },
    /// A witness index was out of bounds or not strictly increasing.
    InvalidSelection {
        /// Witness coordinate axis.
        axis: RankCertificateAxis,
        /// Zero-based position within the supplied selection.
        position: usize,
        /// Value at that position.
        index: usize,
    },
    /// A witness buffer did not have its required shape.
    WitnessLength {
        /// Component whose length was wrong.
        component: RankCertificateComponent,
        /// Required length.
        expected: usize,
        /// Provided length.
        actual: usize,
    },
    /// A rational denominator was nonpositive.
    InvalidDenominator {
        /// Input column whose common denominator was nonpositive.
        column: usize,
    },
    /// A prime-field coefficient was outside the canonical residue range.
    InvalidResidue {
        /// Flat row-major index in the coefficient matrix.
        index: usize,
    },
    /// The selected minor is singular in the field used to check it.
    SingularMinor,
    /// The upper witness fails at an entry, possibly an implicit zero.
    EntryMismatch {
        /// Row of the failed equality.
        row: usize,
        /// Column of the failed equality.
        column: usize,
    },
    /// Independently checked bounds unexpectedly crossed.
    InconsistentBounds,
    /// The explicit arithmetic, work or allocation limit prevented verification.
    Explicit(Error),
}

impl fmt::Display for RankCertificateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "rank certificate error: {self:?}")
    }
}

impl StandardError for RankCertificateError {
    fn source(&self) -> Option<&(dyn StandardError + 'static)> {
        match self {
            Self::Explicit(error) => Some(error),
            _ => None,
        }
    }
}

impl From<Error> for RankCertificateError {
    fn from(error: Error) -> Self {
        Self::Explicit(error)
    }
}

impl RankCertificateMatrix<'_> {
    fn dimensions(self) -> Result<(usize, usize), RankCertificateError> {
        match self {
            Self::Dense(matrix) => Ok(matrix.dimensions()),
            Self::Sparse(matrix) => Ok(matrix.dimensions()),
            Self::Empty { rows, columns } if rows == 0 || columns == 0 => Ok((rows, columns)),
            Self::Empty { .. } => Err(RankCertificateError::InvalidEmptyShape),
        }
    }

    fn coefficient(self, offset: usize, budget: &mut Budget) -> Result<i64, Error> {
        match self {
            Self::Dense(matrix) => {
                budget.work(1)?;
                Ok(matrix.entries()[offset])
            }
            Self::Sparse(matrix) => {
                let entries = matrix.entries();
                // One bound for the binary search and retrieving the result.
                let bits = usize::BITS - entries.len().leading_zeros();
                budget.work(bits as usize + 1)?;
                Ok(entries
                    .binary_search_by_key(&offset, |&(index, _)| index)
                    .map_or(0, |index| entries[index].1))
            }
            Self::Empty { .. } => Ok(0),
        }
    }
}

fn checked_cells(left: usize, right: usize) -> Result<usize, Error> {
    left.checked_mul(right)
        .ok_or(Error::LimitExceeded(Resource::Entries))
}

fn check_length(
    expected: usize,
    actual: usize,
    component: RankCertificateComponent,
) -> Result<(), RankCertificateError> {
    if expected == actual {
        Ok(())
    } else {
        Err(RankCertificateError::WitnessLength {
            component,
            expected,
            actual,
        })
    }
}

fn check_width(width: usize, maximum: usize) -> Result<(), RankCertificateError> {
    if width <= maximum {
        Ok(())
    } else {
        Err(RankCertificateError::WitnessWidth { width, maximum })
    }
}

fn check_selection(
    selection: &[usize],
    extent: usize,
    axis: RankCertificateAxis,
    budget: &mut Budget,
) -> Result<(), RankCertificateError> {
    budget.entries(selection.len())?;
    budget.work(selection.len())?;
    let mut previous = None;
    for (position, &index) in selection.iter().enumerate() {
        if index >= extent || previous.is_some_and(|earlier| earlier >= index) {
            return Err(RankCertificateError::InvalidSelection {
                axis,
                position,
                index,
            });
        }
        previous = Some(index);
    }
    Ok(())
}

fn minor_entries<T: Copy + Default>(
    matrix: RankCertificateMatrix<'_>,
    columns: usize,
    minor: RankMinor<'_>,
    convert: impl Fn(i64) -> T,
    budget: &mut Budget,
) -> Result<Vec<T>, Error> {
    let n = minor.rows.len();
    let cells = checked_cells(n, n)?;
    budget.entries(cells)?;
    budget.work(cells)?;
    let mut scratch = budget.zeros(cells)?;
    for (i, &row) in minor.rows.iter().enumerate() {
        for (j, &column) in minor.columns.iter().enumerate() {
            scratch[i * n + j] = convert(matrix.coefficient(row * columns + column, budget)?);
        }
    }
    Ok(scratch)
}

fn check_rational_minor(
    matrix: RankCertificateMatrix<'_>,
    columns: usize,
    minor: RankMinor<'_>,
    budget: &mut Budget,
) -> Result<(), RankCertificateError> {
    let n = minor.rows.len();
    let mut scratch = minor_entries(
        matrix,
        columns,
        minor,
        |value| LinearValue::from_integer(value, None),
        budget,
    )?;
    for column in 0..n {
        budget.work(n - column)?;
        let pivot = (column..n)
            .find(|&row| scratch[row * n + column].numerator() != 0)
            .ok_or(RankCertificateError::SingularMinor)?;
        reduce_pivot(&mut scratch, n, column, column, pivot, None, budget)?;
    }
    Ok(())
}

fn check_prime_minor(
    matrix: RankCertificateMatrix<'_>,
    columns: usize,
    minor: RankMinor<'_>,
    field: PrimeField,
    budget: &mut Budget,
) -> Result<(), RankCertificateError> {
    let n = minor.rows.len();
    let mut scratch = minor_entries(
        matrix,
        columns,
        minor,
        |value| field.reduce_i64(value),
        budget,
    )?;
    for column in 0..n {
        budget.work(n - column)?;
        let pivot_row = (column..n)
            .find(|&row| scratch[row * n + column] != 0)
            .ok_or(RankCertificateError::SingularMinor)?;
        if pivot_row != column {
            budget.work(n - column)?;
            for j in column..n {
                scratch.swap(column * n + j, pivot_row * n + j);
            }
        }
        let pivot = scratch[column * n + column];
        budget.work(n - column - 1)?;
        for row in column + 1..n {
            let below = scratch[row * n + column];
            if below == 0 {
                continue;
            }

            // Scaling by a nonzero pivot and subtracting a multiple of its
            // row preserves determinant nonvanishing, so no inverse is needed.
            budget.loop_work(n - column, 3)?;
            scratch[row * n + column] = 0;
            for j in column + 1..n {
                scratch[row * n + j] = field.subtract(
                    field.multiply(pivot, scratch[row * n + j]),
                    field.multiply(below, scratch[column * n + j]),
                );
            }
        }
    }
    Ok(())
}

fn verify_lower(
    matrix: RankCertificateMatrix<'_>,
    (rows, columns): (usize, usize),
    target: RankCertificateField,
    witness: LowerRankWitness<'_>,
    budget: &mut Budget,
) -> Result<usize, RankCertificateError> {
    let (minor, proof_field) = match witness {
        LowerRankWitness::Minor(minor) => (minor, target),
        LowerRankWitness::RationalModularMinor { minor, field } => {
            if target != RankCertificateField::Rational {
                return Err(RankCertificateError::WitnessFieldMismatch);
            }
            (minor, RankCertificateField::Prime(field))
        }
    };
    let width = minor.rows.len();
    check_length(
        width,
        minor.columns.len(),
        RankCertificateComponent::MinorColumns,
    )?;
    check_width(width, rows.min(columns))?;
    check_selection(minor.rows, rows, RankCertificateAxis::Row, budget)?;
    check_selection(minor.columns, columns, RankCertificateAxis::Column, budget)?;
    if width != 0 {
        match proof_field {
            RankCertificateField::Rational => check_rational_minor(matrix, columns, minor, budget)?,
            RankCertificateField::Prime(field) => {
                check_prime_minor(matrix, columns, minor, field, budget)?;
            }
        }
    }
    Ok(width)
}

fn verify_zero(
    matrix: RankCertificateMatrix<'_>,
    columns: usize,
    field: RankCertificateField,
    budget: &mut Budget,
) -> Result<(), RankCertificateError> {
    let mismatch = match matrix {
        RankCertificateMatrix::Dense(matrix) => {
            budget.work(matrix.entries().len())?;
            matrix
                .entries()
                .iter()
                .position(|&value| !field.is_zero(value))
        }
        RankCertificateMatrix::Sparse(matrix) => {
            budget.work(matrix.entries().len())?;
            matrix
                .entries()
                .iter()
                .find_map(|&(offset, value)| (!field.is_zero(value)).then_some(offset))
        }
        RankCertificateMatrix::Empty { .. } => None,
    };
    if let Some(offset) = mismatch {
        Err(RankCertificateError::EntryMismatch {
            row: offset / columns,
            column: offset % columns,
        })
    } else {
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum Span<'a> {
    Rational {
        numerators: &'a [i128],
        denominators: &'a [i128],
    },
    Prime {
        field: PrimeField,
        coefficients: &'a [u64],
    },
}

impl Span<'_> {
    fn check_cell(
        self,
        basis_values: &[i64],
        columns: usize,
        column: usize,
        coefficient: i64,
    ) -> Result<bool, Error> {
        match self {
            Self::Rational {
                numerators,
                denominators,
            } => {
                let mut sum = 0i128;
                for (i, &basis) in basis_values.iter().enumerate() {
                    let term = i128::from(basis)
                        .checked_mul(numerators[i * columns + column])
                        .ok_or(Error::ArithmeticOverflow)?;
                    sum = sum.checked_add(term).ok_or(Error::ArithmeticOverflow)?;
                }
                let expected = i128::from(coefficient)
                    .checked_mul(denominators[column])
                    .ok_or(Error::ArithmeticOverflow)?;
                Ok(sum == expected)
            }
            Self::Prime {
                field,
                coefficients,
            } => {
                let mut sum = 0u64;
                for (i, &basis) in basis_values.iter().enumerate() {
                    sum = field.add(
                        sum,
                        field.multiply(field.reduce_i64(basis), coefficients[i * columns + column]),
                    );
                }
                Ok(sum == field.reduce_i64(coefficient))
            }
        }
    }
}

fn verify_upper(
    matrix: RankCertificateMatrix<'_>,
    (rows, columns): (usize, usize),
    target: RankCertificateField,
    witness: UpperRankWitness<'_>,
    budget: &mut Budget,
) -> Result<usize, RankCertificateError> {
    let (basis_columns, span) = match (target, witness) {
        (field, UpperRankWitness::Zero) => {
            verify_zero(matrix, columns, field, budget)?;
            return Ok(0);
        }
        (
            RankCertificateField::Rational,
            UpperRankWitness::RationalColumnSpan {
                basis_columns,
                numerators,
                denominators,
            },
        ) => {
            let len = checked_cells(basis_columns.len(), columns)?;
            check_length(len, numerators.len(), RankCertificateComponent::Numerators)?;
            check_length(
                columns,
                denominators.len(),
                RankCertificateComponent::Denominators,
            )?;
            budget.entries(len)?;
            budget.entries(denominators.len())?;
            budget.work(denominators.len())?;
            if let Some(column) = denominators.iter().position(|&value| value <= 0) {
                return Err(RankCertificateError::InvalidDenominator { column });
            }
            (
                basis_columns,
                Span::Rational {
                    numerators,
                    denominators,
                },
            )
        }
        (
            RankCertificateField::Prime(field),
            UpperRankWitness::PrimeColumnSpan {
                basis_columns,
                coefficients,
            },
        ) => {
            let len = checked_cells(basis_columns.len(), columns)?;
            check_length(
                len,
                coefficients.len(),
                RankCertificateComponent::PrimeCoefficients,
            )?;
            budget.entries(len)?;
            budget.work(len)?;
            if let Some(index) = coefficients
                .iter()
                .position(|&value| value >= field.modulus())
            {
                return Err(RankCertificateError::InvalidResidue { index });
            }
            (
                basis_columns,
                Span::Prime {
                    field,
                    coefficients,
                },
            )
        }
        _ => return Err(RankCertificateError::WitnessFieldMismatch),
    };
    let width = basis_columns.len();
    check_width(width, rows.min(columns))?;
    check_selection(basis_columns, columns, RankCertificateAxis::Column, budget)?;
    if width == 0 {
        verify_zero(matrix, columns, target, budget)?;
        return Ok(0);
    }

    // Admit the full arithmetic pass before allocating scratch. The sparse
    // path streams actual entries, including implicit zero cells, and never
    // allocates an ambient matrix or the witness product.
    let cells = checked_cells(rows, columns)?;
    budget.loop_work(cells, width)?;
    budget.loop_work(cells, 2)?;
    budget.work(width)?;
    let mut basis_values = budget.zeros::<i64>(width)?;
    let mut sparse_cursor = 0;
    for row in 0..rows {
        for (value, &basis_column) in basis_values.iter_mut().zip(basis_columns) {
            *value = matrix.coefficient(row * columns + basis_column, budget)?;
        }
        for column in 0..columns {
            let offset = row * columns + column;
            let coefficient = match matrix {
                RankCertificateMatrix::Dense(matrix) => matrix.entries()[offset],
                RankCertificateMatrix::Sparse(matrix) => {
                    match matrix.entries().get(sparse_cursor) {
                        Some(&(stored, value)) if stored == offset => {
                            sparse_cursor += 1;
                            value
                        }
                        _ => 0,
                    }
                }
                RankCertificateMatrix::Empty { .. } => 0,
            };
            if !span.check_cell(&basis_values, columns, column, coefficient)? {
                return Err(RankCertificateError::EntryMismatch { row, column });
            }
        }
    }
    Ok(width)
}

/// Verify all supplied witnesses against a trusted matrix and return rank bounds.
///
/// An omitted witness leaves the corresponding dimension-only bound intact.
/// Arbitrary nonzero-width column spans visit every ambient cell; they do not
/// densify sparse input, but can exceed the work cap on large sparse shapes.
/// Scaled rational products and rational minor elimination use fixed-width
/// checked arithmetic. Overflow is inconclusive, never acceptance or a
/// fallback to modular upper bounds. One budget covers both checks.
pub fn verify_rank_certificate(
    matrix: RankCertificateMatrix<'_>,
    field: RankCertificateField,
    certificate: RankCertificate<'_>,
    limits: Limits,
) -> Result<VerifiedRankBounds, RankCertificateError> {
    let dimensions = matrix.dimensions()?;
    let mut budget = Budget::new(limits);
    budget.order(2)?;
    let lower = match certificate.lower {
        Some(witness) => verify_lower(matrix, dimensions, field, witness, &mut budget)?,
        None => 0,
    };
    let upper = match certificate.upper {
        Some(witness) => verify_upper(matrix, dimensions, field, witness, &mut budget)?,
        None => dimensions.0.min(dimensions.1),
    };
    if lower > upper {
        return Err(RankCertificateError::InconsistentBounds);
    }
    let (requested_bytes, work_units) = budget.usage();
    Ok(VerifiedRankBounds {
        field,
        lower,
        upper,
        requested_bytes,
        work_units,
    })
}
