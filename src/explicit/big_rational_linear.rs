//! Bounded exact linear systems and square invariants over arbitrary-precision rationals.
//!
//! The solver records elementary row operations, and replay checks an
//! untrusted operation tape against the caller's matrix and right-hand side.
//! Only a completed coefficient reduced row echelon form yields an outcome.
//! All intermediate fractions use the checked rational arithmetic substrate.
//! Neither the solver nor replay narrows coefficients, approximates, or
//! returns a partial rank or solution on exhaustion.

use std::{error, fmt};

use crate::{
    big_rational::BigRational,
    bigint::{BigIntBudget, BigIntError},
};

use super::{Error, Limits, big_rational_tensor::BigRationalDenseTensor, storage::Budget};

mod square;
pub use square::{
    BigRationalSquareInverse, BigRationalSquareMode, BigRationalSquareOutcome,
    BigRationalSquareReduction, BigRationalSquareReplay, analyze_big_rational_square,
    replay_big_rational_square, verify_big_rational_inverse,
};

/// An invertible elementary row operation on a coefficient or augmented system.
///
/// Row numbers are zero-based. Swap and addition name distinct rows; a
/// scaling factor must be nonzero. An addition with zero factor is valid
/// but still subject to all operation and resource checks.
#[derive(Debug, Eq, PartialEq)]
pub enum BigRationalRowOperation {
    Swap {
        first: usize,
        second: usize,
    },
    Scale {
        row: usize,
        factor: BigRational,
    },
    AddScaled {
        target: usize,
        source: usize,
        factor: BigRational,
    },
}

/// Complete affine solution description, using increasing free columns.
#[derive(Debug, Eq, PartialEq)]
pub struct BigRationalAffineSolution {
    /// Particular solution with every free coordinate set to zero.
    pub particular: Vec<BigRational>,
    /// Free column indices, in strictly increasing order.
    pub free_columns: Vec<usize>,
    /// Nullspace basis vectors concatenated in free-column order.
    ///
    /// Each vector has exactly `particular.len()` entries; its associated
    /// free coordinate is one, with all other free coordinates zero.
    /// A unique solution has an empty basis and empty free-column list.
    pub nullspace_basis: Vec<BigRational>,
}

/// Consistency of a fully reduced system.
#[derive(Debug, Eq, PartialEq)]
pub enum BigRationalLinearStatus {
    Consistent(BigRationalAffineSolution),
    /// The named row in the replayed augmented system has all-zero
    /// coefficients and a nonzero right-hand side.
    Inconsistent {
        contradiction_row: usize,
    },
}

/// The exact coefficient rank and full consistency outcome.
#[derive(Debug, Eq, PartialEq)]
pub struct BigRationalLinearOutcome {
    /// Rank of the coefficient matrix (not the augmented matrix).
    pub rank: usize,
    /// Leading columns of the reduced coefficient matrix.
    pub pivot_columns: Vec<usize>,
    pub status: BigRationalLinearStatus,
}

/// Resource usage of one completed linear-algebra call, excluding prior work.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BigRationalLinearUsage {
    /// Logical matrix, operation and output work, not physical instructions.
    pub execution_work: usize,
    /// Cumulative requested buffer bytes, not peak resident memory.
    pub requested_bytes: usize,
    /// Logical work charged to the caller's shared integer budget.
    pub arithmetic_work: u64,
    /// Requested allocation bytes charged to that integer budget.
    pub arithmetic_requested_bytes: usize,
}

/// A completed solve and its replayable row operation certificate.
#[derive(Debug, Eq, PartialEq)]
pub struct BigRationalLinearSolve {
    pub outcome: BigRationalLinearOutcome,
    pub operations: Vec<BigRationalRowOperation>,
    pub usage: BigRationalLinearUsage,
}

/// An independently derived outcome of a completed replay.
#[derive(Debug, Eq, PartialEq)]
pub struct BigRationalLinearReplay {
    pub outcome: BigRationalLinearOutcome,
    pub usage: BigRationalLinearUsage,
}

/// Failure to complete a linear-algebra operation or validate a certificate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BigRationalLinearError {
    /// Shape, matrix metadata, requested buffers or logical work limit.
    Storage(Error),
    /// Checked scalar arithmetic / integer limb, work or byte admission.
    Arithmetic(BigIntError),
    /// A supplied operation is not an allowed invertible row operation.
    InvalidOperation { step: usize },
    /// The supplied tape does not produce a coefficient RREF.
    NotReduced { row: usize },
    /// A square matrix was required.
    NotSquare { rows: usize, columns: usize },
    /// A supplied inverse matrix has a different order than the trusted matrix.
    InverseOrderMismatch { expected: usize, actual: usize },
    /// The product with a supplied inverse is not the identity at this entry.
    InverseMismatch { row: usize, column: usize },
}

impl From<Error> for BigRationalLinearError {
    fn from(error: Error) -> Self {
        Self::Storage(error)
    }
}
impl From<BigIntError> for BigRationalLinearError {
    fn from(error: BigIntError) -> Self {
        Self::Arithmetic(error)
    }
}
impl fmt::Display for BigRationalLinearError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(error) => write!(f, "rational linear system: {error}"),
            Self::Arithmetic(error) => write!(f, "rational linear arithmetic: {error}"),
            Self::InvalidOperation { step } => write!(f, "invalid row operation at step {step}"),
            Self::NotReduced { row } => write!(f, "coefficient matrix is not reduced at row {row}"),
            Self::NotSquare { rows, columns } => {
                write!(f, "a square matrix is required, got {rows} × {columns}")
            }
            Self::InverseOrderMismatch { expected, actual } => write!(
                f,
                "inverse matrix order {actual} differs from trusted order {expected}"
            ),
            Self::InverseMismatch { row, column } => write!(
                f,
                "matrix times supplied inverse differs from identity at ({row}, {column})"
            ),
        }
    }
}
impl error::Error for BigRationalLinearError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            Self::Arithmetic(error) => Some(error),
            _ => None,
        }
    }
}

type Result<T> = std::result::Result<T, BigRationalLinearError>;

fn is_one(value: &BigRational) -> bool {
    value.numerator().try_to_u64() == Some(1) && value.denominator().try_to_u64() == Some(1)
}

struct Augmented {
    rows: usize,
    columns: usize,
    width: usize,
    cells: Vec<BigRational>,
}

impl Augmented {
    fn new(
        matrix: &BigRationalDenseTensor,
        right_hand_side: &[BigRational],
        execution: &mut Budget,
        arithmetic: &mut BigIntBudget,
    ) -> Result<Self> {
        execution.order(2)?;
        let &[rows, columns] = matrix.shape().extents() else {
            return Err(Error::OrderMismatch {
                expected: 2,
                actual: matrix.shape().extents().len(),
            }
            .into());
        };
        if right_hand_side.len() != rows {
            return Err(Error::EntryCountMismatch {
                expected: rows,
                actual: right_hand_side.len(),
            }
            .into());
        }
        let width = columns.checked_add(1).ok_or(Error::ShapeOverflow)?;
        let count = rows.checked_mul(width).ok_or(Error::ShapeOverflow)?;
        execution.entries(count)?;
        execution.work(count)?;
        let mut cells = execution.reserve(count)?;
        for (row, value) in matrix.entries().chunks_exact(columns).zip(right_hand_side) {
            for coefficient in row {
                cells.push(coefficient.checked_clone(arithmetic)?);
            }
            cells.push(value.checked_clone(arithmetic)?);
        }
        Ok(Self {
            rows,
            columns,
            width,
            cells,
        })
    }

    fn at(&self, row: usize, column: usize) -> &BigRational {
        &self.cells[row * self.width + column]
    }

    // Only need a borrowed, constant-time limb metadata inspection. Factors
    // are admitted even if a zero add or zero source row avoids arithmetic.
    fn admit_factor(factor: &BigRational, arithmetic: &BigIntBudget) -> Result<()> {
        if factor
            .numerator()
            .limb_len()
            .max(factor.denominator().limb_len())
            > arithmetic.limits().max_limbs
        {
            return Err(BigIntError::LimbLimit.into());
        }
        Ok(())
    }

    fn apply(
        &mut self,
        operation: &BigRationalRowOperation,
        step: usize,
        execution: &mut Budget,
        arithmetic: &mut BigIntBudget,
    ) -> Result<()> {
        let invalid = BigRationalLinearError::InvalidOperation { step };
        execution.work(1)?;
        match operation {
            BigRationalRowOperation::Swap { first, second } => {
                if first == second || *first >= self.rows || *second >= self.rows {
                    return Err(invalid);
                }
                execution.work(self.width)?;
                for j in 0..self.width {
                    self.cells
                        .swap(first * self.width + j, second * self.width + j);
                }
            }
            BigRationalRowOperation::Scale { row, factor } => {
                if *row >= self.rows || factor.is_zero() {
                    return Err(invalid);
                }
                Self::admit_factor(factor, arithmetic)?;
                execution.work(self.width)?;
                if !is_one(factor) {
                    for j in 0..self.width {
                        let at = row * self.width + j;
                        if !self.cells[at].is_zero() {
                            self.cells[at] = self.cells[at].checked_mul(factor, arithmetic)?;
                        }
                    }
                }
            }
            BigRationalRowOperation::AddScaled {
                target,
                source,
                factor,
            } => {
                if target == source || *target >= self.rows || *source >= self.rows {
                    return Err(invalid);
                }
                Self::admit_factor(factor, arithmetic)?;
                execution.work(self.width)?;
                if !factor.is_zero() {
                    for j in 0..self.width {
                        let from = self.at(*source, j);
                        if from.is_zero() {
                            continue;
                        }
                        let product = from.checked_mul(factor, arithmetic)?;
                        let at = target * self.width + j;
                        self.cells[at] = self.cells[at].checked_add(&product, arithmetic)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn record(
        &mut self,
        operations: &mut Vec<BigRationalRowOperation>,
        operation: BigRationalRowOperation,
        execution: &mut Budget,
        arithmetic: &mut BigIntBudget,
    ) -> Result<()> {
        self.apply(&operation, operations.len(), execution, arithmetic)?;
        // The entire worst-case tape capacity is admitted before elimination.
        operations.push(operation);
        Ok(())
    }

    fn reduce(
        &mut self,
        execution: &mut Budget,
        arithmetic: &mut BigIntBudget,
    ) -> Result<Vec<BigRationalRowOperation>> {
        // Each pivot needs at most one swap, one scale, and rows-1 additions.
        // This bounds the tape even with no right-hand side. Admit it even
        // if the input rank is low, so pushes never reallocate.
        let capacity = self
            .rows
            .min(self.columns)
            .checked_mul(self.rows.checked_add(1).ok_or(Error::ShapeOverflow)?)
            .ok_or(Error::ShapeOverflow)?;
        execution.entries(capacity)?;
        let mut operations = execution.reserve(capacity)?;
        let mut next_row = 0;
        for column in 0..self.columns {
            if next_row == self.rows {
                break;
            }
            execution.work(self.rows - next_row)?;
            let Some(pivot) = (next_row..self.rows).find(|&r| !self.at(r, column).is_zero()) else {
                continue;
            };
            if pivot != next_row {
                self.record(
                    &mut operations,
                    BigRationalRowOperation::Swap {
                        first: next_row,
                        second: pivot,
                    },
                    execution,
                    arithmetic,
                )?;
            }
            if !is_one(self.at(next_row, column)) {
                let factor = self.at(next_row, column).checked_reciprocal(arithmetic)?;
                self.record(
                    &mut operations,
                    BigRationalRowOperation::Scale {
                        row: next_row,
                        factor,
                    },
                    execution,
                    arithmetic,
                )?;
            }
            execution.work(self.rows)?;
            for target in 0..self.rows {
                if target == next_row || self.at(target, column).is_zero() {
                    continue;
                }
                let factor = self
                    .at(target, column)
                    .checked_clone(arithmetic)?
                    .into_negated();
                self.record(
                    &mut operations,
                    BigRationalRowOperation::AddScaled {
                        target,
                        source: next_row,
                        factor,
                    },
                    execution,
                    arithmetic,
                )?;
            }
            next_row += 1;
        }
        Ok(operations)
    }

    // This never relies on the solver's selected pivots, operation count or
    // reduction strategy. Check normal-form conditions on the entire replay
    // before deriving any claimed rank, consistency or kernel.
    fn verified_pivots(&self, execution: &mut Budget) -> Result<Vec<usize>> {
        let mut pivots = execution.reserve::<usize>(self.rows.min(self.columns))?;
        execution.loop_work(self.rows, self.width)?;
        let mut saw_zero_row = false;
        for row in 0..self.rows {
            let Some(pivot) = (0..self.columns).find(|&j| !self.at(row, j).is_zero()) else {
                saw_zero_row = true;
                continue;
            };
            if saw_zero_row
                || pivots.last().is_some_and(|&last| last >= pivot)
                || !is_one(self.at(row, pivot))
            {
                return Err(BigRationalLinearError::NotReduced { row });
            }
            execution.work(self.rows)?;
            if (0..self.rows).any(|r| r != row && !self.at(r, pivot).is_zero()) {
                return Err(BigRationalLinearError::NotReduced { row });
            }
            pivots.push(pivot);
        }
        Ok(pivots)
    }

    fn outcome(
        &self,
        execution: &mut Budget,
        arithmetic: &mut BigIntBudget,
    ) -> Result<BigRationalLinearOutcome> {
        let pivots = self.verified_pivots(execution)?;
        let rank = pivots.len();
        // The full row-width precharge in verified_pivots includes these
        // right-hand-side inspections; only zero coefficient rows can contradict.
        let contradiction = (rank..self.rows).find(|&row| !self.at(row, self.columns).is_zero());
        let status = match contradiction {
            Some(contradiction_row) => BigRationalLinearStatus::Inconsistent { contradiction_row },
            None => {
                BigRationalLinearStatus::Consistent(self.solution(&pivots, execution, arithmetic)?)
            }
        };
        Ok(BigRationalLinearOutcome {
            rank,
            pivot_columns: pivots,
            status,
        })
    }

    fn solution(
        &self,
        pivots: &[usize],
        execution: &mut Budget,
        arithmetic: &mut BigIntBudget,
    ) -> Result<BigRationalAffineSolution> {
        let free = self.columns - pivots.len();
        let basis_count = self.columns.checked_mul(free).ok_or(Error::ShapeOverflow)?;
        execution.entries(basis_count)?;
        execution.work(self.columns)?;
        execution.work(basis_count)?;
        let mut particular = execution.reserve(self.columns)?;
        let mut free_columns = execution.reserve(free)?;
        let mut nullspace_basis = execution.reserve(basis_count)?;
        let mut next_pivot = 0;
        for column in 0..self.columns {
            if pivots.get(next_pivot) == Some(&column) {
                particular.push(
                    self.at(next_pivot, self.columns)
                        .checked_clone(arithmetic)?,
                );
                next_pivot += 1;
            } else {
                free_columns.push(column);
                particular.push(BigRational::zero(arithmetic)?);
            }
        }
        for &free_column in &free_columns {
            let mut next_pivot = 0;
            for column in 0..self.columns {
                let value = if pivots.get(next_pivot) == Some(&column) {
                    let value = self.at(next_pivot, free_column).checked_clone(arithmetic)?;
                    next_pivot += 1;
                    value.into_negated()
                } else if column == free_column {
                    BigRational::from_i128(1, 1, arithmetic)?
                } else {
                    BigRational::zero(arithmetic)?
                };
                nullspace_basis.push(value);
            }
        }
        Ok(BigRationalAffineSolution {
            particular,
            free_columns,
            nullspace_basis,
        })
    }
}

fn usage(
    execution: Budget,
    arithmetic: &BigIntBudget,
    before: (u64, usize),
) -> BigRationalLinearUsage {
    let (requested_bytes, execution_work) = execution.usage();
    BigRationalLinearUsage {
        requested_bytes,
        execution_work,
        arithmetic_work: arithmetic.work_used() - before.0,
        arithmetic_requested_bytes: arithmetic.bytes_used() - before.1,
    }
}

/// Solve exactly over ℚ by deterministic first-nonzero-pivot Gauss–Jordan
/// elimination, returning an invertible operation tape and complete outcome.
///
/// A positive-dimensional rank-two dense tensor and one right-hand side are
/// required. The explicit limits admit the augmented cell buffer, output
/// vectors, and worst-case tape capacity, including zero-rank inputs; the
/// shared integer budget accounts for copied integers and intermediate
/// scalar arithmetic. No charges are refunded. A resource error can occur
/// even if an alternate algorithm, pivot order or more economical certificate
/// would fit. This is a general checked dense solver, not a fraction-free or
/// asymptotically fast backend.
pub fn solve_big_rational(
    matrix: &BigRationalDenseTensor,
    right_hand_side: &[BigRational],
    limits: Limits,
    arithmetic: &mut BigIntBudget,
) -> Result<BigRationalLinearSolve> {
    let before = (arithmetic.work_used(), arithmetic.bytes_used());
    let mut execution = Budget::new(limits);
    let mut augmented = Augmented::new(matrix, right_hand_side, &mut execution, arithmetic)?;
    let operations = augmented.reduce(&mut execution, arithmetic)?;
    let outcome = augmented.outcome(&mut execution, arithmetic)?;
    Ok(BigRationalLinearSolve {
        outcome,
        operations,
        usage: usage(execution, arithmetic, before),
    })
}

/// Verify an external row-operation certificate against the exact trusted
/// input and derive the result afresh. Each operation is invertible and the
/// complete reduced coefficient matrix is checked, so this certifies rank,
/// consistency, and (where applicable) the entire affine solution set.
/// Different valid tapes may give different contradiction rows but only
/// correct outcomes. If verifying someone else's claimed result, compare
/// it to the replay outcome; no claimed output or hash is trusted by this
/// in-memory API.
pub fn replay_big_rational_linear_system(
    matrix: &BigRationalDenseTensor,
    right_hand_side: &[BigRational],
    operations: &[BigRationalRowOperation],
    limits: Limits,
    arithmetic: &mut BigIntBudget,
) -> Result<BigRationalLinearReplay> {
    let before = (arithmetic.work_used(), arithmetic.bytes_used());
    let mut execution = Budget::new(limits);
    execution.entries(operations.len())?;
    let mut augmented = Augmented::new(matrix, right_hand_side, &mut execution, arithmetic)?;
    for (step, operation) in operations.iter().enumerate() {
        augmented.apply(operation, step, &mut execution, arithmetic)?;
    }
    let outcome = augmented.outcome(&mut execution, arithmetic)?;
    Ok(BigRationalLinearReplay {
        outcome,
        usage: usage(execution, arithmetic, before),
    })
}
