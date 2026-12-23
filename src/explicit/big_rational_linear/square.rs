//! Exact square determinants, optional inverses and independent replay.

use super::{
    Augmented, BigRational, BigRationalLinearError, BigRationalLinearUsage,
    BigRationalRowOperation, Budget, Error, Limits, Result, is_one, usage,
};
use crate::{
    bigint::BigIntBudget,
    explicit::{Shape, big_rational_tensor::BigRationalDenseTensor},
};

/// Which outputs to derive from a verified square coefficient reduction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BigRationalSquareMode {
    /// Rank, determinant and row-operation certificate, without an inverse.
    DeterminantOnly,
    /// Also compute the inverse if the matrix has full rank.
    DeterminantAndInverse,
}

/// Inverse status of a checked square matrix.
#[derive(Debug, Eq, PartialEq)]
pub enum BigRationalSquareInverse {
    /// The matrix is singular, regardless of the requested mode.
    Singular,
    /// The matrix is invertible but only its determinant was requested.
    NotRequested,
    /// The exact inverse in ordinary row-major rational tensor storage.
    Invertible(BigRationalDenseTensor),
}

/// Outcome of a full square reduction, with exact rank and determinant.
#[derive(Debug, Eq, PartialEq)]
pub struct BigRationalSquareOutcome {
    /// Rank of the trusted square matrix.
    pub rank: usize,
    /// Exact determinant, zero if and only if the matrix is singular.
    pub determinant: BigRational,
    pub inverse: BigRationalSquareInverse,
}

/// Computed outcome plus replayable row operations.
#[derive(Debug, Eq, PartialEq)]
pub struct BigRationalSquareReduction {
    pub outcome: BigRationalSquareOutcome,
    pub operations: Vec<BigRationalRowOperation>,
    pub usage: BigRationalLinearUsage,
}

/// Outcome derived afresh from an untrusted row-operation tape.
#[derive(Debug, Eq, PartialEq)]
pub struct BigRationalSquareReplay {
    pub outcome: BigRationalSquareOutcome,
    pub usage: BigRationalLinearUsage,
}

fn square_order(matrix: &BigRationalDenseTensor, execution: &mut Budget) -> Result<usize> {
    execution.order(2)?;
    let &[rows, columns] = matrix.shape().extents() else {
        return Err(Error::OrderMismatch {
            expected: 2,
            actual: matrix.shape().extents().len(),
        }
        .into());
    };
    if rows != columns {
        return Err(BigRationalLinearError::NotSquare { rows, columns });
    }
    execution.entries(matrix.entries().len())?;
    Ok(rows)
}

fn coefficient_copy(
    matrix: &BigRationalDenseTensor,
    execution: &mut Budget,
    arithmetic: &mut BigIntBudget,
) -> Result<Augmented> {
    let order = square_order(matrix, execution)?;
    let count = matrix.entries().len();
    execution.work(count)?;
    let mut cells = execution.reserve(count)?;
    for value in matrix.entries() {
        cells.push(value.checked_clone(arithmetic)?);
    }
    Ok(Augmented {
        rows: order,
        columns: order,
        width: order,
        cells,
    })
}

fn identity(
    order: usize,
    execution: &mut Budget,
    arithmetic: &mut BigIntBudget,
) -> Result<Augmented> {
    let count = order.checked_mul(order).ok_or(Error::ShapeOverflow)?;
    execution.entries(count)?;
    execution.work(count)?;
    let mut cells = execution.reserve(count)?;
    for row in 0..order {
        for column in 0..order {
            cells.push(if row == column {
                BigRational::from_i128(1, 1, arithmetic)?
            } else {
                BigRational::zero(arithmetic)?
            });
        }
    }
    Ok(Augmented {
        rows: order,
        columns: order,
        width: order,
        cells,
    })
}

fn replay_operations(
    matrix: &mut Augmented,
    operations: &[BigRationalRowOperation],
    execution: &mut Budget,
    arithmetic: &mut BigIntBudget,
) -> Result<()> {
    for (step, operation) in operations.iter().enumerate() {
        matrix.apply(operation, step, execution, arithmetic)?;
    }
    Ok(())
}

fn derive(
    reduced: Augmented,
    operations: &[BigRationalRowOperation],
    mode: BigRationalSquareMode,
    execution: &mut Budget,
    arithmetic: &mut BigIntBudget,
) -> Result<BigRationalSquareOutcome> {
    let order = reduced.rows;
    let rank = reduced.verified_pivots(execution)?.len();
    if rank != order {
        // An invertible operation product cannot change rank. In the
        // singular case no determinant-factor product or identity buffer
        // is needed, even if an inverse was requested.
        return Ok(BigRationalSquareOutcome {
            rank,
            determinant: BigRational::zero(arithmetic)?,
            inverse: BigRationalSquareInverse::Singular,
        });
    }
    // A verified full-rank square RREF must be I. The determinant of the
    // elementary operation product E is (-1)^(swaps) times the product of
    // the nonzero row scaling factors. Since EA = I, det(A) = 1/det(E).
    // No add-scaled operation changes the determinant.
    drop(reduced);
    execution.work(operations.len())?;
    let mut determinant = BigRational::from_i128(1, 1, arithmetic)?;
    for operation in operations {
        match operation {
            BigRationalRowOperation::Swap { .. } => determinant = determinant.into_negated(),
            BigRationalRowOperation::Scale { factor, .. } => {
                if !is_one(factor) {
                    determinant = determinant.checked_div(factor, arithmetic)?;
                }
            }
            BigRationalRowOperation::AddScaled { .. } => {}
        }
    }
    let inverse = match mode {
        BigRationalSquareMode::DeterminantOnly => BigRationalSquareInverse::NotRequested,
        BigRationalSquareMode::DeterminantAndInverse => {
            // Apply exactly the verified elementary operations to I, under
            // the same pair of cumulative budgets, to obtain E = A^-1.
            let mut transformation = identity(order, execution, arithmetic)?;
            replay_operations(&mut transformation, operations, execution, arithmetic)?;
            let shape = Shape::checked(&[order, order], execution)?;
            BigRationalSquareInverse::Invertible(BigRationalDenseTensor {
                shape,
                entries: transformation.cells,
            })
        }
    };
    Ok(BigRationalSquareOutcome {
        rank,
        determinant,
        inverse,
    })
}

/// Compute exact square rank and determinant, with an optional full inverse.
///
/// The verified rectangular solver's first-nonzero-pivot row reduction
/// supplies the elementary certificate. Its coefficient RREF is checked
/// before deriving the result. Determinant-only and singular cases do not
/// allocate an identity buffer. All reduction, determinant-factor arithmetic
/// and optional identity replay share the given cumulative limits. The
/// conservative generator tape capacity is `order * (order + 1)`.
/// This is not a fraction-free or modular-accelerated backend.
pub fn analyze_big_rational_square(
    matrix: &BigRationalDenseTensor,
    mode: BigRationalSquareMode,
    limits: Limits,
    arithmetic: &mut BigIntBudget,
) -> Result<BigRationalSquareReduction> {
    let before = (arithmetic.work_used(), arithmetic.bytes_used());
    let mut execution = Budget::new(limits);
    let mut reduced = coefficient_copy(matrix, &mut execution, arithmetic)?;
    let operations = reduced.reduce(&mut execution, arithmetic)?;
    let outcome = derive(reduced, &operations, mode, &mut execution, arithmetic)?;
    Ok(BigRationalSquareReduction {
        outcome,
        operations,
        usage: usage(execution, arithmetic, before),
    })
}

/// Check an external invertible row-operation tape against a trusted square
/// matrix and derive its exact rank, determinant and optional inverse.
///
/// Every supplied row operation must be valid; the terminal coefficient
/// matrix must be reduced. An alternate valid tape is permitted. If verifying
/// an external claimed output, compare it with the freshly replayed outcome.
pub fn replay_big_rational_square(
    matrix: &BigRationalDenseTensor,
    operations: &[BigRationalRowOperation],
    mode: BigRationalSquareMode,
    limits: Limits,
    arithmetic: &mut BigIntBudget,
) -> Result<BigRationalSquareReplay> {
    let before = (arithmetic.work_used(), arithmetic.bytes_used());
    let mut execution = Budget::new(limits);
    execution.entries(operations.len())?;
    let mut reduced = coefficient_copy(matrix, &mut execution, arithmetic)?;
    replay_operations(&mut reduced, operations, &mut execution, arithmetic)?;
    let outcome = derive(reduced, operations, mode, &mut execution, arithmetic)?;
    Ok(BigRationalSquareReplay {
        outcome,
        usage: usage(execution, arithmetic, before),
    })
}

/// Verify a supplied inverse directly by exact multiplication with the
/// trusted matrix. For equal-order nonempty square matrices over a field,
/// `matrix * inverse = I` implies both inverse identities. This check is
/// independent of elimination and accepts no claimed rank or determinant.
///
/// All borrowed limbs are admitted, including coefficients not appearing
/// in a nonzero product. Logical matrix work is charged for all coordinate
/// pairs; scalar products and sums use the shared integer budget. No dense
/// product buffer is allocated. A mismatch identifies its first offending
/// output coordinate, but resource exhaustion returns no claim.
pub fn verify_big_rational_inverse(
    matrix: &BigRationalDenseTensor,
    inverse: &BigRationalDenseTensor,
    limits: Limits,
    arithmetic: &mut BigIntBudget,
) -> Result<BigRationalLinearUsage> {
    let before = (arithmetic.work_used(), arithmetic.bytes_used());
    let mut execution = Budget::new(limits);
    let n = square_order(matrix, &mut execution)?;
    let other = square_order(inverse, &mut execution)?;
    if n != other {
        return Err(BigRationalLinearError::InverseOrderMismatch {
            expected: n,
            actual: other,
        });
    }
    let count = matrix.entries().len();
    execution.loop_work(count, 2)?;
    for value in matrix.entries().iter().chain(inverse.entries()) {
        Augmented::admit_factor(value, arithmetic)?;
    }
    execution.loop_work(count, n)?;
    execution.work(count)?;
    for row in 0..n {
        for column in 0..n {
            let mut sum = BigRational::zero(arithmetic)?;
            for k in 0..n {
                let left = &matrix.entries()[row * n + k];
                let right = &inverse.entries()[k * n + column];
                if !left.is_zero() && !right.is_zero() {
                    let product = left.checked_mul(right, arithmetic)?;
                    sum = sum.checked_add(&product, arithmetic)?;
                }
            }
            let matches = if row == column {
                is_one(&sum)
            } else {
                sum.is_zero()
            };
            if !matches {
                return Err(BigRationalLinearError::InverseMismatch { row, column });
            }
        }
    }
    Ok(usage(execution, arithmetic, before))
}
