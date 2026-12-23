//! Bounded fraction-free elimination over arbitrary-precision integers.
//!
//! The active Bareiss entries are signed minors. Each trailing update divides
//! exactly by the previous nonzero pivot. Skipped active-zero columns and
//! row swaps are allowed; neither input nor intermediate is narrowed.

use std::{error, fmt};

use crate::bigint::{BigInt, BigIntBudget, BigIntError};

use super::{Error, Limits, storage::Budget};

/// Pivot in the current physical matrix coordinates, after earlier swaps.
///
/// Row `row` is swapped into the next pivot row; `column` must be the first
/// column with a nonzero active entry. All indices are zero-based.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FractionFreePivot {
    pub row: usize,
    pub column: usize,
}

/// Complete exact result of fraction-free elimination over the rationals.
#[derive(Debug, Eq, PartialEq)]
pub struct FractionFreeOutcome {
    /// Rank over ℚ, not a rank over a residue field.
    pub rank: usize,
    /// Signed integer determinant for a square input; `None` if rectangular.
    /// The square determinant is zero exactly when rank is smaller than order.
    pub determinant: Option<BigInt>,
}

/// Resource usage of a completed call, excluding prior shared budget use.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FractionFreeUsage {
    /// Logical matrix, pivot and trailing update credits.
    pub execution_work: usize,
    /// Cumulative requested buffer bytes, not peak resident memory.
    pub requested_bytes: usize,
    /// Logical checked integer arithmetic work.
    pub arithmetic_work: u64,
    /// Requested integer allocation bytes, including scratch.
    pub arithmetic_requested_bytes: usize,
}

/// A complete result with a compact replayable pivot certificate.
#[derive(Debug, Eq, PartialEq)]
pub struct FractionFreeElimination {
    pub outcome: FractionFreeOutcome,
    pub pivots: Vec<FractionFreePivot>,
    pub usage: FractionFreeUsage,
}

/// Outcome of a certificate checked against the trusted matrix.
#[derive(Debug, Eq, PartialEq)]
pub struct FractionFreeReplay {
    pub outcome: FractionFreeOutcome,
    pub usage: FractionFreeUsage,
}

/// Failure to complete a checked integer elimination or certificate replay.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum FractionFreeError {
    /// Input shape, matrix buffers or logical coordinate work.
    Storage(Error),
    /// Scalar limb, allocation or arithmetic work limit.
    Arithmetic(BigIntError),
    /// The supplied tape omitted a required pivot.
    MissingPivot { column: usize },
    /// A pivot names the wrong column or an inactive, zero or absent row.
    InvalidPivot { step: usize, column: usize },
    /// The supplied tape continues beyond complete elimination.
    ExtraPivot { step: usize },
    /// A checked trailing update had nonzero division remainder.
    NonExactDivision { step: usize, row: usize, column: usize },
}

impl From<Error> for FractionFreeError {
    fn from(error: Error) -> Self {
        Self::Storage(error)
    }
}
impl From<BigIntError> for FractionFreeError {
    fn from(error: BigIntError) -> Self {
        Self::Arithmetic(error)
    }
}
impl fmt::Display for FractionFreeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(error) => write!(f, "fraction-free storage: {error}"),
            Self::Arithmetic(error) => write!(f, "fraction-free integer arithmetic: {error}"),
            Self::MissingPivot { column } => write!(f, "missing a pivot in active column {column}"),
            Self::InvalidPivot { step, column } => {
                write!(f, "invalid pivot at step {step}, expected active column {column}")
            }
            Self::ExtraPivot { step } => write!(f, "extra pivot at step {step}"),
            Self::NonExactDivision { step, row, column } => {
                write!(f, "nonexact division at pivot step {step}, cell ({row}, {column})")
            }
        }
    }
}
impl error::Error for FractionFreeError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            Self::Arithmetic(error) => Some(error),
            _ => None,
        }
    }
}

type Result<T> = std::result::Result<T, FractionFreeError>;

// All input entries and pivots already satisfy the current integer limb cap.
// Skip exact-zero products without allocating; all coordinate work is charged
// separately, and every nontrivial integer product uses checked arithmetic.
fn cross_difference(
    pivot: &BigInt,
    entry: &BigInt,
    below: &BigInt,
    pivot_row: &BigInt,
    arithmetic: &mut BigIntBudget,
) -> Result<BigInt> {
    let second_zero = below.is_zero() || pivot_row.is_zero();
    if entry.is_zero() {
        return if second_zero {
            Ok(BigInt::zero())
        } else {
            Ok(below.checked_mul(pivot_row, arithmetic)?.into_negated())
        };
    }
    let left = pivot.checked_mul(entry, arithmetic)?;
    if second_zero {
        Ok(left)
    } else {
        Ok(left.checked_sub(&below.checked_mul(pivot_row, arithmetic)?, arithmetic)?)
    }
}

fn divide_exact(
    numerator: BigInt,
    previous: &BigInt,
    step: usize,
    row: usize,
    column: usize,
    arithmetic: &mut BigIntBudget,
) -> Result<BigInt> {
    // The previous pivot is always nonzero. Zero and signed-unit divisions
    // are exact without allocating quotient and remainder buffers.
    if numerator.is_zero() {
        return Ok(numerator);
    }
    match previous.try_to_i128() {
        Some(1) => Ok(numerator),
        Some(-1) => Ok(numerator.into_negated()),
        _ => {
            let (quotient, remainder) = numerator.checked_div_rem(previous, arithmetic)?;
            if !remainder.is_zero() {
                return Err(FractionFreeError::NonExactDivision { step, row, column });
            }
            Ok(quotient)
        }
    }
}

fn run(
    rows: usize,
    columns: usize,
    entries: &[BigInt],
    supplied: Option<&[FractionFreePivot]>,
    limits: Limits,
    arithmetic: &mut BigIntBudget,
) -> Result<FractionFreeElimination> {
    let before = (arithmetic.work_used(), arithmetic.bytes_used());
    let mut execution = Budget::new(limits);
    execution.order(2)?;
    if rows == 0 {
        return Err(Error::ZeroExtent(0).into());
    }
    if columns == 0 {
        return Err(Error::ZeroExtent(1).into());
    }
    let count = rows.checked_mul(columns).ok_or(Error::ShapeOverflow)?;
    if entries.len() != count {
        return Err(Error::EntryCountMismatch {
            expected: count,
            actual: entries.len(),
        }
        .into());
    }
    execution.entries(count)?;
    execution.work(count)?;
    let mut cells = execution.reserve(count)?;
    for value in entries {
        cells.push(value.checked_clone(arithmetic)?);
    }
    let mut pivots = if let Some(tape) = supplied {
        execution.entries(tape.len())?;
        Vec::new()
    } else {
        let capacity = rows.min(columns);
        execution.entries(capacity)?;
        execution.reserve(capacity)?
    };
    let mut rank = 0;
    let mut odd_swaps = false;
    let mut previous = BigInt::from_u64(1, arithmetic)?;
    for column in 0..columns {
        if rank == rows {
            break;
        }
        execution.work(rows - rank)?;
        let first = (rank..rows).find(|&row| !cells[row * columns + column].is_zero());
        let Some(first) = first else {
            // Every active entry in this column is zero, so it increases
            // neither the current rank nor the selected minor.
            continue;
        };
        execution.work(1)?;
        let chosen = if let Some(tape) = supplied {
            let pivot = tape.get(rank).ok_or(FractionFreeError::MissingPivot { column })?;
            if pivot.column != column
                || pivot.row < rank
                || pivot.row >= rows
                || cells[pivot.row * columns + column].is_zero()
            {
                return Err(FractionFreeError::InvalidPivot {
                    step: rank,
                    column,
                });
            }
            pivot.row
        } else {
            pivots.push(FractionFreePivot { row: first, column });
            first
        };
        if chosen != rank {
            execution.work(columns)?;
            for j in 0..columns {
                cells.swap(rank * columns + j, chosen * columns + j);
            }
            odd_swaps = !odd_swaps;
        }
        let pivot_at = rank * columns + column;
        // The entire active trailing rectangle, plus clearing the pivot
        // column, is precharged even when all participating entries are zero.
        execution.loop_work(rows - rank - 1, columns - column)?;
        for row in rank + 1..rows {
            let below_at = row * columns + column;
            for j in column + 1..columns {
                let at = row * columns + j;
                let numerator = cross_difference(
                    &cells[pivot_at],
                    &cells[at],
                    &cells[below_at],
                    &cells[rank * columns + j],
                    arithmetic,
                )?;
                cells[at] = divide_exact(numerator, &previous, rank, row, j, arithmetic)?;
            }
            cells[below_at] = BigInt::zero();
        }
        // This pivot is now a selected (rank+1)-order minor. Its cell is
        // outside every future active rectangle, so move rather than clone.
        previous = std::mem::replace(&mut cells[pivot_at], BigInt::zero());
        rank += 1;
    }
    if supplied.is_some_and(|tape| tape.len() != rank) {
        return Err(FractionFreeError::ExtraPivot { step: rank });
    }
    let determinant = if rows != columns {
        None
    } else if rank < rows {
        Some(BigInt::zero())
    } else if odd_swaps {
        Some(previous.into_negated())
    } else {
        Some(previous)
    };
    let (requested_bytes, execution_work) = execution.usage();
    Ok(FractionFreeElimination {
        outcome: FractionFreeOutcome { rank, determinant },
        pivots,
        usage: FractionFreeUsage {
            execution_work,
            requested_bytes,
            arithmetic_work: arithmetic.work_used() - before.0,
            arithmetic_requested_bytes: arithmetic.bytes_used() - before.1,
        },
    })
}

/// Eliminate a positive-dimensional rectangular matrix of borrowed row-major
/// arbitrary-precision integers without fraction-valued intermediates.
///
/// The first nonzero active entry in each necessary column fixes the pivot.
/// Rank and, for square input, determinant are exact or the call fails.
/// The entry buffer and worst-case pivot tape are admitted through explicit
/// tensor limits, while the caller's integer budget covers all scalar copies,
/// arithmetic and allocation. Multiplication and subtraction intermediates
/// can exceed the limb cap even when the final minor would fit.
pub fn fraction_free_integer_elimination(
    rows: usize,
    columns: usize,
    entries: &[BigInt],
    limits: Limits,
    arithmetic: &mut BigIntBudget,
) -> Result<FractionFreeElimination> {
    run(rows, columns, entries, None, limits, arithmetic)
}

/// Replay an external pivot tape against the caller's trusted integer matrix.
///
/// The verifier recomputes all active entries, requires a valid nonzero pivot
/// whenever a column has any active nonzero entry, checks exact division,
/// and rejects missing or excess pivots. It derives rank and determinant
/// instead of trusting a supplied output. Alternate valid row choices are
/// allowed. This in-memory tape is not a serialized problem identifier.
pub fn replay_fraction_free_integer_elimination(
    rows: usize,
    columns: usize,
    entries: &[BigInt],
    pivots: &[FractionFreePivot],
    limits: Limits,
    arithmetic: &mut BigIntBudget,
) -> Result<FractionFreeReplay> {
    let result = run(rows, columns, entries, Some(pivots), limits, arithmetic)?;
    Ok(FractionFreeReplay {
        outcome: result.outcome,
        usage: result.usage,
    })
}
