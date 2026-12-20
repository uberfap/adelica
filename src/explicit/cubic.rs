//! One caller-selected cubic elimination step. No pivot scheduling or dispatch.

use super::{Budget, Error, Limits, SparseMatrix};
use crate::explicit::Field;
use std::fmt;

/// Why an opt-in cubic pivot did not return a residual.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CubicPivotError {
    /// The requested row or column is outside the matrix.
    OutOfBounds,
    /// The pivot coefficient is zero in the selected field.
    MissingPivot,
    /// Admission requires degree three on both pivot axes after field reduction.
    NotCubic {
        row_degree: usize,
        column_degree: usize,
    },
    /// None of the four target entries is live, so the support rule is unmet.
    NoOverlap,
    /// An admission budget, buffer allocation, or output coefficient failed.
    Explicit(Error),
}

impl From<Error> for CubicPivotError {
    fn from(error: Error) -> Self {
        Self::Explicit(error)
    }
}

impl fmt::Display for CubicPivotError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "cubic pivot error: {self:?}")
    }
}

impl std::error::Error for CubicPivotError {}

/// The exact residual of one admitted cubic pivot.
#[derive(Debug)]
pub struct CubicPivot {
    /// Same dimensions as the input; the pivot row and column are now zero.
    /// Over the selected field, its rank plus one is the input rank.
    pub residual: SparseMatrix,
    /// Number of live entries among the four targets before the pivot.
    pub overlaps: usize,
    /// Number of those live target entries that became zero.
    pub cancellations: usize,
}

fn coefficient(value: i128, field: Field) -> Result<i64, Error> {
    let v = match field {
        Field::Rational => value,
        Field::F2 => value.rem_euclid(2),
        Field::F3 => value.rem_euclid(3),
    };
    i64::try_from(v).map_err(|_| Error::ArithmeticOverflow)
}

/// Perform one explicitly requested cubic pivot at `[row, column]`.
///
/// The row and column must each have exactly three live entries, and at
/// least one of the four Schur targets must already be live. This guarantees
/// that the support graph's cycle rank does not increase. The four targets
/// are not the total work: the implementation scans and sorts sparse entries
/// and rescales the two affected rows, with no dense matrix allocation.
///
/// In the selected field, the rank of the residual plus one equals the
/// input rank. Over the rationals, rows are updated without division; an
/// output coefficient that cannot be represented in `i64` returns
/// `CubicPivotError::Explicit(Error::ArithmeticOverflow)`. No failed call
/// mutates the input. This helper is opt-in and does not change any ranking
/// strategy or automatically choose another pivot.
pub fn cubic_pivot(
    matrix: &SparseMatrix,
    [row, column]: [usize; 2],
    field: Field,
    limits: Limits,
) -> Result<CubicPivot, CubicPivotError> {
    let (rows, columns) = matrix.dimensions();
    if row >= rows || column >= columns {
        return Err(CubicPivotError::OutOfBounds);
    }
    let entries = matrix.entries();
    let mut budget = Budget::new(limits);
    budget.entries(entries.len())?;
    budget.loop_work(entries.len(), 2)?;

    let offset = |r: usize, c: usize| r * columns + c;
    let live_at = |r, c| -> Result<i64, Error> {
        let v = entries
            .binary_search_by_key(&offset(r, c), |&(index, _)| index)
            .map_or(0, |i| entries[i].1);
        coefficient(i128::from(v), field)
    };
    // These are a bounded number of lookups, charged on the input length;
    // a conservative log-width proxy also covers an absent key.
    let lookup_work = (usize::BITS - entries.len().leading_zeros()) as usize + 1;
    budget.loop_work(5, lookup_work)?;
    let pivot = live_at(row, column)?;
    if pivot == 0 {
        return Err(CubicPivotError::MissingPivot);
    }

    let mut other_rows = [(0, 0); 2];
    let mut other_columns = [(0, 0); 2];
    let mut row_degree = 1;
    let mut column_degree = 1;
    for &(index, value) in entries {
        let (r, c) = (index / columns, index % columns);
        if r == row && c != column {
            let value = coefficient(i128::from(value), field)?;
            if value != 0 {
                if let Some(slot) = other_columns.get_mut(row_degree - 1) {
                    *slot = (c, value);
                }
                row_degree += 1;
            }
        }
        if c == column && r != row {
            let value = coefficient(i128::from(value), field)?;
            if value != 0 {
                if let Some(slot) = other_rows.get_mut(column_degree - 1) {
                    *slot = (r, value);
                }
                column_degree += 1;
            }
        }
    }
    if row_degree != 3 || column_degree != 3 {
        return Err(CubicPivotError::NotCubic {
            row_degree,
            column_degree,
        });
    }

    let mut targets = [(0, 0); 4];
    let mut overlaps = 0;
    for (i, &(r, _)) in other_rows.iter().enumerate() {
        for (j, &(c, _)) in other_columns.iter().enumerate() {
            let old = live_at(r, c)?;
            overlaps += usize::from(old != 0);
            targets[2 * i + j] = (offset(r, c), old);
        }
    }
    if overlaps == 0 {
        return Err(CubicPivotError::NoOverlap);
    }

    let scale = i128::from(pivot);
    let mut cancellations = 0;
    for (i, &(_, left)) in other_rows.iter().enumerate() {
        for (j, &(_, right)) in other_columns.iter().enumerate() {
            let target = &mut targets[2 * i + j].1;
            let old = *target;
            // Each factor is i64; the exact difference fits i128.
            *target = coefficient(
                scale * i128::from(old) - i128::from(left) * i128::from(right),
                field,
            )?;
            cancellations += usize::from(old != 0 && *target == 0);
        }
    }

    // Removing five live entries and inserting at most three cannot increase
    // output capacity beyond the original number of stored coefficients.
    let mut residual = budget.reserve(entries.len())?;
    for &(index, value) in entries {
        let (r, c) = (index / columns, index % columns);
        if r == row || c == column || targets.iter().any(|&(target, _)| index == target) {
            continue;
        }
        let value = coefficient(i128::from(value), field)?;
        if value == 0 {
            continue;
        }
        let value = if other_rows.iter().any(|&(affected, _)| r == affected) {
            coefficient(scale * i128::from(value), field)?
        } else {
            value
        };
        residual.push((index, value));
    }
    residual.extend(targets.into_iter().filter(|&(_, value)| value != 0));
    budget.sort_work(residual.len())?;
    residual.sort_unstable_by_key(|&(index, _)| index);

    Ok(CubicPivot {
        residual: SparseMatrix {
            rows,
            columns,
            entries: residual,
        },
        overlaps,
        cancellations,
    })
}
