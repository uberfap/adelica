//! Bounded Smith normal form of checked integral matrices.
//!
//! Reduction uses only elementary unimodular operations. Replay checks an
//! untrusted operation tape against the actual input, not a purported
//! transformation matrix or the reduction's chosen pivots.

use std::{cmp::Ordering, error, fmt, mem};

use crate::bigint::{BigInt, BigIntBudget, BigIntError};

use super::{DenseMatrix, SparseMatrix};

/// Dimensions, dense scratch entries and operation count allowed per call.
///
/// The separate shared [`BigIntBudget`] also limits coefficient limbs,
/// aggregate logical work, and cumulative requested allocation bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SmithNormalFormLimits {
    /// Maximum number of input rows.
    pub max_rows: usize,
    /// Maximum number of input columns.
    pub max_columns: usize,
    /// Maximum ambient entries, including implicit sparse zeros.
    pub max_entries: usize,
    /// Maximum recorded or submitted elementary operations.
    pub max_operations: usize,
}

impl Default for SmithNormalFormLimits {
    fn default() -> Self {
        Self {
            max_rows: 64,
            max_columns: 64,
            max_entries: 4_096,
            max_operations: 8_192,
        }
    }
}

/// A dimension, dense-scratch or witness count limit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SmithNormalFormResource {
    /// Ambient rows.
    Rows,
    /// Ambient columns.
    Columns,
    /// Ambient dense entries or their size calculation.
    Entries,
    /// Elementary tape entries.
    Operations,
}

/// Why reduction or replay did not return a result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SmithNormalFormError {
    /// A shape, dense scratch or operation-count cap was exceeded.
    LimitExceeded(SmithNormalFormResource),
    /// The shared scalar work, allocation or coefficient budget failed.
    Arithmetic(BigIntError),
    /// The factor at this zero-based position is missing positivity,
    /// divisibility by its predecessor, or a valid position on the diagonal.
    InvalidInvariantFactor { index: usize },
    /// A submitted elementary operation has malformed indices or a zero multiple.
    InvalidOperation { operation_index: usize },
    /// The replayed matrix disagrees with the declared diagonal or zero tail.
    ReplayMismatch { row: usize, column: usize },
}

impl From<BigIntError> for SmithNormalFormError {
    fn from(error: BigIntError) -> Self {
        Self::Arithmetic(error)
    }
}

impl fmt::Display for SmithNormalFormError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded(resource) => write!(
                formatter,
                "Smith normal form exceeded its {resource:?} limit"
            ),
            Self::Arithmetic(error) => error.fmt(formatter),
            Self::InvalidInvariantFactor { index } => {
                write!(formatter, "invalid Smith invariant factor at {index}")
            }
            Self::InvalidOperation { operation_index } => write!(
                formatter,
                "invalid Smith operation at tape index {operation_index}"
            ),
            Self::ReplayMismatch { row, column } => {
                write!(formatter, "Smith replay mismatch at ({row}, {column})")
            }
        }
    }
}

impl error::Error for SmithNormalFormError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Arithmetic(error) => Some(error),
            _ => None,
        }
    }
}

/// Whether an elementary integer operation acts on rows or columns.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SmithOperationAxis {
    /// A row operation.
    Row,
    /// A column operation.
    Column,
}

/// An elementary integer operation. Every valid operation is unimodular.
///
/// Indices are zero-based. Swaps and additions require distinct indices;
/// additions use a nonzero signed multiplier and leave the source unchanged.
#[derive(Debug, Eq, PartialEq)]
pub enum SmithOperation {
    /// Swap two rows or two columns.
    Swap {
        axis: SmithOperationAxis,
        first: usize,
        second: usize,
    },
    /// Negate one row or column.
    Negate {
        axis: SmithOperationAxis,
        index: usize,
    },
    /// Add `multiplier * source` to the target row or column.
    AddMultiple {
        axis: SmithOperationAxis,
        target: usize,
        source: usize,
        multiplier: BigInt,
    },
}

/// A complete Smith normal form with a replayable witness.
///
/// The returned factors are the positive entries of the diagonal in order;
/// each divides the next. All other entries of the original shape are zero.
#[derive(Debug, Eq, PartialEq)]
pub struct SmithNormalForm {
    shape: (usize, usize),
    factors: Vec<BigInt>,
    operations: Vec<SmithOperation>,
}

impl SmithNormalForm {
    /// Ambient row and column counts.
    pub fn shape(&self) -> (usize, usize) {
        self.shape
    }

    /// The rational rank, equal to the number of positive invariant factors.
    pub fn rank(&self) -> usize {
        self.factors.len()
    }

    /// Positive invariant factors in divisibility order, omitting trailing zeros.
    pub fn invariant_factors(&self) -> &[BigInt] {
        &self.factors
    }

    /// Operations in application order on the original integer matrix.
    pub fn operations(&self) -> &[SmithOperation] {
        &self.operations
    }
}

type SmithResult<T> = Result<T, SmithNormalFormError>;

fn work(budget: &mut BigIntBudget, count: usize) -> SmithResult<()> {
    budget.charge_work(u64::try_from(count).map_err(|_| BigIntError::WorkLimit)?)?;
    Ok(())
}

fn reserve<T>(items: &mut Vec<T>, count: usize, budget: &mut BigIntBudget) -> SmithResult<()> {
    if count > items.capacity() {
        budget.charge_bytes(
            count
                .checked_mul(mem::size_of::<T>())
                .ok_or(BigIntError::ByteLimit)?,
        )?;
        work(budget, items.len())?;
        items
            .try_reserve_exact(count - items.len())
            .map_err(|_| BigIntError::AllocationFailed)?;
    }
    Ok(())
}

pub(super) fn admitted_entries(
    shape: (usize, usize),
    limits: SmithNormalFormLimits,
) -> SmithResult<usize> {
    use SmithNormalFormResource as Resource;
    let (rows, columns) = shape;
    if rows > limits.max_rows {
        return Err(SmithNormalFormError::LimitExceeded(Resource::Rows));
    }
    if columns > limits.max_columns {
        return Err(SmithNormalFormError::LimitExceeded(Resource::Columns));
    }
    rows.checked_mul(columns)
        .filter(|&n| n <= limits.max_entries)
        .ok_or(SmithNormalFormError::LimitExceeded(Resource::Entries))
}

enum Input<'a> {
    Dense(&'a [i64]),
    Sparse(&'a [(usize, i64)]),
}

impl Input<'_> {
    fn copy(self, n: usize, budget: &mut BigIntBudget) -> SmithResult<Vec<BigInt>> {
        let mut scratch = Vec::new();
        reserve(&mut scratch, n, budget)?;
        work(budget, n)?;
        match self {
            Self::Dense(values) => {
                for &value in values {
                    scratch.push(BigInt::from_i128(i128::from(value), budget)?);
                }
            }
            Self::Sparse(values) => {
                scratch.resize_with(n, BigInt::zero);
                work(budget, values.len())?;
                for &(offset, value) in values {
                    scratch[offset] = BigInt::from_i128(i128::from(value), budget)?;
                }
            }
        }
        Ok(scratch)
    }
}

// Shared scalar operation kernel. The independent replay driver below never
// calls the pivot selection or elimination algorithm. Inversion negates the
// addition multiplier algebraically, with no extra BigInt clone.
pub(super) fn apply_smith_operation(
    entries: &mut [BigInt],
    shape: (usize, usize),
    operation: &SmithOperation,
    operation_index: usize,
    inverse: bool,
    budget: &mut BigIntBudget,
) -> SmithResult<()> {
    let bad = || SmithNormalFormError::InvalidOperation { operation_index };
    let (rows, columns) = shape;
    if rows.checked_mul(columns) != Some(entries.len()) {
        return Err(bad());
    }
    let axis = match operation {
        SmithOperation::Swap { axis, .. }
        | SmithOperation::Negate { axis, .. }
        | SmithOperation::AddMultiple { axis, .. } => axis,
    };
    let (extent, span) = match axis {
        SmithOperationAxis::Row => (rows, columns),
        SmithOperationAxis::Column => (columns, rows),
    };
    let offset = |selected: usize, index: usize| match axis {
        SmithOperationAxis::Row => selected * columns + index,
        SmithOperationAxis::Column => index * columns + selected,
    };
    // O(1) tape inspection is charged even if the operation is invalid.
    work(budget, 1)?;
    match operation {
        SmithOperation::Swap { first, second, .. } => {
            if *first >= extent || *second >= extent || first == second {
                return Err(bad());
            }
            work(budget, span)?;
            for i in 0..span {
                entries.swap(offset(*first, i), offset(*second, i));
            }
        }
        SmithOperation::Negate { index, .. } => {
            if *index >= extent {
                return Err(bad());
            }
            work(budget, span)?;
            for i in 0..span {
                let target = &mut entries[offset(*index, i)];
                *target = mem::replace(target, BigInt::zero()).into_negated();
            }
        }
        SmithOperation::AddMultiple {
            target,
            source,
            multiplier,
            ..
        } => {
            if *target >= extent || *source >= extent || target == source || multiplier.is_zero() {
                return Err(bad());
            }
            if multiplier.limb_len() > budget.limits().max_limbs {
                return Err(BigIntError::LimbLimit.into());
            }
            work(budget, span)?;
            for i in 0..span {
                let from = offset(*source, i);
                if entries[from].is_zero() {
                    continue;
                }
                let amount = entries[from].checked_mul(multiplier, budget)?;
                let to = offset(*target, i);
                entries[to] = if inverse {
                    entries[to].checked_sub(&amount, budget)?
                } else {
                    entries[to].checked_add(&amount, budget)?
                };
            }
        }
    }
    Ok(())
}

struct Reduction<'a> {
    shape: (usize, usize),
    entries: Vec<BigInt>,
    operations: Vec<SmithOperation>,
    operation_limit: usize,
    budget: &'a mut BigIntBudget,
}

impl Reduction<'_> {
    fn apply(&mut self, operation: SmithOperation) -> SmithResult<()> {
        let index = self.operations.len();
        if index >= self.operation_limit {
            return Err(SmithNormalFormError::LimitExceeded(
                SmithNormalFormResource::Operations,
            ));
        }
        if index == self.operations.capacity() {
            reserve(
                &mut self.operations,
                index.saturating_mul(2).max(1).min(self.operation_limit),
                self.budget,
            )?;
        }
        apply_smith_operation(
            &mut self.entries,
            self.shape,
            &operation,
            index,
            false,
            self.budget,
        )?;
        self.operations.push(operation);
        Ok(())
    }

    fn first_nonzero(&mut self, pivot: usize) -> SmithResult<Option<(usize, usize)>> {
        let (rows, columns) = self.shape;
        for row in pivot..rows {
            for column in pivot..columns {
                work(self.budget, 1)?;
                if !self.entries[row * columns + column].is_zero() {
                    return Ok(Some((row, column)));
                }
            }
        }
        Ok(None)
    }

    // One Euclidean step on the pivot column or row. A nonzero remainder
    // becomes a strictly smaller absolute pivot, so the caller restarts.
    fn clear(
        &mut self,
        pivot: usize,
        target: usize,
        axis: SmithOperationAxis,
    ) -> SmithResult<bool> {
        let columns = self.shape.1;
        let offset = match axis {
            SmithOperationAxis::Row => target * columns + pivot,
            SmithOperationAxis::Column => pivot * columns + target,
        };
        work(self.budget, 1)?;
        if self.entries[offset].is_zero() {
            return Ok(false);
        }
        let (quotient, remainder) = self.entries[offset]
            .checked_div_rem(&self.entries[pivot * columns + pivot], self.budget)?;
        if !quotient.is_zero() {
            self.apply(SmithOperation::AddMultiple {
                axis,
                target,
                source: pivot,
                multiplier: quotient.into_negated(),
            })?;
        }
        if remainder.is_zero() {
            return Ok(false);
        }
        self.apply(SmithOperation::Swap {
            axis,
            first: pivot,
            second: target,
        })?;
        Ok(true)
    }

    fn first_nondivisible_row(&mut self, pivot: usize) -> SmithResult<Option<usize>> {
        let (rows, columns) = self.shape;
        let divisor = &self.entries[pivot * columns + pivot];
        if matches!(divisor.try_to_i128(), Some(-1 | 1)) {
            return Ok(None);
        }
        for row in pivot + 1..rows {
            for column in pivot + 1..columns {
                work(self.budget, 1)?;
                let entry = &self.entries[row * columns + column];
                if !entry.is_zero() && !entry.checked_div_rem(divisor, self.budget)?.1.is_zero() {
                    return Ok(Some(row));
                }
            }
        }
        Ok(None)
    }

    fn reduce(&mut self, pivot: usize) -> SmithResult<bool> {
        use SmithOperationAxis::{Column, Row};
        let (rows, columns) = self.shape;
        let Some((row, column)) = self.first_nonzero(pivot)? else {
            return Ok(false);
        };
        if row != pivot {
            self.apply(SmithOperation::Swap {
                axis: Row,
                first: pivot,
                second: row,
            })?;
        }
        if column != pivot {
            self.apply(SmithOperation::Swap {
                axis: Column,
                first: pivot,
                second: column,
            })?;
        }
        'reduce: loop {
            for row in pivot + 1..rows {
                if self.clear(pivot, row, Row)? {
                    continue 'reduce;
                }
            }
            for column in pivot + 1..columns {
                if self.clear(pivot, column, Column)? {
                    continue 'reduce;
                }
            }
            let Some(source) = self.first_nondivisible_row(pivot)? else {
                break;
            };
            // Both pivot axes are clear. A trailing row with an entry not
            // divisible by the pivot can be added without changing the pivot.
            // At least one subsequent column step leaves a nonzero remainder.
            let multiplier = BigInt::from_u64(1, self.budget)?;
            self.apply(SmithOperation::AddMultiple {
                axis: Row,
                target: pivot,
                source,
                multiplier,
            })?;
        }
        if self.entries[pivot * columns + pivot].is_negative() {
            self.apply(SmithOperation::Negate {
                axis: Row,
                index: pivot,
            })?;
        }
        Ok(true)
    }
}

fn compute(
    input: Input<'_>,
    shape: (usize, usize),
    limits: SmithNormalFormLimits,
    budget: &mut BigIntBudget,
) -> SmithResult<SmithNormalForm> {
    let cells = admitted_entries(shape, limits)?;
    let order = shape.0.min(shape.1);
    let mut reduction = Reduction {
        shape,
        entries: input.copy(cells, budget)?,
        operations: Vec::new(),
        operation_limit: limits.max_operations,
        budget,
    };
    let mut rank = 0;
    for pivot in 0..order {
        if !reduction.reduce(pivot)? {
            break;
        }
        rank += 1;
    }
    let mut factors = Vec::new();
    reserve(&mut factors, rank, reduction.budget)?;
    work(reduction.budget, rank)?;
    for pivot in 0..rank {
        factors.push(mem::replace(
            &mut reduction.entries[pivot * shape.1 + pivot],
            BigInt::zero(),
        ));
    }
    Ok(SmithNormalForm {
        shape,
        factors,
        operations: reduction.operations,
    })
}

fn replay(
    input: Input<'_>,
    shape: (usize, usize),
    factors: &[BigInt],
    operations: &[SmithOperation],
    limits: SmithNormalFormLimits,
    budget: &mut BigIntBudget,
) -> SmithResult<()> {
    let cells = admitted_entries(shape, limits)?;
    if operations.len() > limits.max_operations {
        return Err(SmithNormalFormError::LimitExceeded(
            SmithNormalFormResource::Operations,
        ));
    }
    let order = shape.0.min(shape.1);
    if factors.len() > order {
        return Err(SmithNormalFormError::InvalidInvariantFactor { index: order });
    }
    let zero = BigInt::zero();
    work(budget, factors.len())?;
    for (index, factor) in factors.iter().enumerate() {
        if factor.checked_cmp(&zero, budget)? != Ordering::Greater
            || (index > 0
                && !factor
                    .checked_div_rem(&factors[index - 1], budget)?
                    .1
                    .is_zero())
        {
            return Err(SmithNormalFormError::InvalidInvariantFactor { index });
        }
    }
    let mut entries = input.copy(cells, budget)?;
    for (index, operation) in operations.iter().enumerate() {
        apply_smith_operation(&mut entries, shape, operation, index, false, budget)?;
    }
    work(budget, cells)?;
    for (offset, entry) in entries.iter().enumerate() {
        let (row, column) = (offset / shape.1, offset % shape.1);
        let expected = if row == column {
            factors.get(row).unwrap_or(&zero)
        } else {
            &zero
        };
        if entry.checked_cmp(expected, budget)? != Ordering::Equal {
            return Err(SmithNormalFormError::ReplayMismatch { row, column });
        }
    }
    Ok(())
}

macro_rules! impl_smith {
    ($matrix:ty, $input:ident) => {
        impl $matrix {
            /// Compute positive invariant factors and their unimodular operation tape.
            ///
            /// This opt-in path uses bounded dense scratch even for sparse input.
            /// Coefficient growth or any exhausted limit returns an error, never a
            /// partial diagonal or tape. No prime factorization is performed.
            pub fn smith_normal_form(
                &self,
                limits: SmithNormalFormLimits,
                budget: &mut BigIntBudget,
            ) -> Result<SmithNormalForm, SmithNormalFormError> {
                compute(
                    Input::$input(self.entries()),
                    self.dimensions(),
                    limits,
                    budget,
                )
            }

            /// Independently replay the claimed Smith factors and elementary operations.
            ///
            /// A valid tape proves exactly this input is unimodularly equivalent to
            /// the declared positive divisibility-chain diagonal, including every
            /// implicit zero. This does not rerun or depend on pivot selection.
            pub fn verify_smith_normal_form(
                &self,
                invariant_factors: &[BigInt],
                operations: &[SmithOperation],
                limits: SmithNormalFormLimits,
                budget: &mut BigIntBudget,
            ) -> Result<(), SmithNormalFormError> {
                replay(
                    Input::$input(self.entries()),
                    self.dimensions(),
                    invariant_factors,
                    operations,
                    limits,
                    budget,
                )
            }
        }
    };
}

impl_smith!(DenseMatrix, Dense);
impl_smith!(SparseMatrix, Sparse);

#[cfg(test)]
mod tests {
    use crate::bigint::BigIntLimits;

    use super::*;

    #[test]
    fn inverse_operation_reverses_a_mixed_tape_without_recomputing_pivots() {
        let limits = BigIntLimits::default();
        let budget = &mut BigIntBudget::new(limits);
        let shape = (2, 3);
        let values = [6, 12, 0, -6, 0, 30];
        let result = compute(
            Input::Dense(&values),
            shape,
            SmithNormalFormLimits::default(),
            budget,
        )
        .unwrap();
        assert!(!result.operations().is_empty());
        let mut diagonal = Input::Dense(&[0; 6]).copy(6, budget).unwrap();
        for (index, factor) in result.invariant_factors().iter().enumerate() {
            diagonal[index * shape.1 + index] = factor.checked_clone(budget).unwrap();
        }
        for (index, operation) in result.operations().iter().enumerate().rev() {
            apply_smith_operation(&mut diagonal, shape, operation, index, true, budget).unwrap();
        }
        for (entry, expected) in diagonal.iter().zip(values) {
            assert_eq!(entry.try_to_i128(), Some(i128::from(expected)));
        }
    }
}
