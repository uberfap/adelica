//! Bounded checked arithmetic on stored integer tensor coefficients.

use super::{Budget, DenseTensor, Error, Limits, Shape, SparseTensor};
use std::fmt;

/// A shape, coefficient or resource error from explicit tensor arithmetic.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AlgebraError {
    /// Equal-rank operands have different extents at this axis.
    ExtentMismatch {
        axis: usize,
        left_extent: usize,
        right_extent: usize,
    },
    /// The exact result at this row-major offset does not fit in `i64`.
    CoefficientOverflow { offset: usize },
    /// An order mismatch, allocation failure or explicit resource limit.
    Storage(Error),
}

impl From<Error> for AlgebraError {
    fn from(error: Error) -> Self {
        Self::Storage(error)
    }
}

impl fmt::Display for AlgebraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "explicit tensor arithmetic error: {self:?}")
    }
}

impl std::error::Error for AlgebraError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            _ => None,
        }
    }
}

impl DenseTensor {
    /// Add equal-shape tensors entry by entry with checked `i64` coefficients.
    ///
    /// Broadcasting is not performed. All methods return either a complete
    /// tensor or an error; neither operand is ever modified.
    pub fn checked_add(&self, right: &Self, limits: Limits) -> Result<Self, AlgebraError> {
        self.zip_algebra(right, Binary::Add, limits)
    }

    /// Subtract `right` entry by entry, requiring equal shapes.
    pub fn checked_sub(&self, right: &Self, limits: Limits) -> Result<Self, AlgebraError> {
        self.zip_algebra(right, Binary::Subtract, limits)
    }

    /// Multiply corresponding entries of equal-shape tensors (not contraction).
    pub fn checked_hadamard(&self, right: &Self, limits: Limits) -> Result<Self, AlgebraError> {
        self.zip_algebra(right, Binary::Hadamard, limits)
    }

    /// Multiply every entry by the same signed integer, preserving the shape.
    pub fn checked_scale(&self, factor: i64, limits: Limits) -> Result<Self, AlgebraError> {
        let mut budget = Budget::new(limits);
        let values = self
            .entries()
            .iter()
            .enumerate()
            .map(|(offset, &value)| Binary::Hadamard.apply(offset, value, factor));
        self.algebra_result(values, &mut budget)
    }

    fn zip_algebra(&self, right: &Self, op: Binary, limits: Limits) -> Result<Self, AlgebraError> {
        let mut budget = Budget::new(limits);
        same_shape(self.shape(), right.shape(), &mut budget)?;
        let values = self
            .entries()
            .iter()
            .zip(right.entries())
            .enumerate()
            .map(|(offset, (&a, &b))| op.apply(offset, a, b));
        self.algebra_result(values, &mut budget)
    }

    fn algebra_result(
        &self,
        values: impl Iterator<Item = Result<i64, AlgebraError>>,
        budget: &mut Budget,
    ) -> Result<Self, AlgebraError> {
        let shape = Shape::checked(self.shape().extents(), budget)?;
        let n = shape.volume();
        budget.entries(n)?;
        budget.work(n)?;
        let mut entries = budget.reserve(n)?;
        for value in values {
            entries.push(value?);
        }
        Ok(Self { shape, entries })
    }
}

impl SparseTensor {
    /// Add equal-shape sparse tensors, merging canonical offsets and dropping
    /// exact zeros. The ambient dense volume is never allocated or scanned.
    pub fn checked_add(&self, right: &Self, limits: Limits) -> Result<Self, AlgebraError> {
        self.zip_algebra(right, Binary::Add, limits)
    }

    /// Subtract equal-shape sparse tensors, treating absent entries as zero.
    pub fn checked_sub(&self, right: &Self, limits: Limits) -> Result<Self, AlgebraError> {
        self.zip_algebra(right, Binary::Subtract, limits)
    }

    /// Multiply corresponding entries of equal-shape sparse tensors.
    ///
    /// Only shared nonzero offsets can contribute.
    pub fn checked_hadamard(&self, right: &Self, limits: Limits) -> Result<Self, AlgebraError> {
        self.zip_algebra(right, Binary::Hadamard, limits)
    }

    /// Multiply by a signed integer; scaling by zero returns empty COO storage
    /// with the original shape.
    pub fn checked_scale(&self, factor: i64, limits: Limits) -> Result<Self, AlgebraError> {
        let mut budget = Budget::new(limits);
        let shape = Shape::checked(self.shape().extents(), &mut budget)?;
        if factor == 0 {
            return Ok(Self::from_sorted_entries(shape, Vec::new(), &mut budget)?);
        }
        let n = self.entries().len();
        budget.entries(n)?;
        budget.work(n)?;
        let mut entries = budget.reserve(n)?;
        for (offset, value) in self.iter_nonzero() {
            entries.push((offset, Binary::Hadamard.apply(offset, value, factor)?));
        }
        Ok(Self::from_sorted_entries(shape, entries, &mut budget)?)
    }

    fn zip_algebra(&self, right: &Self, op: Binary, limits: Limits) -> Result<Self, AlgebraError> {
        let mut budget = Budget::new(limits);
        same_shape(self.shape(), right.shape(), &mut budget)?;
        let shape = Shape::checked(self.shape().extents(), &mut budget)?;
        let left = self.entries();
        let right = right.entries();
        let only_overlap = matches!(op, Binary::Hadamard);
        if only_overlap && (left.is_empty() || right.is_empty()) {
            return Ok(Self::from_sorted_entries(shape, Vec::new(), &mut budget)?);
        }
        let pairs = || Pairs {
            left,
            right,
            only_overlap,
        };

        // Count only nonzero results before reserving. Cancellation can make
        // the actual output much smaller than the union of input supports.
        charge_pass(left.len(), right.len(), &mut budget)?;
        let mut n = 0;
        for (offset, a, b) in pairs() {
            n += usize::from(op.apply(offset, a, b)? != 0);
        }
        budget.entries(n)?;
        if n == 0 {
            return Ok(Self::from_sorted_entries(shape, Vec::new(), &mut budget)?);
        }

        charge_pass(left.len(), right.len(), &mut budget)?;
        let mut entries = budget.reserve(n)?;
        for (offset, a, b) in pairs() {
            let value = op.apply(offset, a, b)?;
            if value != 0 {
                entries.push((offset, value));
            }
        }
        Ok(Self::from_sorted_entries(shape, entries, &mut budget)?)
    }
}

fn charge_pass(left: usize, right: usize, budget: &mut Budget) -> Result<(), Error> {
    // At most one comparison step and one checked operation per consumed entry.
    budget.loop_work(left, 2)?;
    budget.loop_work(right, 2)
}

fn same_shape(left: &Shape, right: &Shape, budget: &mut Budget) -> Result<(), AlgebraError> {
    let l = left.extents();
    let r = right.extents();
    budget.order(l.len())?;
    budget.order(r.len())?;
    if l.len() != r.len() {
        return Err(Error::OrderMismatch {
            expected: l.len(),
            actual: r.len(),
        }
        .into());
    }
    budget.work(l.len())?;
    for (axis, (&left_extent, &right_extent)) in l.iter().zip(r).enumerate() {
        if left_extent != right_extent {
            return Err(AlgebraError::ExtentMismatch {
                axis,
                left_extent,
                right_extent,
            });
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Binary {
    Add,
    Subtract,
    Hadamard,
}

impl Binary {
    fn apply(self, offset: usize, left: i64, right: i64) -> Result<i64, AlgebraError> {
        let value = match self {
            Self::Add => left.checked_add(right),
            // Do not negate the right operand as an intermediate: MIN - MIN is 0.
            Self::Subtract => left.checked_sub(right),
            Self::Hadamard => left.checked_mul(right),
        };
        value.ok_or(AlgebraError::CoefficientOverflow { offset })
    }
}

struct Pairs<'a> {
    left: &'a [(usize, i64)],
    right: &'a [(usize, i64)],
    only_overlap: bool,
}

impl Iterator for Pairs<'_> {
    type Item = (usize, i64, i64);

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let l = self.left.split_first();
            let r = self.right.split_first();
            match (l, r) {
                (Some((&(k, a), l)), Some((&(m, b), r))) if k == m => {
                    self.left = l;
                    self.right = r;
                    return Some((k, a, b));
                }
                (Some((&(k, a), l)), Some((&(m, _), _))) if k < m => {
                    self.left = l;
                    if !self.only_overlap {
                        return Some((k, a, 0));
                    }
                }
                (Some(_), Some((&(m, b), r))) => {
                    self.right = r;
                    if !self.only_overlap {
                        return Some((m, 0, b));
                    }
                }
                (Some((&(k, a), l)), None) if !self.only_overlap => {
                    self.left = l;
                    return Some((k, a, 0));
                }
                (None, Some((&(m, b), r))) if !self.only_overlap => {
                    self.right = r;
                    return Some((m, 0, b));
                }
                _ => return None,
            }
        }
    }
}
