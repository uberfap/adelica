//! Dense and sparse arbitrary-precision rational coefficients and pair contraction.
//!
//! The explicit tensor limits admit metadata, element buffers and logical
//! coordinate work per call. A separate caller-owned integer budget accounts
//! for all scalar limb buffers and arithmetic across calls. Borrowed shape
//! and coefficient buffers are not charged as allocations. Neither budget
//! refunds charges on a failed operation or claims a peak RSS bound.

use std::{error, fmt};

use crate::{
    big_rational::BigRational,
    bigint::{BigIntBudget, BigIntError},
};

use super::{
    ContractionError, Error, Limits, Shape,
    rational_tensor::{RationalDenseTensor, RationalSparseTensor},
    storage::Budget,
};

/// A checked arbitrary-precision tensor operation did not complete.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BigRationalTensorError {
    /// Explicit shape, coordinate, output buffer or metadata admission error.
    Storage(Error),
    /// Malformed contracted axis pairs or contraction planning failure.
    Contraction(ContractionError),
    /// Scalar arithmetic, limb, work, byte or allocation failure.
    Arithmetic(BigIntError),
}

impl From<Error> for BigRationalTensorError {
    fn from(error: Error) -> Self {
        Self::Storage(error)
    }
}
impl From<ContractionError> for BigRationalTensorError {
    fn from(error: ContractionError) -> Self {
        Self::Contraction(error)
    }
}
impl From<BigIntError> for BigRationalTensorError {
    fn from(error: BigIntError) -> Self {
        Self::Arithmetic(error)
    }
}
impl fmt::Display for BigRationalTensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(error) => write!(f, "arbitrary-precision tensor storage: {error}"),
            Self::Contraction(error) => {
                write!(f, "arbitrary-precision tensor contraction: {error}")
            }
            Self::Arithmetic(error) => write!(f, "arbitrary-precision tensor arithmetic: {error}"),
        }
    }
}
impl error::Error for BigRationalTensorError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            Self::Contraction(error) => Some(error),
            Self::Arithmetic(error) => Some(error),
        }
    }
}

/// Checked dense tensor of reduced arbitrary-precision rational coefficients.
/// Positive extents are required; the empty shape is a one-entry scalar.
#[derive(Debug, Eq, PartialEq)]
pub struct BigRationalDenseTensor {
    pub(super) shape: Shape,
    pub(super) entries: Vec<BigRational>,
}

impl BigRationalDenseTensor {
    /// Copy checked coefficients in row-major order. The tensor budget covers
    /// metadata and element headers; the integer budget covers all limb copies.
    pub fn new(
        extents: &[usize],
        entries: &[BigRational],
        limits: Limits,
        arithmetic: &mut BigIntBudget,
    ) -> Result<Self, BigRationalTensorError> {
        let mut budget = Budget::new(limits);
        let shape = Shape::checked(extents, &mut budget)?;
        if entries.len() != shape.volume() {
            return Err(Error::EntryCountMismatch {
                expected: shape.volume(),
                actual: entries.len(),
            }
            .into());
        }
        budget.entries(entries.len())?;
        budget.work(entries.len())?;
        let mut result = budget.reserve(entries.len())?;
        for entry in entries {
            result.push(entry.checked_clone(arithmetic)?);
        }
        Ok(Self {
            shape,
            entries: result,
        })
    }

    /// Lift an existing fixed-width rational tensor exactly into the
    /// arbitrary-precision representation. No conversion narrows a coefficient.
    pub fn from_fixed(
        tensor: &RationalDenseTensor,
        limits: Limits,
        arithmetic: &mut BigIntBudget,
    ) -> Result<Self, BigRationalTensorError> {
        let mut budget = Budget::new(limits);
        let shape = Shape::checked(tensor.shape().extents(), &mut budget)?;
        budget.entries(shape.volume())?;
        budget.work(shape.volume())?;
        let mut entries = budget.reserve(shape.volume())?;
        for &value in tensor.entries() {
            entries.push(BigRational::from_i128(
                value.numerator(),
                value.denominator(),
                arithmetic,
            )?);
        }
        Ok(Self { shape, entries })
    }

    /// Checked extents and ambient volume.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Borrow the canonical coefficients without copying integer limbs.
    pub fn entries(&self) -> &[BigRational] {
        &self.entries
    }

    /// Borrow one coefficient at checked zero-based coordinates.
    pub fn get(&self, coordinates: &[usize]) -> Result<&BigRational, Error> {
        Ok(&self.entries[self.shape.offset(coordinates)?])
    }
}

// Limb metadata is cheap to inspect, but even a sparse operand with no
// matched products must not silently bypass its input limb cap. Account
// for this scan in the tensor budget, without allocating or doing arithmetic.
fn admit_coefficients<'a>(
    mut values: impl ExactSizeIterator<Item = &'a BigRational>,
    tensor: &mut Budget,
    arithmetic: &BigIntBudget,
) -> Result<(), BigRationalTensorError> {
    tensor.work(values.len())?;
    if values.any(|v| {
        v.numerator().limb_len().max(v.denominator().limb_len()) > arithmetic.limits().max_limbs
    }) {
        return Err(BigIntError::LimbLimit.into());
    }
    Ok(())
}

impl BigRationalDenseTensor {
    /// Omit zero coefficients, copying every retained fraction under the
    /// integer budget without changing its row-major offset.
    pub fn to_sparse(
        &self,
        limits: Limits,
        arithmetic: &mut BigIntBudget,
    ) -> Result<BigRationalSparseTensor, BigRationalTensorError> {
        let mut budget = Budget::new(limits);
        let shape = Shape::checked(self.shape.extents(), &mut budget)?;
        self.admit_limbs_budgeted(&mut budget, arithmetic)?;
        budget.loop_work(self.entries.len(), 2)?;
        let count = self.entries.iter().filter(|v| !v.is_zero()).count();
        budget.entries(count)?;
        let mut entries = budget.reserve(count)?;
        for (at, value) in self.entries.iter().enumerate() {
            if !value.is_zero() {
                entries.push((at, value.checked_clone(arithmetic)?));
            }
        }
        Ok(BigRationalSparseTensor { shape, entries })
    }

    /// Reorder axes (output-axis position names the corresponding input axis).
    /// Both the temporary coefficient slots and the returned buffer are
    /// charged to tensor limits; each coefficient is copied exactly once.
    pub fn permute_axes(
        &self,
        order: &[usize],
        limits: Limits,
        arithmetic: &mut BigIntBudget,
    ) -> Result<Self, BigRationalTensorError> {
        self.permute_axes_budgeted(order, &mut Budget::new(limits), arithmetic)
    }

    pub(crate) fn admit_limbs_budgeted(
        &self,
        budget: &mut Budget,
        arithmetic: &BigIntBudget,
    ) -> Result<(), BigRationalTensorError> {
        admit_coefficients(self.entries.iter(), budget, arithmetic)
    }

    pub(crate) fn permute_axes_budgeted(
        &self,
        order: &[usize],
        budget: &mut Budget,
        arithmetic: &mut BigIntBudget,
    ) -> Result<Self, BigRationalTensorError> {
        let mapping = self.shape.permutation(order, budget)?;
        let count = self.entries.len();
        budget.entries(count)?;
        budget.loop_work(count, order.len().saturating_add(4))?;
        self.admit_limbs_budgeted(budget, arithmetic)?;
        let mut slots = budget.reserve(count)?;
        slots.resize_with(count, || None);
        let mut entries = budget.reserve(count)?;
        for (at, value) in self.entries.iter().enumerate() {
            slots[mapping.offset(&self.shape, at)] = Some(value.checked_clone(arithmetic)?);
        }
        for slot in slots {
            // The checked axis permutation is a bijection on linear offsets.
            entries.push(slot.expect("checked permutation fills every output slot"));
        }
        Ok(Self {
            shape: mapping.shape,
            entries,
        })
    }
}

/// Checked coordinate-form arbitrary-precision rational tensor.
///
/// Stored offsets are strictly increasing, and stored values are nonzero.
/// The ambient volume must fit usize but is not allocated. Missing entries
/// represent the exact rational zero without owning a denominator buffer.
#[derive(Debug, Eq, PartialEq)]
pub struct BigRationalSparseTensor {
    pub(super) shape: Shape,
    pub(super) entries: Vec<(usize, BigRational)>,
}

impl BigRationalSparseTensor {
    /// Admit arbitrary-order coordinates and borrowed canonical coefficients.
    /// Explicit zeros and duplicate coordinates are rejected. Validate and
    /// sort coordinate references before making any integer limb copies.
    pub fn new<C: AsRef<[usize]>>(
        extents: &[usize],
        input: &[(C, BigRational)],
        limits: Limits,
        arithmetic: &mut BigIntBudget,
    ) -> Result<Self, BigRationalTensorError> {
        let mut budget = Budget::new(limits);
        let shape = Shape::checked(extents, &mut budget)?;
        budget.entries(input.len())?;
        budget.loop_work(input.len(), extents.len().saturating_add(4))?;
        budget.sort_work(input.len())?;
        let mut positions = budget.reserve(input.len())?;
        for (coordinates, value) in input {
            let at = shape.offset(coordinates.as_ref())?;
            if value.is_zero() {
                return Err(Error::ExplicitZero(at).into());
            }
            positions.push((at, value));
        }
        positions.sort_unstable_by_key(|x| x.0);
        for pair in positions.windows(2) {
            if pair[0].0 == pair[1].0 {
                return Err(Error::DuplicateCoordinate(pair[0].0).into());
            }
        }
        admit_coefficients(positions.iter().map(|&(_, v)| v), &mut budget, arithmetic)?;
        let mut entries = budget.reserve(positions.len())?;
        for (at, value) in positions {
            entries.push((at, value.checked_clone(arithmetic)?));
        }
        Ok(Self { shape, entries })
    }

    /// Lift a fixed-width sparse rational tensor exactly without densifying.
    pub fn from_fixed(
        tensor: &RationalSparseTensor,
        limits: Limits,
        arithmetic: &mut BigIntBudget,
    ) -> Result<Self, BigRationalTensorError> {
        let mut budget = Budget::new(limits);
        let shape = Shape::checked(tensor.shape().extents(), &mut budget)?;
        budget.entries(tensor.entries().len())?;
        budget.work(tensor.entries().len())?;
        let mut entries = budget.reserve(tensor.entries().len())?;
        for &(at, value) in tensor.entries() {
            entries.push((
                at,
                BigRational::from_i128(value.numerator(), value.denominator(), arithmetic)?,
            ));
        }
        Ok(Self { shape, entries })
    }

    /// Checked extents and ambient volume.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Borrow stored nonzero entries, with canonical flat offsets.
    pub fn entries(&self) -> &[(usize, BigRational)] {
        &self.entries
    }

    /// Borrow a checked coefficient. None denotes implicit zero and avoids
    /// allocating a rational denominator just to inspect an absent entry.
    pub fn get(&self, coordinates: &[usize]) -> Result<Option<&BigRational>, Error> {
        let at = self.shape.offset(coordinates)?;
        Ok(self
            .entries
            .binary_search_by_key(&at, |x| x.0)
            .ok()
            .map(|i| &self.entries[i].1))
    }

    /// Explicitly materialize all coefficients, including implicit zero,
    /// subject to tensor entry and header limits and the shared integer budget.
    pub fn to_dense(
        &self,
        limits: Limits,
        arithmetic: &mut BigIntBudget,
    ) -> Result<BigRationalDenseTensor, BigRationalTensorError> {
        let mut budget = Budget::new(limits);
        let shape = Shape::checked(self.shape.extents(), &mut budget)?;
        budget.entries(shape.volume())?;
        budget.work(shape.volume())?;
        self.admit_limbs_budgeted(&mut budget, arithmetic)?;
        let mut entries = budget.reserve(shape.volume())?;
        let mut stored = self.entries.iter().peekable();
        for at in 0..shape.volume() {
            let value = if stored.peek().is_some_and(|x| x.0 == at) {
                stored
                    .next()
                    .expect("checked sparse iterator")
                    .1
                    .checked_clone(arithmetic)?
            } else {
                BigRational::zero(arithmetic)?
            };
            entries.push(value);
        }
        Ok(BigRationalDenseTensor { shape, entries })
    }

    /// Reorder stored coordinates and copy each nonzero coefficient only once.
    pub fn permute_axes(
        &self,
        order: &[usize],
        limits: Limits,
        arithmetic: &mut BigIntBudget,
    ) -> Result<Self, BigRationalTensorError> {
        self.permute_axes_budgeted(order, &mut Budget::new(limits), arithmetic)
    }

    pub(crate) fn admit_limbs_budgeted(
        &self,
        budget: &mut Budget,
        arithmetic: &BigIntBudget,
    ) -> Result<(), BigRationalTensorError> {
        admit_coefficients(self.entries.iter().map(|(_, v)| v), budget, arithmetic)
    }

    pub(crate) fn permute_axes_budgeted(
        &self,
        order: &[usize],
        budget: &mut Budget,
        arithmetic: &mut BigIntBudget,
    ) -> Result<Self, BigRationalTensorError> {
        let mapping = self.shape.permutation(order, budget)?;
        let count = self.entries.len();
        budget.entries(count)?;
        budget.loop_work(count, order.len().saturating_add(2))?;
        budget.sort_work(count)?;
        self.admit_limbs_budgeted(budget, arithmetic)?;
        let mut entries = budget.reserve(count)?;
        for (at, value) in &self.entries {
            entries.push((
                mapping.offset(&self.shape, *at),
                value.checked_clone(arithmetic)?,
            ));
        }
        entries.sort_unstable_by_key(|x| x.0);
        Ok(Self {
            shape: mapping.shape,
            entries,
        })
    }
}
