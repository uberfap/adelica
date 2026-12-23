//! Dense row-major arbitrary-precision rational coefficients and pair contraction.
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
    ContractionError, Error, Limits, Shape, rational_tensor::RationalDenseTensor, storage::Budget,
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
