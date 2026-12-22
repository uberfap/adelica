//! Explicit dense and sparse tensor coefficients in one validated prime field.
//!
//! The stored residues are canonical and unsigned, including for primes
//! larger than `i64::MAX`. Signed tensor operations are separate.

use std::{error, fmt};

use super::{
    ContractionError, DenseTensor, Error, Limits, PrimeField, Shape, SparseTensor, storage::Budget,
};

/// Construction or contraction of an explicit prime-field tensor failed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum PrimeTensorError {
    /// An explicit shape, index, allocation, or computation limit error.
    Storage(Error),
    /// Malformed contracted axis pairs or a contraction limit.
    Contraction(ContractionError),
    /// A supplied value lies outside the canonical interval `0..modulus`.
    NoncanonicalResidue {
        /// Row-major offset of the supplied value.
        offset: usize,
        /// Value as supplied by the caller.
        value: u64,
        /// Prime modulus required by the tensor.
        modulus: u64,
    },
    /// The two operands belong to different prime fields.
    FieldMismatch {
        /// Field of the left operand.
        left: PrimeField,
        /// Field of the right operand.
        right: PrimeField,
    },
}

impl From<Error> for PrimeTensorError {
    fn from(value: Error) -> Self {
        Self::Storage(value)
    }
}

impl From<ContractionError> for PrimeTensorError {
    fn from(value: ContractionError) -> Self {
        Self::Contraction(value)
    }
}

impl fmt::Display for PrimeTensorError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(error) => fmt::Display::fmt(error, out),
            Self::Contraction(error) => fmt::Display::fmt(error, out),
            Self::NoncanonicalResidue {
                offset,
                value,
                modulus,
            } => write!(
                out,
                "prime tensor entry {offset} is {value}, outside 0..{modulus}"
            ),
            Self::FieldMismatch { left, right } => write!(
                out,
                "cannot contract tensors over F_{} and F_{}",
                left.modulus(),
                right.modulus()
            ),
        }
    }
}

impl error::Error for PrimeTensorError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            Self::Contraction(error) => Some(error),
            _ => None,
        }
    }
}

pub(super) fn same_field(left: PrimeField, right: PrimeField) -> Result<(), PrimeTensorError> {
    if left != right {
        return Err(PrimeTensorError::FieldMismatch { left, right });
    }
    Ok(())
}

fn canonical(field: PrimeField, offset: usize, value: u64) -> Result<(), PrimeTensorError> {
    if value >= field.modulus() {
        return Err(PrimeTensorError::NoncanonicalResidue {
            offset,
            value,
            modulus: field.modulus(),
        });
    }
    Ok(())
}

/// Dense row-major tensor over one prime field. The shape `[]` is a scalar.
#[derive(Debug, Eq, PartialEq)]
pub struct PrimeDenseTensor {
    pub(super) shape: Shape,
    pub(super) field: PrimeField,
    pub(super) entries: Vec<u64>,
}

impl PrimeDenseTensor {
    /// Copy exactly one canonical residue per row-major position.
    ///
    /// An out-of-range residue is rejected, not silently reduced. To reduce a
    /// signed tensor deliberately, use [Self::from_signed].
    pub fn new(
        field: PrimeField,
        extents: &[usize],
        entries: &[u64],
        limits: Limits,
    ) -> Result<Self, PrimeTensorError> {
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
        budget.loop_work(entries.len(), 2)?;
        for (i, &v) in entries.iter().enumerate() {
            canonical(field, i, v)?;
        }
        Ok(Self {
            shape,
            field,
            entries: budget.copy(entries)?,
        })
    }

    /// Reduce the coefficients of a signed dense tensor into the chosen field.
    pub fn from_signed(
        field: PrimeField,
        tensor: &DenseTensor,
        limits: Limits,
    ) -> Result<Self, Error> {
        let mut budget = Budget::new(limits);
        let shape = Shape::checked(tensor.shape().extents(), &mut budget)?;
        budget.entries(shape.volume())?;
        budget.loop_work(shape.volume(), 2)?;
        let mut entries = budget.reserve(shape.volume())?;
        entries.extend(tensor.entries().iter().map(|&v| field.reduce_i64(v)));
        Ok(Self {
            shape,
            field,
            entries,
        })
    }

    /// The validated modulus attached to every entry.
    pub fn field(&self) -> PrimeField {
        self.field
    }
    /// The original axis extents and checked volume.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    /// Canonical residues at all row-major positions.
    pub fn entries(&self) -> &[u64] {
        &self.entries
    }
    /// Read one residue at a checked zero-based coordinate.
    pub fn get(&self, coordinates: &[usize]) -> Result<u64, Error> {
        Ok(self.entries[self.shape.offset(coordinates)?])
    }

    /// Omit zeros, without changing offsets or fields.
    pub fn to_sparse(&self, limits: Limits) -> Result<PrimeSparseTensor, Error> {
        let mut budget = Budget::new(limits);
        let shape = Shape::checked(self.shape.extents(), &mut budget)?;
        budget.loop_work(self.entries.len(), 2)?;
        let n = self.entries.iter().filter(|&&v| v != 0).count();
        budget.entries(n)?;
        let mut entries = budget.reserve(n)?;
        entries.extend(
            self.entries
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, v)| v != 0),
        );
        Ok(PrimeSparseTensor {
            shape,
            field: self.field,
            entries,
        })
    }

    /// Reorder axes; each entry of the permutation names an original axis.
    pub fn permute_axes(&self, output_to_input: &[usize], limits: Limits) -> Result<Self, Error> {
        self.permute_axes_budgeted(output_to_input, &mut Budget::new(limits))
    }

    pub(crate) fn permute_axes_budgeted(
        &self,
        order: &[usize],
        budget: &mut Budget,
    ) -> Result<Self, Error> {
        let mapping = self.shape.permutation(order, budget)?;
        let n = self.entries.len();
        budget.entries(n)?;
        budget.loop_work(n, order.len().saturating_add(2))?;
        let mut entries = budget.zeros(n)?;
        for (i, &v) in self.entries.iter().enumerate() {
            entries[mapping.offset(&self.shape, i)] = v;
        }
        Ok(Self {
            shape: mapping.shape,
            field: self.field,
            entries,
        })
    }
}

/// Sparse coordinate-form prime-field tensor; unlisted entries are zero.
/// Stored entries have strictly increasing row-major offsets.
#[derive(Debug, Eq, PartialEq)]
pub struct PrimeSparseTensor {
    pub(super) shape: Shape,
    pub(super) field: PrimeField,
    pub(super) entries: Vec<(usize, u64)>,
}

impl PrimeSparseTensor {
    /// Admit arbitrary-order coordinates and canonical nonzero residues.
    ///
    /// Duplicate coordinates and explicit zero entries are rejected; input
    /// order does not affect the canonical representation. The ambient
    /// volume must fit `usize` but is not allocated.
    pub fn new<C: AsRef<[usize]>>(
        field: PrimeField,
        extents: &[usize],
        input: &[(C, u64)],
        limits: Limits,
    ) -> Result<Self, PrimeTensorError> {
        let mut budget = Budget::new(limits);
        let shape = Shape::checked(extents, &mut budget)?;
        budget.entries(input.len())?;
        budget.loop_work(input.len(), extents.len().saturating_add(3))?;
        budget.sort_work(input.len())?;
        let mut entries = budget.reserve(input.len())?;
        for (c, v) in input {
            let v = *v;
            let at = shape.offset(c.as_ref())?;
            if v == 0 {
                return Err(Error::ExplicitZero(at).into());
            }
            canonical(field, at, v)?;
            entries.push((at, v));
        }
        entries.sort_unstable_by_key(|x| x.0);
        for pair in entries.windows(2) {
            if pair[0].0 == pair[1].0 {
                return Err(Error::DuplicateCoordinate(pair[0].0).into());
            }
        }
        Ok(Self {
            shape,
            field,
            entries,
        })
    }

    /// Reduce signed sparse entries and drop those that become zero.
    pub fn from_signed(
        field: PrimeField,
        tensor: &SparseTensor,
        limits: Limits,
    ) -> Result<Self, Error> {
        let mut budget = Budget::new(limits);
        let shape = Shape::checked(tensor.shape().extents(), &mut budget)?;
        let src = tensor.entries();
        budget.loop_work(src.len(), 3)?;
        let n = src
            .iter()
            .filter(|&&(_, v)| field.reduce_i64(v) != 0)
            .count();
        budget.entries(n)?;
        let mut entries = budget.reserve(n)?;
        entries.extend(src.iter().filter_map(|&(at, v)| {
            let v = field.reduce_i64(v);
            (v != 0).then_some((at, v))
        }));
        Ok(Self {
            shape,
            field,
            entries,
        })
    }

    /// The validated modulus attached to every entry.
    pub fn field(&self) -> PrimeField {
        self.field
    }
    /// The original axis extents and checked ambient volume.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    /// Canonical nonzero (flat offset, residue) entries, sorted by offset.
    pub fn entries(&self) -> &[(usize, u64)] {
        &self.entries
    }
    /// Read a checked coordinate, returning zero when not stored.
    pub fn get(&self, coordinates: &[usize]) -> Result<u64, Error> {
        let key = self.shape.offset(coordinates)?;
        Ok(self
            .entries
            .binary_search_by_key(&key, |x| x.0)
            .map_or(0, |i| self.entries[i].1))
    }

    /// Expand implicit zeros into a bounded dense buffer.
    pub fn to_dense(&self, limits: Limits) -> Result<PrimeDenseTensor, Error> {
        let mut budget = Budget::new(limits);
        let shape = Shape::checked(self.shape.extents(), &mut budget)?;
        budget.entries(shape.volume())?;
        budget.work(shape.volume())?;
        budget.work(self.entries.len())?;
        let mut entries = budget.zeros(shape.volume())?;
        for &(i, v) in &self.entries {
            entries[i] = v;
        }
        Ok(PrimeDenseTensor {
            shape,
            field: self.field,
            entries,
        })
    }

    /// Reorder axes without creating an ambient dense buffer.
    pub fn permute_axes(&self, output_to_input: &[usize], limits: Limits) -> Result<Self, Error> {
        self.permute_axes_budgeted(output_to_input, &mut Budget::new(limits))
    }

    pub(crate) fn permute_axes_budgeted(
        &self,
        order: &[usize],
        budget: &mut Budget,
    ) -> Result<Self, Error> {
        let mapping = self.shape.permutation(order, budget)?;
        let n = self.entries.len();
        budget.entries(n)?;
        budget.loop_work(n, order.len().saturating_add(1))?;
        budget.sort_work(n)?;
        let mut entries = budget.reserve(n)?;
        entries.extend(
            self.entries
                .iter()
                .map(|&(i, v)| (mapping.offset(&self.shape, i), v)),
        );
        entries.sort_unstable_by_key(|x| x.0);
        Ok(Self {
            shape: mapping.shape,
            field: self.field,
            entries,
        })
    }
}
