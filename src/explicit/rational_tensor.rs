//! Checked dense and sparse rational tensors using the exact solver's coefficients.
//!
//! The numerator and positive denominator are reduced signed i128 values.
//! Every arithmetic intermediate must fit the coefficient representation;
//! overflow is reported rather than rounded or recovered in another field.

use super::{DenseTensor, Error, Limits, LinearValue, Shape, SparseTensor, storage::Budget};

/// Dense row-major tensor over the rationals. The shape `[]` is a scalar.
#[derive(Debug, Eq, PartialEq)]
pub struct RationalDenseTensor {
    pub(super) shape: Shape,
    pub(super) entries: Vec<LinearValue>,
}

impl RationalDenseTensor {
    /// Copy reduced rational coefficients in row-major order.
    ///
    /// Use [LinearValue::from_ratio] or the exact rational solver's entries.
    /// The caller chooses to interpret these coefficients over the rationals.
    pub fn new(extents: &[usize], entries: &[LinearValue], limits: Limits) -> Result<Self, Error> {
        let mut budget = Budget::new(limits);
        let shape = Shape::checked(extents, &mut budget)?;
        if entries.len() != shape.volume() {
            return Err(Error::EntryCountMismatch {
                expected: shape.volume(),
                actual: entries.len(),
            });
        }
        budget.entries(entries.len())?;
        budget.work(entries.len())?;
        Ok(Self {
            shape,
            entries: budget.copy(entries)?,
        })
    }

    /// Embed the coefficients of a signed dense tensor as exact integers.
    pub fn from_signed(tensor: &DenseTensor, limits: Limits) -> Result<Self, Error> {
        let mut budget = Budget::new(limits);
        let shape = Shape::checked(tensor.shape().extents(), &mut budget)?;
        budget.entries(shape.volume())?;
        budget.loop_work(shape.volume(), 2)?;
        let mut entries = budget.reserve(shape.volume())?;
        entries.extend(
            tensor
                .entries()
                .iter()
                .map(|&v| LinearValue::from_integer(v, None)),
        );
        Ok(Self { shape, entries })
    }

    /// The original axis extents and checked volume.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    /// Reduced coefficients at all row-major positions.
    pub fn entries(&self) -> &[LinearValue] {
        &self.entries
    }
    /// Read one coefficient at a checked zero-based coordinate.
    pub fn get(&self, coordinates: &[usize]) -> Result<LinearValue, Error> {
        Ok(self.entries[self.shape.offset(coordinates)?])
    }

    /// Omit zero coefficients, without changing offsets.
    pub fn to_sparse(&self, limits: Limits) -> Result<RationalSparseTensor, Error> {
        let mut budget = Budget::new(limits);
        let shape = Shape::checked(self.shape.extents(), &mut budget)?;
        budget.loop_work(self.entries.len(), 2)?;
        let n = self.entries.iter().filter(|&&v| v.numerator() != 0).count();
        budget.entries(n)?;
        let mut entries = budget.reserve(n)?;
        entries.extend(
            self.entries
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, v)| v.numerator() != 0),
        );
        Ok(RationalSparseTensor { shape, entries })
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
            entries,
        })
    }
}

/// Sparse coordinate-form rational tensor; unlisted entries are zero.
/// Stored entries have strictly increasing row-major offsets.
#[derive(Debug, Eq, PartialEq)]
pub struct RationalSparseTensor {
    pub(super) shape: Shape,
    pub(super) entries: Vec<(usize, LinearValue)>,
}

impl RationalSparseTensor {
    /// Admit arbitrary-order coordinates and reduced nonzero coefficients.
    ///
    /// Duplicate coordinates and explicit zero entries are rejected; input
    /// order does not affect the canonical representation. The ambient
    /// volume must fit `usize` but is not allocated.
    pub fn new<C: AsRef<[usize]>>(
        extents: &[usize],
        input: &[(C, LinearValue)],
        limits: Limits,
    ) -> Result<Self, Error> {
        let mut budget = Budget::new(limits);
        let shape = Shape::checked(extents, &mut budget)?;
        budget.entries(input.len())?;
        budget.loop_work(input.len(), extents.len().saturating_add(3))?;
        budget.sort_work(input.len())?;
        let mut entries = budget.reserve(input.len())?;
        for (c, v) in input {
            let v = *v;
            let at = shape.offset(c.as_ref())?;
            if v.numerator() == 0 {
                return Err(Error::ExplicitZero(at));
            }
            entries.push((at, v));
        }
        entries.sort_unstable_by_key(|x| x.0);
        for pair in entries.windows(2) {
            if pair[0].0 == pair[1].0 {
                return Err(Error::DuplicateCoordinate(pair[0].0));
            }
        }
        Ok(Self { shape, entries })
    }

    /// Embed stored signed coefficients as exact integers.
    pub fn from_signed(tensor: &SparseTensor, limits: Limits) -> Result<Self, Error> {
        let mut budget = Budget::new(limits);
        let shape = Shape::checked(tensor.shape().extents(), &mut budget)?;
        let src = tensor.entries();
        budget.work(src.len())?;
        budget.entries(src.len())?;
        let mut entries = budget.reserve(src.len())?;
        entries.extend(
            src.iter()
                .map(|&(at, v)| (at, LinearValue::from_integer(v, None))),
        );
        Ok(Self { shape, entries })
    }

    /// The original axis extents and checked ambient volume.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    /// Canonical nonzero (flat offset, coefficient) entries, sorted by offset.
    pub fn entries(&self) -> &[(usize, LinearValue)] {
        &self.entries
    }
    /// Read a checked coordinate, returning zero when not stored.
    pub fn get(&self, coordinates: &[usize]) -> Result<LinearValue, Error> {
        let key = self.shape.offset(coordinates)?;
        Ok(self
            .entries
            .binary_search_by_key(&key, |x| x.0)
            .map_or(LinearValue::default(), |i| self.entries[i].1))
    }

    /// Expand implicit zeros into a bounded dense buffer.
    pub fn to_dense(&self, limits: Limits) -> Result<RationalDenseTensor, Error> {
        let mut budget = Budget::new(limits);
        let shape = Shape::checked(self.shape.extents(), &mut budget)?;
        budget.entries(shape.volume())?;
        budget.work(shape.volume())?;
        budget.work(self.entries.len())?;
        let mut entries = budget.zeros(shape.volume())?;
        for &(i, v) in &self.entries {
            entries[i] = v;
        }
        Ok(RationalDenseTensor { shape, entries })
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
            entries,
        })
    }
}
