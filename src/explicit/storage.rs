//! Checked integral tensor storage and row-major rearrangements.

use std::{fmt, mem::size_of};

#[path = "algebra.rs"]
pub(super) mod algebra;
#[path = "contraction.rs"]
pub(super) mod contraction;
#[path = "cubic.rs"]
mod cubic;
#[path = "indexing.rs"]
mod indexing;
pub use cubic::{
    CubicPivot, CubicPivotCandidate, CubicPivotError, choose_cubic_pivot, cubic_pivot,
};
pub use indexing::{AxisSelection, IndexingError};

/// Per-call admission limits for explicit tensor operations.
///
/// The byte and work totals are cumulative within one call, not bounds on
/// resident allocator bytes or wall-clock time. Input buffers are borrowed
/// and not charged as new allocations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Limits {
    /// Maximum number of axes accepted by an operation.
    pub max_order: usize,
    /// Maximum length of a single dense or sparse entry buffer, including rank cells.
    pub max_entries: usize,
    /// Cumulative requested element bytes for owned output and scratch buffers.
    pub max_bytes: usize,
    /// Cumulative logical coordinate, sort, or arithmetic work units.
    pub max_work: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_order: 64,
            max_entries: 1_000_000,
            max_bytes: 64 * 1024 * 1024,
            max_work: 50_000_000,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Resource {
    Order,
    Entries,
    Bytes,
    Work,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    ZeroExtent(usize),
    ShapeOverflow,
    LinearOffsetOutOfRange {
        offset: usize,
        volume: usize,
    },
    OrderMismatch {
        expected: usize,
        actual: usize,
    },
    CoordinateOutOfRange {
        axis: usize,
        value: usize,
        extent: usize,
    },
    EntryCountMismatch {
        expected: usize,
        actual: usize,
    },
    /// An axis entry in a permutation is not an input axis.
    AxisOutOfRange {
        axis: usize,
        order: usize,
    },
    /// A permutation names the same input axis twice.
    DuplicateAxis(usize),
    DuplicateCoordinate(usize),
    /// Canonical sparse offsets were supplied out of order.
    UnsortedCoordinate {
        previous: usize,
        current: usize,
    },
    ExplicitZero(usize),
    LimitExceeded(Resource),
    AllocationFailed,
    ArithmeticOverflow,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "explicit tensor error: {self:?}")
    }
}

impl std::error::Error for Error {}

pub(crate) struct Budget {
    limits: Limits,
    bytes: usize,
    work: usize,
}

impl Budget {
    pub(crate) fn new(limits: Limits) -> Self {
        Self {
            limits,
            bytes: 0,
            work: 0,
        }
    }

    pub(crate) fn work(&mut self, n: usize) -> Result<(), Error> {
        self.work = self
            .work
            .checked_add(n)
            .filter(|&x| x <= self.limits.max_work)
            .ok_or(Error::LimitExceeded(Resource::Work))?;
        Ok(())
    }

    pub(crate) fn loop_work(&mut self, n: usize, width: usize) -> Result<(), Error> {
        self.work(
            n.checked_mul(width)
                .ok_or(Error::LimitExceeded(Resource::Work))?,
        )
    }

    pub(crate) fn sort_work(&mut self, n: usize) -> Result<(), Error> {
        // Charge an explicit n log n proxy, not a count of the library sort's comparisons.
        let layers = (usize::BITS - n.leading_zeros()) as usize;
        self.loop_work(n, layers.saturating_add(1))
    }

    pub(crate) fn entries(&self, n: usize) -> Result<(), Error> {
        if n > self.limits.max_entries {
            return Err(Error::LimitExceeded(Resource::Entries));
        }
        Ok(())
    }

    pub(crate) fn order(&self, n: usize) -> Result<(), Error> {
        if n > self.limits.max_order {
            return Err(Error::LimitExceeded(Resource::Order));
        }
        Ok(())
    }

    pub(crate) fn reserve<T>(&mut self, n: usize) -> Result<Vec<T>, Error> {
        self.bytes = n
            .checked_mul(size_of::<T>())
            .and_then(|b| self.bytes.checked_add(b))
            .filter(|&b| b <= self.limits.max_bytes)
            .ok_or(Error::LimitExceeded(Resource::Bytes))?;
        let mut v = Vec::new();
        v.try_reserve_exact(n)
            .map_err(|_| Error::AllocationFailed)?;
        Ok(v)
    }

    pub(crate) fn copy<T: Copy>(&mut self, values: &[T]) -> Result<Vec<T>, Error> {
        let mut v = self.reserve(values.len())?;
        v.extend_from_slice(values);
        Ok(v)
    }

    pub(crate) fn usage(&self) -> (usize, usize) {
        (self.bytes, self.work)
    }

    pub(super) fn zeros<T: Copy + Default>(&mut self, n: usize) -> Result<Vec<T>, Error> {
        let mut v = self.reserve(n)?;
        v.resize(n, T::default());
        Ok(v)
    }
}

/// A checked row-major shape. The empty shape is a scalar with one entry.
/// Nonempty shapes use positive extents and their full volume must fit usize.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Shape {
    extents: Vec<usize>,
    volume: usize,
}

impl Shape {
    /// Validate positive extents and their product, which must fit `usize`.
    pub fn new(extents: &[usize], limits: Limits) -> Result<Self, Error> {
        Self::checked(extents, &mut Budget::new(limits))
    }

    pub(super) fn checked(extents: &[usize], b: &mut Budget) -> Result<Self, Error> {
        b.order(extents.len())?;
        b.loop_work(extents.len(), 2)?;
        let mut volume = 1_usize;
        for (axis, &n) in extents.iter().enumerate() {
            if n == 0 {
                return Err(Error::ZeroExtent(axis));
            }
            volume = volume.checked_mul(n).ok_or(Error::ShapeOverflow)?;
        }
        Ok(Self {
            extents: b.copy(extents)?,
            volume,
        })
    }

    /// Axis extents in input order.
    pub fn extents(&self) -> &[usize] {
        &self.extents
    }
    /// Number of ambient entries, including implicit zero entries.
    pub fn volume(&self) -> usize {
        self.volume
    }

    /// Convert a checked base-0 coordinate to its row-major linear entry.
    pub fn offset(&self, coordinates: &[usize]) -> Result<usize, Error> {
        validate_order(self.extents.len(), coordinates.len())?;
        let mut offset = 0;
        for (axis, (&value, &extent)) in coordinates.iter().zip(&self.extents).enumerate() {
            if value >= extent {
                return Err(Error::CoordinateOutOfRange {
                    axis,
                    value,
                    extent,
                });
            }
            // All prefixes are bounded by the checked positive full volume.
            offset = offset * extent + value;
        }
        Ok(offset)
    }

    /// Convert a checked linear offset back to its base-0 coordinate.
    pub fn coordinates(&self, offset: usize, limits: Limits) -> Result<Vec<usize>, Error> {
        if offset >= self.volume {
            return Err(Error::LinearOffsetOutOfRange {
                offset,
                volume: self.volume,
            });
        }
        let mut b = Budget::new(limits);
        let order = self.extents.len();
        b.order(order)?;
        b.loop_work(order, 2)?;
        let mut out = b.zeros(order)?;
        self.decode(offset, &mut out);
        Ok(out)
    }

    fn decode(&self, mut offset: usize, coordinates: &mut [usize]) {
        debug_assert!(offset < self.volume && coordinates.len() == self.extents.len());
        for (&extent, digit) in self.extents.iter().zip(coordinates).rev() {
            *digit = offset % extent;
            offset /= extent;
        }
    }

    pub(super) fn permutation(
        &self,
        output_to_input: &[usize],
        b: &mut Budget,
    ) -> Result<Permutation, Error> {
        let n = self.extents.len();
        validate_order(n, output_to_input.len())?;
        b.order(n)?;
        b.loop_work(n, 5)?;
        let mut extents = b.zeros(n)?;
        // Every real stride is positive, leaving 0 to detect repetitions.
        let mut strides = b.zeros(n)?;
        let mut stride = 1_usize;
        for (out, &input) in output_to_input.iter().enumerate().rev() {
            if input >= n {
                return Err(Error::AxisOutOfRange {
                    axis: input,
                    order: n,
                });
            }
            if strides[input] != 0 {
                return Err(Error::DuplicateAxis(input));
            }
            extents[out] = self.extents[input];
            strides[input] = stride;
            // Each suffix is a subset product of the checked volume.
            stride *= extents[out];
        }
        Ok(Permutation {
            shape: Self {
                extents,
                volume: self.volume,
            },
            strides,
        })
    }

    fn flatten_layout<'a>(
        &'a self,
        row_axes: &'a [bool],
        b: &mut Budget,
    ) -> Result<Layout<'a>, Error> {
        validate_order(self.extents.len(), row_axes.len())?;
        b.order(self.extents.len())?;
        b.work(self.extents.len())?;
        let (mut rows, mut columns) = (1, 1);
        let mut order_preserved = true;
        for (&size, &is_row) in self.extents.iter().zip(row_axes) {
            if is_row {
                if size > 1 && columns > 1 {
                    order_preserved = false;
                }
                rows *= size;
            } else {
                columns *= size;
            }
        }
        Ok(Layout {
            rows,
            columns,
            extent: &self.extents,
            row_axes,
            order_preserved,
        })
    }
}

fn validate_order(expected: usize, actual: usize) -> Result<(), Error> {
    if actual != expected {
        return Err(Error::OrderMismatch { expected, actual });
    }
    Ok(())
}

pub(super) struct Permutation {
    pub(super) shape: Shape,
    strides: Vec<usize>,
}

impl Permutation {
    pub(super) fn offset(&self, shape: &Shape, mut input: usize) -> usize {
        let mut output = 0;
        for (&extent, &stride) in shape.extents.iter().zip(&self.strides).rev() {
            output += (input % extent) * stride;
            input /= extent;
        }
        output
    }
}

struct Layout<'a> {
    rows: usize,
    columns: usize,
    extent: &'a [usize],
    row_axes: &'a [bool],
    order_preserved: bool,
}

impl Layout<'_> {
    fn offset(&self, mut linear: usize) -> usize {
        let (mut row, mut column, mut row_stride, mut column_stride) = (0, 0, 1, 1);
        for (&extent, &is_row) in self.extent.iter().zip(self.row_axes).rev() {
            let digit = linear % extent;
            linear /= extent;
            if is_row {
                row += digit * row_stride;
                row_stride *= extent;
            } else {
                column += digit * column_stride;
                column_stride *= extent;
            }
        }
        row * self.columns + column
    }
}

/// Explicit tensor with integral entries in row-major order.
#[derive(Debug, Eq, PartialEq)]
pub struct DenseTensor {
    shape: Shape,
    entries: Vec<i64>,
}

impl DenseTensor {
    /// Copy the provided row-major entries for an exact, checked shape.
    pub fn new(extents: &[usize], entries: &[i64], limits: Limits) -> Result<Self, Error> {
        let mut b = Budget::new(limits);
        let shape = Shape::checked(extents, &mut b)?;
        if entries.len() != shape.volume {
            return Err(Error::EntryCountMismatch {
                expected: shape.volume,
                actual: entries.len(),
            });
        }
        b.entries(entries.len())?;
        b.work(entries.len())?;
        Ok(Self {
            shape,
            entries: b.copy(entries)?,
        })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    pub fn entries(&self) -> &[i64] {
        &self.entries
    }
    /// Read a value at a checked base-0 coordinate.
    pub fn get(&self, coordinates: &[usize]) -> Result<i64, Error> {
        Ok(self.entries[self.shape.offset(coordinates)?])
    }

    /// Nonzero entries in ascending row-major linear offset order.
    pub fn iter_nonzero(&self) -> impl Iterator<Item = (usize, i64)> + '_ {
        self.entries
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, value)| value != 0)
    }

    /// Copy with axes reordered: `output_to_input[new_axis]` is the input axis.
    pub fn permute_axes(&self, output_to_input: &[usize], limits: Limits) -> Result<Self, Error> {
        self.permute_axes_budgeted(output_to_input, &mut Budget::new(limits))
    }

    pub(crate) fn permute_axes_budgeted(
        &self,
        output_to_input: &[usize],
        b: &mut Budget,
    ) -> Result<Self, Error> {
        let mapping = self.shape.permutation(output_to_input, b)?;
        let n = self.entries.len();
        b.entries(n)?;
        b.loop_work(n, self.shape.extents.len().saturating_add(2))?;
        let mut entries = b.zeros(n)?;
        for (i, &v) in self.entries.iter().enumerate() {
            entries[mapping.offset(&self.shape, i)] = v;
        }
        Ok(Self {
            shape: mapping.shape,
            entries,
        })
    }

    /// Keep only nonzero entries, without changing the order or coefficients.
    pub fn to_sparse(&self, limits: Limits) -> Result<SparseTensor, Error> {
        let mut b = Budget::new(limits);
        let shape = Shape::checked(&self.shape.extents, &mut b)?;
        b.loop_work(self.entries.len(), 2)?;
        let n = self.entries.iter().filter(|&&v| v != 0).count();
        b.entries(n)?;
        let mut entries = b.reserve(n)?;
        entries.extend(self.iter_nonzero());
        Ok(SparseTensor { shape, entries })
    }

    /// Flatten row axes marked true. Both side tuples retain input axis order.
    ///
    /// An empty row or column side has length one; a scalar becomes 1 × 1.
    pub fn flatten(&self, row_axes: &[bool], limits: Limits) -> Result<DenseMatrix, Error> {
        self.flatten_budgeted(row_axes, &mut Budget::new(limits))
    }

    pub(super) fn flatten_budgeted(
        &self,
        row_axes: &[bool],
        b: &mut Budget,
    ) -> Result<DenseMatrix, Error> {
        let layout = self.shape.flatten_layout(row_axes, b)?;
        let n = self.entries.len();
        b.entries(n)?;
        let entries = if layout.order_preserved {
            // Moving extent-one axes is also a no-op on linear offsets.
            b.work(n)?;
            b.copy(&self.entries)?
        } else {
            b.loop_work(n, self.shape.extents.len().saturating_add(2))?;
            let mut entries = b.zeros(n)?;
            for (i, &v) in self.entries.iter().enumerate() {
                entries[layout.offset(i)] = v;
            }
            entries
        };
        Ok(DenseMatrix {
            rows: layout.rows,
            columns: layout.columns,
            entries,
        })
    }
}

/// Canonical COO tensor with sorted linear coordinates and implicit zero.
/// Explicit zero entries and duplicate coordinates are rejected.
#[derive(Debug, Eq, PartialEq)]
pub struct SparseTensor {
    shape: Shape,
    entries: Vec<(usize, i64)>,
}

impl SparseTensor {
    /// Copy arbitrary-order coordinates and normalize to ascending flat offsets.
    ///
    /// Duplicate coordinates are not summed. Explicit zero entries are rejected.
    pub fn new<C: AsRef<[usize]>>(
        extents: &[usize],
        entries: &[(C, i64)],
        limits: Limits,
    ) -> Result<Self, Error> {
        let mut b = Budget::new(limits);
        let shape = Shape::checked(extents, &mut b)?;
        b.entries(entries.len())?;
        b.loop_work(entries.len(), extents.len().saturating_add(1))?;
        b.sort_work(entries.len())?;
        let mut canonical = b.reserve(entries.len())?;
        for (c, value) in entries {
            let offset = shape.offset(c.as_ref())?;
            if *value == 0 {
                return Err(Error::ExplicitZero(offset));
            }
            canonical.push((offset, *value));
        }
        canonical.sort_unstable_by_key(|x| x.0);
        Self::from_sorted_entries(shape, canonical, &mut b)
    }

    /// Adopts buffers already admitted by the same budget, without copying.
    pub(super) fn from_sorted_entries(
        shape: Shape,
        entries: Vec<(usize, i64)>,
        b: &mut Budget,
    ) -> Result<Self, Error> {
        b.order(shape.extents.len())?;
        b.entries(entries.len())?;
        b.work(entries.len())?;
        let mut previous = None;
        for &(offset, value) in &entries {
            if offset >= shape.volume {
                return Err(Error::LinearOffsetOutOfRange {
                    offset,
                    volume: shape.volume,
                });
            }
            if value == 0 {
                return Err(Error::ExplicitZero(offset));
            }
            if let Some(last) = previous {
                if last == offset {
                    return Err(Error::DuplicateCoordinate(offset));
                }
                if last > offset {
                    return Err(Error::UnsortedCoordinate {
                        previous: last,
                        current: offset,
                    });
                }
            }
            previous = Some(offset);
        }
        Ok(Self { shape, entries })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    pub fn entries(&self) -> &[(usize, i64)] {
        &self.entries
    }

    /// Read a value at a checked base-0 coordinate; an absent entry is zero.
    pub fn get(&self, coordinates: &[usize]) -> Result<i64, Error> {
        let key = self.shape.offset(coordinates)?;
        Ok(self
            .entries
            .binary_search_by_key(&key, |x| x.0)
            .map_or(0, |i| self.entries[i].1))
    }

    /// Nonzero entries in ascending row-major linear offset order.
    pub fn iter_nonzero(&self) -> impl ExactSizeIterator<Item = (usize, i64)> + '_ {
        self.entries.iter().copied()
    }

    /// Reorder axes without creating an ambient dense buffer.
    ///
    /// `output_to_input[new_axis]` is the input axis.
    pub fn permute_axes(&self, output_to_input: &[usize], limits: Limits) -> Result<Self, Error> {
        self.permute_axes_budgeted(output_to_input, &mut Budget::new(limits))
    }

    pub(crate) fn permute_axes_budgeted(
        &self,
        output_to_input: &[usize],
        b: &mut Budget,
    ) -> Result<Self, Error> {
        let mapping = self.shape.permutation(output_to_input, b)?;
        let n = self.entries.len();
        b.entries(n)?;
        b.loop_work(n, self.shape.extents.len().saturating_add(1))?;
        b.sort_work(n)?;
        let mut entries = b.reserve(n)?;
        for &(i, v) in &self.entries {
            entries.push((mapping.offset(&self.shape, i), v));
        }
        entries.sort_unstable_by_key(|x| x.0);
        // The validated permutation is a bijection on ambient offsets.
        Ok(Self {
            shape: mapping.shape,
            entries,
        })
    }

    /// Expand implicit zeros into a bounded dense buffer.
    pub fn to_dense(&self, limits: Limits) -> Result<DenseTensor, Error> {
        let mut b = Budget::new(limits);
        let shape = Shape::checked(&self.shape.extents, &mut b)?;
        b.entries(shape.volume)?;
        b.work(shape.volume)?;
        b.work(self.entries.len())?;
        let mut entries = b.zeros(shape.volume)?;
        for &(i, v) in &self.entries {
            entries[i] = v;
        }
        Ok(DenseTensor { shape, entries })
    }

    /// Flatten only stored nonzeros; no dense ambient buffer is created.
    pub fn flatten(&self, row_axes: &[bool], limits: Limits) -> Result<SparseMatrix, Error> {
        self.flatten_budgeted(row_axes, &mut Budget::new(limits))
    }

    pub(super) fn flatten_budgeted(
        &self,
        row_axes: &[bool],
        b: &mut Budget,
    ) -> Result<SparseMatrix, Error> {
        let layout = self.shape.flatten_layout(row_axes, b)?;
        let n = self.entries.len();
        b.entries(n)?;
        let entries = if layout.order_preserved {
            b.work(n)?;
            b.copy(&self.entries)?
        } else {
            b.loop_work(n, self.shape.extents.len().saturating_add(1))?;
            b.sort_work(n)?;
            let mut entries = b.reserve(n)?;
            for &(i, v) in &self.entries {
                entries.push((layout.offset(i), v));
            }
            entries.sort_unstable_by_key(|x| x.0);
            entries
        };
        Ok(SparseMatrix {
            rows: layout.rows,
            columns: layout.columns,
            entries,
        })
    }
}

/// A row-major dense matrix produced by flattening.
#[derive(Debug, Eq, PartialEq)]
pub struct DenseMatrix {
    rows: usize,
    columns: usize,
    entries: Vec<i64>,
}

impl DenseMatrix {
    /// Row and column counts.
    pub fn dimensions(&self) -> (usize, usize) {
        (self.rows, self.columns)
    }
    /// Row-major entries.
    pub fn entries(&self) -> &[i64] {
        &self.entries
    }
}

/// A row-major sparse matrix with ascending flat offsets and implicit zeros.
#[derive(Debug, Eq, PartialEq)]
pub struct SparseMatrix {
    rows: usize,
    columns: usize,
    entries: Vec<(usize, i64)>,
}

impl SparseMatrix {
    /// Build a same-shape residual from a sorted subset of these entries.
    pub(crate) fn with_filtered_entries(&self, entries: Vec<(usize, i64)>) -> Self {
        Self {
            rows: self.rows,
            columns: self.columns,
            entries,
        }
    }

    /// Row and column counts, including all-zero rows and columns.
    pub fn dimensions(&self) -> (usize, usize) {
        (self.rows, self.columns)
    }
    /// Stored nonzeros as (row-major offset, coefficient) pairs.
    pub fn entries(&self) -> &[(usize, i64)] {
        &self.entries
    }
}

#[cfg(test)]
#[path = "storage_tests.rs"]
mod tests;
