//! Experimental explicit tensor storage and exact flattening ranks.
//! This workspace has no spectral evaluator for arbitrary tensors.
#![forbid(unsafe_code)]

mod bridge;
mod rank;

use std::fmt;
use std::mem::size_of;

pub use bridge::{BridgeError, BridgeLimits, Materialized, materialize};
pub use rank::Field;

/// Per-call logical limits, not wall-clock or allocator limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Limits {
    pub max_order: usize,
    /// Maximum length of a single dense or sparse entry buffer, including rank cells.
    pub max_entries: usize,
    /// Cumulative charged bytes for prototype-owned output and scratch buffers.
    pub max_bytes: usize,
    /// Cumulative coordinate, sort, or arithmetic work units.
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
    DuplicateCoordinate(usize),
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

struct Budget {
    limits: Limits,
    bytes: usize,
    work: usize,
}

impl Budget {
    fn new(limits: Limits) -> Self {
        Self {
            limits,
            bytes: 0,
            work: 0,
        }
    }

    fn work(&mut self, n: usize) -> Result<(), Error> {
        self.work = self
            .work
            .checked_add(n)
            .filter(|&x| x <= self.limits.max_work)
            .ok_or(Error::LimitExceeded(Resource::Work))?;
        Ok(())
    }

    fn loop_work(&mut self, n: usize, width: usize) -> Result<(), Error> {
        self.work(
            n.checked_mul(width)
                .ok_or(Error::LimitExceeded(Resource::Work))?,
        )
    }

    fn sort_work(&mut self, n: usize) -> Result<(), Error> {
        // Charge an explicit n log n proxy, not a count of the library sort's comparisons.
        let layers = (usize::BITS - n.leading_zeros()) as usize;
        self.loop_work(n, layers.saturating_add(1))
    }

    fn entries(&self, n: usize) -> Result<(), Error> {
        if n > self.limits.max_entries {
            return Err(Error::LimitExceeded(Resource::Entries));
        }
        Ok(())
    }

    fn order(&self, n: usize) -> Result<(), Error> {
        if n > self.limits.max_order {
            return Err(Error::LimitExceeded(Resource::Order));
        }
        Ok(())
    }

    fn reserve<T>(&mut self, n: usize) -> Result<Vec<T>, Error> {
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

    fn copy<T: Copy>(&mut self, values: &[T]) -> Result<Vec<T>, Error> {
        let mut v = self.reserve(values.len())?;
        v.extend_from_slice(values);
        Ok(v)
    }

    fn zeros<T: Copy + Default>(&mut self, n: usize) -> Result<Vec<T>, Error> {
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
    pub fn new(extents: &[usize], limits: Limits) -> Result<Self, Error> {
        Self::checked(extents, &mut Budget::new(limits))
    }

    fn checked(extents: &[usize], b: &mut Budget) -> Result<Self, Error> {
        b.order(extents.len())?;
        b.work(extents.len())?;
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

    pub fn extents(&self) -> &[usize] {
        &self.extents
    }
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
        b.work(order)?;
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

    fn flatten_layout<'a>(
        &'a self,
        row_axes: &'a [bool],
        b: &mut Budget,
    ) -> Result<Layout<'a>, Error> {
        validate_order(self.extents.len(), row_axes.len())?;
        b.order(self.extents.len())?;
        b.work(self.extents.len())?;
        let (mut rows, mut columns) = (1, 1);
        for (&size, &is_row) in self.extents.iter().zip(row_axes) {
            if is_row {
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
        })
    }
}

fn validate_order(expected: usize, actual: usize) -> Result<(), Error> {
    if actual != expected {
        return Err(Error::OrderMismatch { expected, actual });
    }
    Ok(())
}

struct Layout<'a> {
    rows: usize,
    columns: usize,
    extent: &'a [usize],
    row_axes: &'a [bool],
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
    pub fn get(&self, coordinates: &[usize]) -> Result<i64, Error> {
        Ok(self.entries[self.shape.offset(coordinates)?])
    }

    /// Keep only nonzero entries, without changing the order or coefficients.
    pub fn to_sparse(&self, limits: Limits) -> Result<SparseTensor, Error> {
        let mut b = Budget::new(limits);
        let shape = Shape::checked(&self.shape.extents, &mut b)?;
        b.loop_work(self.entries.len(), 2)?;
        let n = self.entries.iter().filter(|&&v| v != 0).count();
        b.entries(n)?;
        let mut entries = b.reserve(n)?;
        entries.extend(
            self.entries
                .iter()
                .copied()
                .enumerate()
                .filter(|x| x.1 != 0),
        );
        Ok(SparseTensor { shape, entries })
    }

    /// Flatten row axes marked true. Both side tuples retain input axis order.
    pub fn flatten(&self, row_axes: &[bool], limits: Limits) -> Result<DenseMatrix, Error> {
        let mut b = Budget::new(limits);
        let layout = self.shape.flatten_layout(row_axes, &mut b)?;
        let n = self.entries.len();
        b.entries(n)?;
        b.loop_work(n, self.shape.extents.len() + 1)?;
        let mut entries = b.zeros(n)?;
        for (i, &v) in self.entries.iter().enumerate() {
            entries[layout.offset(i)] = v;
        }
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
    pub fn new<C: AsRef<[usize]>>(
        extents: &[usize],
        entries: &[(C, i64)],
        limits: Limits,
    ) -> Result<Self, Error> {
        let mut b = Budget::new(limits);
        let shape = Shape::checked(extents, &mut b)?;
        b.entries(entries.len())?;
        b.loop_work(entries.len(), extents.len() + 1)?;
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
        if let Some(pair) = canonical.windows(2).find(|p| p[0].0 == p[1].0) {
            return Err(Error::DuplicateCoordinate(pair[0].0));
        }
        Ok(Self {
            shape,
            entries: canonical,
        })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    pub fn entries(&self) -> &[(usize, i64)] {
        &self.entries
    }

    pub fn get(&self, coordinates: &[usize]) -> Result<i64, Error> {
        let key = self.shape.offset(coordinates)?;
        Ok(self
            .entries
            .binary_search_by_key(&key, |x| x.0)
            .map_or(0, |i| self.entries[i].1))
    }

    pub fn to_dense(&self, limits: Limits) -> Result<DenseTensor, Error> {
        let mut b = Budget::new(limits);
        let shape = Shape::checked(&self.shape.extents, &mut b)?;
        b.entries(shape.volume)?;
        b.work(shape.volume)?;
        let mut entries = b.zeros(shape.volume)?;
        for &(i, v) in &self.entries {
            entries[i] = v;
        }
        Ok(DenseTensor { shape, entries })
    }

    /// Flatten only stored nonzeros; no dense ambient buffer is created.
    pub fn flatten(&self, row_axes: &[bool], limits: Limits) -> Result<SparseMatrix, Error> {
        let mut b = Budget::new(limits);
        let layout = self.shape.flatten_layout(row_axes, &mut b)?;
        let n = self.entries.len();
        b.entries(n)?;
        b.loop_work(n, self.shape.extents.len() + 1)?;
        b.sort_work(n)?;
        let mut entries = b.reserve(n)?;
        for &(i, v) in &self.entries {
            entries.push((layout.offset(i), v));
        }
        entries.sort_unstable_by_key(|x| x.0);
        Ok(SparseMatrix {
            rows: layout.rows,
            columns: layout.columns,
            entries,
        })
    }
}

#[derive(Debug, Eq, PartialEq)]
pub struct DenseMatrix {
    rows: usize,
    columns: usize,
    entries: Vec<i64>,
}

impl DenseMatrix {
    pub fn dimensions(&self) -> (usize, usize) {
        (self.rows, self.columns)
    }
    pub fn entries(&self) -> &[i64] {
        &self.entries
    }
}

#[derive(Debug, Eq, PartialEq)]
pub struct SparseMatrix {
    rows: usize,
    columns: usize,
    entries: Vec<(usize, i64)>,
}

impl SparseMatrix {
    pub fn dimensions(&self) -> (usize, usize) {
        (self.rows, self.columns)
    }
    pub fn entries(&self) -> &[(usize, i64)] {
        &self.entries
    }
}
