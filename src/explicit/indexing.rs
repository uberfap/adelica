//! Coordinate selection and row-major reshaping for checked explicit storage.

use super::{Budget, DenseTensor, Error, Limits, Shape, SparseTensor, validate_order};
use std::fmt;

/// One selection per input axis, in input axis order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AxisSelection {
    /// Keep the entire axis.
    All,
    /// Keep a nonempty half-open range, rebased to start at zero.
    Range { start: usize, end: usize },
    /// Keep one coordinate and remove this axis from the result.
    Index(usize),
}

/// A checked slice or reshape could not be completed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IndexingError {
    /// Invalid shape, coordinates, or resource request from explicit storage.
    Storage(Error),
    /// The range does not satisfy `start < end <= extent`.
    InvalidRange {
        axis: usize,
        start: usize,
        end: usize,
        extent: usize,
    },
    /// The new shape must have the same ambient volume as the input.
    VolumeMismatch { input: usize, requested: usize },
}

impl From<Error> for IndexingError {
    fn from(error: Error) -> Self {
        Self::Storage(error)
    }
}

impl fmt::Display for IndexingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(error) => fmt::Display::fmt(error, f),
            Self::InvalidRange {
                axis,
                start,
                end,
                extent,
            } => write!(
                f,
                "invalid slice range {start}..{end} on axis {axis} with extent {extent}"
            ),
            Self::VolumeMismatch { input, requested } => write!(
                f,
                "cannot reshape tensor volume {input} into volume {requested}"
            ),
        }
    }
}

impl std::error::Error for IndexingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            _ => None,
        }
    }
}

struct Slice<'a> {
    input: &'a [usize],
    selectors: &'a [AxisSelection],
    shape: Shape,
}

impl<'a> Slice<'a> {
    fn new(
        shape: &'a Shape,
        selectors: &'a [AxisSelection],
        budget: &mut Budget,
    ) -> Result<Self, IndexingError> {
        let input = shape.extents();
        validate_order(input.len(), selectors.len())?;
        budget.order(input.len())?;
        budget.loop_work(input.len(), 2)?;
        let (mut order, mut volume) = (0, 1);
        for (axis, (&extent, &selection)) in input.iter().zip(selectors).enumerate() {
            let width = match selection {
                AxisSelection::All => extent,
                AxisSelection::Range { start, end } => {
                    if start >= end || end > extent {
                        return Err(IndexingError::InvalidRange {
                            axis,
                            start,
                            end,
                            extent,
                        });
                    }
                    end - start
                }
                AxisSelection::Index(value) => {
                    if value >= extent {
                        return Err(Error::CoordinateOutOfRange {
                            axis,
                            value,
                            extent,
                        }
                        .into());
                    }
                    continue;
                }
            };
            order += 1;
            // Each width is positive and at most its checked input extent.
            volume *= width;
        }
        let mut extents = budget.reserve(order)?;
        extents.extend(
            input
                .iter()
                .zip(selectors)
                .filter_map(|(&extent, &selection)| match selection {
                    AxisSelection::All => Some(extent),
                    AxisSelection::Range { start, end } => Some(end - start),
                    AxisSelection::Index(_) => None,
                }),
        );
        Ok(Self {
            input,
            selectors,
            shape: Shape { extents, volume },
        })
    }

    fn work(&self, entries: usize, budget: &mut Budget) -> Result<(), Error> {
        budget.loop_work(entries, self.input.len().saturating_add(1))
    }

    fn source_offset(&self, mut output: usize) -> usize {
        let (mut input, mut stride) = (0, 1);
        for (&extent, &selection) in self.input.iter().zip(self.selectors).rev() {
            let digit = match selection {
                AxisSelection::All => next_digit(&mut output, extent),
                AxisSelection::Range { start, end } => start + next_digit(&mut output, end - start),
                AxisSelection::Index(index) => index,
            };
            input += digit * stride;
            stride *= extent;
        }
        input
    }

    fn output_offset(&self, mut input: usize) -> Option<usize> {
        let (mut output, mut stride) = (0, 1);
        for (&extent, &selection) in self.input.iter().zip(self.selectors).rev() {
            let digit = next_digit(&mut input, extent);
            let (digit, width) = match selection {
                AxisSelection::All => (digit, extent),
                AxisSelection::Range { start, end } if (start..end).contains(&digit) => {
                    (digit - start, end - start)
                }
                AxisSelection::Index(index) if index == digit => continue,
                _ => return None,
            };
            output += digit * stride;
            stride *= width;
        }
        Some(output)
    }
}

fn next_digit(offset: &mut usize, extent: usize) -> usize {
    let digit = *offset % extent;
    *offset /= extent;
    digit
}

fn reshaped<T: Copy>(
    old: &Shape,
    extents: &[usize],
    entries: &[T],
    limits: Limits,
) -> Result<(Shape, Vec<T>), IndexingError> {
    let mut budget = Budget::new(limits);
    budget.order(old.extents().len())?;
    let shape = Shape::checked(extents, &mut budget)?;
    if shape.volume() != old.volume() {
        return Err(IndexingError::VolumeMismatch {
            input: old.volume(),
            requested: shape.volume(),
        });
    }
    budget.entries(entries.len())?;
    budget.work(entries.len())?;
    Ok((shape, budget.copy(entries)?))
}

impl DenseTensor {
    /// Copy the selected entries in row-major order.
    ///
    /// Provide one selector per input axis. Fixing every axis yields a scalar;
    /// a length-one range keeps an axis of length one. Empty ranges are not
    /// valid because explicit tensors require positive axis extents.
    ///
    /// Returns an error for invalid selection or exceeded limits. Only the
    /// selected output entries are read and copied.
    pub fn slice(
        &self,
        selectors: &[AxisSelection],
        limits: Limits,
    ) -> Result<Self, IndexingError> {
        let mut budget = Budget::new(limits);
        let mapping = Slice::new(&self.shape, selectors, &mut budget)?;
        let n = mapping.shape.volume();
        budget.entries(n)?;
        mapping.work(n, &mut budget)?;
        let mut entries = budget.reserve(n)?;
        entries.extend((0..n).map(|offset| self.entries[mapping.source_offset(offset)]));
        Ok(Self {
            shape: mapping.shape,
            entries,
        })
    }

    /// Copy the flat row-major entries into a checked shape of equal volume.
    ///
    /// Does not permute axes or change any coefficient. Returns an error if
    /// the shape is invalid, volumes differ, or limits are exceeded.
    pub fn reshape(&self, extents: &[usize], limits: Limits) -> Result<Self, IndexingError> {
        let (shape, entries) = reshaped(&self.shape, extents, &self.entries, limits)?;
        Ok(Self { shape, entries })
    }
}

impl SparseTensor {
    /// Select a region without materializing any implicit zeros.
    ///
    /// Uses the same selectors as [DenseTensor::slice]. Retained offsets
    /// become canonical offsets in the new shape; their coefficients are
    /// unchanged. Selecting an implicit zero alone yields an all-zero scalar.
    ///
    /// Returns an error for invalid selection or exceeded limits. Scans
    /// stored entries at most twice and only allocates entries for the result.
    pub fn slice(
        &self,
        selectors: &[AxisSelection],
        limits: Limits,
    ) -> Result<Self, IndexingError> {
        let mut budget = Budget::new(limits);
        let mapping = Slice::new(&self.shape, selectors, &mut budget)?;
        mapping.work(self.entries.len(), &mut budget)?;
        let n = self
            .entries
            .iter()
            .filter(|&&(offset, _)| mapping.output_offset(offset).is_some())
            .count();
        budget.entries(n)?;
        if n != 0 {
            mapping.work(self.entries.len(), &mut budget)?;
        }
        let mut entries = budget.reserve(n)?;
        if n != 0 {
            // Fixed axes agree between all retained coordinates. Removing
            // them and rebasing other digits preserves lexicographic order
            // and cannot map two retained coordinates to the same offset.
            entries.extend(self.entries.iter().filter_map(|&(offset, value)| {
                mapping.output_offset(offset).map(|output| (output, value))
            }));
        }
        Ok(Self {
            shape: mapping.shape,
            entries,
        })
    }

    /// Copy stored offsets and coefficients into a checked shape of equal volume.
    ///
    /// Canonical offsets stay unchanged and no ambient dense buffer is used.
    /// Returns an error if the shape is invalid, volumes differ, or limits are exceeded.
    pub fn reshape(&self, extents: &[usize], limits: Limits) -> Result<Self, IndexingError> {
        let (shape, entries) = reshaped(&self.shape, extents, &self.entries, limits)?;
        Ok(Self { shape, entries })
    }
}
