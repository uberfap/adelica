//! Exact, bounded Matrix Market coordinate interchange for sparse matrices.

use std::{fmt, fmt::Write as _, iter::Enumerate, num::IntErrorKind, str::Lines};

use super::storage::{Budget, Error, Limits, Resource, Shape, SparseMatrix, SparseTensor};

const BANNER: &str = "%%MatrixMarket matrix coordinate integer general";

/// Per-operation bounds for in-memory Matrix Market text and explicit storage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MatrixMarketLimits {
    /// Maximum bytes in the borrowed input string, including comments.
    pub max_input_bytes: usize,
    /// Maximum bytes in the returned ASCII string, including newlines.
    pub max_output_bytes: usize,
    /// Maximum bytes in a physical line, excluding its LF or CRLF terminator.
    pub max_line_bytes: usize,
    /// Limits for coordinate buffers, output allocation, and logical work.
    pub storage: Limits,
}

impl Default for MatrixMarketLimits {
    fn default() -> Self {
        Self {
            max_input_bytes: 64 * 1024 * 1024,
            max_output_bytes: 64 * 1024 * 1024,
            max_line_bytes: 4096,
            storage: Limits::default(),
        }
    }
}

/// A Matrix Market banner category outside the supported exact subset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatrixMarketFeature {
    /// An object other than a matrix.
    Object,
    /// A format other than coordinate (e.g. array).
    Format,
    /// A field other than integer or pattern (e.g. real or complex).
    Field,
    /// A symmetry other than general or symmetric (e.g. Hermitian).
    Symmetry,
}

/// A rejected interchange operation. Line numbers are one-based.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum MatrixMarketError {
    /// Input exceeds the configured text byte bound.
    InputTooLong,
    /// Output would exceed the configured text byte bound.
    OutputTooLong,
    /// The physical input or output line exceeds the configured bound.
    LineTooLong { line: usize },
    /// Missing or malformed first-line banner.
    InvalidBanner,
    /// Unsupported exact input feature.
    Unsupported(MatrixMarketFeature),
    /// No dimension/entry-count line followed the banner.
    MissingDimensions,
    /// Dimension line does not have three nonnegative machine-size integers.
    InvalidDimensions { line: usize },
    /// A symmetric matrix must be square.
    SymmetricNotSquare { line: usize },
    /// Malformed coordinate record or an index that does not fit usize.
    InvalidRecord { line: usize },
    /// The indicated one-based row or column is outside the dimensions.
    IndexOutOfRange {
        line: usize,
        row: usize,
        column: usize,
    },
    /// A symmetric input record is above the main diagonal.
    AboveDiagonal { line: usize },
    /// An integer-field value is not a signed decimal integer.
    InvalidInteger { line: usize },
    /// An integer-field decimal value cannot be represented in i64.
    IntegerOverflow { line: usize },
    /// The input ended before the declared number of records.
    TooFewRecords { expected: usize, actual: usize },
    /// A data line followed the declared number of records.
    ExtraRecord { line: usize },
    /// An explicit shape, storage, allocation or work error.
    Storage(Error),
}

impl From<Error> for MatrixMarketError {
    fn from(error: Error) -> Self {
        Self::Storage(error)
    }
}

impl fmt::Display for MatrixMarketError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Matrix Market error: {self:?}")
    }
}

impl std::error::Error for MatrixMarketError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
struct Format {
    pattern: bool,
    symmetric: bool,
}

impl Format {
    fn parse(line: &str) -> Result<Self, MatrixMarketError> {
        let mut words = line.split_ascii_whitespace();
        let (Some(banner), Some(object), Some(format), Some(field), Some(symmetry), None) = (
            words.next(),
            words.next(),
            words.next(),
            words.next(),
            words.next(),
            words.next(),
        ) else {
            return Err(MatrixMarketError::InvalidBanner);
        };
        if !banner.eq_ignore_ascii_case("%%MatrixMarket") {
            return Err(MatrixMarketError::InvalidBanner);
        }
        let unsupported = |feature| Err(MatrixMarketError::Unsupported(feature));
        if !object.eq_ignore_ascii_case("matrix") {
            return unsupported(MatrixMarketFeature::Object);
        }
        if !format.eq_ignore_ascii_case("coordinate") {
            return unsupported(MatrixMarketFeature::Format);
        }
        let pattern = field.eq_ignore_ascii_case("pattern");
        if !pattern && !field.eq_ignore_ascii_case("integer") {
            return unsupported(MatrixMarketFeature::Field);
        }
        let symmetric = symmetry.eq_ignore_ascii_case("symmetric");
        if !symmetric && !symmetry.eq_ignore_ascii_case("general") {
            return unsupported(MatrixMarketFeature::Symmetry);
        }
        Ok(Self { pattern, symmetric })
    }
}

fn line_limit(line: usize, bytes: usize, max: usize) -> Result<(), MatrixMarketError> {
    if bytes > max {
        return Err(MatrixMarketError::LineTooLong { line });
    }
    Ok(())
}

fn next_content<'a>(
    lines: &mut Enumerate<Lines<'a>>,
    max_line: usize,
) -> Result<Option<(usize, &'a str)>, MatrixMarketError> {
    for (index, line) in lines {
        let number = index + 1;
        line_limit(number, line.len(), max_line)?;
        let line = line.trim_ascii();
        if !line.is_empty() && !line.starts_with('%') {
            return Ok(Some((number, line)));
        }
    }
    Ok(None)
}

fn three_usizes(line: &str) -> Option<[usize; 3]> {
    let mut words = line.split_ascii_whitespace();
    let result = [
        words.next()?.parse().ok()?,
        words.next()?.parse().ok()?,
        words.next()?.parse().ok()?,
    ];
    words.next().is_none().then_some(result)
}

#[derive(Clone, Copy)]
struct Records {
    format: Format,
    rows: usize,
    cols: usize,
    count: usize,
    max_line: usize,
}

impl Records {
    fn visit(
        self,
        mut lines: Enumerate<Lines<'_>>,
        mut accept: impl FnMut((usize, i64)) -> Result<(), MatrixMarketError>,
    ) -> Result<(), MatrixMarketError> {
        for actual in 0..self.count {
            let Some((line, text)) = next_content(&mut lines, self.max_line)? else {
                return Err(MatrixMarketError::TooFewRecords {
                    expected: self.count,
                    actual,
                });
            };
            let mut words = text.split_ascii_whitespace();
            let invalid = || MatrixMarketError::InvalidRecord { line };
            let row = words
                .next()
                .and_then(|v| v.parse().ok())
                .ok_or_else(invalid)?;
            let column = words
                .next()
                .and_then(|v| v.parse().ok())
                .ok_or_else(invalid)?;
            if row == 0 || column == 0 || row > self.rows || column > self.cols {
                return Err(MatrixMarketError::IndexOutOfRange { line, row, column });
            }
            if self.format.symmetric && row < column {
                return Err(MatrixMarketError::AboveDiagonal { line });
            }
            let value = if self.format.pattern {
                1
            } else {
                words
                    .next()
                    .ok_or_else(invalid)?
                    .parse::<i64>()
                    .map_err(|error| match error.kind() {
                        IntErrorKind::PosOverflow | IntErrorKind::NegOverflow => {
                            MatrixMarketError::IntegerOverflow { line }
                        }
                        _ => MatrixMarketError::InvalidInteger { line },
                    })?
            };
            if words.next().is_some() {
                return Err(invalid());
            }
            // The shape volume is already checked, as are both one-based indices.
            accept(((row - 1) * self.cols + column - 1, value))?;
            if self.format.symmetric && row != column {
                accept(((column - 1) * self.cols + row - 1, value))?;
            }
        }
        if let Some((line, _)) = next_content(&mut lines, self.max_line)? {
            return Err(MatrixMarketError::ExtraRecord { line });
        }
        Ok(())
    }
}

fn parse(
    input: &str,
    limits: MatrixMarketLimits,
    budget: &mut Budget,
) -> Result<SparseTensor, MatrixMarketError> {
    if input.len() > limits.max_input_bytes {
        return Err(MatrixMarketError::InputTooLong);
    }
    budget.work(input.len())?;
    let mut lines = input.lines().enumerate();
    let (_, banner) = lines.next().ok_or(MatrixMarketError::InvalidBanner)?;
    line_limit(1, banner.len(), limits.max_line_bytes)?;
    let format = Format::parse(banner)?;
    let (line, dimensions) = next_content(&mut lines, limits.max_line_bytes)?
        .ok_or(MatrixMarketError::MissingDimensions)?;
    let [rows, cols, count] =
        three_usizes(dimensions).ok_or(MatrixMarketError::InvalidDimensions { line })?;
    if format.symmetric && rows != cols {
        return Err(MatrixMarketError::SymmetricNotSquare { line });
    }
    let shape = Shape::checked(&[rows, cols], budget)?;
    budget.entries(count)?;
    let records = Records {
        format,
        rows,
        cols,
        count,
        max_line: limits.max_line_bytes,
    };

    // Validate before allocating the declared record buffer. Count actual
    // mirrored entries, so a diagonal-only file is not charged twice per row.
    let mut expanded = 0_usize;
    records.visit(lines.clone(), |_| {
        expanded = expanded
            .checked_add(1)
            .ok_or(Error::LimitExceeded(Resource::Entries))?;
        budget.entries(expanded)?;
        Ok(())
    })?;
    budget.work(input.len())?;
    budget.loop_work(expanded, 2)?;
    budget.sort_work(expanded)?;
    let mut entries = budget.reserve(expanded)?;
    records.visit(lines, |entry| {
        entries.push(entry);
        Ok(())
    })?;
    entries.sort_unstable_by_key(|entry| entry.0);
    for pair in entries.windows(2) {
        if pair[0].0 == pair[1].0 {
            return Err(Error::DuplicateCoordinate(pair[0].0).into());
        }
    }
    entries.retain(|entry| entry.1 != 0);
    Ok(SparseTensor::from_sorted_entries(shape, entries, budget)?)
}

/// Read an integer or pattern coordinate file into a zero-based sparse matrix.
///
/// Accepts general and lower-triangle symmetric data, expanding off-diagonal
/// symmetric entries. Pattern positions are integer ones. Duplicate positions
/// are rejected (even explicit zeros); otherwise zero values are omitted.
/// Full-line percent comments and blank lines are allowed after the banner.
///
/// No filesystem or network I/O is performed. As in other explicit APIs,
/// dimensions are positive and their product must fit usize. Matrix import
/// charges the canonical sparse buffer and its matrix copy to one storage budget.
///
/// # Errors
/// Returns a typed format, integer, index, dimension, or resource error;
/// a failed import never returns partial data.
pub fn read_matrix_market(
    input: &str,
    limits: MatrixMarketLimits,
) -> Result<SparseMatrix, MatrixMarketError> {
    let mut budget = Budget::new(limits.storage);
    Ok(parse(input, limits, &mut budget)?.flatten_budgeted(&[true, false], &mut budget)?)
}

/// Read the same coordinate subset as a rank-two sparse tensor.
///
/// See [read_matrix_market] for format and error behavior. The tensor retains
/// the canonical sparse buffer without allocating a matrix copy.
pub fn read_matrix_market_tensor(
    input: &str,
    limits: MatrixMarketLimits,
) -> Result<SparseTensor, MatrixMarketError> {
    parse(input, limits, &mut Budget::new(limits.storage))
}

fn digits(value: usize) -> usize {
    value.checked_ilog10().map_or(1, |n| n as usize + 1)
}

fn encode(
    rows: usize,
    cols: usize,
    entries: &[(usize, i64)],
    limits: MatrixMarketLimits,
) -> Result<String, MatrixMarketError> {
    let mut budget = Budget::new(limits.storage);
    budget.order(2)?;
    budget.entries(entries.len())?;
    budget.work(entries.len())?;
    let mut size = 0_usize;
    let mut add_line = |index, bytes| -> Result<(), MatrixMarketError> {
        line_limit(index, bytes, limits.max_line_bytes)?;
        size = size
            .checked_add(bytes + 1)
            .filter(|&n| n <= limits.max_output_bytes)
            .ok_or(MatrixMarketError::OutputTooLong)?;
        Ok(())
    };
    add_line(1, BANNER.len())?;
    add_line(2, digits(rows) + digits(cols) + digits(entries.len()) + 2)?;
    for (i, &(offset, value)) in entries.iter().enumerate() {
        let row = offset / cols + 1;
        let col = offset % cols + 1;
        let signed_digits = value
            .unsigned_abs()
            .checked_ilog10()
            .map_or(1, |n| n as usize + 1)
            + usize::from(value < 0);
        add_line(i + 3, digits(row) + digits(col) + signed_digits + 2)?;
    }
    budget.work(size)?;
    if size > limits.storage.max_bytes {
        return Err(Error::LimitExceeded(Resource::Bytes).into());
    }
    let mut out = String::new();
    out.try_reserve_exact(size)
        .map_err(|_| Error::AllocationFailed)?;
    writeln!(&mut out, "{BANNER}").expect("writing to String is infallible");
    writeln!(&mut out, "{rows} {cols} {}", entries.len()).expect("writing to String is infallible");
    for &(offset, value) in entries {
        let row = offset / cols + 1;
        let col = offset % cols + 1;
        writeln!(&mut out, "{row} {col} {value}").expect("writing to String is infallible");
    }
    debug_assert_eq!(size, out.len());
    Ok(out)
}

/// Export a sparse matrix as deterministic integer general coordinate text.
///
/// Writes LF, one-based indices, exact signed integers and row-major order.
/// The complete output byte count is admitted before allocation. The format
/// does not preserve comments, original symmetry compression, or entry order.
///
/// # Errors
/// Returns a typed line, output-size, explicit storage/work, or allocation error.
pub fn write_matrix_market(
    matrix: &SparseMatrix,
    limits: MatrixMarketLimits,
) -> Result<String, MatrixMarketError> {
    let (rows, cols) = matrix.dimensions();
    encode(rows, cols, matrix.entries(), limits)
}

/// Export a rank-two sparse tensor in the same format as [write_matrix_market].
///
/// # Errors
/// Also returns an explicit order mismatch for tensors with other than two axes.
pub fn write_matrix_market_tensor(
    tensor: &SparseTensor,
    limits: MatrixMarketLimits,
) -> Result<String, MatrixMarketError> {
    let dims = tensor.shape().extents();
    let &[rows, cols] = dims else {
        return Err(Error::OrderMismatch {
            expected: 2,
            actual: dims.len(),
        }
        .into());
    };
    encode(rows, cols, tensor.entries(), limits)
}
