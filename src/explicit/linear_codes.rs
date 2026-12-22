//! Implicit indicator tensors of prime-alphabet linear codes.
//!
//! The alphabet field controls the code. A tensor entry is the ordinary
//! coefficient zero or one; cut rank does not depend on the coefficient field.

mod trellis;

pub use trellis::{
    LinearCodeTransition, LinearCodeTrellis, LinearCodeTrellisLimits, LinearCodeTrellisNetwork,
    LinearCodeTrellisProfile,
};

use std::fmt;

use super::{Error as TensorError, Limits, PrimeField, PrimeFieldError, Resource, storage::Budget};

/// Admission limits for checked generator matrices.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinearCodeLimits {
    pub max_coordinates: usize,
    pub max_generator_rows: usize,
    /// Entry, work and bytes limits for the copied matrix and row reduction.
    pub storage: Limits,
}

impl Default for LinearCodeLimits {
    fn default() -> Self {
        Self {
            max_coordinates: 4096,
            max_generator_rows: 4096,
            storage: Limits::default(),
        }
    }
}

/// A checked code, cut, word, or trellis operation did not complete.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum LinearCodeError {
    EmptyCoordinates,
    CoordinateLimit {
        count: usize,
        limit: usize,
    },
    GeneratorRowLimit {
        count: usize,
        limit: usize,
    },
    GeneratorLength {
        row: usize,
        expected: usize,
        actual: usize,
    },
    GeneratorResidue {
        row: usize,
        coordinate: usize,
        value: u64,
        modulus: u64,
    },
    CoordinateCount {
        expected: usize,
        actual: usize,
    },
    WordResidue {
        coordinate: usize,
        value: u64,
        modulus: u64,
    },
    CoordinateOutOfRange {
        position: usize,
        coordinate: usize,
    },
    DuplicateCoordinate {
        coordinate: usize,
    },
    StateLimit {
        boundary: usize,
        required: CodePrimePower,
        limit: usize,
    },
    TotalStateLimit {
        limit: usize,
    },
    TransitionLimit {
        position: usize,
        required: CodePrimePower,
        remaining: usize,
    },
    Storage(TensorError),
    Field(PrimeFieldError),
}

impl From<TensorError> for LinearCodeError {
    fn from(error: TensorError) -> Self {
        Self::Storage(error)
    }
}

impl From<PrimeFieldError> for LinearCodeError {
    fn from(error: PrimeFieldError) -> Self {
        Self::Field(error)
    }
}

impl fmt::Display for LinearCodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(error) => write!(f, "linear-code storage: {error}"),
            Self::Field(error) => write!(f, "linear-code alphabet: {error}"),
            _ => write!(f, "linear code: {self:?}"),
        }
    }
}

impl std::error::Error for LinearCodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            Self::Field(error) => Some(error),
            _ => None,
        }
    }
}

/// An exact power of the code alphabet prime, without expanding it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CodePrimePower {
    prime: u64,
    exponent: usize,
}

impl CodePrimePower {
    /// The validated prime alphabet cardinality.
    pub const fn prime(self) -> u64 {
        self.prime
    }

    /// The nonnegative exponent.
    pub const fn exponent(self) -> usize {
        self.exponent
    }

    /// Recover the value only if it fits u128; the factor remains exact.
    pub fn checked_value(self) -> Option<u128> {
        u128::from(self.prime).checked_pow(u32::try_from(self.exponent).ok()?)
    }

    fn bounded_count(self, limit: usize) -> Option<usize> {
        self.checked_value()
            .and_then(|value| usize::try_from(value).ok())
            .filter(|&value| value <= limit)
    }
}

/// Exact indicator flattening rank and the two projected code dimensions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinearCodeCut {
    pub left_dimension: usize,
    pub right_dimension: usize,
    pub rank: CodePrimePower,
}

/// A reusable row-space representation of a linear code.
///
/// The generator is reduced to independent echelon rows, never codewords.
#[derive(Debug, Eq, PartialEq)]
pub struct LinearCode {
    field: PrimeField,
    coordinates: usize,
    dimension: usize,
    basis: Vec<u64>,
}

impl LinearCode {
    /// Check canonical generator residues and compute an independent basis.
    ///
    /// The shape is one column per coordinate and one row per supplied
    /// generator. Redundant rows, zero rows, or no rows are allowed. A
    /// positive coordinate count is required. No coefficient-field choice is
    /// made for the resulting indicator tensor.
    ///
    /// # Errors
    /// Rejects inconsistent lengths, noncanonical field elements, and
    /// exhausted size, work, or allocation limits.
    pub fn from_generator(
        field: PrimeField,
        coordinates: usize,
        rows: &[&[u64]],
        limits: LinearCodeLimits,
    ) -> Result<Self, LinearCodeError> {
        if coordinates == 0 {
            return Err(LinearCodeError::EmptyCoordinates);
        }
        if coordinates > limits.max_coordinates {
            return Err(LinearCodeError::CoordinateLimit {
                count: coordinates,
                limit: limits.max_coordinates,
            });
        }
        if rows.len() > limits.max_generator_rows {
            return Err(LinearCodeError::GeneratorRowLimit {
                count: rows.len(),
                limit: limits.max_generator_rows,
            });
        }
        let mut budget = Budget::new(limits.storage);
        budget.work(rows.len())?;
        for (row, entries) in rows.iter().enumerate() {
            if entries.len() != coordinates {
                return Err(LinearCodeError::GeneratorLength {
                    row,
                    expected: coordinates,
                    actual: entries.len(),
                });
            }
        }
        let cells = matrix_cells(rows.len(), coordinates)?;
        budget.entries(cells)?;
        budget.work(cells)?;
        let mut basis = budget.reserve(cells)?;
        for (row, entries) in rows.iter().enumerate() {
            for (coordinate, &value) in entries.iter().enumerate() {
                if value >= field.modulus() {
                    return Err(LinearCodeError::GeneratorResidue {
                        row,
                        coordinate,
                        value,
                        modulus: field.modulus(),
                    });
                }
                basis.push(value);
            }
        }
        let dimension = echelon(&mut basis, rows.len(), coordinates, field, &mut budget)?;
        basis.truncate(dimension * coordinates);
        Ok(Self {
            field,
            coordinates,
            dimension,
            basis,
        })
    }

    /// The alphabet, not an indicator coefficient field.
    pub const fn alphabet_field(&self) -> PrimeField {
        self.field
    }

    /// Number of original coordinates.
    pub const fn coordinate_count(&self) -> usize {
        self.coordinates
    }

    /// The row-space dimension over the alphabet field.
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Exact number of nonzero indicator entries, including the zero word.
    pub const fn support_size(&self) -> CodePrimePower {
        self.power(self.dimension)
    }

    const fn power(&self, exponent: usize) -> CodePrimePower {
        CodePrimePower {
            prime: self.field.modulus(),
            exponent,
        }
    }

    /// Compute the indicator rank across an arbitrary cut without expanding it.
    ///
    /// True mask entries select the left coordinates. The exponent is
    /// rank(G_left) + rank(G_right) - rank(G), with ranks over the alphabet.
    /// The indicator matrix has this rank over every coefficient field.
    /// Empty and full masks give the rank-one flattening of the nonzero
    /// indicator. See Arithmetic Tensor Geometry Volume I, Proposition 5.2.
    ///
    /// # Errors
    /// Rejects a wrong-length mask or exhausted work, entry, or byte limits.
    pub fn cut_rank(
        &self,
        left: &[bool],
        limits: Limits,
    ) -> Result<LinearCodeCut, LinearCodeError> {
        self.check_coordinates(left.len())?;
        let mut budget = Budget::new(limits);
        budget.work(left.len())?;
        let left_count = left.iter().filter(|&&included| included).count();
        let right_count = self.coordinates - left_count;
        let left_dimension = self.projected_rank(left, true, left_count, &mut budget)?;
        let right_dimension = self.projected_rank(left, false, right_count, &mut budget)?;
        let exponent = left_dimension
            .checked_add(right_dimension)
            .and_then(|sum| sum.checked_sub(self.dimension))
            .ok_or(TensorError::ArithmeticOverflow)?;
        Ok(LinearCodeCut {
            left_dimension,
            right_dimension,
            rank: self.power(exponent),
        })
    }

    fn projected_rank(
        &self,
        mask: &[bool],
        selected: bool,
        width: usize,
        budget: &mut Budget,
    ) -> Result<usize, LinearCodeError> {
        if width == 0 || self.dimension == 0 {
            return Ok(0);
        }
        let cells = matrix_cells(self.dimension, width)?;
        budget.entries(cells)?;
        budget.work(self.basis.len())?;
        let mut subset = budget.reserve(cells)?;
        for row in self.basis.chunks_exact(self.coordinates) {
            subset.extend(
                row.iter()
                    .zip(mask)
                    .filter_map(|(&value, &in_left)| (in_left == selected).then_some(value)),
            );
        }
        echelon(&mut subset, self.dimension, width, self.field, budget)
    }

    /// Check whether an exact word is in the code, without finding nearby words.
    ///
    /// # Errors
    /// Rejects a wrong length, a noncanonical symbol, or exhausted limits.
    pub fn contains_word(&self, word: &[u64], limits: Limits) -> Result<bool, LinearCodeError> {
        let mut budget = Budget::new(limits);
        self.check_word(word, &mut budget)?;
        budget.entries(word.len())?;
        budget.work(word.len())?;
        let mut residual = budget.copy(word)?;
        for row in self.basis.chunks_exact(self.coordinates) {
            budget.loop_work(row.len(), 3)?;
            // Echelon pivots have value one.
            let pivot = row
                .iter()
                .position(|&value| value != 0)
                .expect("independent basis row");
            let coefficient = residual[pivot];
            for (entry, &value) in residual[pivot..].iter_mut().zip(&row[pivot..]) {
                *entry = self
                    .field
                    .subtract(*entry, self.field.multiply(coefficient, value));
            }
        }
        budget.work(residual.len())?;
        Ok(residual.iter().all(|&value| value == 0))
    }

    fn check_coordinates(&self, actual: usize) -> Result<(), LinearCodeError> {
        if actual != self.coordinates {
            return Err(LinearCodeError::CoordinateCount {
                expected: self.coordinates,
                actual,
            });
        }
        Ok(())
    }

    fn check_word(&self, word: &[u64], budget: &mut Budget) -> Result<(), LinearCodeError> {
        check_word(word, self.coordinates, self.field, budget)
    }
}

fn check_word(
    word: &[u64],
    expected: usize,
    field: PrimeField,
    budget: &mut Budget,
) -> Result<(), LinearCodeError> {
    if word.len() != expected {
        return Err(LinearCodeError::CoordinateCount {
            expected,
            actual: word.len(),
        });
    }
    budget.work(word.len())?;
    for (coordinate, &value) in word.iter().enumerate() {
        if value >= field.modulus() {
            return Err(LinearCodeError::WordResidue {
                coordinate,
                value,
                modulus: field.modulus(),
            });
        }
    }
    Ok(())
}

fn matrix_cells(rows: usize, width: usize) -> Result<usize, TensorError> {
    rows.checked_mul(width)
        .ok_or(TensorError::LimitExceeded(Resource::Entries))
}

fn inverse(value: u64, field: PrimeField, budget: &mut Budget) -> Result<u64, LinearCodeError> {
    // At most two modular products per exponent bit in the existing field.
    budget.work(2 * u64::BITS as usize)?;
    Ok(field.inverse(value)?)
}

fn echelon(
    matrix: &mut [u64],
    rows: usize,
    width: usize,
    field: PrimeField,
    budget: &mut Budget,
) -> Result<usize, LinearCodeError> {
    let mut rank = 0;
    for column in 0..width {
        if rank == rows {
            break;
        }
        budget.work(rows - rank)?;
        let Some(pivot) = (rank..rows).find(|&row| matrix[row * width + column] != 0) else {
            continue;
        };
        let start = rank * width;
        if pivot != rank {
            budget.work(width - column)?;
            for offset in column..width {
                matrix.swap(start + offset, pivot * width + offset);
            }
        }
        let reciprocal = inverse(matrix[start + column], field, budget)?;
        budget.work(width - column)?;
        for value in &mut matrix[start + column..start + width] {
            *value = field.multiply(*value, reciprocal);
        }
        budget.work(rows - rank - 1)?;
        for row in rank + 1..rows {
            let at = row * width;
            let coefficient = matrix[at + column];
            if coefficient == 0 {
                continue;
            }
            budget.loop_work(width - column, 2)?;
            for offset in column..width {
                matrix[at + offset] = field.subtract(
                    matrix[at + offset],
                    field.multiply(coefficient, matrix[start + offset]),
                );
            }
        }
        rank += 1;
    }
    Ok(rank)
}
