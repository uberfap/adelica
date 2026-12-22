//! Checked exact determinants and inverses for explicit integer matrices.

use std::{error, fmt};

use super::linear_solve::reduce_pivot;
use super::storage::Budget;
use super::{DenseMatrix, Error, Field, Limits, LinearValue, Resource, SparseMatrix};

/// An exact matrix operation did not return a result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatrixInvariantError {
    /// Determinant and inverse require equal dimensions.
    NotSquare {
        /// Number of matrix rows.
        rows: usize,
        /// Number of matrix columns.
        columns: usize,
    },
    /// The matrix has no inverse in the selected field.
    Singular,
    /// Arithmetic, allocation or a resource bound failed. No partial result is returned.
    Explicit(Error),
}

impl fmt::Display for MatrixInvariantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotSquare { rows, columns } => {
                write!(f, "a square matrix is required, got {rows} × {columns}")
            }
            Self::Singular => write!(f, "the matrix is singular in the selected field"),
            Self::Explicit(err) => err.fmt(f),
        }
    }
}

impl error::Error for MatrixInvariantError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Explicit(error) => Some(error),
            _ => None,
        }
    }
}

impl From<Error> for MatrixInvariantError {
    fn from(error: Error) -> Self {
        Self::Explicit(error)
    }
}

/// A complete square inverse in its original row and column order.
///
/// Values are reduced rationals with positive denominator or canonical
/// residues with denominator one, according to [Self::field].
#[derive(Debug, Eq, PartialEq)]
pub struct MatrixInverse {
    order: usize,
    field: Field,
    entries: Vec<LinearValue>,
}

impl MatrixInverse {
    /// Number of rows and columns.
    pub fn order(&self) -> usize {
        self.order
    }

    /// The field over which the inverse was computed.
    pub fn field(&self) -> Field {
        self.field
    }

    /// Exact row-major coefficients.
    pub fn entries(&self) -> &[LinearValue] {
        &self.entries
    }

    /// The exact entry at a zero-based row and column, or no entry if out of bounds.
    pub fn get(&self, row: usize, column: usize) -> Option<LinearValue> {
        (row < self.order && column < self.order).then(|| self.entries[row * self.order + column])
    }
}

enum Input<'a> {
    Dense(&'a [i64]),
    Sparse(&'a [(usize, i64)]),
}

fn square((rows, columns): (usize, usize)) -> Result<usize, MatrixInvariantError> {
    if rows == columns {
        Ok(rows)
    } else {
        Err(MatrixInvariantError::NotSquare { rows, columns })
    }
}

fn cells(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b)
        .ok_or(Error::LimitExceeded(Resource::Entries))
}

fn modulus(field: Field) -> Option<i128> {
    match field {
        Field::Rational => None,
        Field::F2 => Some(2),
        Field::F3 => Some(3),
    }
}

impl Input<'_> {
    fn proves_singular(
        &self,
        n: usize,
        prime: Option<i128>,
        b: &mut Budget,
    ) -> Result<bool, Error> {
        let Self::Sparse(entries) = self else {
            return Ok(false);
        };
        b.entries(entries.len())?;
        // Rank cannot exceed the number of nonzero entries. In particular
        // reject provably singular large COO shapes before dense admission.
        if entries.len() < n {
            return Ok(true);
        }
        let Some(p) = prime else { return Ok(false) };
        b.work(entries.len())?;
        Ok(entries
            .iter()
            .filter(|&&(_, v)| i128::from(v).rem_euclid(p) != 0)
            .count()
            < n)
    }

    fn copy<T>(
        self,
        a: &mut [T],
        n: usize,
        stride: usize,
        convert: impl Fn(i64) -> T,
        b: &mut Budget,
    ) -> Result<(), Error> {
        match self {
            Self::Dense(entries) => {
                b.work(entries.len())?;
                for (out, row) in a.chunks_exact_mut(stride).zip(entries.chunks_exact(n)) {
                    for (dst, &src) in out[..n].iter_mut().zip(row) {
                        *dst = convert(src);
                    }
                }
            }
            Self::Sparse(entries) => {
                b.work(entries.len())?;
                for &(i, value) in entries {
                    a[(i / n) * stride + i % n] = convert(value);
                }
            }
        }
        Ok(())
    }
}

fn determinant(
    dimensions: (usize, usize),
    input: Input<'_>,
    field: Field,
    limits: Limits,
) -> Result<i128, MatrixInvariantError> {
    let n = square(dimensions)?;
    let mut budget = Budget::new(limits);
    budget.order(2)?;
    if n == 0 {
        return Ok(1);
    }
    let prime = modulus(field);
    if input.proves_singular(n, prime, &mut budget)? {
        return Ok(0);
    }
    let size = cells(n, n)?;
    budget.entries(size)?;
    budget.work(size)?;
    let mut a = budget.zeros(size)?;
    input.copy(
        &mut a,
        n,
        n,
        |v| {
            let v = i128::from(v);
            prime.map_or(v, |p| v.rem_euclid(p))
        },
        &mut budget,
    )?;

    Ok(match prime {
        Some(p) => modular_determinant(&mut a, n, p, &mut budget)?,
        None => integer_determinant(&mut a, n, &mut budget)?,
    })
}

fn integer_determinant(a: &mut [i128], n: usize, b: &mut Budget) -> Result<i128, Error> {
    let mut previous = 1;
    let mut odd = false;
    for k in 0..n - 1 {
        b.work(n - k)?;
        let Some(pivot_row) = (k..n).find(|&r| a[r * n + k] != 0) else {
            return Ok(0);
        };
        if pivot_row != k {
            b.work(n - k)?;
            for j in k..n {
                a.swap(k * n + j, pivot_row * n + j);
            }
            odd = !odd;
        }
        let pivot = a[k * n + k];
        b.loop_work(n - k - 1, (n - k - 1).saturating_mul(4).saturating_add(1))?;
        for r in k + 1..n {
            let below = a[r * n + k];
            for j in k + 1..n {
                // Sylvester's determinant identity: the difference of these
                // products is divisible by the previous nonzero pivot. Each
                // resulting entry is a minor of the row-permuted input.
                a[r * n + j] = a[r * n + j]
                    .checked_mul(pivot)
                    .and_then(|lhs| {
                        a[k * n + j]
                            .checked_mul(below)
                            .and_then(|rhs| lhs.checked_sub(rhs))
                    })
                    .and_then(|num| num.checked_div(previous))
                    .ok_or(Error::ArithmeticOverflow)?;
            }
            a[r * n + k] = 0;
        }
        previous = pivot;
    }
    let det = a[n * n - 1];
    if odd {
        det.checked_neg().ok_or(Error::ArithmeticOverflow)
    } else {
        Ok(det)
    }
}

fn modular_determinant(a: &mut [i128], n: usize, p: i128, b: &mut Budget) -> Result<i128, Error> {
    let mut det = 1;
    for k in 0..n {
        b.work(n - k)?;
        let Some(pivot_row) = (k..n).find(|&r| a[r * n + k] != 0) else {
            return Ok(0);
        };
        if pivot_row != k {
            b.work(n - k)?;
            for j in k..n {
                a.swap(k * n + j, pivot_row * n + j);
            }
            det = (p - det) % p;
        }
        let pivot = a[k * n + k];
        det = (det * pivot) % p;
        b.work(n - k - 1)?;
        for r in k + 1..n {
            // Every nonzero residue in F2 and F3 is its own inverse.
            let weight = a[r * n + k] * pivot % p;
            if weight == 0 {
                continue;
            }
            b.loop_work(n - k - 1, 3)?;
            for j in k + 1..n {
                a[r * n + j] = (a[r * n + j] - weight * a[k * n + j]).rem_euclid(p);
            }
        }
    }
    Ok(det)
}

fn inverse(
    dimensions: (usize, usize),
    input: Input<'_>,
    field: Field,
    limits: Limits,
) -> Result<MatrixInverse, MatrixInvariantError> {
    let n = square(dimensions)?;
    let mut budget = Budget::new(limits);
    budget.order(2)?;
    if n == 0 {
        return Ok(MatrixInverse {
            order: 0,
            field,
            entries: Vec::new(),
        });
    }

    let prime = modulus(field);
    if input.proves_singular(n, prime, &mut budget)? {
        return Err(MatrixInvariantError::Singular);
    }
    let stride = cells(n, 2)?;
    let size = cells(n, stride)?;
    budget.entries(size)?;
    budget.work(size)?;
    let mut a = budget.zeros(size)?;
    input.copy(
        &mut a,
        n,
        stride,
        |v| LinearValue::from_integer(v, prime),
        &mut budget,
    )?;
    budget.work(n)?;
    for (i, row) in a.chunks_exact_mut(stride).enumerate() {
        row[n + i] = LinearValue::ONE;
    }
    for k in 0..n {
        budget.work(n - k)?;
        let pivot_row = (k..n)
            .find(|&r| a[r * stride + k].numerator() != 0)
            .ok_or(MatrixInvariantError::Singular)?;
        reduce_pivot(&mut a, stride, k, k, pivot_row, prime, &mut budget)?;
    }
    let output_size = cells(n, n)?;
    budget.entries(output_size)?;
    budget.work(output_size)?;
    let mut entries = budget.reserve(output_size)?;
    for row in a.chunks_exact(stride) {
        entries.extend_from_slice(&row[n..]);
    }
    Ok(MatrixInverse {
        order: n,
        field,
        entries,
    })
}

impl DenseMatrix {
    /// Return the exact determinant in the selected field, with determinant 1
    /// for the empty square and determinant 0 for a singular square.
    ///
    /// The result is a signed integer over Q, or a canonical residue over
    /// F2/F3. Checked i128 overflow can occur before the final determinant.
    /// No estimate or change of field substitutes for a budget/arithmetic error.
    pub fn determinant(&self, field: Field, limits: Limits) -> Result<i128, MatrixInvariantError> {
        determinant(
            self.dimensions(),
            Input::Dense(self.entries()),
            field,
            limits,
        )
    }

    /// Return the exact row-major inverse in the selected field.
    ///
    /// One cumulative budget covers the whole augmented elimination, including
    /// all identity columns and the output. The empty square has an empty
    /// inverse. A proven singularity differs from a budget or arithmetic error.
    pub fn inverse(
        &self,
        field: Field,
        limits: Limits,
    ) -> Result<MatrixInverse, MatrixInvariantError> {
        inverse(
            self.dimensions(),
            Input::Dense(self.entries()),
            field,
            limits,
        )
    }
}

impl SparseMatrix {
    /// Compute the exact determinant under the same contract as [DenseMatrix::determinant].
    ///
    /// May require a bounded dense scratch buffer. A nonzero-entry count
    /// strictly below the order proves singularity without densifying.
    pub fn determinant(&self, field: Field, limits: Limits) -> Result<i128, MatrixInvariantError> {
        determinant(
            self.dimensions(),
            Input::Sparse(self.entries()),
            field,
            limits,
        )
    }

    /// Compute the exact inverse under the same contract as [DenseMatrix::inverse].
    ///
    /// Sparse input does not imply a sparse inverse: augmented scratch and
    /// output are dense and admitted under the same cumulative budget.
    pub fn inverse(
        &self,
        field: Field,
        limits: Limits,
    ) -> Result<MatrixInverse, MatrixInvariantError> {
        inverse(
            self.dimensions(),
            Input::Sparse(self.entries()),
            field,
            limits,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_square_has_determinant_one_and_empty_inverse() {
        // Checked positive tensor extents do not currently expose a public
        // 0 × 0 matrix constructor, so exercise the checked core directly.
        for field in [Field::Rational, Field::F2, Field::F3] {
            let limits = Limits {
                max_entries: 0,
                max_bytes: 0,
                max_work: 0,
                ..Limits::default()
            };
            assert_eq!(determinant((0, 0), Input::Dense(&[]), field, limits), Ok(1));
            let x = inverse((0, 0), Input::Sparse(&[]), field, limits).unwrap();
            assert_eq!(x.order(), 0);
            assert_eq!(x.field(), field);
            assert!(x.entries().is_empty());
            assert_eq!(x.get(0, 0), None);
        }
    }
}
