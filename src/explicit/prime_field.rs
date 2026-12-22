//! Bounded exact arithmetic and elimination over a caller-selected prime field.

use std::{error, fmt};

use super::storage::Budget;
use super::{DenseMatrix, Error, Limits, MatrixInvariantError, Resource, SparseMatrix};

/// An invalid prime modulus or an undefined scalar field operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrimeFieldError {
    /// The modulus is not a prime (including zero and one).
    NotPrime(u64),
    /// The divisor is zero after reduction into the field.
    ZeroDivisor,
}

impl fmt::Display for PrimeFieldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotPrime(p) => write!(f, "the modulus {p} is not prime"),
            Self::ZeroDivisor => write!(f, "division by zero in the prime field"),
        }
    }
}

impl error::Error for PrimeFieldError {}

/// A prime modulus validated for the full unsigned 64-bit range.
///
/// Scalar operations reduce their inputs and return canonical residues
/// in `0..modulus`. This is not a constant-time API.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct PrimeField(u64);

impl PrimeField {
    /// Validate a caller-selected prime modulus, deterministically.
    ///
    /// Small primes are screened directly. For the other candidates this
    /// uses strong Miller–Rabin checks to the first twelve prime bases.
    /// The least composite passing all twelve is greater than `u64::MAX`,
    /// by [Sorenson and Webster, Theorem 1.1](https://arxiv.org/abs/1509.00864).
    /// Validation has a fixed worst-case work bound because the modulus is u64.
    pub fn new(modulus: u64) -> Result<Self, PrimeFieldError> {
        if is_prime(modulus) {
            Ok(Self(modulus))
        } else {
            Err(PrimeFieldError::NotPrime(modulus))
        }
    }

    /// The validated prime modulus.
    pub const fn modulus(self) -> u64 {
        self.0
    }

    /// Reduce an unsigned integer to the canonical residue.
    pub const fn reduce(self, value: u64) -> u64 {
        value % self.0
    }

    /// Reduce a signed integral coefficient, including `i64::MIN`.
    pub fn reduce_i64(self, value: i64) -> u64 {
        i128::from(value).rem_euclid(i128::from(self.0)) as u64
    }

    /// Add integers in this field.
    pub fn add(self, a: u64, b: u64) -> u64 {
        ((u128::from(a) + u128::from(b)) % u128::from(self.0)) as u64
    }

    /// Subtract integers in this field.
    pub fn subtract(self, a: u64, b: u64) -> u64 {
        self.sub_residues(self.reduce(a), self.reduce(b))
    }

    /// Multiply integers in this field.
    pub fn multiply(self, a: u64, b: u64) -> u64 {
        mul_mod(a, b, self.0)
    }

    /// Return the inverse of a nonzero residue.
    pub fn inverse(self, value: u64) -> Result<u64, PrimeFieldError> {
        let residue = self.reduce(value);
        if residue == 0 {
            Err(PrimeFieldError::ZeroDivisor)
        } else {
            Ok(pow_mod(residue, self.0 - 2, self.0))
        }
    }

    /// Divide two integers in this field.
    pub fn divide(self, numerator: u64, denominator: u64) -> Result<u64, PrimeFieldError> {
        Ok(self.multiply(numerator, self.inverse(denominator)?))
    }

    fn sub_residues(self, a: u64, b: u64) -> u64 {
        if a >= b { a - b } else { self.0 - (b - a) }
    }

    fn pivot_inverse(self, pivot: u64, b: &mut Budget) -> Result<u64, Error> {
        if pivot == 1 {
            return Ok(1);
        }
        let exponent = self.0 - 2;
        let bits = u64::BITS - exponent.leading_zeros();
        // One modular multiplication per set bit and one square for each
        // bit position except the last. Charge this before doing any of it.
        b.work((exponent.count_ones() + bits.saturating_sub(1)) as usize)?;
        Ok(pow_mod(pivot, exponent, self.0))
    }
}

fn mul_mod(a: u64, b: u64, modulus: u64) -> u64 {
    ((u128::from(a) * u128::from(b)) % u128::from(modulus)) as u64
}

fn pow_mod(mut base: u64, mut exponent: u64, modulus: u64) -> u64 {
    let mut out = 1;
    while exponent != 0 {
        if exponent & 1 != 0 {
            out = mul_mod(out, base, modulus);
        }
        exponent >>= 1;
        if exponent != 0 {
            base = mul_mod(base, base, modulus);
        }
    }
    out
}

fn is_prime(n: u64) -> bool {
    const BASES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    if n < 2 {
        return false;
    }
    for p in BASES {
        // checked_rem is available on the supported Rust 1.85.
        if n.checked_rem(p) == Some(0) {
            return n == p;
        }
    }
    let shifts = (n - 1).trailing_zeros();
    let odd = (n - 1) >> shifts;
    'witness: for base in BASES {
        let mut x = pow_mod(base, odd, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..shifts {
            x = mul_mod(x, x, n);
            if x == n - 1 {
                continue 'witness;
            }
        }
        return false;
    }
    true
}

/// A completed linear solve over a checked prime field.
#[derive(Debug, Eq, PartialEq)]
pub enum PrimeLinearSystem {
    /// A particular solution and an ordered basis for homogeneous solutions.
    Consistent(PrimeLinearSolution),
    /// A zero coefficient row has a nonzero reduced RHS.
    Inconsistent {
        /// Exact rank of the coefficient matrix (not of the augmented matrix).
        rank: usize,
    },
}

/// A complete particular solution and kernel basis, in original column order.
///
/// The particular solution sets all free coordinates to zero. Each basis
/// vector has one free coordinate set to one and the other free coordinates
/// set to zero.
#[derive(Debug, Eq, PartialEq)]
pub struct PrimeLinearSolution {
    field: PrimeField,
    particular: Vec<u64>,
    pivot_columns: Vec<usize>,
    free_columns: Vec<usize>,
    basis: Vec<u64>,
}

impl PrimeLinearSolution {
    /// The validated field of the result.
    pub fn field(&self) -> PrimeField {
        self.field
    }
    /// Exact rank of the coefficient matrix.
    pub fn rank(&self) -> usize {
        self.pivot_columns.len()
    }
    /// One solution, with canonical residues in original column order.
    pub fn particular(&self) -> &[u64] {
        &self.particular
    }
    /// Pivot column indices in ascending order.
    pub fn pivot_columns(&self) -> &[usize] {
        &self.pivot_columns
    }
    /// Free column indices in ascending order.
    pub fn free_columns(&self) -> &[usize] {
        &self.free_columns
    }
    /// Kernel vectors in the order of the free columns.
    pub fn kernel_basis(&self) -> impl ExactSizeIterator<Item = &[u64]> + '_ {
        self.basis.chunks_exact(self.particular.len().max(1))
    }
}

/// A complete exact inverse with row-major canonical residues.
#[derive(Debug, Eq, PartialEq)]
pub struct PrimeMatrixInverse {
    field: PrimeField,
    order: usize,
    entries: Vec<u64>,
}

impl PrimeMatrixInverse {
    /// The validated field of the result.
    pub fn field(&self) -> PrimeField {
        self.field
    }
    /// Number of rows and columns.
    pub fn order(&self) -> usize {
        self.order
    }
    /// Canonical inverse entries in row-major order.
    pub fn entries(&self) -> &[u64] {
        &self.entries
    }
    /// One entry at zero-based indices, or none if out of bounds.
    pub fn get(&self, row: usize, column: usize) -> Option<u64> {
        (row < self.order && column < self.order).then(|| self.entries[row * self.order + column])
    }
}

enum Input<'a> {
    Dense(&'a [i64]),
    Sparse(&'a [(usize, i64)]),
}

fn cells(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b)
        .ok_or(Error::LimitExceeded(Resource::Entries))
}

struct Scratch {
    rows: usize,
    columns: usize,
    stride: usize,
    data: Vec<u64>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Mode {
    Rank,
    Determinant,
    Solution,
    Inverse,
}

struct Reduction {
    rank: usize,
    determinant: u64,
    pivots: Vec<usize>,
}

impl Scratch {
    fn new(rows: usize, columns: usize, trailing: usize, b: &mut Budget) -> Result<Self, Error> {
        let stride = columns
            .checked_add(trailing)
            .ok_or(Error::LimitExceeded(Resource::Entries))?;
        let size = cells(rows, stride)?;
        b.entries(size)?;
        b.work(size)?;
        Ok(Self {
            rows,
            columns,
            stride,
            data: b.zeros(size)?,
        })
    }

    fn load(&mut self, input: Input<'_>, field: PrimeField, b: &mut Budget) -> Result<(), Error> {
        match input {
            Input::Dense(entries) => {
                b.work(entries.len())?;
                if self.columns != 0 {
                    for (dst, src) in self
                        .data
                        .chunks_exact_mut(self.stride)
                        .zip(entries.chunks_exact(self.columns))
                    {
                        for (out, &value) in dst[..self.columns].iter_mut().zip(src) {
                            *out = field.reduce_i64(value);
                        }
                    }
                }
            }
            Input::Sparse(entries) => {
                b.entries(entries.len())?;
                b.work(entries.len())?;
                for &(flat, value) in entries {
                    self.data[(flat / self.columns) * self.stride + flat % self.columns] =
                        field.reduce_i64(value);
                }
            }
        }
        Ok(())
    }

    fn reduce(
        &mut self,
        field: PrimeField,
        mode: Mode,
        b: &mut Budget,
    ) -> Result<Reduction, Error> {
        let mut out = Reduction {
            rank: 0,
            determinant: 1,
            pivots: Vec::new(),
        };
        if mode == Mode::Solution {
            out.pivots = b.reserve(self.rows.min(self.columns))?;
        }
        for col in 0..self.columns {
            let rank = out.rank;
            if rank == self.rows {
                break;
            }
            b.work(self.rows - rank)?;
            let Some(p) = (rank..self.rows).find(|&r| self.data[r * self.stride + col] != 0) else {
                // In a square, a missing pivot already proves singularity.
                if matches!(mode, Mode::Determinant | Mode::Inverse) {
                    break;
                }
                continue;
            };
            let start = rank * self.stride;
            let width = self.stride - col;
            if p != rank {
                b.work(width)?;
                // Earlier pivot columns and earlier skipped columns are zero
                // in these active rows, so only swap the trailing portion.
                for j in col..self.stride {
                    self.data.swap(start + j, p * self.stride + j);
                }
                if mode == Mode::Determinant {
                    b.work(1)?;
                    out.determinant = field.sub_residues(0, out.determinant);
                }
            }
            let pivot = self.data[start + col];
            if mode == Mode::Determinant {
                b.work(1)?;
                out.determinant = field.multiply(out.determinant, pivot);
            }
            if pivot != 1 {
                let inv = field.pivot_inverse(pivot, b)?;
                b.work(width)?;
                for value in &mut self.data[start + col..start + self.stride] {
                    *value = field.multiply(*value, inv);
                }
            }

            let first = if matches!(mode, Mode::Solution | Mode::Inverse) {
                0
            } else {
                rank + 1
            };
            b.work(self.rows - first)?;
            for row in first..self.rows {
                let at = row * self.stride;
                let factor = self.data[at + col];
                if row == rank || factor == 0 {
                    continue;
                }
                b.loop_work(width, 2)?;
                self.data[at + col] = 0;
                for j in col + 1..self.stride {
                    let scaled = field.multiply(factor, self.data[start + j]);
                    self.data[at + j] = field.sub_residues(self.data[at + j], scaled);
                }
            }
            out.rank += 1;
            if mode == Mode::Solution {
                out.pivots.push(col);
            }
        }
        Ok(out)
    }
}

// Internal canonical-residue entry points. Keeping the same echelon kernel
// prevents the tensor-train factorization and prime matrix APIs from
// disagreeing about pivots. These helpers are intentionally not general
// field-valued tensor storage.
pub(super) struct ResidueRankFactor {
    pub(super) rank: usize,
    pub(super) columns: Vec<u64>,
    pub(super) coordinates: Vec<u64>,
}

pub(super) fn factor_residue_rows(
    rows: usize,
    cols: usize,
    residues: &[u64],
    field: PrimeField,
    b: &mut Budget,
) -> Result<ResidueRankFactor, Error> {
    let count = cells(rows, cols)?;
    b.entries(count)?;
    debug_assert_eq!(count, residues.len());
    b.work(count)?;
    let mut scratch = Scratch {
        rows,
        columns: cols,
        stride: cols,
        data: b.copy(residues)?,
    };
    let reduced = scratch.reduce(field, Mode::Solution, b)?;
    if reduced.rank == 0 {
        // A zero matrix needs no vector-space rank, but network bonds are
        // positive. The scratch matrix is all zero and both extents are >0.
        b.work(rows)?;
        scratch.data.truncate(cols);
        return Ok(ResidueRankFactor {
            rank: 1,
            columns: b.zeros(rows)?,
            coordinates: scratch.data,
        });
    }

    // Row operations preserve column relations. Each pivot column of the
    // reduced matrix is a unit column, so the first rank reduced rows are
    // the coordinates in the original matrix's selected pivot columns.
    let count = cells(rows, reduced.rank)?;
    b.entries(count)?;
    b.work(count)?;
    let mut columns = b.reserve(count)?;
    for row in residues.chunks_exact(cols) {
        for &pivot in &reduced.pivots {
            columns.push(row[pivot]);
        }
    }
    scratch.data.truncate(cells(reduced.rank, cols)?);
    Ok(ResidueRankFactor {
        rank: reduced.rank,
        columns,
        coordinates: scratch.data,
    })
}

pub(super) fn rank_residue_rows(
    rows: usize,
    columns: usize,
    data: Vec<u64>,
    field: PrimeField,
    b: &mut Budget,
) -> Result<usize, Error> {
    let count = cells(rows, columns)?;
    b.entries(count)?;
    debug_assert_eq!(count, data.len());
    let mut scratch = Scratch {
        rows,
        columns,
        stride: columns,
        data,
    };
    Ok(scratch.reduce(field, Mode::Rank, b)?.rank)
}

fn rank(
    (rows, columns): (usize, usize),
    input: Input<'_>,
    field: PrimeField,
    limits: Limits,
) -> Result<usize, Error> {
    let mut b = Budget::new(limits);
    b.order(2)?;
    match input {
        Input::Dense(_) => {
            let mut a = Scratch::new(rows, columns, 0, &mut b)?;
            a.load(input, field, &mut b)?;
            Ok(a.reduce(field, Mode::Rank, &mut b)?.rank)
        }
        Input::Sparse(entries) => sparse_rank(columns, entries, field, &mut b),
    }
}

fn sparse_rank(
    columns: usize,
    entries: &[(usize, i64)],
    field: PrimeField,
    b: &mut Budget,
) -> Result<usize, Error> {
    b.entries(entries.len())?;
    b.work(entries.len())?;
    let live = entries
        .iter()
        .filter(|&&(_, v)| field.reduce_i64(v) != 0)
        .count();
    if live == 0 {
        return Ok(0);
    }
    b.loop_work(entries.len(), 3)?;
    let mut rr = b.reserve(live)?;
    let mut cc = b.reserve(live)?;
    for &(i, value) in entries {
        if field.reduce_i64(value) != 0 {
            rr.push(i / columns);
            cc.push(i % columns);
        }
    }
    // COO offsets are sorted, hence so are their row identifiers.
    b.loop_work(live, 2)?;
    b.sort_work(live)?;
    rr.dedup();
    cc.sort_unstable();
    cc.dedup();
    // If every live row has only one entry, the live columns have
    // disjoint row supports and are independent. The transpose is symmetric.
    if rr.len() == live || cc.len() == live {
        return Ok(rr.len().min(cc.len()));
    }

    let mut a = Scratch::new(rr.len(), cc.len(), 0, b)?;
    b.loop_work(entries.len(), 3)?;
    b.sort_work(live)?;
    b.sort_work(live)?;
    for &(i, value) in entries {
        let value = field.reduce_i64(value);
        if value != 0 {
            let r = rr
                .binary_search(&(i / columns))
                .expect("collected live row");
            let c = cc
                .binary_search(&(i % columns))
                .expect("collected live column");
            a.data[r * cc.len() + c] = value;
        }
    }
    Ok(a.reduce(field, Mode::Rank, b)?.rank)
}

fn solve(
    (rows, cols): (usize, usize),
    input: Input<'_>,
    rhs: Option<&[i64]>,
    field: PrimeField,
    limits: Limits,
) -> Result<PrimeLinearSystem, Error> {
    if let Some(rhs) = rhs.filter(|rhs| rhs.len() != rows) {
        return Err(Error::EntryCountMismatch {
            expected: rows,
            actual: rhs.len(),
        });
    }

    let mut b = Budget::new(limits);
    b.order(2)?;
    let mut a = Scratch::new(rows, cols, 1, &mut b)?;
    a.load(input, field, &mut b)?;
    if let Some(rhs) = rhs {
        b.work(rows)?;
        for (row, &value) in a.data.chunks_exact_mut(a.stride).zip(rhs) {
            row[cols] = field.reduce_i64(value);
        }
    }
    let reduction = a.reduce(field, Mode::Solution, &mut b)?;
    let rank = reduction.rank;
    b.work(rows - rank)?;
    if (rank..rows).any(|r| a.data[r * a.stride + cols] != 0) {
        return Ok(PrimeLinearSystem::Inconsistent { rank });
    }
    let nullity = cols - rank;
    let basis_size = cells(cols, nullity)?;
    b.entries(cols)?;
    b.entries(basis_size)?;
    b.loop_work(cols, 2)?;
    b.loop_work(basis_size, 2)?;
    let mut particular = b.zeros(cols)?;
    let mut basis = b.zeros(basis_size)?;
    let mut free_columns = b.reserve(nullity)?;
    for (r, &col) in reduction.pivots.iter().enumerate() {
        particular[col] = a.data[r * a.stride + cols];
    }
    let mut pivot_index = 0;
    for col in 0..cols {
        if reduction.pivots.get(pivot_index) == Some(&col) {
            pivot_index += 1;
            continue;
        }
        let start = free_columns.len() * cols;
        free_columns.push(col);
        basis[start + col] = 1;
        for (r, &pivot) in reduction.pivots.iter().enumerate() {
            basis[start + pivot] = field.sub_residues(0, a.data[r * a.stride + col]);
        }
    }
    Ok(PrimeLinearSystem::Consistent(PrimeLinearSolution {
        field,
        particular,
        pivot_columns: reduction.pivots,
        free_columns,
        basis,
    }))
}

fn nullspace(
    dimensions: (usize, usize),
    input: Input<'_>,
    field: PrimeField,
    limits: Limits,
) -> Result<PrimeLinearSolution, Error> {
    match solve(dimensions, input, None, field, limits)? {
        PrimeLinearSystem::Consistent(result) => Ok(result),
        PrimeLinearSystem::Inconsistent { .. } => unreachable!("a zero RHS stays zero"),
    }
}

fn square((rows, columns): (usize, usize)) -> Result<usize, MatrixInvariantError> {
    if rows == columns {
        Ok(rows)
    } else {
        Err(MatrixInvariantError::NotSquare { rows, columns })
    }
}

impl Input<'_> {
    fn proves_singular(&self, n: usize, field: PrimeField, b: &mut Budget) -> Result<bool, Error> {
        let Self::Sparse(entries) = self else {
            return Ok(false);
        };
        b.entries(entries.len())?;
        if entries.len() < n {
            return Ok(true);
        }
        b.work(entries.len())?;
        Ok(entries
            .iter()
            .filter(|&&(_, v)| field.reduce_i64(v) != 0)
            .count()
            < n)
    }
}

fn determinant(
    dimensions: (usize, usize),
    input: Input<'_>,
    field: PrimeField,
    limits: Limits,
) -> Result<u64, MatrixInvariantError> {
    let n = square(dimensions)?;
    let mut b = Budget::new(limits);
    b.order(2)?;
    if input.proves_singular(n, field, &mut b)? {
        return Ok(0);
    }
    let mut a = Scratch::new(n, n, 0, &mut b)?;
    a.load(input, field, &mut b)?;
    let reduction = a.reduce(field, Mode::Determinant, &mut b)?;
    Ok(if reduction.rank == n {
        reduction.determinant
    } else {
        0
    })
}

fn inverse(
    dimensions: (usize, usize),
    input: Input<'_>,
    field: PrimeField,
    limits: Limits,
) -> Result<PrimeMatrixInverse, MatrixInvariantError> {
    let n = square(dimensions)?;
    let mut b = Budget::new(limits);
    b.order(2)?;
    if input.proves_singular(n, field, &mut b)? {
        return Err(MatrixInvariantError::Singular);
    }
    if n == 0 {
        return Ok(PrimeMatrixInverse {
            field,
            order: 0,
            entries: Vec::new(),
        });
    }
    let mut a = Scratch::new(n, n, n, &mut b)?;
    a.load(input, field, &mut b)?;
    b.work(n)?;
    for (i, row) in a.data.chunks_exact_mut(a.stride).enumerate() {
        row[n + i] = 1;
    }
    if a.reduce(field, Mode::Inverse, &mut b)?.rank != n {
        return Err(MatrixInvariantError::Singular);
    }
    let count = cells(n, n)?;
    b.entries(count)?;
    b.work(count)?;
    let mut entries = b.reserve(count)?;
    for row in a.data.chunks_exact(a.stride) {
        entries.extend_from_slice(&row[n..]);
    }
    Ok(PrimeMatrixInverse {
        field,
        order: n,
        entries,
    })
}

impl DenseMatrix {
    /// Exact rank over a caller-validated prime field.
    ///
    /// For an integral matrix this is a lower bound on its rational rank:
    /// any minor nonzero modulo the prime has nonzero integer determinant.
    /// A smaller modular rank does not determine the rational rank.
    /// Limits charge scratch admission and all elimination, including
    /// the modular multiplications used to invert pivots.
    pub fn rank_prime(&self, field: PrimeField, limits: Limits) -> Result<usize, Error> {
        rank(
            self.dimensions(),
            Input::Dense(self.entries()),
            field,
            limits,
        )
    }

    /// Solve an integral RHS in this prime field with bounded dense scratch.
    /// An inconsistent result is distinct from a work or allocation error.
    pub fn solve_prime(
        &self,
        rhs: &[i64],
        field: PrimeField,
        limits: Limits,
    ) -> Result<PrimeLinearSystem, Error> {
        solve(
            self.dimensions(),
            Input::Dense(self.entries()),
            Some(rhs),
            field,
            limits,
        )
    }

    /// Return a complete homogeneous solution and ordered kernel basis.
    pub fn nullspace_prime(
        &self,
        field: PrimeField,
        limits: Limits,
    ) -> Result<PrimeLinearSolution, Error> {
        nullspace(
            self.dimensions(),
            Input::Dense(self.entries()),
            field,
            limits,
        )
    }

    /// Return the canonical determinant of a square; zero means singular.
    pub fn determinant_prime(
        &self,
        field: PrimeField,
        limits: Limits,
    ) -> Result<u64, MatrixInvariantError> {
        determinant(
            self.dimensions(),
            Input::Dense(self.entries()),
            field,
            limits,
        )
    }

    /// Return the exact inverse of a square or a typed singular/resource error.
    /// One budget covers the whole augmentation and dense inverse output.
    pub fn inverse_prime(
        &self,
        field: PrimeField,
        limits: Limits,
    ) -> Result<PrimeMatrixInverse, MatrixInvariantError> {
        inverse(
            self.dimensions(),
            Input::Dense(self.entries()),
            field,
            limits,
        )
    }
}

impl SparseMatrix {
    /// Exact rank, compacted to rows/columns that survive reduction.
    /// Any required dense scratch is over only the compacted dimensions.
    /// See [DenseMatrix::rank_prime] for the rational-rank lower bound.
    pub fn rank_prime(&self, field: PrimeField, limits: Limits) -> Result<usize, Error> {
        rank(
            self.dimensions(),
            Input::Sparse(self.entries()),
            field,
            limits,
        )
    }

    /// Solve an integral RHS over the validated field using bounded dense scratch.
    pub fn solve_prime(
        &self,
        rhs: &[i64],
        field: PrimeField,
        limits: Limits,
    ) -> Result<PrimeLinearSystem, Error> {
        solve(
            self.dimensions(),
            Input::Sparse(self.entries()),
            Some(rhs),
            field,
            limits,
        )
    }

    /// Return the exact kernel using bounded dense scratch and dense output.
    pub fn nullspace_prime(
        &self,
        field: PrimeField,
        limits: Limits,
    ) -> Result<PrimeLinearSolution, Error> {
        nullspace(
            self.dimensions(),
            Input::Sparse(self.entries()),
            field,
            limits,
        )
    }

    /// Return the exact determinant using bounded dense scratch unless a
    /// small count of surviving entries already proves singularity.
    pub fn determinant_prime(
        &self,
        field: PrimeField,
        limits: Limits,
    ) -> Result<u64, MatrixInvariantError> {
        determinant(
            self.dimensions(),
            Input::Sparse(self.entries()),
            field,
            limits,
        )
    }

    /// Return the exact inverse with bounded dense scratch and dense output.
    pub fn inverse_prime(
        &self,
        field: PrimeField,
        limits: Limits,
    ) -> Result<PrimeMatrixInverse, MatrixInvariantError> {
        inverse(
            self.dimensions(),
            Input::Sparse(self.entries()),
            field,
            limits,
        )
    }
}
