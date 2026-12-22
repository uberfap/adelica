use super::rank::Field;
use super::storage::{Budget, DenseMatrix, Error, Limits, Resource, SparseMatrix};

/// An exact coefficient in a solution vector.
///
/// Rational values are reduced with positive denominator. In F2 and F3,
/// the denominator is one and the numerator is a canonical nonnegative residue.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinearValue {
    numerator: i128,
    denominator: i128,
}

impl LinearValue {
    const ZERO: Self = Self::integer(0);
    pub(super) const ONE: Self = Self::integer(1);

    const fn integer(numerator: i128) -> Self {
        Self {
            numerator,
            denominator: 1,
        }
    }

    /// Construct a reduced rational coefficient, or return none if its
    /// denominator is zero or negative.
    pub fn from_ratio(numerator: i128, denominator: i128) -> Option<Self> {
        if denominator <= 0 {
            return None;
        }
        let shared = gcd(numerator.unsigned_abs(), denominator as u128) as i128;
        Some(Self {
            numerator: numerator / shared,
            denominator: denominator / shared,
        })
    }

    /// The numerator (the residue for a finite-field coefficient).
    pub const fn numerator(self) -> i128 {
        self.numerator
    }

    /// The positive denominator.
    pub const fn denominator(self) -> i128 {
        self.denominator
    }

    pub(super) fn from_integer(n: i64, modulus: Option<i128>) -> Self {
        let n = i128::from(n);
        Self::integer(modulus.map_or(n, |p| n.rem_euclid(p)))
    }

    fn subtract(self, other: Self) -> Result<Self, Error> {
        self.combine(other, true)
    }

    pub(super) fn add(self, other: Self) -> Result<Self, Error> {
        self.combine(other, false)
    }

    fn combine(self, other: Self, subtract: bool) -> Result<Self, Error> {
        let shared = gcd(self.denominator as u128, other.denominator as u128) as i128;
        let left = self.denominator / shared;
        let right = other.denominator / shared;
        let a = mul(self.numerator, right)?;
        let b = mul(other.numerator, left)?;
        let n = if subtract {
            a.checked_sub(b)
        } else {
            a.checked_add(b)
        }
        .ok_or(Error::ArithmeticOverflow)?;
        let cancel = gcd(n.unsigned_abs(), shared as u128) as i128;
        // Only factors in shared can divide n: both input fractions are reduced.
        Ok(Self {
            numerator: n / cancel,
            denominator: mul(left, other.denominator / cancel)?,
        })
    }

    pub(super) fn multiply(self, other: Self) -> Result<Self, Error> {
        let g = gcd(self.numerator.unsigned_abs(), other.denominator as u128) as i128;
        let h = gcd(other.numerator.unsigned_abs(), self.denominator as u128) as i128;
        Ok(Self {
            numerator: mul(self.numerator / g, other.numerator / h)?,
            denominator: mul(self.denominator / h, other.denominator / g)?,
        })
    }

    fn divide_by_pivot(self, pivot: Self, modulus: Option<i128>) -> Result<Self, Error> {
        if let Some(p) = modulus {
            // The nonzero elements of F2 and F3 are their own inverses.
            return Ok(Self::integer(
                (self.numerator * pivot.numerator).rem_euclid(p),
            ));
        }
        let g = gcd(
            self.numerator.unsigned_abs(),
            pivot.numerator.unsigned_abs(),
        );
        let h = gcd(self.denominator as u128, pivot.denominator as u128) as i128;
        let pivot_n = exact_signed_div(pivot.numerator, g);
        let mut numerator = mul(exact_signed_div(self.numerator, g), pivot.denominator / h)?;
        let pivot_abs = pivot_n.checked_abs().ok_or(Error::ArithmeticOverflow)?;
        if pivot_n < 0 {
            numerator = numerator.checked_neg().ok_or(Error::ArithmeticOverflow)?;
        }
        Ok(Self {
            numerator,
            denominator: mul(self.denominator / h, pivot_abs)?,
        })
    }

    fn subtract_product(
        self,
        factor: Self,
        coefficient: Self,
        modulus: Option<i128>,
    ) -> Result<Self, Error> {
        if let Some(p) = modulus {
            return Ok(Self::integer(
                (self.numerator - factor.numerator * coefficient.numerator).rem_euclid(p),
            ));
        }
        self.subtract(factor.multiply(coefficient)?)
    }

    fn opposite(self, modulus: Option<i128>) -> Result<Self, Error> {
        let n = self
            .numerator
            .checked_neg()
            .ok_or(Error::ArithmeticOverflow)?;
        Ok(Self {
            numerator: modulus.map_or(n, |p| n.rem_euclid(p)),
            denominator: self.denominator,
        })
    }
}

impl Default for LinearValue {
    fn default() -> Self {
        Self::ZERO
    }
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn mul(a: i128, b: i128) -> Result<i128, Error> {
    a.checked_mul(b).ok_or(Error::ArithmeticOverflow)
}

fn exact_signed_div(n: i128, d: u128) -> i128 {
    // gcd may be 2^127 when gcd(0, i128::MIN) or gcd(MIN, MIN).
    if n == 0 {
        0
    } else if d == (1_u128 << 127) {
        -1
    } else {
        n / d as i128
    }
}

/// A consistent exact solution, with canonical free-column choices.
///
/// Setting every free component to zero gives the particular vector. Each
/// kernel vector has one free component equal to one, with all other free
/// components zero. Every solution is the particular vector plus a linear
/// combination of the kernel vectors, in the chosen field.
#[derive(Debug, Eq, PartialEq)]
pub struct LinearSolution {
    field: Field,
    particular: Vec<LinearValue>,
    pivot_columns: Vec<usize>,
    free_columns: Vec<usize>,
    basis: Vec<LinearValue>,
}

impl LinearSolution {
    /// The field in which these coefficients are interpreted.
    pub fn field(&self) -> Field {
        self.field
    }

    /// Number of pivots in the coefficient matrix (not the augmented matrix).
    pub fn rank(&self) -> usize {
        self.pivot_columns.len()
    }

    /// The particular solution, in the original column order.
    pub fn particular(&self) -> &[LinearValue] {
        &self.particular
    }

    /// Pivot columns in increasing order.
    pub fn pivot_columns(&self) -> &[usize] {
        &self.pivot_columns
    }

    /// Free columns in increasing order, one for each kernel basis vector.
    pub fn free_columns(&self) -> &[usize] {
        &self.free_columns
    }

    /// The kernel vectors in the order of the free columns.
    pub fn kernel_basis(&self) -> impl ExactSizeIterator<Item = &[LinearValue]> + '_ {
        self.basis.chunks_exact(self.particular.len().max(1))
    }
}

/// A completed solve, distinguishing inconsistency from resource exhaustion.
#[derive(Debug, Eq, PartialEq)]
pub enum LinearSystem {
    /// The RHS is in the image of the coefficient matrix.
    Consistent(LinearSolution),
    /// A zero coefficient row had a nonzero reduced RHS.
    Inconsistent {
        /// Rank of the coefficient matrix in the selected field.
        rank: usize,
    },
}

enum Input<'a> {
    Dense(&'a [i64]),
    Sparse(&'a [(usize, i64)]),
}

fn cells(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b)
        .ok_or(Error::LimitExceeded(Resource::Entries))
}

// The earlier coefficient columns of active rows are already zero.
// Operate only on the trailing coefficients and every augmented column.
pub(super) fn reduce_pivot(
    a: &mut [LinearValue],
    stride: usize,
    rank: usize,
    col: usize,
    p: usize,
    modulus: Option<i128>,
    budget: &mut Budget,
) -> Result<(), Error> {
    let rows = a.len() / stride;
    let start = rank * stride;
    if p != rank {
        budget.work(stride - col)?;
        for j in col..stride {
            a.swap(start + j, p * stride + j);
        }
    }

    // All earlier columns are zero in non-pivot rows. Normalizing the
    // new pivot and clearing both above and below produces reduced form.
    let pivot = a[start + col];
    budget.work(stride - col)?;
    for value in &mut a[start + col..start + stride] {
        *value = value.divide_by_pivot(pivot, modulus)?;
    }
    budget.work(rows)?;
    for r in 0..rows {
        let at = r * stride;
        let factor = a[at + col];
        if r == rank || factor.numerator == 0 {
            continue;
        }

        budget.loop_work(stride - col, 2)?;
        a[at + col] = LinearValue::ZERO;
        for j in col + 1..stride {
            a[at + j] = a[at + j].subtract_product(factor, a[start + j], modulus)?;
        }
    }
    Ok(())
}

fn solve(
    (rows, cols): (usize, usize),
    input: Input<'_>,
    rhs: Option<&[i64]>,
    field: Field,
    limits: Limits,
) -> Result<LinearSystem, Error> {
    if let Some(rhs) = rhs.filter(|rhs| rhs.len() != rows) {
        return Err(Error::EntryCountMismatch {
            expected: rows,
            actual: rhs.len(),
        });
    }

    let modulus = match field {
        Field::Rational => None,
        Field::F2 => Some(2),
        Field::F3 => Some(3),
    };
    let mut budget = Budget::new(limits);
    budget.order(2)?;
    let stride = cols
        .checked_add(1)
        .ok_or(Error::LimitExceeded(Resource::Entries))?;
    let size = cells(rows, stride)?;
    budget.entries(size)?;
    budget.work(size)?;
    let mut a: Vec<LinearValue> = budget.zeros(size)?;
    match input {
        Input::Dense(entries) => {
            budget.work(entries.len())?;
            if cols != 0 {
                for (out, row) in a.chunks_exact_mut(stride).zip(entries.chunks_exact(cols)) {
                    for (dst, &src) in out[..cols].iter_mut().zip(row) {
                        *dst = LinearValue::from_integer(src, modulus);
                    }
                }
            }
        }
        Input::Sparse(entries) => {
            budget.work(entries.len())?;
            for &(i, value) in entries {
                a[(i / cols) * stride + i % cols] = LinearValue::from_integer(value, modulus);
            }
        }
    }
    if let Some(rhs) = rhs {
        budget.work(rows)?;
        for (row, &value) in a.chunks_exact_mut(stride).zip(rhs) {
            row[cols] = LinearValue::from_integer(value, modulus);
        }
    }

    // Scan coefficient columns left to right. Never pivot on the RHS.
    let mut pivots = budget.reserve(rows.min(cols))?;
    for col in 0..cols {
        let rank = pivots.len();
        if rank == rows {
            break;
        }
        budget.work(rows - rank)?;
        let Some(p) = (rank..rows).find(|&r| a[r * stride + col].numerator != 0) else {
            continue;
        };
        reduce_pivot(&mut a, stride, rank, col, p, modulus, &mut budget)?;
        pivots.push(col);
    }

    let rank = pivots.len();
    budget.work(rows - rank)?;
    if (rank..rows).any(|r| a[r * stride + cols].numerator != 0) {
        return Ok(LinearSystem::Inconsistent { rank });
    }
    let nullity = cols - rank;
    let basis_size = cells(cols, nullity)?;
    budget.entries(cols)?;
    budget.entries(basis_size)?;
    budget.work(cols)?;
    budget.work(basis_size)?;
    let mut particular = budget.zeros(cols)?;
    let mut basis = budget.zeros(basis_size)?;
    let mut free_columns = budget.reserve(nullity)?;
    for (r, &col) in pivots.iter().enumerate() {
        particular[col] = a[r * stride + cols];
    }
    let mut pivot_index = 0;
    for col in 0..cols {
        if pivots.get(pivot_index) == Some(&col) {
            pivot_index += 1;
            continue;
        }
        let start = free_columns.len() * cols;
        free_columns.push(col);
        basis[start + col] = LinearValue::ONE;
        for (r, &pivot_col) in pivots.iter().enumerate() {
            basis[start + pivot_col] = a[r * stride + col].opposite(modulus)?;
        }
    }

    Ok(LinearSystem::Consistent(LinearSolution {
        field,
        particular,
        pivot_columns: pivots,
        free_columns,
        basis,
    }))
}

impl DenseMatrix {
    /// Solve an integral RHS in the selected field within the given limits.
    ///
    /// The augmented elimination buffer and dense kernel output are bounded
    /// by the entry, byte and work limits. Rational checked i128 intermediate
    /// overflow is reported separately from inconsistency. No rounding,
    /// field substitution, or partial vectors are returned.
    ///
    /// # Errors
    /// Returns an error for an RHS length mismatch or a failed arithmetic,
    /// allocation, or resource bound.
    pub fn solve(&self, rhs: &[i64], field: Field, limits: Limits) -> Result<LinearSystem, Error> {
        solve(
            self.dimensions(),
            Input::Dense(self.entries()),
            Some(rhs),
            field,
            limits,
        )
    }

    /// Compute the exact nullspace without constructing a separate zero RHS.
    ///
    /// The returned particular vector is zero. Limits and errors are as in
    /// [the inhomogeneous solve](Self::solve).
    pub fn nullspace(&self, field: Field, limits: Limits) -> Result<LinearSolution, Error> {
        match solve(
            self.dimensions(),
            Input::Dense(self.entries()),
            None,
            field,
            limits,
        )? {
            LinearSystem::Consistent(solution) => Ok(solution),
            LinearSystem::Inconsistent { .. } => unreachable!("a zero RHS stays zero"),
        }
    }
}

impl SparseMatrix {
    /// Solve an integral RHS exactly within explicit limits.
    ///
    /// This opt-in solve first admits a dense augmented buffer; it is not a
    /// sparse elimination algorithm and does not change the sparse rank path.
    /// See [the dense solve](DenseMatrix::solve) for other guarantees.
    pub fn solve(&self, rhs: &[i64], field: Field, limits: Limits) -> Result<LinearSystem, Error> {
        solve(
            self.dimensions(),
            Input::Sparse(self.entries()),
            Some(rhs),
            field,
            limits,
        )
    }

    /// Compute a kernel basis by bounded dense elimination of sparse input.
    ///
    /// The returned particular vector is zero. See [the dense solve](DenseMatrix::solve)
    /// for limits and error behavior.
    pub fn nullspace(&self, field: Field, limits: Limits) -> Result<LinearSolution, Error> {
        match solve(
            self.dimensions(),
            Input::Sparse(self.entries()),
            None,
            field,
            limits,
        )? {
            LinearSystem::Consistent(solution) => Ok(solution),
            LinearSystem::Inconsistent { .. } => unreachable!("a zero RHS stays zero"),
        }
    }
}
