use super::storage::{Budget, DenseMatrix, Error, Limits, Resource, SparseMatrix};

/// The field used for exact matrix elimination.
///
/// Explicit tensor storage always contains signed integers. A finite-field
/// rank reduces those integers modulo the field characteristic, and need
/// not equal the rank over the rationals.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Field {
    /// Rank over the rationals. Checked i128 intermediates can overflow.
    Rational,
    /// Rank modulo 2, using packed binary rows.
    F2,
    /// Rank modulo 3.
    F3,
}

impl Field {
    fn is_zero(self, value: i64) -> bool {
        match self {
            Self::Rational => value == 0,
            Self::F2 => value & 1 == 0,
            Self::F3 => value.rem_euclid(3) == 0,
        }
    }
}

impl DenseMatrix {
    /// Compute the exact rank over the selected field within the given limits.
    ///
    /// The entry limit applies to the logical number of elimination cells,
    /// even when the binary scratch is bit-packed. Rational arithmetic
    /// overflow is reported separately from resource exhaustion and never
    /// substitutes a finite-field answer.
    pub fn rank(&self, field: Field, limits: Limits) -> Result<usize, Error> {
        self.rank_budgeted(field, &mut Budget::new(limits))
    }

    pub(super) fn rank_budgeted(&self, field: Field, budget: &mut Budget) -> Result<usize, Error> {
        let (rows, cols) = self.dimensions();
        let mut scratch = Scratch::new(rows, cols, field, budget)?;
        budget.work(self.entries().len())?;
        scratch.copy_dense(self.entries(), cols);
        scratch.eliminate(rows, cols, budget)
    }
}

impl SparseMatrix {
    /// Compute the exact rank over the selected field within the given limits.
    ///
    /// All-zero rows and columns over that field are removed first. If
    /// every live row (or every live column) has just one nonzero entry,
    /// the rank follows directly. Otherwise a compact dense buffer is
    /// admitted under the entry and byte limits before elimination; no
    /// unbounded sparse fill-in is attempted.
    pub fn rank(&self, field: Field, limits: Limits) -> Result<usize, Error> {
        self.rank_budgeted(field, &mut Budget::new(limits))
    }

    pub(super) fn rank_budgeted(&self, field: Field, budget: &mut Budget) -> Result<usize, Error> {
        let (_, cols) = self.dimensions();
        let entries = self.entries();
        budget.entries(entries.len())?;
        budget.work(entries.len())?;
        let live = entries.iter().filter(|x| !field.is_zero(x.1)).count();
        if live == 0 {
            return Ok(0);
        }

        budget.work(entries.len())?;
        let mut rows = budget.reserve(live)?;
        let mut columns = budget.reserve(live)?;
        for &(i, value) in entries {
            if !field.is_zero(value) {
                rows.push(i / cols);
                columns.push(i % cols);
            }
        }
        // Flat sparse offsets are sorted, so row identifiers already are.
        budget.loop_work(live, 2)?;
        budget.sort_work(live)?;
        rows.dedup();
        columns.sort_unstable();
        columns.dedup();
        if rows.len() == live || columns.len() == live {
            return Ok(rows.len().min(columns.len()));
        }

        let mut scratch = Scratch::new(rows.len(), columns.len(), field, budget)?;
        budget.work(entries.len())?;
        // Reserve logarithmic search work before looking up coordinates.
        budget.sort_work(live)?;
        budget.sort_work(live)?;
        for &(i, value) in entries {
            if !field.is_zero(value) {
                let r = rows.binary_search(&(i / cols)).expect("collected live row");
                let c = columns
                    .binary_search(&(i % cols))
                    .expect("collected live column");
                scratch.set(r, c, columns.len(), value);
            }
        }
        scratch.eliminate(rows.len(), columns.len(), budget)
    }
}

enum Scratch {
    Rational(Vec<i128>),
    Binary { words: Vec<u64>, stride: usize },
    Ternary(Vec<u8>),
}

impl Scratch {
    fn new(rows: usize, cols: usize, field: Field, b: &mut Budget) -> Result<Self, Error> {
        let cells = rows
            .checked_mul(cols)
            .ok_or(Error::LimitExceeded(Resource::Entries))?;
        b.entries(cells)?;
        match field {
            Field::Rational => {
                b.work(cells)?;
                Ok(Self::Rational(b.zeros(cells)?))
            }
            Field::F2 => {
                let stride = cols.div_ceil(u64::BITS as usize);
                let words = rows
                    .checked_mul(stride)
                    .ok_or(Error::LimitExceeded(Resource::Entries))?;
                b.work(words)?;
                Ok(Self::Binary {
                    words: b.zeros(words)?,
                    stride,
                })
            }
            Field::F3 => {
                b.work(cells)?;
                Ok(Self::Ternary(b.zeros(cells)?))
            }
        }
    }

    fn set(&mut self, r: usize, c: usize, cols: usize, value: i64) {
        match self {
            Self::Rational(a) => a[r * cols + c] = i128::from(value),
            Self::Binary { words, stride } => {
                words[r * *stride + c / 64] |= ((value & 1) as u64) << (c % 64);
            }
            Self::Ternary(a) => a[r * cols + c] = value.rem_euclid(3) as u8,
        }
    }

    fn copy_dense(&mut self, values: &[i64], cols: usize) {
        if cols == 0 {
            return;
        }
        match self {
            Self::Rational(a) => a
                .iter_mut()
                .zip(values)
                .for_each(|(x, &y)| *x = i128::from(y)),
            Self::Binary { words, stride } => {
                for (out, row) in words
                    .chunks_exact_mut(*stride)
                    .zip(values.chunks_exact(cols))
                {
                    for (word, entries) in out.iter_mut().zip(row.chunks(64)) {
                        *word = entries
                            .iter()
                            .enumerate()
                            .fold(0, |mask, (j, value)| mask | (((value & 1) as u64) << j));
                    }
                }
            }
            Self::Ternary(a) => a
                .iter_mut()
                .zip(values)
                .for_each(|(x, &y)| *x = y.rem_euclid(3) as u8),
        }
    }

    fn eliminate(&mut self, rows: usize, cols: usize, b: &mut Budget) -> Result<usize, Error> {
        if rows == 0 || cols == 0 {
            return Ok(0);
        }
        match self {
            Self::Rational(a) => rational_rank(a, rows, cols, b),
            Self::Binary { words, stride } => binary_rank(words, rows, cols, *stride, b),
            Self::Ternary(a) => ternary_rank(a, rows, cols, b),
        }
    }
}

fn binary_rank(
    a: &mut [u64],
    rows: usize,
    cols: usize,
    stride: usize,
    b: &mut Budget,
) -> Result<usize, Error> {
    let mut rank = 0;
    for c in 0..cols {
        if rank == rows {
            break;
        }
        let word = c / 64;
        let bit = 1_u64 << (c % 64);
        b.work(rows - rank)?;
        let Some(p) = (rank..rows).find(|&r| a[r * stride + word] & bit != 0) else {
            continue;
        };
        if p != rank {
            b.work(stride - word)?;
            for j in word..stride {
                a.swap(p * stride + j, rank * stride + j);
            }
        }
        let (_, lower) = a.split_at_mut(rank * stride);
        let (pivot, below) = lower.split_at_mut(stride);
        b.work(rows - rank - 1)?;
        for row in below.chunks_exact_mut(stride) {
            if row[word] & bit != 0 {
                b.work(stride - word)?;
                // Earlier pivot columns and earlier skipped columns are zero
                // in all active rows. The leading word can be XORed as-is.
                for (entry, &p) in row[word..].iter_mut().zip(&pivot[word..]) {
                    *entry ^= p;
                }
            }
        }
        rank += 1;
    }
    Ok(rank)
}

fn ternary_rank(a: &mut [u8], rows: usize, cols: usize, b: &mut Budget) -> Result<usize, Error> {
    let mut rank = 0;
    for c in 0..cols {
        if rank == rows {
            break;
        }
        b.work(rows - rank)?;
        let Some(p) = (rank..rows).find(|&r| a[r * cols + c] != 0) else {
            continue;
        };
        if p != rank {
            b.work(cols - c)?;
            for j in c..cols {
                a.swap(p * cols + j, rank * cols + j);
            }
        }
        let (_, lower) = a.split_at_mut(rank * cols);
        let (pivot, below) = lower.split_at_mut(cols);
        let pivot_lead = pivot[c];
        b.work(rows - rank - 1)?;
        for row in below.chunks_exact_mut(cols) {
            let lead = row[c];
            if lead != 0 {
                b.loop_work(cols - c, 3)?;
                row[c] = 0;
                for (entry, &p) in row[c + 1..].iter_mut().zip(&pivot[c + 1..]) {
                    // Products are at most four, their sum at most eight.
                    *entry = (pivot_lead * *entry + (3 - lead) * p) % 3;
                }
            }
        }
        rank += 1;
    }
    Ok(rank)
}

fn gcd(mut a: u128, mut b: u128, budget: &mut Budget) -> Result<u128, Error> {
    while b != 0 {
        budget.work(1)?;
        (a, b) = (b, a % b);
    }
    Ok(a)
}

fn quotient(v: i128, d: u128) -> i128 {
    debug_assert_eq!(v.unsigned_abs().checked_rem(d), Some(0));
    // The only unsigned divisor not representable as i128 divides 0 and MIN.
    if d == (1_u128 << 127) {
        if v == 0 { 0 } else { -1 }
    } else {
        v / d as i128
    }
}

fn primitive(row: &mut [i128], b: &mut Budget) -> Result<(), Error> {
    b.work(row.len())?;
    let mut content = 0;
    for value in row.iter() {
        if *value != 0 {
            content = gcd(content, value.unsigned_abs(), b)?;
            if content == 1 {
                return Ok(());
            }
        }
    }
    if content > 1 {
        b.work(row.len())?;
        for value in row {
            *value = quotient(*value, content);
        }
    }
    Ok(())
}

fn rational_rank(a: &mut [i128], rows: usize, cols: usize, b: &mut Budget) -> Result<usize, Error> {
    for row in a.chunks_exact_mut(cols) {
        primitive(row, b)?;
    }
    let mut rank = 0;
    for c in 0..cols {
        if rank == rows {
            break;
        }
        b.work(rows - rank)?;
        // A small absolute pivot reduces coefficient growth in many cases.
        // Ties preserve the first row; absolute MIN is representable in u128.
        let mut chosen = None;
        let mut magnitude = u128::MAX;
        for r in rank..rows {
            let x = a[r * cols + c].unsigned_abs();
            if x != 0 && x < magnitude {
                chosen = Some(r);
                magnitude = x;
                if x == 1 {
                    break;
                }
            }
        }
        let Some(p) = chosen else { continue };
        if p != rank {
            b.work(cols - c)?;
            for j in c..cols {
                a.swap(p * cols + j, rank * cols + j);
            }
        }
        let (_, lower) = a.split_at_mut(rank * cols);
        let (pivot, below) = lower.split_at_mut(cols);
        let pivot_lead = pivot[c];
        b.work(rows - rank - 1)?;
        for row in below.chunks_exact_mut(cols) {
            let lead = row[c];
            if lead == 0 {
                continue;
            }
            b.loop_work(cols - c, 3)?;
            let d = gcd(pivot_lead.unsigned_abs(), lead.unsigned_abs(), b)?;
            let (p, s) = (quotient(pivot_lead, d), quotient(lead, d));
            // Over Q this replaces the lower row by a nonzero multiple of
            // itself minus a multiple of the pivot, preserving rank. The
            // canceled coordinate is exactly zero without any multiply.
            row[c] = 0;
            for (entry, &pivot_entry) in row[c + 1..].iter_mut().zip(&pivot[c + 1..]) {
                *entry = p
                    .checked_mul(*entry)
                    .and_then(|lhs| {
                        s.checked_mul(pivot_entry)
                            .and_then(|rhs| lhs.checked_sub(rhs))
                    })
                    .ok_or(Error::ArithmeticOverflow)?;
            }
            primitive(&mut row[c + 1..], b)?;
        }
        rank += 1;
    }
    Ok(rank)
}

#[cfg(test)]
#[path = "rank_tests.rs"]
mod tests;
