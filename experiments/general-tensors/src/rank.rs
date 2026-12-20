use crate::{Budget, DenseMatrix, Error, Limits, Resource, SparseMatrix};

/// Rank is taken over this explicitly selected field. Finite-field modes
/// reduce the stored integers first; their answers need not equal Q rank.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Field {
    Rational,
    F2,
    F3,
}

impl Field {
    fn modulus(self) -> Option<i128> {
        match self {
            Self::Rational => None,
            Self::F2 => Some(2),
            Self::F3 => Some(3),
        }
    }

    fn entry(self, v: i64) -> i128 {
        let v = i128::from(v);
        self.modulus().map_or(v, |p| v.rem_euclid(p))
    }
}

impl DenseMatrix {
    /// Exact rank on success. Rational intermediates that do not fit i128
    /// return ArithmeticOverflow; there is no floating or modular fallback.
    pub fn rank(&self, field: Field, limits: Limits) -> Result<usize, Error> {
        let mut b = Budget::new(limits);
        b.entries(self.entries.len())?;
        b.work(self.entries.len())?;
        let mut a = b.reserve(self.entries.len())?;
        a.extend(self.entries.iter().map(|&v| field.entry(v)));
        eliminate(&mut a, self.rows, self.columns, field, &mut b)
    }
}

impl SparseMatrix {
    /// Remove all-zero rows and columns over the selected field before
    /// allocating elimination cells. A sparse pattern may still fill in.
    pub fn rank(&self, field: Field, limits: Limits) -> Result<usize, Error> {
        let mut b = Budget::new(limits);
        b.entries(self.entries.len())?;
        b.work(self.entries.len())?;
        let n = self
            .entries
            .iter()
            .filter(|x| field.entry(x.1) != 0)
            .count();
        if n == 0 {
            return Ok(0);
        }
        b.work(self.entries.len())?;
        let mut rows = b.reserve(n)?;
        let mut cols = b.reserve(n)?;
        for &(i, v) in &self.entries {
            if field.entry(v) != 0 {
                rows.push(i / self.columns);
                cols.push(i % self.columns);
            }
        }
        b.sort_work(n)?;
        b.sort_work(n)?;
        rows.sort_unstable();
        cols.sort_unstable();
        rows.dedup();
        cols.dedup();
        let cells = rows
            .len()
            .checked_mul(cols.len())
            .ok_or(Error::LimitExceeded(Resource::Entries))?;
        b.entries(cells)?;
        b.work(cells)?;
        b.work(self.entries.len())?;
        // Each live entry searches both sorted compact axis lists.
        b.sort_work(n)?;
        b.sort_work(n)?;
        let mut a = b.zeros(cells)?;
        for &(i, v) in &self.entries {
            let v = field.entry(v);
            if v != 0 {
                let r = rows
                    .binary_search(&(i / self.columns))
                    .expect("collected nonzero row");
                let c = cols
                    .binary_search(&(i % self.columns))
                    .expect("collected nonzero column");
                a[r * cols.len() + c] = v;
            }
        }
        eliminate(&mut a, rows.len(), cols.len(), field, &mut b)
    }
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn quotient(v: i128, d: u128) -> i128 {
    debug_assert!(d > 0 && v.unsigned_abs() % d == 0);
    // The only unsigned gcd not representable as i128 divides only 0 and MIN.
    if d == (1_u128 << 127) {
        if v == 0 { 0 } else { -1 }
    } else {
        v / d as i128
    }
}

fn primitive(row: &mut [i128], b: &mut Budget) -> Result<(), Error> {
    b.loop_work(row.len(), 2)?;
    let d = row.iter().fold(0, |d, v| gcd(d, v.unsigned_abs()));
    if d > 1 {
        for v in row {
            *v = quotient(*v, d);
        }
    }
    Ok(())
}

fn eliminate(
    a: &mut [i128],
    rows: usize,
    cols: usize,
    field: Field,
    b: &mut Budget,
) -> Result<usize, Error> {
    if cols == 0 {
        return Ok(0);
    }
    if field == Field::Rational {
        for row in a.chunks_exact_mut(cols) {
            primitive(row, b)?;
        }
    }
    let mut rank = 0;
    for c in 0..cols {
        if rank == rows {
            break;
        }
        b.work(rows - rank)?;
        let Some(p) = (rank..rows).find(|&r| a[r * cols + c] != 0) else {
            continue;
        };
        b.work(cols - c)?;
        if p != rank {
            for j in c..cols {
                a.swap(p * cols + j, rank * cols + j);
            }
        }
        let pivot = a[rank * cols + c];
        b.work(rows - rank - 1)?;
        for r in rank + 1..rows {
            let lead = a[r * cols + c];
            if lead == 0 {
                continue;
            }
            b.loop_work(cols - c, 3)?;
            if let Some(p) = field.modulus() {
                for j in c..cols {
                    let i = r * cols + j;
                    a[i] = (pivot * a[i] - lead * a[rank * cols + j]).rem_euclid(p);
                }
            } else {
                let d = gcd(pivot.unsigned_abs(), lead.unsigned_abs());
                let (p, s) = (quotient(pivot, d), quotient(lead, d));
                // The leading coordinate is exactly zero; don't multiply just to cancel.
                a[r * cols + c] = 0;
                for j in c + 1..cols {
                    let i = r * cols + j;
                    a[i] = p
                        .checked_mul(a[i])
                        .and_then(|lhs| {
                            s.checked_mul(a[rank * cols + j])
                                .and_then(|rhs| lhs.checked_sub(rhs))
                        })
                        .ok_or(Error::ArithmeticOverflow)?;
                }
                primitive(&mut a[r * cols + c + 1..(r + 1) * cols], b)?;
            }
        }
        rank += 1;
    }
    Ok(rank)
}
