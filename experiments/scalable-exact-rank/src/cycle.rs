use super::{Budget, Error, LimitsForAnalysis, Report, Support};
use adelica::explicit::Field;

/// A certified simple even-cycle component, traversed in alternating order.
/// At step i the edges partition into (row i, column i) and
/// (row i, column (i+1) mod n).
#[derive(Clone)]
pub(super) struct Cycle<'a> {
    support: &'a Support,
    incoming: usize,
    remaining: usize,
}

impl<'a> Cycle<'a> {
    pub(super) fn new(support: &'a Support, edge: usize, order: usize) -> Self {
        Self {
            support,
            incoming: edge,
            remaining: order,
        }
    }

    fn other_edge(&self, vertex: usize, excluded: usize) -> usize {
        let mut edge_id = self.support.heads[vertex];
        // Connected degree-two support proves the existence of this edge.
        loop {
            let edge = self.support.edges[edge_id];
            if edge_id != excluded && edge.in_core(&self.support.degree) {
                return edge_id;
            }
            edge_id = edge.next(vertex);
        }
    }
}

impl Iterator for Cycle<'_> {
    type Item = (i64, i64);

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let a = self.support.edges[self.incoming];
        let outgoing = self.other_edge(a.row, self.incoming);
        let b = self.support.edges[outgoing];
        self.incoming = self.other_edge(b.column, outgoing);
        self.remaining -= 1;
        Some((a.value, b.value))
    }
}

fn charge(used: &mut usize, cap: usize, count: usize) -> Result<(), Error> {
    *used = used
        .checked_add(count)
        .filter(|&v| v <= cap)
        .ok_or(Error::CycleWork)?;
    Ok(())
}

pub(super) fn rank(
    cycle: Cycle<'_>,
    field: Field,
    limits: LimitsForAnalysis,
    budget: &mut Budget,
    report: &mut Report,
) -> Result<usize, Error> {
    let order = cycle.remaining;
    let odd_permutation = order & 1 == 0;
    let work = &mut report.cycle_work;
    let zero = match field {
        Field::Rational => rational_zero(
            cycle,
            odd_permutation,
            limits,
            budget,
            work,
            &mut report.peak_product_bits,
        )?,
        Field::F2 => {
            // Every live coefficient is 1, so the two monomials cancel.
            charge(work, limits.max_cycle_work, 1)?;
            true
        }
        Field::F3 => {
            let modulus = 3;
            let (mut a, mut b) = (1, 1);
            for (p, q) in cycle {
                charge(work, limits.max_cycle_work, 1)?;
                a = (a * p.rem_euclid(modulus)) % modulus;
                b = (b * q.rem_euclid(modulus)) % modulus;
            }
            let signed_b = if odd_permutation { -b } else { b };
            (a + signed_b) % modulus == 0
        }
    };
    Ok(order - usize::from(zero))
}

#[derive(Default)]
struct Profile {
    negative: bool,
    twos: usize,
    lower_log: usize,
    upper_log: usize,
}

impl Profile {
    fn push(&mut self, value: i64) -> Result<u64, Error> {
        self.negative ^= value.is_negative();
        let abs = value.unsigned_abs();
        let exponent = abs.trailing_zeros();
        let odd = abs >> exponent;
        let floor_log = (u64::BITS - odd.leading_zeros() - 1) as usize;
        self.twos = self
            .twos
            .checked_add(exponent as usize)
            .ok_or(Error::ProductBits)?;
        self.lower_log = self
            .lower_log
            .checked_add(floor_log)
            .ok_or(Error::ProductBits)?;
        self.upper_log = self
            .upper_log
            .checked_add(floor_log + usize::from(odd != 1))
            .ok_or(Error::ProductBits)?;
        Ok(odd)
    }

    fn min_bits(&self) -> Result<usize, Error> {
        self.lower_log.checked_add(1).ok_or(Error::ProductBits)
    }

    fn max_bits(&self) -> usize {
        // If at least one odd factor is greater than one the power of
        // two from the upper logarithm is a strict upper bound.
        self.upper_log.max(1)
    }
}

fn odd(value: i64) -> u64 {
    let magnitude = value.unsigned_abs();
    magnitude >> magnitude.trailing_zeros()
}

fn rational_zero(
    cycle: Cycle<'_>,
    odd_permutation: bool,
    limits: LimitsForAnalysis,
    budget: &mut Budget,
    work: &mut usize,
    peak: &mut usize,
) -> Result<bool, Error> {
    let (mut a, mut b) = (Profile::default(), Profile::default());
    let mut aligned = true;
    for (p, q) in cycle.clone() {
        charge(work, limits.max_cycle_work, 1)?;
        aligned &= a.push(p)? == b.push(q)?;
    }
    // Same-signed determinant terms cannot cancel over Q. Valuation and
    // disjoint bit-length ranges are also exact disequality witnesses.
    if a.negative == (b.negative ^ odd_permutation)
        || a.twos != b.twos
        || a.min_bits()? > b.max_bits()
        || b.min_bits()? > a.max_bits()
    {
        return Ok(false);
    }
    if aligned {
        return Ok(true);
    }

    let mut a = Product::new(a.max_bits().min(limits.max_product_bits), budget)?;
    let mut b = Product::new(b.max_bits().min(limits.max_product_bits), budget)?;
    *peak = (*peak).max(1);
    for (p, q) in cycle {
        charge(work, limits.max_cycle_work, 1)?;
        let (p, q) = (odd(p), odd(q));
        if p == q {
            continue;
        }
        // Cancel a common factor of the two monomials at this row.
        let d = if p == 1 || q == 1 {
            1
        } else {
            gcd(p, q, work, limits.max_cycle_work)?
        };
        a.multiply(p / d, work, limits.max_cycle_work)?;
        b.multiply(q / d, work, limits.max_cycle_work)?;
        *peak = (*peak).max(a.bits()?).max(b.bits()?);
    }
    charge(
        work,
        limits.max_cycle_work,
        a.limbs.len().max(b.limbs.len()),
    )?;
    Ok(a.limbs == b.limbs)
}

fn gcd(mut a: u64, mut b: u64, work: &mut usize, cap: usize) -> Result<u64, Error> {
    while b != 0 {
        charge(work, cap, 1)?;
        (a, b) = (b, a % b);
    }
    Ok(a)
}

/// Positive product in canonical low-to-high u64 limbs. It is not a
/// general bigint API. Multiplication by one i64 absolute odd part has
/// a u128 intermediate; no multiplication silently wraps.
struct Product {
    limbs: Vec<u64>,
    max_bits: usize,
}

impl Product {
    fn new(max_bits: usize, budget: &mut Budget) -> Result<Self, Error> {
        if max_bits == 0 {
            return Err(Error::ProductBits);
        }
        let mut limbs = budget.buffer(max_bits.div_ceil(64))?;
        limbs.push(1);
        Ok(Self { limbs, max_bits })
    }

    fn bits(&self) -> Result<usize, Error> {
        (self.limbs.len() - 1)
            .checked_mul(64)
            .and_then(|b| b.checked_add((u64::BITS - self.limbs.last()?.leading_zeros()) as usize))
            .ok_or(Error::ProductBits)
    }

    fn multiply(&mut self, factor: u64, work: &mut usize, cap: usize) -> Result<(), Error> {
        if factor == 1 {
            return Ok(());
        }
        let factor_log = (u64::BITS - factor.leading_zeros() - 1) as usize;
        if self
            .bits()?
            .checked_add(factor_log)
            .is_none_or(|b| b > self.max_bits)
        {
            return Err(Error::ProductBits);
        }
        charge(work, cap, self.limbs.len())?;
        let mut carry = 0_u128;
        for v in &mut self.limbs {
            let product = u128::from(*v) * u128::from(factor) + carry;
            *v = product as u64;
            carry = product >> u64::BITS;
        }
        if carry != 0 {
            if self.limbs.len() == self.max_bits.div_ceil(64) {
                return Err(Error::ProductBits);
            }
            self.limbs.push(carry as u64);
        }
        if self.bits()? > self.max_bits {
            return Err(Error::ProductBits);
        }
        Ok(())
    }
}
