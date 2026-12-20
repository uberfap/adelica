use crate::{CutRank, TensorProduct};
use std::{cmp::Ordering, fmt};

/// Exhaustive search would exceed the caller's cut count limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CutLimit {
    /// Number of site IDs in the product.
    pub sites: usize,
    /// Maximum number of partitions the caller permits.
    pub limit: usize,
}

impl fmt::Display for CutLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the cuts of {} sites exceed the limit of {}",
            self.sites, self.limit
        )
    }
}
impl std::error::Error for CutLimit {}

/// A partition with site zero on the false side and its exact rank.
#[derive(Clone, Debug)]
pub struct Cut {
    /// One flag per site, in site ID order.
    pub side: Vec<bool>,
    /// Flattening rank for this partition.
    pub rank: CutRank,
}

/// Witnesses for the smallest and largest nontrivial flattening ranks.
#[derive(Clone, Debug)]
pub struct CutExtrema {
    /// First cut attaining the minimum.
    pub minimum: Cut,
    /// First cut attaining the maximum.
    pub maximum: Cut,
}

impl TensorProduct {
    /// Number of nontrivial cuts up to complement, or None on usize overflow.
    pub fn cut_count(&self) -> Option<usize> {
        let bits = self.site_count().saturating_sub(1);
        // Shifting a one left by the word width would lose the valid MAX case.
        match bits.cmp(&(usize::BITS as usize)) {
            Ordering::Less => Some((1usize << bits) - 1),
            Ordering::Equal => Some(usize::MAX),
            Ordering::Greater => None,
        }
    }

    /// Stream every nontrivial cut once, in increasing mask order. Site 0
    /// stays false and site 1 is the least significant bit. Isolated sites
    /// count as sites. Reject the entire request before any work if the
    /// number of cuts exceeds limit. Each cut scans the index supports.
    pub fn cuts(&self, limit: usize) -> Result<impl ExactSizeIterator<Item = Cut> + '_, CutLimit> {
        let sites = self.site_count();
        let count = self
            .cut_count()
            .filter(|&n| n <= limit)
            .ok_or(CutLimit { sites, limit })?;
        Ok((0..count).map(move |i| {
            let mask = i + 1;
            let mut side = vec![false; sites];
            for (bit, flag) in side.iter_mut().skip(1).enumerate() {
                *flag = mask & (1usize << bit) != 0;
            }
            let rank = self.cut_rank(&side).expect("one side flag per site");
            Cut { side, rank }
        }))
    }

    /// Find exact rank extrema without storing the full cut table.
    /// Fewer than two sites give Ok(None). Ties keep the first cut in
    /// [Self::cuts] order. Enumeration is exponential in the site count.
    pub fn cut_extrema(&self, limit: usize) -> Result<Option<CutExtrema>, CutLimit> {
        let mut cuts = self.cuts(limit)?;
        let Some(first) = cuts.next() else {
            return Ok(None);
        };
        let mut result = CutExtrema {
            minimum: first.clone(),
            maximum: first,
        };
        for cut in cuts {
            if cut.rank.cmp_value(&result.minimum.rank).is_lt() {
                result.minimum = cut;
            } else if cut.rank.cmp_value(&result.maximum.rank).is_gt() {
                result.maximum = cut;
            }
        }
        Ok(Some(result))
    }
}

impl CutRank {
    /// Compare the exact integer values, even when both exceed u128.
    pub fn cmp_value(&self, other: &Self) -> Ordering {
        match (self.checked_value(), other.checked_value()) {
            (Some(a), Some(b)) => a.cmp(&b),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => {
                let a = digits(self.factors());
                let b = digits(other.factors());
                a.len()
                    .cmp(&b.len())
                    .then_with(|| a.iter().rev().cmp(b.iter().rev()))
            }
        }
    }
}

// Positive integers in base 2^32, least significant digit first. A digit
// times a u32 plus a one-digit carry always fits in u64.
fn digits(factors: &[u32]) -> Vec<u32> {
    let mut result = vec![1u32];
    for &factor in factors {
        let mut carry = 0u64;
        for digit in &mut result {
            let value = u64::from(*digit) * u64::from(factor) + carry;
            *digit = value as u32;
            carry = value >> 32;
        }
        if carry != 0 {
            result.push(carry as u32);
        }
    }
    result
}
