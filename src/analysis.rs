use crate::{CutRank, TensorProduct};
use std::{cmp::Ordering, collections::BTreeMap, fmt};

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
        Ok((0..count).map(move |i| self.cut_at(i + 1)))
    }

    fn cut_at(&self, mask: usize) -> Cut {
        let mut side = vec![false; self.site_count()];
        for (bit, flag) in side.iter_mut().skip(1).enumerate() {
            *flag = mask & (1usize << bit) != 0;
        }
        let rank = self.cut_rank(&side).expect("one side flag per site");
        Cut { side, rank }
    }

    // Only called after cuts() has checked the limit. A representable
    // cut count implies at most usize::BITS + 1 sites, including site 0.
    fn binary_extrema(&self, count: usize) -> Option<CutExtrema> {
        let mut weights = BTreeMap::new();
        for (sites, d) in self.supports() {
            // Singletons never cross. Full supports always cross, so
            // their contribution cancels from every comparison.
            if sites.len() == 1 || sites.len() == self.site_count() || d == 1 {
                continue;
            }
            if !d.is_power_of_two() {
                return None;
            }
            let support = sites.iter().fold(0u128, |bits, &id| bits | (1u128 << id));
            // Each index contributes at most 31 bits. u128 is enough
            // even for usize::MAX indices on 64-bit platforms.
            *weights.entry(support).or_insert(0u128) += u128::from(d.ilog2());
        }
        if weights.is_empty() {
            let first = self.cut_at(1);
            return Some(CutExtrema {
                minimum: first.clone(),
                maximum: first,
            });
        }
        let weights: Vec<_> = weights.into_iter().collect();
        let mut min = (u128::MAX, 1);
        let mut max = (0, 1);
        for mask in 1..=count {
            let side = (mask as u128) << 1;
            let mut exponent = 0;
            for &(support, weight) in &weights {
                let left = side & support;
                if left != 0 && left != support {
                    exponent += weight;
                }
            }
            if exponent < min.0 {
                min = (exponent, mask);
            }
            if exponent > max.0 {
                max = (exponent, mask);
            }
        }
        // Recreate only the witnesses so repeated factors and factors
        // equal to one remain visible in their original insertion order.
        Some(CutExtrema {
            minimum: self.cut_at(min.1),
            maximum: self.cut_at(max.1),
        })
    }

    /// Find exact rank extrema without storing the full cut table.
    /// Fewer than two sites give Ok(None). Ties keep the first cut in
    /// [Self::cuts] order. Enumeration is exponential in the site count.
    /// When all varying factors have power-of-two cardinalities, comparisons
    /// use integer exponents and aggregate repeated supports.
    ///
    /// # Errors
    ///
    /// Returns [CutLimit] when the full cut count exceeds the supplied limit
    /// or cannot be represented by usize. The limit bounds the number of
    /// partitions, not the work per partition.
    pub fn cut_extrema(&self, limit: usize) -> Result<Option<CutExtrema>, CutLimit> {
        let mut cuts = self.cuts(limit)?;
        if cuts.len() == 0 {
            return Ok(None);
        }
        if let Some(result) = self.binary_extrema(cuts.len()) {
            return Ok(Some(result));
        }
        let first = cuts.next().expect("nonempty cut iterator");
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
                compare_rank_digits(&a, &b)
            }
        }
    }
}

// Positive integers in base 2^32, least significant digit first.
pub(crate) fn compare_rank_digits(a: &[u32], b: &[u32]) -> Ordering {
    a.len()
        .cmp(&b.len())
        .then_with(|| a.iter().rev().cmp(b.iter().rev()))
}

// A digit times a u32 plus a one-digit carry always fits in u64.
// The caller appends the nonzero carry, after any resource checks.
pub(crate) fn multiply_rank_digits(digits: &mut [u32], factor: u32) -> u32 {
    let mut carry = 0u64;
    for digit in digits {
        let value = u64::from(*digit) * u64::from(factor) + carry;
        *digit = value as u32;
        carry = value >> 32;
    }
    carry as u32
}

fn digits(factors: &[u32]) -> Vec<u32> {
    let mut result = vec![1u32];
    for &factor in factors {
        let carry = multiply_rank_digits(&mut result, factor);
        if carry != 0 {
            result.push(carry);
        }
    }
    result
}
