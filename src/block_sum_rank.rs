use crate::CutRank;
use std::cmp::Ordering;

/// Exact matrix rank for a block-diagonal direct sum.
///
/// Unlike [`CutRank`], which stores the product of crossing cardinalities
/// within a block, this value stores the sum of those products across blocks.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct BlockSumRank {
    // Canonical base 2^32 digits, with no trailing zeroes.
    limbs: Vec<u32>,
}

impl BlockSumRank {
    /// Returns the rank as a `u128` or `None` if it is too large.
    pub fn checked_value(&self) -> Option<u128> {
        if self.limbs.len() > 4 {
            return None;
        }
        Some(
            self.limbs
                .iter()
                .rev()
                .fold(0, |acc, &limb| (acc << 32) | u128::from(limb)),
        )
    }

    /// Returns the exact value as base-2^32 digits, least significant first.
    ///
    /// The empty slice represents zero; the last digit of any nonempty
    /// value is nonzero.
    pub fn limbs_le(&self) -> &[u32] {
        &self.limbs
    }
}

impl Ord for BlockSumRank {
    fn cmp(&self, other: &Self) -> Ordering {
        self.limbs
            .len()
            .cmp(&other.limbs.len())
            .then_with(|| self.limbs.iter().rev().cmp(other.limbs.iter().rev()))
    }
}

impl PartialOrd for BlockSumRank {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Adds the exact flattening ranks of block-diagonal summands.
///
/// For the chosen bipartition, the row subspaces of the summands must form
/// a direct sum, and independently the column subspaces must form a direct
/// sum. In bases adapted to both, the combined matrix is block diagonal.
/// The caller supplies this structure; ranks alone cannot verify it. This
/// is not a rank formula for ordinary tensor addition, where overlapping
/// blocks can cancel or otherwise change the rank.
///
/// An empty sequence has rank zero. A trivial cut of one summand has
/// rank one and contributes one, just like any other rank-one block.
///
/// ```
/// use adelica::{Point, TensorProduct, block_sum_rank};
///
/// let origin = Point::new(0.0, 0.0).unwrap();
/// let mut a = TensorProduct::new([origin, origin]);
/// a.add_index(&[0, 1], 2).unwrap();
/// let mut b = a.clone();
/// b.add_index(&[0, 1], 3).unwrap();
/// let cut_a = a.cut_rank(&[false, true]).unwrap();
/// let cut_b = b.cut_rank(&[false, true]).unwrap();
/// assert_eq!(block_sum_rank([&cut_a, &cut_b]).checked_value(), Some(8));
/// ```
pub fn block_sum_rank<'a>(ranks: impl IntoIterator<Item = &'a CutRank>) -> BlockSumRank {
    let mut total = Vec::new();
    let mut term = Vec::new();
    for rank in ranks {
        term.clear();
        term.push(1);
        for &factor in rank.factors() {
            if factor == 1 {
                continue;
            }
            let mut carry = 0;
            for digit in &mut term {
                // Both the factor and incoming carry fit in 32 bits.
                let value = u64::from(*digit) * u64::from(factor) + carry;
                *digit = value as u32;
                carry = value >> 32;
            }
            if carry != 0 {
                term.push(carry as u32);
            }
        }
        add_limbs(&mut total, &term);
    }
    BlockSumRank { limbs: total }
}

fn add_limbs(total: &mut Vec<u32>, term: &[u32]) {
    total.resize(total.len().max(term.len()), 0);
    let mut carry = 0;
    for (i, digit) in total.iter_mut().enumerate() {
        let term_digit = term.get(i).copied().unwrap_or(0);
        if i >= term.len() && carry == 0 {
            break;
        }
        let value = u64::from(*digit) + u64::from(term_digit) + carry;
        *digit = value as u32;
        carry = value >> 32;
    }
    if carry != 0 {
        total.push(carry as u32);
    }
}
