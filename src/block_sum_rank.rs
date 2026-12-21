use crate::CutRank;
use std::{cmp::Ordering, num::NonZeroU128};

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
    /// Adds exact weighted ranks for a block-diagonal direct sum.
    ///
    /// Each positive multiplicity counts that many independent copies with
    /// separate row and column blocks, as in [`block_sum_rank`]. It is not a
    /// scalar coefficient on a block in an ordinary tensor sum. The caller
    /// supplies the block structure; ranks alone cannot verify it.
    ///
    /// Each factorized rank is computed once, then multiplied and added
    /// by its at-most-four-digit multiplicity. No blocks are expanded in
    /// proportion to their multiplicities. Empty input gives rank zero.
    pub fn from_weighted_ranks<'a>(
        ranks: impl IntoIterator<Item = (&'a CutRank, NonZeroU128)>,
    ) -> Self {
        let mut total = Vec::new();
        let mut term = Vec::new();
        for (rank, multiplicity) in ranks {
            product_into(&mut term, rank.factors());
            let mut weight = multiplicity.get();
            let mut offset = 0;
            while weight != 0 {
                let digit = weight as u32;
                if digit != 0 {
                    add_scaled_limbs(&mut total, &term, digit, offset);
                }
                weight >>= 32;
                offset += 1;
            }
        }
        Self { limbs: total }
    }

    /// Estimates the binary logarithm, or returns `None` for rank zero.
    ///
    /// The estimate uses the leading at-most-three base-2^32 digits and
    /// accounts for the scale of the omitted low digits without converting
    /// the full rank to a float. This is not an exact comparison or a
    /// certified rounding bound.
    pub fn log2(&self) -> Option<f64> {
        if self.limbs.is_empty() {
            return None;
        }
        let omitted = self.limbs.len().saturating_sub(3);
        let leading = self.limbs[omitted..]
            .iter()
            .rev()
            .fold(0u128, |acc, &limb| (acc << 32) | u128::from(limb));
        Some((leading as f64).log2() + 32.0 * omitted as f64)
    }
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
/// use tensor_geometry::{Point, TensorProduct, block_sum_rank};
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
    BlockSumRank::from_weighted_ranks(ranks.into_iter().map(|rank| (rank, NonZeroU128::MIN)))
}

fn product_into(term: &mut Vec<u32>, factors: &[u32]) {
    term.clear();
    term.push(1);
    for &factor in factors {
        if factor == 1 {
            continue;
        }
        let mut carry = 0;
        for digit in &mut *term {
            let value = u64::from(*digit) * u64::from(factor) + carry;
            *digit = value as u32;
            carry = value >> 32;
        }
        if carry != 0 {
            term.push(carry as u32);
        }
    }
}

fn add_scaled_limbs(total: &mut Vec<u32>, term: &[u32], factor: u32, offset: usize) {
    let end = offset + term.len();
    total.resize(total.len().max(end), 0);
    let mut carry = 0;
    for (out, &digit) in total[offset..end].iter_mut().zip(term) {
        // With B = 2^32, the product plus output digit plus carry is
        // at most (B - 1)^2 + 2(B - 1) = B^2 - 1.
        let value = u64::from(digit) * u64::from(factor) + u64::from(*out) + carry;
        *out = value as u32;
        carry = value >> 32;
    }
    for out in &mut total[end..] {
        if carry == 0 {
            break;
        }
        let value = u64::from(*out) + carry;
        *out = value as u32;
        carry = value >> 32;
    }
    if carry != 0 {
        total.push(carry as u32);
    }
}
