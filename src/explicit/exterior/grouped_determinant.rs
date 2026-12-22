use std::iter::repeat_n;

use crate::bigint::{BigInt, BigIntError};

use super::{
    ExteriorBudget, ExteriorError, ExteriorResource, check_subset, choose, choose_extent, extent,
    inverted_pair,
};
use crate::explicit::{Error as StorageError, Shape, SparseTensor};

/// A signed determinant tensor whose consecutive column groups are indexed
/// by subsets. Only the degree list is stored; queries never build an ambient
/// tensor unless [Self::materialize_sparse] is explicitly called.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GroupedDeterminantTensor<'a> {
    degrees: &'a [u32],
    dimension: u32,
}

impl<'a> GroupedDeterminantTensor<'a> {
    /// Check the group count and sum of the degrees.
    ///
    /// The empty list gives the order-zero scalar one. A degree-zero group
    /// contributes a one-dimensional axis, even among nonzero groups.
    pub fn new(degrees: &'a [u32], budget: &mut ExteriorBudget) -> Result<Self, ExteriorError> {
        budget.groups(degrees.len())?;
        budget.work(degrees.len())?;
        let dimension = degrees.iter().try_fold(0u32, |sum, &degree| {
            sum.checked_add(degree).ok_or(ExteriorError::DegreeOverflow)
        })?;
        budget.dimension(dimension)?;
        Ok(Self { degrees, dimension })
    }

    /// The group degrees in the original order.
    pub const fn group_degrees(self) -> &'a [u32] {
        self.degrees
    }

    /// The order of the underlying determinant, equal to the sum of the degrees.
    pub const fn determinant_order(self) -> u32 {
        self.dimension
    }

    fn check_budget(self, budget: &ExteriorBudget) -> Result<(), ExteriorError> {
        budget.groups(self.degrees.len())?;
        budget.dimension(self.dimension)
    }

    fn check_groups(self, actual: usize) -> Result<(), ExteriorError> {
        if actual == self.degrees.len() {
            Ok(())
        } else {
            Err(ExteriorError::WrongGroupCount {
                expected: self.degrees.len(),
                actual,
            })
        }
    }

    /// The exact per-group basis sizes, not narrowed to machine indexing.
    pub fn basis_dimensions(
        self,
        budget: &mut ExteriorBudget,
    ) -> Result<Vec<BigInt>, ExteriorError> {
        self.check_budget(budget)?;
        budget.work(self.degrees.len())?;
        let mut dimensions = budget.reserve(self.degrees.len())?;
        for &degree in self.degrees {
            dimensions.push(choose(self.dimension, degree, budget)?);
        }
        Ok(dimensions)
    }

    /// Exact number of nonzero entries, the multinomial coefficient of the
    /// group degrees. Signed cancellation does not occur inside one entry.
    pub fn support_count(self, budget: &mut ExteriorBudget) -> Result<BigInt, ExteriorError> {
        self.check_budget(budget)?;
        budget.work(self.degrees.len())?;
        let mut left = self.dimension;
        let mut result = BigInt::from_u64(1, &mut budget.arithmetic)?;
        for &degree in self.degrees {
            if degree != 0 && degree < left {
                let choices = choose(left, degree, budget)?;
                result = result.checked_mul(&choices, &mut budget.arithmetic)?;
            }
            left -= degree;
        }
        Ok(result)
    }

    /// Exact flattening rank at the supplied group mask.
    ///
    /// This is binomial(order, sum of the selected degrees) in every
    /// coefficient field, including characteristic two. Trivial cuts have
    /// rank one, as does the scalar. No flattening is materialized.
    pub fn cut_rank(
        self,
        selected: &[bool],
        budget: &mut ExteriorBudget,
    ) -> Result<BigInt, ExteriorError> {
        self.check_budget(budget)?;
        self.check_groups(selected.len())?;
        budget.work(selected.len())?;
        let degree = selected
            .iter()
            .zip(self.degrees)
            .filter_map(|(&side, &degree)| side.then_some(degree))
            .sum();
        choose(self.dimension, degree, budget)
    }

    /// The exact signed coefficient at a tuple of ordered basis subsets.
    ///
    /// Each subset must have its declared size and be strictly increasing
    /// in `0..order`. Valid overlapping groups give zero. Disjoint groups
    /// fill the whole basis and give the sign of their concatenation.
    pub fn coefficient(
        self,
        subsets: &[&[u32]],
        budget: &mut ExteriorBudget,
    ) -> Result<i8, ExteriorError> {
        self.check_budget(budget)?;
        self.check_groups(subsets.len())?;
        budget.work(subsets.len())?;
        for (&subset, &degree) in subsets.iter().zip(self.degrees) {
            let expected = extent(degree)?;
            if subset.len() != expected {
                return Err(ExteriorError::WrongSubsetSize {
                    expected,
                    actual: subset.len(),
                });
            }
            check_subset(self.dimension, subset, budget)?;
        }
        coefficient_sign(subsets.len(), |group| subsets[group], budget)
    }

    /// Materialize only the nonzero entries as a canonical signed COO tensor.
    ///
    /// Every group axis uses the same colexicographic indexing as
    /// [super::SubsetBasis]. Enumerates labeled partitions, never all
    /// ambient cells. Extents and their product must still fit `usize` to
    /// use explicit storage. A failed limit returns no partial tensor.
    pub fn materialize_sparse(
        self,
        budget: &mut ExteriorBudget,
    ) -> Result<SparseTensor, ExteriorError> {
        self.check_budget(budget)?;
        let support = self.support_count(budget)?;
        let count = support
            .try_to_u64()
            .and_then(|word| usize::try_from(word).ok())
            .ok_or(ExteriorError::LimitExceeded(
                ExteriorResource::MaterializedEntries,
            ))?;
        budget.entries(count)?;

        let groups = self.degrees.len();
        let size = extent(self.dimension)?;
        let offsets_count = groups.checked_add(1).ok_or(StorageError::ShapeOverflow)?;
        let mut extents = budget.reserve(groups)?;
        let mut starts = budget.reserve(offsets_count)?;
        let mut assignments = budget.reserve(size)?;
        budget.work(groups)?;
        budget.work(size)?;
        starts.push(0);
        for (group, &degree) in self.degrees.iter().enumerate() {
            let len = extent(degree)?;
            extents.push(choose_extent(self.dimension, degree, budget)?);
            assignments.extend(repeat_n(group, len));
            starts.push(assignments.len());
        }
        let shape = budget.with_storage(|storage| Shape::checked(&extents, storage))?;
        let mut positions = budget.fill(size, 0u32)?;
        let mut cursors = budget.fill(groups, 0usize)?;
        let mut entries = budget.reserve(count)?;

        for emitted in 0..count {
            budget.work(groups)?;
            budget.work(size)?;
            cursors.copy_from_slice(&starts[..groups]);
            for (position, &group) in assignments.iter().enumerate() {
                positions[cursors[group]] = position as u32;
                cursors[group] += 1;
            }
            let group_at = |group| &positions[starts[group]..starts[group + 1]];
            let sign = coefficient_sign(groups, group_at, budget)?;
            budget.work(groups)?;
            let mut offset = 0usize;
            for (group, &axis_extent) in extents.iter().enumerate() {
                let subset = group_at(group);
                budget.work(subset.len())?;
                let mut index = 0usize;
                for (i, &element) in subset.iter().enumerate() {
                    let term = choose_extent(element, i as u32 + 1, budget)?;
                    index = index.checked_add(term).ok_or(StorageError::ShapeOverflow)?;
                }
                // The next colex index is below its extent; the full Shape
                // validation established that every row-major offset fits.
                debug_assert!(index < axis_extent);
                offset = offset * axis_extent + index;
            }
            entries.push((offset, i64::from(sign)));
            if emitted + 1 != count && !next_partition(&mut assignments, budget)? {
                return Err(StorageError::EntryCountMismatch {
                    expected: count,
                    actual: emitted + 1,
                }
                .into());
            }
        }
        let layers = (usize::BITS - count.leading_zeros()) as usize;
        budget.work(
            count
                .checked_mul(layers + 1)
                .ok_or(BigIntError::WorkLimit)?,
        )?;
        entries.sort_unstable_by_key(|&(offset, _)| offset);
        budget.with_storage(|storage| SparseTensor::from_sorted_entries(shape, entries, storage))
    }
}

fn coefficient_sign<'a>(
    groups: usize,
    group_at: impl Fn(usize) -> &'a [u32],
    budget: &mut ExteriorBudget,
) -> Result<i8, ExteriorError> {
    budget.work(groups)?;
    let mut odd = false;
    for left in 0..groups {
        for right in left + 1..groups {
            let Some(bit) = inverted_pair(group_at(left), group_at(right), budget)? else {
                return Ok(0);
            };
            odd ^= bit;
        }
    }
    Ok(if odd { -1 } else { 1 })
}

fn next_partition(
    assignments: &mut [usize],
    budget: &mut ExteriorBudget,
) -> Result<bool, ExteriorError> {
    // Enumerate the permutations of this multiset of group labels exactly
    // once. Reading positions of each label yields the ordered partition.
    budget.work(
        assignments
            .len()
            .checked_mul(3)
            .ok_or(BigIntError::WorkLimit)?,
    )?;
    let Some(pivot) = assignments.windows(2).rposition(|pair| pair[0] < pair[1]) else {
        return Ok(false);
    };
    let successor = (pivot + 1..assignments.len())
        .rfind(|&index| assignments[index] > assignments[pivot])
        .expect("the ascending pair supplies a successor");
    assignments.swap(pivot, successor);
    assignments[pivot + 1..].reverse();
    Ok(true)
}
