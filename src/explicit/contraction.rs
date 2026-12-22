//! Checked dense and sparse contraction of explicit integer tensors.

use super::{Budget, DenseTensor, Error, Limits, Resource, Shape, SparseTensor};
use std::fmt;

/// The operand to which an axis validation error refers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ContractionSide {
    Left,
    Right,
}

/// Invalid axis pairs, or an arithmetic or resource error from explicit storage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ContractionError {
    /// An axis is not present in the named operand.
    AxisOutOfRange {
        side: ContractionSide,
        axis: usize,
        order: usize,
    },
    /// An axis was named in more than one pair.
    DuplicateAxis { side: ContractionSide, axis: usize },
    /// The two axes in a pair have different lengths.
    ExtentMismatch {
        left_axis: usize,
        right_axis: usize,
        left_extent: usize,
        right_extent: usize,
    },
    /// A shape, arithmetic, allocation or resource error.
    Storage(Error),
}

impl From<Error> for ContractionError {
    fn from(value: Error) -> Self {
        Self::Storage(value)
    }
}

impl fmt::Display for ContractionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "explicit tensor contraction error: {self:?}")
    }
}

impl std::error::Error for ContractionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            _ => None,
        }
    }
}

impl DenseTensor {
    /// Sum products over the given pairs of (left axis, right axis).
    ///
    /// Unpaired left axes come first, then unpaired right axes, each in input
    /// order. Pair order does not affect the result. No pairs means outer
    /// product; pairing all axes on both sides gives a scalar (shape `[]`).
    /// Rank-zero inputs use the same rules as other inputs.
    ///
    /// Products and sums are exact. A final coefficient outside `i64` returns
    /// [`Error::ArithmeticOverflow`] and no result. Output entries and estimated
    /// work for every multiply-add are admitted before the dense loop begins.
    pub fn contract(
        &self,
        right: &Self,
        axis_pairs: &[(usize, usize)],
        limits: Limits,
    ) -> Result<Self, ContractionError> {
        self.contract_budgeted(right, axis_pairs, &mut Budget::new(limits))
    }

    pub(crate) fn contract_budgeted(
        &self,
        right: &Self,
        axis_pairs: &[(usize, usize)],
        budget: &mut Budget,
    ) -> Result<Self, ContractionError> {
        let plan = Plan::new(self.shape(), right.shape(), axis_pairs, budget)?;
        let volume = plan.shape.volume();
        let terms = volume
            .checked_mul(plan.shared_volume)
            .ok_or(Error::LimitExceeded(Resource::Work))?;
        budget.entries(volume)?;
        budget.loop_work(volume, plan.left.free.len() + plan.right.free.len() + 2)?;
        budget.loop_work(terms, axis_pairs.len().saturating_mul(2).saturating_add(2))?;
        let mut entries = budget.reserve(volume)?;
        for row in 0..self.shape().volume() / plan.shared_volume {
            let left_base = Axis::offset(&plan.left.free, row);
            for column in 0..plan.right_free_volume {
                let right_base = Axis::offset(&plan.right.free, column);
                let mut sum = WideSum::default();
                for shared in 0..plan.shared_volume {
                    let l = left_base + Axis::offset(&plan.left.shared, shared);
                    let r = right_base + Axis::offset(&plan.right.shared, shared);
                    sum.add(i128::from(self.entries[l]) * i128::from(right.entries[r]));
                }
                entries.push(sum.finish()?);
            }
        }
        Ok(Self {
            shape: plan.shape,
            entries,
        })
    }
}

impl SparseTensor {
    /// Contract two sparse tensors, keeping sorted offsets and omitting zeros.
    ///
    /// The axes, output order and exact arithmetic follow
    /// [`DenseTensor::contract`]. Only nonzero entries with equal contracted
    /// coordinates are joined. No ambient dense tensor is allocated.
    ///
    /// Per-call limits cover scratch entries as well as output, including one
    /// temporary product per matched pair of stored entries. A large join can
    /// therefore exceed limits even when cancellations leave a small result.
    pub fn contract(
        &self,
        right: &Self,
        axis_pairs: &[(usize, usize)],
        limits: Limits,
    ) -> Result<Self, ContractionError> {
        self.contract_budgeted(right, axis_pairs, &mut Budget::new(limits))
            .map(|(tensor, _)| tensor)
    }

    pub(crate) fn contract_budgeted(
        &self,
        right: &Self,
        axis_pairs: &[(usize, usize)],
        budget: &mut Budget,
    ) -> Result<(Self, usize), ContractionError> {
        let plan = Plan::new(self.shape(), right.shape(), axis_pairs, budget)?;
        if self.entries.is_empty() || right.entries.is_empty() {
            return Ok((
                Self::from_sorted_entries(plan.shape, Vec::new(), budget)?,
                0,
            ));
        }
        let left = records(self, &plan.left, budget)?;
        let right = records(right, &plan.right, budget)?;

        // Two linear passes over the key groups: preflight the join, then emit
        // products. Refuse an over-budget Cartesian product before doing it.
        budget.loop_work(left.len(), 2)?;
        budget.loop_work(right.len(), 2)?;
        let mut count = 0_usize;
        for (l, r) in Joins::new(&left, &right) {
            count = l
                .len()
                .checked_mul(r.len())
                .and_then(|n| count.checked_add(n))
                .ok_or(Error::LimitExceeded(Resource::Work))?;
        }
        budget.entries(count)?;
        budget.sort_work(count)?;
        budget.loop_work(count, 5)?;
        let mut products = budget.reserve(count)?;
        for (l, r) in Joins::new(&left, &right) {
            for a in l {
                for b in r {
                    products.push((
                        a.free * plan.right_free_volume + b.free,
                        i128::from(a.value) * i128::from(b.value),
                    ));
                }
            }
        }
        products.sort_unstable_by_key(|x| x.0);
        let kept = combine_products(&mut products)?;
        let mut entries = budget.reserve(kept)?;
        entries.extend(products[..kept].iter().map(|&(i, v)| {
            // combine_products checked and narrowed every retained sum.
            (i, v as i64)
        }));
        Ok((
            Self::from_sorted_entries(plan.shape, entries, budget)?,
            count,
        ))
    }
}

/// A signed two-word accumulator. An i64 product fits in i128; each output
/// adds at most one term per shared coordinate (at most usize::MAX), since
/// each input coordinate is unique. Thus the
/// absolute sum of even the prefixes is bounded by 2^126 * usize::MAX, which
/// fits the two words. Narrow only after all cancellation has taken place.
#[derive(Default)]
struct WideSum {
    low: u128,
    high: i128,
}

impl WideSum {
    fn add(&mut self, term: i128) {
        let (low, carry) = self.low.overflowing_add(term as u128);
        self.low = low;
        self.high += i128::from(carry) - i128::from(term < 0);
    }

    fn finish(self) -> Result<i64, Error> {
        let low = self.low as i128;
        if self.high != if low < 0 { -1 } else { 0 } {
            return Err(Error::ArithmeticOverflow);
        }
        i64::try_from(low).map_err(|_| Error::ArithmeticOverflow)
    }
}

struct Plan {
    shape: Shape,
    shared_volume: usize,
    right_free_volume: usize,
    left: Layout,
    right: Layout,
}

impl Plan {
    fn new(
        left: &Shape,
        right: &Shape,
        pairs: &[(usize, usize)],
        budget: &mut Budget,
    ) -> Result<Self, ContractionError> {
        let l = left.extents();
        let r = right.extents();
        budget.order(l.len())?;
        budget.order(r.len())?;
        budget.loop_work(l.len(), 5)?;
        budget.loop_work(r.len(), 5)?;
        budget.loop_work(pairs.len(), 2)?;
        let mut used_left = budget.zeros(l.len())?;
        let mut used_right = budget.zeros(r.len())?;
        let mut shared_volume = 1;
        for &(i, j) in pairs {
            let le = mark_axis(l, &mut used_left, i, ContractionSide::Left)?;
            let re = mark_axis(r, &mut used_right, j, ContractionSide::Right)?;
            if le != re {
                return Err(ContractionError::ExtentMismatch {
                    left_axis: i,
                    right_axis: j,
                    left_extent: le,
                    right_extent: re,
                });
            }
            // Paired left axes are unique, so this is a subset of its volume.
            shared_volume *= le;
        }

        let left_free = l.len() - pairs.len();
        let right_free = r.len() - pairs.len();
        budget.order(left_free + right_free)?;
        let mut extents = budget.reserve(left_free + right_free)?;
        extents.extend(
            l.iter()
                .zip(used_left.iter())
                .chain(r.iter().zip(used_right.iter()))
                .filter_map(|(&n, &used)| (!used).then_some(n)),
        );
        let shape = Shape::checked(&extents, budget)?;
        let left = Layout::new(l, &used_left, pairs.iter().map(|p| p.0), budget)?;
        let right_layout = Layout::new(r, &used_right, pairs.iter().map(|p| p.1), budget)?;
        Ok(Self {
            shape,
            shared_volume,
            right_free_volume: right.volume() / shared_volume,
            left,
            right: right_layout,
        })
    }
}

fn mark_axis(
    extents: &[usize],
    used: &mut [bool],
    axis: usize,
    side: ContractionSide,
) -> Result<usize, ContractionError> {
    let Some(&size) = extents.get(axis) else {
        return Err(ContractionError::AxisOutOfRange {
            side,
            axis,
            order: extents.len(),
        });
    };
    if std::mem::replace(&mut used[axis], true) {
        return Err(ContractionError::DuplicateAxis { side, axis });
    }
    Ok(size)
}

#[derive(Clone, Copy, Default)]
struct Axis {
    extent: usize,
    stride: usize,
}

impl Axis {
    /// Pack selected coordinates into a key in the supplied axis order.
    fn key(axes: &[Self], linear: usize) -> usize {
        axes.iter()
            .fold(0, |key, a| key * a.extent + linear / a.stride % a.extent)
    }

    /// Convert a mixed-radix key into its contribution to the input offset.
    fn offset(axes: &[Self], mut key: usize) -> usize {
        let mut offset = 0;
        for a in axes.iter().rev() {
            offset += key % a.extent * a.stride;
            key /= a.extent;
        }
        offset
    }
}

struct Layout {
    free: Vec<Axis>,
    shared: Vec<Axis>,
}

impl Layout {
    fn new(
        extents: &[usize],
        used: &[bool],
        paired: impl ExactSizeIterator<Item = usize>,
        budget: &mut Budget,
    ) -> Result<Self, Error> {
        let mut all_axes = budget.zeros(extents.len())?;
        let mut stride = 1;
        for (&extent, a) in extents.iter().zip(&mut all_axes).rev() {
            *a = Axis { extent, stride };
            stride *= extent;
        }
        let mut free = budget.reserve(extents.len() - paired.len())?;
        free.extend(
            all_axes
                .iter()
                .zip(used)
                .filter_map(|(&a, &used)| (!used).then_some(a)),
        );
        let mut shared = budget.reserve(paired.len())?;
        shared.extend(paired.map(|i| all_axes[i]));
        Ok(Self { free, shared })
    }
}

struct Record {
    shared: usize,
    free: usize,
    value: i64,
}

fn records(
    tensor: &SparseTensor,
    layout: &Layout,
    budget: &mut Budget,
) -> Result<Vec<Record>, Error> {
    let n = tensor.entries().len();
    budget.entries(n)?;
    budget.loop_work(n, tensor.shape().extents().len().saturating_add(1))?;
    budget.sort_work(n)?;
    let mut records = budget.reserve(n)?;
    records.extend(tensor.iter_nonzero().map(|(linear, value)| Record {
        shared: Axis::key(&layout.shared, linear),
        free: Axis::key(&layout.free, linear),
        value,
    }));
    records.sort_unstable_by_key(|entry| entry.shared);
    Ok(records)
}

/// Merge two sorted shared-key streams. Every record is consumed at most once.
struct Joins<'a> {
    left: &'a [Record],
    right: &'a [Record],
}

impl<'a> Joins<'a> {
    fn new(left: &'a [Record], right: &'a [Record]) -> Self {
        Self { left, right }
    }

    fn take(s: &mut &'a [Record], through: usize) -> &'a [Record] {
        let n = s.iter().take_while(|r| r.shared <= through).count();
        let (taken, rest) = s.split_at(n);
        *s = rest;
        taken
    }
}

impl<'a> Iterator for Joins<'a> {
    type Item = (&'a [Record], &'a [Record]);

    fn next(&mut self) -> Option<Self::Item> {
        use std::cmp::Ordering;
        loop {
            let l = self.left.first()?.shared;
            let r = self.right.first()?.shared;
            match l.cmp(&r) {
                Ordering::Less => {
                    // Do not eat records belonging to the next matched group.
                    Self::take(&mut self.left, r - 1);
                }
                Ordering::Equal => {
                    return Some((
                        Self::take(&mut self.left, l),
                        Self::take(&mut self.right, r),
                    ));
                }
                Ordering::Greater => {
                    Self::take(&mut self.right, l - 1);
                }
            }
        }
    }
}

fn combine_products(products: &mut [(usize, i128)]) -> Result<usize, Error> {
    let mut at = 0;
    let mut kept = 0;
    while let Some(&(offset, _)) = products.get(at) {
        let mut sum = WideSum::default();
        while let Some(&(_, value)) = products.get(at).filter(|p| p.0 == offset) {
            sum.add(value);
            at += 1;
        }
        let value = sum.finish()?;
        if value != 0 {
            products[kept] = (offset, i128::from(value));
            kept += 1;
        }
    }
    Ok(kept)
}
