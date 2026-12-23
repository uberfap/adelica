//! Checked dense and sparse contraction of explicit integer tensors.

use super::{Budget, DenseTensor, Error, Limits, Resource, Shape, SparseTensor};
use crate::explicit::prime_tensor::{
    PrimeDenseTensor, PrimeSparseTensor, PrimeTensorError, same_field,
};
use crate::explicit::{
    LinearValue,
    rational_tensor::{RationalDenseTensor, RationalSparseTensor},
};
use crate::{
    bigint::BigIntBudget,
    explicit::big_rational_tensor::{
        BigRationalDenseTensor, BigRationalSparseTensor, BigRationalTensorError,
    },
};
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
        let left = records(
            self.entries(),
            self.shape().extents().len(),
            &plan.left,
            budget,
        )?;
        let right = records(
            right.entries(),
            right.shape().extents().len(),
            &plan.right,
            budget,
        )?;

        // Two linear passes over the key groups: preflight the join, then emit
        // products. Refuse an over-budget Cartesian product before doing it.
        let count = checked_join_count(&left, &right, budget)?;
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

struct Record<T> {
    shared: usize,
    free: usize,
    value: T,
}

fn records<T: Copy>(
    entries: &[(usize, T)],
    input_order: usize,
    layout: &Layout,
    budget: &mut Budget,
) -> Result<Vec<Record<T>>, Error> {
    let n = entries.len();
    budget.entries(n)?;
    budget.loop_work(n, input_order.saturating_add(1))?;
    budget.sort_work(n)?;
    let mut records = budget.reserve(n)?;
    records.extend(entries.iter().copied().map(|(linear, value)| Record {
        shared: Axis::key(&layout.shared, linear),
        free: Axis::key(&layout.free, linear),
        value,
    }));
    records.sort_unstable_by_key(|entry| entry.shared);
    Ok(records)
}

fn checked_join_count<T>(
    left: &[Record<T>],
    right: &[Record<T>],
    budget: &mut Budget,
) -> Result<usize, Error> {
    budget.loop_work(left.len(), 2)?;
    budget.loop_work(right.len(), 2)?;
    let mut count = 0_usize;
    for (l, r) in Joins::new(left, right) {
        count = l
            .len()
            .checked_mul(r.len())
            .and_then(|n| count.checked_add(n))
            .ok_or(Error::LimitExceeded(Resource::Work))?;
    }
    budget.entries(count)?;
    Ok(count)
}

/// Merge two sorted shared-key streams. Every record is consumed at most once.
struct Joins<'a, T> {
    left: &'a [Record<T>],
    right: &'a [Record<T>],
}

impl<'a, T> Joins<'a, T> {
    fn new(left: &'a [Record<T>], right: &'a [Record<T>]) -> Self {
        Self { left, right }
    }

    fn take(s: &mut &'a [Record<T>], through: usize) -> &'a [Record<T>] {
        let n = s.iter().take_while(|r| r.shared <= through).count();
        let (taken, rest) = s.split_at(n);
        *s = rest;
        taken
    }
}

impl<'a, T> Iterator for Joins<'a, T> {
    type Item = (&'a [Record<T>], &'a [Record<T>]);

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

impl PrimeDenseTensor {
    /// Contract paired axes over the common prime field without narrowing residues.
    ///
    /// Free left axes precede free right axes, in their original order.
    /// No pairs gives an outer product; contracting all axes produces a
    /// scalar. Different fields never combine. Limits admit each shape and
    /// the work of every multiply-add before the dense coefficient loop.
    pub fn contract(
        &self,
        right: &Self,
        pairs: &[(usize, usize)],
        limits: Limits,
    ) -> Result<Self, PrimeTensorError> {
        self.contract_budgeted(right, pairs, &mut Budget::new(limits))
    }

    pub(crate) fn contract_budgeted(
        &self,
        right: &Self,
        pairs: &[(usize, usize)],
        budget: &mut Budget,
    ) -> Result<Self, PrimeTensorError> {
        same_field(self.field, right.field)?;
        budget.entries(self.entries.len())?;
        budget.entries(right.entries.len())?;
        let plan = Plan::new(self.shape(), right.shape(), pairs, budget)?;
        let volume = plan.shape.volume();
        let terms = volume
            .checked_mul(plan.shared_volume)
            .ok_or(Error::LimitExceeded(Resource::Work))?;
        budget.entries(volume)?;
        budget.loop_work(
            volume,
            plan.left
                .free
                .len()
                .saturating_add(plan.right.free.len())
                .saturating_add(2),
        )?;
        budget.loop_work(terms, pairs.len().saturating_mul(2).saturating_add(2))?;
        let mut entries = budget.reserve(volume)?;
        for row in 0..self.shape().volume() / plan.shared_volume {
            let left_base = Axis::offset(&plan.left.free, row);
            for column in 0..plan.right_free_volume {
                let right_base = Axis::offset(&plan.right.free, column);
                let mut sum = 0;
                for shared in 0..plan.shared_volume {
                    let l = left_base + Axis::offset(&plan.left.shared, shared);
                    let r = right_base + Axis::offset(&plan.right.shared, shared);
                    let product = self.field.multiply(self.entries[l], right.entries[r]);
                    sum = if shared == 0 {
                        product
                    } else {
                        self.field.add(sum, product)
                    };
                }
                entries.push(sum);
            }
        }
        Ok(Self {
            shape: plan.shape,
            field: self.field,
            entries,
        })
    }
}

impl PrimeSparseTensor {
    /// Contract paired axes over one field without densifying either operand.
    ///
    /// Results omit coefficients that cancel to zero in the field. The
    /// clause order is the same as [PrimeDenseTensor::contract]. Limits
    /// include the actual matched-product buffer even when outputs cancel.
    pub fn contract(
        &self,
        right: &Self,
        pairs: &[(usize, usize)],
        limits: Limits,
    ) -> Result<Self, PrimeTensorError> {
        self.contract_budgeted(right, pairs, &mut Budget::new(limits))
            .map(|(tensor, _)| tensor)
    }

    pub(crate) fn contract_budgeted(
        &self,
        right: &Self,
        pairs: &[(usize, usize)],
        budget: &mut Budget,
    ) -> Result<(Self, usize), PrimeTensorError> {
        same_field(self.field, right.field)?;
        budget.entries(self.entries.len())?;
        budget.entries(right.entries.len())?;
        let plan = Plan::new(self.shape(), right.shape(), pairs, budget)?;
        let field = self.field;
        if self.entries.is_empty() || right.entries.is_empty() {
            return Ok((
                Self {
                    shape: plan.shape,
                    field,
                    entries: Vec::new(),
                },
                0,
            ));
        }
        let left = records(
            self.entries(),
            self.shape().extents().len(),
            &plan.left,
            budget,
        )?;
        let right = records(
            right.entries(),
            right.shape().extents().len(),
            &plan.right,
            budget,
        )?;
        let count = checked_join_count(&left, &right, budget)?;
        budget.sort_work(count)?;
        budget.loop_work(count, 5)?;
        let mut products = budget.reserve(count)?;
        for (l, r) in Joins::new(&left, &right) {
            for a in l {
                for b in r {
                    products.push((
                        a.free * plan.right_free_volume + b.free,
                        field.multiply(a.value, b.value),
                    ));
                }
            }
        }
        products.sort_unstable_by_key(|x| x.0);
        let mut at = 0;
        let mut kept = 0;
        while let Some(&(offset, _)) = products.get(at) {
            let mut sum = 0;
            while let Some(&(_, v)) = products.get(at).filter(|p| p.0 == offset) {
                sum = field.add(sum, v);
                at += 1;
            }
            if sum != 0 {
                products[kept] = (offset, sum);
                kept += 1;
            }
        }
        // Release the potentially large join buffer even for a tiny result.
        // The retained prefix is canonical by construction.
        let entries = budget.copy(&products[..kept])?;
        Ok((
            Self {
                shape: plan.shape,
                field,
                entries,
            },
            count,
        ))
    }
}

impl RationalDenseTensor {
    /// Contract paired axes using reduced exact rational products and sums.
    ///
    /// Free left axes precede free right axes, in their original order.
    /// No pairs gives an outer product; contracting all axes produces a
    /// scalar. Limits admit each shape and every multiply-add before execution.
    /// A checked i128 product, addition or denominator overflow returns no
    /// result, even if a different evaluation order would fit.
    pub fn contract(
        &self,
        right: &Self,
        pairs: &[(usize, usize)],
        limits: Limits,
    ) -> Result<Self, ContractionError> {
        self.contract_budgeted(right, pairs, &mut Budget::new(limits))
    }

    pub(crate) fn contract_budgeted(
        &self,
        right: &Self,
        pairs: &[(usize, usize)],
        budget: &mut Budget,
    ) -> Result<Self, ContractionError> {
        budget.entries(self.entries.len())?;
        budget.entries(right.entries.len())?;
        let plan = Plan::new(self.shape(), right.shape(), pairs, budget)?;
        let volume = plan.shape.volume();
        let terms = volume
            .checked_mul(plan.shared_volume)
            .ok_or(Error::LimitExceeded(Resource::Work))?;
        budget.entries(volume)?;
        budget.loop_work(
            volume,
            plan.left
                .free
                .len()
                .saturating_add(plan.right.free.len())
                .saturating_add(2),
        )?;
        budget.loop_work(terms, pairs.len().saturating_mul(2).saturating_add(2))?;
        let mut entries = budget.reserve(volume)?;
        for row in 0..self.shape().volume() / plan.shared_volume {
            let left_base = Axis::offset(&plan.left.free, row);
            for column in 0..plan.right_free_volume {
                let right_base = Axis::offset(&plan.right.free, column);
                let mut sum = LinearValue::default();
                for shared in 0..plan.shared_volume {
                    let l = left_base + Axis::offset(&plan.left.shared, shared);
                    let r = right_base + Axis::offset(&plan.right.shared, shared);
                    let product = self.entries[l].multiply(right.entries[r])?;
                    sum = if shared == 0 {
                        product
                    } else {
                        sum.add(product)?
                    };
                }
                entries.push(sum);
            }
        }
        Ok(Self {
            shape: plan.shape,
            entries,
        })
    }
}

impl RationalSparseTensor {
    /// Contract paired axes over the rationals without densifying either operand.
    ///
    /// Results omit coefficients that cancel to zero. The same shared-coordinate
    /// order and checked intermediate arithmetic as [RationalDenseTensor::contract]
    /// apply. Limits include the matched-product buffer even when outputs cancel.
    pub fn contract(
        &self,
        right: &Self,
        pairs: &[(usize, usize)],
        limits: Limits,
    ) -> Result<Self, ContractionError> {
        self.contract_budgeted(right, pairs, &mut Budget::new(limits))
            .map(|(tensor, _)| tensor)
    }

    pub(crate) fn contract_budgeted(
        &self,
        right: &Self,
        pairs: &[(usize, usize)],
        budget: &mut Budget,
    ) -> Result<(Self, usize), ContractionError> {
        budget.entries(self.entries.len())?;
        budget.entries(right.entries.len())?;
        let plan = Plan::new(self.shape(), right.shape(), pairs, budget)?;
        if self.entries.is_empty() || right.entries.is_empty() {
            return Ok((
                Self {
                    shape: plan.shape,
                    entries: Vec::new(),
                },
                0,
            ));
        }
        let left = records(
            self.entries(),
            self.shape().extents().len(),
            &plan.left,
            budget,
        )?;
        let right = records(
            right.entries(),
            right.shape().extents().len(),
            &plan.right,
            budget,
        )?;
        let count = checked_join_count(&left, &right, budget)?;
        budget.sort_work(count)?;
        budget.loop_work(count, 5)?;
        let mut products = budget.reserve(count)?;
        for (l, r) in Joins::new(&left, &right) {
            for a in l {
                for b in r {
                    products.push((
                        a.free * plan.right_free_volume + b.free,
                        a.shared,
                        a.value.multiply(b.value)?,
                    ));
                }
            }
        }
        // Preserve the same contracted-coordinate order as the dense loop.
        // Unlike prime arithmetic, intermediate overflow can depend on order.
        products.sort_unstable_by_key(|x| (x.0, x.1));
        let mut at = 0;
        let mut kept = 0;
        while let Some(&(offset, _, _)) = products.get(at) {
            let mut sum = LinearValue::default();
            while let Some(&(_, _, value)) = products.get(at).filter(|p| p.0 == offset) {
                sum = sum.add(value)?;
                at += 1;
            }
            if sum.numerator() != 0 {
                products[kept] = (offset, 0, sum);
                kept += 1;
            }
        }
        let mut entries = budget.reserve(kept)?;
        entries.extend(products[..kept].iter().map(|&(i, _, value)| (i, value)));
        Ok((
            Self {
                shape: plan.shape,
                entries,
            },
            count,
        ))
    }
}

impl BigRationalDenseTensor {
    /// Sum exact products over paired, equally sized axes.
    ///
    /// Free left axes precede free right axes in their original order.
    /// No pairs is an outer product; contracting all axes produces a scalar.
    /// The explicit tensor limits preflight shape, logical coordinate work
    /// and element-header buffers. Scalar intermediate limbs and arithmetic
    /// consume the caller's separate cumulative integer budget; any failure
    /// returns no tensor, even if a different evaluation order might fit.
    pub fn contract(
        &self,
        right: &Self,
        pairs: &[(usize, usize)],
        limits: Limits,
        arithmetic: &mut BigIntBudget,
    ) -> Result<Self, BigRationalTensorError> {
        self.contract_budgeted(right, pairs, &mut Budget::new(limits), arithmetic)
    }

    pub(crate) fn contract_budgeted(
        &self,
        right: &Self,
        pairs: &[(usize, usize)],
        budget: &mut Budget,
        arithmetic: &mut BigIntBudget,
    ) -> Result<Self, BigRationalTensorError> {
        budget.entries(self.entries.len())?;
        budget.entries(right.entries.len())?;
        let plan = Plan::new(self.shape(), right.shape(), pairs, budget)?;
        self.admit_limbs_budgeted(budget, arithmetic)?;
        right.admit_limbs_budgeted(budget, arithmetic)?;
        let volume = plan.shape.volume();
        let terms = volume
            .checked_mul(plan.shared_volume)
            .ok_or(Error::LimitExceeded(Resource::Work))?;
        budget.entries(volume)?;
        budget.loop_work(
            volume,
            plan.left
                .free
                .len()
                .saturating_add(plan.right.free.len())
                .saturating_add(2),
        )?;
        budget.loop_work(terms, pairs.len().saturating_mul(2).saturating_add(2))?;
        let mut entries = budget.reserve(volume)?;
        for row in 0..self.shape().volume() / plan.shared_volume {
            let left_base = Axis::offset(&plan.left.free, row);
            for column in 0..plan.right_free_volume {
                let right_base = Axis::offset(&plan.right.free, column);
                // All dimensions are positive. The shared coordinate at
                // mixed-radix key zero contributes offset zero, even when
                // no axes are paired, so there is always a first product.
                let mut sum =
                    self.entries[left_base].checked_mul(&right.entries[right_base], arithmetic)?;
                for shared in 1..plan.shared_volume {
                    let l = left_base + Axis::offset(&plan.left.shared, shared);
                    let r = right_base + Axis::offset(&plan.right.shared, shared);
                    let product = self.entries[l].checked_mul(&right.entries[r], arithmetic)?;
                    sum = sum.checked_add(&product, arithmetic)?;
                }
                entries.push(sum);
            }
        }
        Ok(Self {
            shape: plan.shape,
            entries,
        })
    }
}

// Project a sparse operand without cloning any arbitrary-precision limbs.
fn records_ref<'a, T>(
    entries: &'a [(usize, T)],
    input_order: usize,
    layout: &Layout,
    budget: &mut Budget,
) -> Result<Vec<Record<&'a T>>, Error> {
    let count = entries.len();
    budget.entries(count)?;
    budget.loop_work(count, input_order.saturating_add(1))?;
    budget.sort_work(count)?;
    let mut records = budget.reserve(count)?;
    records.extend(entries.iter().map(|(linear, value)| Record {
        shared: Axis::key(&layout.shared, *linear),
        free: Axis::key(&layout.free, *linear),
        value,
    }));
    records.sort_unstable_by_key(|entry| entry.shared);
    Ok(records)
}

impl BigRationalSparseTensor {
    /// Contract paired axes using exact products and deterministic summation
    /// in ascending shared-coordinate order, without densifying the operands
    /// or output. The matched-product cap applies even if terms cancel.
    /// All stored input limbs must fit the current arithmetic cap, including
    /// unmatched coefficients. Any failure returns no partial tensor.
    pub fn contract(
        &self,
        right: &Self,
        pairs: &[(usize, usize)],
        limits: Limits,
        arithmetic: &mut BigIntBudget,
    ) -> Result<Self, BigRationalTensorError> {
        self.contract_budgeted(right, pairs, &mut Budget::new(limits), arithmetic)
            .map(|(tensor, _)| tensor)
    }

    pub(crate) fn contract_budgeted(
        &self,
        right: &Self,
        pairs: &[(usize, usize)],
        budget: &mut Budget,
        arithmetic: &mut BigIntBudget,
    ) -> Result<(Self, usize), BigRationalTensorError> {
        budget.entries(self.entries.len())?;
        budget.entries(right.entries.len())?;
        let plan = Plan::new(self.shape(), right.shape(), pairs, budget)?;
        self.admit_limbs_budgeted(budget, arithmetic)?;
        right.admit_limbs_budgeted(budget, arithmetic)?;
        if self.entries.is_empty() || right.entries.is_empty() {
            return Ok((
                Self {
                    shape: plan.shape,
                    entries: Vec::new(),
                },
                0,
            ));
        }

        let left = records_ref(
            self.entries(),
            self.shape().extents().len(),
            &plan.left,
            budget,
        )?;
        let right = records_ref(
            right.entries(),
            right.shape().extents().len(),
            &plan.right,
            budget,
        )?;
        let count = checked_join_count(&left, &right, budget)?;
        budget.sort_work(count)?;
        budget.loop_work(count, 7)?;
        let mut products = budget.reserve(count)?;
        for (l, r) in Joins::new(&left, &right) {
            for a in l {
                for b in r {
                    products.push((
                        a.free * plan.right_free_volume + b.free,
                        a.shared,
                        Some(a.value.checked_mul(b.value, arithmetic)?),
                    ));
                }
            }
        }
        // The (output, shared) pair uniquely identifies a joined product.
        // Consume grouped terms without cloning any limb buffers, retaining
        // only nonzero sums in an already-consumed prefix.
        products.sort_unstable_by_key(|x| (x.0, x.1));
        let mut at = 0;
        let mut kept = 0;
        while at < products.len() {
            let offset = products[at].0;
            let mut sum = products[at].2.take().expect("unconsumed matched product");
            at += 1;
            while at < products.len() && products[at].0 == offset {
                let term = products[at].2.take().expect("unconsumed matched product");
                sum = sum.checked_add(&term, arithmetic)?;
                at += 1;
            }
            if !sum.is_zero() {
                products[kept] = (offset, 0, Some(sum));
                kept += 1;
            }
        }
        let mut entries = budget.reserve(kept)?;
        entries.extend(
            products
                .into_iter()
                .take(kept)
                .map(|(offset, _, value)| (offset, value.expect("retained nonzero sum"))),
        );
        Ok((
            Self {
                shape: plan.shape,
                entries,
            },
            count,
        ))
    }
}
