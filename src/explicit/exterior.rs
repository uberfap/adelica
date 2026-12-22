//! Exact exterior basis operations and grouped determinant tensors.
//!
//! A basis vector is represented by a strictly increasing list of zero-based
//! indices. An overlap annihilates its exterior product; invalid ordered
//! subsets are errors. The degree-zero basis is the scalar one.
//!
//! See *Arithmetic Tensor Geometry*, Volume I, Definitions 5.12–5.13 and
//! Proposition 5.14, pp. 117–118. These operations do not compute a new
//! ordinary determinant or a spectral cost.

use std::{cmp::Ordering, error::Error as StandardError, fmt, mem::size_of};

use crate::bigint::{BigInt, BigIntBudget, BigIntError, BigIntLimits};

use super::storage::Budget as StorageBudget;
use super::{Error as StorageError, Limits as StorageLimits};

mod grouped_determinant;

pub use grouped_determinant::GroupedDeterminantTensor;

/// Admission and cumulative resource limits for these exact operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExteriorLimits {
    /// Largest allowed ambient basis dimension, including structural queries.
    pub max_ambient_dimension: u32,
    /// Largest allowed number of tensor groups, including zero-degree groups.
    pub max_groups: usize,
    /// Largest allowed number of nonzero entries in a materialized tensor.
    pub max_materialized_entries: usize,
    /// Shared integer limb, logical work and requested capacity limits.
    ///
    /// Work and capacity also count non-integer operations, subset buffers,
    /// and sparse output. The limb cap applies to each bounded integer.
    pub arithmetic: BigIntLimits,
}

impl Default for ExteriorLimits {
    fn default() -> Self {
        Self {
            max_ambient_dimension: 4096,
            max_groups: 128,
            max_materialized_entries: 100_000,
            arithmetic: BigIntLimits::default(),
        }
    }
}

/// A mutable budget shared by the caller's sequence of operations.
///
/// A failure never returns a partial value. Work and requested capacity
/// already charged are not refunded. Neither measures elapsed time or RSS.
#[derive(Debug)]
pub struct ExteriorBudget {
    limits: ExteriorLimits,
    arithmetic: BigIntBudget,
}

impl ExteriorBudget {
    /// Start a fresh budget.
    pub const fn new(limits: ExteriorLimits) -> Self {
        Self {
            limits,
            arithmetic: BigIntBudget::new(limits.arithmetic),
        }
    }

    /// The fixed limits of this budget.
    pub const fn limits(&self) -> ExteriorLimits {
        self.limits
    }

    /// Cumulative logical work charged to this budget.
    pub const fn work_used(&self) -> u64 {
        self.arithmetic.work_used()
    }

    /// Cumulative requested buffer capacity charged to this budget, in bytes.
    pub const fn bytes_used(&self) -> usize {
        self.arithmetic.bytes_used()
    }

    fn dimension(&self, dimension: u32) -> Result<(), ExteriorError> {
        if dimension > self.limits.max_ambient_dimension {
            Err(ExteriorError::LimitExceeded(
                ExteriorResource::AmbientDimension,
            ))
        } else {
            Ok(())
        }
    }

    fn groups(&self, count: usize) -> Result<(), ExteriorError> {
        if count > self.limits.max_groups {
            Err(ExteriorError::LimitExceeded(ExteriorResource::Groups))
        } else {
            Ok(())
        }
    }

    fn entries(&self, count: usize) -> Result<(), ExteriorError> {
        if count > self.limits.max_materialized_entries {
            Err(ExteriorError::LimitExceeded(
                ExteriorResource::MaterializedEntries,
            ))
        } else {
            Ok(())
        }
    }

    fn work(&mut self, work: usize) -> Result<(), ExteriorError> {
        self.arithmetic
            .charge_work(u64::try_from(work).map_err(|_| BigIntError::WorkLimit)?)?;
        Ok(())
    }

    fn reserve<T>(&mut self, count: usize) -> Result<Vec<T>, ExteriorError> {
        let bytes = count
            .checked_mul(size_of::<T>())
            .ok_or(BigIntError::ByteLimit)?;
        self.arithmetic.charge_bytes(bytes)?;
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(count)
            .map_err(|_| BigIntError::AllocationFailed)?;
        Ok(buffer)
    }

    fn fill<T: Copy>(&mut self, count: usize, value: T) -> Result<Vec<T>, ExteriorError> {
        self.work(count)?;
        let mut buffer = self.reserve(count)?;
        buffer.resize(count, value);
        Ok(buffer)
    }

    fn with_storage<T>(
        &mut self,
        f: impl FnOnce(&mut StorageBudget) -> Result<T, StorageError>,
    ) -> Result<T, ExteriorError> {
        // The adopted shape and COO buffers use the same remaining work/byte
        // allowance. Charge their exact usage even when a storage check fails.
        let remaining_work = self.limits.arithmetic.max_work - self.work_used();
        let remaining_bytes = self.limits.arithmetic.max_bytes - self.bytes_used();
        let mut storage = StorageBudget::new(StorageLimits {
            max_order: self.limits.max_groups,
            max_entries: self.limits.max_materialized_entries,
            max_bytes: remaining_bytes,
            max_work: usize::try_from(remaining_work).unwrap_or(usize::MAX),
        });
        let result = f(&mut storage);
        let (bytes, work) = storage.usage();
        self.arithmetic.charge_bytes(bytes)?;
        self.work(work)?;
        Ok(result?)
    }
}

/// Structural resources other than integer/work/capacity limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExteriorResource {
    /// The requested ambient basis dimension was too large.
    AmbientDimension,
    /// The requested number of tensor groups was too large.
    Groups,
    /// The exact nonzero count was greater than the requested storage cap.
    MaterializedEntries,
}

/// A checked operation failed without returning a partial tensor or count.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExteriorError {
    /// The ambient dimension, group count, or sparse entry cap was exceeded.
    LimitExceeded(ExteriorResource),
    /// The sum of the declared group degrees did not fit `u32`.
    DegreeOverflow,
    /// A subset or exterior degree was larger than the ambient dimension.
    InvalidDegree { dimension: u32, degree: u32 },
    /// A basis subset did not have the requested degree.
    WrongSubsetSize { expected: usize, actual: usize },
    /// A tuple of subsets or cut mask did not match the group count.
    WrongGroupCount { expected: usize, actual: usize },
    /// An element was not in `0..dimension`.
    ElementOutOfRange { dimension: u32, element: u32 },
    /// A subset was not strictly increasing, including duplicate entries.
    UnorderedSubset { position: usize },
    /// A subset basis index was negative or out of range.
    IndexOutOfRange,
    /// Bounded integer arithmetic, scratch allocation, or a cumulative limit failed.
    Arithmetic(BigIntError),
    /// A sparse storage extent, index, or remaining storage budget failed.
    Storage(StorageError),
}

impl fmt::Display for ExteriorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "exterior operation error: {self:?}")
    }
}

impl StandardError for ExteriorError {
    fn source(&self) -> Option<&(dyn StandardError + 'static)> {
        match self {
            Self::Arithmetic(error) => Some(error),
            Self::Storage(error) => Some(error),
            _ => None,
        }
    }
}

impl From<BigIntError> for ExteriorError {
    fn from(error: BigIntError) -> Self {
        Self::Arithmetic(error)
    }
}

impl From<StorageError> for ExteriorError {
    fn from(error: StorageError) -> Self {
        Self::Storage(error)
    }
}

fn extent(value: u32) -> Result<usize, ExteriorError> {
    usize::try_from(value).map_err(|_| StorageError::ShapeOverflow.into())
}

fn check_degree(dimension: u32, degree: u32) -> Result<(), ExteriorError> {
    if degree <= dimension {
        Ok(())
    } else {
        Err(ExteriorError::InvalidDegree { dimension, degree })
    }
}

fn check_subset(
    dimension: u32,
    indices: &[u32],
    budget: &mut ExteriorBudget,
) -> Result<(), ExteriorError> {
    let degree = u32::try_from(indices.len()).map_err(|_| ExteriorError::DegreeOverflow)?;
    check_degree(dimension, degree)?;
    budget.work(indices.len())?;
    let mut previous = None;
    for (position, &element) in indices.iter().enumerate() {
        if element >= dimension {
            return Err(ExteriorError::ElementOutOfRange { dimension, element });
        }
        if previous.is_some_and(|earlier| earlier >= element) {
            return Err(ExteriorError::UnorderedSubset { position });
        }
        previous = Some(element);
    }
    Ok(())
}

fn reduced_factors(
    mut a: u32,
    mut b: u32,
    budget: &mut ExteriorBudget,
) -> Result<(u32, u32), ExteriorError> {
    let (numerator, denominator) = (a, b);
    while b != 0 {
        budget.work(1)?;
        (a, b) = (b, a % b);
    }
    Ok((numerator / a, denominator / a))
}

fn choose(
    dimension: u32,
    degree: u32,
    budget: &mut ExteriorBudget,
) -> Result<BigInt, ExteriorError> {
    if degree > dimension {
        return Ok(BigInt::zero());
    }
    let count = degree.min(dimension - degree);
    let mut value = BigInt::from_u64(1, &mut budget.arithmetic)?;
    for step in 1..=count {
        budget.work(1)?;
        let (numerator, denominator) = reduced_factors(dimension - count + step, step, budget)?;
        // The next binomial coefficient is integral. After removing the
        // common factor, the denominator divides the current value exactly.
        if denominator != 1 {
            let divisor = BigInt::from_u64(u64::from(denominator), &mut budget.arithmetic)?;
            let (quotient, remainder) = value.checked_div_rem(&divisor, &mut budget.arithmetic)?;
            debug_assert!(remainder.is_zero());
            value = quotient;
        }
        value = value.checked_mul_u64(u64::from(numerator), &mut budget.arithmetic)?;
    }
    Ok(value)
}

fn choose_extent(
    dimension: u32,
    degree: u32,
    budget: &mut ExteriorBudget,
) -> Result<usize, ExteriorError> {
    if degree > dimension {
        return Ok(0);
    }
    let count = degree.min(dimension - degree);
    let mut value = 1usize;
    for step in 1..=count {
        budget.work(1)?;
        let (numerator, denominator) = reduced_factors(dimension - count + step, step, budget)?;
        let denominator = extent(denominator)?;
        debug_assert_eq!(value % denominator, 0);
        value = (value / denominator)
            .checked_mul(extent(numerator)?)
            .ok_or(StorageError::ShapeOverflow)?;
    }
    Ok(value)
}

/// An exact binomial coefficient, under one shared budget.
///
/// An invalid degree is rejected. Use zero-degree inputs for scalar bases.
pub fn binomial_coefficient(
    dimension: u32,
    degree: u32,
    budget: &mut ExteriorBudget,
) -> Result<BigInt, ExteriorError> {
    budget.dimension(dimension)?;
    check_degree(dimension, degree)?;
    choose(dimension, degree, budget)
}

/// A checked space whose basis consists of fixed-size ascending subsets.
///
/// Basis numbering is zero-based colexicographic order: compare the largest
/// element at which the two subsets differ. Equivalently, the index of
/// `[v₀, …, vₖ₋₁]` is `Σⱼ binomial(vⱼ, j + 1)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SubsetBasis {
    dimension: u32,
    degree: u32,
}

impl SubsetBasis {
    /// Check the ambient dimension and the chosen degree.
    pub fn new(
        dimension: u32,
        degree: u32,
        budget: &ExteriorBudget,
    ) -> Result<Self, ExteriorError> {
        budget.dimension(dimension)?;
        check_degree(dimension, degree)?;
        Ok(Self { dimension, degree })
    }

    /// The dimension of the original vector space.
    pub const fn ambient_dimension(self) -> u32 {
        self.dimension
    }

    /// The degree, also the length of a basis subset.
    pub const fn degree(self) -> u32 {
        self.degree
    }

    /// The exact size of this basis, not narrowed to machine indexing.
    pub fn cardinality(self, budget: &mut ExteriorBudget) -> Result<BigInt, ExteriorError> {
        binomial_coefficient(self.dimension, self.degree, budget)
    }

    /// The exact colexicographic index of a valid basis subset.
    pub fn index_of(
        self,
        subset: &[u32],
        budget: &mut ExteriorBudget,
    ) -> Result<BigInt, ExteriorError> {
        budget.dimension(self.dimension)?;
        let expected = extent(self.degree)?;
        if subset.len() != expected {
            return Err(ExteriorError::WrongSubsetSize {
                expected,
                actual: subset.len(),
            });
        }
        check_subset(self.dimension, subset, budget)?;
        let mut rank = BigInt::zero();
        for (i, &element) in subset.iter().enumerate() {
            budget.work(1)?;
            let next_degree = i as u32 + 1;
            let coefficient = choose(element, next_degree, budget)?;
            rank = rank.checked_add(&coefficient, &mut budget.arithmetic)?;
        }
        Ok(rank)
    }

    /// Recover the strictly ascending subset at an exact basis index.
    ///
    /// This does not enumerate earlier subsets or allocate the whole basis.
    pub fn subset_at(
        self,
        index: &BigInt,
        budget: &mut ExteriorBudget,
    ) -> Result<Vec<u32>, ExteriorError> {
        budget.dimension(self.dimension)?;
        if index.is_negative() {
            return Err(ExteriorError::IndexOutOfRange);
        }
        let count = self.cardinality(budget)?;
        if index.checked_cmp(&count, &mut budget.arithmetic)? != Ordering::Less {
            return Err(ExteriorError::IndexOutOfRange);
        }
        let mut remainder = index.checked_clone(&mut budget.arithmetic)?;
        let mut subset = budget.fill(extent(self.degree)?, 0)?;
        let mut ceiling = self.dimension;
        for degree in (1..=self.degree).rev() {
            budget.work(1)?;
            let mut low = degree - 1;
            let mut high = ceiling - 1;
            while low < high {
                budget.work(1)?;
                let candidate = low + (high - low).div_ceil(2);
                let skipped = choose(candidate, degree, budget)?;
                if skipped.checked_cmp(&remainder, &mut budget.arithmetic)? == Ordering::Greater {
                    high = candidate - 1;
                } else {
                    low = candidate;
                }
            }
            subset[(degree - 1) as usize] = low;
            let skipped = choose(low, degree, budget)?;
            remainder = remainder.checked_sub(&skipped, &mut budget.arithmetic)?;
            ceiling = low;
        }
        debug_assert!(remainder.is_zero());
        Ok(subset)
    }
}

fn inverted_pair(
    left: &[u32],
    right: &[u32],
    budget: &mut ExteriorBudget,
) -> Result<Option<bool>, ExteriorError> {
    budget.work(1)?;
    if left.is_empty() || right.is_empty() {
        return Ok(Some(false));
    }
    budget.work(
        left.len()
            .checked_add(right.len())
            .ok_or(BigIntError::WorkLimit)?,
    )?;
    let (mut i, mut j) = (0, 0);
    let mut odd = false;
    while i < left.len() && j < right.len() {
        match left[i].cmp(&right[j]) {
            Ordering::Less => i += 1,
            Ordering::Equal => return Ok(None),
            Ordering::Greater => {
                // All remaining left entries exceed the current right entry.
                odd ^= (left.len() - i) & 1 != 0;
                j += 1;
            }
        }
    }
    Ok(Some(odd))
}

/// The exact product of two exterior basis vectors.
#[derive(Debug, Eq, PartialEq)]
pub enum ExteriorBasisProduct {
    /// A common basis index annihilates the product.
    Zero,
    /// A single signed basis vector.
    Term {
        /// Its integral coefficient, either `1` or `-1`.
        sign: i8,
        /// The strictly ascending union of the two operands.
        subset: Vec<u32>,
    },
}

/// Multiply two exterior basis vectors, keeping the graded sign.
///
/// The inputs are individual basis subsets, not sums of basis vectors.
/// Validate both before distinguishing overlap (mathematical zero) from
/// malformed input. In characteristic two, the two nonzero signs coincide.
pub fn exterior_basis_product(
    dimension: u32,
    left: &[u32],
    right: &[u32],
    budget: &mut ExteriorBudget,
) -> Result<ExteriorBasisProduct, ExteriorError> {
    budget.dimension(dimension)?;
    check_subset(dimension, left, budget)?;
    check_subset(dimension, right, budget)?;
    let Some(odd) = inverted_pair(left, right, budget)? else {
        return Ok(ExteriorBasisProduct::Zero);
    };
    let len = left
        .len()
        .checked_add(right.len())
        .ok_or(BigIntError::WorkLimit)?;
    budget.work(len)?;
    let mut subset = budget.reserve(len)?;
    let (mut i, mut j) = (0, 0);
    while i < left.len() && j < right.len() {
        if left[i] < right[j] {
            subset.push(left[i]);
            i += 1;
        } else {
            subset.push(right[j]);
            j += 1;
        }
    }
    subset.extend_from_slice(&left[i..]);
    subset.extend_from_slice(&right[j..]);
    Ok(ExteriorBasisProduct::Term {
        sign: if odd { -1 } else { 1 },
        subset,
    })
}
