//! Opt-in outward bounds for checked structured planar costs.
//! Every finite binary64 endpoint denotes its exact dyadic value.
//! Existing estimate APIs are unchanged. This module treats each coordinate
//! as the exact value stored in the input binary64 representation. It does
//! not account for measurement or coordinate conversion error.
//!
//! A 3–4–5 wire length has an exact enclosure:
//!
//! ```
//! use tensor_geometry::{Point, certified_costs::distance};
//! let a = Point::new(0.0, 0.0).unwrap();
//! let b = Point::new(3.0, 4.0).unwrap();
//! let d = distance(a, b).unwrap();
//! assert_eq!((d.lower(), d.upper()), (5.0, 5.0));
//! ```

#![doc = include_str!("PROOF.md")]

use crate::expression::{CircuitError, ExpressionPlan, NodeId, Op, PlacementId};
use crate::{Point, convex_hull};
use std::collections::HashMap;
use std::fmt;
use std::num::NonZeroU128;

mod cut_length;
mod logarithm;
mod wide;

pub(crate) use cut_length::CutLengthSum;
use logarithm::{EXP_GRID_BITS, MANTISSA_BITS, integer_log2, negative_exp2_fraction, scaled_log2};
use wide::Wide;

/// A closed interval with finite, nonnegative binary64 endpoints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Enclosure {
    lower: f64,
    upper: f64,
}

impl Enclosure {
    /// Form an interval from caller-supplied finite, ordered, nonnegative
    /// binary64 endpoints. This validates their shape, not any external
    /// claim that the endpoints bound a particular quantity.
    pub fn from_bounds(lower: f64, upper: f64) -> Result<Self, EnclosureError> {
        if lower.is_finite() && upper.is_finite() && lower >= 0. && lower <= upper {
            Ok(Self {
                lower: if lower == 0. { 0. } else { lower },
                upper: if upper == 0. { 0. } else { upper },
            })
        } else {
            Err(EnclosureError::InvalidEndpoint)
        }
    }

    /// Enclose an exact, nonnegative finite binary64 input.
    pub fn exact(value: f64) -> Result<Self, EnclosureError> {
        Self::from_bounds(value, value)
    }

    pub(crate) fn thin(value: f64) -> Self {
        Self {
            lower: value,
            upper: value,
        }
    }

    /// The nonnegative lower endpoint.
    pub fn lower(self) -> f64 {
        self.lower
    }

    /// The finite upper endpoint.
    pub fn upper(self) -> f64 {
        self.upper
    }

    /// The outward exact-dyadic sum of two nonnegative intervals.
    pub fn checked_add(self, rhs: Self) -> Result<Self, EnclosureError> {
        endpoint_bounds(self, rhs, wide::add)
    }

    /// The outward exact-dyadic product of two nonnegative intervals.
    pub fn checked_mul(self, rhs: Self) -> Result<Self, EnclosureError> {
        endpoint_bounds(self, rhs, wide::mul)
    }

    /// Enclose the quotient of nonnegative inputs with a strictly positive
    /// divisor. Compare integer products exactly rather than assuming
    /// correct rounding of a platform calculation.
    ///
    /// Reports division by zero for an exact zero divisor, or
    /// [EnclosureError::UnresolvedDenominator] when the divisor interval
    /// contains both zero and positive numbers.
    pub fn checked_div(self, rhs: Self) -> Result<Self, EnclosureError> {
        if rhs.upper == 0. {
            return Err(EnclosureError::DivisionByZero);
        }
        if rhs.lower == 0. {
            return Err(EnclosureError::UnresolvedDenominator);
        }
        let lower = wide::div(self.lower, rhs.upper)
            .ok_or(EnclosureError::Unrepresentable)?
            .0;
        let upper = wide::div(self.upper, rhs.lower)
            .ok_or(EnclosureError::UnresolvedUpperBound)?
            .1;
        Ok(Self { lower, upper })
    }

    /// Enclose max(0, x - y), allowing overlapping input intervals.
    /// This does not claim that the unclamped difference is nonnegative.
    pub fn nonnegative_difference(self, rhs: Self) -> Self {
        Self {
            lower: wide::positive_difference(self.lower, rhs.upper).0,
            upper: wide::positive_difference(self.upper, rhs.lower).1,
        }
    }

    /// Enclose the binary logarithm on an input interval wholly at or
    /// above one. Smaller inputs cannot be represented in this type's
    /// nonnegative output domain.
    pub fn checked_log2(self) -> Result<Self, EnclosureError> {
        if self.lower < 1. {
            return Err(EnclosureError::LogDomain);
        }
        let log = |endpoint| {
            let (m, s) = wide::parts(endpoint);
            scaled_log2(&Wide::shifted(m, s), 1074)
        };
        let lower = log(self.lower);
        if self.lower == self.upper {
            return Ok(lower);
        }
        Ok(Self {
            lower: lower.lower,
            upper: log(self.upper).upper,
        })
    }
}

/// Why a finite enclosure could not be returned. Only
/// [Self::Unrepresentable] proves overflow.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EnclosureError {
    EmptyPlacement,
    InvalidEndpoint,
    DivisionByZero,
    UnresolvedDenominator,
    LogDomain,
    WorkLimitExceeded { limit: usize },
    Unrepresentable,
    UnresolvedUpperBound,
    Structure(CircuitError),
}

impl fmt::Display for EnclosureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPlacement => f.write_str("a placement needs at least one point"),
            Self::InvalidEndpoint => {
                f.write_str("interval endpoints must be finite, ordered and nonnegative")
            }
            Self::DivisionByZero => f.write_str("the divisor is exactly zero"),
            Self::UnresolvedDenominator => f.write_str("the divisor interval includes zero"),
            Self::LogDomain => {
                f.write_str("a nonnegative log interval requires inputs at or above one")
            }
            Self::WorkLimitExceeded { limit } => {
                write!(f, "enclosure work exceeds its budget of {limit}")
            }
            Self::Unrepresentable => f.write_str("the quantity is larger than f64::MAX"),
            Self::UnresolvedUpperBound => f.write_str("no finite upper endpoint was certified"),
            Self::Structure(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for EnclosureError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Structure(error) => Some(error),
            _ => None,
        }
    }
}

impl From<CircuitError> for EnclosureError {
    fn from(error: CircuitError) -> Self {
        Self::Structure(error)
    }
}

/// Bounds the graph and geometry visited by an enclosure computation.
/// The meter charges one unit per root request, reachable node, listed
/// child edge, and input site of a required placement. A cached placement
/// is charged once. This counts abstract work; it does not promise a wall
/// time or allocation size for sorting and fixed-width arithmetic.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CertificationLimits {
    /// Maximum abstract work charged before reporting exhaustion.
    pub max_work: usize,
}

impl CertificationLimits {
    /// Set a caller-selected abstract work budget.
    pub const fn new(max_work: usize) -> Self {
        Self { max_work }
    }

    /// Apply no additional practical bound beyond addressable work.
    pub const UNBOUNDED: Self = Self::new(usize::MAX);
}

impl Default for CertificationLimits {
    fn default() -> Self {
        Self::new(1_000_000)
    }
}

pub(crate) struct CertificationBudget {
    limit: usize,
    remaining: usize,
}

impl CertificationBudget {
    pub(crate) fn new(limits: CertificationLimits) -> Self {
        Self {
            limit: limits.max_work,
            remaining: limits.max_work,
        }
    }

    pub(crate) fn charge(&mut self, work: usize) -> Result<(), EnclosureError> {
        self.remaining = self
            .remaining
            .checked_sub(work)
            .ok_or(EnclosureError::WorkLimitExceeded { limit: self.limit })?;
        Ok(())
    }
}

fn endpoint_bounds(
    first: Enclosure,
    second: Enclosure,
    operation: impl Fn(f64, f64) -> Option<(f64, f64)>,
) -> Result<Enclosure, EnclosureError> {
    let low = operation(first.lower, second.lower).ok_or(EnclosureError::Unrepresentable)?;
    let high = if (first.lower, second.lower) == (first.upper, second.upper) {
        low
    } else {
        operation(first.upper, second.upper).ok_or(EnclosureError::UnresolvedUpperBound)?
    };
    Ok(Enclosure {
        lower: low.0,
        upper: high.1,
    })
}

fn accumulate_squared_difference(a: f64, b: f64, pos: &mut Wide, neg: &mut Wide) {
    let (m, s) = wide::parts(a);
    let (n, t) = wide::parts(b);
    pos.add_shifted(m * m, 2 * s);
    pos.add_shifted(n * n, 2 * t);
    if a.is_sign_negative() == b.is_sign_negative() {
        neg.add_shifted(m * n, s + t + 1);
    } else {
        pos.add_shifted(m * n, s + t + 1);
    }
}

/// Return the tight finite binary64 interval around the Euclidean distance
/// between two exactly represented finite points, or prove overflow.
pub fn distance(a: Point, b: Point) -> Result<Enclosure, EnclosureError> {
    let (ax, ay) = a.coordinates();
    let (bx, by) = b.coordinates();
    let mut squared = Wide::zero();
    let mut neg = Wide::zero();
    accumulate_squared_difference(ax, bx, &mut squared, &mut neg);
    accumulate_squared_difference(ay, by, &mut squared, &mut neg);
    squared.sub_assign(&neg);
    let (lower, upper) = wide::bracket(|x| {
        let (m, s) = wide::parts(x);
        squared.cmp(&Wide::shifted(m * m, 2 * s))
    })
    .ok_or(EnclosureError::Unrepresentable)?;
    Ok(Enclosure { lower, upper })
}

/// Enclose half the perimeter of the exact convex hull of finite sites.
/// Singleton hulls cost zero. A segment uses its endpoint distance.
pub fn half_perimeter(sites: &[Point]) -> Result<Enclosure, EnclosureError> {
    half_perimeter_with_limits(sites, CertificationLimits::default())
}

/// Enclose the half-perimeter subject to an explicit site-work budget.
pub fn half_perimeter_with_limits(
    sites: &[Point],
    limits: CertificationLimits,
) -> Result<Enclosure, EnclosureError> {
    half_perimeter_with_budget(sites, &mut CertificationBudget::new(limits))
}

pub(crate) fn half_perimeter_with_budget(
    sites: &[Point],
    budget: &mut CertificationBudget,
) -> Result<Enclosure, EnclosureError> {
    budget.charge(sites.len())?;
    half_perimeter_unmetered(sites)
}

fn half_perimeter_unmetered(sites: &[Point]) -> Result<Enclosure, EnclosureError> {
    let hull = convex_hull(sites);
    match hull.as_slice() {
        [] => Err(EnclosureError::EmptyPlacement),
        [_] => Ok(Enclosure::thin(0.)),
        [first, last] => distance(*first, *last),
        _ => {
            let (mut lo, mut hi) = (Wide::zero(), Wide::zero());
            let mut last = *hull.last().unwrap();
            for point in hull {
                // In any polygon the sum of the other edges is at least
                // this edge, so an overflowing edge proves overflow of
                // the half-perimeter, not merely of an intermediate sum.
                let edge = distance(last, point)?;
                wide::add_float(&mut lo, edge.lower);
                wide::add_float(&mut hi, edge.upper);
                last = point;
            }
            let lower = wide::round(&lo, 1)
                .ok_or(EnclosureError::Unrepresentable)?
                .0;
            let upper = wide::round(&hi, 1)
                .ok_or(EnclosureError::UnresolvedUpperBound)?
                .1;
            Ok(Enclosure { lower, upper })
        }
    }
}

/// Enclose the base-2 logarithm of a positive integer without libm.
pub fn log2_integer(count: NonZeroU128) -> Enclosure {
    integer_log2(&Wide::shifted(count.get(), 0))
}

/// Enclose the geometric cost of a single shared index.
pub fn shared_index(sites: &[Point], count: NonZeroU128) -> Result<Enclosure, EnclosureError> {
    shared_index_with_limits(sites, count, CertificationLimits::default())
}

/// Enclose shared-index cost subject to an explicit site-work budget.
pub fn shared_index_with_limits(
    sites: &[Point],
    count: NonZeroU128,
    limits: CertificationLimits,
) -> Result<Enclosure, EnclosureError> {
    if sites.is_empty() {
        return Err(EnclosureError::EmptyPlacement);
    }
    if count.get() == 1 {
        return Ok(Enclosure::thin(0.));
    }
    half_perimeter_with_limits(sites, limits)?.checked_mul(log2_integer(count))
}

/// Evaluate finite nonnegative enclosures for the requested roots of a
/// checked planar expression plan. Return no partial results on failure.
///
/// Mixed block sums use monotone upper and lower bounds, not a numerically
/// tight log-sum-exp evaluator. See the derivation in the research note.
pub fn evaluate(plan: &ExpressionPlan<'_>) -> Result<Vec<Enclosure>, EnclosureError> {
    evaluate_with_limits(plan, CertificationLimits::default())
}

/// Enclose all requested costs, with an explicit work budget. Errors return
/// no partial result. The supplied plan has already separately bounded or
/// constructed the reachable graph.
pub fn evaluate_with_limits(
    plan: &ExpressionPlan<'_>,
    limits: CertificationLimits,
) -> Result<Vec<Enclosure>, EnclosureError> {
    evaluate_with_budget(plan, &mut CertificationBudget::new(limits))
}

pub(crate) fn evaluate_with_budget(
    plan: &ExpressionPlan<'_>,
    budget: &mut CertificationBudget,
) -> Result<Vec<Enclosure>, EnclosureError> {
    budget.charge(plan.roots().len())?;
    budget.charge(plan.node_ids().len())?;
    let mut values = HashMap::<NodeId, Enclosure>::with_capacity(plan.node_ids().len());
    let mut scales = HashMap::<PlacementId, Enclosure>::new();
    let arena = plan.arena();
    for &id in plan.node_ids() {
        let view = arena.node(id)?;
        let edges = match view.op {
            Op::Unit | Op::Diagonal { .. } => 0,
            Op::Lift { .. } | Op::Power { .. } => 1,
            Op::Product { children } => children.len(),
            Op::BlockSum { terms } => terms.len(),
        };
        budget.charge(edges)?;
        let mut scale = || -> Result<Enclosure, EnclosureError> {
            if let Some(&known) = scales.get(&view.placement) {
                return Ok(known);
            }
            let sites = arena.placement_sites(view.placement)?;
            budget.charge(sites.len())?;
            let points: Vec<_> = sites
                .iter()
                .map(|site| arena.points()[site.index()])
                .collect();
            let known = half_perimeter_unmetered(&points)?;
            scales.insert(view.placement, known);
            Ok(known)
        };
        let result = match view.op {
            Op::Unit => Enclosure::thin(0.),
            Op::Diagonal { cardinality } if cardinality.get() == 1 => Enclosure::thin(0.),
            Op::Diagonal { cardinality } => {
                let count = NonZeroU128::from(*cardinality);
                scale()?.checked_mul(log2_integer(count))?
            }
            Op::Lift { child } => values[child],
            Op::Power { child, copies } if copies.get() == 1 => values[child],
            Op::Power { child, copies } => {
                let child = values[child];
                let lower = wide::times_integer(child.lower, copies.get())
                    .ok_or(EnclosureError::Unrepresentable)?
                    .0;
                let upper = wide::times_integer(child.upper, copies.get())
                    .ok_or(EnclosureError::UnresolvedUpperBound)?
                    .1;
                Enclosure { lower, upper }
            }
            Op::Product { children } => {
                let mut lower = Wide::zero();
                let mut upper = Wide::zero();
                for child in children {
                    let child = values[child];
                    wide::add_float(&mut lower, child.lower);
                    wide::add_float(&mut upper, child.upper);
                }
                let lower = wide::round(&lower, 0)
                    .ok_or(EnclosureError::Unrepresentable)?
                    .0;
                let upper = wide::round(&upper, 0)
                    .ok_or(EnclosureError::UnresolvedUpperBound)?
                    .1;
                Enclosure { lower, upper }
            }
            Op::BlockSum { terms } if terms.len() == 1 && terms[0].copies.get() == 1 => {
                values[&terms[0].child]
            }
            Op::BlockSum { terms } => block_bound(scale()?, || {
                terms.iter().map(|term| (values[&term.child], term.copies))
            })?,
        };
        values.insert(id, result);
    }
    Ok(plan.roots().iter().map(|id| values[id]).collect())
}

// Exact conservative bounds in real arithmetic for S=sum c_i 2^(h_i/a):
// S>=C*2^(min h_i/a), S>=c_i*2^(h_i/a), S<=C*2^(max h_i/a).
// At most 2^64 explicitly listed terms, each with a count < 2^128.
// The capped upper mass of all discarded lower terms is thus < 2^-64.
const MASS_SHIFT: usize = 256;
const EXP_GRID: usize = 1 << EXP_GRID_BITS;
const MAX_OFFSET: usize = MASS_SHIFT * EXP_GRID;

fn block_bound<I>(scale: Enclosure, terms: impl Fn() -> I) -> Result<Enclosure, EnclosureError>
where
    I: Iterator<Item = (Enclosure, NonZeroU128)>,
{
    if scale.upper == 0. {
        return Ok(Enclosure::thin(0.));
    }
    let mut counts = Wide::zero();
    let (mut min_low, mut max_low, mut max_high, mut individual_low) =
        (f64::MAX, 0_f64, 0_f64, 0_f64);
    for (child, count) in terms() {
        counts.add_shifted(count.get(), 0);
        min_low = min_low.min(child.lower);
        max_low = max_low.max(child.lower);
        max_high = max_high.max(child.upper);
        let log = log2_integer(count);
        individual_low =
            individual_low.max(lower_shifted_sum(child.lower, scale.lower, log.lower)?);
    }
    let log_total = integer_log2(&counts);
    let mut lower = individual_low.max(lower_shifted_sum(min_low, scale.lower, log_total.lower)?);
    let (mut lower_mass, mut upper_mass) = (Wide::zero(), Wide::zero());
    for (child, count) in terms() {
        // At the lower anchor, take the least grid offset whose gap is
        // not smaller than the required gap, or omit the term.
        if let Some(offset) = lower_offset(child.lower, scale.lower, max_low) {
            let parts = negative_exp2_fraction(offset % EXP_GRID);
            lower_mass.add_scaled_count(count.get(), parts.0, MASS_SHIFT - offset / EXP_GRID);
        }
        // At the upper anchor, take the greatest capped grid offset whose
        // gap is no larger than the required gap.
        let offset = upper_offset(child.upper, scale.upper, max_high);
        let parts = negative_exp2_fraction(offset % EXP_GRID);
        upper_mass.add_scaled_count(count.get(), parts.1, MASS_SHIFT - offset / EXP_GRID);
    }
    // A term attains each anchor and contributes at least one, so
    // both exact dyadic masses are >= 1. Their logarithms are nonnegative.
    let low_log = scaled_log2(&lower_mass, MASS_SHIFT + MANTISSA_BITS);
    lower = lower.max(lower_shifted_sum(max_low, scale.lower, low_log.lower)?);
    let up_log = scaled_log2(&upper_mass, MASS_SHIFT + MANTISSA_BITS);
    // This is an upper-only inequality, so overflowing it does not prove
    // that the spectral cost itself is unrepresentable.
    let upper_gain = wide::mul(scale.upper, up_log.upper)
        .ok_or(EnclosureError::UnresolvedUpperBound)?
        .1;
    let upper = wide::add(max_high, upper_gain)
        .ok_or(EnclosureError::UnresolvedUpperBound)?
        .1;
    Ok(Enclosure { lower, upper })
}

fn lower_shifted_sum(h: f64, a: f64, log: f64) -> Result<f64, EnclosureError> {
    let gain = wide::mul(a, log).ok_or(EnclosureError::Unrepresentable)?.0;
    Ok(wide::add(h, gain).ok_or(EnclosureError::Unrepresentable)?.0)
}

fn upper_offset(start: f64, scale: f64, limit: f64) -> usize {
    if start == limit {
        return 0; // the caller knows the upper scale is positive
    }
    let (mut lo, mut hi) = (0, MAX_OFFSET);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if wide::scaled_add_cmp(start, scale, mid, EXP_GRID_BITS, limit).is_gt() {
            hi = mid - 1;
        } else {
            lo = mid;
        }
    }
    lo
}

fn lower_offset(start: f64, scale: f64, limit: f64) -> Option<usize> {
    if start == limit {
        return Some(0);
    }
    if wide::scaled_add_cmp(start, scale, MAX_OFFSET, EXP_GRID_BITS, limit).is_lt() {
        return None;
    }
    let (mut lo, mut hi) = (1, MAX_OFFSET);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if wide::scaled_add_cmp(start, scale, mid, EXP_GRID_BITS, limit).is_lt() {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Some(lo)
}
