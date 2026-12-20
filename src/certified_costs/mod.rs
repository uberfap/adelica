//! Opt-in outward bounds for checked structured planar costs.
//! Every finite binary64 endpoint denotes its exact dyadic value.
//! See the research note for proofs and deliberately unresolved cases.

#![doc = include_str!("PROOF.md")]

use crate::expression::{CircuitError, ExpressionPlan, NodeId, Op, PlacementId};
use crate::{Point, convex_hull};
use std::collections::HashMap;
use std::fmt;
use std::num::NonZeroU128;

mod logarithm;
mod wide;

use logarithm::{integer_log2, scaled_log2};
use wide::Wide;

/// A closed interval with finite, nonnegative binary64 endpoints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Enclosure {
    lower: f64,
    upper: f64,
}

impl Enclosure {
    /// Enclose an exact, nonnegative finite binary64 input.
    pub fn exact(value: f64) -> Result<Self, EnclosureError> {
        if value.is_finite() && value >= 0. {
            Ok(Self::thin(if value == 0. { 0. } else { value }))
        } else {
            Err(EnclosureError::InvalidEndpoint)
        }
    }

    pub(crate) fn thin(value: f64) -> Self {
        Self {
            lower: value,
            upper: value,
        }
    }

    pub fn lower(self) -> f64 {
        self.lower
    }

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
}

/// A failed finite interval. Only Unrepresentable proves overflow.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EnclosureError {
    EmptyPlacement,
    InvalidEndpoint,
    Unrepresentable,
    UnresolvedUpperBound,
    Structure(CircuitError),
}

impl fmt::Display for EnclosureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPlacement => f.write_str("a placement needs at least one point"),
            Self::InvalidEndpoint => {
                f.write_str("an input endpoint must be finite and nonnegative")
            }
            Self::Unrepresentable => f.write_str("the quantity is larger than f64::MAX"),
            Self::UnresolvedUpperBound => f.write_str("no finite upper endpoint was certified"),
            Self::Structure(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for EnclosureError {}

impl From<CircuitError> for EnclosureError {
    fn from(error: CircuitError) -> Self {
        Self::Structure(error)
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
    if sites.is_empty() {
        return Err(EnclosureError::EmptyPlacement);
    }
    if count.get() == 1 {
        return Ok(Enclosure::thin(0.));
    }
    half_perimeter(sites)?.checked_mul(log2_integer(count))
}

/// Evaluate finite nonnegative enclosures for the requested roots of a
/// checked planar expression plan. Return no partial results on failure.
///
/// Mixed block sums use monotone upper and lower bounds, not a numerically
/// tight log-sum-exp evaluator. See the derivation in the research note.
pub fn evaluate(plan: &ExpressionPlan<'_>) -> Result<Vec<Enclosure>, EnclosureError> {
    let mut values = HashMap::<NodeId, Enclosure>::with_capacity(plan.node_ids().len());
    let mut scales = HashMap::<PlacementId, Enclosure>::new();
    let arena = plan.arena();
    for &id in plan.node_ids() {
        let view = arena.node(id)?;
        let mut scale = || -> Result<Enclosure, EnclosureError> {
            if let Some(&known) = scales.get(&view.placement) {
                return Ok(known);
            }
            let points: Vec<_> = arena
                .placement_sites(view.placement)?
                .iter()
                .map(|site| arena.points()[site.index()])
                .collect();
            let known = half_perimeter(&points)?;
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
const MAX_SHIFT: usize = 256;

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
        // With anchor max_low, use the *least* shift such that
        // lower + shift*scale.lower >= anchor, or drop the term.
        if let Some(shift) = lower_shift(child.lower, scale.lower, max_low) {
            lower_mass.add_shifted(count.get(), MAX_SHIFT - shift);
        }
        // With anchor max_high, take the *greatest* shift <= MAX_SHIFT
        // such that upper + shift*scale.upper <= anchor.
        let shift = upper_shift(child.upper, scale.upper, max_high);
        upper_mass.add_shifted(count.get(), MAX_SHIFT - shift);
    }
    // A term attains each anchor and contributes at least one, so
    // both exact dyadic masses are >= 1. Their logarithms are nonnegative.
    let low_log = scaled_log2(&lower_mass, MAX_SHIFT);
    lower = lower.max(lower_shifted_sum(max_low, scale.lower, low_log.lower)?);
    let up_log = scaled_log2(&upper_mass, MAX_SHIFT);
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

fn upper_shift(start: f64, scale: f64, limit: f64) -> usize {
    if start == limit {
        return 0; // the caller knows the upper scale is positive
    }
    let (mut lo, mut hi) = (0, MAX_SHIFT);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if wide::scaled_add_cmp(start, scale, mid, limit).is_gt() {
            hi = mid - 1;
        } else {
            lo = mid;
        }
    }
    lo
}

fn lower_shift(start: f64, scale: f64, limit: f64) -> Option<usize> {
    if start == limit {
        return Some(0);
    }
    if wide::scaled_add_cmp(start, scale, MAX_SHIFT, limit).is_lt() {
        return None;
    }
    let (mut lo, mut hi) = (1, MAX_SHIFT);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if wide::scaled_add_cmp(start, scale, mid, limit).is_lt() {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Some(lo)
}
