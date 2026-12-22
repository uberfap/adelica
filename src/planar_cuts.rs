//! Exact support and numerical masses for separable planar site cuts.
//!
//! The prescribed-cut classifier and scaled support-arc arithmetic derive
//! from adelica PR #71, based on the Crofton identity developed in PR #64.

use crate::certified_costs::{CutLengthSum, Enclosure, EnclosureError};
use crate::geometry::parts;
use crate::{Point, convex_hull};
use std::cmp::Ordering;

mod sweep;
pub use sweep::{PlanarCut, PlanarCutBudget, planar_cuts};

/// The origin's exact position in the convex hull of pairwise differences.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlanarCutSeparation {
    /// The two sides have disjoint convex hulls and strictly positive mass.
    Strict,
    /// The origin is on the difference hull's boundary (zero mass).
    /// Lower-dimensional difference hulls have no ambient interior.
    ZeroBoundary,
    /// The origin is in the difference hull's interior (zero mass).
    ZeroInterior,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarCutMeasure {
    /// Exact for the finite coordinates, even without a mass estimate.
    pub separation: PlanarCutSeparation,
    /// A positive binary64 estimate for a separated cut, if available.
    /// A strict cut whose estimate rounds to zero reports `None`, not
    /// `Some(0.0)`. Use [`Self::separation`] for the exact support status.
    pub estimated_mass: Option<f64>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlanarCutError {
    PartitionLength { expected: usize, actual: usize },
    TrivialPartition,
    PairBudget,
    MaskBudget,
    Allocation,
    DifferenceBudget,
}

impl std::fmt::Display for PlanarCutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PartitionLength { expected, actual } => {
                write!(f, "expected {expected} side flags, received {actual}")
            }
            Self::TrivialPartition => f.write_str("a cut requires a nonempty side in each group"),
            Self::PairBudget => f.write_str("pairs of distinct coordinates exceed the budget"),
            Self::MaskBudget => f.write_str("retained cut-mask entries exceed the budget"),
            Self::Allocation => f.write_str("planar cut storage could not be allocated"),
            Self::DifferenceBudget => f.write_str("pairwise hull differences exceed the budget"),
        }
    }
}

impl std::error::Error for PlanarCutError {}

/// Exact cut support plus estimated Crofton mass for a prescribed partition.
///
/// The difference hull has one candidate per pair of side-hull vertices.
/// The mass is the increase in semiperimeter on adjoining the origin.
/// Evaluate it by nonnegative angular integrals, not by subtracting
/// rounded perimeters.
pub fn planar_cut_measure(
    sites: &[Point],
    side: &[bool],
    mut max_differences: usize,
) -> Result<PlanarCutMeasure, PlanarCutError> {
    measure(sites, side, &mut max_differences)
}

fn measure(
    sites: &[Point],
    side: &[bool],
    remaining: &mut usize,
) -> Result<PlanarCutMeasure, PlanarCutError> {
    let hull = cut_difference_hull(sites, side, remaining)?;
    let separation = origin_status(&hull);
    let estimated_mass = if separation == PlanarCutSeparation::Strict {
        positive_mass(&hull)
            .and_then(Scale::to_f64)
            .filter(|&mass| mass > 0.0)
    } else {
        Some(0.0)
    };
    Ok(PlanarCutMeasure {
        separation,
        estimated_mass,
    })
}

fn cut_difference_hull(
    sites: &[Point],
    side: &[bool],
    remaining: &mut usize,
) -> Result<Vec<Difference>, PlanarCutError> {
    if side.len() != sites.len() {
        return Err(PlanarCutError::PartitionLength {
            expected: sites.len(),
            actual: side.len(),
        });
    }
    let (a, b): (Vec<_>, Vec<_>) = sites
        .iter()
        .copied()
        .zip(side.iter().copied())
        .partition(|&(_, flag)| !flag);
    if a.is_empty() || b.is_empty() {
        return Err(PlanarCutError::TrivialPartition);
    }
    let a = convex_hull(&a.into_iter().map(|(p, _)| p).collect::<Vec<_>>());
    let b = convex_hull(&b.into_iter().map(|(p, _)| p).collect::<Vec<_>>());
    let pairs = a
        .len()
        .checked_mul(b.len())
        .ok_or(PlanarCutError::DifferenceBudget)?;
    *remaining = remaining
        .checked_sub(pairs)
        .ok_or(PlanarCutError::DifferenceBudget)?;
    let mut differences = Vec::new();
    differences
        .try_reserve_exact(pairs)
        .map_err(|_| PlanarCutError::DifferenceBudget)?;
    for x in a {
        differences.extend(b.iter().map(|&y| Difference { a: x, b: y }));
    }
    Ok(difference_hull(differences))
}

/// Exact support and, when representable, an outward interval for a cut mass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CertifiedPlanarCutMass {
    /// Exact for the binary64 coordinates stored in the input.
    pub separation: PlanarCutSeparation,
    /// A finite, nonnegative enclosure, or a separately typed numerical failure.
    /// Strict separation need not give a positive lower endpoint.
    pub mass: Result<Enclosure, EnclosureError>,
}

/// Certify the Crofton mass of a prescribed planar cut, including on more
/// than three sites. The normalization is the increase in hull semiperimeter
/// on adjoining the origin to the convex hull of pairwise side differences.
///
/// No distance, square root, or cancellation-sensitive perimeter subtraction
/// is rounded in binary64 before the final enclosure. On near-tangent cuts
/// the interval can still be wide relative to the mass; use `separation` for
/// exact positivity. Touching or overlapping side hulls return exact zero.
/// The difference budget bounds the product of the two side-hull vertex
/// counts, not the number of input sites read and sorted.
///
/// # Errors
/// A malformed partition or exhausted difference budget returns
/// [PlanarCutError]. If the mass cannot be given a finite upper endpoint,
/// `mass` contains [EnclosureError] without invalidating exact separation.
pub fn certified_planar_cut_mass(
    sites: &[Point],
    side: &[bool],
    mut max_differences: usize,
) -> Result<CertifiedPlanarCutMass, PlanarCutError> {
    let hull = cut_difference_hull(sites, side, &mut max_differences)?;
    let separation = origin_status(&hull);
    let mass = if separation == PlanarCutSeparation::Strict {
        certified_positive_mass(&hull)
    } else {
        Ok(Enclosure::thin(0.0))
    };
    Ok(CertifiedPlanarCutMass { separation, mass })
}

fn certified_positive_mass(hull: &[Difference]) -> Result<Enclosure, EnclosureError> {
    let zero = Difference::origin();
    let mut added = CutLengthSum::new();
    let mut removed = CutLengthSum::new();
    match hull {
        [a] => {
            let v = a.subtract(zero);
            added.add(v.x, v.y);
            return added.finish(&removed, 0);
        }
        [a, b] if orientation(*a, *b, zero).is_eq() => {
            // Collinear and strict: the nearer endpoint alone is the mass.
            let nearest = if b.compare(zero).is_lt() { b } else { a };
            let v = nearest.subtract(zero);
            added.add(v.x, v.y);
            return added.finish(&removed, 0);
        }
        [a, b] => {
            // A segment has a doubled boundary before adding the origin;
            // one copy remains on the boundary of the resulting triangle.
            for endpoint in [a, b] {
                let v = endpoint.subtract(zero);
                added.add(v.x, v.y);
            }
            let v = b.subtract(*a);
            removed.add(v.x, v.y);
        }
        _ => {
            // A strictly exterior origin sees one connected chain of
            // boundary edges. Replace that chain with two tangent edges.
            // Edges on a tangent line may remain collinear in this walk;
            // that does not change boundary length.
            let mut was_visible = orientation(hull[hull.len() - 1], hull[0], zero).is_lt();
            for (&a, &b) in hull.iter().zip(hull.iter().cycle().skip(1)) {
                let visible = orientation(a, b, zero).is_lt();
                if was_visible != visible {
                    let v = a.subtract(zero);
                    added.add(v.x, v.y);
                }
                if visible {
                    let v = b.subtract(a);
                    removed.add(v.x, v.y);
                }
                was_visible = visible;
            }
        }
    }
    added.finish(&removed, 1)
}

#[derive(Clone, Copy)]
struct Difference {
    a: Point,
    b: Point,
}

impl Difference {
    fn origin() -> Self {
        let zero = Point::new(0.0, 0.0).expect("origin is finite");
        Self { a: zero, b: zero }
    }

    fn subtract(self, other: Self) -> Vector {
        let (ax, ay) = self.a.coordinates();
        let (bx, by) = self.b.coordinates();
        let (cx, cy) = other.a.coordinates();
        let (dx, dy) = other.b.coordinates();
        Vector {
            x: [ax, -bx, -cx, dx],
            y: [ay, -by, -cy, dy],
        }
    }

    fn compare(self, other: Self) -> Ordering {
        let v = self.subtract(other);
        component(v.x).sign.then_with(|| component(v.y).sign)
    }
}

fn difference_hull(mut points: Vec<Difference>) -> Vec<Difference> {
    points.sort_unstable_by(|a, b| a.compare(*b));
    points.dedup_by(|a, b| a.compare(*b).is_eq());
    if points.len() <= 2 {
        return points;
    }
    let mut hull = Vec::with_capacity(points.len());
    for _ in 0..2 {
        let start = hull.len();
        for &p in &points {
            while hull.len() >= start + 2 {
                let n = hull.len();
                if orientation(hull[n - 2], hull[n - 1], p).is_gt() {
                    break;
                }
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
        points.reverse();
    }
    hull
}

fn orientation(a: Difference, b: Difference, c: Difference) -> Ordering {
    b.subtract(a).cross(c.subtract(a)).sign
}

fn origin_status(hull: &[Difference]) -> PlanarCutSeparation {
    let zero = Difference::origin();
    match hull {
        [a] if a.compare(zero).is_eq() => PlanarCutSeparation::ZeroBoundary,
        [a, b]
            if orientation(*a, *b, zero).is_eq()
                && !a.compare(zero).is_gt()
                && !b.compare(zero).is_lt() =>
        {
            PlanarCutSeparation::ZeroBoundary
        }
        [_] | [_, _] => PlanarCutSeparation::Strict,
        _ => {
            let mut boundary = false;
            for (a, b) in hull.iter().zip(hull.iter().cycle().skip(1)) {
                match orientation(*a, *b, zero) {
                    Ordering::Less => return PlanarCutSeparation::Strict,
                    Ordering::Equal => boundary = true,
                    Ordering::Greater => {}
                }
            }
            if boundary {
                PlanarCutSeparation::ZeroBoundary
            } else {
                PlanarCutSeparation::ZeroInterior
            }
        }
    }
}

fn positive_mass(hull: &[Difference]) -> Option<Scale> {
    let zero = Difference::origin();
    if let [point] = hull {
        return Some(point.subtract(zero).norm());
    }
    let normals: Vec<_> = hull
        .iter()
        .zip(hull.iter().cycle().skip(1))
        .map(|(a, b)| b.subtract(*a).clockwise())
        .collect();
    let visible: Vec<_> = hull
        .iter()
        .zip(&normals)
        .map(|(point, &normal)| point.subtract(zero).dot(normal).sign.is_lt())
        .collect();
    if !visible.contains(&true) {
        // A disjoint segment on a line through the origin has no
        // strictly visible edges. Its mass is the nearer endpoint norm.
        let [a, b] = hull else { return None };
        return Some(a.subtract(zero).norm().min(b.subtract(zero).norm()));
    }
    let mut integral = Scale::ZERO;
    for (i, &point) in hull.iter().enumerate() {
        let prev = if i == 0 { hull.len() - 1 } else { i - 1 };
        if !visible[prev] && !visible[i] {
            continue;
        }
        let v = point.subtract(zero);
        let left = if visible[prev] {
            normals[prev]
        } else {
            v.counterclockwise()
        };
        let right = if visible[i] {
            normals[i]
        } else {
            v.clockwise()
        };
        integral = integral.add(support_arc(v, left, right)?);
    }
    (!integral.is_zero()).then(|| integral.half())
}

// Integrate -v·u on a nonnegative-support arc of width less than pi.
// Its value is tan(width/2) times the sum of endpoint supports.
// All terms are nonnegative; even narrow arc width uses an unrounded
// cross product rather than a subtraction of two rounded angles.
fn support_arc(v: Vector, left: Vector, right: Vector) -> Option<Scale> {
    let cross = left.cross(right);
    let dot = left.dot(right);
    if cross.sign.is_eq() && dot.sign.is_gt() {
        return Some(Scale::ZERO);
    }
    if !cross.sign.is_gt() {
        return None;
    }
    let lengths = left.norm().mul(right.norm()).add(dot.abs);
    let half_angle_tan = if dot.sign.is_lt() {
        lengths.div(cross.abs)
    } else {
        cross.abs.div(lengths)
    };
    let a = v.dot(left);
    let b = v.dot(right);
    if a.sign.is_gt() || b.sign.is_gt() {
        return None;
    }
    let support = a.abs.div(left.norm()).add(b.abs.div(right.norm()));
    Some(support.mul(half_angle_tan))
}

#[derive(Clone, Copy)]
struct Vector {
    x: [f64; 4],
    y: [f64; 4],
}

impl Vector {
    fn between(a: Point, b: Point) -> Self {
        let ((ax, ay), (bx, by)) = (a.coordinates(), b.coordinates());
        Self {
            x: [ax, -bx, 0.0, 0.0],
            y: [ay, -by, 0.0, 0.0],
        }
    }

    fn clockwise(self) -> Self {
        Self {
            x: self.y,
            y: self.x.map(|x| -x),
        }
    }

    fn counterclockwise(self) -> Self {
        Self {
            x: self.y.map(|y| -y),
            y: self.x,
        }
    }

    fn dot(self, other: Self) -> Signed {
        bilinear(self.x, other.x, self.y, other.y, false)
    }

    fn cross(self, other: Self) -> Signed {
        bilinear(self.x, other.y, self.y, other.x, true)
    }

    fn norm(self) -> Scale {
        component(self.x).abs.hypot(component(self.y).abs)
    }
}

fn component(x: [f64; 4]) -> Signed {
    signed_sum(x.map(parts))
}

fn bilinear(a: [f64; 4], b: [f64; 4], c: [f64; 4], d: [f64; 4], subtract: bool) -> Signed {
    let mut terms = [(0, 0); 32];
    let mut k = 0;
    for (left, right, negative) in [(a, b, false), (c, d, subtract)] {
        for x in left {
            let (m, e) = parts(x);
            for y in right {
                let (n, f) = parts(y);
                terms[k] = (if negative { -m * n } else { m * n }, e + f);
                k += 1;
            }
        }
    }
    signed_sum(terms)
}

struct Signed {
    sign: Ordering,
    abs: Scale,
}

fn signed_sum<const N: usize>(mut terms: [(i128, i32); N]) -> Signed {
    terms.sort_unstable_by_key(|&(_, e)| std::cmp::Reverse(e));
    let (mut sum, mut exponent) = terms[0];
    for i in 1..N {
        let (m, e) = terms[i];
        let shift = exponent - e;
        if sum != 0 {
            // At most 32 remaining terms, each below 2^106. At scale
            // 2^e they cannot change a sign fixed at 2^113. Otherwise
            // the integer shift and following sum fit safely in i128.
            if shift >= 113 || sum.abs() >= (1_i128 << (113 - shift)) {
                let magnitude = terms[i..].iter().fold(sum as f64, |v, &(tail, power)| {
                    v + tail as f64 * power_of_two(power - exponent)
                });
                return Signed {
                    sign: sum.cmp(&0),
                    abs: Scale::new(magnitude.abs(), exponent),
                };
            }
            sum <<= shift;
        }
        sum += m;
        exponent = e;
    }
    Signed {
        sign: sum.cmp(&0),
        abs: Scale::new(sum.abs() as f64, exponent),
    }
}

fn power_of_two(exponent: i32) -> f64 {
    match exponent {
        ..=-1075 => 0.0,
        -1074..=-1023 => f64::from_bits(1 << (exponent + 1074)),
        -1022..=1023 => f64::from_bits(((exponent + 1023) as u64) << 52),
        _ => f64::INFINITY,
    }
}

// Nonnegative estimate carrying its exponent separately. Normalization
// avoids intermediate over/underflow in products, ratios and widths.
#[derive(Clone, Copy)]
struct Scale {
    m: f64,
    e: i32,
}

impl Scale {
    const ZERO: Self = Self { m: 0.0, e: 0 };

    fn new(m: f64, e: i32) -> Self {
        if m == 0.0 {
            return Self::ZERO;
        }
        let (integer, exponent) = parts(m);
        let top = 127 - (integer as u128).leading_zeros() as i32;
        Self {
            m: integer as f64 * power_of_two(-top),
            e: e + exponent + top,
        }
    }

    fn is_zero(self) -> bool {
        self.m == 0.0
    }

    fn min(self, other: Self) -> Self {
        if self.is_zero()
            || (!other.is_zero()
                && self
                    .e
                    .cmp(&other.e)
                    .then_with(|| self.m.total_cmp(&other.m))
                    .is_le())
        {
            self
        } else {
            other
        }
    }

    fn add(self, other: Self) -> Self {
        if self.is_zero() {
            return other;
        }
        if other.is_zero() {
            return self;
        }
        let (a, b) = if self.e >= other.e {
            (self, other)
        } else {
            (other, self)
        };
        Self::new(a.m + b.m * power_of_two(b.e - a.e), a.e)
    }

    fn hypot(self, other: Self) -> Self {
        if self.is_zero() {
            return other;
        }
        if other.is_zero() {
            return self;
        }
        let (a, b) = if self.e >= other.e {
            (self, other)
        } else {
            (other, self)
        };
        Self::new(a.m.hypot(b.m * power_of_two(b.e - a.e)), a.e)
    }

    fn mul(self, other: Self) -> Self {
        Self::new(self.m * other.m, self.e + other.e)
    }

    fn div(self, other: Self) -> Self {
        debug_assert!(!other.is_zero());
        Self::new(self.m / other.m, self.e - other.e)
    }

    fn half(self) -> Self {
        Self {
            m: self.m,
            e: self.e - 1,
        }
    }

    fn to_f64(self) -> Option<f64> {
        if self.is_zero() {
            return Some(0.0);
        }
        if !(-1075..=1023).contains(&self.e) {
            return None;
        }
        let rounded = if self.e < -1022 {
            (self.m * power_of_two(self.e + 1022)) * f64::MIN_POSITIVE
        } else {
            self.m * power_of_two(self.e)
        };
        (rounded.is_finite() && rounded > 0.0).then_some(rounded)
    }
}
