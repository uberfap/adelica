#![forbid(unsafe_code)]

mod gap;
pub use gap::{ContrastSample, GapEstimateError, TwoChildGapEstimates, two_child_gap_estimates};

use adelica::{Point, convex_hull};
use std::cmp::Ordering;

/// The origin's exact position in the convex hull of pairwise differences.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CutSeparation {
    /// The two sides have disjoint convex hulls and strictly positive mass.
    Strict,
    /// The origin is on the difference hull's boundary (zero mass).
    /// Lower-dimensional difference hulls have no ambient interior.
    ZeroBoundary,
    /// The origin is in the difference hull's interior (zero mass).
    ZeroInterior,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CutMeasure {
    /// Exact for the finite coordinates, even without a mass estimate.
    pub separation: CutSeparation,
    /// A positive binary64 estimate for a separated cut, if available.
    /// A strict cut whose estimate rounds to zero reports `None`, not
    /// `Some(0.0)`. Use [`Self::separation`] for the exact support status.
    pub estimated_mass: Option<f64>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MeasureError {
    PartitionLength { expected: usize, actual: usize },
    TrivialPartition,
    CandidateBudget,
    DifferenceBudget,
}

impl std::fmt::Display for MeasureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PartitionLength { expected, actual } => {
                write!(f, "expected {expected} side flags, received {actual}")
            }
            Self::TrivialPartition => f.write_str("a cut requires a nonempty side in each group"),
            Self::CandidateBudget => f.write_str("the exhaustive cut count exceeds the budget"),
            Self::DifferenceBudget => f.write_str("pairwise hull differences exceed the budget"),
        }
    }
}

impl std::error::Error for MeasureError {}

/// Explicit per-call bounds for the exhaustive reference enumerator.
///
/// A candidate is a partition tested up to complement, not only a
/// realizable cut. The difference budget counts all pairs of hull
/// vertices across both sides, cumulatively, including duplicate pairs.
/// It bounds construction, not elapsed time or the cost of sorting.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CutBudget {
    pub max_candidates: usize,
    pub max_differences: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RealizableCut {
    /// Original site order; site zero is false.
    pub side: Vec<bool>,
    pub measure: CutMeasure,
}

/// Exact cut support plus estimated Crofton mass for a prescribed partition.
///
/// The difference hull has one candidate per pair of side-hull vertices.
/// The mass is the increase in semiperimeter on adjoining the origin.
/// Evaluate it by nonnegative angular integrals, not by subtracting
/// rounded perimeters.
pub fn cut_measure(
    sites: &[Point],
    side: &[bool],
    mut max_differences: usize,
) -> Result<CutMeasure, MeasureError> {
    measure(sites, side, &mut max_differences)
}

/// Test all nontrivial cuts in increasing mask order up to complement,
/// retaining exactly those with positive mass. No partial result is
/// returned when either budget is exhausted. This is a bounded reference
/// enumerator, not a polynomial-time arrangement enumeration.
pub fn realizable_cuts(
    sites: &[Point],
    budget: CutBudget,
) -> Result<Vec<RealizableCut>, MeasureError> {
    let n = sites.len();
    let bits = n.saturating_sub(1);
    let count = match bits.cmp(&(usize::BITS as usize)) {
        Ordering::Less => (1usize << bits) - 1,
        Ordering::Equal => usize::MAX,
        Ordering::Greater => return Err(MeasureError::CandidateBudget),
    };
    if count > budget.max_candidates {
        return Err(MeasureError::CandidateBudget);
    }
    let mut remaining = budget.max_differences;
    let mut cuts = Vec::new();
    for mask in 1..=count {
        let side: Vec<_> = (0..n)
            .map(|site| site != 0 && (mask & (1usize << (site - 1))) != 0)
            .collect();
        let measure = measure(sites, &side, &mut remaining)?;
        if measure.separation == CutSeparation::Strict {
            cuts.push(RealizableCut { side, measure });
        }
    }
    Ok(cuts)
}

fn measure(
    sites: &[Point],
    side: &[bool],
    remaining: &mut usize,
) -> Result<CutMeasure, MeasureError> {
    if side.len() != sites.len() {
        return Err(MeasureError::PartitionLength {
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
        return Err(MeasureError::TrivialPartition);
    }
    let a = convex_hull(&a.into_iter().map(|(p, _)| p).collect::<Vec<_>>());
    let b = convex_hull(&b.into_iter().map(|(p, _)| p).collect::<Vec<_>>());
    let pairs = a
        .len()
        .checked_mul(b.len())
        .ok_or(MeasureError::DifferenceBudget)?;
    *remaining = remaining
        .checked_sub(pairs)
        .ok_or(MeasureError::DifferenceBudget)?;
    let mut differences = Vec::new();
    differences
        .try_reserve_exact(pairs)
        .map_err(|_| MeasureError::DifferenceBudget)?;
    for x in a {
        differences.extend(b.iter().map(|&y| Difference { a: x, b: y }));
    }
    let hull = difference_hull(differences);
    let separation = origin_status(&hull);
    let estimated_mass = if separation == CutSeparation::Strict {
        positive_mass(&hull)
            .and_then(Scale::to_f64)
            .filter(|&mass| mass > 0.0)
    } else {
        Some(0.0)
    };
    Ok(CutMeasure {
        separation,
        estimated_mass,
    })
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

fn origin_status(hull: &[Difference]) -> CutSeparation {
    let zero = Difference::origin();
    match hull {
        [a] if a.compare(zero).is_eq() => CutSeparation::ZeroBoundary,
        [a, b]
            if orientation(*a, *b, zero).is_eq()
                && !a.compare(zero).is_gt()
                && !b.compare(zero).is_lt() =>
        {
            CutSeparation::ZeroBoundary
        }
        [_] | [_, _] => CutSeparation::Strict,
        _ => {
            let mut boundary = false;
            for (a, b) in hull.iter().zip(hull.iter().cycle().skip(1)) {
                match orientation(*a, *b, zero) {
                    Ordering::Less => return CutSeparation::Strict,
                    Ordering::Equal => boundary = true,
                    Ordering::Greater => {}
                }
            }
            if boundary {
                CutSeparation::ZeroBoundary
            } else {
                CutSeparation::ZeroInterior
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

// Decode the exact signed dyadic coordinates. Derived vectors retain
// their input components; neither difference nor product rounds first.
fn parts(x: f64) -> (i128, i32) {
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 2047) as i32;
    let fraction = bits & ((1 << 52) - 1);
    let implicit = u64::from(exponent != 0) << 52;
    let m = i128::from(implicit | fraction);
    (
        if x.is_sign_negative() { -m } else { m },
        exponent.max(1) - 1075,
    )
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
