use std::cmp::Ordering;

/// A finite planar site. Signed zeros represent the same site.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    x: f64,
    y: f64,
}

impl Point {
    /// Returns None if either coordinate is infinite or NaN.
    pub fn new(x: f64, y: f64) -> Option<Self> {
        (x.is_finite() && y.is_finite()).then_some(Self { x, y })
    }

    /// Cartesian coordinates, in (x, y) order.
    pub fn coordinates(self) -> (f64, f64) {
        (self.x, self.y)
    }
}

// Decode finite binary64 as a signed integer times a power of two.
// Subnormals have the minimum normal exponent and no implicit leading bit.
pub(crate) fn parts(x: f64) -> (i128, i32) {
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

pub(crate) fn product(x: f64, y: f64) -> (i128, i32) {
    let (a, e) = parts(x);
    let (b, f) = parts(y);
    (a * b, e + f)
}

// Evaluate the sign of the expanded determinant without rounding differences
// or products. Each coefficient has magnitude < 2^106 (two 53-bit factors).
fn orientation(a: Point, b: Point, c: Point) -> Ordering {
    let mut terms = [
        product(a.x, b.y),
        product(b.x, c.y),
        product(c.x, a.y),
        product(-a.x, c.y),
        product(-b.x, a.y),
        product(-c.x, b.y),
    ];
    terms.sort_unstable_by_key(|&(_, e)| std::cmp::Reverse(e));
    let (mut sum, mut exponent) = terms[0];
    for (m, e) in terms.into_iter().skip(1) {
        let shift = exponent - e;
        if sum != 0 {
            // At scale 2^e, all remaining terms together have magnitude
            // < 6 * 2^106. Stop before a large shift if the sign is fixed.
            if shift >= 110 || sum.abs() >= (1_i128 << (110 - shift)) {
                return sum.cmp(&0);
            }
            sum <<= shift;
        }
        sum += m;
        exponent = e;
    }
    sum.cmp(&0)
}

/// Returns extreme vertices in counterclockwise order, starting at the
/// lexicographically smallest (x, y), without repeating the first vertex.
/// Empty input yields an empty hull. Collinear sites reduce to their endpoints.
/// Orientation is exact for the supplied finite binary64 coordinates.
///
/// Takes O(n log n) time and O(n) auxiliary space.
pub fn convex_hull(sites: &[Point]) -> Vec<Point> {
    let mut points = sites.to_vec();
    points.sort_unstable_by(|a, b| {
        a.coordinates()
            .partial_cmp(&b.coordinates())
            .expect("finite coordinates")
    });
    points.dedup();
    if points.len() <= 2 {
        return points;
    }
    let mut hull = Vec::with_capacity(points.len());
    for _ in 0..2 {
        let start = hull.len();
        for &p in &points {
            while hull.len() >= start + 2 {
                let n = hull.len();
                if orientation(hull[n - 2], hull[n - 1], p) == Ordering::Greater {
                    break;
                }
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop(); // The next chain starts at this endpoint.
        points.reverse();
    }
    hull
}

#[cfg(test)]
mod tests {
    use super::*;
    fn p(x: f64, y: f64) -> Point {
        Point::new(x, y).unwrap()
    }

    #[test]
    fn finite_sites_only() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(Point::new(bad, 0.).is_none());
            assert!(Point::new(1., bad).is_none());
        }
    }

    #[test]
    fn empty_repeated_and_collinear() {
        let a = p(0., -0.);
        let b = p(2., 2.);
        assert!(convex_hull(&[]).is_empty());
        assert_eq!(convex_hull(&[a, p(-0., 0.)]), [a]);
        assert_eq!(convex_hull(&[b, a, p(1., 1.), b]), [a, b]);
    }

    #[test]
    fn extreme_and_nearly_collinear_turns() {
        let zero = p(0., 0.);
        for d in [f64::from_bits(1), f64::MAX] {
            let triangle = [zero, p(d, 0.), p(0., d)];
            assert_eq!(convex_hull(&triangle), triangle);
        }
        let n = 2_f64.powi(52);
        // Consecutive integer vectors have determinant one.
        let triangle = [zero, p(n, n - 1.), p(n + 1., n)];
        assert_eq!(convex_hull(&triangle), triangle);
        let tiny = f64::from_bits(1);
        assert_eq!(
            orientation(p(f64::MAX, f64::MAX), p(tiny, 0.), p(0., -tiny)),
            Ordering::Less
        );
    }
}
