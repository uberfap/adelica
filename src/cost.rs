use crate::{Point, convex_hull, shared_index_cost};

fn distance(a: Point, b: Point) -> f64 {
    let (x, y) = a.coordinates();
    let (u, v) = b.coordinates();
    (x - u).hypot(y - v)
}

/// Half the perimeter of the convex hull, estimated in binary64.
///
/// One distinct site gives zero. Collinear sites give the distance between
/// the two extremes. Empty input and non-finite results return None.
/// Lengths are rounded, so subnormal distances can have large relative error.
pub fn semiperimeter(sites: &[Point]) -> Option<f64> {
    let hull = convex_hull(sites);
    let mut previous = *hull.last()?;
    if hull.len() == 1 {
        return Some(0.0);
    }
    if hull.len() == 2 {
        let d = distance(hull[0], hull[1]);
        return d.is_finite().then_some(d);
    }

    // Accumulate whole edges to preserve subnormals. Switch to half edges
    // before overflow when the perimeter exceeds the binary64 range.
    let mut scale = 1.0;
    let mut sum = 0.0;
    let mut correction = 0.0;
    for point in hull {
        let edge = distance(previous, point);
        if !edge.is_finite() {
            return None;
        }
        if scale == 1.0 && (sum > f64::MAX / 2.0 || edge > f64::MAX / 2.0) {
            scale = 0.5;
            sum *= scale;
            correction *= scale;
        }
        // Kahan summation limits loss when adding short edges to long ones.
        let adjusted = edge * scale - correction;
        let next = sum + adjusted;
        if !next.is_finite() {
            return None;
        }
        correction = (next - sum) - adjusted;
        sum = next;
        previous = point;
    }
    Some(sum * (0.5 / scale))
}

/// Estimates the cost of one shared index directly from planar sites.
///
/// Returns None for empty input, zero cardinality or a non-finite estimate.
/// A constant index costs zero even if the site span would overflow.
pub fn site_cost(sites: &[Point], values: u32) -> Option<f64> {
    match values {
        _ if sites.is_empty() => None,
        0 => None,
        1 => Some(0.0),
        _ => shared_index_cost(semiperimeter(sites)?, values),
    }
}

/// Adds the costs of independent shared indices in a tensor product.
///
/// The empty product costs zero. An invalid factor or overflow returns None.
/// Compensated summation reduces loss when lengths differ greatly.
/// Results remain floating-point estimates and may depend on input order.
///
/// ```
/// use tensor_geometry::{Point, product_cost};
/// let wire = [Point::new(0.0, 0.0).unwrap(), Point::new(3.0, 4.0).unwrap()];
/// assert_eq!(product_cost([(&wire[..], 2), (&wire[..], 4)]), Some(15.0));
/// ```
pub fn product_cost<'a>(factors: impl IntoIterator<Item = (&'a [Point], u32)>) -> Option<f64> {
    sum_costs(
        factors
            .into_iter()
            .map(|(sites, values)| site_cost(sites, values)),
    )
}

// Neumaier summation for nonnegative costs. Subtract the larger operand
// first to recover the part of the smaller one lost to rounding.
pub(crate) fn sum_costs(costs: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    let (mut sum, mut correction) = (0., 0.);
    for cost in costs {
        let term = cost?;
        let next = sum + term;
        if !next.is_finite() {
            return None;
        }
        correction += if sum >= term {
            (sum - next) + term
        } else {
            (term - next) + sum
        };
        sum = next;
    }
    let result = sum + correction;
    result.is_finite().then_some(result)
}
