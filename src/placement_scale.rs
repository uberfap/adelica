use crate::{Point, TensorProduct, convex_hull};

/// Estimates the maximum Euclidean distance between sites.
///
/// This is the diameter of the entire placement. It is not the
/// [half-perimeter](crate::semiperimeter) used for planar sharing costs:
/// the two agree on collinear placements, but can differ on a polygon.
/// See [Arithmetic tensor geometry, §3.2 and Theorem 1.1] for the
/// distinction between diameter and the spectral scale on planar sites.
///
/// Returns `None` for an empty placement or a non-finite result. One
/// distinct site (including duplicates) gives zero. Coordinates are finite
/// by construction; distances are rounded to binary64 and can have large
/// relative rounding errors for subnormal lengths.
///
/// The maximum in exact arithmetic is attained by convex hull vertices.
/// With `n` input sites and `h` hull vertices, this takes
/// O(n log n + h²) time and O(n) auxiliary space.
///
/// [Arithmetic tensor geometry, §3.2 and Theorem 1.1]: https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf
///
/// ```
/// use tensor_geometry::{Point, diameter, semiperimeter};
///
/// let rectangle = [(0., 0.), (3., 0.), (3., 4.), (0., 4.)]
///     .map(|(x, y)| Point::new(x, y).unwrap());
/// assert_eq!(diameter(&rectangle), Some(5.0));
/// assert_eq!(semiperimeter(&rectangle), Some(7.0));
/// ```
pub fn diameter(sites: &[Point]) -> Option<f64> {
    let hull = convex_hull(sites);
    if hull.is_empty() {
        return None;
    }

    // Fixing either endpoint, distance to the other endpoint is convex, so
    // it cannot exceed the largest distance to any of the hull's vertices.
    let mut largest = 0.0_f64;
    for (i, &a) in hull.iter().enumerate() {
        let (x, y) = a.coordinates();
        for &b in &hull[..i] {
            let (u, v) = b.coordinates();
            let d = (x - u).hypot(y - v);
            if !d.is_finite() {
                return None;
            }
            largest = largest.max(d);
        }
    }
    Some(largest)
}

impl TensorProduct {
    /// Estimates the [diameter] of all sites, including isolated sites.
    ///
    /// Index supports and cardinalities do not affect the placement span.
    /// Empty placements and non-finite results return `None`.
    pub fn placement_diameter(&self) -> Option<f64> {
        diameter(self.points())
    }
}
