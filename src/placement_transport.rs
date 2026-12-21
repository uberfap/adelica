use crate::{Point, TensorProduct, cost::sum_costs, shared_index_cost};

fn move_cost(from: Point, to: Point, dimension: u32) -> Option<f64> {
    match dimension {
        0 => None,
        // A trivial leg is free, even if its displacement would overflow.
        1 => Some(0.0),
        _ => {
            let (x, y) = from.coordinates();
            let (u, v) = to.coordinates();
            shared_index_cost((x - u).hypot(y - v), dimension)
        }
    }
}

/// Estimate the placement-transport bound for corresponding tensor legs.
///
/// Each tuple is `(original point, new point, leg dimension)`. The mathematical
/// bound is the sum of Euclidean move lengths times the base-two logarithms
/// of the corresponding dimensions. Equation (3.1) of
/// [Arithmetic tensor geometry][preprint] bounds the absolute change of a
/// spectral functional on a **fixed nonzero tensor**, when its wire metric is
/// the Euclidean metric on both placements. This helper computes the
/// right-hand side only; it neither evaluates a spectral functional nor
/// provides a rounding-certified upper bound.
///
/// Returns `None` if a dimension is zero or an active distance, cost or total
/// is non-finite. Empty moves cost zero. A dimension-one leg costs zero even
/// if its distance would overflow. Finite results are binary64 estimates;
/// subnormal lengths can have large relative error.
///
/// [preprint]: https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026
///
/// ```
/// use tensor_geometry::{Point, placement_transport_cost};
///
/// let origin = Point::new(0.0, 0.0).unwrap();
/// let target = Point::new(3.0, 4.0).unwrap();
/// assert_eq!(placement_transport_cost([(origin, target, 4)]), Some(10.0));
/// ```
pub fn placement_transport_cost(
    moves: impl IntoIterator<Item = (Point, Point, u32)>,
) -> Option<f64> {
    sum_costs(
        moves
            .into_iter()
            .map(|(from, to, dimension)| move_cost(from, to, dimension)),
    )
}

impl TensorProduct {
    /// Estimate the transport bound to new coordinates for the same site IDs.
    ///
    /// Index supports and dimensions are unchanged. Destination entry `i`
    /// corresponds to site `i`, even when multiple sites have equal coordinates.
    /// Each site weighs its displacement by the sum of log₂ dimensions of its
    /// incident indices, including factors supported on just that site. This
    /// is the logarithm of the local leg dimension, without multiplying the
    /// dimensions first. Isolated sites contribute zero.
    ///
    /// Returns `None` if the destination has the wrong number of sites or an
    /// active cost is non-finite. See [`placement_transport_cost`] for the
    /// bound's assumptions and numerical limitations.
    pub fn transport_cost_to(&self, destination: &[Point]) -> Option<f64> {
        let source = self.points();
        if source.len() != destination.len() {
            return None;
        }
        placement_transport_cost(self.supports().flat_map(|(sites, dimension)| {
            sites
                .iter()
                .map(move |&i| (source[i], destination[i], dimension))
        }))
    }
}
