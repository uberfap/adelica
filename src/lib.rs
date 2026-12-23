#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod analysis;
pub use analysis::{Cut, CutExtrema, CutLimit};
mod block_sum_rank;
pub use block_sum_rank::{BlockSumRank, block_sum_rank};
pub mod big_rational;
pub mod bigint;
pub mod certified_costs;
mod cost;
pub use cost::{product_cost, semiperimeter, site_cost};
pub mod einsum;
mod entry_dimensions;
pub use entry_dimensions::DimensionProduct;
pub mod explicit;
pub mod expression;
mod geometry;
pub mod hypergraph_approximation;
pub mod planar_cuts;
pub mod planar_kappa;
pub use geometry::{Point, convex_hull};
pub mod metric_wires;
mod min_cut;
pub use min_cut::{MinCutError, MinCutLimits};
pub mod modular_reconstruction;
pub mod network_execute;
pub mod network_plan;
mod placement_scale;
pub use placement_scale::diameter;
mod placement_transport;
pub use placement_transport::placement_transport_cost;
mod projection;
pub use projection::{Direction, ProjectionGap};
pub mod sparse_rank;
mod spectral;
pub use spectral::{SpectralError, spectral_counted_direct_sum_cost, spectral_direct_sum_cost};
mod tensor;
pub use tensor::{CutRank, TensorError, TensorProduct};
mod two_error_bound;
pub use two_error_bound::{TwoErrorBoundInput, two_error_lower_bound};
mod two_error_domain;
mod two_error_evaluation;
pub use two_error_evaluation::{
    FrobeniusResidual, TwoErrorDecomposition, TwoErrorEvaluation, TwoErrorEvaluationError,
};

/// Estimates the cost of sharing an index with `values` possible values.
///
/// Supply half the perimeter of the convex hull of the sites. For two sites
/// this is their distance. Returns `None` for zero cardinality, negative or
/// non-finite lengths, or a non-finite result. The estimate uses binary64.
///
/// # Examples
///
/// A shared bit at the vertices of a unit equilateral triangle costs 1.5.
///
/// ```
/// assert_eq!(tensor_geometry::shared_index_cost(1.5, 2), Some(1.5));
/// ```
pub fn shared_index_cost(semiperimeter: f64, values: u32) -> Option<f64> {
    if values == 0 || !semiperimeter.is_finite() || semiperimeter < 0.0 {
        return None;
    }
    let cost = semiperimeter * f64::from(values).log2();
    cost.is_finite().then_some(cost)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_cost_scales_with_bits() {
        assert_eq!(shared_index_cost(5.0, 8), Some(15.0));
        let cost = shared_index_cost(2.0, 3).unwrap();
        assert!((cost - 3.169925001442312).abs() < 1e-14);
    }

    #[test]
    fn constant_or_colocated_indices_cost_zero() {
        assert_eq!(shared_index_cost(7.0, 1), Some(0.0));
        assert_eq!(shared_index_cost(0.0, u32::MAX), Some(0.0));
    }

    #[test]
    fn rejects_invalid_inputs_and_overflow() {
        for length in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(shared_index_cost(length, 2), None);
        }
        assert_eq!(shared_index_cost(1.0, 0), None);
        assert_eq!(shared_index_cost(f64::MAX, 4), None);
    }
}
