/// Scalar inputs for the planar two-error estimate in Theorem 1.1,
/// Eq. (1.1) of [*Arithmetic tensor geometry*].
///
/// All three length or cost quantities must use the same length units.
/// The caller supplies the actual geometric data and is responsible for
/// the tensor and decomposition hypotheses of Eq. (1.1).
///
/// [*Arithmetic tensor geometry*]: https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoErrorBoundInput {
    /// Geometric cost w(Y) of the nonzero product of independent shared indices.
    pub shared_index_cost: f64,
    /// Euclidean diameter of the nonempty set of sites.
    pub diameter: f64,
    /// Half the perimeter of that set's convex hull, Δ(S).
    pub semiperimeter: f64,
    /// Base-two logarithm of the number D_Y of **all** entries of Y, including zeros.
    pub log2_entry_count: f64,
    /// Norm error log₂(1 + 3‖L‖₍F₎/‖Y‖₍F₎).
    pub alpha: f64,
    /// Arithmetic error b/(b + q), for denominator bits b ≥ 0 and congruence bits q ≥ 1.
    pub beta: f64,
}

/// Estimate the lower-bound expression for P(Z) in the planar two-error theorem.
///
/// The expression is (1 − α − β)w(Y) − (α + β)diam(S)log₂(D_Y) − Δ(S)log₂(3).
/// A negative estimate is valid. Returns `None` if an input is negative or
/// non-finite, the binary64 sum α + β is not less than one, or the evaluation
/// produces a non-finite result.
///
/// This checks the scalar input domain only. It does not check the geometric
/// input identities or the decomposition, compute P(Z), or certify the bound.
/// In particular, rounding and cancellation can affect the result in either
/// direction. The calculation does not use directed rounding.
///
/// # Example
///
/// A shared 16-valued index on a wire of length 3 has cost 12 and 256
/// ambient entries. With α = β = 1/16, the expression is 7.5 − 3log₂(3).
///
/// ```
/// use tensor_geometry::{TwoErrorBoundInput, two_error_lower_bound};
/// let bound = two_error_lower_bound(TwoErrorBoundInput {
///     shared_index_cost: 12.0,
///     diameter: 3.0,
///     semiperimeter: 3.0,
///     log2_entry_count: 8.0,
///     alpha: 1.0 / 16.0,
///     beta: 1.0 / 16.0,
/// }).unwrap();
/// assert!((bound - 2.745_112_497_836_531).abs() < 1e-14);
/// ```
pub fn two_error_lower_bound(input: TwoErrorBoundInput) -> Option<f64> {
    let TwoErrorBoundInput {
        shared_index_cost,
        diameter,
        semiperimeter,
        log2_entry_count,
        alpha,
        beta,
    } = input;
    if [
        shared_index_cost,
        diameter,
        semiperimeter,
        log2_entry_count,
        alpha,
        beta,
    ]
    .into_iter()
    .any(|value| !value.is_finite() || value < 0.0)
    {
        return None;
    }
    let errors = alpha + beta;
    if errors >= 1.0 {
        return None;
    }

    // Multiply the larger factor by the error first: multiplying diameter
    // and log₂(D_Y) directly could overflow before scaling, and scaling
    // the smaller factor first could underflow before the other factor.
    let large = diameter.max(log2_entry_count);
    let small = diameter.min(log2_entry_count);
    let scaled = errors * large;
    let retained = (1.0 - errors) * shared_index_cost;
    let after_errors = (-scaled).mul_add(small, retained);

    // Fusing the final subtraction also lets the retained value offset
    // a geometric penalty that would overflow as a separate product.
    let estimate = semiperimeter.mul_add(-3.0_f64.log2(), after_errors);
    estimate.is_finite().then_some(estimate)
}
