use crate::{TensorProduct, semiperimeter, two_error_domain::strict_budget};
use std::fmt;

/// The absolute Frobenius norm of the residual L in Y = Z + G + L.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FrobeniusResidual {
    /// A finite, nonnegative norm. Use this variant for exactly zero.
    Absolute(f64),
    /// The finite base-two logarithm of a strictly positive norm.
    ///
    /// The magnitude itself does not need to fit in binary64.
    Log2(f64),
}

/// Caller-supplied decomposition data for the planar two-error theorem.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoErrorDecomposition {
    /// Absolute residual norm, not divided by the norm of Y.
    pub residual: FrobeniusResidual,
    /// Denominator bits b: entries of Z must lie in 2⁻ᵇℤ.
    pub denominator_bits: u64,
    /// Positive congruence bits q: entries of G must lie in 2ᑫℤ.
    pub congruence_bits: u64,
}

/// Diagnosed failure to evaluate the planar two-error expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TwoErrorEvaluationError {
    /// The theorem requires a nonempty placement.
    EmptyPlacement,
    /// Congruence bits must be at least one.
    ZeroCongruenceBits,
    /// The specified residual is outside its input variant's domain.
    InvalidResidual,
    /// The scaled positive residual ratio rounded to zero.
    ResidualUnderflow,
    /// The budget does not have a verifiably positive margin in this evaluation.
    ErrorBudgetExhausted,
    /// The reference geometry or its ambient or support logarithm is non-finite.
    ReferenceOutOfRange,
    /// The final estimate is non-finite.
    EstimateOutOfRange,
}

impl fmt::Display for TwoErrorEvaluationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::EmptyPlacement => "the two-error estimate requires a nonempty placement",
            Self::ZeroCongruenceBits => "congruence bits must be positive",
            Self::InvalidResidual => {
                "residual must be a nonnegative finite norm or finite log₂ norm"
            }
            Self::ResidualUnderflow => "the scaled positive residual ratio rounded to zero",
            Self::ErrorBudgetExhausted => {
                "the error budget is at, above, or too close to the strict limit"
            }
            Self::ReferenceOutOfRange => {
                "reference geometry or logarithmic dimension is out of range"
            }
            Self::EstimateOutOfRange => "the two-error estimate is out of range",
        })
    }
}

impl std::error::Error for TwoErrorEvaluationError {}

/// Estimated quantities used in the planar two-error expression.
///
/// The returned numbers are binary64 approximations, not certified intervals.
/// Individual penalty products may overflow while the fused estimate is finite.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoErrorEvaluation {
    /// Lower-bound expression for P(Z), evaluated without clamping negative values.
    pub estimate: f64,
    /// Geometric cost w(Y) of the reference product.
    pub shared_index_cost: f64,
    /// Diameter of the full placement, including isolated sites.
    pub diameter: f64,
    /// Spectral scale Δ(S), the convex-hull semiperimeter of the full placement.
    pub spectral_scale: f64,
    /// Log₂ of the number D_Y of all ambient entries, including zeros.
    pub log2_entry_count: f64,
    /// Log₂ of the Frobenius norm of the reference product Y.
    pub log2_reference_norm: f64,
    /// Norm error log₂(1 + 3‖L‖₍F₎/‖Y‖₍F₎).
    pub alpha: f64,
    /// Arithmetic error b/(b + q). This can round to one.
    pub beta: f64,
    /// The positive retained weight, evaluated as q/(b + q) − α.
    ///
    /// This can be positive even when constructing 1 − α − β in binary64
    /// would give zero.
    pub retained_fraction: f64,
    /// The term (1 − α − β)w(Y).
    pub retained_cost: f64,
    /// The term (α + β)diam(S)log₂(D_Y), or `None` if it overflows on its own.
    pub diameter_penalty: Option<f64>,
    /// The term Δ(S)log₂(3), or `None` if it overflows on its own.
    pub scale_penalty: Option<f64>,
}

impl TensorProduct {
    /// Evaluate the planar two-error expression on this shared-index product.
    ///
    /// For [*Arithmetic tensor geometry*, Theorem 1.1, Eq. (1.1)], uses the
    /// product as the nonzero reference Y and evaluates
    /// (1 − α − β)w(Y) − (α + β)diam(S)log₂(D_Y) − Δ(S)log₂(3).
    /// Uses the product's Frobenius norm to normalize the supplied residual,
    /// without constructing a dense tensor or forming that norm in linear units.
    ///
    /// Validates the scalar input domain and the nonempty placement. It does
    /// not verify Y = Z + G + L, the stated Frobenius norm of L, or the
    /// entrywise divisibility assumptions on Z and G. The computation does
    /// not evaluate P(Z) or certify the inequality. Working with rounded
    /// lengths, logarithms, exponentials and error fractions can affect the
    /// expression in either direction, especially near the error cutoff or
    /// after cancellation. A separate outward-rounded check rejects a residual
    /// whenever its interval cannot establish a strictly admissible budget;
    /// thus some valid inputs very close to the cutoff may be rejected.
    ///
    /// [*Arithmetic tensor geometry*, Theorem 1.1, Eq. (1.1)]: https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf
    ///
    /// ```
    /// use tensor_geometry::{FrobeniusResidual, Point, TensorProduct, TwoErrorDecomposition};
    /// let mut tensor = TensorProduct::new([
    ///     Point::new(0.0, 0.0).unwrap(),
    ///     Point::new(3.0, 0.0).unwrap(),
    /// ]);
    /// tensor.add_index(&[0, 1], 16).unwrap();
    /// let out = tensor.evaluate_two_error_bound(TwoErrorDecomposition {
    ///     residual: FrobeniusResidual::Absolute(0.0),
    ///     denominator_bits: 0,
    ///     congruence_bits: 1,
    /// }).unwrap();
    /// assert_eq!(out.log2_entry_count, 8.0);
    /// assert_eq!(out.log2_reference_norm, 2.0);
    /// assert!((out.estimate - 7.245_112_497_836_531).abs() < 1e-14);
    /// ```
    pub fn evaluate_two_error_bound(
        &self,
        decomposition: TwoErrorDecomposition,
    ) -> Result<TwoErrorEvaluation, TwoErrorEvaluationError> {
        use TwoErrorEvaluationError::*;

        if self.site_count() == 0 {
            return Err(EmptyPlacement);
        }
        let b = decomposition.denominator_bits;
        let q = decomposition.congruence_bits;
        if q == 0 {
            return Err(ZeroCongruenceBits);
        }

        let log2_reference_norm = self.log2_frobenius_norm();
        if !log2_reference_norm.is_finite() {
            return Err(ReferenceOutOfRange);
        }
        let log2_3 = 3.0_f64.log2();
        let alpha = log_norm_error(decomposition.residual, log2_reference_norm, log2_3)?;
        if !strict_budget(
            self.supports().map(|(_, dimension)| dimension),
            decomposition.residual,
            b,
            q,
        ) {
            return Err(ErrorBudgetExhausted);
        }
        let bit_total = (u128::from(b) + u128::from(q)) as f64;
        let beta = b as f64 / bit_total;
        let retained_fraction = q as f64 / bit_total - alpha;
        if retained_fraction <= 0.0 {
            return Err(ErrorBudgetExhausted);
        }

        let shared_index_cost = self.geometric_cost().ok_or(ReferenceOutOfRange)?;
        let diameter = self.placement_diameter().ok_or(ReferenceOutOfRange)?;
        let spectral_scale = semiperimeter(self.points()).ok_or(ReferenceOutOfRange)?;
        let log2_entry_count = self.ambient_entry_count().log2();
        if !log2_entry_count.is_finite() {
            return Err(ReferenceOutOfRange);
        }

        // Do not recover the total error from 1 - retained_fraction: that
        // subtraction can erase errors much smaller than one.
        let error = (alpha + beta).min(1.0);
        let scaled_error = error * diameter.max(log2_entry_count);
        let small = diameter.min(log2_entry_count);
        let retained_cost = retained_fraction * shared_index_cost;
        let after_diameter = (-scaled_error).mul_add(small, retained_cost);
        let estimate = spectral_scale.mul_add(-log2_3, after_diameter);
        if !estimate.is_finite() {
            return Err(EstimateOutOfRange);
        }

        let diameter_penalty = scaled_error * small;
        let scale_penalty = spectral_scale * log2_3;
        Ok(TwoErrorEvaluation {
            estimate,
            shared_index_cost,
            diameter,
            spectral_scale,
            log2_entry_count,
            log2_reference_norm,
            alpha,
            beta,
            retained_fraction,
            retained_cost,
            diameter_penalty: diameter_penalty.is_finite().then_some(diameter_penalty),
            scale_penalty: scale_penalty.is_finite().then_some(scale_penalty),
        })
    }
}

fn log_norm_error(
    residual: FrobeniusResidual,
    reference: f64,
    log2_3: f64,
) -> Result<f64, TwoErrorEvaluationError> {
    use TwoErrorEvaluationError::*;

    let residual_log2 = match residual {
        FrobeniusResidual::Absolute(norm) => {
            if !norm.is_finite() || norm < 0.0 {
                return Err(InvalidResidual);
            }
            if norm == 0.0 {
                return Ok(0.0);
            }
            norm.log2()
        }
        FrobeniusResidual::Log2(log2) if log2.is_finite() => log2,
        _ => return Err(InvalidResidual),
    };
    let scaled_log2 = (residual_log2 - reference) + log2_3;
    if scaled_log2 >= 0.0 {
        // 3‖L‖/‖Y‖ >= 1 implies alpha >= 1, independent of beta.
        return Err(ErrorBudgetExhausted);
    }
    let scaled = scaled_log2.exp2();
    if scaled == 0.0 {
        return Err(ResidualUnderflow);
    }
    Ok(scaled.ln_1p() / std::f64::consts::LN_2)
}
