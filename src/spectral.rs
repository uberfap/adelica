use crate::{TensorProduct, cost::sum_costs, semiperimeter};
use std::{fmt, num::NonZeroU128};

/// Why a full-placement spectral direct sum could not be evaluated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpectralError {
    /// An empty direct sum is the zero tensor, outside this finite-valued API.
    EmptySum,
    /// Spectral direct sums require at least one placed site.
    EmptyPlacement,
    /// This zero-based summand has a different ordered site list.
    PlacementMismatch { summand: usize },
    /// A required scale, summand cost or result was not finite.
    Unrepresentable,
}

impl fmt::Display for SpectralError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySum => f.write_str("the spectral direct sum needs at least one summand"),
            Self::EmptyPlacement => f.write_str("the spectral direct sum needs at least one site"),
            Self::PlacementMismatch { summand } => {
                write!(f, "summand {summand} has a different ordered site list")
            }
            Self::Unrepresentable => f.write_str("the spectral cost is not representable"),
        }
    }
}

impl std::error::Error for SpectralError {}

/// Evaluate the planar spectral cost of a **block-disjoint direct sum**
/// of nonzero products of independent shared indices.
///
/// All summands must have the same nonempty, ordered site list. This means
/// every summand gets a separate block at every placed point, including
/// points at which its local factor is trivial. Coincident sites denote
/// one geometric point in the spectral functional. Summands need not
/// have the same local dimensions or the same index supports.
///
/// At a placement with half-perimeter `scale > 0`, a summand of geometric
/// cost `h` has unlogged value `2^(h / scale)`. The unlogged values add
/// under the block-disjoint direct sum. This function returns `scale`
/// times the binary logarithm of that sum, or zero at a one-point
/// placement. A single summand gives its geometric cost. The formula is
/// exact in real arithmetic; geometry and evaluation use binary64
/// estimates. The max-shifted calculation does not materialize unlogged
/// values, ranks, or dense tensors.
///
/// This is not an evaluator for arbitrary tensors, ordinary tensor sums
/// in a shared format, or sums tagged at only some of the points. See
/// Theorem 1.1 and §3.2 of [Arithmetic tensor geometry].
///
/// [Arithmetic tensor geometry]: https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf
///
/// # Errors
///
/// Returns [`SpectralError`] for an empty list or placement, a mismatched
/// site list, or an unrepresentable cost or scale.
pub fn spectral_direct_sum_cost(summands: &[TensorProduct]) -> Result<f64, SpectralError> {
    spectral_sum(summands.iter().map(|term| (term, NonZeroU128::MIN)))
}

/// Evaluate a [spectral direct sum](spectral_direct_sum_cost) in which each
/// summand occurs in a specified positive number of separate blocks.
///
/// At positive placement scale `scale`, a pair `(term, count)` contributes
/// `count × 2^(h / scale)` to the unlogged sum, where `h` is the geometric
/// cost of `term`. All summands use the same nonempty ordered site list.
/// Counts are positive by type and need not have a sum representable in
/// `u128`. Neither the blocks nor the unshifted values are materialized.
/// Costs and logarithms are binary64 estimates, including for large counts.
/// A nonempty one-point placement has cost zero regardless of counts.
///
/// # Errors
///
/// Returns the same errors as [`spectral_direct_sum_cost`]. A placement
/// mismatch identifies the zero-based counted summand, not a copy within it.
pub fn spectral_counted_direct_sum_cost(
    summands: &[(&TensorProduct, NonZeroU128)],
) -> Result<f64, SpectralError> {
    spectral_sum(summands.iter().copied())
}

fn spectral_sum<'a>(
    summands: impl ExactSizeIterator<Item = (&'a TensorProduct, NonZeroU128)> + Clone,
) -> Result<f64, SpectralError> {
    let (first, count) = summands.clone().next().ok_or(SpectralError::EmptySum)?;
    let sites = first.points();
    if sites.is_empty() {
        return Err(SpectralError::EmptyPlacement);
    }
    for (i, (term, _)) in summands.clone().enumerate().skip(1) {
        if term.points() != sites {
            return Err(SpectralError::PlacementMismatch { summand: i });
        }
    }

    if summands.len() == 1 && count == NonZeroU128::MIN {
        return first.geometric_cost().ok_or(SpectralError::Unrepresentable);
    }
    let scale = semiperimeter(sites).ok_or(SpectralError::Unrepresentable)?;
    if scale == 0. {
        return Ok(0.);
    }

    let mut costs = Vec::with_capacity(summands.len());
    let (mut peak, mut peak_index) = (0., 0);
    for (term, count) in summands {
        let cost = term
            .geometric_cost()
            .ok_or(SpectralError::Unrepresentable)?;
        if cost > peak {
            (peak, peak_index) = (cost, costs.len());
        }
        costs.push((cost, count));
    }
    // Factor out the largest single-copy value. Its one exact unit is kept
    // separate for log1p; subtract that copy in integer arithmetic first.
    // The remaining shifted contributions are bounded by their counts.
    let tail = sum_costs(costs.into_iter().enumerate().map(|(i, (cost, count))| {
        let remaining = count.get() - u128::from(i == peak_index);
        if remaining == 0 || cost == peak {
            return Some(remaining as f64);
        }
        // Combine the multiplicity with the exponent before exp2, not with
        // an already rounded (possibly underflowed) shifted power.
        Some((((cost - peak) / scale) + (remaining as f64).log2()).exp2())
    }))
    .ok_or(SpectralError::Unrepresentable)?;
    let logarithm = if tail < 1. {
        tail.ln_1p() * std::f64::consts::LOG2_E
    } else {
        (1. + tail).log2()
    };
    let value = peak + scale * logarithm;
    value
        .is_finite()
        .then_some(value)
        .ok_or(SpectralError::Unrepresentable)
}
