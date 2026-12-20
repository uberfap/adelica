use crate::{TensorProduct, cost::sum_costs, semiperimeter};
use std::fmt;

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
    let (first, rest) = summands.split_first().ok_or(SpectralError::EmptySum)?;
    let sites = first.points();
    if sites.is_empty() {
        return Err(SpectralError::EmptyPlacement);
    }
    for (i, term) in rest.iter().enumerate() {
        if term.points() != sites {
            return Err(SpectralError::PlacementMismatch { summand: i + 1 });
        }
    }

    if rest.is_empty() {
        return first.geometric_cost().ok_or(SpectralError::Unrepresentable);
    }
    let scale = semiperimeter(sites).ok_or(SpectralError::Unrepresentable)?;
    if scale == 0. {
        return Ok(0.);
    }

    let mut costs = Vec::with_capacity(summands.len());
    let (mut peak, mut peak_index) = (0., 0);
    for term in summands {
        let cost = term
            .geometric_cost()
            .ok_or(SpectralError::Unrepresentable)?;
        if cost > peak {
            (peak, peak_index) = (cost, costs.len());
        }
        costs.push(cost);
    }
    // Factor out the largest unlogged value. Keep its unit contribution
    // separate so ln_1p retains small tails that would round away in 1+tail.
    let tail = sum_costs(
        costs
            .into_iter()
            .enumerate()
            .filter(|&(i, _)| i != peak_index)
            .map(|(_, cost)| Some(((cost - peak) / scale).exp2())),
    )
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
