//! Grouped block softmax and scale-weighted KL, adapted from the independently
//! tested entropy-flow experiment (adelica PR #73).
use crate::cost::sum_costs;
use std::f64::consts::{LN_2, LOG2_E};
use std::num::NonZeroU128;

pub(crate) const ZERO_LOG: f64 = f64::NEG_INFINITY;

pub(crate) struct BlockPolicy {
    pub(crate) height: f64,
    pub(crate) scale: f64,
    peak: f64,
    largest_score: f64,
    common_count_log: f64,
    log_tail: f64,
    pub(crate) log_probabilities: Vec<f64>,
    pub(crate) entropy_log: f64,
}

pub(crate) fn log_add(a: f64, b: f64) -> f64 {
    let (hi, lo) = (a.max(b), a.min(b));
    if lo == ZERO_LOG || hi == f64::INFINITY {
        return hi;
    }
    hi + (lo - hi).exp2().ln_1p() * LOG2_E
}

struct Normalization {
    height: f64,
    peak: f64,
    largest_score: f64,
    common_count_log: f64,
    log_tail: f64,
    scores: Vec<f64>,
}

fn normalize(terms: &[(f64, NonZeroU128)], scale: f64) -> Option<Normalization> {
    if !scale.is_finite()
        || scale < 0.
        || terms
            .iter()
            .any(|&(height, _)| !height.is_finite() || height < 0.)
    {
        return None;
    }
    let peak = terms.iter().map(|t| t.0).fold(0., f64::max);
    let common = terms.first()?.1;
    let equal_counts = terms.iter().all(|&(_, m)| m == common);
    // Identical counts are an exact common factor of the partition sum.
    // Keep that factor outside the probabilities: adding up to 128 bits to
    // every score first could erase a small, still representable height gap.
    let common_count_log = if equal_counts {
        (common.get() as f64).log2()
    } else {
        0.
    };
    let scores: Vec<_> = terms
        .iter()
        .map(|&(h, m)| {
            let count = if equal_counts {
                0.
            } else {
                (m.get() as f64).log2()
            };
            let delta = h - peak;
            if scale == 0. {
                if delta == 0. { count } else { ZERO_LOG }
            } else {
                count + delta / scale
            }
        })
        .collect();
    let (largest, &largest_score) = scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    let tail = sum_costs(
        scores
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != largest)
            .map(|(_, x)| Some((x - largest_score).exp2())),
    )?;
    let log_tail = tail.ln_1p() * LOG2_E;
    let height = peak + scale * ((common_count_log + largest_score) + log_tail);
    height.is_finite().then_some(Normalization {
        height,
        peak,
        largest_score,
        common_count_log,
        log_tail,
        scores,
    })
}

pub(crate) fn block_policy(terms: &[(f64, NonZeroU128)], scale: f64) -> Option<BlockPolicy> {
    let Normalization {
        height,
        peak,
        largest_score,
        common_count_log,
        log_tail,
        mut scores,
    } = normalize(terms, scale)?;
    let mut entropy = ZERO_LOG;
    for (score, &(_, m)) in scores.iter_mut().zip(terms) {
        // Do not absorb a tiny log1p-tail into largest_score before subtracting
        // it, or the largest group's finite log odds round to exactly zero.
        *score = (*score - largest_score) - log_tail;
        if *score != ZERO_LOG {
            let surprise = (m.get() as f64).log2() - *score;
            entropy = log_add(entropy, *score + surprise.log2());
        }
    }
    Some(BlockPolicy {
        height,
        scale,
        peak,
        largest_score,
        common_count_log,
        log_tail,
        log_probabilities: scores,
        entropy_log: entropy,
    })
}

pub(crate) fn relative_slack(
    source: &BlockPolicy,
    target: &BlockPolicy,
    target_terms: &[(f64, NonZeroU128)],
) -> Option<f64> {
    if source.log_probabilities.len() != target_terms.len()
        || target.log_probabilities.len() != target_terms.len()
    {
        return None;
    }
    let mut result = ZERO_LOG;
    for ((&q, &p), &(h, m)) in source
        .log_probabilities
        .iter()
        .zip(&target.log_probabilities)
        .zip(target_terms)
    {
        let delta = target.peak - h;
        let term = if target.scale == 0. {
            q + delta.log2()
        } else if q == ZERO_LOG {
            target.scale.log2() + p - LN_2.log2()
        } else if p == ZERO_LOG {
            // Recover target scale times (log2(q/p) - log2(e)) before
            // weighting. The unscaled gap may exceed the binary64 range.
            let offset = q
                + (target.common_count_log - (m.get() as f64).log2())
                + target.largest_score
                + target.log_tail
                - LOG2_E;
            let scaled = target.scale.mul_add(offset, delta);
            if !scaled.is_finite() || scaled < 0. {
                return None;
            }
            q + scaled.log2()
        } else {
            relative_component_log(q, p, target.scale)
        };
        result = log_add(result, term);
    }
    (result.is_finite() || result == ZERO_LOG).then_some(result)
}

// Log2 of t*q*(exp(x)-1-x)/ln(2), x=ln(p/q). All terms are nonnegative;
// the p-q correction cancels after summation in real arithmetic.
fn relative_component_log(q: f64, p: f64, t: f64) -> f64 {
    let bits = p - q;
    if bits == 0. {
        return ZERO_LOG;
    }
    let x = bits * LN_2;
    let scale = t.log2() - LN_2.log2();
    if x > 0.5 {
        let corr = if x > 50. {
            0.
        } else {
            (-(1. + x) * (-x).exp()).ln_1p() * LOG2_E
        };
        scale + p + corr
    } else if x < -0.5 {
        scale + q + (x.exp_m1() - x).log2()
    } else {
        // exp(x)-1-x = x² * sum_{k>=0} x^k/(k+2)!.
        let (mut term, mut sum) = (0.5, 0.5);
        for k in 3..=18 {
            term *= x / f64::from(k);
            sum += term;
        }
        scale + q + 2. * (bits.abs().log2() + LN_2.log2()) + sum.log2()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_counts_preserve_tiny_dominant_log_probability() {
        let terms = [(0., NonZeroU128::MAX), (0., NonZeroU128::MIN)];
        let scores = block_policy(&terms, 1.).unwrap();
        assert!(scores.log_probabilities[0] < 0.);
        let expected = -2_f64.powi(-128) * LOG2_E;
        assert!(((scores.log_probabilities[0] / expected) - 1.).abs() < 5e-15);
    }

    #[test]
    fn scale_weighting_recovers_regret_from_a_normalized_gap_overflow() {
        let reference_terms = [(0., NonZeroU128::MIN); 2];
        let target_terms = [(10., NonZeroU128::MIN), (0., NonZeroU128::MIN)];
        let source = block_policy(&reference_terms, 1.).unwrap();
        let target = block_policy(&target_terms, f64::MIN_POSITIVE).unwrap();
        assert_eq!(target.log_probabilities[1], ZERO_LOG);
        let slack = relative_slack(&source, &target, &target_terms)
            .unwrap()
            .exp2();
        assert!((slack - 5.).abs() < 2e-14);
    }

    #[test]
    fn extreme_scale_restores_a_regret_small_probability_would_underflow() {
        let m = NonZeroU128::MIN;
        let old = [(0., m), (1200., m)];
        let new = [(0., m), (1201. * 2_f64.powi(500), m)];
        let source = block_policy(&old, 1.).unwrap();
        let target = block_policy(&new, 2_f64.powi(500)).unwrap();
        assert_eq!(source.log_probabilities[0].exp2(), 0.);
        assert_eq!(target.log_probabilities[0].exp2(), 0.);
        let loss = relative_slack(&source, &target, &new).unwrap().exp2();
        let expected = 1. - 0.5 * LOG2_E;
        assert!((loss / 2_f64.powi(-700) - expected).abs() < 2e-13);
    }
}
