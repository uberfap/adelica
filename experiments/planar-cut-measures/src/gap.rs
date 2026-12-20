use crate::{Scale, component};

/// A geometric mass estimate and weighted log odds on one positive cut.
///
/// The odds are log₂(m₁r₁/(m₂r₂)), including the fixed positive
/// block multiplicities. A rounded log odds value is not a rank
/// comparison or an exact proportionality witness.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContrastSample {
    pub estimated_mass: f64,
    pub log2_odds: f64,
}

/// Numerical evaluation of the two-child interval-curvature bounds.
///
/// Each field is `None` if its positive estimate does not round to a
/// finite positive binary64. These are not outward-rounded intervals.
/// In particular zero variance in the supplied logs cannot certify
/// proportionality of exact integer rank profiles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoChildGapEstimates {
    pub total_mass: Option<f64>,
    pub contrast_variance: Option<f64>,
    pub local_lower: Option<f64>,
    pub local_upper: Option<f64>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GapEstimateError {
    EmptyCuts,
    InvalidSample { cut: usize },
    PairBudget,
}

impl std::fmt::Display for GapEstimateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyCuts => f.write_str("the positive-scale estimate needs a cut"),
            Self::InvalidSample { cut } => {
                write!(f, "invalid estimated mass or log odds at cut {cut}")
            }
            Self::PairBudget => f.write_str("the variance pair count exceeds the budget"),
        }
    }
}

impl std::error::Error for GapEstimateError {}

/// Estimate the two-child **local** Jensen gap's lower and upper
/// bounds from [the curvature formula in #64](https://github.com/uberfap/adelica/pull/64).
///
/// Input must include every positive-mass cut for the claimed profile.
/// Do not drop a separated cut whose numeric mass is unavailable. This
/// routine does not include gap contributions inherited from children.
/// It also cannot prove that the profile came from an admitted expression.
///
/// Evaluate weighted contrast variance as a sum over unordered cut pairs,
/// avoiding cancellation of two moments. The exact formula brackets the
/// local gap by (total mass / 2) times variance times the minimum/maximum
/// curvature of the binary log-partition over the supplied log odds range.
/// These numerical evaluations do not certify bounds on the exact inputs.
pub fn two_child_gap_estimates(
    samples: &[ContrastSample],
    max_pairs: usize,
) -> Result<TwoChildGapEstimates, GapEstimateError> {
    let n = samples.len();
    if n == 0 {
        return Err(GapEstimateError::EmptyCuts);
    }
    let pairs = if n % 2 == 0 {
        (n / 2).checked_mul(n - 1)
    } else {
        n.checked_mul((n - 1) / 2)
    };
    if pairs.filter(|&count| count <= max_pairs).is_none() {
        return Err(GapEstimateError::PairBudget);
    }

    let mut total = Scale::ZERO;
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    for (i, sample) in samples.iter().enumerate() {
        if !sample.estimated_mass.is_finite()
            || sample.estimated_mass <= 0.0
            || !sample.log2_odds.is_finite()
        {
            return Err(GapEstimateError::InvalidSample { cut: i });
        }
        total = total.add(Scale::new(sample.estimated_mass, 0));
        low = low.min(sample.log2_odds);
        high = high.max(sample.log2_odds);
    }
    let weights: Vec<_> = samples
        .iter()
        .map(|s| Scale::new(s.estimated_mass, 0).div(total))
        .collect();
    let mut variance = Scale::ZERO;
    for (i, a) in samples.iter().enumerate() {
        for (j, b) in samples.iter().enumerate().skip(i + 1) {
            let contrast = component([a.log2_odds, -b.log2_odds, 0.0, 0.0]).abs;
            variance = variance.add(weights[i].mul(weights[j]).mul(contrast).mul(contrast));
        }
    }
    let far = low.abs().max(high.abs());
    let near = if low <= 0.0 && high >= 0.0 {
        0.0
    } else {
        low.abs().min(high.abs())
    };
    let bound = |point| {
        if variance.is_zero() {
            Some(0.0)
        } else {
            curvature(point).and_then(|curv| curv.mul(total).mul(variance).half().to_f64())
        }
    };

    Ok(TwoChildGapEstimates {
        total_mass: total.to_f64(),
        contrast_variance: variance.to_f64(),
        local_lower: bound(far),
        local_upper: bound(near),
    })
}

fn curvature(abs_eta: f64) -> Option<Scale> {
    // At higher separation the exact curvature cannot contribute a
    // representable positive result: finite binary64 masses and contrasts
    // (even after subtraction) leave many orders of magnitude of slack.
    if abs_eta > 8192.0 {
        return None;
    }
    let exponent = -abs_eta;
    let whole = exponent.floor();
    let tail = Scale::new((exponent - whole).exp2(), whole as i32);
    let apparent = tail.to_f64().unwrap_or(0.0);
    let denominator = (1.0 + apparent).powi(2);
    Some(
        Scale::new(std::f64::consts::LN_2, 0)
            .mul(tail)
            .div(Scale::new(denominator, 0)),
    )
}
