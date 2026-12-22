//! Bounded exact-rational pattern search. The verifier, not the
//! proposal heuristic, supplies every bound returned to the caller.
use super::*;
use std::num::NonZeroUsize;

/// Controls an opt-in local search for the coordinates of one free root site.
#[derive(Clone, Copy, Debug)]
pub struct SingleSiteSearchOptions {
    /// Initial feasible rational placement.
    pub initial: RationalFreeSite,
    /// Positive initial coordinate step; halved after a non-improving round.
    pub step: Q,
    /// The maximum number of feasible-upper checks, including the initial
    /// placement and rejected collision candidates.
    pub max_evaluations: NonZeroUsize,
    /// Requested placement feasibility domain.
    pub domain: PlacementDomain,
    /// Resource limits for the lower check and each upper check independently.
    pub limits: AnchoredCertificateLimits,
}

/// Why the bounded search stopped.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SingleSiteSearchStop {
    /// The returned feasible placement has a certified zero gap.
    ProvedAttainment,
    /// The caller's evaluation budget has been consumed. This does not imply
    /// either local or global optimality.
    EvaluationLimit,
}

/// The best verified upper endpoint seen by the local search.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SingleSiteSearchResult {
    /// Coordinates used to obtain the following certificate.
    pub placement: RationalFreeSite,
    /// Independently replayed lower and upper bounds at those coordinates.
    pub verified: VerifiedPlacementGap,
    /// Number of verification attempts, including infeasible proposals.
    pub evaluations: usize,
    /// Search termination reason.
    pub stop: SingleSiteSearchStop,
}

/// A local search failure; no unchecked placement is returned.
#[derive(Debug)]
#[non_exhaustive]
pub enum SingleSiteSearchError {
    /// The proposed search step must be positive.
    InvalidStep,
    /// A replay failed for reasons other than an infeasible neighbor.
    Replay(PlacementReplayError),
    /// Checked coordinate arithmetic or upper-bound comparison failed.
    Arithmetic(AnchoredCertificateError),
}

impl fmt::Display for SingleSiteSearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidStep => f.write_str("search step must be positive"),
            Self::Replay(e) => write!(f, "placement replay: {e}"),
            Self::Arithmetic(e) => write!(f, "placement search arithmetic: {e}"),
        }
    }
}

impl std::error::Error for SingleSiteSearchError {}

/// Try four axial rational neighbors of the current best placement, accepting
/// only a strictly smaller certified upper bound. Halve the step after a
/// round with no improvement. One fixed lower witness is supplied by the
/// caller; a zero gap proves attainment, not merely heuristic convergence.
///
/// The initial witness must have exactly the one free root label; an
/// infeasible initial point is an error. Infeasible neighbors are skipped,
/// but consume an evaluation. The fixed lower witness is verified once
/// because only the free position changes. Resource limits apply separately to
/// the lower check and each upper check, not to the total search.
///
/// # Errors
/// Returns an error for a nonpositive step, a failed initial replay, resource
/// failures (including during a trial), or checked rational arithmetic failure.
/// No approximate or unverified bound replaces a failed replay.
pub fn search_anchored_single_site_gap(
    arena: &Arena,
    root: NodeId,
    anchors: &[RationalAnchor],
    components: &[AnchoredWitnessComponent],
    options: SingleSiteSearchOptions,
) -> Result<SingleSiteSearchResult, SingleSiteSearchError> {
    use SingleSiteSearchError as SearchError;
    if options.step.numerator() <= 0 {
        return Err(SearchError::InvalidStep);
    }
    let lower = verify_anchored_lower_bound(arena, root, anchors, components, options.limits)
        .map_err(|e| SearchError::Replay(PlacementReplayError::Lower(e)))?;
    let replay = |point: RationalFreeSite| {
        let upper = evaluate_upper(
            arena,
            root,
            anchors,
            &[point],
            options.domain,
            options.limits,
        )?;
        checked_gap(lower, upper)
    };
    let mut best = SingleSiteSearchResult {
        placement: options.initial,
        verified: replay(options.initial).map_err(SearchError::Replay)?,
        evaluations: 1,
        stop: SingleSiteSearchStop::EvaluationLimit,
    };
    let mut step = options.step;
    let half = Q::new(1, 2).map_err(SearchError::Arithmetic)?;
    loop {
        if best.verified.proves_attainment() {
            best.stop = SingleSiteSearchStop::ProvedAttainment;
            return Ok(best);
        }
        if best.evaluations == options.max_evaluations.get() {
            return Ok(best);
        }
        let origin = best.placement;
        let mut improved = false;
        for (axis, positive) in [(0, true), (0, false), (1, true), (1, false)] {
            if best.evaluations == options.max_evaluations.get() {
                return Ok(best);
            }
            let mut candidate = origin;
            candidate.point[axis] = if positive {
                candidate.point[axis].add(step)
            } else {
                candidate.point[axis].sub(step)
            }
            .map_err(SearchError::Arithmetic)?;
            best.evaluations += 1;
            let checked = match replay(candidate) {
                Ok(value) => value,
                Err(PlacementReplayError::Infeasible) => continue,
                Err(error) => return Err(SearchError::Replay(error)),
            };
            if checked.proves_attainment() {
                // Both candidates share a lower bound, and the previous
                // best did not attain it. No rational comparison is needed.
                best.placement = candidate;
                best.verified = checked;
                best.stop = SingleSiteSearchStop::ProvedAttainment;
                return Ok(best);
            }
            if checked
                .upper
                .less(best.verified.upper)
                .map_err(SearchError::Arithmetic)?
            {
                best.placement = candidate;
                best.verified = checked;
                improved = true;
            }
        }
        if !improved && best.evaluations < options.max_evaluations.get() {
            step = step.mul(half).map_err(SearchError::Arithmetic)?;
        }
    }
}
