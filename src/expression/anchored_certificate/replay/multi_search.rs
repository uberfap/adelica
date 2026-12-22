//! Bounded rational coordinate search over a full free-site assignment.
use super::*;
use std::num::NonZeroUsize;

/// Controls an opt-in coordinate search for one or more free root labels.
#[derive(Clone, Copy, Debug)]
pub struct MultiSiteSearchOptions {
    /// Positive initial coordinate step; halved after a non-improving round.
    pub step: Q,
    /// Maximum upper checks, including the initial assignment and collisions.
    pub max_evaluations: NonZeroUsize,
    /// Placement feasibility domain used in every replay.
    pub domain: PlacementDomain,
    /// Resource limits for the lower check and each upper check independently.
    pub limits: AnchoredCertificateLimits,
}

/// Why the multi-site coordinate search stopped.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MultiSiteSearchStop {
    /// The returned feasible assignment has a certified zero gap.
    ProvedAttainment,
    /// The evaluation budget was consumed; no optimality claim is implied.
    EvaluationLimit,
}

/// The best verified placement seen by the bounded search.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MultiSiteSearchResult {
    /// Complete free-site assignment, sorted by site ID.
    pub placement: Vec<RationalFreeSite>,
    /// Independently replayable bounds for the returned assignment.
    pub verified: VerifiedPlacementGap,
    /// Number of upper-check attempts, including infeasible proposals.
    pub evaluations: usize,
    /// How the search terminated.
    pub stop: MultiSiteSearchStop,
}

/// A search failure; no unchecked placement is returned.
#[derive(Debug)]
#[non_exhaustive]
pub enum MultiSiteSearchError {
    /// The initial assignment must have at least one free site.
    NoFreeSites,
    /// The coordinate step must be positive.
    InvalidStep,
    /// Replay failed for reasons other than an infeasible neighbor.
    Replay(PlacementReplayError),
    /// Checked arithmetic or search storage failed.
    Arithmetic(AnchoredCertificateError),
}

impl fmt::Display for MultiSiteSearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoFreeSites => f.write_str("placement search needs at least one free site"),
            Self::InvalidStep => f.write_str("search step must be positive"),
            Self::Replay(e) => write!(f, "placement replay: {e}"),
            Self::Arithmetic(e) => write!(f, "placement search arithmetic: {e}"),
        }
    }
}

impl std::error::Error for MultiSiteSearchError {}

/// Try four axial moves at each free site, ranking proposals by their certified
/// upper bound for the full assignment. A round uses the same incumbent for
/// every move. Strict improvements replace the incumbent, and the step is
/// halved if a complete round finds none. Equal upper endpoints keep the
/// earlier candidate, using site-ID order and then +x, -x, +y, -y order.
///
/// The immutable lower witness is verified once. Every proposed assignment
/// is checked with the same upper verifier and collision policy as
/// [`verify_anchored_placement_gap`]. A colliding neighbor in the distinct
/// domain consumes one evaluation without becoming a candidate. The best
/// checked result is retained if the budget runs out during a round.
/// Per-check limits are not an aggregate work counter.
///
/// # Errors
/// Returns an error for an empty initial assignment, a nonpositive step,
/// infeasible initial coordinates or labels, replay failure, or checked
/// arithmetic/allocation failure. Never substitutes approximate bounds.
pub fn search_anchored_multi_site_gap(
    arena: &Arena,
    root: NodeId,
    anchors: &[RationalAnchor],
    components: &[AnchoredWitnessComponent],
    initial: &[RationalFreeSite],
    options: MultiSiteSearchOptions,
) -> Result<MultiSiteSearchResult, MultiSiteSearchError> {
    use MultiSiteSearchError as SearchError;
    let Some(&first) = initial.first() else {
        return Err(SearchError::NoFreeSites);
    };
    if options.step.numerator() <= 0 {
        return Err(SearchError::InvalidStep);
    }
    let lower = verify_anchored_lower_bound(arena, root, anchors, components, options.limits)
        .map_err(|e| SearchError::Replay(PlacementReplayError::Lower(e)))?;
    let replay = |placement: &[RationalFreeSite]| {
        let upper = evaluate_upper(
            arena,
            root,
            anchors,
            placement,
            options.domain,
            options.limits,
        )?;
        checked_gap(lower, upper)
    };
    // Replay validates root labels and the site limit before we copy them.
    let verified = replay(initial).map_err(SearchError::Replay)?;
    let mut placement = scratch(initial.len(), first).map_err(SearchError::Arithmetic)?;
    placement.copy_from_slice(initial);
    placement.sort_unstable_by_key(|s| s.site);
    let mut best = MultiSiteSearchResult {
        placement,
        verified,
        evaluations: 1,
        stop: MultiSiteSearchStop::EvaluationLimit,
    };
    let limit = options.max_evaluations.get();
    let mut step = options.step;
    let half = Q::new(1, 2).map_err(SearchError::Arithmetic)?;
    loop {
        if best.verified.proves_attainment() {
            best.stop = MultiSiteSearchStop::ProvedAttainment;
            return Ok(best);
        }
        if best.evaluations == limit {
            return Ok(best);
        }
        let mut picked = None;
        'neighbors: for site in 0..best.placement.len() {
            for (axis, positive) in [(0, true), (0, false), (1, true), (1, false)] {
                if best.evaluations == limit {
                    break 'neighbors;
                }
                let original = best.placement[site].point[axis];
                let proposal = if positive {
                    original.add(step)
                } else {
                    original.sub(step)
                }
                .map_err(SearchError::Arithmetic)?;
                best.placement[site].point[axis] = proposal;
                best.evaluations += 1;
                let checked = replay(&best.placement);
                best.placement[site].point[axis] = original;
                let checked = match checked {
                    Ok(value) => value,
                    Err(PlacementReplayError::Infeasible) => continue,
                    Err(error) => return Err(SearchError::Replay(error)),
                };
                if checked.proves_attainment() {
                    best.placement[site].point[axis] = proposal;
                    best.verified = checked;
                    best.stop = MultiSiteSearchStop::ProvedAttainment;
                    return Ok(best);
                }
                if checked
                    .upper
                    .less(best.verified.upper)
                    .map_err(SearchError::Arithmetic)?
                {
                    best.verified = checked;
                    picked = Some((site, axis, proposal));
                }
            }
        }
        if let Some((site, axis, proposal)) = picked {
            best.placement[site].point[axis] = proposal;
        } else if best.evaluations < limit {
            step = step.mul(half).map_err(SearchError::Arithmetic)?;
        }
    }
}
