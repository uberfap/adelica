//! Bounded automatic discovery for the checked almost-laminar solver.

use super::*;

/// An exact canonical minimum and the effective supports removed only
/// from the laminarity check (not from the objective).
#[derive(Clone, Debug)]
pub struct AutoLaminarMinRank {
    /// Exact minimum rank and its canonical first cut.
    pub minimum: LaminarMinRank,
    /// Deterministically selected smallest exception set, in discovery order.
    pub exceptions: Vec<PlacementId>,
}

#[derive(Clone, Copy)]
struct Branch {
    ends: [usize; 2],
    tried_second: bool,
}

impl Branch {
    fn selected(self) -> usize {
        self.ends[usize::from(self.tried_second)]
    }
}

fn first_crossing(
    groups: &[Group<'_>],
    sites: &[SiteId],
    removed: &[bool],
    owners: &mut [usize],
    work: &mut Work,
) -> Result<Option<[usize; 2]>, LaminarMinRankError> {
    work.charge(sites.len())?;
    work.charge(groups.len())?;
    owners.fill(0);
    for (child, &absent) in removed.iter().enumerate().skip(1) {
        if absent {
            continue;
        }
        match adopt_group(groups, child, sites, owners, work) {
            Ok(_) => {}
            Err(LaminarMinRankError::CrossingSupports { first, .. }) => {
                // Both supports are included in this state. IDs are unique
                // after collect_groups has removed repetitions.
                work.charge(groups.len())?;
                let prior = groups
                    .iter()
                    .position(|g| g.placement == first)
                    .expect("crossing witness names an included support");
                return Ok(Some([prior, child]));
            }
            Err(error) => return Err(error),
        }
    }
    Ok(None)
}

fn discover_exceptions(
    plan: &ExpressionPlan<'_>,
    placement: PlacementId,
    sites: &[SiteId],
    max_exceptions: usize,
    limits: LaminarMinRankLimits,
    work: &mut Work,
) -> Result<Vec<PlacementId>, LaminarMinRankError> {
    let reachable = plan.node_ids().len();
    let scratch = || {
        let groups = reachable.checked_add(1)?;
        let record_bytes = groups.checked_mul(size_of::<Group<'_>>() + size_of::<bool>())?;
        let owner_bytes = sites.len().checked_mul(size_of::<usize>())?;
        let branch_bytes = max_exceptions
            .min(reachable)
            .checked_mul(size_of::<Branch>() + size_of::<PlacementId>())?;
        record_bytes
            .checked_add(owner_bytes)?
            .checked_add(branch_bytes)
    };
    if scratch().is_none_or(|bytes| bytes > limits.max_scratch_bytes || bytes > isize::MAX as usize)
    {
        return Err(LaminarMinRankError::ScratchLimit);
    }

    let groups = collect_groups(plan, placement, sites, work)?;
    // The full root is never removable, and a single remaining proper
    // support is always laminar. No recursion or adjacency matrix is needed.
    let max_depth = max_exceptions.min(groups.len().saturating_sub(2));
    work.charge(sites.len())?;
    work.charge(groups.len())?;
    let mut owners = vec![0; sites.len()];
    let mut removed = vec![false; groups.len()];
    let mut stack: Vec<Branch> = Vec::with_capacity(max_depth);

    // Every solution has to remove at least one endpoint of the current
    // crossing. Try both possibilities, increasing the depth until the
    // first success. Thus failure at each smaller depth proves minimality.
    for depth in 0..=max_depth {
        loop {
            let Some(ends) = first_crossing(&groups, sites, &removed, &mut owners, work)? else {
                work.charge(stack.len())?;
                return Ok(stack
                    .iter()
                    .map(|branch| groups[branch.selected()].placement)
                    .collect());
            };
            if stack.len() < depth {
                work.charge(1)?;
                removed[ends[0]] = true;
                stack.push(Branch {
                    ends,
                    tried_second: false,
                });
                continue;
            }

            // Roll back exhausted subtrees. Returning to the empty stack
            // also restores the all-included state for the next depth.
            let mut advanced = false;
            while let Some(branch) = stack.last_mut() {
                work.charge(1)?;
                removed[branch.selected()] = false;
                if !branch.tried_second {
                    branch.tried_second = true;
                    removed[branch.selected()] = true;
                    advanced = true;
                    break;
                }
                stack.pop();
            }
            if !advanced {
                break;
            }
        }
    }
    Err(LaminarMinRankError::ExceptionLimit {
        maximum: max_exceptions,
    })
}

/// Discover a smallest exceptional-support set within the count cap, then
/// find the canonical first exact minimum proper cut. Returns `None` if
/// the root has fewer than two sites.
///
/// Each discovery branch removes one of the endpoints of a checked crossing.
/// The solver checks the remaining family's laminarity again, and evaluates
/// the original objective with every support included. Discovery is
/// exponential in the count cap; use a small cap. The work and scratch
/// limits cover both discovery and solving. The input is never mutated.
///
/// # Errors
///
/// [LaminarMinRankError::ExceptionLimit] means the count cap was proven
/// insufficient. [InvariantError::WorkLimit] (wrapped by
/// [LaminarMinRankError::Exact]) means the work allowance ran out and the
/// query is inconclusive, whether during discovery or final cut evaluation.
/// Invalid plans and other resource failures are also reported explicitly.
pub fn expression_minimum_rank_almost_laminar_auto(
    plan: &ExpressionPlan<'_>,
    max_exceptions: usize,
    limits: LaminarMinRankLimits,
) -> Result<Option<AutoLaminarMinRank>, LaminarMinRankError> {
    let &[root] = plan.roots() else {
        return Err(LaminarMinRankError::RootCount {
            actual: plan.roots().len(),
        });
    };
    let arena = plan.arena();
    let placement = arena.node(root)?.placement;
    let sites = arena.placement_sites(placement)?;
    if sites.len() < 2 {
        return Ok(None);
    }
    let mut work = Work::new(limits.exact);
    let exceptions =
        discover_exceptions(plan, placement, sites, max_exceptions, limits, &mut work)?;
    // The exception vector is still live in the second phase.
    let held = exceptions
        .len()
        .checked_mul(size_of::<PlacementId>())
        .ok_or(LaminarMinRankError::ScratchLimit)?;
    let solver_limits = LaminarMinRankLimits {
        max_scratch_bytes: limits
            .max_scratch_bytes
            .checked_sub(held)
            .ok_or(LaminarMinRankError::ScratchLimit)?,
        ..limits
    };
    let minimum = solve_almost_laminar(plan, &exceptions, solver_limits, &mut work)?;
    Ok(minimum.map(|minimum| AutoLaminarMinRank {
        minimum,
        exceptions,
    }))
}
