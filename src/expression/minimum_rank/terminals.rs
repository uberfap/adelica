//! Checked exact witnesses and lower bounds for terminal-constrained cuts.

use super::*;

/// A checked rank bracket over cuts obeying the named terminal constraints.
///
/// The upper endpoint is the actual rank of the returned cut. The lower
/// endpoint is certified across every admissible cut, not an estimate of
/// the witness's rank.
#[derive(Clone, Debug)]
pub struct TerminalMinRankBounds {
    lower: ExactInvariant,
    upper: ExactInvariant,
    side: Vec<bool>,
    refinements: usize,
}

impl TerminalMinRankBounds {
    /// Certified lower bound on the minimum admissible rank.
    pub fn lower_bound(&self) -> &ExactInvariant {
        &self.lower
    }

    /// Actual rank at [Self::upper_side].
    pub fn upper_bound(&self) -> &ExactInvariant {
        &self.upper
    }

    /// Witness flags in canonical root site order, with terminal
    /// orientation preserved, even when site zero is pinned true.
    pub fn upper_side(&self) -> &[bool] {
        &self.side
    }

    /// The exact minimum and the least minimizing mask, when the bracket
    /// closes. Site zero is the least significant bit; masks need not fit a
    /// machine integer. Does not complement the caller's orientation.
    pub fn canonical_minimum(&self) -> Option<(&ExactInvariant, &[bool])> {
        (self.lower == self.upper).then_some((&self.upper, &self.side))
    }

    /// Refined prefix count, excluding the root bound and initial witness.
    pub fn refinements(&self) -> usize {
        self.refinements
    }
}

struct Pending {
    lower: ExactInvariant,
    right_pending: bool,
}

fn assign_terminals(
    sites: &[SiteId],
    pins: &mut [Option<bool>],
    terminals: &[SiteId],
    side: bool,
    work: &mut Work,
) -> Result<(), MinRankBoundsError> {
    for &site in terminals {
        work.charge(sites.len().ilog2() as usize + 1)?;
        let i = sites
            .binary_search(&site)
            .map_err(|_| MinRankBoundsError::TerminalOutsideRoot { site })?;
        if pins[i].replace(side).is_some() {
            return Err(MinRankBoundsError::RepeatedTerminal { site });
        }
    }
    Ok(())
}

fn make_side(pins: &[Option<bool>], work: &mut Work) -> Result<Vec<bool>, InvariantError> {
    work.charge(pins.len())?;
    Ok(pins.iter().map(|p| p.unwrap_or(false)).collect())
}

fn finish(
    upper: ExactInvariant,
    side: Vec<bool>,
    refinements: usize,
    current: Option<&ExactInvariant>,
    stack: &[Pending],
    work: &mut Work,
) -> Result<TerminalMinRankBounds, MinRankBoundsError> {
    // All unvisited masks lie in the current prefix or one of its pending
    // siblings. A parent's bound is valid for its as-yet-unexpanded child.
    let mut lower = &upper;
    work.charge(stack.len())?;
    for bound in current.into_iter().chain(
        stack
            .iter()
            .filter(|frame| frame.right_pending)
            .map(|frame| &frame.lower),
    ) {
        if checked_cmp(bound, lower, work)?.is_lt() {
            lower = bound;
        }
    }
    let lower = work.clone_value(lower)?;
    Ok(TerminalMinRankBounds {
        lower,
        upper,
        side,
        refinements,
    })
}

/// Bound the minimum exact cut rank when designated root labels must stay
/// on opposite sides, and optionally refine the bracket.
///
/// Both terminal lists must be nonempty, disjoint, and contain no repeated
/// labels. Unpinned sites can go on either side. The initial witness sets
/// every unpinned site false. The recursive lower bound activates a support
/// only when its assigned labels force a split; all other ranks are at least
/// one. No submodularity is assumed.
///
/// `max_refinements` bounds additional evaluated prefixes after the initial
/// bound and witness. Zero requests just the initial bracket. The search
/// may be exponential if the caller permits a large number of refinements.
/// The original plan and arena are never mutated.
///
/// # Errors
///
/// Invalid terminal assignments and root counts are errors. The configured
/// scratch and exact arithmetic/work limits cover the entire query; a hard
/// limit returns an error, not a partial result. Only reaching the separate
/// prefix-refinement cap returns an open bracket.
pub fn expression_minimum_rank_between(
    plan: &ExpressionPlan<'_>,
    false_terminals: &[SiteId],
    true_terminals: &[SiteId],
    max_refinements: usize,
    limits: MinRankBoundsLimits,
) -> Result<TerminalMinRankBounds, MinRankBoundsError> {
    let &[root] = plan.roots() else {
        return Err(MinRankBoundsError::RootCount {
            actual: plan.roots().len(),
        });
    };
    if false_terminals.is_empty() || true_terminals.is_empty() {
        return Err(MinRankBoundsError::MissingTerminalSide);
    }
    let arena = plan.arena();
    let sites = arena.placement_sites(arena.node(root)?.placement)?;
    // The existing pair/tree preflight conservatively reserves 2n+r+16
    // rank slots and 12n+3r words. This query uses at most n pending
    // bounds, the pass's r node ranks, and linear masks/indices.
    check_scratch(sites.len(), plan.node_ids().len(), limits)?;

    let mut work = Work::new(limits.exact);
    work.charge(sites.len())?;
    let mut pins = vec![None; sites.len()];
    assign_terminals(sites, &mut pins, false_terminals, false, &mut work)?;
    assign_terminals(sites, &mut pins, true_terminals, true, &mut work)?;
    work.charge(sites.len())?;
    let free: Vec<_> = (0..sites.len())
        .rev()
        .filter(|&i| pins[i].is_none())
        .collect();
    let mut stack: Vec<Pending> = Vec::with_capacity(free.len());
    let mut pass = RankPass::new(plan, &mut work)?;
    let mut best_side = make_side(&pins, &mut work)?;
    let mut upper = pass.evaluate_actual(sites, &best_side, &mut work)?;
    let mut lower = pass.evaluate(Mode::Forced { sites, pins: &pins }, &mut work)?;
    let mut refinements = 0;

    // Explore free bits from most to least significant, false before true.
    // The seed is the least admissible mask, so every processed leaf/best
    // witness precedes every pending prefix. Equal lower bounds can never
    // hide an earlier minimizer, even when the budget stops mid-search.
    'search: loop {
        if checked_cmp(&lower, &upper, &mut work)?.is_lt() {
            if let Some(&next) = free.get(stack.len()) {
                if refinements == max_refinements {
                    return finish(
                        upper,
                        best_side,
                        refinements,
                        Some(&lower),
                        &stack,
                        &mut work,
                    );
                }
                pins[next] = Some(false);
                stack.push(Pending {
                    lower,
                    right_pending: true,
                });
                lower = pass.evaluate(Mode::Forced { sites, pins: &pins }, &mut work)?;
                refinements += 1;
                continue;
            }
            // All bits are assigned: forced-split and actual evaluation
            // now agree, so this lower endpoint is an actual witness.
            upper = lower;
            best_side = make_side(&pins, &mut work)?;
        }

        while let Some(depth) = stack.len().checked_sub(1) {
            let frame = &mut stack[depth];
            work.charge(1)?;
            if frame.right_pending && checked_cmp(&frame.lower, &upper, &mut work)?.is_lt() {
                if refinements == max_refinements {
                    return finish(upper, best_side, refinements, None, &stack, &mut work);
                }
                frame.right_pending = false;
                pins[free[depth]] = Some(true);
                lower = pass.evaluate(Mode::Forced { sites, pins: &pins }, &mut work)?;
                refinements += 1;
                continue 'search;
            }
            pins[free[depth]] = None;
            stack.pop();
        }
        return finish(upper, best_side, refinements, None, &[], &mut work);
    }
}
