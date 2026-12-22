//! Checked exact minimum ranks for the jointly laminar expression class.

mod automatic;
pub use automatic::{AutoLaminarMinRank, expression_minimum_rank_almost_laminar_auto};

use super::{
    CircuitError, ExactInvariant, ExpressionPlan, InvariantError, InvariantLimits, Op, PlacementId,
    SiteId, exact::Work, minimum_rank::RankPass,
};
use std::{
    cmp::{Ordering, Reverse},
    fmt,
    mem::size_of,
};

/// Resource limits for [expression_minimum_rank_laminar].
#[derive(Clone, Copy, Debug)]
pub struct LaminarMinRankLimits {
    /// One shared logical work allowance and per-value limb cap for the
    /// structural check, candidate evaluation and exact tie-breaking.
    pub exact: InvariantLimits,
    /// Preflight limit for conservatively charged scratch and output bytes,
    /// using the full configured limb cap. Excludes the borrowed plan and
    /// arena, allocation rounding and allocator overhead.
    pub max_scratch_bytes: usize,
}

impl Default for LaminarMinRankLimits {
    fn default() -> Self {
        Self {
            exact: InvariantLimits {
                max_work: 8_000_000,
                ..InvariantLimits::default()
            },
            max_scratch_bytes: 8 * 1024 * 1024,
        }
    }
}

/// A failed jointly laminar query; no partial optimum is returned.
#[derive(Debug)]
#[non_exhaustive]
pub enum LaminarMinRankError {
    /// Exactly one requested root is required.
    RootCount { actual: usize },
    /// A pair of effective supports with nonempty intersection and neither
    /// contained in the other. The IDs can be resolved in the same arena.
    CrossingSupports {
        first: PlacementId,
        second: PlacementId,
    },
    /// An exceptional placement is repeated or is not a proper effective support.
    InvalidException { placement: PlacementId },
    /// A complete search proved that the allowed number of exceptional supports is too small.
    ExceptionLimit { maximum: usize },
    /// A checked expression view is invalid.
    Circuit(CircuitError),
    /// An exact calculation or logical work limit failed.
    Exact(InvariantError),
    /// The charged query scratch estimate overflowed or exceeded the limit.
    ScratchLimit,
}

impl fmt::Display for LaminarMinRankError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RootCount { actual } => {
                write!(f, "laminar minimum rank needs one root, received {actual}")
            }
            Self::CrossingSupports { first, second } => {
                write!(
                    f,
                    "placements {} and {} cross",
                    first.index(),
                    second.index()
                )
            }
            Self::InvalidException { placement } => {
                write!(f, "invalid exceptional placement {}", placement.index())
            }
            Self::ExceptionLimit { maximum } => {
                write!(f, "more than {maximum} exceptional supports are needed")
            }
            Self::Circuit(error) => write!(f, "invalid expression plan: {error}"),
            Self::Exact(error) => write!(f, "cannot evaluate laminar minimum rank: {error}"),
            Self::ScratchLimit => {
                f.write_str("laminar minimum rank exceeds its scratch byte limit")
            }
        }
    }
}

impl std::error::Error for LaminarMinRankError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Circuit(error) => Some(error),
            Self::Exact(error) => Some(error),
            _ => None,
        }
    }
}

impl From<CircuitError> for LaminarMinRankError {
    fn from(error: CircuitError) -> Self {
        Self::Circuit(error)
    }
}

impl From<InvariantError> for LaminarMinRankError {
    fn from(error: InvariantError) -> Self {
        Self::Exact(error)
    }
}

/// The exact minimum rank on proper cuts and the canonical first minimizing cut.
#[derive(Clone, Debug)]
pub struct LaminarMinRank {
    /// Flags in canonical root site order, with the first site false.
    /// Subsequent flags are ordered from least to most significant bit.
    pub side: Vec<bool>,
    /// Exact minimum nontrivial cut rank.
    pub rank: ExactInvariant,
    /// Number of candidate ranks evaluated by the query.
    pub candidates_evaluated: usize,
}

// All borrowed supports fit in reachability-linear records. The query also
// holds one root-size owner and flag vector, and one shared rank pass. Exact
// arithmetic has a carry limb, with a handful of temporary values.
fn check_scratch(
    n: usize,
    reachable: usize,
    limits: LaminarMinRankLimits,
) -> Result<(), LaminarMinRankError> {
    let fits = || {
        let groups = reachable
            .checked_add(1)?
            .checked_mul(size_of::<Group<'_>>())?;
        let site_data = n.checked_mul(size_of::<usize>() + size_of::<bool>())?;
        let limbs = limits.exact.max_limbs.get().checked_add(1)?.max(4);
        let value_bytes = limbs
            .checked_mul(size_of::<u32>())?
            .checked_add(size_of::<ExactInvariant>())?;
        let ranks = reachable.checked_add(16)?.checked_mul(value_bytes)?;
        groups.checked_add(site_data)?.checked_add(ranks)
    };
    if fits().is_none_or(|bytes| bytes > limits.max_scratch_bytes) {
        return Err(LaminarMinRankError::ScratchLimit);
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Group<'a> {
    placement: PlacementId,
    sites: &'a [SiteId],
    candidate: Option<&'a [SiteId]>,
}

impl<'a> Group<'a> {
    fn new(placement: PlacementId, sites: &'a [SiteId]) -> Self {
        Self {
            placement,
            sites,
            candidate: None,
        }
    }

    fn consider_child(&mut self, child: &'a [SiteId], anchor: SiteId) {
        // Canonical order is increasing. An eligible child omits the
        // anchor exactly when its first site differs from the anchor.
        // Siblings are disjoint, so their most significant bits differ.
        if child[0] != anchor && self.candidate.is_none_or(|best| child.last() < best.last()) {
            self.candidate = Some(child);
        }
    }
}

fn root_index(root: &[SiteId], site: SiteId, work: &mut Work) -> Result<usize, InvariantError> {
    work.charge(root.len().ilog2() as usize + 1)?;
    root.binary_search(&site)
        .map_err(|_| InvariantError::PlacementMismatch)
}

fn collect_groups<'a>(
    plan: &ExpressionPlan<'a>,
    placement: PlacementId,
    sites: &'a [SiteId],
    work: &mut Work,
) -> Result<Vec<Group<'a>>, LaminarMinRankError> {
    let arena = plan.arena();
    let reachable = plan.node_ids().len();
    work.charge(reachable)?;
    let capacity = reachable.checked_add(1).ok_or(InvariantError::WorkLimit)?;
    let mut groups = Vec::with_capacity(capacity);
    groups.push(Group::new(placement, sites));
    for &id in plan.node_ids() {
        let node = arena.node(id)?;
        let splits_can_change_rank = match node.op {
            Op::Diagonal { cardinality } => cardinality.get() > 1,
            // A one-copy sum has the same placement and rank as its child,
            // including on trivial cuts. Its child is still in the plan.
            Op::BlockSum { terms } => terms.len() > 1 || terms[0].copies.get() > 1,
            Op::Unit | Op::Lift { .. } | Op::Product { .. } | Op::Power { .. } => false,
        };
        if splits_can_change_rank {
            let support = arena.placement_sites(node.placement)?;
            // Singleton leaves are added implicitly. Equal full-root
            // supports add nothing to the structural predicate.
            if support.len() > 1 && support.len() < sites.len() {
                groups.push(Group::new(node.placement, support));
            }
        }
    }
    // Visit larger supports first. Placement IDs are canonical, so sorting
    // equal-size supports by ID also makes duplicate suppression linear.
    let sort_credit = groups
        .len()
        .checked_mul(groups.len().ilog2() as usize + 1)
        .ok_or(InvariantError::WorkLimit)?;
    work.charge(sort_credit)?;
    groups.sort_unstable_by_key(|group| (Reverse(group.sites.len()), group.placement));
    groups.dedup_by_key(|group| group.placement);
    debug_assert_eq!(groups[0].placement, placement);

    Ok(groups)
}

fn adopt_group(
    groups: &[Group<'_>],
    child: usize,
    sites: &[SiteId],
    owners: &mut [usize],
    work: &mut Work,
) -> Result<usize, LaminarMinRankError> {
    let support = groups[child].sites;
    let parent = owners[root_index(sites, support[0], work)?];
    for &site in &support[1..] {
        let owner = owners[root_index(sites, site, work)?];
        if owner != parent {
            // The smaller owner cannot contain the other's sampled site, and
            // cannot be contained in the new group by the insertion order.
            let smaller = if groups[owner].sites.len() < groups[parent].sites.len() {
                owner
            } else {
                parent
            };
            return Err(LaminarMinRankError::CrossingSupports {
                first: groups[smaller].placement,
                second: groups[child].placement,
            });
        }
    }
    for &site in support {
        owners[root_index(sites, site, work)?] = child;
    }
    Ok(parent)
}

fn hierarchy(
    groups: &[Group<'_>],
    sites: &[SiteId],
    work: &mut Work,
) -> Result<(Vec<usize>, Vec<usize>), LaminarMinRankError> {
    work.charge(sites.len())?;
    work.charge(groups.len())?;
    let mut owners = vec![0; sites.len()];
    let mut parents = Vec::with_capacity(groups.len());
    parents.push(0);
    for child in 1..groups.len() {
        parents.push(adopt_group(groups, child, sites, &mut owners, work)?);
    }
    Ok((parents, owners))
}

fn groups<'a>(
    plan: &ExpressionPlan<'a>,
    placement: PlacementId,
    sites: &'a [SiteId],
    work: &mut Work,
) -> Result<Vec<Group<'a>>, LaminarMinRankError> {
    let mut groups = collect_groups(plan, placement, sites, work)?;
    work.charge(sites.len())?;
    let mut owners = vec![0; sites.len()];
    let anchor = sites[0];
    for child in 1..groups.len() {
        let support = groups[child].sites;
        let parent = adopt_group(&groups, child, sites, &mut owners, work)?;
        groups[parent].consider_child(support, anchor);
    }
    work.charge(sites.len())?;
    for (site, parent) in sites.iter().zip(owners) {
        groups[parent].consider_child(std::slice::from_ref(site), anchor);
    }
    debug_assert!(groups.len() < sites.len());
    Ok(groups)
}

fn set_side(
    root: &[SiteId],
    selected: &[SiteId],
    side: &mut [bool],
    value: bool,
    work: &mut Work,
) -> Result<(), InvariantError> {
    for &site in selected {
        side[root_index(root, site, work)?] = value;
    }
    Ok(())
}

/// Find the canonical first exact minimum proper cut of a jointly laminar
/// expression, or return `None` if its root has fewer than two sites.
///
/// Each pair of effective reachable supports must be disjoint or nested:
/// these are the supports of diagonals of cardinality greater than one and
/// placements of full block sums with more than one total copy. A one-copy
/// sum imposes no extra support condition, but its child's supports still
/// count. Singletons, the full root placement and repeated supports impose
/// no extra constraint. Neither do unit, lift, product or power placements.
/// This is a sufficient class, not a test for whether a general expression
/// has a tractable minimum. Coordinates do not affect the objective.
///
/// Exactly one root request is required. This evaluates at most `n - 1`
/// cuts for `n` root sites, never enumerates all masks, and resolves exact
/// rank ties by the least integer mask without needing an integer of width
/// `n - 1`. See the accompanying laminar minimum-rank proof for the claim.
///
/// # Errors
///
/// Returns [LaminarMinRankError::CrossingSupports] if the structural check
/// fails. Invalid plans and resource exhaustion are also reported explicitly,
/// rather than returning an under-checked optimum. Build the supplied plan
/// with [super::Arena::plan_with_limits] to bound plan construction separately.
///
/// # Examples
///
/// ```
/// use tensor_geometry::{Point, expression::{Arena, LaminarMinRankLimits, Op, expression_minimum_rank_laminar}};
/// use std::num::NonZeroU32;
///
/// let mut arena = Arena::new(vec![Point::new(0.0, 0.0).unwrap(), Point::new(1.0, 0.0).unwrap()])?;
/// let pair = arena.placement(&[arena.site(0)?, arena.site(1)?])?;
/// let wire = arena.push(pair, Op::Diagonal { cardinality: NonZeroU32::new(2).unwrap() })?;
/// let plan = arena.plan(&[wire])?;
/// let minimum = expression_minimum_rank_laminar(&plan, LaminarMinRankLimits::default())?.unwrap();
/// assert_eq!(minimum.side, [false, true]);
/// assert_eq!(minimum.rank.checked_value(), Some(2));
/// assert_eq!(minimum.candidates_evaluated, 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn expression_minimum_rank_laminar(
    plan: &ExpressionPlan<'_>,
    limits: LaminarMinRankLimits,
) -> Result<Option<LaminarMinRank>, LaminarMinRankError> {
    solve_laminar(plan, limits, &mut Work::new(limits.exact))
}

fn solve_laminar(
    plan: &ExpressionPlan<'_>,
    limits: LaminarMinRankLimits,
    work: &mut Work,
) -> Result<Option<LaminarMinRank>, LaminarMinRankError> {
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
    check_scratch(sites.len(), plan.node_ids().len(), limits)?;
    let groups = groups(plan, placement, sites, work)?;
    let mut pass = RankPass::new(plan, work)?;
    work.charge(sites.len())?;
    let mut side = vec![false; sites.len()];
    let mut best: Option<(&[SiteId], ExactInvariant)> = None;
    for group in &groups {
        work.charge(1)?;
        let selected = group
            .candidate
            .expect("internal node has an eligible child");
        set_side(sites, selected, &mut side, true, work)?;
        let rank = pass.evaluate_actual(sites, &side, work)?;
        set_side(sites, selected, &mut side, false, work)?;

        let better = if let Some((old_side, old_rank)) = &best {
            work.charge(1)?;
            if rank.limbs_le().len() == old_rank.limbs_le().len() {
                work.charge(rank.limbs_le().len())?;
            }
            match rank.cmp(old_rank) {
                Ordering::Less => true,
                Ordering::Greater => false,
                Ordering::Equal => {
                    // Reverse sorted site lists compare by the largest
                    // differing bit, including masks wider than u128.
                    work.charge(selected.len().min(old_side.len()))?;
                    selected.iter().rev().cmp(old_side.iter().rev()).is_lt()
                }
            }
        } else {
            true
        };
        if better {
            best = Some((selected, rank));
        }
    }
    let (selected, rank) = best.expect("the root contributes a candidate");
    set_side(sites, selected, &mut side, true, work)?;
    Ok(Some(LaminarMinRank {
        rank,
        side,
        candidates_evaluated: groups.len(),
    }))
}

/// Find the canonical first exact minimum proper cut when removing the supplied
/// exceptional supports leaves a laminar family.
///
/// Each exception must be a distinct, reachable effective proper support, identified
/// by its placement in the same arena. The rank objective still includes all
/// supports. The first root site anchors the zero side. For `n` sites and `k`
/// exceptions, at most `(n - 1) * 2^k + (3^k - 2^k)` ranks are evaluated.
/// This bound does not include finding an exception list. Use the ordinary
/// laminar query for an empty list. Budget exhaustion never returns a partial
/// optimum.
///
/// # Errors
///
/// An invalid or duplicate exception, a crossing pair among the remaining
/// supports, an invalid query, or exhaustion of a configured resource.
pub fn expression_minimum_rank_almost_laminar(
    plan: &ExpressionPlan<'_>,
    exceptions: &[PlacementId],
    limits: LaminarMinRankLimits,
) -> Result<Option<LaminarMinRank>, LaminarMinRankError> {
    solve_almost_laminar(plan, exceptions, limits, &mut Work::new(limits.exact))
}

fn solve_almost_laminar(
    plan: &ExpressionPlan<'_>,
    exceptions: &[PlacementId],
    limits: LaminarMinRankLimits,
    work: &mut Work,
) -> Result<Option<LaminarMinRank>, LaminarMinRankError> {
    if exceptions.is_empty() {
        return solve_laminar(plan, limits, work);
    }
    let &[root] = plan.roots() else {
        return Err(LaminarMinRankError::RootCount {
            actual: plan.roots().len(),
        });
    };
    let arena = plan.arena();
    let placement = arena.node(root)?.placement;
    let sites = arena.placement_sites(placement)?;
    if sites.len() < 2 {
        return Err(LaminarMinRankError::InvalidException {
            placement: exceptions[0],
        });
    }

    // Reserve room for pins, hierarchy/leaf state, the current and best
    // masks and exception references, in addition to the ordinary query.
    let extra = sites
        .len()
        .checked_mul(64)
        .and_then(|n| plan.node_ids().len().checked_mul(64)?.checked_add(n))
        .and_then(|n| exceptions.len().checked_mul(32)?.checked_add(n))
        .ok_or(LaminarMinRankError::ScratchLimit)?;
    let available = limits
        .max_scratch_bytes
        .checked_sub(extra)
        .ok_or(LaminarMinRankError::ScratchLimit)?;
    check_scratch(
        sites.len(),
        plan.node_ids().len(),
        LaminarMinRankLimits {
            max_scratch_bytes: available,
            ..limits
        },
    )?;
    let mut groups = collect_groups(plan, placement, sites, work)?;
    let mut removed = Vec::with_capacity(exceptions.len());
    for &exception in exceptions {
        work.charge(groups.len())?;
        let i = groups.iter().position(|g| g.placement == exception);
        let Some(i) = i.filter(|&i| i > 0) else {
            return Err(LaminarMinRankError::InvalidException {
                placement: exception,
            });
        };
        removed.push(groups.remove(i).sites);
    }
    let (parents, owners) = hierarchy(&groups, sites, work)?;
    let m = groups.len();
    let branches = u32::try_from(removed.len())
        .ok()
        .and_then(|n| 3usize.checked_pow(n))
        .ok_or(InvariantError::WorkLimit)?;
    work.charge(branches)?;

    let mut pass = RankPass::new(plan, work)?;
    let mut pins = vec![0u8; sites.len()];
    let mut flags = vec![0u8; m];
    let mut chosen = vec![false; m];
    let mut candidates: Vec<Option<&[SiteId]>> = vec![None; m];
    let mut side = vec![false; sites.len()];
    let mut best: Option<LaminarMinRank> = None;
    let mut evaluations = 0usize;

    for mut branch in 0..branches {
        work.charge(sites.len())?;
        pins.fill(0);
        pins[0] = 1;
        let mut valid = true;
        for support in &removed {
            work.charge(1)?;
            let pin = [0, 1, 2][branch % 3];
            branch /= 3;
            if pin == 0 {
                continue;
            }
            for &site in *support {
                let j = root_index(sites, site, work)?;
                pins[j] |= pin;
                if pins[j] == 3 {
                    valid = false;
                    break;
                }
            }
            if !valid {
                break;
            }
        }
        if !valid {
            continue;
        }
        work.charge(sites.len())?;
        work.charge(m)?;
        flags.fill(0);
        for (&pin, &owner) in pins.iter().zip(&owners) {
            flags[owner] |= pin;
        }
        for i in (1..m).rev() {
            let child = flags[i];
            flags[parents[i]] |= child;
        }
        if flags[0] & 2 != 0 {
            work.charge(m)?;
            work.charge(sites.len())?;
            chosen[0] = false;
            for i in 1..m {
                chosen[i] = chosen[parents[i]] || flags[i] == 2;
            }
            for ((bit, &pin), &owner) in side.iter_mut().zip(&pins).zip(&owners) {
                *bit = chosen[owner] || pin == 2;
            }
            count_candidate(&mut pass, sites, &side, work, &mut best, &mut evaluations)?;
        } else {
            work.charge(m)?;
            work.charge(sites.len())?;
            candidates.fill(None);
            for i in 1..m {
                if flags[i] == 0 {
                    consider_candidate(&mut candidates[parents[i]], groups[i].sites);
                }
            }
            for ((site, &pin), &owner) in sites.iter().zip(&pins).zip(&owners) {
                if pin == 0 {
                    consider_candidate(&mut candidates[owner], std::slice::from_ref(site));
                }
            }
            for selected in candidates.iter().flatten() {
                work.charge(sites.len())?;
                side.fill(false);
                set_side(sites, selected, &mut side, true, work)?;
                count_candidate(&mut pass, sites, &side, work, &mut best, &mut evaluations)?;
            }
        }
    }
    if let Some(result) = &mut best {
        result.candidates_evaluated = evaluations;
    }
    Ok(best)
}

fn consider_candidate<'a>(candidate: &mut Option<&'a [SiteId]>, child: &'a [SiteId]) {
    if candidate.is_none_or(|old| child.last() < old.last()) {
        *candidate = Some(child);
    }
}

fn count_candidate(
    pass: &mut RankPass<'_, '_>,
    sites: &[SiteId],
    side: &[bool],
    work: &mut Work,
    best: &mut Option<LaminarMinRank>,
    evaluations: &mut usize,
) -> Result<(), LaminarMinRankError> {
    work.charge(1)?;
    *evaluations = evaluations
        .checked_add(1)
        .ok_or(InvariantError::WorkLimit)?;
    let rank = pass.evaluate_actual(sites, side, work)?;
    let better = if let Some(old) = best.as_ref() {
        work.charge(1)?;
        if rank.limbs_le().len() == old.rank.limbs_le().len() {
            work.charge(rank.limbs_le().len())?;
        }
        match rank.cmp(&old.rank) {
            Ordering::Less => true,
            Ordering::Greater => false,
            Ordering::Equal => {
                work.charge(sites.len())?;
                side.iter().rev().cmp(old.side.iter().rev()).is_lt()
            }
        }
    } else {
        true
    };
    if better {
        work.charge(sites.len())?;
        *best = Some(LaminarMinRank {
            side: side.to_vec(),
            rank,
            candidates_evaluated: 0,
        });
    }
    Ok(())
}
