//! Exact pair lower bounds and explicit tree-cut witnesses.

mod terminals;
pub use terminals::{TerminalMinRankBounds, expression_minimum_rank_between};

use super::{
    CircuitError, ExactInvariant, ExpressionPlan, InvariantError, InvariantLimits, SiteId,
    exact::{Work, scalar_op},
};
use std::{cmp::Ordering, fmt, mem::size_of};

/// Resource limits for [expression_minimum_rank_bounds].
#[derive(Clone, Copy, Debug)]
pub struct MinRankBoundsLimits {
    /// One shared logical work allowance and per-value limb cap for the
    /// entire query, including all tree cuts and exact comparisons.
    pub exact: InvariantLimits,
    /// Conservative charged memory for query scratch and output, in bytes.
    /// Excludes the caller's existing arena/plan, allocator overhead,
    /// capacity rounding, and fixed-size stack bookkeeping. Computed
    /// before allocating query vectors, using the full configured limb cap.
    pub max_scratch_bytes: usize,
}

impl Default for MinRankBoundsLimits {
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

/// A failed query; no incomplete tree or witness is returned.
#[derive(Debug)]
#[non_exhaustive]
pub enum MinRankBoundsError {
    /// A query takes a plan with exactly one root request.
    RootCount { actual: usize },
    /// A conditioned query requires at least one terminal on each side.
    MissingTerminalSide,
    /// The terminal does not belong to the requested root placement.
    TerminalOutsideRoot { site: SiteId },
    /// The same terminal was listed twice, possibly on different sides.
    RepeatedTerminal { site: SiteId },
    /// A plan view was invalid.
    Circuit(CircuitError),
    /// A work, limb, or exact evaluation check failed.
    Exact(InvariantError),
    /// The charged query scratch estimate exceeded the limit or usize.
    ScratchLimit,
}

impl fmt::Display for MinRankBoundsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RootCount { actual } => {
                write!(f, "minimum-rank bounds need one root, received {actual}")
            }
            Self::MissingTerminalSide => f.write_str("both terminal lists must be nonempty"),
            Self::TerminalOutsideRoot { site } => {
                write!(
                    f,
                    "terminal site {} is outside the root placement",
                    site.index()
                )
            }
            Self::RepeatedTerminal { site } => {
                write!(
                    f,
                    "terminal site {} was listed more than once",
                    site.index()
                )
            }
            Self::Circuit(error) => write!(f, "invalid expression plan: {error}"),
            Self::Exact(error) => write!(f, "cannot evaluate minimum-rank bounds: {error}"),
            Self::ScratchLimit => f.write_str("minimum-rank query exceeds its scratch byte limit"),
        }
    }
}
impl std::error::Error for MinRankBoundsError {}

impl From<CircuitError> for MinRankBoundsError {
    fn from(error: CircuitError) -> Self {
        Self::Circuit(error)
    }
}

impl From<InvariantError> for MinRankBoundsError {
    fn from(error: InvariantError) -> Self {
        Self::Exact(error)
    }
}

/// One edge of the maximum spanning tree, oriented away from site zero.
#[derive(Clone, Debug)]
pub struct MinRankTreeEdge {
    /// Parent endpoint index in the root placement's canonical order.
    pub parent: usize,
    /// Child endpoint index in the root placement's canonical order.
    pub child: usize,
    /// Exact recursive lower bound for cuts separating these endpoints.
    pub pair_lower: ExactInvariant,
}

/// A cut with its actual, exactly evaluated expression rank.
#[derive(Clone, Debug)]
pub struct MinRankWitness {
    /// Flags in canonical root site order, with the first site false.
    pub side: Vec<bool>,
    /// Exact rank of this cut; an upper bound on the minimum.
    pub rank: ExactInvariant,
}

/// A certified interval for the minimum nontrivial expression cut rank.
#[derive(Clone, Debug)]
pub struct MinRankBounds {
    lower: ExactInvariant,
    witness: MinRankWitness,
    tree: Vec<MinRankTreeEdge>,
}

impl MinRankBounds {
    /// Recursive pair/tree bound L3: the least pair bound on the tree.
    pub fn lower_bound(&self) -> &ExactInvariant {
        &self.lower
    }

    /// The least actual rank found on the chosen tree's fundamental cuts.
    pub fn upper_witness(&self) -> &MinRankWitness {
        &self.witness
    }

    /// Tree edges in deterministic insertion order.
    pub fn tree(&self) -> &[MinRankTreeEdge] {
        &self.tree
    }

    /// The exact minimum **value** when the interval closes.
    ///
    /// The witness need not be the first optimal mask among all cuts.
    pub fn certified_value(&self) -> Option<&ExactInvariant> {
        (self.lower == self.witness.rank).then_some(&self.lower)
    }
}

// The largest simultaneous storage consists of O(n) frontier/tree ranks
// and O(r) ranks for one evaluation pass, not one rank table per pair.
// Reserve a conservative full-cap footprint per number (including one
// arithmetic carry limb plus the initial Vec allocation), and coarse
// bounds for the auxiliary site/node records and arithmetic temporaries.
fn check_scratch(
    n: usize,
    r: usize,
    limits: MinRankBoundsLimits,
) -> Result<(), MinRankBoundsError> {
    let fits = || {
        let rank_slots = n.checked_mul(2)?.checked_add(r)?.checked_add(16)?;
        let limbs = limits.exact.max_limbs.get().checked_add(1)?.max(4);
        let value_bytes = limbs
            .checked_mul(size_of::<u32>())?
            .checked_add(size_of::<ExactInvariant>())?;
        let auxiliary_bytes = n
            .checked_mul(12)?
            .checked_add(r.checked_mul(3)?)?
            .checked_mul(size_of::<usize>())?;
        rank_slots
            .checked_mul(value_bytes)?
            .checked_add(auxiliary_bytes)
    };
    if fits().is_none_or(|bytes| bytes > limits.max_scratch_bytes) {
        return Err(MinRankBoundsError::ScratchLimit);
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Mode<'a> {
    Pair(SiteId, SiteId),
    Forced {
        sites: &'a [SiteId],
        pins: &'a [Option<bool>],
    },
    Actual {
        sites: &'a [SiteId],
        side: &'a [bool],
    },
}

fn checked_cmp(
    a: &ExactInvariant,
    b: &ExactInvariant,
    work: &mut Work,
) -> Result<Ordering, InvariantError> {
    work.charge(1)?;
    if a.limbs_le().len() == b.limbs_le().len() {
        work.charge(a.limbs_le().len())?;
    }
    Ok(a.cmp(b))
}

fn active(sites: &[SiteId], mode: Mode<'_>, work: &mut Work) -> Result<bool, InvariantError> {
    match mode {
        Mode::Pair(u, v) => {
            work.charge(2 * (sites.len().ilog2() as usize + 1))?;
            Ok(sites.binary_search(&u).is_ok() && sites.binary_search(&v).is_ok())
        }
        Mode::Forced { sites: root, pins } => {
            let mut sides = 0u8;
            for site in sites {
                work.charge(root.len().ilog2() as usize + 1)?;
                let i = root
                    .binary_search(site)
                    .map_err(|_| InvariantError::PlacementMismatch)?;
                if let Some(side) = pins[i] {
                    sides |= 1 << u8::from(side);
                    if sides == 3 {
                        return Ok(true);
                    }
                }
            }
            Ok(false)
        }
        Mode::Actual { sites: root, side } => {
            let lookup = |site: &SiteId, work: &mut Work| {
                work.charge(root.len().ilog2() as usize + 1)?;
                root.binary_search(site)
                    .map(|i| side[i])
                    .map_err(|_| InvariantError::PlacementMismatch)
            };
            let first = lookup(&sites[0], work)?;
            for site in &sites[1..] {
                if lookup(site, work)? != first {
                    return Ok(true);
                }
            }
            Ok(false)
        }
    }
}

pub(super) struct RankPass<'a, 'arena> {
    plan: &'a ExpressionPlan<'arena>,
    values: Vec<ExactInvariant>,
}

impl<'a, 'arena> RankPass<'a, 'arena> {
    pub(super) fn new(
        plan: &'a ExpressionPlan<'arena>,
        work: &mut Work,
    ) -> Result<Self, InvariantError> {
        work.charge(plan.node_ids().len())?;
        Ok(Self {
            plan,
            values: Vec::with_capacity(plan.node_ids().len()),
        })
    }

    pub(super) fn evaluate_actual(
        &mut self,
        sites: &[SiteId],
        side: &[bool],
        work: &mut Work,
    ) -> Result<ExactInvariant, InvariantError> {
        self.evaluate(Mode::Actual { sites, side }, work)
    }

    fn evaluate(
        &mut self,
        mode: Mode<'_>,
        work: &mut Work,
    ) -> Result<ExactInvariant, InvariantError> {
        work.charge(self.plan.node_ids().len())?;
        self.values.clear();
        let arena = self.plan.arena();
        for &node in self.plan.node_ids() {
            let view = arena.node(node)?;
            let sites = arena.placement_sites(view.placement)?;
            let value = if active(sites, mode, work)? {
                work.charge(view.op.children().count())?;
                scalar_op(view.op, work, |child| {
                    &self.values[self.plan.slot(child).expect("planned child")]
                })?
            } else {
                work.number(1)?
            };
            self.values.push(value);
        }
        // Every node of a one-root plan precedes the root.
        Ok(self.values.pop().expect("nonempty plan"))
    }
}

struct Candidate {
    parent: usize,
    weight: ExactInvariant,
}

fn max_tree(
    pass: &mut RankPass<'_, '_>,
    sites: &[SiteId],
    work: &mut Work,
) -> Result<Vec<MinRankTreeEdge>, InvariantError> {
    let n = sites.len();
    work.charge(n)?;
    // None marks an already inserted site (the root starts in the tree).
    let mut frontier = Vec::with_capacity(n);
    frontier.push(None);
    for &site in &sites[1..] {
        let weight = pass.evaluate(Mode::Pair(sites[0], site), work)?;
        frontier.push(Some(Candidate { parent: 0, weight }));
    }
    let mut tree = Vec::with_capacity(n - 1);
    for _ in 1..n {
        work.charge(n)?;
        let mut next: Option<(usize, &Candidate)> = None;
        for (i, candidate) in frontier.iter().enumerate() {
            if let Some(candidate) = candidate {
                let better = match next {
                    Some((_, best)) => checked_cmp(&candidate.weight, &best.weight, work)?.is_gt(),
                    None => true,
                };
                if better {
                    next = Some((i, candidate));
                }
            }
        }
        let (site, _) = next.expect("a site remains outside the tree");
        let chosen = frontier[site].take().expect("an outside site");
        tree.push(MinRankTreeEdge {
            parent: chosen.parent,
            child: site,
            pair_lower: chosen.weight,
        });
        work.charge(n)?;
        for (i, candidate) in frontier.iter_mut().enumerate() {
            if let Some(best) = candidate {
                let weight = pass.evaluate(Mode::Pair(sites[site], sites[i]), work)?;
                let order = checked_cmp(&weight, &best.weight, work)?;
                if order.is_gt() || (order.is_eq() && site < best.parent) {
                    *best = Candidate {
                        parent: site,
                        weight,
                    };
                }
            }
        }
    }
    Ok(tree)
}

fn tree_witness(
    pass: &mut RankPass<'_, '_>,
    sites: &[SiteId],
    tree: &[MinRankTreeEdge],
    work: &mut Work,
) -> Result<MinRankWitness, InvariantError> {
    work.charge(sites.len())?;
    let mut side = vec![false; sites.len()];
    let mut best: Option<MinRankWitness> = None;
    for removed in tree {
        work.charge(sites.len())?;
        side.fill(false);
        side[removed.child] = true;
        // Every edge's parent occurs earlier in Prim's insertion order.
        work.charge(tree.len())?;
        for edge in tree {
            side[edge.child] |= side[edge.parent];
        }
        let rank = pass.evaluate(Mode::Actual { sites, side: &side }, work)?;
        let better = if let Some(old) = &best {
            match checked_cmp(&rank, &old.rank, work)? {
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
            best = Some(MinRankWitness {
                side: side.clone(),
                rank,
            });
        }
    }
    Ok(best.expect("a nontrivial tree has a fundamental cut"))
}

/// Bound the minimum rank over all nontrivial cuts of one checked expression.
///
/// This runs a polynomial number of exact expression evaluations, without
/// optimizing arbitrary tensors, enumerating all nontrivial cuts, or claiming
/// a globally first witness. Coordinates are used by the arena validation,
/// not by this cut objective. A one-site placement returns `Ok(None)`.
///
/// The caller supplies its existing plan for exactly one root. Build it
/// with [super::Arena::plan_with_limits] to bound plan construction separately
/// from this query's work, arithmetic and scratch limits.
///
/// # Errors
///
/// Rejects a plan without exactly one root request; returns a typed error
/// when any query resource limit is exceeded. No partial result is returned.
///
/// # Examples
///
/// ```
/// use tensor_geometry::{Point, expression::{Arena, Op, MinRankBoundsLimits, expression_minimum_rank_bounds}};
/// use std::num::NonZeroU32;
/// let mut arena = Arena::new(vec![Point::new(0.0, 0.0).unwrap(), Point::new(1.0, 0.0).unwrap()])?;
/// let ab = arena.placement(&[arena.site(0)?, arena.site(1)?])?;
/// let wire = arena.push(ab, Op::Diagonal { cardinality: NonZeroU32::new(3).unwrap() })?;
/// let plan = arena.plan(&[wire])?;
/// let bounds = expression_minimum_rank_bounds(&plan, MinRankBoundsLimits::default())?.unwrap();
/// assert_eq!(bounds.certified_value().unwrap().checked_value(), Some(3));
/// assert_eq!(bounds.upper_witness().side, [false, true]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn expression_minimum_rank_bounds(
    plan: &ExpressionPlan<'_>,
    limits: MinRankBoundsLimits,
) -> Result<Option<MinRankBounds>, MinRankBoundsError> {
    let &[root] = plan.roots() else {
        return Err(MinRankBoundsError::RootCount {
            actual: plan.roots().len(),
        });
    };
    let arena = plan.arena();
    let sites = arena.placement_sites(arena.node(root)?.placement)?;
    if sites.len() < 2 {
        return Ok(None);
    }
    check_scratch(sites.len(), plan.node_ids().len(), limits)?;
    let mut work = Work::new(limits.exact);
    let mut pass = RankPass::new(plan, &mut work)?;
    let tree = max_tree(&mut pass, sites, &mut work)?;
    work.charge(tree.len())?;
    let mut weakest = &tree[0].pair_lower;
    for edge in &tree[1..] {
        if checked_cmp(&edge.pair_lower, weakest, &mut work)?.is_lt() {
            weakest = &edge.pair_lower;
        }
    }
    let lower = work.clone_value(weakest)?;
    let witness = tree_witness(&mut pass, sites, &tree, &mut work)?;
    Ok(Some(MinRankBounds {
        lower,
        witness,
        tree,
    }))
}
